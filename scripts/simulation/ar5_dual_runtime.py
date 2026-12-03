"""AR5-only MuJoCo controller. Robot targets are positions, not hardware commands."""
import math
import copy
from pathlib import Path
import time

import meshcat.transformations as tf
import mujoco
import numpy as np
import placo

from xrobotoolkit_teleop.utils.geometry import (
    R_HEADSET_TO_WORLD, apply_delta_pose, quat_diff_as_angle_axis,
)


def pose_from_xr(raw):
    pose = np.asarray(raw, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('XR pose is missing or nonfinite')
    quat = pose[[6, 3, 4, 5]]
    norm = np.linalg.norm(quat)
    if not 0.99 <= norm <= 1.01:
        raise ValueError('XR quaternion is invalid')
    world_pos = R_HEADSET_TO_WORLD @ pose[:3]
    rotation = np.eye(4)
    rotation[:3, :3] = R_HEADSET_TO_WORLD
    basis_quat = tf.quaternion_from_matrix(rotation)
    world_quat = tf.quaternion_multiply(
        tf.quaternion_multiply(basis_quat, quat/norm), tf.quaternion_conjugate(basis_quat))
    return world_pos, world_quat


def matrix_from_pose(pos, quat):
    result = tf.quaternion_matrix(quat)
    result[:3, 3] = pos
    return result


def angular_distance(a, b):
    relative = a[:3, :3].T @ b[:3, :3]
    return float(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))


def clipped_vector(vector, maximum):
    length = float(np.linalg.norm(vector))
    return vector if length <= maximum else vector*(maximum/length)


def soft_bound_length(length, limit):
    """Identity in the inner half; smooth, strictly monotone toward limit."""
    start = 0.5*limit
    if length <= start:
        return length
    return limit-(limit-start)*math.exp(-(length-start)/(limit-start))


class DualAR5:
    def __init__(self, model_path: Path, urdf_path: Path, config: dict):
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        # The generated, ignored XML may predate a simulation gain change.
        # Override only position-servo coefficients; vendor torque caps remain.
        kp, kv = float(config['sim_kp']), float(config['sim_kv'])
        if not (np.isfinite(kp) and np.isfinite(kv) and kp > 0 and kv > 0):
            raise ValueError('Invalid temporary simulation servo gains')
        self.model.actuator_gainprm[:, 0] = kp
        self.model.actuator_biasprm[:, 1] = -kp
        self.model.actuator_biasprm[:, 2] = -kv
        self.data = mujoco.MjData(self.model)
        # IK candidates are checked on separate scratch state. Never forward a
        # candidate through the physical MjData used by the running viewer.
        self.candidate_data = mujoco.MjData(self.model)
        self.robot = placo.RobotWrapper(str(urdf_path))
        self.solver = placo.KinematicsSolver(self.robot)
        self.dt = float(config['control_period_s'])
        self.physics_dt = float(self.model.opt.timestep)
        steps = self.dt/self.physics_dt
        if self.dt <= 0 or self.physics_dt <= 0 or not math.isclose(steps, round(steps), abs_tol=1e-10):
            raise ValueError('Control period must be an integer multiple of model physics timestep')
        self.steps_per_control = round(steps)
        self.joints = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.joint_ids = {name: i for i, name in enumerate(self.joints)}
        self.qpos_addresses = [int(self.model.jnt_qposadr[i]) for i in range(self.model.njnt)]
        if self.model.njnt != self.model.nu != self.model.nq or self.model.nq != 14:
            raise ValueError('Expected exactly fourteen 1-DOF position actuators')
        if sorted(self.qpos_addresses) != list(range(14)):
            raise ValueError('Non-scalar or unexpected joint mapping')
        if list(self.robot.joint_names()) != self.joints:
            raise ValueError('Placo/MuJoCo joint names or order differ')
        if self.robot.state.q.size != 21 or self.model.nbody != 19 or self.model.nmesh != 16:
            raise ValueError('Unexpected root or model topology')
        self.placo_offsets = [self.robot.get_joint_offset(name) for name in self.joints]
        if len(set(self.placo_offsets)) != 14:
            raise ValueError('Placo offsets overlap')
        self.bounds = self.model.jnt_range.copy()
        self.velocity_limits = []
        self.flange_names = {}
        self.flange_ids = {}
        self.tasks = {}
        self.refs = {'left': None, 'right': None}
        self.active = {'left': False, 'right': False}
        self.raw_target_prev = {'left': None, 'right': None}
        self.executable_target = {'left': None, 'right': None}
        self.soft_held = {'left': False, 'right': False}
        self.blocked_until_release = {'left': False, 'right': False}
        self.arm_mode = {'left': 'ungripped', 'right': 'ungripped'}
        self.last_xr_sample = None
        self.last_hand_pose = {'left': None, 'right': None}
        self.last_hand_time = {'left': None, 'right': None}
        self.last_ctrl_rate = np.zeros(14)
        self.last_timestamp = None
        self.last_timestamp_change = None
        self.timestamp_info = {'raw': None, 'updated': False, 'age_s': None, 'status': 'not_read'}
        self.last_diagnostic = self.empty_diagnostic()
        self.last_candidate_target = None
        self.faulted = False
        self.fault_reason = None
        self.fault_snapshot = None
        self.solver.dt = self.dt
        self.solver.mask_fbase(True)
        self.solver.enable_joint_limits(True)
        self.solver.enable_velocity_limits(True)
        for side in ('left', 'right'):
            prefix = config['arms'][side]['robot_name']
            self.flange_names[side] = prefix+'_flan_link'
            self.flange_ids[side] = self.model.body(self.flange_names[side]).id
        self.initial = np.array(config['initial_joint_positions_rad']['left']+
                                config['initial_joint_positions_rad']['right'], dtype=float)
        self.margin = float(config['position_margin_rad'])
        if self.initial.shape != (14,) or not np.isfinite(self.initial).all():
            raise ValueError('Invalid initial joint positions')
        self.safe_lower = self.bounds[:, 0]+self.margin
        self.safe_upper = self.bounds[:, 1]-self.margin
        if np.any(self.initial < self.safe_lower) or np.any(self.initial > self.safe_upper):
            raise ValueError('Initial pose outside margin of vendor limits')
        if np.any(self.safe_lower >= self.safe_upper):
            raise ValueError('Position margin removes allowed interval')
        for i, name in enumerate(self.joints):
            side = 'left' if i < 7 else 'right'
            joint_no = i%7+1
            if name != config['arms'][side]['robot_name']+f'_joint_{joint_no}':
                raise ValueError('Joint order differs from left 1..7, right 1..7')
            if self.model.actuator(i).name != name+'_position':
                raise ValueError('Actuator order mismatch')
            if int(self.model.actuator_trnid[i, 0]) != i or not np.isclose(self.model.actuator_gear[i, 0], 1):
                raise ValueError('Actuator transmission mismatch')
            if not (self.model.jnt_limited[i] and self.model.actuator_ctrllimited[i]
                    and self.model.actuator_forcelimited[i] and self.model.jnt_actfrclimited[i]):
                raise ValueError('Joint/actuator limits are not active')
            if not np.allclose(self.model.actuator_ctrlrange[i], self.bounds[i]):
                raise ValueError('Actuator range differs from vendor joint bounds')
            effort = float(self.model.jnt_actfrcrange[i, 1])
            if not np.allclose(self.model.actuator_forcerange[i], [-effort, effort]):
                raise ValueError('Actuator force exceeds vendor effort')
            if not np.allclose(self.robot.get_joint_limits(name), self.bounds[i]):
                raise ValueError('Placo bounds differ from MuJoCo/vendor bounds')
            self.velocity_limits.append(float(config['vendor_velocity_limits_rad_s'][i]))
        if self.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_LIMIT):
            raise ValueError('MuJoCo joint-limit solver is disabled')
        self.velocity_limits = np.array(self.velocity_limits)
        if np.any(self.velocity_limits <= 0):
            raise ValueError('Invalid vendor velocity limit')
        self.work_velocity = float(config['sim_work_velocity_rad_s'])
        self.work_acceleration = float(config['sim_work_acceleration_rad_s2'])
        self.hand_linear_speed = float(config['sim_hand_target_linear_speed_m_s'])
        self.hand_angular_speed = float(config['sim_hand_target_angular_speed_rad_s'])
        self.workspace_radius = float(config['sim_workspace_radius_m'])
        self.workspace_angle = float(config['sim_workspace_angle_rad'])
        self.pose_jump_m = float(config['xr_pose_jump_m'])
        self.pose_jump_rad = float(config['xr_pose_jump_rad'])
        if not (0 < self.work_velocity < float(np.min(self.velocity_limits))
                and np.isfinite(self.work_acceleration) and self.work_acceleration > 0
                and np.isfinite(self.hand_linear_speed) and self.hand_linear_speed > 0
                and np.isfinite(self.hand_angular_speed) and self.hand_angular_speed > 0
                and 0 < self.workspace_radius <= 0.2 and 0 < self.workspace_angle <= 0.5
                and self.pose_jump_m > self.workspace_radius
                and self.pose_jump_rad > self.workspace_angle):
            raise ValueError('Simulation working speed/acceleration must be finite and below vendor speed')
        self.collision_clearance = float(config['sim_collision_clearance_m'])
        self.dual_arm_clearance = float(config['sim_dual_arm_clearance_m'])
        if not (0 < self.collision_clearance <= 0.02
                and self.collision_clearance < self.dual_arm_clearance <= 0.05):
            raise ValueError('Invalid temporary collision clearances')
        left = config['arms']['left']['robot_name']
        right = config['arms']['right']['robot_name']
        risk_bodies = ((left+'_link7', right+'_link5'),
                       (left+'_link7', right+'_link6'),
                       (left+'_link7', right+'_link7'),
                       (left+'_link6', right+'_link5'),
                       (left+'_base', left+'_link2'),
                       (right+'_base', right+'_link2'))
        collision_geoms = {}
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid]:
                body = self.model.body(int(self.model.geom_bodyid[gid])).name
                collision_geoms.setdefault(body, []).append(gid)
        if any(len(collision_geoms.get(body, [])) != 1 for pair in risk_bodies for body in pair):
            raise ValueError('Risk-pair collision geom mapping is not unique')
        self.risk_pairs = [(collision_geoms[a][0], collision_geoms[b][0],
                            self.dual_arm_clearance if i < 4 else self.collision_clearance)
                           for i, (a, b) in enumerate(risk_bodies)]
        for i, name in enumerate(self.joints):
            self.robot.set_velocity_limit(name, float(self.velocity_limits[i]))
        self.data.qpos[:] = self.initial
        self.data.ctrl[:] = self.initial
        mujoco.mj_forward(self.model, self.data)
        self.last_good_target = self.initial.copy()
        self.update_placo_from_mujoco()
        for side in ('left', 'right'):
            pose = self.robot.get_T_world_frame(self.flange_names[side])
            task = self.solver.add_frame_task(self.flange_names[side], pose)
            task.configure(side+'_flange', 'soft', 1.0)
            self.tasks[side] = task
        regularizer = self.solver.add_joints_task()
        regularizer.set_joints({name: float(self.initial[i]) for i, name in enumerate(self.joints)})
        regularizer.configure('joints_regularization', 'soft', 1e-4)
        if self.data.ncon:
            raise ValueError(f'Initial pose has {self.data.ncon} MuJoCo contacts')

    def update_placo_from_mujoco(self):
        q = self.robot.state.q.copy()
        for i, offset in enumerate(self.placo_offsets):
            q[offset] = self.data.qpos[self.qpos_addresses[i]]
        self.robot.state.q = q
        self.robot.update_kinematics()

    def current_flange_pose(self, side):
        body = self.data.body(self.flange_names[side])
        return matrix_from_pose(body.xpos.copy(), body.xquat.copy())

    @staticmethod
    def empty_diagnostic():
        return {'reason': 'not_started', 'ik_status': 'not_run',
                'target_delta_m': {'left': None, 'right': None},
                'target_delta_rad': {'left': None, 'right': None},
                'ik_joint_delta_rad': None, 'ik_raw_joint_delta_rad': None,
                'ik_rate_limited': False, 'ik_residual_m': {'left': None, 'right': None},
                'ctrl_step_delta_rad': 0.0, 'candidate_contacts': [],
                'arm_rejection': {'left': None, 'right': None},
                'ctrl_rate_rad_s': 0.0, 'actual_rate_rad_s': 0.0,
                'actual_flange_error_m': {'left': None, 'right': None},
                'final_flange_error_m': {'left': None, 'right': None},
                'flange_errors': {'left': {}, 'right': {}},
                'raw_to_executable_m': {'left': None, 'right': None},
                'raw_to_executable_rad': {'left': None, 'right': None},
                'hand_increment_clipped': {'left': False, 'right': False},
                'control_class': {'left': None, 'right': None},
                'request_pose': {'left': None, 'right': None},
                'bounded_request_pose': {'left': None, 'right': None},
                'executable_pose': {'left': None, 'right': None},
                'arm_mode': {'left': 'ungripped', 'right': 'ungripped'}}

    def soft_bound_request(self, side, raw):
        reference_pos, reference_quat = self.refs[side][2:]
        displacement = raw[:3, 3]-reference_pos
        distance = float(np.linalg.norm(displacement))
        bounded_distance = soft_bound_length(distance, self.workspace_radius)
        position = (reference_pos+displacement*(bounded_distance/distance)
                    if distance > 1e-12 else reference_pos.copy())
        rotation = quat_diff_as_angle_axis(reference_quat,
                                           tf.quaternion_from_matrix(raw))
        angle = float(np.linalg.norm(rotation))
        bounded_angle = soft_bound_length(angle, self.workspace_angle)
        rotation = rotation*(bounded_angle/angle) if angle > 1e-12 else rotation
        _, quat = apply_delta_pose(reference_pos.copy(), reference_quat,
                                   np.zeros(3), rotation)
        return matrix_from_pose(position, quat)

    def next_executable_target(self, side, raw, *, new_sample, elapsed_s):
        """Track hand increments immediately; catch up only while the hand is still.

        This preserves slow absolute mapping, avoids queued fast motion during a
        reversal, and moves inward on the first reverse sample at a boundary.
        """
        previous_raw = self.raw_target_prev[side]
        previous_exec = self.executable_target[side]
        bounded_raw = self.soft_bound_request(side, raw)
        bounded_previous = self.soft_bound_request(side, previous_raw)
        raw_step = (bounded_raw[:3, 3]-bounded_previous[:3, 3]
                    if new_sample else np.zeros(3))
        raw_rot = (quat_diff_as_angle_axis(tf.quaternion_from_matrix(bounded_previous),
                                          tf.quaternion_from_matrix(bounded_raw))
                   if new_sample else np.zeros(3))
        moving = np.linalg.norm(raw_step) > 1e-9 or np.linalg.norm(raw_rot) > 1e-7
        if not moving and not self.soft_held[side]:
            raw_step = bounded_raw[:3, 3]-previous_exec[:3, 3]
            raw_rot = quat_diff_as_angle_axis(tf.quaternion_from_matrix(previous_exec),
                                              tf.quaternion_from_matrix(bounded_raw))
        linear_cap = self.hand_linear_speed*(elapsed_s if moving else self.dt)
        angular_cap = self.hand_angular_speed*(elapsed_s if moving else self.dt)
        step = clipped_vector(raw_step, linear_cap)
        rotation = clipped_vector(raw_rot, angular_cap)
        self.last_diagnostic['hand_increment_clipped'][side] = (
            np.linalg.norm(step-raw_step) > 1e-12 or np.linalg.norm(rotation-raw_rot) > 1e-12)
        pos, quat = apply_delta_pose(previous_exec[:3, 3].copy(),
                                     tf.quaternion_from_matrix(previous_exec), step, rotation)
        reference_pos, reference_quat = self.refs[side][2:]
        bounded = clipped_vector(pos-reference_pos, self.workspace_radius)
        if np.linalg.norm(bounded-(pos-reference_pos)) > 1e-12:
            self.last_diagnostic['control_class'][side] = 'executable_workspace_boundary'
        pos = reference_pos+bounded
        relative_rot = quat_diff_as_angle_axis(reference_quat, quat)
        if np.linalg.norm(relative_rot) > self.workspace_angle:
            relative_rot = clipped_vector(relative_rot, self.workspace_angle)
            _, quat = apply_delta_pose(reference_pos.copy(), reference_quat,
                                       np.zeros(3), relative_rot)
            self.last_diagnostic['control_class'][side] = 'executable_orientation_boundary'
        result = matrix_from_pose(pos, quat)
        self.raw_target_prev[side] = raw.copy()
        self.executable_target[side] = result.copy()
        self.last_diagnostic['raw_to_executable_m'][side] = float(np.linalg.norm(raw[:3, 3]-pos))
        self.last_diagnostic['raw_to_executable_rad'][side] = angular_distance(raw, result)
        self.last_diagnostic['request_pose'][side] = raw.tolist()
        self.last_diagnostic['bounded_request_pose'][side] = bounded_raw.tolist()
        self.last_diagnostic['executable_pose'][side] = result.tolist()
        return result

    def brake_arm(self, side):
        """Replace a moving position target with the measured joint pose."""
        indices = slice(0, 7) if side == 'left' else slice(7, 14)
        self.data.ctrl[indices] = np.clip(self.data.qpos[indices],
                                          self.bounds[indices, 0], self.bounds[indices, 1])
        self.last_good_target[indices] = self.data.ctrl[indices]
        self.last_ctrl_rate[indices] = 0

    def brake_all(self):
        for side in ('left', 'right'):
            self.brake_arm(side)

    def hold_workspace_arm(self, side, detail):
        """Stop only the unreachable arm, retaining its grip reference."""
        if not self.soft_held[side]:
            self.brake_arm(side)
        self.soft_held[side] = True
        self.active[side] = False
        self.arm_mode[side] = 'limited'
        self.executable_target[side] = self.current_flange_pose(side)
        self.tasks[side].T_world_frame = self.executable_target[side]
        self.last_diagnostic['arm_rejection'][side] = detail
        self.last_diagnostic['control_class'][side] = 'workspace_unreachable_hold'

    def state_record(self):
        return {'time_s': float(self.data.time), 'qpos_rad': self.data.qpos.tolist(),
                'qvel_rad_s': self.data.qvel.tolist(), 'ctrl_rad': self.data.ctrl.tolist()}

    def contact_records(self, data, *, actual):
        """Report every contact; only a stepped physical state has solver forces."""
        result = []
        for i in range(data.ncon):
            contact = data.contact[i]
            geom_ids = [int(contact.geom1), int(contact.geom2)]
            names = [self.model.geom(gid).name for gid in geom_ids]
            bodies = [self.model.body(int(self.model.geom_bodyid[gid])).name for gid in geom_ids]
            meshes = []
            for gid in geom_ids:
                mesh_id = int(self.model.geom_dataid[gid])
                meshes.append(self.model.mesh(mesh_id).name if mesh_id >= 0 else None)
            force = np.zeros(6)
            if actual:
                mujoco.mj_contactForce(self.model, data, i, force)
            result.append({
                'source': 'actual_physics' if actual else 'candidate_static_prediction',
                'geom_ids': geom_ids, 'geom_names': names,
                'geom_labels': [name or f'geom[{gid}] mesh={mesh or "none"}'
                                for gid, name, mesh in zip(geom_ids, names, meshes)],
                'body_names': bodies, 'mesh_names': meshes,
                'distance_m': float(contact.dist), 'position_world_m': contact.pos.tolist(),
                'normal_force_N': float(force[0]) if actual else None,
                'tangential_force_N': float(np.linalg.norm(force[1:3])) if actual else None,
                'force_contact_frame_6d': force.tolist() if actual else None})
        return result

    def probe_candidate_contacts(self, candidate):
        """Static endpoint check on independent MjData; no physical stepping."""
        candidate = np.asarray(candidate, dtype=float)
        if candidate.shape != (14,) or not np.isfinite(candidate).all():
            raise ValueError('Candidate joint positions are invalid')
        mujoco.mj_resetData(self.model, self.candidate_data)
        self.candidate_data.qpos[:] = candidate
        self.candidate_data.ctrl[:] = candidate
        mujoco.mj_forward(self.model, self.candidate_data)
        return self.contact_records(self.candidate_data, actual=False)

    def probe_motion_contacts(self, candidate):
        """Sample commanded segment and short velocity projections, not a swept-volume proof."""
        current = self.data.qpos.copy()
        probes = ((0.0, current),
                  (0.5, current+0.5*(candidate-current)),
                  (1.0, candidate),
                  ('actual_velocity_next_cycle', current+self.data.qvel*self.dt),
                  ('actual_velocity_50ms', current+self.data.qvel*0.05),
                  ('actual_velocity_100ms', current+self.data.qvel*0.10))
        for label, position in probes:
            contacts = self.probe_candidate_contacts(position)
            if contacts:
                for contact in contacts:
                    contact['probe'] = label
                return contacts
            for geom1, geom2, clearance in self.risk_pairs:
                near = np.zeros(6)
                distance = float(mujoco.mj_geomDistance(self.model, self.candidate_data,
                                                        geom1, geom2, 1.0, near))
                if distance < clearance:
                    body1 = self.model.body(int(self.model.geom_bodyid[geom1])).name
                    body2 = self.model.body(int(self.model.geom_bodyid[geom2])).name
                    return [{'source': 'candidate_clearance_prediction',
                             'probe': label, 'geom_ids': [geom1, geom2],
                             'geom_names': [self.model.geom(geom1).name,
                                            self.model.geom(geom2).name],
                             'body_names': [body1, body2],
                             'distance_m': distance,
                             'clearance_required_m': clearance,
                             'nearest_points_world_m': near.tolist(),
                             'normal_force_N': None}]
        return []

    def _latch_contact(self, pre_step):
        contacts = self.contact_records(self.data, actual=True)
        forces = self.data.actuator_force.copy()
        caps = self.model.actuator_forcerange[:, 1].copy()
        self.fault_snapshot = {
            'reason': 'actual MuJoCo contact after physics step',
            'pre_step': pre_step, 'post_step': self.state_record(),
            'accepted_target_before_fault_rad': self.last_good_target.tolist(),
            'candidate_target_before_fault_rad': (self.last_candidate_target.tolist()
                                                   if self.last_candidate_target is not None else None),
            'actuator_force_Nm': forces.tolist(), 'actuator_force_caps_Nm': caps.tolist(),
            'max_torque_saturation_fraction': float(np.max(np.abs(forces)/caps)),
            'contacts_actual': contacts}
        self.faulted = True
        self.fault_reason = f'actual MuJoCo contact ({len(contacts)} points); press R to reset'
        # Hold the contact-time joint pose instead of continuing to chase a
        # target through the other arm. Contact itself can require manual reset.
        self.data.ctrl[:] = np.clip(self.data.qpos, self.bounds[:, 0], self.bounds[:, 1])
        self.last_good_target = self.data.ctrl.copy()
        self.last_ctrl_rate[:] = 0
        self.invalidate(self.fault_reason)
        self.arm_mode = {'left': 'fault', 'right': 'fault'}
        self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
        return self.fault_snapshot

    def reset_simulation(self):
        """Manual reset of physics, command, IK tasks, XR references and fault."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial
        self.data.ctrl[:] = self.initial
        mujoco.mj_forward(self.model, self.data)
        self.last_good_target = self.initial.copy()
        self.last_ctrl_rate[:] = 0
        self.blocked_until_release = {'left': True, 'right': True}
        self.arm_mode = {'left': 'regrip_required', 'right': 'regrip_required'}
        self.last_xr_sample = None
        self.last_hand_pose = {'left': None, 'right': None}
        self.last_hand_time = {'left': None, 'right': None}
        self.last_candidate_target = None
        self.last_timestamp = None
        self.last_timestamp_change = None
        self.timestamp_info = {'raw': None, 'updated': False, 'age_s': None, 'status': 'not_read'}
        self.last_diagnostic = self.empty_diagnostic()
        self.faulted = False
        self.fault_reason = None
        self.fault_snapshot = None
        self.invalidate('simulation reset; release/regrip to set a new reference')
        if self.data.ncon:
            raise RuntimeError('Initial pose has contacts after simulation reset')

    def invalidate(self, reason, *, brake=True, require_regrip=False):
        self.last_diagnostic['reason'] = reason
        # Brake once on the transition out of active control. Repeatedly
        # recentering a position servo at the falling measured pose lets
        # gravity walk the arm away during a prolonged XR pause.
        if brake and (any(self.active.values()) or any(ref is not None for ref in self.refs.values())):
            self.brake_all()
        self.refs = {'left': None, 'right': None}
        self.active = {'left': False, 'right': False}
        self.raw_target_prev = {'left': None, 'right': None}
        self.executable_target = {'left': None, 'right': None}
        self.soft_held = {'left': False, 'right': False}
        self.last_hand_pose = {'left': None, 'right': None}
        self.last_hand_time = {'left': None, 'right': None}
        if require_regrip:
            for side in ('left', 'right'):
                self.blocked_until_release[side] = True
                self.arm_mode[side] = 'regrip_required'
        elif not self.faulted:
            for side in ('left', 'right'):
                if not self.blocked_until_release[side]:
                    self.arm_mode[side] = 'ungripped'
        self.update_placo_from_mujoco()
        for side in ('left', 'right'):
            self.tasks[side].T_world_frame = self.robot.get_T_world_frame(self.flange_names[side])
        self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
        return reason

    def _timestamp_fresh(self, stamp, now):
        # The SDK documents nanoseconds, but does not specify its clock epoch.
        # Compare SDK stamps only to SDK stamps; use local monotonic time solely
        # to measure how long the last observed SDK update has been unchanged.
        info = {'raw': stamp, 'updated': False, 'age_s': None, 'status': 'invalid'}
        self.timestamp_info = info
        if not isinstance(stamp, (int, np.integer)) or stamp <= 0:
            return False
        if self.last_timestamp is None or stamp > self.last_timestamp:
            self.last_timestamp = int(stamp)
            self.last_timestamp_change = now
            info['updated'] = True
        elif stamp < self.last_timestamp:
            info['status'] = 'regressed'
            return False
        age = max(0.0, now-self.last_timestamp_change)
        info['age_s'] = age
        info['status'] = 'fresh' if age <= self.config['xr_max_age_s'] else 'stale'
        return info['status'] == 'fresh'

    def update_xr(self, sample, now=None):
        """One XR sample -> per-arm target -> IK -> checked position control."""
        now = time.monotonic() if now is None else now
        self.last_diagnostic = self.empty_diagnostic()
        if self.faulted:
            self.last_diagnostic['reason'] = self.fault_reason
            self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
            return self.fault_reason
        try:
            if not self._timestamp_fresh(sample['timestamp_ns'], now):
                return self.invalidate('XR timestamp missing, stale, or regressed',
                                       require_regrip=True)
            new_sample = self.timestamp_info['updated']
            if new_sample:
                self.last_xr_sample = copy.deepcopy(sample)
            elif self.last_xr_sample is not None:
                # A 100 Hz poll is not a new hand pose. A stationary requested
                # pose may still let a previously rate-limited goal catch up.
                sample = self.last_xr_sample
            else:
                return self.invalidate('XR repeated timestamp without a sample',
                                       require_regrip=True)
            controller = {}
            grips = {}
            for side in ('left', 'right'):
                grips[side] = float(sample[side]['grip'])
                if not np.isfinite(grips[side]) or not 0 <= grips[side] <= 1:
                    raise ValueError(side+' grip is invalid')
                controller[side] = (pose_from_xr(sample[side]['pose'])
                    if grips[side] > self.config['grip_threshold'] else None)
        except (KeyError, TypeError, ValueError) as exc:
            return self.invalidate('XR input invalid: '+str(exc), require_regrip=True)
        self.update_placo_from_mujoco()
        self.last_diagnostic['actual_rate_rad_s'] = float(np.max(np.abs(self.data.qvel)))
        desired = {}
        for side in ('left', 'right'):
            gripped = grips[side] > self.config['grip_threshold']
            if not gripped:
                if self.active[side] or self.refs[side] is not None:
                    self.brake_arm(side)
                self.blocked_until_release[side] = False
                self.active[side] = False
                self.refs[side] = None
                self.raw_target_prev[side] = None
                self.executable_target[side] = None
                self.soft_held[side] = False
                self.last_hand_pose[side] = None
                self.last_hand_time[side] = None
                self.arm_mode[side] = 'ungripped'
                self.tasks[side].T_world_frame = self.current_flange_pose(side)
                continue
            if self.blocked_until_release[side]:
                self.active[side] = False
                self.arm_mode[side] = 'regrip_required'
                self.last_diagnostic['arm_rejection'][side] = 'release and regrip after XR loss or jump'
                continue
            pos, quat = controller[side]
            if new_sample and self.last_hand_pose[side] is not None:
                last_pos, last_quat = self.last_hand_pose[side]
                jump_m = float(np.linalg.norm(pos-last_pos))
                jump_rad = float(np.linalg.norm(quat_diff_as_angle_axis(last_quat, quat)))
                if jump_m > self.pose_jump_m or jump_rad > self.pose_jump_rad:
                    self.brake_arm(side)
                    self.active[side] = False
                    self.blocked_until_release[side] = True
                    self.arm_mode[side] = 'regrip_required'
                    self.refs[side] = None
                    self.raw_target_prev[side] = None
                    self.executable_target[side] = None
                    self.soft_held[side] = False
                    self.last_diagnostic['arm_rejection'][side] = (
                        f'XR pose jump {jump_m:.4f}m/{jump_rad:.4f}rad; release/regrip')
                    continue
            elapsed = (self.dt if self.last_hand_time[side] is None else
                       max(self.dt, min(now-self.last_hand_time[side],
                                        self.config['xr_max_age_s'])))
            if new_sample:
                self.last_hand_pose[side] = (pos.copy(), quat.copy())
                self.last_hand_time[side] = now
            if self.refs[side] is None:
                flange = self.current_flange_pose(side)
                self.refs[side] = (pos.copy(), quat.copy(), flange[:3, 3].copy(),
                                   tf.quaternion_from_matrix(flange))
                self.raw_target_prev[side] = flange.copy()
                self.executable_target[side] = flange.copy()
                self.soft_held[side] = False
                self.active[side] = False
                self.arm_mode[side] = 'takeover'
                self.tasks[side].T_world_frame = flange
                continue
            if self.arm_mode[side] == 'takeover' and not new_sample:
                self.active[side] = False
                continue
            start_pos, start_quat, flange_pos, flange_quat = self.refs[side]
            delta_pos = (pos-start_pos)*self.config['scale_factor']
            delta_rot = quat_diff_as_angle_axis(start_quat, quat)
            self.last_diagnostic['target_delta_m'][side] = float(np.linalg.norm(delta_pos))
            self.last_diagnostic['target_delta_rad'][side] = float(np.linalg.norm(delta_rot))
            if not np.isfinite(delta_rot).all():
                return self.invalidate('XR orientation invalid', require_regrip=True)
            raw_pos, raw_quat = apply_delta_pose(flange_pos, flange_quat,
                                                  delta_pos, delta_rot)
            raw_target = matrix_from_pose(raw_pos, raw_quat)
            if self.soft_held[side] and (not new_sample or
                    (np.linalg.norm(raw_target[:3, 3]-self.raw_target_prev[side][:3, 3]) < 1e-9
                     and angular_distance(raw_target, self.raw_target_prev[side]) < 1e-7)):
                self.active[side] = False
                self.arm_mode[side] = 'limited'
                self.last_diagnostic['arm_rejection'][side] = 'limited; move hand inward to recover'
                continue
            desired[side] = self.next_executable_target(side, raw_target,
                new_sample=new_sample, elapsed_s=elapsed)
            self.tasks[side].T_world_frame = desired[side]
            self.active[side] = True
            self.arm_mode[side] = ('limited' if (np.linalg.norm(delta_pos) > 0.5*self.workspace_radius
                or np.linalg.norm(delta_rot) > 0.5*self.workspace_angle
                or self.last_diagnostic['hand_increment_clipped'][side]) else 'following')
        if not any(self.active.values()):
            self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
            self.last_diagnostic['reason'] = 'holding target; no following arm'
            return self.last_diagnostic['reason']
        prior = self.robot.state.q.copy()
        try:
            for i, name in enumerate(self.joints):
                if self.active['left' if i < 7 else 'right']:
                    self.solver.unmask_dof(name)
                else:
                    self.solver.mask_dof(name)
            self.solver.solve(True)
            raw_candidate = np.array([self.robot.state.q[offset]
                                      for offset in self.placo_offsets])
            self.last_diagnostic['ik_status'] = 'solved'
            if not np.isfinite(raw_candidate).all():
                raise ValueError('IK returned nonfinite positions')
            for side in ('left', 'right'):
                if not self.active[side]:
                    continue
                indices = slice(0, 7) if side == 'left' else slice(7, 14)
                raw_pose = self.robot.get_T_world_frame(self.flange_names[side])
                requested = desired[side]
                raw_error_m = float(np.linalg.norm(raw_pose[:3, 3]-requested[:3, 3]))
                raw_error_rad = angular_distance(raw_pose, requested)
                measured_pose = self.current_flange_pose(side)
                measured_error_m = float(np.linalg.norm(
                    measured_pose[:3, 3]-requested[:3, 3]))
                measured_error_rad = angular_distance(measured_pose, requested)
                errors = self.last_diagnostic['flange_errors'][side]
                errors.update({'raw_ik_position_m': raw_error_m,
                    'raw_ik_orientation_rad': raw_error_rad,
                    'pre_ik_position_m': measured_error_m,
                    'pre_ik_orientation_rad': measured_error_rad,
                    'one_step_position_progress_m': measured_error_m-raw_error_m,
                    'one_step_orientation_progress_rad': measured_error_rad-raw_error_rad,
                    'raw_ik_position_limit_m': self.config['max_ik_flange_error_m'],
                    'raw_ik_orientation_limit_rad': self.config['max_ik_flange_error_rad'],
                    'final_position_limit_m': self.config['max_ik_flange_error_m'],
                    'final_orientation_limit_rad': self.config['max_ik_flange_error_rad'],
                    'actual_position_limit_m': self.config['max_actual_flange_error_m'],
                    'actual_orientation_limit_rad': self.config['max_actual_flange_error_rad']})
                if (np.any(raw_candidate[indices] < self.safe_lower[indices])
                        or np.any(raw_candidate[indices] > self.safe_upper[indices])):
                    self.hold_workspace_arm(side, 'IK reached vendor joint position margin')
                # This is a velocity-constrained single IK step. Its residual
                # (or a momentary negative progress) is not reachability proof.
                # Joint margin and collision still constrain the final ctrl.
            candidate = raw_candidate.copy()
            for side in ('left', 'right'):
                if not self.active[side]:
                    indices = slice(0, 7) if side == 'left' else slice(7, 14)
                    candidate[indices] = self.last_good_target[indices]
            target_rate = np.clip((candidate-self.last_good_target)/self.dt,
                                  -self.work_velocity, self.work_velocity)
            next_rate = np.clip(target_rate,
                self.last_ctrl_rate-self.work_acceleration*self.dt,
                self.last_ctrl_rate+self.work_acceleration*self.dt)
            for side in ('left', 'right'):
                if not self.active[side]:
                    next_rate[slice(0, 7) if side == 'left' else slice(7, 14)] = 0
            limited = self.last_good_target+next_rate*self.dt
            self.last_diagnostic['ik_rate_limited'] = bool(
                np.any(np.abs(limited-candidate) > 1e-12))
            candidate = limited
            self.last_diagnostic['ctrl_rate_rad_s'] = float(np.max(np.abs(next_rate)))
            self.last_diagnostic['ik_raw_joint_delta_rad'] = float(
                np.max(np.abs(raw_candidate-self.data.qpos)))
            self.last_diagnostic['ik_joint_delta_rad'] = float(
                np.max(np.abs(candidate-self.data.qpos)))
            q = self.robot.state.q.copy()
            for i, offset in enumerate(self.placo_offsets):
                q[offset] = candidate[i]
            self.robot.state.q = q
            self.robot.update_kinematics()
            for side in ('left', 'right'):
                if not self.active[side]:
                    continue
                candidate_pose = self.robot.get_T_world_frame(self.flange_names[side])
                requested = desired[side]
                position_error = float(np.linalg.norm(candidate_pose[:3, 3]-requested[:3, 3]))
                angle_error = angular_distance(candidate_pose, requested)
                actual_pose = self.current_flange_pose(side)
                prior_position_error = float(np.linalg.norm(
                    actual_pose[:3, 3]-requested[:3, 3]))
                prior_angle_error = angular_distance(actual_pose, requested)
                self.last_diagnostic['ik_residual_m'][side] = (
                    self.last_diagnostic['flange_errors'][side]['raw_ik_position_m'])
                self.last_diagnostic['final_flange_error_m'][side] = position_error
                self.last_diagnostic['actual_flange_error_m'][side] = prior_position_error
                self.last_diagnostic['flange_errors'][side].update({
                    'final_position_m': position_error,
                    'final_orientation_rad': angle_error,
                    'actual_position_m': prior_position_error,
                    'actual_orientation_rad': prior_angle_error})
                if (position_error > self.config['max_ik_flange_error_m']
                        or angle_error > self.config['max_ik_flange_error_rad']
                        or prior_position_error > self.config['max_actual_flange_error_m']
                        or prior_angle_error > self.config['max_actual_flange_error_rad']):
                    self.last_diagnostic['control_class'][side] = 'bounded_rate_or_physics_lag'
                else:
                    self.last_diagnostic['control_class'][side] = 'tracking'
            if np.max(np.abs(self.data.qpos-self.last_good_target)) > self.config['max_tracking_error_rad']:
                raise ValueError('simulated robot joint tracking error too large')
            candidate_contacts = self.probe_motion_contacts(candidate)
            if candidate_contacts:
                self.last_diagnostic['candidate_contacts'] = candidate_contacts
                self.last_diagnostic['ik_status'] = 'candidate_contact_rejected'
                bodies = candidate_contacts[0].get('body_names', [])
                affected = {side for side in ('left', 'right')
                    if any(body.startswith(self.config['arms'][side]['robot_name']+'_')
                           for body in bodies)}
                if not affected:
                    affected = {'left', 'right'}
                for side in affected:
                    if self.active[side]:
                        self.hold_workspace_arm(side,
                            'predicted collision/clearance; reverse hand to recover')
                        indices = slice(0, 7) if side == 'left' else slice(7, 14)
                        candidate[indices] = self.data.ctrl[indices]
                        next_rate[indices] = 0
                if any(self.active.values()) and self.probe_motion_contacts(candidate):
                    for side in ('left', 'right'):
                        if self.active[side]:
                            self.hold_workspace_arm(side,
                                'coupled predicted collision; both arms stopped; reverse to recover')
                if not any(self.active.values()):
                    self.robot.state.q = prior
                    self.robot.update_kinematics()
                    self.last_diagnostic['reason'] = 'candidate contact predicted; holding until safe reverse'
                    self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
                    return self.last_diagnostic['reason']
            if not any(self.active.values()):
                self.robot.state.q = prior
                self.robot.update_kinematics()
                self.last_diagnostic['reason'] = 'workspace limited; holding until hand moves'
                self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
                return self.last_diagnostic['reason']
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            self.last_diagnostic['ik_status'] = 'fault'
            self.robot.state.q = prior
            self.robot.update_kinematics()
            self.brake_all()
            self.faulted = True
            self.fault_reason = 'IK/control numerical fault: '+str(exc)+'; press R to reset'
            self.invalidate(self.fault_reason)
            self.arm_mode = {'left': 'fault', 'right': 'fault'}
            self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
            return self.fault_reason
        self.last_diagnostic['ctrl_step_delta_rad'] = float(
            np.max(np.abs(candidate-self.data.ctrl)))
        for side in ('left', 'right'):
            if self.active[side]:
                self.soft_held[side] = False
        self.last_candidate_target = candidate.copy()
        self.data.ctrl[:] = candidate
        self.last_good_target = candidate.copy()
        self.last_ctrl_rate = next_rate.copy()
        self.last_diagnostic['reason'] = 'accepted'
        self.last_diagnostic['arm_mode'] = self.arm_mode.copy()
        return 'accepted'

    def control_cycle(self):
        """Always perform every physics step; pacing is owned by the entry script."""
        event = None
        for _ in range(self.steps_per_control):
            pre_step = self.state_record() if not self.faulted else None
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon and not self.faulted:
                event = self._latch_contact(pre_step)
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            raise RuntimeError('Nonfinite MuJoCo state')
        return event
