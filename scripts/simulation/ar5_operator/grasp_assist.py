"""Finite, explicitly triggered bottle-body pickup assist for the AR5 operator.

This proposes TCP poses only. The operator's existing IK, joint servo,
predicted actuation and MuJoCo integration remain the sole execution path.
No bottle pose or robot qpos is ever written here.
"""
from dataclasses import dataclass
import math

import numpy as np

from .frames import interpolate, pose_error


@dataclass
class AssistState:
    side: str = 'left'
    phase: str = 'idle'  # idle, align, close, test_lift, transfer, retry
    reason: str | None = None
    event: str | None = None
    target_pose: np.ndarray | None = None
    trigger_prev: float | None = None
    armed: bool = False
    phase_start_s: float = 0.0
    contact_cycles: int = 0
    lift_start_pose: np.ndarray | None = None
    bottle_to_tcp_xyz: np.ndarray | None = None
    lift_stable_since_s: float | None = None


@dataclass
class AssistAction:
    request_override: np.ndarray | None = None
    gripper_target: float | None = None
    suppress_manual_gripper: bool = False
    reanchor: bool = False


class GraspAssist:
    """Per-side finite assist, engaged by a fresh trigger rising edge near bottle.

    The configured pickup marker is translated by the *actual* bottle-body
    displacement from its initial pose. Its world orientation is the tested
    initial TCP orientation for the selected arm. Eligibility checks avoid
    interpreting an arbitrary hand trigger press as an automatic pickup.
    """

    def __init__(self, operator):
        self.operator = operator
        self.scene = operator.scene
        self.config = operator.config
        self.state = {side: AssistState(side=side) for side in ('left', 'right')}

    def reset(self, side=None, reason=None):
        for key in ((side,) if side else ('left', 'right')):
            self.state[key] = AssistState(side=key, reason=reason)

    def snapshot(self, side):
        s = self.state[side]
        return {'phase': s.phase, 'reason': s.reason, 'event': s.event,
                'target_xyz_m': s.target_pose[:3, 3].tolist() if s.target_pose is not None else None,
                'trigger_armed': s.armed}

    def _set_phase(self, s, phase, reason, event=None):
        if phase == 'retry':
            # One fixed physical stop target replaces the abandoned assist
            # waypoint. Do not keep advancing a stale pickup or lift goal.
            s.target_pose = self.scene.flange(s.side).copy()
        s.phase = phase
        s.reason = reason
        s.event = event
        s.phase_start_s = float(self.scene.data.time)
        s.contact_cycles = 0
        s.lift_stable_since_s = None

    def _target(self, side):
        scene = self.scene
        target = self.operator.workspace_origin[side].copy()
        markers = getattr(scene, 'metadata', {}).get('markers', {}).get(side, ())
        marker_name = next((entry['name'] for entry in markers
                            if entry.get('name', '').endswith('pick_tcp')), None)
        if marker_name is None:
            raise ValueError(f'automatic pickup not configured for {side}-side bottle')
        marker = scene.data.site(marker_name).xpos
        bottle = scene.data.body('sealed_500ml_bottle')
        start = np.asarray(self.config['bottle_start_xyz_m'], float)
        target[:3, 3] = marker + bottle.xpos - start
        return target

    def _pad_forces(self, side):
        forces = {'narrow': 0., 'wide': 0.}
        for contact in self.scene.last_contacts:
            geoms = contact.get('geoms', ())
            if 'bottle_body' not in geoms:
                continue
            for key in forces:
                if any(name.startswith(f'{side}_{key}_finger_pad_') for name in geoms):
                    force = contact.get('normal_force_N')
                    if force is not None and math.isfinite(float(force)):
                        forces[key] += max(0., float(force))
        return forces

    def _bottle_relative(self, tcp):
        bottle = self.scene.data.body('sealed_500ml_bottle')
        return tcp[:3, :3].T @ (bottle.xpos - tcp[:3, 3])

    def _eligible(self, side, target):
        scene = self.scene
        actual = scene.flange(side)
        distance, angle = pose_error(actual, target)
        near = float(self.config.get('grasp_assist_entry_distance_m', .12))
        angle_limit = float(self.config.get('grasp_assist_entry_angle_rad', math.radians(15)))
        if distance > near or angle > angle_limit:
            return False, f'outside pickup zone: TCP {distance:.3f}m/{math.degrees(angle):.1f}deg from body target'
        bottle = scene.data.body('sealed_500ml_bottle')
        upright = float(bottle.xmat.reshape(3, 3)[2, 2])
        if upright < math.cos(math.radians(10)):
            return False, f'bottle tilted {math.degrees(math.acos(np.clip(upright,-1,1))):.1f}deg'
        quality = scene.grasp_contact_state(side)
        if not quality['table_supported']:
            return False, 'bottle not supported by table'
        if quality['upper_contacts']:
            return False, 'neck/cap contact before assist'
        return True, None

    def _waypoint(self, start, target):
        distance, angle = pose_error(start, target)
        dt = self.scene.control_dt
        speed = float(self.config.get('grasp_assist_align_speed_m_s', .06))
        angular = float(self.config.get('grasp_assist_align_speed_rad_s', .35))
        fraction = min(1., speed * dt / max(distance, 1e-12),
                       angular * dt / max(angle, 1e-12))
        return interpolate(start, target, fraction)

    def step(self, side, trigger, new_sample):
        """Return one bounded proposal before the operator's normal IK pass."""
        s = self.state[side]
        s.event = None
        action = AssistAction()
        # Automatic alignment/lift is disabled by default. The operator's
        # position-matched trigger and manual contact-force gripper remain
        # active; a trigger press must not silently seize the arm. This
        # code path is retained only for reversible, explicit experiments.
        if not self.config.get('grasp_assist_enabled', False):
            return action
        if not isinstance(trigger, (int, float)) or not math.isfinite(trigger) or not 0 <= trigger <= 1:
            self.reset(side, 'invalid trigger; release grip and retake control')
            return action
        trigger = float(trigger)
        release = float(self.config.get('grasp_assist_trigger_off', .2))
        engage = float(self.config.get('grasp_assist_trigger_on', .8))
        prior = s.trigger_prev
        if new_sample:
            s.trigger_prev = trigger
            if trigger <= release:
                s.armed = True
        if s.phase != 'idle' and new_sample and trigger <= release:
            self.reset(side, 'assist canceled; reposition, then press trigger')
            next_s = self.state[side]
            next_s.armed = True
            next_s.trigger_prev = trigger
            next_s.event = 'cancel_and_reanchor'
            action.reanchor = True
            return action
        if s.phase == 'idle':
            rising = new_sample and s.armed and prior is not None and prior < engage <= trigger
            if not rising:
                return action
            arm = self.operator.arm[side]
            takeover = self.operator.gripper_takeover[side]
            if arm.reference is None or takeover.mode != 'active' or arm.upper_grasp_hold:
                s.reason = 'pickup requires active arm and matched trigger takeover'
                s.armed = False
                return action
            markers = getattr(self.scene, 'metadata', {}).get('markers', {}).get(side, ())
            if not any(entry.get('name', '').endswith('pick_tcp') for entry in markers):
                s.reason = f'automatic pickup not configured for {side}-side bottle; manual arm remains available'
                s.armed = False
                return action
            target = self._target(side)
            eligible, reason = self._eligible(side, target)
            if not eligible:
                s.reason = reason
                s.armed = False
                return action
            s.target_pose = target
            s.armed = False
            self._set_phase(s, 'align', 'aligning TCP to measured bottle-body target', 'engaged')
        if s.phase in ('align', 'close', 'test_lift'):
            # A stale shared SDK packet is handled by the operator's existing
            # freshness gate; repeated 100 Hz polls never retrigger pickup.
            action.suppress_manual_gripper = True
            quality = self.scene.grasp_contact_state(side)
            if quality['upper_contacts'] or self.operator.arm[side].upper_grasp_hold:
                self._set_phase(s, 'retry', 'neck/cap pinch; release trigger and reapproach body', 'upper_contact')
            elif float(self.scene.data.time) - s.phase_start_s > {
                    'align': 3.0, 'close': 2.5, 'test_lift': 4.5}[s.phase]:
                self._set_phase(s, 'retry', f'{s.phase} timed out; release trigger and reposition', 'timeout')
        if s.phase == 'align':
            s.target_pose = self._target(side)
            actual = self.scene.flange(side)
            distance, angle = pose_error(actual, s.target_pose)
            action.gripper_target = float(self.config['gripper_open_joint_rad'])
            if distance <= .005 and angle <= math.radians(5):
                self._set_phase(s, 'close', 'TCP aligned; closing on bottle body', 'aligned')
            else:
                prior_pose = (self.operator.arm[side].constrained_pose
                              if self.operator.arm[side].constrained_pose is not None else actual)
                action.request_override = self._waypoint(prior_pose, s.target_pose)
                return action
        if s.phase == 'close':
            action.request_override = s.target_pose.copy()
            action.gripper_target = float(self.config['gripper_closed_joint_rad'])
            forces = self._pad_forces(side)
            min_force = float(self.config.get('grasp_assist_min_pad_force_N', .5))
            effort = abs(self.scene.gripper_actuator_force(side))
            if (quality['body_bilateral'] and min(forces.values()) >= min_force and
                    effort >= float(self.config.get('grasp_assist_min_actuator_force_nm', .25))):
                s.contact_cycles += 1
            else:
                s.contact_cycles = 0
            if s.contact_cycles >= 10:
                s.lift_start_pose = self.scene.flange(side).copy()
                s.bottle_to_tcp_xyz = self._bottle_relative(s.lift_start_pose)
                self._set_phase(s, 'test_lift', 'testing 60mm physical bottle lift', 'body_contact_verified')
            else:
                return action
        if s.phase == 'test_lift':
            action.gripper_target = float(self.config['gripper_closed_joint_rad'])
            elapsed = max(0., float(self.scene.data.time) - s.phase_start_s)
            # The first 10 mm can clear the table briefly and then settle
            # back. Keep this finite lift moving until the bottle has a
            # useful 50 mm clearance and proves it can stay there.
            progress = min(.06, .025 * elapsed)
            target = s.lift_start_pose.copy()
            target[2, 3] += progress
            action.request_override = target
            quality = self.scene.grasp_contact_state(side)
            slip = float(np.linalg.norm(self._bottle_relative(self.scene.flange(side)) -
                                        s.bottle_to_tcp_xyz))
            if slip > .006 or (not quality['body_bilateral'] and progress > .006):
                self._set_phase(s, 'retry', f'body grip slipped {slip*1000:.1f}mm; release trigger and retry', 'slip')
            else:
                stable = (quality['body_bottom_clearance_m'] >= .05 and
                          not quality['table_supported'] and quality['body_bilateral'])
                if stable:
                    if s.lift_stable_since_s is None:
                        s.lift_stable_since_s = float(self.scene.data.time)
                    if (new_sample and float(self.scene.data.time) - s.lift_stable_since_s >= .4):
                        self._set_phase(s, 'transfer',
                                        'bottle held 50mm clear for 0.4s; manual transport',
                                        'handover')
                        action.request_override = None
                        action.reanchor = True
                        action.suppress_manual_gripper = False
                        action.gripper_target = None
                        return action
                else:
                    s.lift_stable_since_s = None
                return action
        if s.phase == 'retry':
            # Keep the last accepted joint goal while the operator receives
            # an explicit retry prompt. Do not chase noisy measured qpos.
            action.suppress_manual_gripper = True
            action.gripper_target = self.operator.gripper_goal[side]
            action.request_override = s.target_pose.copy()
            s.reason = s.reason or 'release trigger, move clear, and retry'
        return action
