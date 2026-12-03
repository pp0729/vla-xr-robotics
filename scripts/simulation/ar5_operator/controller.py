"""Per-arm grasp references, feasible pose planning and one joint servo governor."""
from dataclasses import dataclass, field
import copy
import math

import numpy as np

from .frames import RelativeReference, read_hand, pose_error, interpolate, matrix, quaternion
from .grasp_assist import GraspAssist
from .ik import ArmIK
from xrobotoolkit_teleop.utils.geometry import apply_delta_pose, quat_diff_as_angle_axis


SIDES=('left','right')
# Single request-pose low-pass for PICO. No deadband;
# translation and SO(3) rotation use alpha=1-exp(-new-sample dt/25ms).
PICO_REQUEST_TIME_CONSTANT_S=0.025


def filter_pico_pose(previous, request, elapsed_s):
    if previous is None:
        return request.copy()
    alpha = -math.expm1(-elapsed_s / PICO_REQUEST_TIME_CONSTANT_S)
    return interpolate(previous, request, alpha)


@dataclass
class ArmState:
    mode: str = 'ungripped'
    reference: RelativeReference | None = None
    grip_reference: RelativeReference | None = None
    anchor_flange: np.ndarray | None = None
    requested_pose: np.ndarray | None = None
    raw_requested_pose: np.ndarray | None = None
    constrained_pose: np.ndarray | None = None
    # The executed emergency stop pose is separate from the accepted IK pose.
    control_pose: np.ndarray | None = None
    hand_last: object = None
    goal_q: np.ndarray | None = None
    limit_reason: str | None = None
    require_release: bool = False
    reference_offsets: int = 0
    ik_info: dict = field(default_factory=dict)
    request_ik_info: dict = field(default_factory=dict)
    held_ctrl: np.ndarray | None = None
    component_limits: dict = field(default_factory=dict)
    position_offset_world: np.ndarray = field(default_factory=lambda:np.zeros(3))
    position_boundary_hand_delta: np.ndarray | None = None
    rotation_offset_world: np.ndarray = field(default_factory=lambda:np.zeros(3))
    rotation_boundary_hand_delta: np.ndarray | None = None
    position_incremental_clutch: bool = False
    rotation_incremental_clutch: bool = False
    pico_filtered_pose: np.ndarray | None = None
    pico_filter_time_ns: int | None = None
    upper_grasp_hold: bool = False  # Inert legacy field for disabled assist consumers.


@dataclass
class GripperTakeover:
    """Absolute trigger takeover: release holds, regrip waits for a match."""
    mode: str = 'held'  # held, waiting_match, active, regrip_required, fault
    input_trigger: float | None = None
    match_trigger: float | None = None
    direction: str = 'none'  # press, release, matched, none
    match_method: str | None = None  # tolerance or crossed
    mapped_target_rad: float | None = None
    hazard_trigger: float | None = None
    hazard_release_trigger: float | None = None
    hazard_reason: str | None = None


@dataclass(frozen=True)
class TargetReplayCommand:
    """Recorded pre-compensation references for one 100 Hz control cycle."""
    arm_goal_rad: dict
    gripper_goal_rad: dict
    source_modes: dict
    source_cycle: int


@dataclass(frozen=True)
class PolicyReferenceCommand:
    """Executor-owned enable/hold state and pre-compensation radian targets."""
    arm_goal_rad: dict
    gripper_goal_rad: dict
    arm_follow: dict
    executor_status: dict
    enforce_operator_gripper_range: bool = True


class DualOperator:
    def __init__(self, scene):
        self.scene=scene
        self.config=scene.config
        self.vendor_sim=self.config.get("simulation_action_policy")=="vendor_limits_only"
        self.ik={side:ArmIK(scene,side) for side in SIDES}
        self.arm={side:ArmState(goal_q=scene.initial[0:7].copy() if side=='left'
                                  else scene.initial[7:14].copy()) for side in SIDES}
        self.has_gripper=hasattr(scene,'gripper_actuator_ids')
        self._pico_active=False
        self._base_gripper_force_ranges=({s:scene.model.actuator_forcerange[a].copy()
            for s,a in scene.gripper_actuator_ids.items()} if self.has_gripper else {})
        self.gripper_goal={side:float(self.config.get('gripper_open_joint_rad',0)) for side in SIDES}
        # A bilateral body contact latches a finite-force grasp command.
        # The operator's trigger request remains separate from the actuator
        # ctrl, so a held trigger never silently resumes an old full-close
        # position after a temporary contact dropout.
        self.gripper_body_hold={side:False for side in SIDES}
        self.gripper_body_contact_cycles={side:0 for side in SIDES}
        self.gripper_control_status={side:{} for side in SIDES}
        self.gripper_takeover={side:GripperTakeover() for side in SIDES}
        self.last_rate=np.zeros(14)
        self.last_stamp=None
        self.stamp_changed_ns=None
        self.cached_sample=None
        self.fault=None
        self.fault_kind=None
        self.fault_snapshot=None
        self.last_info={}
        self.predicted_brake_targets={side:None for side in SIDES}
        self._fresh_goal_update={side:False for side in SIDES}
        self.last_gravity_offset=np.zeros(14)
        self.fault_stop_anchor=None
        self.fault_gripper_goal={}
        self.fault_gripper_mode={}
        self.last_hand_valid={side:None for side in SIDES}
        self.last_finite_arm_qpos=scene.arm_qpos()
        self.last_finite_gripper_actual=({side:scene.gripper_actual(side) for side in SIDES}
                                         if self.has_gripper else {})
        # Fixed world-space workstation anchors survive every grip/regrip.
        self.workspace_origin={side:scene.flange(side).copy() for side in SIDES}
        self.assist=GraspAssist(self)
        # Public per-side state for diagnostics and recorders.
        self.grasp_assist=self.assist.state

    def reset(self, require_release=True):
        self._pico_active=False
        self._restore_gripper_force_ranges()
        self.scene.reset()
        for solver in self.ik.values():
            solver.reset()
        self.arm={side:ArmState(mode='regrip_required' if require_release else 'ungripped',
                 goal_q=self.scene.initial[0:7].copy() if side=='left' else self.scene.initial[7:14].copy(),
                 require_release=require_release) for side in SIDES}
        self.last_rate[:]=0
        self.gripper_goal={side:float(self.config.get('gripper_open_joint_rad',0)) for side in SIDES}
        self.gripper_body_hold={side:False for side in SIDES}
        self.gripper_body_contact_cycles={side:0 for side in SIDES}
        self.gripper_control_status={side:{} for side in SIDES}
        self.gripper_takeover={side:GripperTakeover(mode='regrip_required' if require_release
                                                    else 'held') for side in SIDES}
        self.last_stamp=None
        self.stamp_changed_ns=None
        self.cached_sample=None
        self.fault=None
        self.fault_kind=None
        self.fault_snapshot=None
        self.predicted_brake_targets={side:None for side in SIDES}
        self._fresh_goal_update={side:False for side in SIDES}
        self.last_gravity_offset[:]=0
        self.fault_stop_anchor=None
        self.fault_gripper_goal={}
        self.fault_gripper_mode={}
        self.last_hand_valid={side:None for side in SIDES}
        self.last_finite_arm_qpos=self.scene.arm_qpos()
        self.last_finite_gripper_actual=({side:self.scene.gripper_actual(side) for side in SIDES}
                                         if self.has_gripper else {})
        self.assist.reset(reason='full reset')
        self.last_info={'reason':'full_reset','modes':self.modes()}

    def modes(self):
        return {side:self.arm[side].mode for side in SIDES}

    def _operator_gains(self):
        """Read the fixed session map; arm-only keeps the original defaults."""
        mapping=getattr(self.scene,'mapping',None)
        if mapping is None:
            return float(self.config['translation_scale']),1.0
        return mapping.translation_gain,mapping.rotation_gain

    def gripper_match_tolerance_rad(self):
        if self.vendor_sim:
            return 0.0
        # Half one normal ctrl step; 0.01 rad at 2 rad/s and 100 Hz.
        return .5*float(self.config['gripper_speed_rad_s'])*self.scene.control_dt

    def gripper_takeover_info(self,side):
        state=self.gripper_takeover[side]
        span=float(self.config['gripper_closed_joint_rad']-self.config['gripper_open_joint_rad'])
        return {'state':state.mode,'input_trigger':state.input_trigger,
                'match_trigger':state.match_trigger,'match_direction':state.direction,
                'match_method':state.match_method,
                'mapped_target_rad':state.mapped_target_rad,
                'hazard_limited':state.hazard_trigger is not None,
                'hazard_trigger':state.hazard_trigger,
                'hazard_release_trigger':state.hazard_release_trigger,
                'hazard_reason':state.hazard_reason,
                'match_tolerance_trigger':self.gripper_match_tolerance_rad()/span}

    def _brake(self, side):
        """Freeze the position target once; never chase noisy measured qpos."""
        sl=slice(0,7) if side=='left' else slice(7,14)
        state=self.arm[side]
        if state.held_ctrl is None:
            state.held_ctrl=self.scene.arm_ctrl()[sl].copy()
        arm_ctrl=self.scene.arm_ctrl()
        arm_ctrl[sl]=state.held_ctrl
        self.scene.set_arm_ctrl(arm_ctrl)
        state.goal_q=(self.scene.arm_qpos()[sl].copy()
                      if self.config.get('sim_gravity_feedforward',False)
                      else state.held_ctrl.copy())
        self.last_rate[sl]=0

    def _gravity_offset_or_last(self,info):
        if not self.config.get('sim_gravity_feedforward',False):
            return np.zeros(14)
        try:
            offset=self.scene.arm_gravity_ctrl_offset()
            if offset.shape!=(14,) or not np.isfinite(offset).all():
                raise FloatingPointError('Nonfinite gravity command offset')
            self.last_gravity_offset=offset.copy()
            return offset
        except Exception as exc:
            # Numeric failure is still reported as a fault; the last finite
            # offset is used only to avoid a sudden loss of holding torque.
            info['gravity_compensation_error']=str(exc)
            return self.last_gravity_offset.copy()

    def _bounded_stop_command(self,anchors,sides,arm_ctrl,rate,info):
        """One servo-rate-limited step toward fixed physical stop anchors.

        The position actuator's proportional torque is kp*(ctrl-q). The
        gravity offset keeps modeled static holding torque at the anchor;
        MuJoCo's kv term supplies velocity damping. Bottle load is not
        included, so the physical forecast and actual tracking still govern.
        """
        current=self.scene.arm_ctrl()
        offset=self._gravity_offset_or_last(info)
        dt=self.scene.control_dt
        velocity=float(self.config['working_joint_velocity_rad_s'])
        acceleration=float(self.config['working_joint_acceleration_rad_s2'])
        result=arm_ctrl.copy()
        result_rate=rate.copy()
        for side in sides:
            sl=slice(0,7) if side=='left' else slice(7,14)
            desired=np.clip(anchors[side]+offset[sl],self.scene.lower[sl],self.scene.upper[sl])
            command,command_rate=self._advance_joint_targets(
                current[sl],self.last_rate[sl],desired,dt,velocity,acceleration)
            command=np.clip(command,self.scene.lower[sl],self.scene.upper[sl])
            result[sl]=command
            result_rate[sl]=(command-current[sl])/dt
        return result,result_rate

    def _continue_fault_brake(self,info):
        """Continue controlled damping while a real contact fault is latched."""
        if self.fault_stop_anchor is None:
            return
        if not (np.isfinite(self.scene.data.qpos).all() and
                np.isfinite(self.scene.data.qvel).all() and
                np.isfinite(self.scene.arm_ctrl()).all()):
            # PickScene.step also stops before mj_step for a nonfinite state.
            info['fault_brake_status']='nonfinite_state_no_actuation'
            return
        before=self.scene.arm_ctrl()
        anchors={side:self.fault_stop_anchor[slice(0,7) if side=='left' else slice(7,14)]
                 for side in SIDES}
        command,rate=self._bounded_stop_command(
            anchors,SIDES,before,self.last_rate,info)
        self.scene.set_arm_ctrl(command)
        self.last_rate=rate
        gripper_delta={}
        if self.has_gripper:
            for side in SIDES:
                before_finger=self.scene.gripper_ctrl(side)
                mode=self.fault_gripper_mode[side]
                if mode=='controlled_open':
                    desired=self.fault_gripper_goal[side]
                    speed=float(self.config['gripper_speed_rad_s'])
                else:
                    desired,_=self._gripper_contact_ctrl_target(
                        side,float(self.config['gripper_body_hold_torque_nm']))
                    speed=float(self.config['gripper_contact_ctrl_speed_rad_s'])
                step=speed*self.scene.control_dt
                target=float(before_finger+np.clip(desired-before_finger,-step,step))
                self.scene.set_gripper_ctrl(side,target)
                gripper_delta[side]=target-before_finger
        info['fault_brake_status']='bounded_servo_brake'
        info['fault_brake_arm_ctrl_delta_rad']=float(np.max(np.abs(command-before)))
        info['fault_brake_gripper_ctrl_delta_rad']=gripper_delta

    def _fault_brake(self,kind,affected=SIDES,contacts=()):
        """Capture one stop posture, then brake through bounded servo steps.

        A bottle/base contact does not imply opening the fingers: doing so
        removes the only support for a grasped bottle. Only a dangerous
        finger-pad contact can request a rate-limited opening after fault.
        """
        before_arm=self.scene.arm_ctrl()
        before_gripper=({side:self.scene.gripper_ctrl(side) for side in SIDES}
                        if self.has_gripper else {})
        measured=self.scene.arm_qpos()
        source='measured' if np.isfinite(measured).all() else 'last_finite_actual'
        anchor=np.where(np.isfinite(measured),measured,self.last_finite_arm_qpos)
        anchor=np.clip(anchor,self.scene.bounds[:,0],self.scene.bounds[:,1])
        if not np.isfinite(anchor).all():
            anchor=self.scene.initial.copy()
            source='initial_fallback'
        self.fault_stop_anchor=anchor.copy()
        self.predicted_brake_targets={side:None for side in SIDES}
        self.fault_gripper_goal={}
        self.fault_gripper_mode={}
        for side in SIDES:
            if not self.has_gripper:
                continue
            current=before_gripper[side]
            if not math.isfinite(current):
                current=self.last_finite_gripper_actual[side]
            if not math.isfinite(current):
                current=float(self.config['gripper_open_joint_rad'])
            finger_danger=(kind=='actual_contact' and side in affected and
                           any(side in entry.get('sides',[]) and
                               any('_finger_pad_' in geom for geom in entry.get('geoms',[]))
                               for entry in contacts))
            self.fault_gripper_goal[side]=(float(self.config['gripper_open_joint_rad'])
                                           if finger_danger else float(current))
            self.fault_gripper_mode[side]=('controlled_open' if finger_danger else
                                          'finite_force_contact_hold')
            # The recorded goal is distinct from the physical finger ctrl.
            self.gripper_goal[side]=self.fault_gripper_goal[side]
        detail={}
        self._continue_fault_brake(detail)
        return {'source':source,'kind':kind,'affected':sorted(affected),
                'arm_stop_anchor_q_rad':anchor.tolist(),
                'arm_ctrl_before_rad':before_arm.tolist(),
                'arm_ctrl_after_rad':self.scene.arm_ctrl().tolist(),
                'gripper_ctrl_before_rad':before_gripper,
                'gripper_ctrl_after_rad':({side:self.scene.gripper_ctrl(side) for side in SIDES}
                                          if self.has_gripper else {}),
                'gripper_stop_goal_rad':self.fault_gripper_goal.copy(),
                'continuous_brake':True,'brake_step':detail,
                'note':'bounded position-servo ctrl with gravity offset; no qpos/qvel write'}

    def _invalidate(self, reason, sides=SIDES):
        for side in sides:
            self.assist.reset(side, reason)
            state=self.arm[side]
            self.predicted_brake_targets[side]=None
            self.gripper_takeover[side]=GripperTakeover(mode='regrip_required')
            if state.mode not in ('regrip_required','fault'):
                self._brake(side)
            state.reference=None
            state.grip_reference=None
            state.anchor_flange=None
            state.requested_pose=None
            state.raw_requested_pose=None
            state.constrained_pose=None
            state.control_pose=None
            state.hand_last=None
            state.ik_info={}
            state.request_ik_info={}
            state.component_limits={}
            state.position_offset_world[:]=0
            state.position_boundary_hand_delta=None
            state.rotation_offset_world[:]=0
            state.rotation_boundary_hand_delta=None
            state.position_incremental_clutch=False
            state.rotation_incremental_clutch=False
            state.require_release=True
            state.mode='regrip_required'
            state.limit_reason=reason

    def _fresh_sample(self,sample,now_ns):
        stamp=sample.get('timestamp_ns') if isinstance(sample,dict) else None
        if not isinstance(stamp,int) or stamp<=0:
            return False,False,'SDK timestamp missing or invalid'
        if self.last_stamp is None or stamp>self.last_stamp:
            self.last_stamp=stamp
            self.stamp_changed_ns=now_ns
            self.cached_sample=copy.deepcopy(sample)
            return True,True,None
        if stamp<self.last_stamp:
            return False,False,'SDK timestamp regressed'
        age_ns=max(0,now_ns-self.stamp_changed_ns)
        if age_ns>int(self.config['sdk_stall_limit_s']*1e9):
            return False,False,f'SDK timestamp stalled for {age_ns*1e-9:.3f}s'
        if sample.get('_force_input_hold') is True:
            # Calibration is a hard hold even when the shared SDK timestamp
            # repeats; otherwise a prior cached grip can command one more
            # arm cycle after the operator has entered the calibration gate.
            self.cached_sample=copy.deepcopy(sample)
        return True,False,None

    def _workspace_components(self,side,target,reference_pose=None):
        if self.vendor_sim:
            return True,True
        position,angle=pose_error(self.workspace_origin[side],target)
        if reference_pose is None:
            previous_position,previous_angle=0.0,0.0
            previous_x=-float('inf')
        else:
            previous_position,previous_angle=pose_error(
                self.workspace_origin[side],reference_pose)
            previous_x=float(reference_pose[0,3])
        # Link4/table clearance on the common forward trajectory falls from
        # 41 mm at flange x=.437 to 10 mm at x=.472 (actual MuJoCo probe).
        # Keep a fixed station boundary before that hazard; regrip cannot
        # move this plane.
        radius=float(self.config['workspace_radius_m'])
        x_max=float(self.config['workspace_forward_x_max_m'])
        rotation=float(self.config['workspace_rotation_rad'])
        position_ok=(position<=radius+1e-9 or
                     (previous_position>radius and position<=previous_position+1e-9))
        front_ok=(target[0,3]<=x_max+1e-9 or
                  (previous_x>x_max and target[0,3]<=previous_x+1e-9))
        rotation_ok=(angle<=rotation+1e-9 or
                     (previous_angle>rotation and angle<=previous_angle+1e-9))
        return bool(position_ok and front_ok),bool(rotation_ok)

    def _candidate(self,side,target,seed_q,reference_pose=None):
        position_ok,rotation_ok=self._workspace_components(side,target,reference_pose)
        if not position_ok or not rotation_ok:
            return None,{'status':'workspace_'+('position' if not position_ok else 'orientation')+'_boundary',
                         'side':side,'position_ok':position_ok,'orientation_ok':rotation_ok}
        q,info=self.ik[side].solve(target,seed_q)
        if q is None:
            return None,info
        if self.vendor_sim:
            return q,info
        contacts=self.scene.check_pose(q,recovery_from=(self.scene.arm_qpos(),self.scene.arm_ctrl()))
        if contacts:
            return None,{'status':contacts[0]['source'],'contacts':contacts}
        return q,info

    def _component_advance(self,side,start,end,seed_q):
        """Consume only the feasible part of this new hand increment."""
        q,info=self._candidate(side,end,seed_q,start)
        if q is not None:
            return end.copy(),q,1.0,info,None
        best_pose=start.copy()
        best_q=None
        best_info={'status':'held_prior','reason':info.get('status','unknown')}
        low,high=0.0,1.0
        segment_m,segment_rad=pose_error(start,end)
        for _ in range(9):
            # Search resolution is much finer than flange IK tolerances and
            # 5 mm hand micro-motions; avoid nine full IK probes for a tiny
            # 100 Hz input segment already resolved to this precision.
            if (segment_m*(high-low)<=5e-5 and
                    segment_rad*(high-low)<=5e-4):
                break
            fraction=(low+high)/2
            probe=interpolate(start,end,fraction)
            q,probe_info=self._candidate(side,probe,seed_q,start)
            if q is None:
                high=fraction
            else:
                low=fraction
                best_pose,best_q,best_info=probe,q,probe_info
        return best_pose,best_q,low,best_info,info

    def _advance_request(self,side,request,start,plan_q):
        """Position and orientation have separate feasibility and discard state."""
        full_q,full_info=self._candidate(side,request,plan_q,start)
        if self.vendor_sim:
            return (request.copy() if full_q is not None else start.copy(),full_q,full_info,full_info,
                    {} if full_q is not None else {"ik":full_info})
        if full_q is not None:
            return request.copy(),full_q,full_info,full_info,{}
        accepted=start.copy()
        accepted_q=None
        accepted_info={'status':'held_prior'}
        limits={}
        position_only=start.copy()
        position_only[:3,3]=request[:3,3]
        if np.linalg.norm(position_only[:3,3]-start[:3,3])>1e-9:
            accepted,accepted_q,fraction,accepted_info,failed=self._component_advance(
                side,start,position_only,plan_q)
            if fraction<.999:
                limits['position']={'fraction':fraction,**(failed or {'status':'partial'})}
            if accepted_q is not None:
                plan_q=accepted_q.copy()
        orientation_only=accepted.copy()
        orientation_only[:3,:3]=request[:3,:3]
        if pose_error(accepted,orientation_only)[1]>1e-8:
            pose,q,fraction,info,failed=self._component_advance(
                side,accepted,orientation_only,plan_q)
            if fraction<.999:
                limits['orientation']={'fraction':fraction,**(failed or {'status':'partial'})}
            if q is not None:
                accepted,accepted_q,accepted_info=pose,q,info
        return accepted,accepted_q,full_info,accepted_info,limits

    @staticmethod
    def _recovery_weight(current,boundary):
        if boundary is None:
            return 0.0
        norm_sq=float(np.dot(boundary,boundary))
        return float(np.clip(np.dot(current,boundary)/norm_sq,0,1)) if norm_sq>1e-12 else 0.0

    def _clutched_request(self,state,hand,raw):
        """Independent hand-space anti-windup for position and orientation.

        In free space both offsets are zero, so this equals the official
        grip-relative mapping exactly. A discarded boundary component is
        blended out only as that same hand component returns toward grip.
        """
        if self.vendor_sim:
            return raw.copy()
        grip=state.grip_reference.hand
        control_pose=state.control_pose if state.control_pose is not None else state.constrained_pose
        hand_translation=hand.xyz_world_m-grip.xyz_world_m
        hand_rotation=quat_diff_as_angle_axis(grip.quat_world_wxyz,
                                              hand.quat_world_wxyz)
        if state.position_incremental_clutch:
            translation_gain,_=self._operator_gains()
            xyz=(control_pose[:3,3]+
                 translation_gain*(hand.xyz_world_m-state.hand_last.xyz_world_m))
        else:
            pos_weight=self._recovery_weight(hand_translation,
                                             state.position_boundary_hand_delta)
            if pos_weight==0:
                state.position_offset_world[:]=0
                state.position_boundary_hand_delta=None
            xyz=raw[:3,3]+pos_weight*state.position_offset_world
        if state.rotation_incremental_clutch:
            _,rotation_gain=self._operator_gains()
            delta=quat_diff_as_angle_axis(state.hand_last.quat_world_wxyz,
                                          hand.quat_world_wxyz)*rotation_gain
            _,q=apply_delta_pose(raw[:3,3].copy(),quaternion(control_pose),
                                 np.zeros(3),delta)
        else:
            rot_weight=self._recovery_weight(hand_rotation,
                                             state.rotation_boundary_hand_delta)
            if rot_weight==0:
                state.rotation_offset_world[:]=0
                state.rotation_boundary_hand_delta=None
            _,q=apply_delta_pose(raw[:3,3].copy(),quaternion(raw),np.zeros(3),
                                 rot_weight*state.rotation_offset_world)
        return matrix(xyz,q)

    def _absorb_rejected_target(self,state,position=True,orientation=True,
                                accepted_override=None):
        if (state.grip_reference is None or state.hand_last is None or
                state.raw_requested_pose is None or state.constrained_pose is None):
            return
        grip=state.grip_reference.hand
        raw=state.raw_requested_pose
        accepted=(accepted_override if accepted_override is not None
                  else state.constrained_pose)
        if position:
            state.position_offset_world=accepted[:3,3]-raw[:3,3]
            state.position_boundary_hand_delta=state.hand_last.xyz_world_m-grip.xyz_world_m
            state.reference_offsets+=1
            if (np.linalg.norm(accepted[:3,3]-state.grip_reference.flange_world[:3,3])
                    <=self.config['ik_position_tolerance_m']):
                # A grip taken *at* a fixed boundary has no feasible outward
                # excursion. Absolute anti-windup would have zero return
                # slope, so this component explicitly switches to an
                # incremental clutch until release: reversal acts at once.
                state.position_incremental_clutch=True
        if orientation:
            state.rotation_offset_world=quat_diff_as_angle_axis(
                quaternion(raw),quaternion(accepted))
            state.rotation_boundary_hand_delta=quat_diff_as_angle_axis(
                grip.quat_world_wxyz,state.hand_last.quat_world_wxyz)
            state.reference_offsets+=1
            if pose_error(state.grip_reference.flange_world,accepted)[1]<=self.config['ik_rotation_tolerance_rad']:
                state.rotation_incremental_clutch=True

    def _assist_reanchor(self,side):
        """Discard hand motion accumulated during automatic pickup/retry.

        The next valid sample captures measured TCP and hand together. Arm
        and gripper ctrl are left to their existing bounded servos.
        """
        state=self.arm[side]
        state.reference=None
        state.grip_reference=None
        state.anchor_flange=None
        state.hand_last=None
        state.requested_pose=None
        state.raw_requested_pose=None
        state.constrained_pose=None
        state.control_pose=None
        state.position_offset_world[:]=0
        state.position_boundary_hand_delta=None
        state.rotation_offset_world[:]=0
        state.rotation_boundary_hand_delta=None
        state.position_incremental_clutch=False
        state.rotation_incremental_clutch=False
        state.component_limits={}
        state.limit_reason=None

    def _update_hand(self,side,raw,new_sample,plan_q,request_override=None):
        state=self.arm[side]
        try:
            hand=read_hand(raw,getattr(self.scene,'mapping',None),strict_unit=not self.vendor_sim)
        except (ValueError,TypeError) as exc:
            self._invalidate('invalid '+side+' controller pose: '+str(exc),(side,))
            return
        if state.require_release:
            state.mode='regrip_required'
            return
        if state.reference is None:
            flange=self.scene.flange(side)
            self.predicted_brake_targets[side]=None
            state.held_ctrl=None
            state.pico_filtered_pose=flange.copy()
            state.pico_filter_time_ns=getattr(self,"_pico_input_now_ns",None)
            state.reference=RelativeReference(hand,flange.copy())
            state.grip_reference=RelativeReference(hand,flange.copy())
            state.anchor_flange=flange.copy()
            state.requested_pose=flange.copy()
            state.raw_requested_pose=flange.copy()
            state.constrained_pose=flange.copy()
            state.control_pose=None
            hold=self.scene.arm_qpos() if self.config.get('sim_gravity_feedforward',False) else self.scene.arm_ctrl()
            state.goal_q=hold[0:7].copy() if side=='left' else hold[7:14].copy()
            state.hand_last=hand
            state.mode='takeover'
            state.limit_reason=None
            state.ik_info={}
            state.request_ik_info={}
            state.component_limits={}
            state.position_offset_world[:]=0
            state.position_boundary_hand_delta=None
            state.rotation_offset_world[:]=0
            state.rotation_boundary_hand_delta=None
            state.position_incremental_clutch=False
            state.rotation_incremental_clutch=False
            return
        if not new_sample and request_override is None:
            return
        if not self.vendor_sim and new_sample and state.hand_last is not None:
            shift=float(np.linalg.norm(hand.xyz_world_m-state.hand_last.xyz_world_m))
            angle=float(np.linalg.norm(quat_diff_as_angle_axis(
                state.hand_last.quat_world_wxyz,hand.quat_world_wxyz)))
            if shift>self.config['sample_translation_jump_m'] or angle>self.config['sample_rotation_jump_rad']:
                self._invalidate(f'{side} tracking jump {shift:.4f}m/{angle:.4f}rad',(side,))
                return
        if new_sample:
            translation_gain,rotation_gain=self._operator_gains()
            raw_request=state.grip_reference.request(hand,translation_gain,rotation_gain)
            state.raw_requested_pose=raw_request
            state.hand_last=hand
        else:
            raw_request=state.raw_requested_pose
        # Automatic pickup uses the same IK and servo, but never mutates the
        # normal hand-space clutch offsets or integrates cached SDK samples.
        if self._pico_active and request_override is None:
            previous=state.pico_filtered_pose
            elapsed=(max(0,self._pico_input_now_ns-state.pico_filter_time_ns)*1e-9
                     if state.pico_filter_time_ns is not None else self.scene.control_dt)
            request=filter_pico_pose(previous,raw_request,elapsed)
            state.pico_filtered_pose=request.copy()
            state.pico_filter_time_ns=self._pico_input_now_ns
        else:
            request=(request_override.copy() if request_override is not None else
                     self._clutched_request(state,hand,raw_request))
        state.requested_pose=request.copy()
        prior=state.control_pose if state.control_pose is not None else state.constrained_pose
        if prior is not None:
            dp,dr=pose_error(prior,request)
            if dp<1e-7 and dr<1e-6:
                state.mode='following' if state.limit_reason is None else 'limited'
                return
        accepted,q,request_info,accepted_info,limits=self._advance_request(
            side,request,prior,plan_q)
        state.request_ik_info=request_info
        state.ik_info=accepted_info
        state.component_limits=limits
        if q is not None:
            next_goal=q[0:7].copy() if side=='left' else q[7:14].copy()
            self._fresh_goal_update[side]=bool(
                state.goal_q is None or np.max(np.abs(next_goal-state.goal_q))>1e-8)
            state.goal_q=next_goal
            state.constrained_pose=accepted.copy()
            state.control_pose=None
            plan_q[slice(0,7) if side=='left' else slice(7,14)]=state.goal_q
        if limits:
            if request_override is None and not self.vendor_sim:
                self._absorb_rejected_target(state,'position' in limits,
                                             'orientation' in limits,
                                             accepted_override=state.control_pose)
            state.mode='limited'
            state.limit_reason='; '.join(f'{component}: {entry["status"]}'
                                        +(f' {"/".join(entry["geoms"])}' if entry.get('geoms') else '')
                                        for component,entry in limits.items())
        else:
            state.mode='following'
            state.limit_reason=None

    @staticmethod
    def _advance_joint_targets(current,rate,goal,dt,velocity,acceleration):
        """Discrete stopping envelope; acceleration-limited even on reversal.

        The extra a*dt term reserves one sample for braking, so a fixed
        target is captured without the old accelerate-then-overshoot cycle.
        No position assignment or velocity reset occurs at capture.
        """
        error=goal-current
        braking=acceleration*dt
        safe_speed=np.sqrt(braking*braking+2*acceleration*np.abs(error))-braking
        desired=np.sign(error)*np.minimum(velocity,safe_speed)
        next_rate=np.clip(desired,rate-braking,rate+braking)
        return current+next_rate*dt,next_rate

    def _update_gripper(self,side,trigger):
        if not isinstance(trigger,(int,float)) or not math.isfinite(trigger) or not 0<=trigger<=1:
            self.arm[side].component_limits['trigger']={'status':'invalid_trigger','side':side}
            self.gripper_takeover[side]=GripperTakeover(mode='regrip_required')
            return
        takeover=self.gripper_takeover[side]
        if takeover.mode in ('regrip_required','fault'):
            return
        open_q=float(self.config['gripper_open_joint_rad'])
        close_q=float(self.config['gripper_closed_joint_rad'])
        span=close_q-open_q
        if span<=0:
            raise ValueError('Expected increasing gripper angle from open to closed')
        trigger=float(trigger)
        mapped=float(open_q+trigger*span)
        if self.vendor_sim:
            # Explicit grip remains the clutch; no project trigger-match/hazard gate.
            takeover.mode='active';takeover.direction='matched'
            takeover.input_trigger=trigger;takeover.mapped_target_rad=mapped
            takeover.hazard_trigger=None;takeover.hazard_release_trigger=None
            self.gripper_goal[side]=mapped
            return
        mapped=float(np.clip(mapped,open_q,close_q))
        previous=takeover.input_trigger
        takeover.input_trigger=trigger
        takeover.mapped_target_rad=mapped
        if takeover.mode=='held':
            takeover.mode='waiting_match'
            takeover.match_trigger=float(np.clip((self.gripper_goal[side]-open_q)/span,0,1))
        if takeover.mode=='waiting_match':
            current_match=float(np.clip((self.gripper_goal[side]-open_q)/span,0,1))
            if abs(current_match-takeover.match_trigger)>1e-12:
                takeover.match_trigger=current_match
                previous=None
            # A quantized sample can cross a narrow match window. Crossing
            # engages but still leaves this cycle's accepted target unchanged.
            near=abs(mapped-self.gripper_goal[side])<=self.gripper_match_tolerance_rad()+1e-12
            crossed=(previous is not None and
                     (previous-current_match)*(trigger-current_match)<0)
            if near or crossed:
                takeover.mode='active'
                takeover.direction='matched'
                takeover.match_method='tolerance' if near else 'crossed'
            else:
                takeover.direction='press' if trigger<takeover.match_trigger else 'release'
            return
        takeover.direction='matched'
        if takeover.hazard_trigger is not None:
            # Once a closing command is limited by a contact forecast, a
            # still-pressed trigger cannot silently reissue that same command.
            tolerance=self.gripper_match_tolerance_rad()/span
            release_to=min(takeover.hazard_trigger-tolerance,
                           takeover.hazard_release_trigger+tolerance)
            if trigger>release_to:
                return
            takeover.hazard_trigger=None
            takeover.hazard_release_trigger=None
            takeover.hazard_reason=None
        self.gripper_goal[side]=mapped

    def _gripper_servo(self):
        if self.vendor_sim:
            # Finite-rate position closure; no contact latch or goal override.
            limit=float(self.config['gripper_speed_rad_s'])*self.scene.control_dt
            proposed={s:float(self.scene.gripper_ctrl(s)+np.clip(
                self.gripper_goal[s]-self.scene.gripper_ctrl(s),-limit,limit)) for s in SIDES}
            for s in SIDES:
                self.gripper_body_hold[s]=False
                self.gripper_body_contact_cycles[s]=0
                self.gripper_control_status[s]={'mode':'direct_position_servo',
                    'operator_target_rad':float(self.gripper_goal[s]),'proposed_ctrl_rad':proposed[s],
                    'actual_rad':self.scene.gripper_actual(s),
                    'velocity_rad_s':self.scene.gripper_velocity(s),
                    'actuator_force_nm':self.scene.gripper_actuator_force(s),
                    'body_bilateral':self.scene.grasp_contact_state(s)['body_bilateral'],
                    'desired_torque_nm':None,'ctrl_rate_limit_rad_s':float(self.config['gripper_speed_rad_s']),
                    'actual_force_range_nm':self.scene.model.actuator_forcerange[self.scene.gripper_actuator_ids[s]].tolist(),
                    'pico_live_force_schedule':self._pico_active}
            return proposed
        proposed={}
        for side in SIDES:
            current=self.scene.gripper_ctrl(side)
            target=self.gripper_goal[side]
            q=self.scene.gripper_actual(side)
            v=self.scene.gripper_velocity(side)
            contact=self.scene.grasp_contact_state(side)
            if contact['body_bilateral']:
                self.gripper_body_contact_cycles[side]+=1
            else:
                self.gripper_body_contact_cycles[side]=0
            # The source geometry has three short pads per finger. Require
            # a few consecutive measured bilateral body contacts before
            # changing from travel to finite-force contact control.
            if self.gripper_body_contact_cycles[side]>=3:
                self.gripper_body_hold[side]=True
            opening_requested=target<q-float(self.config['gripper_release_deadband_rad'])
            if opening_requested:
                self.gripper_body_hold[side]=False
            body=self.gripper_body_hold[side] and not opening_requested
            if body:
                torque=float(self.config['gripper_body_hold_torque_nm'])
                # The MuJoCo position actuator applies kp*(ctrl-q)-kv*v.
                # Compute the ctrl that requests finite closing torque and
                # velocity damping, then approach it at a bounded emergency
                # ctrl rate. This is physical actuation, never a qpos write.
                target,desired_tau=self._gripper_contact_ctrl_target(side,torque)
                rate=float(self.config['gripper_contact_ctrl_speed_rad_s'])
                mode='body_contact_force'
            else:
                desired_tau=None
                rate=float(self.config['gripper_speed_rad_s'])
                mode='opening' if opening_requested else 'position_travel'
            limit=rate*self.scene.control_dt
            proposed[side]=float(current+np.clip(target-current,-limit,limit))
            self.gripper_control_status[side]={
                'mode':mode,'operator_target_rad':float(self.gripper_goal[side]),
                'contact_ctrl_target_rad':target,'proposed_ctrl_rad':proposed[side],
                'actual_rad':q,'velocity_rad_s':v,
                'actuator_force_nm':self.scene.gripper_actuator_force(side),
                'desired_torque_nm':desired_tau,
                'body_bilateral':contact['body_bilateral'],
                'body_contact_cycles':self.gripper_body_contact_cycles[side],
                'upper_contact':bool(contact['upper_contacts']),
                'ctrl_rate_limit_rad_s':rate}
        return proposed

    def _gripper_contact_ctrl_target(self,side,torque):
        q=self.scene.gripper_actual(side)
        v=self.scene.gripper_velocity(side)
        kp=float(self.config['gripper_servo_kp'])
        kv=float(self.config['gripper_servo_kv'])
        damping=float(self.config['gripper_contact_damping_nm_per_rad_s'])
        cap=float(self.config['gripper_force_limit_nm'])
        desired_tau=float(np.clip(torque-damping*v,-cap,cap))
        target=float(np.clip(q+(desired_tau+kv*v)/kp,
                             self.config['gripper_open_joint_rad'],
                             self.config['gripper_closed_joint_rad']))
        return target,desired_tau

    def _servo(self):
        if self.vendor_sim:
            current=self.scene.arm_ctrl();goal=current.copy();active=np.zeros(14,dtype=bool)
            for side in SIDES:
                state=self.arm[side];sl=slice(0,7) if side=='left' else slice(7,14)
                if state.mode in ('following','limited','takeover','policy_following','policy_hold') and state.goal_q is not None and state.held_ctrl is None:
                    goal[sl]=state.goal_q;active[sl]=True
            if self.config.get('sim_gravity_feedforward',False) and np.any(active):
                offset=self.scene.arm_gravity_ctrl_offset()
                goal[active]+=offset[active];self.last_gravity_offset=offset.copy()
            # Restore the historical continuous governor independently of grasp gates.
            # last_rate survives every 50ms row and 0.8s block; reset alone zeros it.
            goal=np.clip(goal,self.scene.bounds[:,0],self.scene.bounds[:,1])
            result,rate=self._advance_joint_targets(current,self.last_rate,goal,
                self.scene.control_dt,np.minimum(self.scene.velocity_vendor,
                float(self.config['working_joint_velocity_rad_s'])),
                float(self.config['working_joint_acceleration_rad_s2']))
            bounded=np.clip(result,self.scene.bounds[:,0],self.scene.bounds[:,1])
            return bounded,np.where(bounded!=result,(bounded-current)/self.scene.control_dt,rate)
        dt=self.scene.control_dt
        current=self.scene.arm_ctrl()
        goal=current.copy()
        active=np.zeros(14,dtype=bool)
        for side in SIDES:
            state=self.arm[side]
            sl=slice(0,7) if side=='left' else slice(7,14)
            if (state.mode in ('following','limited','takeover',
                               'policy_following','policy_hold') and
                    state.goal_q is not None and state.held_ctrl is None):
                # A rejected physical command cannot be silently resumed on
                # the next cached SDK poll. A new feasible hand target may
                # try to leave this stop posture, subject to prediction.
                stop=self.predicted_brake_targets[side]
                goal[sl]=(stop if stop is not None and
                          not self._fresh_goal_update[side] else state.goal_q)
                active[sl]=True
        if self.config.get('sim_gravity_feedforward',False) and np.any(active):
            try:
                offset=self.scene.arm_gravity_ctrl_offset()
                if not np.isfinite(offset).all():
                    raise FloatingPointError('Nonfinite gravity command offset')
            except Exception as exc:
                self.last_info['gravity_compensation_error']=str(exc)
                return current,np.zeros_like(self.last_rate)
            goal[active]+=offset[active]
            self.last_gravity_offset=offset.copy()
            self.last_info['gravity_compensation_max_rad']=float(np.max(np.abs(offset[active])))
        velocity=float(self.config['working_joint_velocity_rad_s'])
        acceleration=float(self.config['working_joint_acceleration_rad_s2'])
        next_ctrl,rate=self._advance_joint_targets(
            current,self.last_rate,goal,dt,velocity,acceleration)
        clipped=np.clip(next_ctrl,self.scene.lower,self.scene.upper)
        if np.any(clipped!=next_ctrl):
            rate=(clipped-current)/dt
            next_ctrl=clipped
            self.last_info['servo_joint_margin_clip']=True
        problem=self.scene.check_motion(next_ctrl)
        if problem:
            affected=set(problem[0].get('sides',[]))
            if not affected:
                affected=set(SIDES)
            for side in affected:
                state=self.arm[side]
                state.mode='limited' if state.reference is not None else state.mode
                entry=problem[0]
                detail=entry.get('joint_name') or '/'.join(entry.get('bodies',[]))
                state.limit_reason=f'execution {entry.get("source")}: {detail}'
                state.component_limits['execution']=entry
                self._brake(side)
                sl=slice(0,7) if side=='left' else slice(7,14)
                next_ctrl[sl]=self.scene.arm_ctrl()[sl]
                rate[sl]=0
                if state.reference is not None:
                    state.constrained_pose=self.scene.flange_at(side,self.scene.arm_ctrl())
                    self._absorb_rejected_target(state)
            # If stopping one arm still leaves a coupled predicted collision,
            # stop both; the event retains the exact pair for diagnosis.
            remaining=self.scene.check_motion(next_ctrl)
            if remaining and set(remaining[0].get('sides',[]))==set(SIDES):
                for side in SIDES:
                    self._brake(side)
                    next_ctrl[slice(0,7) if side=='left' else slice(7,14)]=self.scene.arm_ctrl()[slice(0,7) if side=='left' else slice(7,14)]
                    rate[slice(0,7) if side=='left' else slice(7,14)]=0
                    self.arm[side].mode='limited' if self.arm[side].reference is not None else self.arm[side].mode
                    self.arm[side].limit_reason='coupled_predicted_collision'
                    self.arm[side].component_limits['execution']={
                        'status':'coupled_predicted_collision','event':problem[0]}
                    if self.arm[side].reference is not None:
                        self.arm[side].constrained_pose=self.scene.flange_at(side,self.scene.arm_ctrl())
                        self._absorb_rejected_target(self.arm[side])
            self.last_info['predicted_contact']=problem
        else:
            for side in SIDES:
                if self.arm[side].mode in ('following','limited','takeover',
                                           'policy_following','policy_hold'):
                    self.arm[side].held_ctrl=None
        return next_ctrl,rate

    def _commit_targets(self,arm_ctrl,rate,gripper_ctrl):
        self.scene.set_arm_ctrl(arm_ctrl)
        self.last_rate=rate
        for side,target in gripper_ctrl.items():
            self.scene.set_gripper_ctrl(side,target)

    @staticmethod
    def _prediction_label(problem):
        event=problem[0]
        detail='/'.join(event.get('geoms',[])) or event.get('reason','unknown')
        ahead=event.get('time_ahead_s')
        return f'{event.get("source","prediction")} {detail}' + (
            f' at +{ahead:.3f}s' if ahead is not None else '')

    @staticmethod
    def _risk_score(events):
        """Rank still-dangerous bounded candidates; never call one safe."""
        if any(str(e.get('source','')).startswith('numeric') for e in events):
            return (-1,float('-inf'),float('-inf'),float('-inf'))
        ahead=min(float(e.get('time_ahead_s',0)) for e in events)
        force=max(float(e.get('normal_force_N') or 0) for e in events)
        penetration=max(max(0.,-float(e.get('distance_m') or 0)) for e in events)
        return (0,ahead,-force,-penetration)

    def _apply_predicted_actuation(self,arm_ctrl,rate,gripper_ctrl,info):
        """Forecast combined physical actuation and select a bounded response.

        At most four isolated forecasts are made in a risky cycle: normal
        command, finger hold, bounded arm brake with finger hold, and (only
        for a finger contact) bounded arm brake with controlled opening.
        """
        problem=self.scene.predict_actuation(arm_ctrl,gripper_ctrl)
        if not problem:
            for side in SIDES:
                if self._fresh_goal_update[side]:
                    self.predicted_brake_targets[side]=None
                    self.arm[side].control_pose=None
            if any(self.predicted_brake_targets[s] is not None for s in SIDES):
                info['reason']='predicted_stop_hold'
            self._commit_targets(arm_ctrl,rate,gripper_ctrl)
            return
        info['predicted_actuation']=problem
        affected=set().union(*(set(event.get('sides',[])) for event in problem))
        if not affected:affected=set(SIDES)
        old_gripper={side:self.scene.gripper_ctrl(side) for side in SIDES}
        finger_step=float(self.config['gripper_speed_rad_s'])*self.scene.control_dt
        open_q=float(self.config['gripper_open_joint_rad'])
        actual_arm=self.scene.arm_qpos()
        anchors={}
        for side in affected:
            sl=slice(0,7) if side=='left' else slice(7,14)
            old=self.predicted_brake_targets[side]
            if old is None:
                measured=np.where(np.isfinite(actual_arm[sl]),actual_arm[sl],
                                  self.last_finite_arm_qpos[sl])
                old=np.clip(measured,self.scene.bounds[sl,0],self.scene.bounds[sl,1])
            anchors[side]=old.copy()
        brake_arm,brake_rate=self._bounded_stop_command(
            anchors,affected,arm_ctrl,rate,info)
        held_gripper=gripper_ctrl.copy()
        for side in affected:
            held_gripper[side]=old_gripper[side]
        candidates=[]
        if any(abs(held_gripper[side]-gripper_ctrl[side])>1e-12 for side in affected):
            candidates.append(('finger_hold',arm_ctrl,rate,held_gripper))
        candidates.append(('bounded_arm_brake_finger_hold',brake_arm,brake_rate,held_gripper))
        finger_sides={side for side in affected if any(
            side in event.get('sides',[]) and
            any('_finger_pad_' in name for name in event.get('geoms',[]))
            for event in problem)}
        if finger_sides:
            opening=held_gripper.copy()
            for side in finger_sides:
                # Move from the LAST COMMITTED ctrl, never from actual finger
                # position: the latter may lag far behind a loaded servo.
                opening[side]=max(open_q,old_gripper[side]-finger_step)
            candidates.append(('bounded_arm_brake_controlled_open',
                               brake_arm,brake_rate,opening))
        trials=[]
        selected=None
        arm_clearance_cache={}
        for name,command,command_rate,fingers in candidates:
            # _servo checked only its proposed arm command. A bounded brake
            # can have a different arm endpoint, so apply the same recovery,
            # joint-margin and clearance rules before calling it safe.
            clearance=[]
            if np.max(np.abs(command-arm_ctrl))>1e-12:
                key=command.tobytes()
                if key not in arm_clearance_cache:
                    arm_clearance_cache[key]=self.scene.check_motion(command)
                clearance=arm_clearance_cache[key]
            remaining=clearance+self.scene.predict_actuation(command,fingers)
            trials.append((name,command,command_rate,fingers,remaining))
            if not remaining:
                selected=trials[-1]
                break
        safe=selected is not None
        if selected is None:
            # Finger hold with continuing arm motion is never the fallback.
            braking=[trial for trial in trials if trial[0].startswith('bounded_arm_brake')]
            selected=max(braking,key=lambda trial:self._risk_score(trial[4]))
        name,command,command_rate,fingers,remaining=selected
        info['actuation_brake_candidate']=name
        info['actuation_brake_candidate_safe']=safe
        info['predicted_brake_risk']=[{'candidate':trial[0],'events':trial[4]}
                                      for trial in trials if trial[4]] or None
        info['predicted_candidate_count']=1+len(trials)
        if remaining:
            info['contact_pending']={'event':remaining[0],
                                     'candidate':name,'risk_after_bounded_brake':remaining}
            info['reason']='predicted_contact_pending'
        else:
            info['reason']='predicted_danger_limited'
        self._commit_targets(command,command_rate,fingers)
        info['emergency_gripper_ctrl_delta_rad']={
            side:abs(fingers[side]-old_gripper[side]) for side in affected}
        info['emergency_gripper_excess_over_normal_step_rad']={
            side:max(0.,abs(fingers[side]-old_gripper[side])-finger_step)
            for side in affected}
        for side in affected:
            if name.startswith('bounded_arm_brake'):
                self.predicted_brake_targets[side]=anchors[side].copy()
            elif self._fresh_goal_update[side]:
                self.predicted_brake_targets[side]=None
                self.arm[side].control_pose=None
            self.gripper_goal[side]=fingers[side]
            takeover=self.gripper_takeover[side]
            if (name=='bounded_arm_brake_controlled_open' and side in finger_sides and
                    takeover.mode=='active' and takeover.input_trigger is not None):
                release_target=float(np.clip((fingers[side]-open_q)/
                                             float(self.config['gripper_closed_joint_rad']-open_q),0,1))
                if takeover.input_trigger>(
                        self.gripper_match_tolerance_rad()/
                        float(self.config['gripper_closed_joint_rad']-open_q)):
                    if takeover.hazard_trigger is None:
                        takeover.hazard_trigger=takeover.input_trigger
                        takeover.hazard_reason=self._prediction_label(problem)
                    takeover.hazard_release_trigger=(
                        release_target if takeover.hazard_release_trigger is None else
                        min(takeover.hazard_release_trigger,release_target))
        for side in affected:
            state=self.arm[side]
            entry=problem[0]
            state.mode='limited' if state.reference is not None else state.mode
            state.limit_reason=('contact pending: ' if info.get('contact_pending') else
                                'predicted actuation limited: ')+self._prediction_label(problem)
            state.component_limits['predicted_actuation']={
                'status':info['reason'],'event':entry,
                'selected_candidate':name,'candidate_safe':safe,
                'brake_risk':remaining or None,
                'arm_stop_anchor_q_rad':(anchors[side].tolist() if
                                         name.startswith('bounded_arm_brake') else None)}
            if state.reference is not None and name.startswith('bounded_arm_brake'):
                sl=slice(0,7) if side=='left' else slice(7,14)
                stop_q=self.scene.arm_qpos()
                stop_q[sl]=anchors[side]
                state.control_pose=self.scene.flange_at(side,stop_q)
                self._absorb_rejected_target(state,accepted_override=state.control_pose)

    def _process_sdk_sample(self,sample,now_ns,info):
        """Keep the existing SDK input path separate from target replay."""
        fresh,new,invalid=self._fresh_sample(sample,now_ns)
        info['new_sdk_sample']=new
        info['sdk_timestamp_status']='fresh' if fresh else invalid
        if not fresh:
            self._invalidate(invalid)
            info['reason']=invalid
        else:
            active=self.cached_sample if not new else sample
            plan_q=self.scene.arm_ctrl()
            if self._pico_active:
                # PICO IK continues from accepted pre-compensation goals, not
                # a still-travelling ctrl with gravity offsets already added.
                for side in SIDES:
                    goal=self.arm[side].goal_q
                    if goal is not None:
                        plan_q[slice(0,7) if side=='left' else slice(7,14)]=goal
            for side in SIDES:
                state=self.arm[side]
                item=active.get(side,{})
                grip=item.get('grip')
                if not isinstance(grip,(int,float)) or not math.isfinite(grip) or not 0<=grip<=1:
                    self._invalidate('invalid '+side+' grip',(side,))
                    continue
                if grip<=self.config['grip_threshold']:
                    self.assist.reset(side, 'grip released; automatic pickup canceled')
                    self.predicted_brake_targets[side]=None
                    if state.mode in ('following','limited','takeover'):
                        state.goal_q=self.scene.arm_ctrl()[slice(0,7) if side=='left' else slice(7,14)].copy()
                    self.gripper_takeover[side]=GripperTakeover()
                    state.reference=None
                    state.grip_reference=None
                    state.anchor_flange=None
                    state.requested_pose=None
                    state.raw_requested_pose=None
                    state.constrained_pose=None
                    state.control_pose=None
                    state.hand_last=None
                    state.component_limits={}
                    state.position_offset_world[:]=0
                    state.position_boundary_hand_delta=None
                    state.rotation_offset_world[:]=0
                    state.rotation_boundary_hand_delta=None
                    state.position_incremental_clutch=False
                    state.rotation_incremental_clutch=False
                    state.ik_info={}
                    state.request_ik_info={}
                    state.mode='ungripped'
                    state.require_release=False
                    state.limit_reason=None
                    continue
                try:
                    assist_action=self.assist.step(side,item.get('trigger'),new) if self.has_gripper and not self.vendor_sim else None
                except Exception as exc:
                    # A malformed model pose or assist calculation must
                    # never terminate the live control/recording loop.
                    # Preserve the established bounded brake and require
                    # a new grip before any further arm motion.
                    reason=f'{side} grasp assist invalid: {type(exc).__name__}: {exc}'
                    self._invalidate(reason,(side,))
                    info.setdefault('grasp_assist_errors',[]).append(reason)
                    continue
                if assist_action is not None and assist_action.reanchor:
                    self._assist_reanchor(side)
                self._update_hand(side,item.get('pose'),new,plan_q,
                                  request_override=(assist_action.request_override
                                                    if assist_action is not None else None))
                if (assist_action is not None and assist_action.gripper_target is not None and
                        state.mode not in ('regrip_required','fault')):
                    self.gripper_goal[side]=assist_action.gripper_target
                if (self.has_gripper and new and state.mode in ('takeover','following','limited') and
                        (assist_action is None or not assist_action.suppress_manual_gripper)):
                    self._update_gripper(side,item.get('trigger'))
                if self.grasp_assist[side].phase=='retry' and state.mode!='regrip_required':
                    state.mode='limited'
                    state.limit_reason='GRASP ASSIST RETRY: '+str(self.grasp_assist[side].reason)
                    state.component_limits['grasp_assist']={
                        'status':'retry','side':side,'reason':self.grasp_assist[side].reason,
                        'instruction':'release trigger fully, move clear, then press again'}
            info['reason']='updated' if new else 'cached_sample'

    def _process_target_replay(self,command,info):
        """Accept saved IK/trigger references; the ordinary servo executes them."""
        if not self.has_gripper:
            raise ValueError('target replay requires the pick scene')
        validated={}
        open_q=float(self.config['gripper_open_joint_rad'])
        closed_q=float(self.config['gripper_closed_joint_rad'])
        for side in SIDES:
            try:
                q=np.asarray(command.arm_goal_rad[side],dtype=float)
                finger=float(command.gripper_goal_rad[side])
                mode=command.source_modes[side]
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError(f'missing or invalid {side} replay target/mode') from exc
            if q.shape!=(7,) or not np.isfinite(q).all():
                raise ValueError(f'{side} replay arm target must be seven finite radians')
            if not math.isfinite(finger) or (not self.vendor_sim and not open_q-1e-9<=finger<=closed_q+1e-9):
                raise ValueError(f'{side} replay gripper target outside configured range')
            if mode not in ('ungripped','takeover','following','limited','regrip_required'):
                raise ValueError(f'{side} unsupported recorded control mode: {mode!r}')
            validated[side]=(q.copy(),finger,mode)
        for side,(q,finger,mode) in validated.items():
            state=self.arm[side]
            was_active=state.mode in ('takeover','following','limited')
            will_be_active=mode in ('takeover','following','limited')
            if will_be_active and not was_active:
                state.held_ctrl=None
                self.predicted_brake_targets[side]=None
            self._fresh_goal_update[side]=bool(will_be_active and
                (state.goal_q is None or np.max(np.abs(q-state.goal_q))>1e-8))
            state.goal_q=q
            state.mode=mode
            if mode=='following':
                state.limit_reason=None
            self.gripper_goal[side]=finger
        info['reason']='target_replay'
        info['sdk_timestamp_status']='not_applicable_target_replay'
        info['target_replay_source_cycle']=command.source_cycle
        info['target_replay_source_modes']=command.source_modes.copy()

    def _process_policy_reference(self,command,info):
        """Policy references enter the same servo and physics tail as live input."""
        if not self.has_gripper:
            raise ValueError('policy reference requires the pick scene')
        validated={}
        open_q=float(self.config['gripper_open_joint_rad'])
        closed_q=float(self.config['gripper_closed_joint_rad'])
        for side in SIDES:
            try:
                q=np.asarray(command.arm_goal_rad[side],dtype=float)
                finger=float(command.gripper_goal_rad[side])
                follow=command.arm_follow[side]
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError(f'missing or invalid {side} policy reference') from exc
            if q.shape!=(7,) or not np.isfinite(q).all():
                raise ValueError(f'{side} policy joint goal must be seven finite radians')
            if (not math.isfinite(finger) or
                    (not self.vendor_sim and command.enforce_operator_gripper_range and
                     not open_q-1e-9<=finger<=closed_q+1e-9)):
                raise ValueError(f'{side} policy gripper goal outside configured range')
            if not isinstance(follow,bool):
                raise ValueError(f'{side} policy arm_follow must be boolean')
            validated[side]=(q.copy(),finger,follow)
        for side,(q,finger,follow) in validated.items():
            state=self.arm[side]
            previous=state.mode
            if follow and previous!='policy_following':
                state.held_ctrl=None
                self.predicted_brake_targets[side]=None
            self._fresh_goal_update[side]=bool(
                state.goal_q is None or np.max(np.abs(q-state.goal_q))>1e-8)
            state.goal_q=q
            state.mode='policy_following' if follow else 'policy_hold'
            if follow:
                state.limit_reason=None
            self.gripper_goal[side]=finger
        info['reason']='policy_reference'
        info['sdk_timestamp_status']='not_applicable_policy_reference'
        info['policy_executor_status']=command.executor_status.copy()

    def _restore_gripper_force_ranges(self):
        for side,bounds in self._base_gripper_force_ranges.items():
            self.scene.model.actuator_forcerange[self.scene.gripper_actuator_ids[side]]=bounds

    def _pico_gripper_force_ranges(self):
        if not self._pico_active:
            return
        for side,bounds in self._base_gripper_force_ranges.items():
            takeover=self.gripper_takeover[side]
            if takeover.mode!='active' or takeover.input_trigger is None:
                # Release/invalid-input hold keeps the last accepted cap.
                continue
            trigger=float(takeover.input_trigger)
            aid=self.scene.gripper_actuator_ids[side]
            self.scene.model.actuator_forcerange[aid]=[bounds[0],bounds[1]*(1.0+0.2*trigger)]

    def _cycle_vendor_sim(self,sample,now_ns):
        """B-only manual path, historical shaped servos, and diagnostic contacts.

        No collision forecast, task gate, grasp latch or tracking-error latch.
        Invalid numbers still stop integration; explicit clutch/reset semantics stay.
        """
        info={'reason':'accepted','sdk_timestamp_status':'not_applicable',
              'new_sdk_sample':False,'predicted_contact':None,'actual_contact':None,
              'fault_event':None,'predicted_actuation':None,'grasp_hold_events':[],
              'predicted_brake_risk':None,'predicted_hold_risk':None,
              'ctrl_delta_rad':0.0,'gripper_ctrl_delta_rad':0.0}
        info['pico_conditioning_version']=1 if self._pico_active else 0
        self.last_info=info;self._fresh_goal_update={s:False for s in SIDES}
        try:
            if self.fault is not None:
                info['reason']=self.fault
                return info
            if isinstance(sample,PolicyReferenceCommand):self._process_policy_reference(sample,info)
            elif isinstance(sample,TargetReplayCommand):self._process_target_replay(sample,info)
            else:self._process_sdk_sample(sample,now_ns,info)
            self._pico_gripper_force_ranges()
            arm,rate=self._servo();fingers=self._gripper_servo()
            if not (np.isfinite(arm).all() and all(math.isfinite(v) for v in fingers.values())):
                raise FloatingPointError('nonfinite actuator target')
            before=self.scene.arm_ctrl();before_fingers={s:self.scene.gripper_ctrl(s) for s in SIDES}
            self._commit_targets(arm,rate,fingers)
            info['gripper_ctrl_delta_rad']=max(abs(fingers[s]-before_fingers[s]) for s in SIDES)
            info['ctrl_delta_rad']=float(np.max(np.abs(arm-before)))
            events=self.scene.step(stop_on_danger=False)
            numeric=[e for e in events or [] if str(e.get('source','')).startswith('numeric')]
            if numeric or not (np.isfinite(self.scene.data.qpos).all() and np.isfinite(self.scene.data.qvel).all()):
                raise FloatingPointError('nonfinite physical state')
            info['actual_contact']=[c for c in self.scene.last_contacts if c['category']=='danger'] or None
            self.last_finite_arm_qpos=self.scene.arm_qpos()
            self.last_finite_gripper_actual={s:self.scene.gripper_actual(s) for s in SIDES}
        except (FloatingPointError,ValueError) as exc:
            self.fault_kind='numeric_actual';self.fault='invalid numerical input/state: '+str(exc)+'; press R'
            info['reason']=self.fault;info['fault_event']={'kind':self.fault_kind,'reason':self.fault}
        info.update(modes=self.modes(),limits={s:self.arm[s].limit_reason for s in SIDES},
                    reference_offsets={s:self.arm[s].reference_offsets for s in SIDES},
                    grasp_assist={s:self.assist.snapshot(s) for s in SIDES},
                    physics_time_s=float(self.scene.data.time),
                    max_actual_joint_speed_rad_s=float(np.max(np.abs(self.scene.arm_qvel()))),
                    max_joint_tracking_error_rad=float(np.max(np.abs(self.scene.arm_ctrl()-self.scene.arm_qpos()))))
        return info

    def cycle(self,sample,now_ns,*,pico_live=False):
        """Shared control path; only live PICO opts into input conditioning."""
        # Only the live MuJoCo PICO call site opts in. Policies, target replay
        # and historical raw-dict replay keep their previous execution path.
        self._pico_active=bool(pico_live and self.vendor_sim and
            self.scene.scene_path.parent.name=='operator_pick_omni_camera_b' and
            not isinstance(sample,(PolicyReferenceCommand,TargetReplayCommand)))
        if not self._pico_active:
            self._restore_gripper_force_ranges()
            if (self.vendor_sim and
                    self.scene.scene_path.parent.name=='operator_pick_omni_camera_b' and
                    isinstance(sample,PolicyReferenceCommand)):
                # Match live PICO at full trigger, using the unchanged load-time
                # base range so policy/PICO switches never compound the boost.
                for side,bounds in self._base_gripper_force_ranges.items():
                    aid=self.scene.gripper_actuator_ids[side]
                    self.scene.model.actuator_forcerange[aid]=[bounds[0],bounds[1]*1.2]
        self._pico_input_now_ns=int(now_ns)
        if self.vendor_sim:
            return self._cycle_vendor_sim(sample,now_ns)
        info={'reason':'accepted','sdk_timestamp_status':'unknown','new_sdk_sample':False,
              'predicted_contact':None,'actual_contact':None,'fault_event':None,
              'predicted_actuation':None,'predicted_brake_risk':None,
              'predicted_hold_risk':None,'ctrl_delta_rad':0.0,
              'gripper_ctrl_delta_rad':0.0,'grasp_hold_events':[]}
        self.last_info=info
        self._fresh_goal_update={side:False for side in SIDES}
        if self.fault:
            info['reason']=self.fault
            before_arm=self.scene.arm_ctrl()
            before_gripper=({side:self.scene.gripper_ctrl(side) for side in SIDES}
                            if self.has_gripper else {})
            self._continue_fault_brake(info)
            info['ctrl_delta_rad']=float(np.max(np.abs(self.scene.arm_ctrl()-before_arm)))
            if self.has_gripper:
                info['gripper_ctrl_delta_rad']=max(
                    abs(self.scene.gripper_ctrl(side)-before_gripper[side]) for side in SIDES)
        else:
            if isinstance(sample,PolicyReferenceCommand):
                self._process_policy_reference(sample,info)
            elif isinstance(sample,TargetReplayCommand):
                self._process_target_replay(sample,info)
            else:
                self._process_sdk_sample(sample,now_ns,info)
            before_arm=self.scene.arm_ctrl()
            before_gripper={side:self.scene.gripper_ctrl(side) for side in SIDES} if self.has_gripper else {}
            proposed_arm,proposed_rate=self._servo()
            proposed_gripper=self._gripper_servo() if self.has_gripper else {}
            if self.has_gripper and hasattr(self.scene,'predict_actuation'):
                self._apply_predicted_actuation(proposed_arm,proposed_rate,proposed_gripper,info)
            else:
                self._commit_targets(proposed_arm,proposed_rate,proposed_gripper)
            info['ctrl_delta_rad']=float(np.max(np.abs(self.scene.arm_ctrl()-before_arm)))
            if self.has_gripper:
                info['gripper_ctrl_delta_rad']=max(abs(self.scene.gripper_ctrl(side)-before_gripper[side])
                                                   for side in SIDES)
        numeric_preflight=(info.get('gravity_compensation_error') or
                           not (np.isfinite(self.scene.data.qpos).all() and
                                np.isfinite(self.scene.data.qvel).all()))
        if numeric_preflight:
            # A failed gravity calculation or nonfinite physical state must
            # not be advanced by another MuJoCo substep.
            event=[{'source':'numeric_actual','sides':list(SIDES),
                    'reason':(str(info['gravity_compensation_error']) if
                              info.get('gravity_compensation_error') else
                              'nonfinite physical state before integration')}]
        elif self.fault and self.has_gripper and self.fault_kind=='actual_contact':
            # The first dangerous contact still stops at its 2 ms substep.
            # Once fault is latched, a bounded holding controller is active;
            # complete each subsequent 10 ms control interval. The scene
            # continues to check nonfinite physics before every substep.
            event=self.scene.step(stop_on_danger=False)
        else:
            event=self.scene.step()
        numeric=[entry for entry in event or [] if entry.get('source')=='numeric_actual']
        if event and self.fault is None:
            contacts=[entry for entry in event if entry.get('source')=='actual_physics']
            if numeric:
                self.fault_kind='numeric_actual'
                self.fault='numerical physics fault: '+str(numeric[0].get('reason','invalid state'))
                if contacts:
                    self.fault+='; concurrent dangerous contact '+ ' / '.join(
                        contacts[0].get('geoms',[]))
                self.fault+='; press R'
            elif contacts:
                entry=contacts[0]
                pair=' / '.join(entry.get('geoms',[]))
                self.fault_kind='actual_contact'
                self.fault=(f'actual dangerous contact {pair} '
                            f'd={entry.get("distance_m",float("nan")):.6g}m '
                            f'F={entry.get("normal_force_N",float("nan")):.6g}N; press R')
            else:
                self.fault_kind='physical_event'
                self.fault='physical fault: '+str(event[0].get('source','unknown'))+'; press R'
            self.fault_snapshot={'kind':self.fault_kind,'reason':self.fault,
                                 'time_s':float(self.scene.data.time),'events':event,
                                 'contacts':contacts,'numeric_events':numeric,
                                 'arm_qpos_rad':self.scene.arm_qpos().tolist(),
                                 'qpos_full_mixed':self.scene.data.qpos.tolist(),
                                 'arm_qvel_rad_s':self.scene.arm_qvel().tolist(),
                                 'qvel_full_mixed':self.scene.data.qvel.tolist(),
                                 'ctrl_rad':self.scene.data.ctrl.tolist()}
            affected=set().union(*(set(entry.get('sides',[])) for entry in contacts)) if contacts else set()
            if not affected:affected=set(SIDES)
            self.fault_snapshot['fault_brake']=self._fault_brake(
                self.fault_kind,affected,contacts)
            info['ctrl_delta_rad']=max(info['ctrl_delta_rad'],float(np.max(np.abs(
                self.scene.arm_ctrl()-np.asarray(self.fault_snapshot['ctrl_rad'])[self.scene.arm_actuator_ids]))))
            for side in SIDES:
                self.arm[side].mode='fault'
                self.arm[side].limit_reason=self.fault
                self.gripper_takeover[side].mode='fault'
            self.assist.reset(reason=self.fault)
            info['actual_contact']=contacts or None
            info['fault_event']=self.fault_snapshot
            info['reason']=self.fault
        elif numeric and self.fault is not None and self.fault_kind!='numeric_actual':
            # A later numeric failure must not be hidden behind the first
            # contact alarm. Freeze integration until an explicit R reset.
            self.fault_kind='numeric_actual'
            self.fault=('numerical physics fault after prior '+self.fault+': '+
                        str(numeric[0].get('reason','invalid state'))+'; press R')
            self.fault_snapshot['kind']=self.fault_kind
            self.fault_snapshot['reason']=self.fault
            self.fault_snapshot['subsequent_numeric_events']=numeric
            for side in SIDES:
                self.arm[side].limit_reason=self.fault
            info['fault_event']=self.fault_snapshot
            info['reason']=self.fault
        elif self.fault is None and np.max(np.abs(self.scene.arm_ctrl()-self.scene.arm_qpos()))>self.config['actual_joint_tracking_fault_rad']:
            ctrl=self.scene.arm_ctrl()
            actual=self.scene.arm_qpos()
            index=int(np.argmax(np.abs(ctrl-actual)))
            side=SIDES[index//7]
            joint=self.scene.joint_names[index]
            error=float(abs(ctrl[index]-actual[index]))
            threshold=float(self.config['actual_joint_tracking_fault_rad'])
            self.fault_kind='tracking_error'
            self.fault=(f'{side} {joint} tracking error {error:.5f}rad '
                        f'> {threshold:.5f}rad; press R')
            self.fault_snapshot={'kind':self.fault_kind,'reason':self.fault,
                                 'time_s':float(self.scene.data.time),'side':side,
                                 'joint':joint,'error_rad':error,'threshold_rad':threshold,
                                 'ctrl_rad':ctrl.tolist(),'arm_qpos_rad':actual.tolist(),
                                 'arm_qvel_rad_s':self.scene.arm_qvel().tolist()}
            self.fault_snapshot['fault_brake']=self._fault_brake(self.fault_kind,(side,))
            for side in SIDES:
                self.arm[side].mode='fault'
                self.arm[side].limit_reason=self.fault
                self.gripper_takeover[side].mode='fault'
            self.assist.reset(reason=self.fault)
            info['fault_event']=self.fault_snapshot
            info['reason']=self.fault
        if (self.fault is None and np.isfinite(self.scene.data.qpos).all() and
                np.isfinite(self.scene.data.qvel).all()):
            self.last_finite_arm_qpos=self.scene.arm_qpos()
            if self.has_gripper:
                self.last_finite_gripper_actual={side:self.scene.gripper_actual(side)
                                                 for side in SIDES}
        info['modes']=self.modes()
        info['grasp_assist']={side:self.assist.snapshot(side) for side in SIDES}
        info['limits']={side:self.arm[side].limit_reason for side in SIDES}
        info['reference_offsets']={side:self.arm[side].reference_offsets for side in SIDES}
        info['physics_time_s']=float(self.scene.data.time)
        info['max_actual_joint_speed_rad_s']=float(np.max(np.abs(self.scene.arm_qvel())))
        info['max_joint_tracking_error_rad']=float(np.max(np.abs(self.scene.arm_ctrl()-self.scene.arm_qpos())))
        return info
