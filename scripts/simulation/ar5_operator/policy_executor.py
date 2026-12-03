"""Independent 14+2 goal executor for the existing AR5 servo and MuJoCo loop.

No PICO Grip/Trigger or recorded control.modes is accepted here.  The runner
owns enable, action age, bounded hold, hazard rearm, and fault state; the
unchanged DualOperator output path owns gravity, servo, contact and physics.
"""
from dataclasses import dataclass
import math

import numpy as np

from .controller import PolicyReferenceCommand, SIDES


@dataclass(frozen=True)
class PolicyAction:
    """Absolute pre-compensation references in rad: left7, right7, fingers2."""
    arm_goal_rad: np.ndarray
    gripper_goal_rad: np.ndarray


class PolicyExecutor:
    def __init__(self, controller, *, enabled_sides=('left',), action_valid_s=0.12,
                 enforce_operator_reference_bounds=True):
        if not (math.isfinite(action_valid_s) and 0 < action_valid_s <= 1):
            raise ValueError('action_valid_s must be finite and within (0,1]')
        if not isinstance(enforce_operator_reference_bounds, bool):
            raise ValueError('enforce_operator_reference_bounds must be boolean')
        vendor_sim=controller.config.get('simulation_action_policy')=='vendor_limits_only'
        if vendor_sim:
            if tuple(enabled_sides) not in (('left',),SIDES):
                raise ValueError('B execution supports left-only or both arms')
        elif set(enabled_sides) != {'left'}:
            raise ValueError('this validation permits only the left arm enabled')
        self.controller = controller
        self.scene = controller.scene
        if not controller.has_gripper:
            raise ValueError('policy executor requires the physical pick scene')
        self.valid_ns = round(action_valid_s * 1e9)
        self.vendor_sim=controller.config.get('simulation_action_policy')=='vendor_limits_only'
        self.enforce_operator_reference_bounds = enforce_operator_reference_bounds and not self.vendor_sim
        self.enabled = {side: side in enabled_sides for side in SIDES}
        measured = self.scene.arm_qpos()
        self.hold_q = {'left': measured[:7].copy(), 'right': measured[7:].copy()}
        self.finger_hold = {side: float(controller.gripper_goal[side]) for side in SIDES}
        self.status = {side: ('not_started' if self.enabled[side] else 'hold_disabled')
                       for side in SIDES}
        self.action = None
        self.action_stamp_ns = None
        self.last_tick_ns = None
        self.takeover_pending = False
        self.epoch = 0
        self.hazard_limit_rad = {side: None for side in SIDES}
        self.last_reject_reason = None

    def begin(self, now_ns):
        """Explicit strategy start/restart; anchor one hold cycle before follow."""
        if not isinstance(now_ns, int) or now_ns < 0:
            raise ValueError('begin requires a nonnegative monotonic timestamp')
        if self.controller.fault is not None:
            raise ValueError('physical fault requires the existing full R reset')
        self.epoch += 1
        measured = self.scene.arm_qpos()
        for side, sl in (('left', slice(0, 7)), ('right', slice(7, 14))):
            self.hold_q[side] = measured[sl].copy()
            if self.enabled[side]:
                self.status[side] = 'takeover'
        self.action = None
        self.action_stamp_ns = None
        self.takeover_pending = True
        self.last_reject_reason = None

    def _enter_hold(self, state, reason):
        measured = self.scene.arm_qpos()
        for side, sl in (('left', slice(0, 7)), ('right', slice(7, 14))):
            if self.enabled[side]:
                self.hold_q[side] = measured[sl].copy()
                self.status[side] = state
        self.action = None
        self.action_stamp_ns = None
        self.last_reject_reason = reason

    def stop(self):
        """Fixed measured arm anchor with bounded servo; preserve finger target."""
        self._enter_hold('stopped', 'explicit policy stop')

    def submit(self, action, now_ns):
        """Accept one fresh action; invalid values latch hold until begin()."""
        if not isinstance(now_ns, int) or now_ns < 0:
            self._enter_hold('invalid', 'invalid policy timestamp')
            return False
        if self.controller.fault is not None:
            self.status = {side: 'fault' for side in SIDES}
            self.last_reject_reason = self.controller.fault
            return False
        if self.status['left'] not in ('takeover', 'following'):
            self.last_reject_reason = 'explicit begin required after stop/expiry/invalid'
            return False
        if self.action_stamp_ns is not None and now_ns <= self.action_stamp_ns:
            self._enter_hold('invalid', 'nonincreasing policy action timestamp')
            return False
        try:
            arm = np.asarray(action.arm_goal_rad, dtype=float)
            finger = np.asarray(action.gripper_goal_rad, dtype=float)
        except (AttributeError, TypeError, ValueError):
            self._enter_hold('invalid', 'missing or nonnumeric 14+2 policy action')
            return False
        if arm.shape != (14,) or finger.shape != (2,) or not (
                np.isfinite(arm).all() and np.isfinite(finger).all()):
            self._enter_hold('invalid', 'nonfinite or wrong-shaped 14+2 policy action')
            return False
        if self.enforce_operator_reference_bounds:
            if np.any(arm < self.scene.lower - 1e-9) or np.any(arm > self.scene.upper + 1e-9):
                self._enter_hold('invalid', 'policy joint target outside work margin')
                return False
            open_q = float(self.controller.config['gripper_open_joint_rad'])
            closed_q = float(self.controller.config['gripper_closed_joint_rad'])
            if np.any(finger < open_q - 1e-9) or np.any(finger > closed_q + 1e-9):
                self._enter_hold('invalid', 'policy gripper target outside configured range')
                return False
        self.action = PolicyAction(arm.copy(), finger.copy())
        self.action_stamp_ns = now_ns
        return True

    def rearm_gripper(self, side, requested_target_rad):
        """Explicit supervisor action after opening to the latched safe target."""
        if (side not in SIDES or not self.enabled[side] or
                self.controller.fault is not None or
                self.status[side] != 'following' or
                self.hazard_limit_rad[side] is None or self.action is None):
            return False
        safe = self.hazard_limit_rad[side]
        if not math.isfinite(requested_target_rad) or requested_target_rad > safe + 1e-9:
            return False
        action_target = float(self.action.gripper_goal_rad[SIDES.index(side)])
        if abs(action_target-requested_target_rad) > 1e-9 or action_target > safe + 1e-9:
            return False
        actual = float(self.scene.gripper_actual(side))
        if not math.isfinite(actual) or actual > action_target + 1e-2:
            return False
        current = {s: self.scene.gripper_ctrl(s) for s in SIDES}
        if self.scene.predict_actuation(self.scene.arm_ctrl(), current):
            return False
        self.hazard_limit_rad[side] = None
        return True

    def _tick_vendor_sim(self,now_ns):
        if not isinstance(now_ns,int) or now_ns<0 or (self.last_tick_ns is not None and now_ns<=self.last_tick_ns):
            raise ValueError('policy tick clock must increase monotonically')
        if self.status['left']=='not_started':
            raise ValueError('explicit begin required before policy tick')
        self.last_tick_ns=now_ns
        follow=self.action is not None and self.status['left'] in ('takeover','following')
        arms={};fingers=self.finger_hold.copy()
        for i,side in enumerate(SIDES):
            active=follow and self.enabled[side]
            arms[side]=(self.action.arm_goal_rad[7*i:7*i+7].copy() if active else self.hold_q[side].copy())
            if active:
                fingers[side]=float(self.action.gripper_goal_rad[i])
                self.status[side]='following'
        self.takeover_pending=False
        info=self.controller.cycle(PolicyReferenceCommand(arms,fingers,
            {s:follow and self.enabled[s] for s in SIDES},self.status.copy(),False),now_ns)
        self.finger_hold={s:float(self.controller.gripper_goal[s]) for s in SIDES}
        if self.controller.fault is not None:
            self.status={s:'fault' for s in SIDES};self.last_reject_reason=self.controller.fault
        info['policy_executor']={'status':self.status.copy(),'enabled':self.enabled.copy(),
            'epoch':self.epoch,'action_age_s':((now_ns-self.action_stamp_ns)*1e-9 if self.action_stamp_ns is not None else None),
            'hazard_limit_rad':{s:None for s in SIDES},'reject_reason':self.last_reject_reason}
        return info

    def tick(self, now_ns):
        """One 100 Hz controller and five 500 Hz physics steps."""
        if self.vendor_sim:
            return self._tick_vendor_sim(now_ns)
        if not isinstance(now_ns, int) or now_ns < 0 or (
                self.last_tick_ns is not None and now_ns <= self.last_tick_ns):
            raise ValueError('policy tick clock must increase monotonically')
        if self.status['left'] == 'not_started':
            raise ValueError('explicit begin required before policy tick')
        self.last_tick_ns = now_ns
        if (self.action is not None and self.action_stamp_ns is not None and
                now_ns - self.action_stamp_ns > self.valid_ns):
            self._enter_hold('expired', 'policy action expired')
        takeover_now = self.takeover_pending
        follow = (self.action is not None and self.status['left'] == 'following'
                  and not takeover_now)
        self.takeover_pending = False
        arm_goals = {'left': (self.action.arm_goal_rad[:7].copy() if follow
                              else self.hold_q['left'].copy()),
                     'right': self.hold_q['right'].copy()}
        finger_goals = self.finger_hold.copy()
        if follow:
            proposed = float(self.action.gripper_goal_rad[0])
            safe = self.hazard_limit_rad['left']
            finger_goals['left'] = min(proposed, safe) if safe is not None else proposed
        if self.enforce_operator_reference_bounds:
            # Preserve the established four-field command for replay/stubs.
            command = PolicyReferenceCommand(arm_goals, finger_goals,
                {'left': follow, 'right': False}, self.status.copy())
        else:
            command = PolicyReferenceCommand(arm_goals, finger_goals,
                {'left': follow, 'right': False}, self.status.copy(), False)
        info = self.controller.cycle(command, now_ns)
        if takeover_now and self.action is not None and self.controller.fault is None:
            self.status['left'] = 'following'
        self.finger_hold['left'] = float(self.controller.gripper_goal['left'])
        self.finger_hold['right'] = float(self.controller.gripper_goal['right'])
        for event in info.get('predicted_actuation') or []:
            for side in SIDES:
                if (side in event.get('sides', []) and any(
                        '_finger_pad_' in geom for geom in event.get('geoms', []))):
                    value = float(self.controller.gripper_goal[side])
                    old = self.hazard_limit_rad[side]
                    self.hazard_limit_rad[side] = value if old is None else min(old, value)
        if self.controller.fault is not None:
            self.status = {side: 'fault' for side in SIDES}
            self.last_reject_reason = self.controller.fault
        info['policy_executor'] = {'status': self.status.copy(),
            'enabled': self.enabled.copy(), 'epoch': self.epoch,
            'action_age_s': ((now_ns - self.action_stamp_ns) * 1e-9
                             if self.action_stamp_ns is not None else None),
            'hazard_limit_rad': self.hazard_limit_rad.copy(),
            'reject_reason': self.last_reject_reason}
        return info
