"""Apply the active station grant and physical workcell to the native manual owner."""
import time
from unittest.mock import patch

import numpy as np

from ar5_operator.left_live_sdk import SERVO_PERIOD_S, SERVO_STATUS_MAX_AGE_S, ServoStatusExpired


class _ManualArm:
    def __init__(self, hardware, workspace, receiver):
        self.hardware = hardware
        self.workspace = workspace
        self.receiver = receiver
        self.idle_for_jaw = False
        self.measured = None

    @property
    def side(self):
        return self.hardware.side

    @property
    def address(self):
        return self.hardware.address

    @property
    def following(self):
        return self.hardware.following

    @property
    def last_servo_send_at(self):
        return self.hardware.last_servo_send_at

    def grant(self):
        if not self.receiver.check():
            raise RuntimeError("现场运动许可已撤销")

    def stop(self):
        # A lost operating grant must never block releasing the native SDK.
        self.idle_for_jaw = False
        self.measured = None
        return self.hardware.stop()

    def prepare(self):
        self.grant()
        self.hardware.prepare()
        self.grant()

    def state(self):
        self.idle_for_jaw = False
        self.grant()
        state = self.hardware.state()
        self.workspace.check_pose(state["pose"], "motion")
        if "command_pose" in state:
            self.workspace.check_pose(state["command_pose"], "motion")
        self.grant()
        self.idle_for_jaw = not self.following and (
            state["mode"], state["power"], state["op"]) == ("automatic", "on", "idle")
        return state

    def begin_servo_cycle(self):
        self.measured = None
        self.grant()
        return self.hardware.begin_servo_cycle()

    def check_feedback_age(self, measured):
        now = time.monotonic()
        if (measured["status_after_send_s"] != self.last_servo_send_at
                or not 0 <= now - measured["rt_receive_window"]["host_end_s"] <= SERVO_PERIOD_S
                or not 0 <= now - measured["status_begin_s"] <= SERVO_STATUS_MAX_AGE_S):
            raise RuntimeError("下发前的实测法兰或控制器状态已过期")

    def servo_feedback(self, prechecked=None):
        self.measured = None
        try:
            measured = self.hardware.servo_feedback(prechecked=prechecked)
        except ServoStatusExpired as exc:
            # The native manual loop may re-clutch after its own status timeout.
            # A lost physical readback ends the combined ownership session.
            raise RuntimeError("控制器状态在读取实时反馈前已过期") from exc
        self.workspace.check_pose(measured["command_pose"], "motion")
        joints = np.asarray(measured["rt_joints_rad"], dtype=float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise RuntimeError("遥操缺少同一实时包的有效七轴回读")
        self.grant()
        self.check_feedback_age(measured)
        self.measured = measured
        return measured

    def start_follow(self, measured_pose, *, permit):
        self.idle_for_jaw = False
        self.measured = None
        self.workspace.check_pose(measured_pose, "motion")
        self.grant()

        def allowed():
            # Called repeatedly by the pinned SDK throughout RT acquisition.
            self.grant()
            try:
                return permit()
            finally:
                self.grant()

        # The pinned SDK rereads the flange after startMove and sends it before
        # returning. Validate that exact target as well as the original seed.
        send = self.hardware._send_servo

        def send_anchor(actual_pose):
            self.workspace.check_pose(actual_pose, "motion")
            self.grant()
            return send(actual_pose)

        with patch.object(self.hardware, "_send_servo", send_anchor):
            anchor = self.hardware.start_follow(measured_pose, permit=allowed)
        self.workspace.check_pose(anchor, "motion")
        self.grant()
        return anchor

    def update_follow(self, target, *, permit, changed=True):
        self.workspace.check_pose(target, "motion")
        measured, self.measured = self.measured, None
        if measured is None:
            raise RuntimeError("人工遥操指令缺少本周期的实测法兰和控制器状态")
        self.grant()

        def allowed():
            # Native permit() does final pacing, grip, jaw, button and clock checks.
            try:
                return permit()
            finally:
                self.grant()
                self.check_feedback_age(measured)

        return self.hardware.update_follow(target, permit=allowed, changed=changed)


class _ManualWrist:
    def __init__(self, wrist, arm):
        self.wrist = wrist
        self.arm = arm

    @property
    def NODE_ID(self):
        return self.wrist.NODE_ID

    @property
    def last_sent_raw(self):
        return self.wrist.last_sent_raw

    @property
    def last_feedback(self):
        return self.wrist.last_feedback

    @property
    def feedback_at(self):
        return self.wrist.feedback_at

    def command_position(self, target):
        # Native direct_live just checked an idle flange and then a newer PICO
        # sample. Keep this final authorization free of blocking SDK state reads.
        if self.arm.following or not self.arm.idle_for_jaw:
            raise RuntimeError("腕口动作前未确认左臂停稳及现场工作区")
        self.arm.idle_for_jaw = False
        self.arm.grant()
        feedback = self.wrist.command_position(target)
        if feedback["fault"]:
            raise RuntimeError(f"夹爪回报设备故障 {feedback['fault']}")
        self.arm.grant()
        return feedback


def site_manual_devices(hw, wrist, workspace, receiver):
    arm = _ManualArm(hw, workspace, receiver)
    return arm, _ManualWrist(wrist, arm)
