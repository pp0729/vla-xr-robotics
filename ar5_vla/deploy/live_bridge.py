"""Supervised left-AR5 policy execution inside the field's single-owner process."""
import math
import time
from contextlib import ExitStack
import numpy as np
from meshcat.transformations import rotation_matrix
from operator_handoff import ModelToManual
from workspace_guard_vla import WorkspaceViolation
from live_protocol import MAX_AGE_S as MAX_PLAN_AGE_S, ObservationExpired

# Existing field modules, imported using the original bounded XR launcher's path.
from ar5_operator.direct_live import engagement_goal
from ar5_operator.frames import read_hand
from ar5_operator.hand_follow import HandFollow
from ar5_operator.left_live_sdk import (
    ANCHOR_ANGLE_TOL_RAD, ANCHOR_POSITION_TOL_M, SERVO_PERIOD_S,
    SERVO_STATUS_MAX_AGE_S, pose_difference, transform,
)
from ar5_operator.left_pico import PicoUnavailable
from ar5_operator.workspace_guard import blocked_direction


STEP_S = 1. / 15.
PREFIX = 4
MAX_PLAN_WAIT_S = 1.5  # robot stays at its last submitted target while waiting
OPEN, CLOSED = 255, 0


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked_goal(workspace, pose, phase, source):
    pose = transform(pose)
    try:
        result = workspace.check_pose(pose, phase)
    except WorkspaceViolation as exc:
        raise WorkspaceViolation(f"{source}：{exc}") from exc
    if result is not None and not bool(result):
        raise RuntimeError(f"位置不符合本任务范围：{phase}")
    return pose


def apply_base_increment(anchor, row):
    goal = anchor.copy()
    goal[:3, 3] += row[:3]
    rotvec = row[3:6]
    angle = math.hypot(*rotvec)
    if angle:
        delta = rotation_matrix(angle, rotvec / angle)
        goal[:3, :3] = delta[:3, :3] @ anchor[:3, :3]
    return transform(goal)


def validate_plan(response, after_ns, previous_seq):
    now = time.monotonic_ns()
    cap, received, seq = (response[k] for k in ("oldest_capture_ns", "received_ns", "seq"))
    require(after_ns <= cap <= received <= now, "预测和当前三路画面时序不符，已停止")
    require(isinstance(seq, int) and seq > previous_seq, "命令引用了重复或倒序画面")
    actions = np.asarray(response["actions"], dtype=float)
    require(actions.shape == (16, 7) and np.isfinite(actions).all(), "预测维数错误或含非有限值")
    if now - cap > MAX_PLAN_AGE_S * 1e9:
        raise ObservationExpired(f"第 {seq} 组画面在接收预测后已过期")
    # Native HandFollow paces the targets that actually reach the real-time stream.
    return seq, cap * 1e-9, actions[:PREFIX].copy()


class Lease:
    def __init__(self, pico, config, *, takeover=False):
        self.pico = pico
        self.threshold = float(config["grip_threshold"])
        self.max_age = float(config["sdk_stall_limit_s"])
        self.epoch = None
        self.takeover = takeover

    def arm(self):
        if self.takeover:
            print("左臂策略就绪。松开 X、Y，先完全松开、再握住左侧握把，从当前姿势运行。"
                  "运行中保持侧握，单独按住左 Y 直到提示人工接管。", flush=True)
        else:
            print("左臂策略就绪。将从左臂当前姿势接管。保持左爪空且张开；先完全松开、再持续握住左侧握把。松手即结束。", flush=True)
        release_epoch = None
        release_stamp = None
        while True:
            try:
                packet = self.pico.get(None)
            except PicoUnavailable:
                packet = None
            if packet is None:
                release_epoch = None
            else:
                sample, sampled_at, epoch = packet
                if 0 <= time.monotonic() - sampled_at <= self.max_age:
                    if sample["left"]["grip"] <= self.threshold:
                        release_epoch, release_stamp = epoch, sample["timestamp_ns"]
                    elif epoch == release_epoch and sample["timestamp_ns"] > release_stamp:
                        self.epoch = epoch
                        self.check()
                        return
            time.sleep(.005)

    def check(self):
        packet = self.pico.get(self.epoch)
        require(packet is not None, "左侧握把数据中断")
        sample, sampled_at, epoch = packet
        left = sample["left"]
        require(self.epoch is not None and epoch == self.epoch and left["grip"] > self.threshold
                and 0 <= time.monotonic() - sampled_at <= self.max_age,
                "握把已松或过期，结束本次运行")
        if self.takeover and left["lock_pose"] and not left["lock_wrist"]:
            raise ModelToManual("操作者按住左 Y 请求接管")
        require(not (left["lock_pose"] or left["lock_wrist"]), "左手保持按钮已按下，结束本次运行")
        return packet

    def permit(self):
        self.check()
        return True


class Servo:
    """Keep the recorded 15 Hz incremental semantics separate from the native RT pacing."""
    def __init__(self, hw, ctl, profile, workspace, lease, emit, *, site_control=False):
        self.hw, self.ctl, self.workspace, self.lease, self.emit = hw, ctl, workspace, lease, emit
        self.site_control = site_control
        self.offset = np.asarray(profile.get("grasp_center_in_flange_mm", [0., 0., 0.])) * .001
        self.axes = profile["base_from_station_rotation"]
        self.previous = None
        self.shaper = None
        self.last_seq = -1
        self.first_motion_reported = False
        self.frame_age_deadline = math.inf
        self.refresh_deadline = None

    def check_frame_age(self):
        if time.monotonic() > self.frame_age_deadline:
            raise ObservationExpired("模型动作引用的三路画面已过期")

    def check_clock(self):
        self.lease.check()
        self.check_frame_age()
        return True

    def acquire(self, parked):
        self.lease.check()
        idle = self.idle()
        self.same_idle(parked, idle)
        # Native method checks wrist/tool/base frames, same-packet FK and fresh RT,
        # and sends its own measured first target before exposing the stream.
        self.previous = self.hw.start_follow(idle["pose"], permit=self.lease.permit)
        checked_goal(self.workspace, self.previous, "motion", "接管时的实测法兰")
        permission = self.lease.check()
        if self.site_control:
            # HandFollow.command operates on flange targets; only its initializer
            # needs this reference. No hand input is read or synthesized in site mode.
            from ar5_operator.frames import HandPose, quaternion
            hand = HandPose(self.previous[:3, 3].copy(), quaternion(self.previous))
            stamp = None
        else:
            sample = permission[0]
            hand = read_hand(sample["left"]["pose"], self.ctl.scene.mapping, strict_unit=False)
            stamp = sample["timestamp_ns"]
        self.shaper = HandFollow(hand, self.previous, self.axes, grasp_center_m=self.offset,
                                 stamp_ns=stamp)
        self.engagement_s = self.hw.last_servo_send_at
        # Only the command shaper uses the true hand-pose seed. Subsequent goals are
        # already in base/flange coordinates; XR hand deltas are never synthesized.
        self.read_lead = SERVO_PERIOD_S / 2

    def idle(self):
        require(not self.hw.following, "CAN 交接要求左臂先退出 ServoL")
        state = self.hw.state()
        require(state["op"] == "idle" and state["mode"] == "automatic" and state["power"] == "on",
                "左臂控制器未处于自动、上电且空闲状态")
        checked_goal(self.workspace, state["pose"], "motion", "空闲时的实测法兰")
        self.lease.check()
        return state

    @staticmethod
    def same_idle(reference, current):
        distance, angle = pose_difference(reference["pose"], current["pose"])
        joints = float(np.max(np.abs(np.asarray(reference["q"]) - current["q"])))
        require(distance <= ANCHOR_POSITION_TOL_M and max(angle, joints) <= ANCHOR_ANGLE_TOL_RAD,
                "停臂交接期间左臂位姿发生变化")

    def park(self):
        self.hw.stop()
        self.previous = self.shaper = None
        self.frame_age_deadline = math.inf
        return self.idle()

    def tick(self, goal, *, model_step=False):
        self.check_clock()
        last = self.hw.last_servo_send_at
        deadline = last + SERVO_PERIOD_S
        status = self.hw.begin_servo_cycle()
        self.check_clock()
        delay = deadline - self.read_lead - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        began = time.monotonic()
        measured = self.hw.servo_feedback(prechecked=status)
        feedback = measured["command_pose"]
        stamp = measured["rt_receive_window"]["host_end_s"]

        def require_current_feedback():
            at = time.monotonic()
            require(measured["status_after_send_s"] == last
                    and 0 <= at - stamp <= SERVO_PERIOD_S
                    and 0 <= at - measured["status_begin_s"] <= SERVO_STATUS_MAX_AGE_S,
                    "发送前控制器状态或实时法兰反馈已过期")

        require_current_feedback()
        self.check_clock()
        checked_goal(self.workspace, feedback, "motion", "跟随时的实测法兰")
        shaped_goal = engagement_goal(self.previous, goal, self.offset, deadline-self.engagement_s)
        target = self.shaper.command(shaped_goal, self.previous, feedback, stamp, time.monotonic(), SERVO_PERIOD_S)
        checked_goal(self.workspace, target, "motion", "待发送平滑目标")
        joints = np.asarray(measured["rt_joints_rad"], dtype=float)
        require(joints.shape == (7,) and np.isfinite(joints).all(), "缺少同一 RT 包的七轴反馈")
        reason = blocked_direction(joints, feedback, target)
        require(not reason, f"左臂工作空间保护：{reason}")

        def permit():
            prepared = time.monotonic()
            self.read_lead = min(.8 * SERVO_PERIOD_S, max(.002, .8*self.read_lead + .2*(prepared-began+.0005)))
            delay = deadline - prepared
            if delay > 0:
                time.sleep(delay)
            try:
                self.lease.check()
            finally:
                # A hardware timestamp can expire while reading PICO. Report
                # that failure even if the same read requested a transfer.
                require_current_feedback()
            self.check_frame_age()
            return True

        prev = self.previous
        changed = not np.allclose(target, prev, atol=1e-12, rtol=0)
        self.hw.update_follow(target, changed=changed, permit=permit)
        self.previous = target.copy()
        self.shaper.record_sent(prev, target, last, self.hw.last_servo_send_at)
        if model_step and changed and not self.first_motion_reported:
            self.first_motion_reported = True
            self.emit("vla_first_motion_target", frame_sequence=self.last_seq,
                      previous_flange=prev.tolist(), submitted_flange=target.tolist())
            print("左臂 SDK 已接收第一个改变位置或朝向的模型目标。", flush=True)


    def request(self, planner):
        def check_wait():
            if self.refresh_deadline is not None:
                require(time.monotonic() < self.refresh_deadline, "持续未取得可执行的新画面预测，结束本轮")

        check_wait()
        after = time.monotonic_ns()
        future = planner.request(after)
        while not future.done():
            self.lease.check()
            check_wait()
            require(time.monotonic_ns() - after < MAX_PLAN_WAIT_S * 1e9, "未能及时取得新的三路画面预测")
            if self.hw.following:
                self.tick(self.previous)
            else:
                time.sleep(.004)
        self.lease.check()
        check_wait()
        seq, cap_s, actions = validate_plan(future.result(), after, self.last_seq)
        self.last_seq = seq
        self.emit("vla_plan", frame_sequence=seq, camera_age_ms=(time.monotonic()-cap_s)*1000,
                  prefix=actions.tolist())
        return cap_s, actions

    def move_row(self, row, cap_s, index, start):
        first_tick = True
        anchor = self.previous.copy()
        # Each model increment occupies its own nominal interval. Interpolate toward
        # it, discard any residual from native shaping at the interval boundary,
        # and anchor the next increment at the last target actually submitted.
        interval_start = start + index * STEP_S
        interval_end = interval_start + STEP_S
        while self.hw.last_servo_send_at < interval_end - 1.e-6:
            require(time.monotonic() <= interval_end + SERVO_PERIOD_S, "ServoL 错过动作时间窗")
            fraction = np.clip((self.hw.last_servo_send_at + SERVO_PERIOD_S - interval_start) / STEP_S, 0., 1.)
            # Enforce the initial 350 ms budget at the actual SDK send, even
            # if a blocking status read consumed the remainder after polling.
            slots = 0 if first_tick and index == 0 else index + 1
            self.frame_age_deadline = cap_s + MAX_PLAN_AGE_S + slots * STEP_S
            self.tick(apply_base_increment(anchor, row * fraction), model_step=True)
            first_tick = False
        self.frame_age_deadline = math.inf


def jaw_target(row):
    # The training labels and evaluation decode absolute open/closed targets.
    return OPEN if row[6] >= .5 else CLOSED


def command_parked_jaw(wrist, servo, planner, parked, last_target, cap_s, index, row):
    # The field wrist transport is synchronous and shares ownership with ServoL.
    servo.same_idle(parked, servo.idle())
    deadline = cap_s + index * STEP_S + MAX_PLAN_AGE_S
    if time.monotonic() > deadline:
        # A blocking park can outlive the originating image. Replace the expired
        # action with the current one; the two predictions need not agree.
        old_seq = servo.last_seq
        cap_s, rows = servo.request(planner)
        index, row = 0, rows[0]
        deadline = cap_s + MAX_PLAN_AGE_S
        servo.emit("vla_gripper_plan_refreshed", expired_sequence=old_seq,
                   frame_sequence=servo.last_seq)
        servo.same_idle(parked, servo.idle())

    target = jaw_target(row)
    if target == last_target:
        return last_target

    servo.lease.check()
    if time.monotonic() > deadline:
        raise ObservationExpired("发送夹爪指令前画面已过期")
    # The native method checks the CAN transaction and device fault byte.
    # An immediate reply may still report the opening from the previous command.
    feedback = wrist.command_position(target)
    servo.emit("vla_gripper_command_reply", frame_sequence=servo.last_seq,
               step=index + 1, model_open_fraction=float(row[6]), target_raw=target,
               feedback=feedback)
    require(feedback["fault"] == 0,
            f"腕口回报设备故障。目标开度 {target}，回包 {feedback}")
    servo.lease.check()
    if feedback["status"] == 3:
        servo.emit("vla_gripper_slip", frame_sequence=servo.last_seq,
                   target_raw=target, feedback=feedback)
        print("夹爪回报物体滑落，下一步由模型根据新画面决定。", flush=True)
    name = "张爪" if target == OPEN else "闭爪"
    print(f"模型{name}，已收到腕口回包（实际开度 {feedback['opening_raw']}，"
          f"状态 {feedback['status']}）。", flush=True)
    return target


def run_session(ctl, hw, wrist, pico, profile, emit, planner, workspace, *, site_permit=None,
                takeover=False, active_site_lease=None):
    require(hw.side == "left" and hw.address == "__AR5_LEFT_ADDRESS__"
            and wrist is not None and wrist.NODE_ID == 1
            and ctl.vendor_sim and ctl.scene.mapping.verified, "左臂设备、腕口或工位配置不符")
    hw.prepare()
    require(site_permit is None or active_site_lease is None, "现场运动许可来源重复")
    lease = active_site_lease if active_site_lease is not None else site_permit
    site_control = lease is not None
    if not site_control:
        lease = Lease(pico, ctl.config, takeover=takeover)
    servo = Servo(hw, ctl, profile, workspace, lease, emit, site_control=site_control)

    def read_anchor(stage):
        require(not hw.following, "接管前左臂须停稳")
        state = hw.state()
        require((state["mode"], state["power"], state["op"]) == ("automatic", "on", "idle"),
                "左臂未确认自动、上电且空闲")
        pose = transform(state["pose"])
        emit("vla_start_readback", stage=stage, flange_in_base=pose.tolist(),
             joints_rad=np.asarray(state["q"], dtype=float).tolist())
        checked_goal(workspace, pose, "motion", stage)
        return state

    resources = ExitStack()
    try:
        read_anchor("等待运动许可前的实测法兰")
        if site_permit is not None:
            resources.enter_context(site_permit)
            print("左臂已就绪。等待现场先回报停止，再由现场发出本轮新的启动许可。", flush=True)
        if active_site_lease is None:
            lease.arm()
        lease.check()
        parked = read_anchor("取得本轮运动许可后的实测法兰")
        lease.check()
        last_target = None
        while True:
            try:
                cap_s, rows = servo.request(planner)
                start = time.monotonic()
                for i, row in enumerate(rows):
                    if parked is not None or jaw_target(row) != last_target:
                        # The first target, a jaw change, and re-entry following
                        # an expired chunk all use the same parked handoff.
                        if parked is None:
                            parked = servo.park()
                        target = command_parked_jaw(wrist, servo, planner, parked,
                                                    last_target, cap_s, i, row)
                        servo.acquire(parked)
                        parked = None
                        if last_target != target:
                            servo.refresh_deadline = None
                        last_target = target
                        break
                    servo.move_row(row, cap_s, i, start)
                    servo.refresh_deadline = None
            except ObservationExpired as exc:
                if parked is None:
                    parked = servo.park()
                else:
                    servo.same_idle(parked, servo.idle())
                if servo.refresh_deadline is None:
                    servo.refresh_deadline = time.monotonic() + MAX_PLAN_WAIT_S
                emit("vla_observation_discarded", reason=str(exc),
                     last_accepted_sequence=servo.last_seq)
    finally:
        try:
            hw.stop()
        finally:
            try:
                planner.cancel()
            finally:
                resources.close()
