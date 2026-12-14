"""Switch command ownership between the live policy and the workstation's PICO runner."""
import time
from concurrent.futures import wait


class ModelToManual(Exception):
    """The operator requested PICO control while holding a valid model lease."""


class ManualToModel(Exception):
    """The operator requested a new model engagement from manual control."""


class ManualInput:
    """Pass native input through, reserving a deliberate X+Y chord for handing back."""

    def __init__(self, pico, config):
        self.pico = pico
        self.threshold = float(config["grip_threshold"])
        self.max_age = float(config["sdk_stall_limit_s"])
        self.epoch = None
        self.neutral_stamp = None

    def diagnostics(self):
        return self.pico.diagnostics()

    def get(self, lease=None):
        packet = self.pico.get(lease)
        if lease != self.epoch or lease is None:
            self.epoch = lease
            self.neutral_stamp = None
        if lease is None or packet is None:
            return packet
        sample, sampled_at, epoch = packet
        left = sample["left"]
        if (epoch != lease or left["grip"] <= self.threshold
                or not 0 <= time.monotonic() - sampled_at <= self.max_age):
            self.neutral_stamp = None
            return packet
        x, y = left["lock_wrist"], left["lock_pose"]
        stamp = sample["timestamp_ns"]
        if not x and not y:
            self.neutral_stamp = stamp
        elif x and y and self.neutral_stamp is not None and stamp > self.neutral_stamp:
            raise ManualToModel(stamp)
        return packet


def confirm_idle(hw):
    if hw.following:
        raise RuntimeError("交接时左臂仍在跟随，未移交控制权")
    state = hw.state()
    if (state["mode"], state["power"], state["op"]) != ("automatic", "on", "idle"):
        raise RuntimeError("交接时左臂未回报自动、已上电、空闲，未移交控制权")


class SiteControlInput:
    """The site owns the motion grant. PICO stays online as an intervention input."""

    def __init__(self, receiver, pico, config):
        self.receiver, self.pico = receiver, pico
        self.threshold = float(config["grip_threshold"])
        self.max_age = float(config["sdk_stall_limit_s"])

    def diagnostics(self):
        return self.pico.diagnostics()

    def get(self, lease=None):
        from ar5_operator.left_pico import PicoUnavailable

        # Read the site last, including after a native polling exception. A
        # grant withdrawal takes precedence over a button or ordinary release.
        try:
            packet = self.pico.get(lease)
        except PicoUnavailable as exc:
            # The native manual controller normally waits for the next clutch
            # after a tracking gap. Here PICO is also the supervision channel.
            raise RuntimeError(f"无法使用 PICO 接管：{exc}") from exc
        finally:
            if not self.receiver.check():
                raise RuntimeError("现场运动许可已撤销")
        if packet is None or not 0 <= time.monotonic() - packet[1] <= self.max_age:
            raise RuntimeError("PICO 无新鲜读数，无法接管")
        return packet

    def check(self):
        sample, _, _ = self.get()
        hand = sample["left"]
        if hand["grip"] > self.threshold and hand["lock_pose"] and not hand["lock_wrist"]:
            raise ModelToManual("操作者握住侧握并按住左 Y 请求接管")
        return True

    permit = check

    def wait_for_release(self, hw, deadline, *, after_stamp=None, pending=None):
        """Stay idle, consume all site edges, and discard an earlier policy generation."""
        drain_deadline = time.monotonic() + 1.5
        next_idle_check = 0.
        while time.monotonic() < deadline:
            if time.monotonic() >= next_idle_check:
                confirm_idle(hw)
                next_idle_check = time.monotonic() + .1
            sample, _, _ = self.get()
            hand = sample["left"]
            released = (hand["grip"] <= self.threshold and not hand["lock_wrist"]
                        and not hand["lock_pose"])
            if pending is not None and not pending.done():
                if time.monotonic() >= drain_deadline:
                    raise TimeoutError("上一轮模型请求仍未结束，左臂保持空闲")
            elif released and (after_stamp is None or sample["timestamp_ns"] > after_stamp):
                return
            time.sleep(.005)
        raise TimeoutError("等待交接时本次工位会话已结束")


def run_supervised(ctl, hw, wrist, pico, profile, record, planner, workspace, duration,
                   *, run_policy, run_manual, native_emit, site_control=None):
    """Serialize model and manual control of the same arm and wrist."""
    deadline = time.monotonic() + duration
    active_hw, active_wrist, manual_pico = hw, wrist, pico
    policy_options = dict(takeover=True)
    if site_control is not None:
        from site_manual import site_manual_devices
        active_hw, active_wrist = site_manual_devices(hw, wrist, workspace, site_control.receiver)
        manual_pico = site_control
        policy_options = dict(active_site_lease=site_control)
        site_control.wait_for_release(active_hw, deadline)
        print("GR00T 自主运行，左侧握把可以松开。需要人工接管时，握住左侧握把并单独按住 Y。", flush=True)
    while time.monotonic() < deadline:
        try:
            return run_policy(ctl, active_hw, active_wrist, pico, profile, record, planner, workspace,
                              **policy_options)
        except ModelToManual:
            # run_policy has already completed hw.stop() and planner.cancel().
            # A stop/cleanup failure propagates instead of entering this branch.
            pass
        confirm_idle(active_hw)
        if site_control is not None:
            site_control.get()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        last_jaw = wrist.last_sent_raw
        record("control_handoff", source="model", destination="manual",
               last_wrist_target_raw=last_jaw)
        print("已切换到 PICO 遥操。先松开左侧握把和 Y。用食指设好夹爪开度，再握侧握把。"
              "若正夹着物体，请先扣住食指扳机以保持闭爪。", flush=True)
        print("遥操时松开侧握可停住左臂。要交回模型，在侧握期间先放开 X 和 Y，"
              "再同时按住 X 和 Y，等终端确认。", flush=True)
        manual_input = ManualInput(manual_pico, ctl.config)
        try:
            try:
                return run_manual(ctl, active_hw, active_wrist, manual_input, profile,
                                  native_emit, remaining)
            finally:
                hw.stop()
        except ManualToModel as request:
            handback_stamp = request.args[0] if site_control is not None else None
        confirm_idle(active_hw)
        # An inference that was in flight when the model relinquished control
        # can finish in the background during teleop. Its result is never read.
        prior = planner.future
        if site_control is not None:
            print("收到交回请求，左臂已停稳。松开左侧握把和 X、Y，GR00T 将根据新画面继续。", flush=True)
            site_control.wait_for_release(active_hw, deadline,
                                          after_stamp=handback_stamp, pending=prior)
        elif prior is not None and not prior.done():
            wait([prior], timeout=max(0., min(1.5, deadline - time.monotonic())))
            if not prior.done():
                raise TimeoutError("上一轮模型请求仍未结束，左臂保持空闲")
        if time.monotonic() >= deadline:
            break
        record("control_handoff", source="manual", destination="model",
               last_wrist_target_raw=wrist.last_sent_raw)
        if site_control is not None:
            print("已交回 GR00T。保持侧握松开即可自主运行。", flush=True)
        else:
            print("已交回 GR00T。松开左侧握把和 X、Y，再握侧握把。模型将根据新画面继续。", flush=True)
    return "session_time_limit"


def run_site_supervised(ctl, hw, wrist, pico, profile, record, planner, workspace, duration,
                        *, run_policy, run_manual, native_emit, receiver):
    """Keep the real independent site grant across every ownership transfer."""
    start = time.monotonic()
    confirm_idle(hw)
    with receiver:
        print("左臂已就绪。保持 PICO 侧握松开，等待现场停止状态和本轮启动许可。", flush=True)
        receiver.arm()
        control = SiteControlInput(receiver, pico, ctl.config)
        return run_supervised(ctl, hw, wrist, pico, profile, record, planner, workspace,
                              duration - (time.monotonic() - start), run_policy=run_policy,
                              run_manual=run_manual, native_emit=native_emit, site_control=control)
