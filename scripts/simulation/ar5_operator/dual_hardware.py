"""Paired hardware session. Both SDKs stay in separate OS processes."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import multiprocessing as mp
from multiprocessing.reduction import DupFd
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np

from .dual_channels import ChannelAudit, require_separate, remaining_channels
from .left_live_sdk import LeftSDK
from .left_pico import PicoUnavailable, Released

SIDES = ("left", "right")
WORKER_LIMIT_S = .40
STARTUP_LIMIT_S = 60.


def _receive_fd(duplicate):
    return duplicate.detach()


class InheritedFd:
    """Duplicate the station lease directly through spawn's allowed FD list."""
    def __init__(self, fd):
        self.fd = fd

    def __reduce__(self):
        return _receive_fd, (DupFd(self.fd),)


class PairStopped(Exception):
    pass


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _record(stream, event, **data):
    stream.write(json.dumps(dict(event=event, t=time.monotonic(), **data), ensure_ascii=False,
                            default=_json, allow_nan=False) + "\n")


@contextmanager
def station_locks():
    with ExitStack() as stack:
        files = []
        for path in ("/tmp/ar5_test_serial.lock", "/tmp/ar5_right_serial.lock"):
            stream = stack.enter_context(open(path, "a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"工位正在使用 {path}，无法启动双臂会话") from exc
            files.append(stream)
        yield files


class WorkerGate:
    def __init__(self, side, endpoint, pipe, stopped, heartbeats, owner):
        self.side, self.endpoint, self.pipe = side, endpoint, pipe
        self.stopped, self.heartbeats, self.owner = stopped, heartbeats, owner
        self.slot = SIDES.index(side) + 1
        self.baseline = None
        self.next_idle_check = 0.
        self.arm = None
        self.ready_on_first_read = False
        self.on_armed = None

    def fault(self, exc):
        self.stopped.value = True
        try:
            self.pipe.send(("fault", str(exc)))
        except (OSError, EOFError):
            pass
        raise PairStopped(str(exc)) from exc

    def check(self):
        now = time.monotonic()
        self.heartbeats[self.slot] = now
        if self.stopped.value:
            raise PairStopped("双臂会话已终止")
        if os.getppid() != self.owner or now - self.heartbeats[0] > WORKER_LIMIT_S:
            self.fault(RuntimeError("双臂监督进程中断"))
        if self.baseline is not None and self.endpoint.last_health_epoch != self.baseline:
            self.fault(RuntimeError("PICO 双手输入发生中断或出现无效帧"))
        return True

    def request(self, kind, payload):
        self.check()
        self.pipe.send((kind, payload))
        while not self.pipe.poll(.010):
            self.check()
        response, data = self.pipe.recv()
        if response != kind:
            self.fault(RuntimeError(f"双臂监督回复 {response} 与请求 {kind} 不符"))
        self.check()
        return data

    def diagnostics(self):
        return self.endpoint.diagnostics()

    def get(self, lease=None):
        self.check()
        if self.ready_on_first_read:
            if lease is not None:
                self.fault(RuntimeError("首次双臂同步握把检查出现已有运动许可"))
            self.ready_on_first_read = False
            # The supervisor observed both hands fully released in a single
            # sample. This first neutral packet only arms the clutch state
            # machine; the next held packet must still pass every fresh check.
            packet = self.request("ready", True)
            if self.on_armed is not None:
                self.on_armed("实时遥操")
            return packet
        if self.arm is not None and not self.arm.following and not self.arm._rt_selected:
            now = time.monotonic()
            if now >= self.next_idle_check:
                self.arm._checked_status()
                self.next_idle_check = now + .1
        try:
            packet = self.endpoint.get(lease)
        except PicoUnavailable as exc:
            # A release may straddle two SDK frames. It immediately revokes
            # this hand, while the other hand keeps its own fresh lease.
            if fresh_release_gap(self.endpoint):
                if lease is not None:
                    raise Released(f"{self.side} grip released") from exc
                return None
            self.fault(exc)
        if packet is None:
            self.fault(RuntimeError("双臂就绪后手柄数据消失"))
        return packet


class PairedSDK(LeftSDK):
    def __init__(self, *args, gate, **kwargs):
        from .right_station import LEFT_ID
        self.gate = gate
        self.project = kwargs["project"]
        self.uid = kwargs.get("profile_id") or str(LEFT_ID)
        self.motion_port = None
        self.channels = ChannelAudit(self.project, self.uid)
        super().__init__(*args, **kwargs)

    def verify_channel(self, phase):
        evidence = self.channels.observe(self.address, self.gate.check)
        self.gate.request("channel", dict(phase=phase, **evidence))

    def _acquire_rt(self, permit):
        super()._acquire_rt(permit)
        self.motion_port = self.channels.acquire(self.gate.check)
        self.gate.check()

    def preflight(self):
        """Both state streams are open together. Do not startMove or send a target."""
        self.prepare()
        parked = self.state()
        try:
            self._acquire_rt(self.gate.check)
            fields = self.sdk.RtSupportedFields
            requested = [fields.jointPos_m, fields.jointVel_m, fields.tcpPose_m]
            if self.side == 'right':
                requested.append(fields.elbow_m)
            self.robot.startReceiveRobotState(timedelta(milliseconds=1), requested)
            self._receiving = True
            self.gate.request("probe_stream", self.channels.observe(self.address, self.gate.check))
            # Verify again while both streams actually exist.
            self.verify_channel("simultaneous_probe")
            _, _, rt_q = self._check_rt_anchor(parked['pose'])
            if np.max(np.abs(rt_q - np.asarray(parked['q']))) > math.radians(.2):
                raise RuntimeError("同时接收时 RT 与本控制柜静止关节回读不一致")
            self.gate.request("probe_complete", True)
        finally:
            self.stop()

    def _configure_servo(self):
        # Complete the network audit before startMove; long diagnostic work
        # between the initial hold and the first 20 ms ServoL cycle is unsafe.
        self.verify_channel("live_acquire")
        super()._configure_servo()

    def stop(self):
        owned = self._rt_selected
        super().stop()
        if owned and not self.gate.stopped.value:
            self.gate.pipe.send(("channel_release", {"sockets": remaining_channels()}))

    def _send_servo(self, pose):
        self.gate.check()
        return super()._send_servo(pose)


def confirm_wrist(wrist, gate):
    deadline = time.monotonic() + wrist.MOTION_TIMEOUT_S
    while True:
        sample = gate.get()
        if sample is None:
            raise ValueError("全开核验期间缺少有效的松握输入")
        packet = sample[0][gate.side]
        if packet["grip"] > gate.endpoint.threshold or packet["trigger"] > .02:
            raise ValueError("全开核验期间请松开侧握与食指扳机")
        # A fresh, valid reply can arrive before the fingers finish opening.
        # command_position raises on a transport failure; never resend after it.
        feedback = wrist.command_position(255)
        if feedback["fault"] or feedback["status"] not in (0, 1):
            raise RuntimeError(f"空爪全开遇到夹爪异常，请核对实物。回读 {feedback}")
        if feedback["status"] == 0 and feedback["opening_raw"] in (254, 255):
            return
        if time.monotonic() + wrist.MOVING_STATUS_INTERVAL_S >= deadline:
            raise RuntimeError(f"夹爪持续回包但空爪未全开。最后回读 {feedback}")
        time.sleep(wrist.MOVING_STATUS_INTERVAL_S)


def _worker(root, directory, side, profile, arm_only, endpoint, pipe, stopped, heartbeats, owner, locks):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    hw = None
    held = []
    gate = WorkerGate(side, endpoint, pipe, stopped, heartbeats, owner)
    phase = "加载单臂遥操模块"
    def progress(label):
        nonlocal phase
        phase = label
        pipe.send(("progress", label))
    def report(exc):
        # Native cleanup can take seconds or raise; publish the initiating
        # error while its stage and original exception are still available.
        stopped.value = True
        try:
            pipe.send(("fault", f"{phase} · {type(exc).__name__}: {exc}"))
        except (OSError, EOFError):
            pass
    reported = False
    try:
        from .controller import DualOperator
        from .direct_live import run_direct_session
        from .left_live_can import LeftWrist
        from .left_live_site import resolve_live_axes
        from .right_station import LEFT_ID, bind_wrist_node
        from preview_ar5_left import load_scene
        for lock in locks:
            held.append(lock)
        with (directory / (side + ".jsonl")).open("x", buffering=1) as stream:
            def emit(event, **data):
                if event == "sdk_identity" and side == "left" and str(data["robot"]["id"]) != str(LEFT_ID):
                    raise RuntimeError("左臂设备 ID 与本工位不匹配")
                if event == "sdk" and isinstance(data.get("ec"), dict) and data["ec"].get("ec") == 0 and not data.get("exception"):
                    return
                if event in ("servo_tx", "follow_updated"):
                    return  # 'targets' includes requested, issued and measured time series.
                _record(stream, event, **data)
            progress("加载现场场景与方向标定")
            controller = DualOperator(load_scene())
            if (controller.config["grip_threshold"], controller.config["sdk_stall_limit_s"]) != (endpoint.threshold, endpoint.max_age):
                raise ValueError("双臂的 PICO 阈值与正式 B 配置不一致")
            profile = resolve_live_axes(profile, controller.scene.mapping)
            if not controller.vendor_sim or not controller.scene.mapping.verified:
                raise ValueError("正式 B PICO 映射未通过核验")
            progress("连接控制柜并核验身份")
            hw = PairedSDK(emit, gate=gate, side=side, project=root, profile_id=profile.get("arm_id"))
            _record(stream, "paired_session", arm=side, wrist_enabled=not arm_only, profile=profile)
            gate.arm = hw
            try:
                progress("同时打开实时反馈并核验关节与法兰")
                hw.preflight()
                wrist = None
                if not arm_only:
                    if side == "right" and not profile["wrist_enabled"]:
                        raise ValueError("右工位已停用夹爪，请选择仅臂或先启用右腕")
                    class PairedWrist(LeftWrist):
                        def command_position(self, *args, **kwargs):
                            gate.check()
                            armed = gate.on_armed is not None and not gate.ready_on_first_read
                            if armed:
                                progress("读取本臂夹爪 CAN 回执")
                            feedback = super().command_position(*args, **kwargs)
                            if armed:
                                progress("实时遥操")
                            return feedback
                    wrist = PairedWrist(hw.robot, hw.sdk, emit, profile["bottle_can_d2_d5"], drop_is_warning=True)
                    if side == "right":
                        wrist = bind_wrist_node(wrist, profile)
                progress("等待双手松侧握、松扳机")
                gate.baseline = gate.request("wrist_ready", True)
                if wrist is not None:
                    progress("空爪全开并核验本侧 CAN 回读")
                    confirm_wrist(wrist, gate)
                    _record(stream, "paired_open_verified", node=wrist.NODE_ID, feedback=wrist.last_feedback)
                progress("进入单臂跟随循环，核验控制柜后等待两侧就绪")
                gate.on_armed = progress
                gate.ready_on_first_read = True
                gate.check()
                run_direct_session(controller, hw, wrist, gate, profile, emit, math.inf,
                                   side=side, pair_fault=gate.fault)
                gate.fault(RuntimeError("单臂跟随循环提前结束"))
            except PairStopped:
                stopped.value = True
                raise
            except BaseException as exc:
                report(exc)
                reported = True
                raise
            finally:
                try:
                    hw.stop()
                    hw.close()
                    idle = hw.state(stage="paired_session_closed")["op"]
                    if idle != "idle":
                        raise RuntimeError(f"退出后控制器状态为 {idle}")
                    pipe.send(("idle", True))
                except BaseException as cleanup:
                    stopped.value = True
                    pipe.send(("cleanup_failed", str(cleanup)))
                    reported = True
                    raise
    except PairStopped as exc:
        try:
            pipe.send(("done", str(exc)))
        except (EOFError, OSError):
            pass
    except BaseException as exc:
        if not reported:
            report(exc)
        traceback.print_exc()
    finally:
        for fd in held:
            os.close(fd)
        pipe.close()


def load_profiles(root):
    from .left_live_site import read_profile
    from .right_hardware import load_right_profile
    from . import right_station
    from .right_station import SITE
    left = read_profile(root / "configs/ar5_left_bottle_site.json")
    validate = getattr(right_station, "_checked_directions", None)
    if validate is not None:
        validate(left, "left")
    else:
        # read_profile validates the three proper rotations and their product.
        # Older, left-only records predate an explicit tracking_source field.
        cal = left.get("pico_direction_check", {})
        source = "PICO left_controller pose in SDK tracking space"
        if (type(cal.get("schema")) is not int or cal.get("schema") != 1
                or cal.get("method") != "physical_xz_y_holdout_operator_pair_v2"
                or cal.get("hand", "left") != "left" or cal.get("tracking_source", source) != source):
            raise ValueError("双臂启动前请用左手柄完成左臂方向标定")
    return {"left": left, "right": load_right_profile(root / "configs" / SITE, root)}


def fresh_release_gap(endpoint):
    d = endpoint.diagnostics()
    age = d.get("sample_age_ms")
    return (d.get("waiting_release") and d.get("epoch_reason") == "side grip released"
            and age is not None and age <= endpoint.max_age * 1000.)


def supervise(source, workers, controls, stopped, heartbeats, emit):
    channels, stage, idle, errors = {}, {}, set(), []
    armed_at = stopping_at = None
    started = time.monotonic()
    seen_fault = False
    drained_dead = False
    health_epoch = None
    progress = {side: "正在启动控制进程" for side in SIDES}
    while True:
        now = time.monotonic()
        heartbeats[0] = now
        for side, conn in controls.items():
            while conn.poll():
                try:
                    event, data = conn.recv()
                except (EOFError, OSError):
                    break
                if event == "idle":
                    idle.add(side)
                elif event in ("fault", "cleanup_failed"):
                    seen_fault = True
                    errors.append(f"{side}: {data}")
                    stopped.value = True
                elif event == "progress":
                    progress[side] = data
                elif not stopped.value:
                    try:
                        if event in ("channel", "probe_stream", "channel_release"):
                            sockets = data["sockets"]
                            if event == "channel_release" and not sockets:
                                channels.pop(side, None)
                            else:
                                channels[side] = sockets
                            if len(channels) == 2:
                                require_separate(channels["left"], channels["right"])
                        if event in ("probe_stream", "probe_complete", "wrist_ready", "ready"):
                            stage[side] = event
                        elif event == "channel":
                            conn.send(("channel", True))
                        elif event not in ("done", "channel_release"):
                            raise RuntimeError(f"未知双臂事件 {event}")
                    except (OSError, ValueError, RuntimeError) as exc:
                        errors.append(str(exc))
                        stopped.value = True
                        seen_fault = True
                emit(event, arm=side, data=data)
        if not stopped.value:
            if any(not p.is_alive() for p in workers.values()) or not source.process.is_alive():
                dead = [f"{side}退出码={p.exitcode} ({progress[side]})"
                        for side, p in workers.items() if not p.is_alive()]
                if not source.process.is_alive():
                    reason = source.error_text.value.decode("utf-8", "replace")
                    dead.append(f"PICO 退出码={source.process.exitcode} {reason}")
                errors.append("控制进程退出：" + "，".join(dead))
                stopped.value = True
                seen_fault = True
            elif armed_at is None:
                if now - started > STARTUP_LIMIT_S:
                    errors.append("双臂启动超时：" + "，".join(
                        f"{side}={stage.get(side, progress[side])}" for side in SIDES)
                        + f"；PICO {source.endpoints['left'].diagnostics()}")
                    stopped.value = True
                    seen_fault = True
                if not stopped.value and len(stage) == 2 and len(set(stage.values())) == 1:
                    phase = stage["left"]
                    neutral_barrier = phase in ("wrist_ready", "ready")
                    snapshot = source.neutral_snapshot() if neutral_barrier else None
                    if not neutral_barrier or snapshot is not None:
                        if phase == "ready":
                            armed_at = now
                            health_epoch = snapshot[0]
                            heartbeats[1] = heartbeats[2] = now
                            print("双臂已就绪。左侧握把控制左臂，右侧握把控制右臂；松开哪只手就停哪只臂。Ctrl+C 停双臂。", flush=True)
                        for side, conn in controls.items():
                            reply = True
                            if phase == "ready":
                                reply = snapshot[1][side]
                            elif phase == "wrist_ready":
                                reply = snapshot[0]
                            conn.send((phase, reply))
                        if phase == "ready":
                            emit("dual_ready", sdk_stamp_ns=snapshot[1]["left"][0]["timestamp_ns"],
                                 health_epoch=health_epoch)
                        stage.clear()
            elif max(now - heartbeats[1], now - heartbeats[2]) > WORKER_LIMIT_S:
                overdue = [f"{side} ({progress[side]}，{(now - heartbeats[i]) * 1000:.0f} ms)"
                           for i, side in enumerate(SIDES, 1) if now - heartbeats[i] > WORKER_LIMIT_S]
                errors.append("SDK 心跳超时，已撤销双臂使能：" + "，".join(overdue))
                stopped.value = True
                seen_fault = True
            elif source.endpoints["left"].last_health_epoch != health_epoch:
                errors.append("PICO 丢失过有效位姿或时间戳回退，双臂已撤销接管")
                stopped.value = True
                seen_fault = True
        if stopped.value:
            if stopping_at is None:
                stopping_at = now
                print("正在停止双臂并等待两个控制柜回报空闲。", flush=True)
            if all(not p.is_alive() for p in workers.values()):
                if drained_dead:
                    break
                drained_dead = True  # Drain messages buffered just before both exits.
            if now - stopping_at > 6.:
                errors.append("SDK 停机未返回，无法确认双臂静止。请使用工位实体急停并核对控制柜。")
                seen_fault = True
                break
        time.sleep(.004)
    # start-up/identity failures can occur before any RT ownership. Never report
    # an unknown arm as idle, even after an early startup abort.
    if idle != set(SIDES):
        errors.append("未回读空闲的控制柜：" + ", ".join(sorted(set(SIDES) - idle)))
    emit("end", idle=sorted(idle), errors=errors)
    for error in errors:
        print(error, flush=True)
    if seen_fault or errors:
        raise RuntimeError("双臂会话已中止；请核对双侧回读与日志。")


def run_pair(root, arm_only):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = root / "logs/ar5_dual_hardware" / stamp
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "session.jsonl").open("x", buffering=1) as log:
        def emit(event, **data):
            _record(log, event, **data)
        emit("start", arm_only=arm_only, owner_pid=os.getpid())
        print(f"双臂日志 {directory}。两手松开侧握与扳机，正在核对两侧工位。", flush=True)
        try:
            return _run_pair(root, arm_only, directory, emit)
        except BaseException as exc:
            emit("session_error", error_type=type(exc).__name__, error=str(exc))
            raise


def _run_pair(root, arm_only, directory, emit):
    from .dual_pico import DualPicoSource

    profiles = load_profiles(root)
    ctx = mp.get_context("spawn")
    cfg = json.loads((root / "configs/ar5_pick_camera_b.json").read_text())
    source = DualPicoSource(ctx, cfg["grip_threshold"], cfg["sdk_stall_limit_s"])
    stopped = ctx.RawValue("b", False)
    beats = ctx.RawArray("d", [time.monotonic()] * 3)
    workers, controls = {}, {}
    def signal_stop(signum, frame):
        stopped.value = True
    with station_locks() as files, ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM):
            stack.callback(signal.signal, sig, signal.signal(sig, signal_stop))
        try:
            source.start()
            for side in SIDES:
                if stopped.value:
                    raise KeyboardInterrupt
                parent_conn, child_conn = ctx.Pipe()
                controls[side] = parent_conn
                try:
                    p = ctx.Process(name=f"AR5-{side}-control", target=_worker,
                                    args=(root, directory, side, profiles[side], arm_only[side],
                                          source.endpoints[side], child_conn, stopped, beats,
                                          os.getpid(), [InheritedFd(f.fileno()) for f in files]))
                    p.start()
                    workers[side] = p
                finally:
                    child_conn.close()
            supervise(source, workers, controls, stopped, beats, emit)
        finally:
            stopped.value = True
            # On exceptions during spawn / writing the supervisor log the
            # same shared lease is revoked before either process is joined.
            deadline = time.monotonic() + 6.
            for p in workers.values():
                p.join(max(0., deadline - time.monotonic()))
            remaining = [p for p in workers.values() if p.is_alive()]
            if remaining:
                print("控制进程未退出，停机未确认。请立即使用工位实体急停并核对两台控制柜。", flush=True)
            for p in remaining:
                p.terminate()
            for p in workers.values():
                p.join(1.)
                if p.is_alive():
                    p.kill()
                    p.join()
                p.close()
            for conn in controls.values():
                conn.close()
            source.close()
