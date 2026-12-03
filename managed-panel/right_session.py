"""Run the right controller in its own process and keep its SDK off the HTTP threads."""
from concurrent.futures import Future
from copy import deepcopy
import ctypes
import multiprocessing
import os
import queue
import signal
import threading
import time

from right_monitor import ADDRESS


def blank(error=None):
    return dict(address=ADDRESS, connected=False, ready=False, busy=None, handoff=False,
                phase="error" if error else "disconnected", error=error, events=[], joints=[],
                flange=[], limits=[], alarm=[], pregrasp=None, recovery=None, wrist=None,
                wrist_configured=True, wrist_verified=False, direction_calibrated=False)


def serve(sdk_root, project, launcher, pipe, parent_pid):
    try:
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
            return
        from right_control import RightControl
        ctrl = RightControl(sdk_root, project, launcher)
        ctrl.start()
        while True:
            name, args = pipe.recv()
            error = None
            if name == "_close_pair":
                # Native SDK access belongs to the controller thread. Check the
                # ticket and perform its final read there, before releasing it.
                state = ctrl.snapshot()
                ticket = args["ticket"]
                eligible = bool(ticket and state.get("dual_ticket") == ticket and state.get("connected")
                                and state.get("ready") and not state.get("busy") and not ctrl.cancel.is_set())
                released = False
                original_retire = ctrl.disconnect_on_exit
                if eligible:
                    def retire_pair():
                        nonlocal released
                        ctrl.idle(automatic=True, power_on=True)
                        original_retire()
                        released = True
                    ctrl.disconnect_on_exit = retire_pair
                ctrl.close()
                pipe.send(("pair_closed", bool(released and not ctrl.thread.is_alive() and ctrl.robot is None)))
                return
            if name == "_close":
                ctrl.close()
                return
            if name != "_state":
                try:
                    ctrl.submit(name, args)
                except (RuntimeError, ValueError, TypeError) as exc:
                    error = str(exc)
            state = ctrl.snapshot()
            state["handoff"] = ctrl.handoff.is_set()
            if state["handoff"]:
                state["handoff_action"] = ctrl.handoff_action
            pipe.send((error, state))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        try:
            pipe.send((str(exc) or type(exc).__name__, blank(str(exc) or type(exc).__name__)))
        except (EOFError, OSError):
            pass
    finally:
        pipe.close()
        # The native SDK's explicit disconnect includes a controller stop. Drop
        # this process's own sockets after the controller worker has wound down.
        os._exit(0)


class RightSession:
    def __init__(self, sdk_root, project, launcher):
        self.paths = sdk_root, project, launcher
        self.handoff = threading.Event()
        self.handoff_action = None
        self._lock = threading.Lock()
        self._state = blank()
        self._requests = queue.Queue()
        self._closed = threading.Event()
        self._closing_dual_ticket = None
        self.clean_dual_shutdown = False
        self._thread = threading.Thread(target=self._run, name="right-arm-session", daemon=True)
        self._process = self._pipe = None
        self._deadline = None
        self._opening = False
        self._moving = False
        self._issued_at = 0.0
        self._job = None
        self._job_since = 0.
        self._uncertain = False

    def start(self):
        self._thread.start()

    def snapshot(self):
        with self._lock:
            return deepcopy(self._state)

    def _publish(self, state):
        state["motion_uncertain"] = self._uncertain or (
            self._moving and state.get("busy") is None and not state.get("handoff")
        )
        with self._lock:
            self._state = state

    def submit(self, name, args):
        result = Future()
        with self._lock:
            if self._closed.is_set() or self.handoff.is_set():
                raise RuntimeError("右臂面板正在退出")
            self._requests.put((name, args, result))
        # Never execute a timed-out command later from a backlog.
        try:
            result.result(timeout=5)
        except TimeoutError as exc:
            result.cancel()
            raise RuntimeError("右臂指令确认超时，请核对右臂状态") from exc

    def _launch(self):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=serve, args=(*self.paths, child, os.getpid()), daemon=True)
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._process, self._pipe = proc, parent

    def _retire(self, *, graceful, grace_seconds=8.5):
        proc, pipe = self._process, self._pipe
        self._process = self._pipe = None
        self._deadline = None
        self._opening = False
        if proc is None:
            return
        closing_pair = graceful and self._closed.is_set() and self._closing_dual_ticket is not None
        paired_ack = False
        deadline = time.monotonic() + grace_seconds
        if graceful:
            try:
                if closing_pair:
                    pipe.send(("_close_pair", {"ticket": self._closing_dual_ticket}))
                    if pipe.poll(max(0., deadline - time.monotonic())):
                        paired_ack = pipe.recv() == ("pair_closed", True)
                else:
                    pipe.send(("_close", {}))
            except (EOFError, OSError):
                pass
        pipe.close()
        proc.join(max(0., deadline - time.monotonic()) if graceful else .15)
        forced = proc.is_alive()
        if forced:
            proc.terminate()
            proc.join(.5)
        if proc.is_alive():
            proc.kill()
            proc.join(.5)
        if not proc.is_alive():
            if closing_pair:
                self.clean_dual_shutdown = bool(paired_ack and not forced and proc.exitcode == 0)
            proc.close()

    def _exchange(self, name, args):
        if not self._pipe:
            if name == "disconnect":
                return
            if name not in {"connect", "frame_check", "diagnose_connection"}:
                raise ValueError("请先连接右臂")
            self._launch()
        # Track an in-flight physical command even if the reply never reaches us.
        if name in {"move", "recover", "return_pregrasp", "wrist", "prepare_recovery"}:
            self._moving = True
            self._issued_at = time.monotonic()
        self._pipe.send((name, args))
        if not self._pipe.poll(3):
            raise OSError("右臂 SDK 未响应")
        error, state = self._pipe.recv()
        busy = state.get("busy")
        if name == "connect" and not error and busy == "connect":
            if not self._opening:
                self._deadline = time.monotonic() + 15
            self._opening = True
        if name == "disconnect" and not error:
            self._opening = False
        if self._opening and busy == "connect" and time.monotonic() > self._deadline:
            raise OSError("右臂连接或首次回读超时")
        now = time.monotonic()
        sampled = state.get("sample_monotonic")
        if self._job != busy:
            self._job, self._job_since = busy, now
        if state.get("connected"):
            if busy is None and (not state.get("ready") or sampled is None or now - sampled > 4):
                raise OSError(state.get("error") or "右臂超过 4 秒没有完整状态回读")
            if state.get("op") not in (None, "idle"):
                self._moving = True
            # Joint motions already monitor at 10 Hz. Other NRT jobs (e.g. the
            # wrist's bounded CAN transaction) can legitimately pause arm reads.
            if busy in {"move", "return_pregrasp"} and sampled is not None and now - sampled > 6:
                raise OSError("右臂运动期间状态回读超时，请现场确认控制柜状态")
            if busy and now - self._job_since > (130 if busy in {"move", "return_pregrasp"} else 30):
                raise OSError(f"右臂操作 {busy} 超时，请现场确认控制柜状态")
        if (state.get("ready") and state.get("connected") and busy is None and state.get("op") == "idle"
                and sampled is not None and sampled > max(self._issued_at, state.get("last_motion_finished_monotonic") or 0.)):
            self._moving = self._uncertain = False
        if state.get("connected") and state.get("ready"):
            self._opening = False
            state["phase"] = "online"
        elif busy == "connect":
            state["phase"] = "connecting"
        elif state.get("error") or (state.get("connected") and not state.get("ready")):
            state["phase"] = "error"
        else:
            state["phase"] = "disconnected"
        if state.get("handoff"):
            self.handoff_action = state.get("handoff_action")
            self.handoff.set()
        # Retire aborted or explicitly disconnected handles before retrying. SDK
        # objects retained by RightControl for their socket lifetime die here.
        retired = not state.get("connected") and not busy and not state.get("handoff")
        if retired:
            self._uncertain |= self._moving
            self._retire(graceful=True)
            if self._opening or state.get("error"):
                state["phase"] = "error"
        self._publish(state)
        if error:
            raise ValueError(error)

    def _run(self):
        try:
            while not self._closed.is_set():
                try:
                    name, args, result = self._requests.get(timeout=.15)
                    if not result.set_running_or_notify_cancel():
                        continue
                except queue.Empty:
                    if self._pipe is None or self.handoff.is_set():
                        continue
                    name, args, result = "_state", {}, None
                try:
                    self._exchange(name, args)
                except ValueError as exc:
                    if result:
                        result.set_exception(exc)
                except Exception as exc:
                    reason = str(exc) or "右臂 SDK 连接已关闭"
                    self._uncertain |= self._moving
                    self._publish(blank(reason))
                    # When a moving SDK might still accept a stop, give its
                    # serialized worker a chance to cancel its own motion.
                    self._retire(graceful=self._moving, grace_seconds=1.)
                    if result:
                        result.set_exception(RuntimeError(reason))
                else:
                    if result:
                        result.set_result(None)
        finally:
            self._retire(graceful=True)
            while True:
                try:
                    _, _, result = self._requests.get_nowait()
                except queue.Empty:
                    break
                if not result.cancelled():
                    result.set_exception(RuntimeError("右臂面板已退出"))

    def close(self, *, dual_ticket=None):
        with self._lock:
            self._closing_dual_ticket = dual_ticket
            self._closed.set()
        if self._thread.is_alive():
            self._thread.join(14)
