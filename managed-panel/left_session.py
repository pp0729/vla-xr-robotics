"""Keep the panel's left SDK and its native calls in their own Linux process."""
from concurrent.futures import Future
from copy import deepcopy
import ctypes
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time

from controller import Control, REMOTE_IP, checked


# These only affect a current recovery/operation. The controller validates the
# token, busy state and hold deadline on its existing submission path.
SIGNALS = {"stop", "recover_release", "recover_hold"}
CHANGES_STATE = {"automatic", "power", "release_rt", "disconnect"}
HANDOFFS = {"pico", "pico_arm_only", "frame_check"}
HANDOFF_TIMEOUT = 15.


def read_state(control):
    result = control.snapshot()
    # The data dict changes before the action and the handoff event are
    # published by the SDK thread. Only its Event commits the transfer.
    result["handoff"] = control.handoff.is_set()
    if result["handoff"]:
        action = control.handoff_action
        if action not in HANDOFFS:
            raise RuntimeError("左臂返回了未知的终端移交动作")
        result["handoff_action"] = action
    return result


class AdmissionQueue(queue.Queue):
    """Let the parent see the real admission result before a native call can block."""
    def __init__(self):
        super().__init__()
        self.admitting = threading.Lock()

    def get(self, *args, **kwargs):
        job = super().get(*args, **kwargs)
        with self.admitting:
            return job


def worker(paths, pipe, parent_pid, control_factory):
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent_pid:
            return
        control = (control_factory or Control)(*paths)
        retired = []

        def retire_idle_robot(*, exiting=False):
            # This owner is exiting permanently. Keep the native handle and
            # the original serial lock here until the kernel closes both. The
            # ar_10 explicit disconnect stops motion and is unnecessary here.
            robot = control.require_robot()
            lock = control.port_lock
            if lock is None or lock.closed or not os.path.samestat(os.fstat(lock.fileno()), os.stat(control.serial_lock)):
                raise RuntimeError("左臂 SDK 控制锁已改变，取消终端移交")
            if exiting:
                info = checked(robot.robotInfo)
                if (info.type, str(info.id), info.joint_num) != (control.model, control.arm_id, 7):
                    raise RuntimeError("左柜身份未核对，取消终端移交")
            if checked(robot.operationState).name != "idle":
                raise RuntimeError("左柜未确认空闲，取消终端移交")
            if not exiting:
                control.confirm_not_cancelled()
            retired.append(robot)
            control.robot = control.wrist_driver = None

        control.release_for_pico = retire_idle_robot
        jobs = AdmissionQueue()
        control.jobs = jobs
        control.start()

        pipe.send((0, None, read_state(control)))
        while True:
            if not pipe.poll(.12):
                pipe.send((0, None, read_state(control)))
                continue
            request_id, name, args, expires = pipe.recv()
            if name == "_close":
                allowed = True
                if args.get("terminal_handoff"):
                    current = read_state(control)
                    allowed = not (current.get("busy") or current.get("motion_uncertain") or control.cancel.is_set())
                    if control.robot is not None:
                        sample = current.get("sample_monotonic") or 0.
                        allowed = (allowed and current.get("connected") and current.get("ready")
                                   and current.get("op") == "idle" and time.monotonic() - sample <= 4.
                                   and sample > (current.get("last_motion_finished_monotonic") or 0.))
                        if allowed:
                            # Called on the original SDK thread, after it stops
                            # serving new jobs. Recheck the live identity/idle.
                            control.disconnect_on_exit = lambda: retire_idle_robot(exiting=True)
                control.close()
                clean = bool(allowed and not control.thread.is_alive() and control.robot is None)
                pipe.send((0, "_closed", clean))
                if retired and clean:
                    # The parent additionally checks exitcode. Avoid running
                    # a native destructor for a live SDK handle during Python
                    # finalization. The OS now closes sockets and flock FDs.
                    pipe.close()
                    os._exit(0)
                return
            with jobs.admitting:
                error = None
                try:
                    if expires is not None and time.monotonic() >= expires:
                        raise RuntimeError("左臂指令已过期，未受理。")
                    control.submit(name, args)
                except (ValueError, RuntimeError, TypeError) as exc:
                    error = str(exc) or type(exc).__name__
                pipe.send((request_id, error, read_state(control)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        try:
            pipe.send((0, "_failed", str(exc) or type(exc).__name__))
        except OSError:
            pass
    finally:
        pipe.close()


class LeftSession:
    def __init__(self, sdk_root, project, launcher, *, control_factory=None):
        self.paths = sdk_root, project, launcher
        self.factory = control_factory
        self.handoff = threading.Event()
        self.handoff_action = None
        self.clean_shutdown = False
        self._lock = threading.Lock()
        self._pending = {}
        self._counter = 0
        self._failed = None
        self._handoff_request = None
        self._connect_issued = False
        self._closing = False
        self._seen = 0.
        self._state = dict(address=REMOTE_IP, connected=False, ready=False, busy=None,
                           events=[], joints=[], limits=[], flange=[], alarm=[], handoff=False)
        self._process = self._pipe = self._reader = None

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker, args=(self.paths, child, os.getpid(), self.factory),
                           name="AR5-left-SDK", daemon=True)
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._pipe, self._process = parent, proc
        self._reader = threading.Thread(target=self._receive, name="left-arm-state", daemon=True)
        self._reader.start()

    def _receive(self):
        reason = "左臂 SDK 进程已退出，请在现场核对后重启面板。"
        try:
            while True:
                with self._lock:
                    request = self._handoff_request
                    if request and request[1] is not None and time.monotonic() >= request[1]:
                        self._failed = "左臂移交确认超时，已取消启动遥操。请核对左柜状态，在终端按 Ctrl+C 关闭面板。"
                        print(self._failed, file=sys.stderr, flush=True)
                        self._handoff_request = None
                if not self._pipe.poll(.2):
                    continue
                number, error, state = self._pipe.recv()
                with self._lock:
                    if error == "_closed" and number == 0:
                        self.clean_shutdown = state is True
                        return
                    if error == "_failed" and number == 0:
                        reason = f"左臂 SDK 进程异常：{state}。请核对控制柜后重启面板。"
                        return
                    self._state, self._seen = state, time.monotonic()
                    if state.get("handoff") and not self._failed and not self._closing:
                        action = state.get("handoff_action")
                        if action not in HANDOFFS:
                            reason = "左臂返回未知移交动作，取消启动遥操。"
                            return
                        request = self._handoff_request
                        if (request and request[1] is not None and action == request[2]
                                and time.monotonic() < request[1]):
                            self.handoff_action = action
                            self.handoff.set()
                    if number:
                        _, reply = self._pending.pop(number)
                        if error:
                            reply.set_exception(RuntimeError(error))
                        else:
                            reply.set_result(None)
                    if self._handoff_request:
                        request_id, _, name = self._handoff_request
                        rejected = number == request_id and bool(error)
                        done = state.get("busy") != name and not state.get("handoff")
                        if request_id not in self._pending and (rejected or self.handoff.is_set() or done):
                            self._handoff_request = None
        except (OSError, EOFError):
            pass
        finally:
            with self._lock:
                self._failed = self._failed or reason
                for _, reply in self._pending.values():
                    reply.set_exception(RuntimeError(reason))
                self._pending.clear()

    def snapshot(self):
        with self._lock:
            state = deepcopy(self._state)
            state["handoff"] = self.handoff.is_set()
            reservation = next((name for name, _ in self._pending.values() if name not in SIGNALS), None)
            if reservation:
                state["busy"] = reservation
            if self._failed:
                state.update(connected=False, ready=False, busy=None, handoff=False, motion_uncertain=self._connect_issued,
                             error=self._failed, mode=None, power=None, op=None,
                             joints=[], flange=[], sample_monotonic=None)
                return state
            sampled = state.get("sample_monotonic") or 0.
            now = time.monotonic()
            if state.get("connected") and (state.get("busy") in CHANGES_STATE or
                    now - self._seen > 1.5 or now - sampled > 4):
                state.update(ready=False, mode=None, power=None, op=None, joints=[],
                             flange=[], sample_monotonic=None)
            return state

    def submit(self, name, args):
        with self._lock:
            if self._failed or self._closing or self.handoff.is_set() or self._pipe is None:
                raise RuntimeError(self._failed or "左臂面板正在退出或尚未就绪。")
            if name not in SIGNALS and (self._state.get("busy") or self._pending):
                raise RuntimeError("左臂已有操作在执行。")
            if any(pending == name for pending, _ in self._pending.values()):
                raise RuntimeError("左臂正在处理该请求。")
            self._counter += 1
            number, reply = self._counter, Future()
            self._pending[number] = (name, reply)
            if name in HANDOFFS:
                # Receipt must reach the HTTP handler before its request can
                # launch anything. A late worker reply cannot reverse a 409.
                self._handoff_request = (number, None, name)
            if name == "connect":
                self._connect_issued = True
            # A queued request expires in the child even if a native call held
            # the interpreter throughout the parent-side acknowledgement window.
            wait = .4 if name == "recover_hold" else 3.
            try:
                # A cancellation stays on this pipe until consumed. While it is
                # pending no new ordinary command can be admitted for this arm.
                expires = None if name in {"stop", "recover_release"} else time.monotonic() + wait
                self._pipe.send((number, name, args, expires))
            except OSError as exc:
                self._failed = "左臂进程通信异常，指令状态待现场核对。"
                del self._pending[number]
                if name in HANDOFFS:
                    self._handoff_request = None
                raise RuntimeError(self._failed) from exc
        try:
            reply.result(timeout=wait + .25)
        except TimeoutError as exc:
            # Keep the reservation until an actual response (or process exit).
            if name in HANDOFFS:
                with self._lock:
                    self._handoff_request = None
                    self._failed = "左臂未及时确认受理，已取消启动遥操。请核对左柜状态，在终端按 Ctrl+C 关闭面板。"
                print(self._failed, file=sys.stderr, flush=True)
                raise RuntimeError(self._failed) from exc
            raise RuntimeError("左臂指令受理状态待回读，请核对运行记录。") from exc
        if name in HANDOFFS:
            with self._lock:
                if self._failed or self._closing:
                    raise RuntimeError(self._failed or "面板正在退出，已取消启动遥操。")
                if self._handoff_request and self._handoff_request[0] == number:
                    self._handoff_request = (number, time.monotonic() + HANDOFF_TIMEOUT, name)

    def right_handoff_safe(self):
        # The left worker opens no SDK sockets until an explicit connect.
        with self._lock:
            return self.clean_shutdown or not self._connect_issued

    def close(self, *, terminal_handoff=False):
        with self._lock:
            if self._closing:
                return
            self._closing = True
            proc = self._process
            if proc is None:
                return
            eligible = not terminal_handoff or not (self._failed or self._pending)
            try:
                self._pipe.send((0, "_close", {"terminal_handoff": terminal_handoff and eligible}, 0))
            except OSError:
                pass
        proc.join(14.)
        forced = proc.is_alive()
        if forced:
            proc.terminate()
            proc.join(1.)
        if proc.is_alive():
            proc.kill()
            proc.join(1.)
        self._pipe.close()
        self._reader.join(1.)
        self.clean_shutdown = bool(self.clean_shutdown and eligible and not forced and proc.exitcode == 0)
        if not proc.is_alive():
            proc.close()
