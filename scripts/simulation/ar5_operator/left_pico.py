"""Single-hand PICO receiver isolated from blocking native xCore calls."""

from contextlib import closing
from ctypes import Structure, c_double, c_int64
import math
import multiprocessing
import time

from .records import read_sdk


class Released(Exception):
    """A release was observed, possibly between two robot SDK calls."""


class PicoUnavailable(RuntimeError):
    """A live hand sample is temporarily unavailable."""


class _HandState(Structure):
    _fields_ = [
        ("stamp", c_int64), ("sample_at", c_double), ("sample_epoch", c_int64),
        ("epoch", c_int64), ("held", c_int64),
        ("grip", c_double), ("trigger", c_double), ("pose", c_double * 7),
        ("lock_wrist", c_int64), ("lock_pose", c_int64),
        ("before_ns", c_int64), ("after_ns", c_int64),
        ("reads", c_int64), ("coherent", c_int64), ("gap", c_int64),
        ("seen_stamp", c_int64), ("epoch_reason", c_int64),
        ("invalid_reads", c_int64), ("clock_resets", c_int64),
    ]


def _open_xr_client():
    from xrobotoolkit_teleop.common.xr_client import XrClient

    return XrClient()


def _read_hand_sample(client, threshold, side):
    sample, window = read_sdk(client, threshold, sides=(side,))
    hand = sample[side]
    hand["lock_wrist"] = hand["lock_pose"] = False
    get_button = getattr(client, "get_button_state_by_name", None)
    if hand["grip"] > threshold and get_button is not None and window["before_ns"] == window["after_ns"]:
        hand["lock_wrist"] = bool(get_button("X" if side == "left" else "A"))
        hand["lock_pose"] = bool(get_button("Y" if side == "left" else "B"))
        # Extend the timestamp bracket across both button reads. New button
        # states must not be applied to an older pose and trigger.
        after = int(client.get_timestamp_ns())
        window.update(after_ns=after, window_ns=after-window["before_ns"])
        sample["timestamp_ns"] = after
    return sample, window


def _read_left_sample(client, threshold):
    return _read_hand_sample(client, threshold, "left")


# Only a newly published neutral sample can reopen the input after loss.
_RELEASE, _EXPIRED, _INVALID, _CLOCK = range(1, 5)
_REASONS = {0: "waiting for first frame", _RELEASE: "side grip released",
            _EXPIRED: "PICO frame expired", _INVALID: "invalid PICO data",
            _CLOCK: "PICO source clock regressed"}


def _invalidate(data, reason):
    if not data.gap:
        data.epoch += 1
    data.gap = 1
    data.epoch_reason = reason
    data.held = 0


def _publish(data, sample, window, began, now, threshold, max_age, side="left"):
    """Update the shared record under its single writer lock."""
    hand = sample[side]
    grip, trigger, pose = hand["grip"], hand["trigger"], hand["pose"]
    before, stamp = window["before_ns"], sample["timestamp_ns"]
    data.reads += 1
    data.before_ns, data.after_ns = before, stamp
    if ((not data.gap and data.sample_at and now - data.sample_at > max_age)
            or now - began > max_age):
        _invalidate(data, _EXPIRED)
    if stamp < before or (stamp > 0 and data.seen_stamp and stamp < data.seen_stamp):
        data.clock_resets += 1
        _invalidate(data, _CLOCK)
        # Discard the boundary frame even if it reported a release.
        data.seen_stamp = max(stamp, 0)
        return
    if not 0 <= grip <= 1:
        data.invalid_reads += 1
        _invalidate(data, _INVALID)
        return
    held = grip > threshold
    if not held and data.held:
        # A release seen between timestamps revokes the lease immediately.
        # Require a fresh timestamp-bracketed release to authorize rearming.
        _invalidate(data, _RELEASE)
    if stamp <= 0:
        if data.stamp and not data.gap:
            _invalidate(data, _INVALID)
        return
    if stamp != before or stamp <= data.seen_stamp or now - began > max_age:
        return
    data.seen_stamp = stamp
    valid_pose = (not held or (pose is not None and len(pose) == 7
                  and all(math.isfinite(v) for v in pose)
                  and .90 <= math.hypot(*pose[3:]) <= 1.10))
    if not 0 <= trigger <= 1 or not valid_pose:
        data.invalid_reads += 1
        _invalidate(data, _INVALID)
        return
    if data.gap and held:
        return
    data.gap = 0
    data.stamp, data.sample_at, data.sample_epoch = stamp, began, data.epoch
    data.held, data.grip, data.trigger = held, grip, trigger
    data.lock_wrist, data.lock_pose = hand["lock_wrist"], hand["lock_pose"]
    if held:
        data.pose[:] = pose
    data.coherent += 1


def _receive(shared, done, errors, threshold, max_age, client_factory, side):
    """Publish the newest complete sample, without an IPC backlog."""
    try:
        parent = multiprocessing.parent_process()
        with closing(client_factory()) as client:
            while not done.value and parent.is_alive():
                began = time.monotonic()
                try:
                    sample, window = _read_hand_sample(client, threshold, side)
                    now = time.monotonic()
                    with shared.get_lock():
                        _publish(shared.get_obj(), sample, window, began, now, threshold, max_age, side)
                except (ValueError, TypeError, OverflowError):
                    with shared.get_lock():
                        data = shared.get_obj()
                        data.invalid_reads += 1
                        _invalidate(data, _INVALID)
                time.sleep(.01)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        errors.send(f"{type(exc).__name__}: {exc}")
    finally:
        errors.close()


class PicoInput:
    def __init__(self, threshold, max_age, *, client_factory=_open_xr_client, side="left"):
        if side not in ("left", "right"):
            raise ValueError("unknown PICO hand")
        self.side = side
        self.threshold, self.max_age = threshold, max_age
        ctx = multiprocessing.get_context("spawn")
        self.shared = ctx.Value(_HandState, lock=ctx.Lock())
        self.done = ctx.Value("b", False, lock=False)
        self.errors, self.child_errors = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=_receive, name=f"{side}-pico-input", daemon=True,
                                   args=(self.shared, self.done, self.child_errors,
                                         threshold, max_age, client_factory, side))

    def __enter__(self):
        try:
            self.process.start()
        except BaseException:
            self.errors.close()
            raise
        finally:
            self.child_errors.close()
        return self

    def __exit__(self, *exc):
        self.done.value = True
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()
        self.errors.close()

    def diagnostics(self):
        return shared_diagnostics(self.shared, self.process.pid)

    def get(self, lease=None):
        if self.errors.poll():
            try:
                reason = self.errors.recv()
            except EOFError:
                reason = "reader exited"
            raise RuntimeError(f"PICO reader: {reason}")
        return shared_packet(self.shared, self.side, self.threshold, self.max_age, lease)


def shared_diagnostics(shared, pid):
    lock = shared.get_lock()
    if not lock.acquire(timeout=.01):
        return {"reader_pid": pid, "reader_state": "busy"}
    try:
        data = shared.get_obj()
        return dict(reader_pid=pid, reads=data.reads, coherent=data.coherent,
                    before_ns=data.before_ns, after_ns=data.after_ns, last_stamp=data.stamp,
                    last_seen_stamp=data.seen_stamp, input_epoch=data.epoch,
                    epoch_reason=_REASONS[data.epoch_reason], waiting_release=bool(data.gap),
                    invalid_reads=data.invalid_reads, clock_resets=data.clock_resets,
                    sample_age_ms=(time.monotonic() - data.sample_at) * 1000 if data.stamp else None)
    finally:
        lock.release()


def shared_packet(shared, side, threshold, max_age, lease):
    lock = shared.get_lock()
    if not lock.acquire(timeout=.01):
        raise PicoUnavailable("PICO reader state unavailable")
    try:
        data = shared.get_obj()
        if data.gap:
            raise PicoUnavailable(f"{_REASONS[data.epoch_reason]}; waiting for a fresh grip release")
        if not data.stamp:
            return None
        if time.monotonic() - data.sample_at > max_age:
            raise PicoUnavailable("PICO input expired")
        if lease is not None and (not data.held or data.epoch != lease or data.sample_epoch != lease):
            raise Released(f"{side} grip lease changed: {_REASONS[data.epoch_reason]}")
        hand = dict(grip=data.grip, trigger=data.trigger, lock_wrist=bool(data.lock_wrist),
                    lock_pose=bool(data.lock_pose),
                    pose=list(data.pose) if data.grip > threshold else None)
        return ({"timestamp_ns": data.stamp, side: hand}, data.sample_at, data.sample_epoch)
    finally:
        lock.release()
