"""Read both physical controllers from one XR SDK client and one timestamp bracket."""
from contextlib import closing
import ctypes
import multiprocessing
import os
import signal
import time

from .left_pico import (_HandState, _INVALID, _invalidate, _open_xr_client, _publish,
                        PicoUnavailable, shared_diagnostics, shared_packet)
from .records import read_sdk

SIDES = ("left", "right")


def read_pair(client, threshold):
    sample, window = read_sdk(client, threshold, sides=SIDES)
    # Match the working single-hand reader. Face-button support is optional for
    # a project-local XR client; the grip/pose/trigger still work without it.
    get_button = getattr(client, "get_button_state_by_name", None)
    coherent = window["before_ns"] == window["after_ns"]
    extended = False
    for side, wrist_button, pose_button in (("left", "X", "Y"), ("right", "A", "B")):
        hand = sample[side]
        hand.update(lock_wrist=False, lock_pose=False)
        if get_button is not None and coherent and hand["grip"] > threshold:
            hand["lock_wrist"] = bool(get_button(wrist_button))
            hand["lock_pose"] = bool(get_button(pose_button))
            extended = True
    if extended:
        end = int(client.get_timestamp_ns())
        sample["timestamp_ns"] = end
        window.update(after_ns=end, window_ns=end-window["before_ns"])
    return sample, window


def publish_pair(states, health, sample, bracket, began, now, threshold, max_age):
    # Both hands commit under the same lock. Keep hard losses latched across a
    # new neutral sample. A normal clutch release revokes just that hand's lease.
    failed = False
    for side, shared in zip(SIDES, states):
        data = shared.get_obj()
        invalid, resets = data.invalid_reads, data.clock_resets
        expired = data.stamp and not data.gap and now - data.sample_at > max_age
        lost_clock = data.stamp and not data.gap and sample["timestamp_ns"] <= 0
        _publish(data, sample, bracket, began, now, threshold, max_age, side)
        failed |= bool(expired or lost_clock or data.invalid_reads != invalid or data.clock_resets != resets)
    if failed or now - began > max_age:
        health.value += 1


def receive_pair(states, health, done, reader_pid, threshold, max_age, client_factory, owner, error_text):
    # No command socket is opened by the XR process.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != owner:
        return
    reader_pid.value = os.getpid()
    try:
        parent = multiprocessing.parent_process()
        with closing(client_factory()) as client:
            while not done.value and parent.is_alive():
                begin = time.monotonic()
                try:
                    sample, bracket = read_pair(client, threshold)
                    end = time.monotonic()
                    with states[0].get_lock():
                        publish_pair(states, health, sample, bracket, begin, end, threshold, max_age)
                except (TypeError, ValueError, OverflowError):
                    with states[0].get_lock():
                        for state in states:
                            data = state.get_obj()
                            data.invalid_reads += 1
                            _invalidate(data, _INVALID)
                        health.value += 1
                time.sleep(.004)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")
        error_text.value = message[:len(error_text) - 1]
        raise
    finally:
        done.value = True


class DualEndpoint:
    def __init__(self, shared, health, done, reader_pid, side, threshold, max_age):
        self.shared, self._health, self._done, self._pid = shared, health, done, reader_pid
        self.side, self.threshold, self.max_age = side, threshold, max_age

    @property
    def last_health_epoch(self):
        return self._health.value

    def diagnostics(self):
        return {**shared_diagnostics(self.shared, self._pid.value), "health_epoch": self.last_health_epoch}

    def get(self, lease=None):
        if self._done.value:
            raise PicoUnavailable("双手柄采集已结束")
        return shared_packet(self.shared, self.side, self.threshold, self.max_age, lease)


class DualPicoSource:
    def __init__(self, ctx, threshold, max_age, client_factory=_open_xr_client):
        if not 0 < threshold < 1 or not 0 < max_age <= 1:
            raise ValueError("双手柄阈值或最大帧龄无效")
        lock = ctx.RLock()
        self.states = [ctx.Value(_HandState, lock=lock) for _ in SIDES]
        for state in self.states:
            state.get_obj().gap = 1
        self.done = ctx.Value("b", False, lock=False)
        self.error_text = ctx.RawArray(ctypes.c_char, 1024)
        health = ctx.Value("Q", 0, lock=False)
        pid = ctx.Value("i", 0, lock=False)
        self.endpoints = {side: DualEndpoint(state, health, self.done, pid, side, threshold, max_age)
                          for side, state in zip(SIDES, self.states)}
        self.process = ctx.Process(target=receive_pair, name="ar5-dual-pico", daemon=True,
                                   args=(self.states, health, self.done, pid, threshold,
                                         max_age, client_factory, os.getpid(), self.error_text))

    def neutral_snapshot(self):
        # One transaction for both hand stamps and the loss epoch. shared_packet
        # takes the same reentrant lock and validates expiry, gaps and release.
        lock = self.states[0].get_lock()
        if not lock.acquire(timeout=.01):
            return None
        try:
            packets = {side: endpoint.get() for side, endpoint in self.endpoints.items()}
            if any(p is None for p in packets.values()):
                return None
            stamps = {packet[0]["timestamp_ns"] for packet in packets.values()}
            if len(stamps) != 1:
                return None
            for side, (sample, _, _) in packets.items():
                hand = sample[side]
                if hand["grip"] > self.endpoints[side].threshold or hand["trigger"] > .02:
                    return None
            return self.endpoints["left"].last_health_epoch, packets
        except PicoUnavailable:
            return None
        finally:
            lock.release()

    def start(self):
        self.process.start()

    def close(self):
        self.done.value = True
        if self.process.pid is not None:
            self.process.join(timeout=.6)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=.6)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
        self.process.close()
