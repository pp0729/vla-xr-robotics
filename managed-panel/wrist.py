"""OmniPicker position request and current-state response on one AR5 wrist CAN."""

import time


class WristTransportError(RuntimeError):
    """The SDK did not yield a valid and timely state frame."""


class WristDeviceError(RuntimeError):
    """A valid state frame reported a device fault or an obstructed opening."""


class LeftWrist:
    """One position request and one immediate CAN status reply per transaction."""

    NODE_ID = 0x001
    MOVING_STATUS_INTERVAL_S = .05
    REPLY_TIMEOUT_S = 1.0
    MOTION_TIMEOUT_S = 5.0
    FULLY_OPEN = 255

    def __init__(self, robot, sdk, emit, controls):
        self.robot = robot
        self.sdk = sdk
        self.emit = emit
        self.controls = tuple(controls)
        if len(self.controls) != 4 or not all(self._is_byte(n) for n in self.controls):
            raise ValueError("OmniPicker requires four field-confirmed uint8 control bytes")
        self.target = None
        self.deadline = None
        self.last_transaction = None
        self.last_sent_raw = None
        self.tx_finished_at = None
        self.feedback_at = None
        self.motion_deadline = None
        self.last_feedback = None
        self.stalled = False

    @staticmethod
    def _is_byte(n):
        return type(n) is int and 0 <= n <= 255

    def at_target(self, raw):
        feedback = self.last_feedback
        return (feedback is not None and feedback["fault"] == 0 and feedback["status"] == 0
                and abs(feedback["opening_raw"] - raw) <= 1)

    def follow(self, raw, *, takeover):
        """Apply the latest held goal. Return true after confirming the opening."""
        if self.stalled and raw != self.FULLY_OPEN:
            return False
        now = time.monotonic()
        if self.target is not None:
            return False
        if takeover or raw != self.last_sent_raw:
            self.motion_deadline = now + self.MOTION_TIMEOUT_S
            self.send(raw)
            return False
        if self.at_target(raw):
            return True
        # The immediate reply can still describe the previous target, even
        # with status 0. Another request obtains a fresh position snapshot.
        if now >= self.motion_deadline:
            feedback = self.last_feedback
            raise self._fail(TimeoutError, "motion_timeout",
                             f"OmniPicker 目标 {raw}/255 尚未到位，实测 {feedback['opening_raw']}/255，"
                             f"状态 {feedback['status']}")
        if now - self.feedback_at >= self.MOVING_STATUS_INTERVAL_S:
            self.send(raw)
        return False

    def step(self, raw, *, takeover):
        """Run at most one position request and read its reply before returning."""
        if self.follow(raw, takeover=takeover):
            return True
        if self.target is not None:
            return self.poll()
        return False

    def send(self, raw):
        """Send the requested opening in native counts (0 closed, 255 open)."""
        if self.target is not None:
            raise RuntimeError("previous wrist command is pending")
        if not self._is_byte(raw):
            raise ValueError("wrist opening must be a uint8")
        frame = self.sdk.CANFrame()
        frame.frame_id = self.NODE_ID
        frame.frame_format = self.sdk.CANFormat.STANDARD.value
        frame.frame_type = self.sdk.CANType.CAN.value
        frame.data = [0, raw, *self.controls, 0, 0]
        frame.frame_valid_length = 8
        self.last_transaction = dict(phase="sending", target_raw=raw, error=None, frame_id=self.NODE_ID,
                                     tx_data=list(frame.data), tx_ec=None, tx_ms=None, rx_ec=None, rx_ms=None,
                                     rx_data=None, rx_strategy="target_frame_within_original_deadline", attempts=[])
        self.target = raw
        self.last_feedback = None
        self.feedback_at = self.tx_finished_at = self.deadline = None
        tx_begin = time.monotonic()
        ec = {}
        try:
            self.robot.CANSendData("uint8", [frame], ec)
        except Exception as exc:
            self.emit("wrist_tx", target_raw=raw, frame_id=self.NODE_ID, data=list(frame.data), ec=dict(ec),
                      duration_ms=round((time.monotonic()-tx_begin)*1000, 1), error=str(exc))
            raise self._fail(WristTransportError, "tx_error", f"腕口发送未确认，CANSendData ID 0x{self.NODE_ID:03X}，"
                             f"目标 {raw}/255，{ec} {exc}", tx_ec=dict(ec),
                             tx_ms=round((time.monotonic()-tx_begin)*1000, 1)) from exc
        self.tx_finished_at = time.monotonic()
        self.emit("wrist_tx", target_raw=raw, frame_id=self.NODE_ID, data=list(frame.data), ec=dict(ec),
                  duration_ms=round((self.tx_finished_at-tx_begin)*1000, 1))
        self._record("awaiting_reply", tx_ec=dict(ec), tx_ms=round((self.tx_finished_at-tx_begin)*1000, 1))
        if ec.get("ec") != 0:
            raise self._fail(WristTransportError, "tx_error",
                             f"腕口发送未确认，CANSendData ID 0x{self.NODE_ID:03X}，目标 {raw}/255，{ec}")
        self.deadline = self.tx_finished_at + self.REPLY_TIMEOUT_S
        self.last_sent_raw = raw

    def _record(self, phase, **fields):
        self.last_transaction = {**self.last_transaction, **fields, "phase": phase}

    def _fail(self, error_type, phase, message, **fields):
        self._record(phase, error=message, **fields)
        return error_type(message)

    def _read_frame(self):
        # ar_10 has returned ID 0x7f, DLC 0 while awaiting the left jaw.
        # Retain that observation and spend only the original time budget on RX.
        attempts = []
        ec = {}
        empty_count = 0
        for _ in range(16):
            begin = time.monotonic()
            timeout_ms = int((self.deadline - begin) * 1000)
            if timeout_ms < 1:
                break
            frame, ec = self.sdk.CANFrame(), {}
            try:
                self.robot.CANReceiveData(timeout_ms, "uint8", frame, ec)
            except Exception as exc:
                ec["exception"] = str(exc)
            end = time.monotonic()
            elapsed = round((end - begin) * 1000, 1)
            row = dict(method="CANReceiveData", timeout_ms=timeout_ms, duration_ms=elapsed, ec=dict(ec),
                       begin_monotonic_s=begin, end_monotonic_s=end)
            attempts.append(row)
            if "exception" in ec or ec.get("ec") != 0:
                break
            if self.NODE_ID != 0x7F and frame.frame_id == 0x7F and frame.frame_valid_length == 0 and not list(frame.data):
                row.update(id=frame.frame_id, dlc=0, data=[], frame_format=frame.frame_format,
                           frame_type=frame.frame_type, disposition="non_target_empty")
                empty_count += 1
                continue
            return frame, attempts
        elapsed = round((time.monotonic() - self.tx_finished_at) * 1000, 1)
        phase = "only_background" if empty_count else "no_feedback"
        self.emit("wrist_rx", target_raw=self.target, frame_id=self.NODE_ID, valid=False, ec=ec,
                  attempts=attempts, elapsed_ms=elapsed, reason=phase)
        summary = f"；其间收到 {empty_count} 个 0x07F 空帧" if empty_count else ""
        raise self._fail(WristTransportError, phase,
                         f"腕口发送已受理，目标 0x{self.NODE_ID:03X} 未回读到有效状态，"
                         f"接收 {len(attempts)} 次、{elapsed:g} ms{summary}，SDK {ec}，实际开度未知",
                         rx_ec=ec, attempts=attempts, rx_ms=elapsed)

    def poll(self):
        """Validate the device response, including timing, fault and target position."""
        if self.target is None or self.deadline is None:
            raise RuntimeError("no accepted wrist command awaiting feedback")
        frame, attempts = self._read_frame()
        received = time.monotonic()
        ec = attempts[-1]["ec"]
        data = list(frame.data)
        fields = dict(target_raw=self.target, ec=ec, attempts=attempts,
                      elapsed_ms=round((received-self.tx_finished_at)*1000, 1), frame_id=frame.frame_id,
                      frame_format=frame.frame_format, frame_type=frame.frame_type,
                      valid_length=frame.frame_valid_length, data=data)
        self._record("checking_reply", rx_ec=ec, rx_ms=fields["elapsed_ms"], attempts=attempts,
                     rx_frame_id=frame.frame_id, rx_frame_format=frame.frame_format, rx_frame_type=frame.frame_type,
                     rx_dlc=frame.frame_valid_length, rx_data=data)
        if (frame.frame_id != self.NODE_ID or frame.frame_format != self.sdk.CANFormat.STANDARD.value
                or frame.frame_type != self.sdk.CANType.CAN.value or frame.frame_valid_length != 8
                or len(data) != 8 or not all(self._is_byte(n) for n in data)
                or data[1] not in (0, 1, 2, 3)
                or data == [0, self.target, *self.controls, 0, 0]):
            self.emit("wrist_rx", **fields, valid=False)
            raise self._fail(WristTransportError, "invalid_reply",
                             f"腕口收到了非预期帧。期望 ID 0x{self.NODE_ID:03X} 的八字节经典 CAN 状态帧，"
                             f"实际 ID {frame.frame_id:#x}，DLC {frame.frame_valid_length}，数据 {data}")
        fault, status, position = data[:3]
        self.last_feedback = dict(fault=fault, status=status, opening_raw=position,
                                  speed_raw=data[3], torque_raw=data[4])
        self.feedback_at = received
        timely = self.feedback_at <= self.deadline
        arrived = timely and self.at_target(self.target)
        self._record("feedback", timely=timely, arrived=arrived, **self.last_feedback)
        self.emit("wrist_rx", **fields, **self.last_feedback, valid=True, timely=timely,
                  arrived=arrived)
        if not timely:
            self.last_feedback = None
            raise self._fail(WristTransportError, "late_reply",
                             f"腕口状态回包已超时（{fields['elapsed_ms']:g} ms），当前开度未确认")
        if fault or (status == 2 and self.target == self.FULLY_OPEN and not self.stalled):
            raise self._fail(WristDeviceError, "device_fault" if fault else "obstructed",
                             f"OmniPicker 返回故障码 {fault}、状态 {status}、实测开度 {position}/255")
        if status == 3:
            self.emit("wrist_drop_warning", target_raw=self.target, **self.last_feedback)
        if status == 2 and not self.stalled:
            self.stalled = True
            self.emit("wrist_stalled", target_raw=self.target, opening_raw=position)
        elif self.stalled and self.target == self.FULLY_OPEN and arrived:
            self.stalled = False
            self.emit("wrist_reopened", opening_raw=position)
        self.target = None
        return arrived
