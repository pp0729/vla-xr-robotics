"""Left OmniPicker classic CAN position command; wire format from omnipicker_left.py."""

import time


class LeftWrist:
    """One position request and one immediate CAN status reply per transaction."""

    NODE_ID = 0x001
    MOVING_STATUS_INTERVAL_S = .05
    REPLY_TIMEOUT_S = 1.0
    MOTION_TIMEOUT_S = 5.0
    FULLY_OPEN = 255
    CONTACT_TOLERANCE_RAW = 2

    def __init__(self, robot, sdk, emit, controls, *, drop_is_warning=False):
        self.robot = robot
        self.sdk = sdk
        self.emit = emit
        self.controls = tuple(controls)
        if len(self.controls) != 4 or not all(self._is_byte(n) for n in self.controls):
            raise ValueError("OmniPicker requires four field-confirmed uint8 control bytes")
        self.target = None
        self.deadline = None
        self.last_sent_raw = None
        self.feedback_at = None
        self.motion_deadline = None
        self.last_feedback = None
        self.stalled = False
        self.drop_is_warning = drop_is_warning
        self.drop_reported = False
        self._goal_changed = False
        self._opening_blocked = False
        self._opening_deadline = None
        self._closing_start = None
        self._contact_opening = None

    @staticmethod
    def _is_byte(n):
        return type(n) is int and 0 <= n <= 255

    def at_target(self, raw):
        feedback = self.last_feedback
        return (feedback is not None and feedback["fault"] == 0 and feedback["status"] == 0
                and abs(feedback["opening_raw"] - raw) <= 1)

    def _loaded_stall(self):
        f = self.last_feedback
        return (f is not None and f["fault"] == 0 and f["status"] == 2
                and 1 < f["opening_raw"] < self.FULLY_OPEN - 1
                and f["speed_raw"] == 0 and f["torque_raw"] > 0)

    def carry_candidate(self):
        """An observed obstruction while closing. A new reply and operator confirmation are still needed."""
        return (not self.drop_reported and self.stalled and self.target is None and self.last_sent_raw == 0
                and self._contact_opening is not None and self._loaded_stall()
                and abs(self.last_feedback["opening_raw"] - self._contact_opening)
                    <= self.CONTACT_TOLERANCE_RAW)

    def verify_carry(self):
        """While the arm is idle, reissue its held close command and compare a fresh reply to initial contact."""
        if not self.carry_candidate():
            return False
        reference = self._contact_opening
        # Once a check fails (including a transport exception), only a verified
        # full reopen and a new close can establish another contact candidate.
        self._contact_opening = None
        self.send(0)
        self.poll()
        feedback = self.last_feedback
        ok = (self._loaded_stall()
              and abs(feedback["opening_raw"] - reference) <= self.CONTACT_TOLERANCE_RAW)
        if ok:
            self._contact_opening = reference
        self.emit("wrist_carry_check", ok=ok, reference_opening_raw=reference, **feedback)
        return ok

    @property
    def opening_pending(self):
        return self.drop_reported and self._opening_deadline is not None

    def refresh_after_drop(self, raw, permit=None):
        """Sample a new reply in Idle using the operator's current gripper goal."""
        if not self.drop_reported:
            raise RuntimeError("no outstanding OmniPicker drop report")
        if permit is not None and not permit():
            raise RuntimeError("gripper update after drop was not authorized")
        self.send(raw)
        self.poll()
        return self.last_feedback.copy()

    def follow(self, raw, *, takeover):
        """Apply the latest held goal. Return true after confirming the opening."""
        if self.stalled and raw != self.FULLY_OPEN:
            return False
        now = time.monotonic()
        if raw != self.last_sent_raw:
            self.motion_deadline = now + self.MOTION_TIMEOUT_S
            self.send(raw)
            return False
        if self.target is not None:
            return False
        if self.at_target(raw):
            return True
        # The immediate reply can still describe the previous target, even
        # with status 0. Another request obtains a fresh position snapshot.
        if takeover:
            self.motion_deadline = now + self.MOTION_TIMEOUT_S
        if now >= self.motion_deadline:
            feedback = self.last_feedback
            raise TimeoutError(f"OmniPicker target {raw} not confirmed: "
                               f"opening={feedback['opening_raw']}, status={feedback['status']}")
        if now - self.feedback_at >= self.MOVING_STATUS_INTERVAL_S:
            self.send(raw)
        return False

    def send(self, raw):
        """Send the requested opening in native counts (0 closed, 255 open)."""
        if self.target is not None:
            raise RuntimeError("previous left wrist command is pending")
        if not self._is_byte(raw):
            raise ValueError("left wrist opening must be a uint8")
        if raw != 0:
            self._closing_start = self._contact_opening = None
        frame = self.sdk.CANFrame()
        frame.frame_id = self.NODE_ID
        frame.frame_format = self.sdk.CANFormat.STANDARD.value
        frame.frame_type = self.sdk.CANType.CAN.value
        frame.data = [0, raw, *self.controls, 0, 0]
        frame.frame_valid_length = 8
        self._goal_changed = raw != self.last_sent_raw
        if self.drop_reported:
            if self._goal_changed:
                self._opening_deadline = None
            if self._opening_deadline is None and (raw == self.FULLY_OPEN
                    or raw > self.last_feedback["opening_raw"] + 1):
                self._opening_deadline = time.monotonic() + self.MOTION_TIMEOUT_S
        self.target = raw
        self.last_feedback = None
        self.deadline = time.monotonic() + self.REPLY_TIMEOUT_S
        ec = {}
        try:
            self.robot.CANSendData("uint8", [frame], ec)
        except Exception as exc:
            self.emit("wrist_tx", target_raw=raw, data=list(frame.data), ec=ec, error=str(exc))
            raise
        self.emit("wrist_tx", target_raw=raw, frame_id=frame.frame_id, data=list(frame.data), ec=ec)
        if ec.get("ec") != 0:
            raise RuntimeError(f"CANSendData failed: {ec}")
        self.last_sent_raw = raw

    def _receive_reply(self):
        """Check CAN transport and device fault before any interpretation of jaw motion."""
        if self.target is None:
            raise RuntimeError("no pending left wrist command")
        # There is no second unsolicited reply. Use the remaining transaction
        # timeout in this one receive; the arm is idle during wrist I/O.
        for _ in range(16):
            ms = int((self.deadline - time.monotonic()) * 1000)
            if ms < 1:
                raise RuntimeError(f"OmniPicker feedback expired for opening {self.target}")
            frame = self.sdk.CANFrame()
            ec = {}
            try:
                self.robot.CANReceiveData(ms, "uint8", frame, ec)
            except Exception as exc:
                self.emit("wrist_rx", target_raw=self.target, ec=ec, error=str(exc))
                raise
            if ec.get("ec") != 0:
                self.emit("wrist_rx", target_raw=self.target, ec=ec)
                raise RuntimeError(f"CANReceiveData failed: {ec}")
            if not (self.NODE_ID != 0x7F and frame.frame_id == 0x7F and
                    frame.frame_valid_length == 0 and not list(frame.data)):
                break
            self.emit("wrist_empty_frame", frame_id=frame.frame_id, dlc=0, target_raw=self.target)
        else:
            raise RuntimeError("Only non-target empty CAN frames received")
        data = list(frame.data)
        fields = dict(target_raw=self.target, ec=ec, frame_id=frame.frame_id,
                      frame_format=frame.frame_format, frame_type=frame.frame_type,
                      valid_length=frame.frame_valid_length, data=data)
        if (frame.frame_id != self.NODE_ID or frame.frame_format != self.sdk.CANFormat.STANDARD.value
                or frame.frame_type != self.sdk.CANType.CAN.value or frame.frame_valid_length != 8
                or len(data) != 8 or not all(self._is_byte(n) for n in data)
                or data[1] not in (0, 1, 2, 3)
                or data == [0, self.target, *self.controls, 0, 0]):
            self.emit("wrist_rx", **fields, valid=False)
            raise RuntimeError("unexpected OmniPicker status frame")
        fault, status, position = data[:3]
        self.last_feedback = dict(fault=fault, status=status, opening_raw=position,
                                  speed_raw=data[3], torque_raw=data[4])
        self.feedback_at = time.monotonic()
        timely = self.feedback_at <= self.deadline
        arrived = timely and self.at_target(self.target)
        self.emit("wrist_rx", **fields, **self.last_feedback, valid=True, timely=timely,
                  arrived=arrived)
        if not timely:
            raise RuntimeError(f"late OmniPicker feedback for opening {self.target}")
        if fault:
            raise RuntimeError(f"OmniPicker reported fault={fault}, status={status}, opening={position}")
        return arrived

    def command_position(self, raw):
        """One analog jaw command while the arm is idle; motion state is telemetry."""
        previous = self.last_feedback
        self.send(raw)
        self._receive_reply()
        self.target = None
        if self.last_feedback["status"] == 3 and (previous is None or previous["status"] != 3):
            self.emit("wrist_drop_warning", target_raw=raw, **self.last_feedback)
        return self.last_feedback

    def poll(self):
        """Apply the arrival and obstruction rules used by the paced positioning mode."""
        arrived = self._receive_reply()
        fault = self.last_feedback["fault"]
        status = self.last_feedback["status"]
        position = self.last_feedback["opening_raw"]
        if status == 3 and not self.drop_is_warning:
            raise RuntimeError(f"OmniPicker reported fault={fault}, status={status}, opening={position}")
        if status == 3:
            if not self.drop_reported:
                self.emit("wrist_drop_warning", target_raw=self.target, **self.last_feedback)
            self.drop_reported = True
            self._opening_deadline = None
            self.stalled = False
            self._closing_start = self._contact_opening = None
        if self.drop_reported:
            # The first reply to a changed command can describe the previous
            # motion. A repeated blocked opening is an independent obstruction.
            opening = self.target == self.FULLY_OPEN or self.target > position + 1
            if opening and status != 3 and self._opening_deadline is None:
                self._opening_deadline = self.feedback_at + self.MOTION_TIMEOUT_S
            blocked = status == 2 and self._opening_deadline is not None
            if blocked and (self._opening_blocked or not self._goal_changed):
                raise RuntimeError(f"OmniPicker opening blocked: goal={self.target}, opening={position}")
            self._opening_blocked = blocked
            if (self._opening_deadline is not None and self.feedback_at >= self._opening_deadline
                    and not arrived):
                raise TimeoutError(f"OmniPicker opening {self.target} not confirmed: opening={position}, status={status}")
            if arrived:
                self._opening_deadline = None
            if arrived and self.target == self.FULLY_OPEN:
                self.drop_reported = False
                self.emit("wrist_drop_cleared", opening_raw=position)
            self.target = None
            return arrived
        if status == 2 and self.target == self.FULLY_OPEN and not self.stalled:
            raise RuntimeError(f"OmniPicker reported fault={fault}, status={status}, opening={position}")
        if (not self.stalled and self.target == 0 and status == 1
                and self._closing_start is None and self.last_feedback["speed_raw"] > 0):
            self._closing_start = position
        if status == 2 and not self.stalled:
            if (self.target == 0 and self._loaded_stall() and self._closing_start is not None
                    and self._closing_start - position > self.CONTACT_TOLERANCE_RAW):
                self._contact_opening = position
            self.stalled = True
            self.emit("wrist_stalled", target_raw=self.target, opening_raw=position,
                      carry_candidate=self._contact_opening is not None)
        elif self.stalled and self.target == self.FULLY_OPEN and arrived:
            self.stalled = False
            self.emit("wrist_reopened", opening_raw=position)
        self.target = None
        return arrived
