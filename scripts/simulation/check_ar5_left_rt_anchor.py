"""Bounded offline check of the formal left hardware clutch using the two field pose samples."""
import argparse
from contextlib import ExitStack
from ctypes import PyDLL, c_uint
from functools import partial
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

import teleop_ar5
from ar5_operator import left_live, left_live_sdk
from check_ar5_left_rt_ownership import Controller, Servo, sdk

ROOT = Path(teleop_ar5.__file__).resolve().parents[2]
FIELD = ROOT / "logs/ar5_left_hardware/20261125T061210_276891Z/session.jsonl"
RELEASED, HELD, MOVING, NO_DATA, RELEASE_PULSE = range(5)

# Field control_mode_call -> receipt was 343 ms. The SDK log shows another
# 242 ms between the state port setup and the subscription receipt.
def block_parent_python(seconds):
    usleep = PyDLL(None).usleep
    usleep.argtypes = [c_uint]
    if usleep(round(seconds * 1e6)) != 0:
        raise RuntimeError("simulated native call was interrupted")


def pose6(matrix):
    return sdk.utility.transArrayToPosture(matrix.ravel().tolist())


def matrix6(pose):
    return np.asarray(sdk.utility.postureToTransArray(pose)).reshape(4, 4)


class Vector:
    def content(self):
        return self.values


class Model:
    """Independent local model and controller FK paths for simulated joints."""
    def __init__(self, robot):
        self.robot = robot

    def getCartPose(self, q, frame):
        assert frame == sdk.model.SegmentFrame.flange
        result = self.robot.fk0.copy()
        result[:3, 3] += np.asarray(q)[:3] - self.robot.q0[:3]
        return result.ravel().tolist()

    def calcFk(self, q, toolset, ec):
        self.robot.calc_fk_calls += 1
        if self.robot.case == "fk_error":
            ec["ec"] = -17
            return sdk.CartesianPosition()
        ec["ec"] = 0
        result = self.robot.rt0.copy()
        result[:3, 3] += np.asarray(q)[:3] - self.robot.q0[:3]
        if self.robot.case == "fk_mismatch":
            result[1, 3] += .012
        end_in_ref = sdk.utility.FlanInBaseToEndInRef(self.robot.base_pose, toolset, pose6(result))
        return sdk.CartesianPosition(end_in_ref)

class OfflineRobot(Controller):
    def __init__(self, case, clutch, field_matrices):
        super().__init__()
        self.case = case
        self.q0 = np.asarray(clutch["feedback"]["q"])
        self.hand = clutch["hand"]
        self.nrt0 = np.asarray(field_matrices["sdk_flange_in_base"])
        self.rt0 = np.asarray(field_matrices["rt_tcp_in_base"])
        self.fk0 = np.asarray(field_matrices["same_packet_fk_command"])
        if case == "nominal_bias":
            # Recorded local-minus-RT translation for the rejected 11:33 UTC grip.
            self.fk0 = self.rt0.copy()
            self.fk0[:3, 3] += [-.000111472, -.000513662, .000238697]
        self.target = self.rt0.copy()
        self.tool_pose = [.013, -.015, .044, -.11, .17, .22] if case == "tool" else [0.] * 6
        self.base_pose = [-.04, .08, .10, .20, -.14, .07] if case == "tool" else [0.] * 6
        self.ref_pose = [.12, .06, -.15, .22, .05, -.17] if case == "tool" else [0.] * 6
        self.tool_matrix = matrix6(self.tool_pose)
        self.model_data = Model(self)
        self.calc_fk_calls = 0
        self.phase = "released"
        self.pico_phase = multiprocessing.get_context("spawn").Value("i", RELEASED)
        self.packet = 0
        self.packet_fields = {}
        self.first_target = None
        self.updates = []
        self.send_times = []
        self.static_ticks = 0
        self.raw_opening = None
        self.release_after_two_updates = True

    def setMotionControlMode(self, mode, ec, autoPwrOffOnRtChange):
        super().setMotionControlMode(mode, ec, autoPwrOffOnRtChange)
        if mode == sdk.MotionControlMode.RtCommandMode:
            if self.case == "no_data":
                self.pico_phase.value = NO_DATA
            elif self.case == "release_pulse":
                self.pico_phase.value = RELEASE_PULSE
            block_parent_python(.343)

    def startReceiveRobotState(self, dt, fields):
        super().startReceiveRobotState(dt, fields)
        block_parent_python(.242)

    def getRtMotionController(self):
        return Track(self)

    def jointPos(self, ec):
        ec["ec"] = 0
        q = self.q0.copy()
        q[:3] += self.target[:3, 3] - self.rt0[:3, 3]
        return q.tolist()

    def posture(self, coordinate, ec):
        ec["ec"] = 0
        reported = self.nrt0.copy()
        reported[:3, 3] += self.target[:3, 3] - self.rt0[:3, 3]
        if coordinate == sdk.CoordinateType.endInRef:
            return sdk.utility.FlanInBaseToEndInRef(self.base_pose, self.toolset({}), pose6(reported))
        else:
            assert coordinate == sdk.CoordinateType.flangeInBase
        return pose6(reported)

    def baseFrame(self, ec):
        ec["ec"] = 0
        return self.base_pose.copy()

    def toolset(self, ec):
        ec["ec"] = 0
        return sdk.Toolset(sdk.Load(), sdk.Frame(self.tool_pose), sdk.Frame(self.ref_pose))

    def updateRobotState(self, timeout):
        assert self.subscribed
        if not timeout.total_seconds():
            return 0
        self.packet += 1
        if self.case == "bracket_drift" and self.packet == 2:
            self.target[0, 3] += .002
        return 1

    def getStateData(self, field, vector, size):
        assert self.subscribed and self.packet > 0
        if field == sdk.RtSupportedFields.tcpPose_m:
            assert size == 16
            measured = self.target @ self.tool_matrix
            if self.case == "corrupt":
                measured[0, 3] += .012
            vector.values = measured.ravel().tolist()
        elif field == sdk.RtSupportedFields.jointVel_m:
            assert size == 7
            vector.values = [0.] * 7
        else:
            assert field == sdk.RtSupportedFields.jointPos_m and size == 7
            vector.values = self.jointPos({})
        self.packet_fields.setdefault(self.packet, []).append(field)
        return 0

    def CANSendData(self, dtype, frames, ec):
        assert dtype == "uint8" and self.op == "idle" and not self.owned
        frame, = frames
        self.raw_opening = frame.data[1]
        assert list(frame.data) == [0, self.raw_opening, 32, 64, 32, 32, 0, 0]
        ec["ec"] = 0

    def CANReceiveData(self, ms, dtype, frame, ec):
        assert ms > 0 and dtype == "uint8" and self.op == "idle" and not self.owned
        frame.frame_id = 1
        frame.frame_type = sdk.CANType.CAN.value
        frame.frame_format = sdk.CANFormat.STANDARD.value
        frame.frame_valid_length = 8
        frame.data = [0, 0, self.raw_opening, 0, 9, 32, 0, 0]
        ec["ec"] = 0


class Track(Servo):
    def sendCommand(self, command):
        super().sendCommand(command)
        robot = self.robot
        pose = np.asarray(command.pos).reshape(4, 4).copy()
        robot.send_times.append(time.monotonic())
        if robot.first_target is None:
            robot.first_target = pose
        if np.allclose(robot.target, pose, atol=1e-12, rtol=0):
            return
        robot.target = pose
        robot.updates.append((robot.phase, robot.target.copy()))
        if robot.case == "active_no_data":
            robot.pico_phase.value = NO_DATA
        elif robot.release_after_two_updates and len(robot.updates) == 2:
            robot.pico_phase.value = RELEASED


class OfflinePico:
    def __init__(self, phase, hand, trigger):
        self.phase, self.hand = phase, hand
        self.trigger = trigger
        self.stamp = 1795587130537037056
        self.before = True
        self.release_at = None

    def get_timestamp_ns(self):
        if self.before:
            phase = self.phase.value
            if phase != NO_DATA:
                self.stamp += 10_000_000
            self.held = phase != RELEASED
            if phase == RELEASE_PULSE:
                if self.release_at is None:
                    self.release_at = time.monotonic()
                self.held = time.monotonic() - self.release_at >= .08
            self.pose = list(self.hand["pose"])
            if phase == MOVING:
                self.pose[1] += .016  # SDK +Y maps to station +Z.
        self.before = not self.before
        return self.stamp

    def get_key_value_by_name(self, name):
        return {"left_grip": self.hand["grip"] if self.held else 0., "left_trigger": self.trigger}[name]

    def get_pose_by_name(self, name):
        assert name == "left_controller"
        return self.pose.copy()

    def close(self):
        pass


def run_case(case, tmp, entry_args):
    with FIELD.open() as f:
        source = {r["event"]: r for r in map(json.loads, f)
                  if r["event"] in ("clutch_anchor", "rt_frame_check")}
    clutch, measured = source["clutch_anchor"], source["rt_frame_check"]
    robot = OfflineRobot(case, clutch, measured)
    original_session, original_hw = left_live.run_session, left_live.run_left_hardware

    def bounded(ctl, hw, wrist, pico, profile, emit, *, hand_translation=False):
        assert hand_translation == ("--no-translation-speed-cap" in entry_args
                                    or profile.get("translation_mode") == "hand")
        verify_hand_translation = hand_translation and case == "field"
        robot.release_after_two_updates = not verify_hand_translation

        def record(name, **data):
            emit(name, **data)
            if name == "ready_for_clutch":
                assert data["last_stamp"] > 0
                robot.phase = "stationary"
                robot.pico_phase.value = HELD
            elif name == "targets" and robot.phase == "stationary":
                assert not data["submitted"], "stationary hand issued a nonzero target"
                np.testing.assert_allclose(data["flange_base_requested"], robot.rt0, rtol=0, atol=1e-12)
                np.testing.assert_allclose(data["flange_base_paced"], robot.rt0, rtol=0, atol=1e-12)
                robot.static_ticks += 1
                if robot.static_ticks == 5:
                    robot.phase = "move"
                    robot.pico_phase.value = MOVING
            elif name == "targets" and verify_hand_translation and robot.phase == "move":
                requested_xyz = data["flange_base_requested"][:3, 3]
                sent = data["flange_base_paced"][:3, 3]
                np.testing.assert_allclose(robot.target[:3, 3], sent, rtol=0, atol=1e-12)
                np.testing.assert_allclose(hw.state()["command_pose"][:3, 3], sent, rtol=0, atol=1e-12)
                np.testing.assert_allclose(sent[:2], robot.rt0[:2, 3], rtol=0, atol=1e-12)
                assert robot.rt0[2, 3] - 1e-12 <= sent[2] <= requested_xyz[2] + 1e-12
                # This fixture moves the hand 16 mm vertically once at unit gain.
                if abs(sent[2] - robot.rt0[2, 3] - .016) < .0001:
                    np.testing.assert_allclose(sent, requested_xyz, rtol=0, atol=.0001)
                    positions = [robot.rt0[:3, 3]] + [pose[:3, 3] for _, pose in robot.updates]
                    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) > .0001
                    robot.pico_phase.value = RELEASED
            elif name == "clutch_stop":
                expected = "PICO input expired" if case in ("no_data", "active_no_data") else "left_grip_released"
                assert data["reason"] == expected and data["feedback"]["op"] == "idle", data
                raise KeyboardInterrupt
        return original_session(ctl, hw, wrist, pico, profile, record, duration=5.,
                                hand_translation=hand_translation)

    def to_scratch(ctl, root, profile, path, *, hand_translation=False):
        assert root == ROOT
        return original_hw(ctl, tmp, profile, path, hand_translation=hand_translation)

    real_input = left_live.PicoInput

    def fake_input(threshold, max_age):
        trigger = .5 if case == "tool" else 0.
        return real_input(threshold, max_age,
                          client_factory=partial(OfflinePico, robot.pico_phase, robot.hand, trigger))

    failure = None
    with ExitStack() as stack:
        mocks = (
            patch.object(left_live, "PicoInput", fake_input),
            patch.object(left_live_sdk, "direct_route", return_value={"src": "mock", "dst": "mock"}),
            patch.object(left_live_sdk, "local_controller_peers", return_value={"source": "mock", "sockets": []}),
            patch.object(sdk, "ArRobot", return_value=robot),
            patch.object(sdk.planner, "FollowPosition_7", side_effect=AssertionError("legacy planner")),
            patch.object(sdk, "PyTypeVectorDouble", Vector),
            patch.object(left_live, "run_session", bounded),
            patch.object(left_live, "run_left_hardware", to_scratch),
            patch.object(sys, "argv", ["teleop_ar5.py", *entry_args]),
        )
        for context in mocks:
            stack.enter_context(context)
        try:
            teleop_ar5.main()
        except RuntimeError as exc:
            failure = str(exc)

    log, = tmp.glob("logs/ar5_left_hardware/*/session.jsonl")
    with log.open() as f:
        rows = [json.loads(line) for line in f]
    assert robot.op == "idle"
    assert not robot.servo_enabled
    assert robot.raw_opening == (128 if case == "tool" else 255)
    assert not robot.subscribed and not robot.running and not robot.owned
    rt_fields = {sdk.RtSupportedFields.tcpPose_m, sdk.RtSupportedFields.jointPos_m, sdk.RtSupportedFields.jointVel_m}
    assert any(rt_fields == set(fields) for fields in robot.packet_fields.values()), robot.packet_fields
    events = [r["event"] for r in rows]
    if case in ("no_data", "release_pulse"):
        assert failure is None and "follow_started" not in events, (events, failure)
        assert robot.first_target is None and robot.calls == ["RtCommandMode", "Idle"], robot.calls
        assert events[-1] == "end" and rows[-1]["reason"] == "operator_stop"
    elif case in ("corrupt", "fk_mismatch", "bracket_drift"):
        assert failure is None and "follow_started" not in events, (events, failure)
        assert events.count("clutch_rejected") == 1
        assert rows[-1]["reason"] == "session_time_limit"
        assert robot.first_target is None and robot.calls == ["RtCommandMode", "Idle"], robot.calls
    elif case == "fk_error":
        assert robot.calc_fk_calls >= 1
        assert failure and "calcFk" in failure and "follow_started" not in events, (events, failure)
        assert robot.first_target is None and robot.calls == ["RtCommandMode", "Idle"], robot.calls
    else:
        assert failure is None, failure
        assert robot.calc_fk_calls >= 1
        if case == "nominal_bias":
            check = next(row for row in rows if row["event"] == "rt_frame_check")
            assert check["same_packet_linear_residual_m"] > .0005
            assert check["controller_fk_linear_residual_m"] < 1e-9
        assert robot.static_ticks >= 5 and robot.first_target is not None
        assert len(robot.send_times) >= 7, "ServoL must refresh a stationary target"
        np.testing.assert_allclose(robot.first_target, robot.rt0, rtol=0, atol=1e-12)
        if case == "field":
            np.testing.assert_array_equal(robot.first_target, robot.rt0)
        logic_start = next(r for r in rows if r["event"] == "follow_input")
        anchor = next(r for r in rows if r["event"] == "clutch_anchor")
        assert logic_start["sdk_stamp"] - anchor["sdk_stamp"] > 300_000_000
        assert logic_start["sample_age_ms"] < 250
        assert robot.updates and all(phase == "move" for phase, _ in robot.updates)
        assert robot.updates[-1][1][2, 3] > robot.rt0[2, 3]
        assert [e for e in events if e in ("follow_started", "clutch_stop")] == ["follow_started", "clutch_stop"]
        assert rows[-1]["reason"] == "operator_stop" and robot.calls == ["RtCommandMode","start","stop","Idle"]
    print(json.dumps(dict(case=case, field_log=str(FIELD), simulated_native_FK=True,
                          actual_log=str(log), static_ticks=robot.static_ticks,
                          first_target_max_abs_error=(float(np.max(np.abs(robot.first_target-robot.rt0)))
                                                      if robot.first_target is not None else None),
                          movement_updates=len(robot.updates), final_op=robot.op, failure=failure)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cases = ("field", "tool", "nominal_bias", "corrupt", "fk_mismatch", "fk_error", "bracket_drift",
             "no_data", "active_no_data", "release_pulse")
    parser.add_argument("--case", choices=(*cases, "all"), default="all")
    parser.add_argument("--out", type=Path)
    args, rest = parser.parse_known_args()
    rest = rest or ["--left-hardware"]
    if "--left-hardware" not in rest:
        parser.error("the offline test requires the formal --left-hardware branch")
    temp = Path(tempfile.mkdtemp(prefix="ar5-clutch-offline-", dir=args.out))
    for name in (cases if args.case == "all" else (args.case,)):
        run_case(name, temp / name, rest)
