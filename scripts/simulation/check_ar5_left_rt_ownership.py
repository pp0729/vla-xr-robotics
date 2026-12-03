"""Bounded offline AR5 RT ownership regression; the SDK robot constructor is mocked."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ar5_operator import left_live_sdk as live

sys.path.insert(0, str(live.DEFAULT_SDK))
from Release.linux import xCoreSDK_python as sdk


class Controller:
    """RT mode alone reports rtControlling, even after stopMove returns."""
    def __init__(self):
        self.op = "idle"
        self.owned = False
        self.running = False
        self.subscribed = False
        self.deny_rt = False
        self.post_release_op = "idle"
        self.post_acquire_op = "rtControlling"
        self.generation = 0
        self.calls = []
        self.reads = []
        self.model_data = object()
        self.servo_enabled = False

    def robotInfo(self, ec):
        ec["ec"] = 0
        return SimpleNamespace(type="AR5-5_0.8L-W4C5C11", joint_num=7, version="fixture", id="fixture")

    def operateMode(self, ec):
        ec["ec"] = 0
        return sdk.OperateMode.automatic

    def powerState(self, ec):
        ec["ec"] = 0
        return sdk.PowerState.on

    def operationState(self, ec):
        self.reads.append(self.op)
        ec["ec"] = 0
        return getattr(sdk.OperationState, self.op)

    def jointPos(self, ec):
        ec["ec"] = 0
        return [0.] * 7

    def posture(self, coordinate, ec):
        ec["ec"] = 0
        return [0.] * 6

    def cartPosture(self, coordinate, ec):
        pose = sdk.CartesianPosition(self.posture(coordinate, ec))
        pose.elbow = .29
        pose.hasElbow = True
        return pose

    def setMotionControlMode(self, mode, ec, autoPwrOffOnRtChange):
        assert autoPwrOffOnRtChange is False
        self.calls.append(mode.name)
        if mode == sdk.MotionControlMode.RtCommandMode:
            if self.deny_rt:
                ec["ec"] = 17
                return
            assert self.op == "idle" and not self.owned
            self.generation += 1
            self.owned = True
            self.op = self.post_acquire_op
        else:
            assert mode == sdk.MotionControlMode.Idle and self.owned and not self.running
            assert not self.servo_enabled
            self.owned = False
            self.op = self.post_release_op
        ec["ec"] = 0

    def getRtMotionController(self):
        return Servo(self)

    def model(self):
        return self.model_data

    def startReceiveRobotState(self, dt, fields):
        assert self.owned and not self.subscribed
        self.subscribed = True

    def stopReceiveRobotState(self):
        assert self.subscribed
        self.subscribed = False

    def stop(self, ec):
        raise AssertionError("unexpected controller-wide stop")


class Servo:
    def __init__(self, robot):
        assert robot.owned
        self.robot = robot
        self.generation = robot.generation

    def hasMotionError(self):
        assert self.robot.owned and self.generation == self.robot.generation
        return False

    def setFilterLimit(self, enabled, cutoff):
        assert enabled and cutoff == 100
        return True

    def setFilterFrequency(self, joint, cartesian, torque, ec):
        assert (joint, cartesian, torque) == (100, 100, 100)
        ec["ec"] = 0

    def setServoJoint(self, period, lookahead, kp, ec):
        assert (period, lookahead, kp) == (.02, .02, 0.)
        assert self.robot.subscribed and not self.robot.servo_enabled
        self.robot.servo_enabled = True
        ec["ec"] = 0

    def startMove(self, mode):
        assert mode == sdk.RtControllerMode.cartesianPosition
        assert self.robot.owned and self.generation == self.robot.generation
        assert self.robot.subscribed and self.robot.servo_enabled and not self.robot.running
        self.robot.calls.append("start")
        self.robot.running = True

    def sendCommand(self, command):
        assert self.robot.running and self.robot.servo_enabled
        assert isinstance(command, sdk.CartesianPosition)
        assert len(command.pos) == 16 and command.hasElbow and abs(command.elbow - .29) < 1e-8

    def stopMove(self):
        assert self.robot.running
        self.robot.calls.append("stop")
        self.robot.running = False
        # The controller's operationState still reports rtControlling.

    def stopServoJoint(self):
        assert self.robot.servo_enabled and not self.robot.running
        self.robot.servo_enabled = False


class OwnershipTest(unittest.TestCase):
    def setUp(self):
        self.robot = Controller()
        # Never call the physical constructor, perform route discovery, or open a socket.
        mocks = (patch.object(live, "direct_route", return_value={"src":"mock", "dst":"mock"}),
                 patch.object(live, "local_controller_peers", return_value={
                     "sockets": [], "teleop_pid": 123, "source": "ss"}),
                 patch.object(sdk, "ArRobot", return_value=self.robot),
                 patch.object(sdk.planner, "FollowPosition_7", side_effect=AssertionError("legacy planner")),
                 patch.object(live.LeftSDK, "verify_frames"),
                 patch.object(live.LeftSDK, "_check_rt_anchor", return_value=(np.eye(4), np.eye(4), np.zeros(7))),
                 patch.object(live.LeftSDK, "_read_rt_packet", return_value=(np.eye(4), np.zeros(7), {})))
        for mock in mocks:
            mock.start()
            self.addCleanup(mock.stop)
        self.events = []
        self._hardware = None

    @property
    def hw(self):
        if self._hardware is None:
            self._hardware = live.LeftSDK(lambda name, **fields: self.events.append((name, fields)))
        return self._hardware

    def event_values(self, name, key):
        return [data[key] for event, data in self.events if event == name]

    def test_clutch_release_reacquire_exit(self):
        self.hw.prepare()
        self.assertEqual(self.robot.reads[0], "idle")
        self.assertEqual(self.robot.calls, [])
        anchor = np.eye(4)
        self.hw.start_follow(anchor, permit=lambda: True)
        self.assertEqual(self.hw.state()["op"], "rtControlling")
        self.hw.stop()
        self.assertFalse(self.robot.subscribed)
        self.assertEqual(self.robot.op, "idle")
        self.hw.start_follow(anchor, permit=lambda: True)
        self.hw.close()
        self.assertEqual(self.robot.calls, ["RtCommandMode", "start", "stop", "Idle"] * 2)
        self.assertEqual(self.robot.op, "idle")
        self.assertFalse(self.robot.subscribed)

        stages = self.event_values("controller_state", "stage")
        expected = {"connected", "before_rt_acquire", "rt_acquired",
                    "after_follow_stop", "after_rt_release"}
        self.assertTrue(expected.issubset(stages), stages)
        for name in ("control_mode_call", "control_mode_receipt"):
            self.assertEqual(self.event_values(name, "goal"), ["RtCommandMode", "Idle"] * 2)
        self.assertEqual([ec["ec"] for ec in self.event_values("control_mode_receipt", "ec")], [0] * 4)
        self.assertEqual(sum(event == "servo_configure_call" for event, _ in self.events), 2)
        self.assertEqual(self.event_values("servo_configure_receipt", "ok"), [True, True])

    def test_exit_before_first_clutch(self):
        self.hw.prepare()
        self.hw.stop()
        self.hw.close()
        self.assertEqual(self.robot.calls, [])
        self.assertEqual(self.robot.op, "idle")

    def test_foreign_rt_before_startup(self):
        self.robot.op = "rtControlling"
        with self.assertRaises(RuntimeError):
            self.hw.prepare()
        self.hw.stop()
        self.hw.close()
        self.assertEqual(self.robot.calls, [])
        self.assertEqual(self.robot.op, "rtControlling")
        self.assertIn("control_conflict", [name for name, _ in self.events])

    def test_foreign_rt_between_clutches(self):
        self.hw.prepare()
        self.hw.start_follow(np.eye(4), permit=lambda: True)
        self.hw.stop()
        self.robot.op = "rtControlling"
        with self.assertRaises(RuntimeError):
            self.hw.start_follow(np.eye(4), permit=lambda: True)
        self.hw.close()
        self.assertEqual(self.robot.calls, ["RtCommandMode", "start", "stop", "Idle"])
        self.assertEqual(self.robot.op, "rtControlling")

    def test_failed_mode_receipt(self):
        self.hw.prepare()
        self.robot.deny_rt = True
        with self.assertRaises(RuntimeError):
            self.hw.start_follow(np.eye(4), permit=lambda: True)
        self.hw.close()
        self.assertEqual(self.robot.calls, ["RtCommandMode"])
        self.assertFalse(self.robot.owned)
        self.assertEqual([ec["ec"] for ec in self.event_values("control_mode_receipt", "ec")], [17])

    def test_failed_servo_configuration(self):
        self.hw.prepare()
        with patch.object(Servo, "setFilterLimit", return_value=False):
            with self.assertRaises(RuntimeError):
                self.hw.start_follow(np.eye(4), permit=lambda: True)
        self.hw.close()
        self.assertEqual(self.robot.calls, ["RtCommandMode", "Idle"])
        self.assertEqual(self.robot.op, "idle")
        self.assertNotIn("servo_configure_receipt", [name for name, _ in self.events])

    def test_release_during_servo_start(self):
        self.hw.prepare()
        with patch.object(Servo, "sendCommand") as send:
            with self.assertRaisesRegex(RuntimeError, "before first ServoL target"):
                self.hw.start_follow(np.eye(4), permit=lambda: not self.robot.running)
            send.assert_not_called()
        self.assertEqual(self.robot.calls, ["RtCommandMode", "start", "stop", "Idle"])
        self.assertFalse(self.robot.servo_enabled)

    def test_no_idle_after_accepted_release(self):
        self.hw.prepare()
        self.hw.start_follow(np.eye(4), permit=lambda: True)
        # Idle acknowledgement does not prove a new owner has left the channel.
        self.robot.post_release_op = "rtControlling"
        with self.assertRaises((RuntimeError, TimeoutError)):
            self.hw.stop()
        self.hw.close()
        self.assertEqual(self.robot.calls, ["RtCommandMode", "start", "stop", "Idle"])
        self.assertEqual(self.robot.op, "rtControlling")

    def test_unexpected_operation_after_rt_selection(self):
        self.hw.prepare()
        self.robot.post_acquire_op = "jog"
        with self.assertRaises(RuntimeError):
            self.hw.start_follow(np.eye(4), permit=lambda: True)
        self.hw.close()
        self.assertNotIn("start", self.robot.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
