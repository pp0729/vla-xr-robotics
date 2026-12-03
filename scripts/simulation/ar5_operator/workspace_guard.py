"""Directional workspace check for AR5-5_0.8L. Only Cartesian targets are sent."""
import math

import numpy as np

# Nominal left-arm dimensions verified against the shipped left MJCF and
# archived xCore local getCartPose(q, flange). All distances are in metres.
SHOULDER_Z = .1745
UPPER_Z, FORE_Z, OFFSET_X, WRIST_Z = .332, .278, .0105, .090
UPPER = math.hypot(UPPER_Z, OFFSET_X)
FORE = math.hypot(FORE_Z, OFFSET_X)
STRAIGHT_J4 = math.atan2(OFFSET_X, UPPER_Z) + math.atan2(OFFSET_X, FORE_Z)
# Allow motion away from either boundary even if already inside its buffer.
MAX_EXTENSION = UPPER + FORE - .002
MAX_WRIST_PITCH = math.radians(58.)  # two degrees inside the left J6 +/-60 limits


def _rz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _ry(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _rx(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def _shoulder_to_wrist(q3, q4):
    c, s = math.cos(q4), math.sin(q4)
    x = OFFSET_X * (1. - c) + FORE_Z * s
    return np.array([math.cos(q3) * x, math.sin(q3) * x,
                     UPPER_Z + OFFSET_X * s + FORE_Z * c])


def nominal(q):
    q1, q2, q3, q4, q5, q6, q7 = q
    shoulder = _rz(q1) @ _ry(q2)
    wrist = shoulder @ _shoulder_to_wrist(q3, q4)
    orientation = shoulder @ _rz(q3) @ _ry(q4) @ _rz(q5) @ _ry(q6) @ _rx(q7)
    flange = wrist + WRIST_Z * orientation[:, 2]
    flange[2] += SHOULDER_Z
    return wrist, flange, orientation


def _angle_distance(a, b):
    return abs(math.remainder(a - b, 2 * math.pi))


def predicted_wrist_pitch(wrist, orientation, q):
    """J6 on the current angular branch holding the measured J3 locally fixed."""
    cos_ext = (wrist @ wrist - UPPER**2 - FORE**2) / (2 * UPPER * FORE)
    if cos_ext < -1.0000001 or cos_ext > 1.0000001:
        return None
    q4 = STRAIGHT_J4 + math.copysign(math.acos(np.clip(cos_ext, -1., 1.)), q[3] - STRAIGHT_J4)
    local = _shoulder_to_wrist(q[2], q4)
    rho = math.hypot(wrist[0], wrist[1])
    if rho < 1e-8 or abs(local[1]) > rho + 1e-8:
        return None
    azimuth = math.atan2(wrist[1], wrist[0])
    offset = math.asin(np.clip(local[1] / rho, -1., 1.))
    q1 = min((azimuth - offset, azimuth - math.pi + offset), key=lambda a: _angle_distance(a, q[0]))
    inplane = math.cos(q1) * wrist[0] + math.sin(q1) * wrist[1]
    q2 = math.atan2(inplane, wrist[2]) - math.atan2(local[0], local[2])
    relative = (_rz(q1) @ _ry(q2) @ _rz(q[2]) @ _ry(q4)).T @ orientation
    return math.atan2(-relative[2, 0], math.hypot(relative[0, 0], relative[1, 0]))


def blocked_direction(q, measured, target):
    """Only accept/reject a paced flange target; never command a predicted joint pose."""
    q = np.asarray(q)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("workspace check requires fresh seven-axis feedback")
    wrist, flange, rotation = nominal(q)
    measured_rot = measured[:3, :3]
    # Reject incompatible geometry rather than using an unregistered nominal
    # model. Evaluate displacements relative to the *measured* flange below.
    discrepancy = math.acos(np.clip((np.trace(measured_rot.T @ rotation) - 1.) / 2., -1., 1.))
    if np.linalg.norm(flange - measured[:3, 3]) > .002 or discrepancy > math.radians(.4):
        raise ValueError(f"左臂工作空间模型与实测法兰不一致（{1000*np.linalg.norm(flange - measured[:3, 3]):.2f} mm / "
                         f"{math.degrees(discrepancy):.2f}°），本次握持已停止。")
    goal_rotation = (target[:3, :3] @ measured_rot.T) @ rotation
    goal_wrist = wrist + target[:3, 3] - measured[:3, 3] - WRIST_Z * (goal_rotation[:, 2] - rotation[:, 2])
    radius = np.linalg.norm(wrist)
    goal_radius = np.linalg.norm(goal_wrist)
    if goal_radius > max(MAX_EXTENSION, radius) + 1e-8:
        return "extension"
    pitch = predicted_wrist_pitch(goal_wrist, goal_rotation, q)
    if pitch is None:
        return "no_nearby_branch"
    if abs(pitch) > max(MAX_WRIST_PITCH, abs(q[5])) + 1e-7:
        return "wrist_pitch"
    return None
