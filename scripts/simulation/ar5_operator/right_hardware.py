"""Right station binding and per-target workspace checks for smooth ServoL."""
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path

import numpy as np

from .left_live_sdk import pose_difference, transform
from .left_live_site import validate_profile
from .right_station import SITE, resolve_direction, right_wrist_bounds, wrist_node_id


def load_right_profile(path, project):
    if path.resolve() != (project / "configs" / SITE).resolve():
        raise ValueError("请选择本项目右臂的独立标定配置")
    raw = resolve_direction(project, json.loads(path.read_text(encoding="utf-8")))
    from .hand_follow import COMMAND_SPEED_M_S
    # Both physical hand-follow entries use the same tracker ceiling, in m/s.
    raw = {**raw, "speed_mm_s": 1000. * COMMAND_SPEED_M_S}
    if type(raw.get("wrist_enabled")) is not bool:
        raise ValueError("右臂配置缺少腕口选择")
    if raw["wrist_enabled"]:
        raw["wrist_can_node_id"] = wrist_node_id(raw)
    if raw["wrist_enabled"] and raw.get("bottle_can_d2_d5") != [32, 64, 32, 32]:
        raise ValueError("右腕参数与本工位已核验的 CAN 协议不符")
    if not raw["wrist_enabled"]:
        # Shared numeric validator includes the jaw fields; disabled wrist sends nothing.
        raw.setdefault("bottle_can_d2_d5", [32, 64, 32, 32])
    return {**raw, **validate_profile(raw, path)}


@contextmanager
def right_arm_lock():
    with Path("/tmp/ar5_right_serial.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("右臂面板或其他右臂会话仍在使用控制器") from exc
        yield


def read_limits(hw):
    limits = hw.sdk.PyTypeVectorArrayDouble2()
    enabled = hw.call(hw.robot.getSoftLimit, limits)
    pairs = np.asarray(limits.content(), dtype=float)
    if (not enabled or pairs.shape != (7, 2) or not np.isfinite(pairs).all()
            or np.any(pairs[:, 0] >= pairs[:, 1])):
        raise RuntimeError("右臂控制器的七轴软限位未启用或回读无效")
    return pairs


def margins(q, limits):
    """Signed distances to controller bounds and both edges of the coupled wrist."""
    low7, high7 = right_wrist_bounds(math.degrees(float(q[5])))
    limits = limits.copy()
    limits[6, 0] = max(limits[6, 0], math.radians(low7))
    limits[6, 1] = min(limits[6, 1], math.radians(high7))
    return np.stack((q - limits[:, 0], limits[:, 1] - q), axis=1)


def check_current(q, limits):
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all() or np.min(margins(q, limits)) < -1e-9:
        raise ValueError("右臂当前反馈超出关节/腕部联动范围，请先在面板核对并恢复")
    return q


def check_target(hw, q, measured, target):
    """Test the same local branch that ServoL starts from, without issuing joint targets."""
    q = check_current(q, hw._right_limits)
    frame = hw.sdk.model.SegmentFrame.flange
    local = transform(hw._model.getCartPose(q.tolist(), frame))
    distance, angle = pose_difference(local, measured)
    if distance > .002 or angle > math.radians(.4):
        raise ValueError(f"右臂 SDK 局部模型与同帧法兰相差 {distance*1000:.2f} mm / {math.degrees(angle):.2f}°")
    # Apply the pending base-frame displacement/rotation to local FK at the
    # measured joints, so a verified small nominal/controller offset is not an IK step.
    goal = local.copy()
    goal[:3, 3] += target[:3, 3] - measured[:3, 3]
    goal[:3, :3] = target[:3, :3] @ measured[:3, :3].T @ local[:3, :3]
    travel, rotation = pose_difference(goal, local)
    if travel < 1e-9 and rotation < 1e-7:
        return None
    elbow = (hw._servo_command.elbow if hw._servo_command.hasElbow else hw._right_rt_elbow)
    if not math.isfinite(elbow):
        raise ValueError("右臂臂角回读无效")
    solved = []
    rc = hw._model.getJointPosNearst(goal.flatten().tolist(), elbow, q.tolist(), solved)
    if rc != 0:
        return "no_nearby_branch"
    proposed = np.asarray(solved, dtype=float)
    if proposed.shape != (7,) or not np.isfinite(proposed).all():
        raise ValueError("右臂局部逆解缺少七轴有限值")
    if np.max(np.abs(proposed - q)) > math.radians(5.):
        return "no_nearby_branch"
    check = transform(hw._model.getCartPose(proposed.tolist(), frame))
    residual, angular = pose_difference(check, goal)
    if residual > .0005 or angular > .002:
        return "no_nearby_branch"
    try:
        after = margins(proposed, hw._right_limits)
    except ValueError:
        return "joint_limit"
    before = margins(q, hw._right_limits)
    # At an edge allow holding and inward steps; discard outward travel within 2°.
    if np.any(after < np.minimum(before, math.radians(2.)) - 1e-7):
        return "joint_limit"
    return None
