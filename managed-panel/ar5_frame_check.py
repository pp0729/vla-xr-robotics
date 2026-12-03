#!/usr/bin/env python3
"""PICO-only physical frame calibration and signed displacement preview for an AR5 base."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import time

import numpy as np


def rotation(value):
    r = np.asarray(value, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0)
            or not math.isclose(np.linalg.det(r), 1, abs_tol=1e-8)):
        raise ValueError("方向矩阵无效（应为右手正交旋转）")
    return r


def units(deltas):
    vectors = np.asarray(deltas, dtype=float)
    if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
        raise ValueError("需要三条有效的三维位移")
    lengths = np.linalg.norm(vectors, axis=1)
    if (lengths < .025).any():
        raise ValueError("位移过短，方向无法可靠辨认")
    result = vectors / lengths[:, None]
    gram = result @ result.T
    if np.max(np.abs(gram - np.eye(3))) > math.sin(math.radians(20)):
        raise ValueError("三条划线偏离直角超过 20°，请核对轴标和划线方向")
    return result


def angle_error(a, b):
    return math.degrees(math.acos(np.clip(
        a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.)))


def _proper_fit(src, dst):
    u, _, vt = np.linalg.svd(dst.T @ src)
    correction = np.diag([1., 1., np.linalg.det(u @ vt)])
    return rotation(u @ correction @ vt)


def fit_xz(x, z):
    """Two noncollinear physical directions determine a proper rotation."""
    pair = np.asarray([x, z], dtype=float)
    if pair.shape != (2, 3) or not np.isfinite(pair).all():
        raise ValueError("X、Z 必须是有限三维位移")
    lengths = np.linalg.norm(pair, axis=1)
    if min(lengths) < .025:
        raise ValueError("需要两条有效的 X、Z 位移")
    error = abs(90. - angle_error(x, z))
    if error > 12:
        raise ValueError(f"X、Z 夹角偏离直角 {error:.1f}°，容许 12°")
    return _proper_fit(pair / lengths[:, None], BASE_UNITS[:2])


def compose_site(base_from_raw, station_from_raw):
    return rotation(rotation(base_from_raw) @ rotation(station_from_raw).T)


def unique_tag():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def write_site(path, original_bytes, matrix, evidence, *, add_bottle_center=False):
    """Publish the physical direction map and its signed observations together."""
    if path.read_bytes() != original_bytes:
        raise ValueError("采集期间现场配置已更改，请退出后重新标定")
    profile = json.loads(original_bytes)
    rotation(profile["base_from_station_rotation"])
    profile["base_from_station_rotation"] = rotation(matrix).tolist()
    profile["pico_direction_check"] = evidence
    if add_bottle_center and "grasp_center_in_flange_mm" not in profile:
        profile["grasp_center_in_flange_mm"] = [0., 0., 140.]
    return publish_site(path, original_bytes, profile)


def publish_site(path, original_bytes, profile):
    updated = (json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    backup = None
    mode = 0o600
    if original_bytes is not None:
        if path.read_bytes() != original_bytes:
            raise ValueError("现场配置已更新，本次取消写入")
        backup = path.with_name(path.name + "." + unique_tag() + ".bak")
        mode = stat.S_IMODE(path.stat().st_mode)
        with backup.open("xb") as fp:
            os.fchmod(fp.fileno(), mode)
            fp.write(original_bytes)
            fp.flush()
            os.fsync(fp.fileno())
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
            tmp_name = fp.name
            os.fchmod(fp.fileno(), mode)
            fp.write(updated)
            fp.flush()
            os.fsync(fp.fileno())
        if original_bytes is None:
            # First calibration must never overwrite an existing station profile.
            os.link(tmp_name, path)
        else:
            if path.read_bytes() != original_bytes:
                raise ValueError("现场配置已更新，本次取消写入")
            os.replace(tmp_name, path)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return backup


class PicoPoints:
    """Two stationary button-marked points per direction, counting only fresh coherent frames."""
    def __init__(self, xrt, hand="left"):
        self.xrt = xrt
        if hand not in ("left", "right"):
            raise ValueError("不支持的手柄")
        self.hand_name = "左" if hand == "left" else "右"
        self.get_pose = getattr(xrt, f"get_{hand}_controller_pose")
        self.get_grip = getattr(xrt, f"get_{hand}_grip")
        self.stamp = 0
        self.last_host = None
        self.gaps = 0
        self.strokes = []

    def next_sample(self, deadline):
        while time.monotonic() < deadline:
            before = int(self.xrt.get_time_stamp_ns())
            xyzq = np.asarray(self.get_pose(), dtype=float)
            grip = float(self.get_grip())
            after = int(self.xrt.get_time_stamp_ns())
            now = time.monotonic()
            if before == after and self.stamp > 0 and 0 < after < self.stamp:
                raise ValueError("PICO 时间戳倒退，请保持同一定位空间重新标定")
            if (after == before and after > self.stamp and xyzq.shape == (7,)
                    and np.isfinite(xyzq).all() and .9 <= np.linalg.norm(xyzq[3:]) <= 1.1
                    and 0 <= grip <= 1):
                if self.last_host is not None and (
                        now - self.last_host > .5 or (after - self.stamp) * 1e-9 > .5):
                    self.gaps += 1
                self.last_host, self.stamp = now, after
                return now, xyzq, grip
            time.sleep(.004)
        raise ValueError(f"等待新鲜 PICO {self.hand_name}手数据或握把标点超时；确认头显内 PC Service 为 working")

    def point(self, label, observer=None):
        if observer is None:
            print(f"  {label} — 定住。侧握先全松，再握到底，等“已记录”后松开。", flush=True)
        deadline = time.monotonic() + 90
        armed = False
        released_since = None
        samples = []
        while True:
            now, pose, grip = self.next_sample(deadline)
            if self.gaps:
                raise ValueError("PICO 数据间隔超过 0.5 秒，当前定位空间的连续性无法确认。恢复追踪后重开标定。")
            if observer is not None:
                observer(now, pose[:3])
            if not armed:
                if grip >= .2:
                    released_since = None
                elif released_since is None:
                    released_since = now
                else:
                    armed = now - released_since >= .06
                continue
            if grip < .85:
                samples.clear()
                continue
            samples.append((now, pose[:3].copy()))
            while len(samples) > 1 and now - samples[1][0] >= .20:
                samples.pop(0)
            if len(samples) < 5 or now - samples[0][0] < .20:
                continue
            positions = np.array([xyz for _, xyz in samples])
            middle = np.median(positions, axis=0)
            if np.linalg.norm(positions - middle, axis=1).max() <= .004:
                print(f"  {label}已记录。松开侧握。\a", flush=True)
                return {"xyz_m": middle.tolist(), "quat_xyzw": pose[3:].tolist(),
                        "sdk_stamp_ns": self.stamp}

    def stroke(self, label):
        while True:
            print(f"\n{label}。在空处平移约 15–20 cm。", flush=True)
            start = self.point("起点")
            origin = np.asarray(start["xyz_m"])
            peak = 0.
            frame_count = 0
            started = time.monotonic()
            next_report = started + .5

            def observe(now, xyz):
                nonlocal peak, frame_count, next_report
                current = float(np.linalg.norm(xyz - origin))
                peak = max(peak, current)
                frame_count += 1
                if now >= next_report:
                    print(f"  {self.hand_name}手柄距起点 {current * 100:.1f} cm，途中最远 {peak * 100:.1f} cm"
                          f"（已读 {frame_count} 个新帧）。", flush=True)
                    next_report = now + .75

            print("  从起点 A 松握单程走到 B；手柄留在 B，在 B 握侧握标终点。"
                  "听到“终点已记录”才移回。", flush=True)
            end = self.point("终点", observe)
            delta = np.asarray(end["xyz_m"]) - origin
            distance = np.linalg.norm(delta)
            elapsed = time.monotonic() - started
            print(f"  端点距离 {distance * 100:.1f} cm，途中最远 {peak * 100:.1f} cm，"
                  f"起点至终点采样 {elapsed:.1f} 秒、{frame_count} 个新帧；"
                  f"原始 PICO 位移（mm） {xyz_mm(delta)}。", flush=True)
            if .06 <= distance <= .45:
                self.strokes.append({"label": label, "start": start, "end": end,
                                     "peak_from_start_m": peak, "fresh_samples": frame_count,
                                     "raw_delta_m": delta.tolist()})
                print("  已接受。下一条将重新标起点。", flush=True)
                return delta
            if distance < .06 and peak >= .06:
                print("  PICO 途中曾读到较大位移，记录终点时位置又靠近了起点。"
                      "请停在远端 B 握侧握，确认记录后再把手移回。")
            elif distance < .06:
                print(f"  在两次标点之间，PICO 的{self.hand_name}手柄原始位置始终在起点 6 cm 内。"
                      f"若手已到 B，请看实时厘米数；若仍很小，核对头显能看见{self.hand_name}手从 A 到 B 的整段路径。")
            else:
                print("  两点相距超过 45 cm，请缩短划线。")
            print("  未写入本条标定，接受范围为 6–45 cm。只重做当前一条。", flush=True)


@contextmanager
def station_lock():
    with open("/tmp/ar5_test_serial.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("现场已有机械臂会话。请在原终端正常结束遥操，再从当前手臂的面板打开校准。") from exc
        yield


def verify_mapping(root):
    source = root / "logs/ar5_operator/active_mapping_camera_b.json"
    profile_path = root / "configs/ar5_mapping_camera_b.json"
    mapping_bytes = source.read_bytes()
    profile_bytes = profile_path.read_bytes()
    data = json.loads(mapping_bytes)["mapping"]
    if data.get("verified_by_user_directions") is not True or (
            data.get("profile_sha256") != hashlib.sha256(profile_bytes).hexdigest()):
        raise ValueError("当前 B 场景有效映射与本地配置不匹配")
    fixed = rotation(json.loads(profile_bytes)["station_from_sdk_fixed"])
    if not np.allclose(fixed, rotation(data["fixed_station_from_sdk"]), rtol=0, atol=1e-9):
        raise ValueError("当前 B 场景底层轴映射不一致")
    yaw = float(data["horizontal_correction_yaw_rad"])
    c, s = math.cos(yaw), math.sin(yaw)
    expected = np.array([[c,-s,0],[s,c,0],[0,0,1]]) @ fixed
    station = rotation(data["effective_station_from_sdk"])
    if not np.allclose(expected, station, rtol=0, atol=1e-9):
        raise ValueError("B 场景实际旋转与记录不一致")
    return station, (mapping_bytes, profile_bytes)


BASE_LABELS = (
    "1/5 基座 +X：从左臂底盘侧面定位直边中点垂直指向底盘圆心；按本工位已确认方向，从基座朝固定场景平移",
    "2/5 基座 +Z：从安装底面垂直指向左臂本体；本台底盘水平安装时竖直向上",
    "3/5 基座 +Y 独立验证：从 +Z 一侧俯视底盘，将 +X 箭头逆时针转 90°，沿此箭头平移",
)
BASE_UNITS = np.eye(3)[[0, 2, 1]]
OPERATOR_LABELS = (
    "4/5 自然站好，左手柄沿身体正左方平移，双肩不转",
    "5/5 保持刚才的站位，可先换个舒服的腕姿，再沿身体正右方平移，双肩不转",
)
METHOD = "physical_xz_y_holdout_operator_pair_v2"


def xyz_mm(delta):
    return "  ".join(f"{axis} {value * 1000:+.1f}" for axis, value in zip("XYZ", delta))


def capture(points, current, *, preview=False, evidence=None, base_labels=BASE_LABELS, operator_labels=OPERATOR_LABELS):
    if preview:
        deltas = []
        for label in ("身体正右方", "身体正前方", "竖直向上"):
            raw = points.stroke(label)
            deltas.append(raw)
            print(f"现有映射预计的基座位移（mm）  {xyz_mm(current @ raw)}")
        if np.linalg.det(units(deltas)) <= 0:
            raise ValueError("右、前、上的手势次序不符，请从同一站位重复预览。")
        return None

    while True:
        raw_x = points.stroke(base_labels[0])
        raw_z = points.stroke(base_labels[1])
        try:
            fitted = fit_xz(raw_x, raw_z)
        except ValueError as exc:
            print(f"{exc}。对照底盘重新采 X、Z；Ctrl+C 取消。")
            continue
        for attempt in range(2):
            raw_y = points.stroke(base_labels[2])
            mapped_y = fitted @ raw_y
            y_error = angle_error(mapped_y, BASE_UNITS[2])
            prior = f"旧映射 {xyz_mm(current @ raw_y)} mm；" if current is not None else ""
            print(f"独立 +Y 实验：{prior}新映射 {xyz_mm(mapped_y)} mm。"
                  f" 新方向偏差 {y_error:.1f}°（容许 10°）。")
            if y_error <= 10:
                break
            if attempt == 0:
                print("先核对俯视时的 +Y，再采一次 +Y。Ctrl+C 可退出。")
            else:
                print("两次独立 +Y 均未通过；请重新核实侧面定位面和安装底面，从 +X、+Z 重新采集。")
        if y_error <= 10:
            break

    print("后两条记录你此刻身体的左右。站在平常位置即可；偏着站也可得到斜向基座向量。")
    while True:
        left = points.stroke(operator_labels[0])
        right = points.stroke(operator_labels[1])
        left_base, right_base = fitted @ left, fitted @ right
        opposite_error = angle_error(left_base, -right_base)
        print(f"身体左，预计基座位移（mm）  {xyz_mm(left_base)}")
        print(f"身体右，预计基座位移（mm）  {xyz_mm(right_base)}")
        print(f"左右偏离反向 {opposite_error:.1f}°（容许 10°）。这两条记录你的站位方向；基座轴标由前面的三条核对。")
        if opposite_error <= 10:
            break
        print("两条含有不同的前后或上下分量。保持站位，沿同一条与双肩平行的直线往返。只重采身体左右；Ctrl+C 可退出。")

    if evidence is not None:
        evidence.update(
            schema=1, method=METHOD, checked_utc=datetime.now(timezone.utc).isoformat(),
            fit_axis_order=["+X", "+Z"], raw_axis_strokes_m=[raw_x.tolist(), raw_z.tolist()],
            independent_y={"raw_xyz_m": raw_y.tolist(), "base_xyz_m": mapped_y.tolist(),
                           "error_deg": y_error},
            operator_left_unit_base=(left_base / np.linalg.norm(left_base)).tolist(),
            operator_right_unit_base=(right_base / np.linalg.norm(right_base)).tolist(),
            operator_pair_error_deg=opposite_error, base_from_sdk=fitted.tolist(),
            marked_strokes=points.strokes,
        )
    return fitted


def select_grasp_center(profile):
    if "grasp_center_in_flange_mm" in profile:
        print(f"本工位已保存法兰到抓取中心 {profile['grasp_center_in_flange_mm']} mm，沿用此值。")
        return False
    print("本工位尚未保存抓取中心。已量过的左臂瓶夹具为同轴安装，从法兰贴合面到两指垫接触中心 140 mm。")
    while True:
        choice = input("仍装着这套夹具请输入 140；仅标定方向、保留法兰控制点按回车；q 取消：").strip().lower()
        if choice in ("140", ""):
            return choice == "140"
        if choice == "q":
            raise ValueError("已取消，现场配置保留")


def run(root, *, preview=False):
    root = root.expanduser().resolve()
    path = root / "configs/ar5_left_bottle_site.json"
    original = path.read_bytes()
    profile = json.loads(original)
    station, saved_inputs = verify_mapping(root)
    old_site = rotation(profile["base_from_station_rotation"])
    current = rotation(old_site @ station)
    record = profile.get("pico_direction_check")
    if record is not None:
        if not isinstance(record, dict) or record.get("schema") != 1:
            raise ValueError("现场方向记录格式错误")
        current = rotation(record["base_from_sdk"])
        fitted_station = rotation(record["station_from_sdk_at_fit"])
        if not np.allclose(old_site @ fitted_station, current, rtol=0, atol=1e-8):
            if preview:
                raise ValueError("标定记录与现场轴矩阵不一致，请运行方向校准")
            print("已检测到现场轴矩阵与标定记录不一致。请重新核对三轴；完整标定通过后会一并更新。")
    print("只读取 PICO 左手柄。机械臂可保持下电。本向导以左臂安装底盘为参考，不采集相机或头显朝向。")
    print("PICO 重新居中或重置定位空间后，须用底盘方向重新校准。")
    add_center = False
    if not preview:
        print("先找左臂底盘的安装底面和侧面定位面。对照 AR5 V2.0 手册 §3.2 图 3-2（左臂）及图 5-4（底盘安装图）。")
        print("图 5-4 的底盘圆周有一段削平直边；请核对该直边和实际侧面定位面。可将直边中点→底盘圆心的 +X 箭头平行标在桌上。")
        print("若底盘被支架挡住，请让安装者按左臂安装图指明 +X 并在桌面标箭头。电缆出口、横梁方向、手腕朝向都不能单独确定 +X。")
        print("共五条：底盘 +X、+Z、+Y，然后身体左、右。每条单程划线。终点已记录后才可把手移回胸前，再为下一条选起点。"
              "侧握把只标记静止端点；移动时松开，食指扳机不用按。全程保持同一 PICO 定位空间。")
        choice = input("已认出定位面，且同意检查通过后保存，按回车开始；其余输入退出：").strip()
        if choice:
            print("已退出，未改动现场配置。")
            return
        add_center = select_grasp_center(profile)
    evidence = {}
    import xrobotoolkit_sdk as xrt
    xrt.init()
    try:
        fitted = capture(PicoPoints(xrt), current, preview=preview, evidence=evidence)
    finally:
        xrt.close()
    if fitted is None:
        return
    if verify_mapping(root)[1] != saved_inputs:
        raise ValueError("方向采集期间 B 场景输入映射有变化，请重新标定。")
    evidence["station_from_sdk_at_fit"] = station.tolist()
    evidence["tracking_source"] = "PICO left_controller pose in SDK tracking space"
    evidence["active_mapping_sha256"] = hashlib.sha256(saved_inputs[0]).hexdigest()
    backup = write_site(path, original, compose_site(fitted, station), evidence, add_bottle_center=add_center)
    if add_center:
        print("已同时保存同轴瓶夹具的抓取中心 [0, 0, 140] mm。")
    print(f"方向已保存至 {path}。返回面板后用「启动遥操」。原配置备份在 {backup}")


RIGHT_BASE_LABELS = (
    "1/5 右臂基座 +X：从右底盘自己的侧面定位面垂直指向右底盘内部，沿这根箭头平移",
    "2/5 右臂基座 +Z：从右底盘的安装贴合面垂直指向右臂本体；水平底面朝下安装时，手柄竖直向上",
    "3/5 右臂基座 +Y 独立验证：站在 +Z 一侧看向右底盘，沿 +X 箭头逆时针转 90° 的方向平移",
)
RIGHT_OPERATOR_LABELS = (
    "4/5 双肩不转，右手柄沿身体正左方平移",
    "5/5 保持同一站位，右手柄沿身体正右方平移",
)


def right_tool_setup(profile):
    """Record the configured CAN node and the actual control point of the right tool."""
    result = dict(profile)
    # Node and position-command settings follow the installed OmniPicker protocol.
    # The panel keeps its checked physical reply in a separate identity-bound record.
    result.setdefault("wrist_enabled", True)
    result.setdefault("wrist_can_node_id", 1)
    result.setdefault("bottle_can_d2_d5", [32, 64, 32, 32])
    if (type(result["wrist_enabled"]) is not bool or type(result["wrist_can_node_id"]) is not int
            or not 0 <= result["wrist_can_node_id"] <= 0x7ff):
        raise ValueError("右腕现场配置与本版 OmniPicker 协议不符")
    controls = result["bottle_can_d2_d5"]
    if (not isinstance(controls, list) or len(controls) != 4
            or any(type(v) is not int or not 0 <= v <= 255 for v in controls)):
        raise ValueError("右腕现场配置需要四个 CAN 控制参数")
    print(f"右腕 CAN 节点 {result['wrist_can_node_id']}，可在右臂面板登记实测节点并核验反馈。")
    center = result.get("grasp_center_in_flange_mm")
    if center is None:
        print("右臂当前以法兰中心跟手。已实测右夹具时可在这里设置指垫中心。")
    else:
        print(f"已保存右臂抓取中心 {center} mm。")
    print("同轴安装时，从右腕法兰与转接件贴合面量到两块指垫夹住物体的接触中心，"
          "沿法兰向外为 +Z。偏心安装请用图纸或实测的法兰坐标 X Y Z。")
    while True:
        value = input("回车保留当前值；输入实测轴向长度（mm）或三个实测分量 X Y Z（mm）；"
                      "f 用法兰中心，q 取消：").strip().lower()
        if not value:
            break
        if value == "q":
            raise ValueError("已取消工具设置")
        if value == "f":
            result.pop("grasp_center_in_flange_mm", None)
            break
        try:
            components = list(map(float, value.replace(",", " ").split()))
        except ValueError:
            components = []
        if len(components) == 1 and components[0] > 0:
            components = [0.0, 0.0, components[0]]
        if len(components) == 3 and all(map(math.isfinite, components)) and 1 <= math.hypot(*components) <= 500:
            result["grasp_center_in_flange_mm"] = components
            break
        print("请输入法兰局部 mm 值，本夹具的偏距长度范围为 1–500 mm。")
    return result


def run_right(root, *, preview=False):
    root = root.expanduser().resolve()
    sys.path.insert(0, str(root / "scripts/simulation"))
    from ar5_operator.right_station import MODEL, read_identity, resolve_direction

    arm_id = read_identity(root)
    path = root / "configs/ar5_right_bottle_site.json"
    original = path.read_bytes() if path.exists() else None
    profile = (json.loads(original) if original is not None else
               dict(arm="right", arm_id=arm_id, model=MODEL, translation_mode="hand", speed_mm_s=5.0))
    if not isinstance(profile, dict) or (profile.get("arm"), profile.get("arm_id"), profile.get("model")) != ("right", arm_id, MODEL):
        raise ValueError("右臂工位配置的设备身份与面板回读不一致，请核对设备和配置")
    try:
        effective = resolve_direction(root, profile)["pico_direction_check"]
        existing = rotation(effective["base_from_sdk"])
    except (OSError, TypeError, ValueError, KeyError) as exc:
        if preview:
            raise ValueError(f"右臂方向预览不可用：{exc}") from exc
        existing = None
        print(f"现有方向不可用，可用右手柄重新测量。{exc}")
    else:
        if effective["method"] == "shared_left_parallel_bases_v1":
            print("右臂当前沿用同向左基座的方向标定。")
    print("方向采集使用 PICO 右手柄。请戴好头显，保持同一定位空间。")
    tool_only = False
    if not preview:
        print("请看右臂自己的安装底盘。《AR5 V2.0 产品硬件安装手册》§3.2 图 3-3 是右臂图。"
              "先找到安装底面与侧面定位面，把从定位面垂直向内的 +X 箭头平行标在桌上。"
              "若支架遮挡定位面，请按右臂安装图或实际定位标记确认 +X。")
        print("你可以站在平常操作位置，在空处平行划线。相机和头显朝向不参与方向计算。"
              "依次采右基座 +X、+Z、+Y、身体左、身体右。每条独立选起点，"
              "定住握侧握标起点，松握单程平移，在远端定住再握侧握标终点。"
              "听到终点记录后可移回胸前。")
        extra = "已有方向，只改右夹具输入 t；" if existing is not None else ""
        choice = input(f"已确认右底盘方向按回车开始；{extra}q 退出：").strip().lower()
        tool_only = choice == "t" and existing is not None
        if choice and not tool_only:
            print("已退出右臂标定。")
            return
        profile = right_tool_setup(profile)
    if not tool_only:
        station, saved_inputs = verify_mapping(root)
        import xrobotoolkit_sdk as xrt
        evidence = {}
        xrt.init()
        try:
            fitted = capture(PicoPoints(xrt, "right"), existing, preview=preview, evidence=evidence,
                             base_labels=RIGHT_BASE_LABELS, operator_labels=RIGHT_OPERATOR_LABELS)
        finally:
            xrt.close()
        if fitted is None:
            return
        if verify_mapping(root)[1] != saved_inputs:
            raise ValueError("采集期间工位输入映射发生变化，请重新标定右臂。")
        evidence.update(hand="right", station_from_sdk_at_fit=station.tolist(),
                        tracking_source="PICO right_controller pose in SDK tracking space",
                        active_mapping_sha256=hashlib.sha256(saved_inputs[0]).hexdigest())
        profile.update(base_from_station_rotation=compose_site(fitted, station).tolist(),
                       pico_direction_check=evidence)
    if read_identity(root) != arm_id:
        raise ValueError("采集期间右臂身份发生变化，本次没有保存")
    backup = publish_site(path, original, profile)
    center = profile.get("grasp_center_in_flange_mm")
    print(f"已保存右臂工位配置到 {path}。右臂控制点为"
          f"{'法兰中心' if center is None else str(center) + ' mm（法兰局部）'}。")
    print("右臂使用左臂平滑跟随器的平移速度上限，手柄平移倍率 1:1。")
    if backup:
        print(f"原右臂配置备份在 {backup}")
    print("返回右臂面板后，可用「启动遥操」。PICO 重置定位空间后需要重新核对方向。")


def main():
    parser = argparse.ArgumentParser(description="AR5 方向校准：仅读取所选 PICO 手柄")
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--project", type=Path, default=Path.home()/"projects/XRoboToolkit-Teleop-Sample-Python")
    parser.add_argument("--preview", action="store_true", help="预览右、前、上对应的基座位移，不写配置")
    args = parser.parse_args()
    try:
        with station_lock():
            if args.arm == "right":
                with open("/tmp/ar5_right_serial.lock", "a") as right_lock:
                    try:
                        fcntl.flock(right_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError("右臂会话正在使用工位配置，请正常退出后再校准") from exc
                    run_right(args.project, preview=args.preview)
            else:
                run(args.project, preview=args.preview)
    except (ValueError, OSError, KeyError, RuntimeError, ImportError, EOFError) as exc:
        print(f"方向检查中止：{exc}")
        return 1
    except KeyboardInterrupt:
        print("方向检查已取消。")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
