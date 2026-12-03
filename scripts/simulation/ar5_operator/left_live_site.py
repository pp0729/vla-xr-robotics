"""Physical left station profile; the Cartesian translation speed is in mm/s."""
import json
import math
from pathlib import Path

import numpy as np


def _rotation(values, path, label):
    rotation = np.asarray(values, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)):
        raise ValueError(f"{path}: {label} must be a proper rotation")
    return rotation


def resolve_live_axes(profile, mapping):
    """Keep the measured raw→base calibration fixed when the simulation station yaw changes."""
    record = profile.get("pico_direction_check")
    if record is None:
        return profile
    station = _rotation(mapping.station_from_sdk, "active mapping", "station_from_sdk")
    site = np.asarray(record["base_from_sdk"]) @ station.T
    return {**profile, "base_from_station_rotation": site.tolist()}


def grasp_center_mm(value):
    """Validate a measured offset from the flange to the chosen point between the pads."""
    if not isinstance(value, list) or len(value) != 3 or not all(
            type(component) in (int, float) and math.isfinite(component) for component in value):
        raise ValueError("抓取中心需要法兰局部坐标 [X,Y,Z]，三个有限数，单位 mm")
    if not 1 <= math.hypot(*value) <= 500:
        raise ValueError("请核对 mm 单位和法兰原点，本机 OmniPicker 设置接受 1–500 mm 的偏移；使用法兰原点可选 --flange")
    return list(map(float, value))


def validate_profile(profile, path):
    if not isinstance(profile, dict):
        raise ValueError(f"{path}: expected a site profile object")
    speed = profile.get("speed_mm_s")
    if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0 or speed > 4000:
        raise ValueError(f"{path}: invalid site speed_mm_s")
    controls = profile.get("bottle_can_d2_d5")
    if (not isinstance(controls, list) or len(controls) != 4
            or not all(type(i) is int and 0 <= i <= 255 for i in controls)):
        raise ValueError(f"{path}: expected four CAN D2–D5 bytes")
    axes = _rotation(profile["base_from_station_rotation"], path, "base_from_station_rotation")
    validated = {"speed_mm_s": speed, "bottle_can_d2_d5": controls,
                 "base_from_station_rotation": axes.tolist()}
    if "pico_direction_check" in profile:
        record = profile["pico_direction_check"]
        if not isinstance(record, dict) or record.get("schema") != 1:
            raise ValueError(f"{path}: invalid pico_direction_check schema")
        absolute = _rotation(record.get("base_from_sdk"), path, "base_from_sdk")
        station_at_fit = _rotation(record.get("station_from_sdk_at_fit"), path, "station_from_sdk_at_fit")
        if not np.allclose(axes @ station_at_fit, absolute, atol=1e-8, rtol=0):
            raise ValueError(f"{path}: 标定记录与现场轴矩阵不一致，请运行方向校准")
        validated["pico_direction_check"] = record
    if "translation_mode" in profile:
        mode = profile["translation_mode"]
        if mode not in ("site_speed", "hand"):
            raise ValueError(f"{path}: expected translation_mode 'site_speed' or 'hand'")
        validated["translation_mode"] = mode
    if "grasp_center_in_flange_mm" in profile:
        validated["grasp_center_in_flange_mm"] = grasp_center_mm(profile["grasp_center_in_flange_mm"])
    return validated


def read_profile(path):
    return validate_profile(json.loads(Path(path).read_text()), path)


resolve_site_profile = read_profile


def set_grasp_center(path, value):
    """Change only the measured grasp point, sharing the panel/calibrator writer lock."""
    import fcntl
    import os
    import stat
    import tempfile
    path = Path(path)
    with open("/tmp/ar5_test_serial.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("左臂或标定程序正在使用现场配置，请先正常结束遥操并断开面板。") from exc
        original = path.read_bytes()
        profile = json.loads(original)
        if value is None:
            profile.pop("grasp_center_in_flange_mm", None)
        else:
            profile["grasp_center_in_flange_mm"] = grasp_center_mm(value)
        validate_profile(profile, path)
        updated = (json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        mode = stat.S_IMODE(path.stat().st_mode)
        tmp_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp_name = out.name
                os.fchmod(out.fileno(), mode)
                out.write(updated)
                out.flush()
                os.fsync(out.fileno())
            if original != path.read_bytes():
                raise ValueError("现场配置刚被修改，本次取消保存")
            os.replace(tmp_name, path)
        finally:
            if tmp_name and os.path.exists(tmp_name):
                os.unlink(tmp_name)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="设置实测抓取中心。原点是机械法兰中心，坐标轴随法兰转动，距离含转接板。")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--grasp-center-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                       help="实测两指垫抓取中心在法兰局部坐标系中的 X Y Z，单位毫米")
    group.add_argument("--flange", action="store_true", help="改回以法兰原点为控制点")
    parser.add_argument("--profile", type=Path, default=Path(__file__).resolve().parents[3]/"configs/ar5_left_bottle_site.json")
    parser.add_argument("--save", action="store_true", help="保存到现场配置；省略时仅预览")
    args = parser.parse_args()
    try:
        profile = read_profile(args.profile)
        current = profile.get("grasp_center_in_flange_mm", [0., 0., 0.])
        selected = None if args.flange else grasp_center_mm(args.grasp_center_mm)
        print(f"法兰局部坐标（mm）  当前 {current}  →  新值 {selected or [0., 0., 0.]}")
        if args.save:
            set_grasp_center(args.profile, selected)
            print("已保存，下次启动左臂遥操生效。")
        else:
            print("预览完成。核对含转接板的三轴实测值后，加 --save 保存。")
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
