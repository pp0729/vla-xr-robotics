"""Read the local station's commissioned left-arm profile without opening the robot."""
import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass

from site_permit import SitePermit


PROFILE_DIR = "/etc/ar5-left"
PROFILE_FILE = "site.json"
LEFT_ID = "__AR5_LEFT_ID__"


@dataclass(frozen=True)
class StationProfile:
    controller_id: str
    workspace_id: str
    low: tuple
    high: tuple
    max_age_s: float

    def receiver(self):
        return SitePermit(self.controller_id, self.workspace_id, self.max_age_s)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"现场配置中字段重复：{key}")
        result[key] = value
    return result


def parse_profile(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    expected = {"schema", "controller_id", "frame", "point", "units",
                "min_xyz", "max_xyz", "max_age_ms"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError("现场配置字段与接口不符")
    if (data["schema"], data["controller_id"], data["frame"], data["point"], data["units"]) != (
            "ar5-left-site-v1", LEFT_ID, "left_base", "flange", "m"):
        raise ValueError("现场配置未匹配左柜身份、基座坐标系、法兰点或米制单位")

    def finite_number(value):
        return type(value) in (float, int) and math.isfinite(value)

    low, high = data["min_xyz"], data["max_xyz"]
    for values in (low, high):
        if not isinstance(values, list) or len(values) != 3 or not all(map(finite_number, values)):
            raise ValueError("现场空间需要三个有限的坐标分量")
    if any(lo >= hi for lo, hi in zip(low, high)):
        raise ValueError("现场工作空间的上下界无效")
    age = data["max_age_ms"]
    if not finite_number(age) or not 0 < age <= 200:
        raise ValueError("现场许可报文的有效期须大于 0 且至多 200 ms")
    return StationProfile(LEFT_ID, hashlib.sha256(raw).hexdigest(),
                          tuple(low), tuple(high), age / 1000.)


def read_profile():
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    parent = os.open(PROFILE_DIR, flags | os.O_DIRECTORY)
    try:
        ds = os.fstat(parent)
        if ds.st_uid != 0 or ds.st_mode & 0o022:
            raise PermissionError("现场配置目录应由系统管理员维护")
        fd = os.open(PROFILE_FILE, flags | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
                raise PermissionError("现场配置须为系统管理员维护的普通文件")
            raw = stream.read(8193)
            if len(raw) > 8192:
                raise ValueError("现场配置超出接口大小")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"缺少现场系统的配置 {PROFILE_DIR}/{PROFILE_FILE}") from exc
    finally:
        os.close(parent)
    return parse_profile(raw)


def check_station_input():
    profile = read_profile()
    with profile.receiver() as source:
        source.probe()
    print("已读到匹配当前左臂工位配置的新鲜许可状态。检查过程没有授权运动。", flush=True)
