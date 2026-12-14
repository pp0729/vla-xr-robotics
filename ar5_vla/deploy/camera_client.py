"""Read one synchronized JPEG triplet from the installed AR5 capture station."""
import base64
import binascii
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import math
import time


CAMERA_IDS = {
    "cam_high": "usb-8086-0b3a-sn-__AR5_CAM_HIGH_SERIAL__",
    "cam_left_wrist": "usb-2bc5-0840-sn-__AR5_CAM_LEFT_WRIST_SERIAL__",
    "cam_right_wrist": "usb-2bc5-0840-sn-__AR5_CAM_RIGHT_WRIST_SERIAL__",
}


class CameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class CameraGroup:
    seq: int
    skew_ms: float
    oldest_capture_ns: int
    frames: dict

    def age_s(self):
        """Upper bound on age using the capture station's monotonic camera times."""
        return max(0, time.monotonic_ns() - self.oldest_capture_ns) / 1e9


class CameraClient:
    def __init__(self, port=8772):
        self.port = port
        self.last_seq = -1

    def _get(self, path, deadline):
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise CameraError("读取同步相机画面超时。")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            if response.status == 204:
                return None
            if response.status != 200:
                raise CameraError(f"相机服务 {path} 返回 HTTP {response.status}")
            max_size = 8 * 1024 * 1024
            raw = response.read(max_size + 1)
            if len(raw) > max_size:
                raise CameraError("相机服务返回的数据超过大小限制。")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise CameraError("相机服务的 JSON 格式异常。")
            return payload
        except (HTTPException, OSError, ValueError) as exc:
            raise CameraError(f"无法读取本机三路采集服务 127.0.0.1:{self.port}：{exc}") from exc
        finally:
            conn.close()

    def _state(self, deadline):
        start_ns = time.monotonic_ns()
        status = self._get("/api/state", deadline)
        if not status or not status.get("configured") or status.get("assignments") != CAMERA_IDS:
            raise CameraError("请在三路采集页面确认视角分配：固定 __AR5_CAM_HIGH_SERIAL__、左腕 __AR5_CAM_LEFT_WRIST_SERIAL__、右腕 __AR5_CAM_RIGHT_WRIST_SERIAL__。")
        return start_ns, status

    @staticmethod
    def _online(state):
        devices = {d["id"]: d for d in state.get("devices", [])}
        for role, device_id in CAMERA_IDS.items():
            device = devices.get(device_id, {})
            if not device.get("present") or not device.get("online"):
                return False
            if device.get("serial") != device_id.split("-sn-")[1]:
                raise CameraError(f"{role} 设备身份与其序列号不符。")
        return bool(state.get("ready"))

    @staticmethod
    def _decode_group(preview, state_start, state):
        skew = preview["skew_ms"]
        age = state["preview_age_ms"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (skew, age)):
            raise CameraError("同步画面缺少有效时钟信息。")
        if skew > 35 or skew != state.get("skew_ms"):
            raise CameraError(f"同步画面报告不一致或相机间时间差超限：{skew} ms")
        raw = preview.get("frames", {})
        if set(raw) != set(CAMERA_IDS):
            raise CameraError("相机组没有包含所需的三个视角。")
        try:
            images = {key: base64.b64decode(raw[key], validate=True) for key in CAMERA_IDS}
        except (binascii.Error, TypeError, ValueError) as exc:
            raise CameraError("预览相机图像编码无效。") from exc
        if not all(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") for data in images.values()):
            raise CameraError("收到不完整的相机 JPEG。")
        # preview_age_ms is measured from the group's median host timestamp at
        # some instant after state_start. Subtract skew to cover the oldest view.
        oldest_capture_ns = state_start - math.ceil((age + skew) * 1_000_000)
        return CameraGroup(preview["seq"], skew, oldest_capture_ns, images)

    def read(self, timeout=2.0, max_age_s=0.7):
        """Require a new group and match its sequence to a contemporaneous state."""
        if not all(math.isfinite(v) and v > 0 for v in (timeout, max_age_s)):
            raise ValueError("timeout/max_age_s must be finite and positive")
        deadline = time.monotonic() + timeout
        reason = "没有新的同步帧"
        while time.monotonic() < deadline:
            state_start, status = self._state(deadline)
            seq = status.get("preview_seq")
            if type(seq) is not int or seq < self.last_seq:
                raise CameraError("相机序号重置或无效，请重新获取三路服务。")
            if self._online(status) and seq > self.last_seq:
                preview = self._get(f"/api/preview?after={self.last_seq}", deadline)
                if preview is not None:
                    pseq = preview.get("seq")
                    if type(pseq) is not int or pseq <= self.last_seq:
                        raise CameraError("相机返回了已消费或无效的序号。")
                    if pseq != seq:
                        state_start, status = self._state(deadline)
                    if status.get("preview_seq") == pseq and self._online(status):
                        group = self._decode_group(preview, state_start, status)
                        if group.age_s() <= max_age_s:
                            self.last_seq = pseq
                            return group
                        reason = f"同步组过旧（上限 {max_age_s:.3f} 秒）"
            elif not status.get("ready"):
                reason = status.get("reason") or "相机尚未就绪"
            time.sleep(max(0, min(0.012, deadline - time.monotonic())))
        raise CameraError(f"未取到可用的新三路画面：{reason}")
