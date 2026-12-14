"""Local camera-to-policy bridge. No calls in this module can command the arm."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPConnection
import json
import math
import struct
import threading
import time

from camera_client import CameraClient, CAMERA_IDS

CHECKPOINT = "__AR5_COMPUTE_ROOT__/gr00t-experiments/AR5_left_native_20261204_095557/checkpoint-10000"
TASK = "pick up the cyan object from the purple tray and place it in the red tube"
KEYS = ["action.left_flange_delta_xyz", "action.left_flange_delta_rotvec", "action.left_gripper"]
MAX_AGE_S = 0.350


class ObservationExpired(RuntimeError):
    """An observation aged out before its action could be used."""


class Planner:
    def __init__(self, port=51685, camera=None, audit=None):
        self.port = port
        self.camera = CameraClient() if camera is None else camera
        self.audit = audit
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ar5_camera_and_policy")
        self.lock = threading.Lock()
        self.generation = 0
        self.future = None

    def _http(self, method, path, timeout, body=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/octet-stream"} if body is not None else {}
            conn.request(method, path, body=body, headers=headers)
            reply = conn.getresponse()
            raw = reply.read(32769)
            if len(raw) > 32768:
                raise RuntimeError("推理服务返回的数据过大。")
            if reply.status != 200:
                raise RuntimeError(f"推理服务 HTTP {reply.status}：{raw[:250]!r}")
            return json.loads(raw)
        finally:
            conn.close()

    def health(self):
        result = self._http("GET", "/health", 2)
        wanted = {"ready":True, "checkpoint":CHECKPOINT,"task":TASK,"protocol":"AR5RGB01",
                  "camera_order":["video."+k for k in CAMERA_IDS], "action_keys":KEYS,
                  "action_units":["m","m","m","rad","rad","rad","target_open_fraction"],
                  "horizon":16,"denoising_steps":4}
        if not isinstance(result, dict) or any(result.get(k)!=v for k,v in wanted.items()):
            raise RuntimeError("推理端的模型、任务、相机或动作定义与本次部署不一致。")
        return result

    def _predict(self, after_ns, generation, warm=False, wait_until=None):
        until = wait_until if wait_until is not None else time.monotonic() + (10 if warm else 1.5)
        while True:
            if generation != self.generation:
                raise RuntimeError("本次预测已取消。")
            remaining = until-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("未取得本次动作结束以后采集的同步画面。")
            group = self.camera.read(timeout=remaining, max_age_s=MAX_AGE_S)
            if group.oldest_capture_ns > after_ns:
                break
        frames = [group.frames[k] for k in CAMERA_IDS]
        payload = struct.pack("!8sIII", b"AR5RGB01", *(len(f) for f in frames)) + b"".join(frames)
        deadline = group.oldest_capture_ns/1e9 + MAX_AGE_S
        if not warm and time.monotonic() >= deadline:
            raise ObservationExpired("发送预测请求前相机画面已过期")
        # Finish this request within its original observation wait budget. A
        # valid reply can be late without the service or its connection failing.
        # Never start a second forward while the first reply is still pending.
        remaining = until - time.monotonic()
        if not warm and remaining <= 0:
            raise TimeoutError("等待本次预测超时")
        reply = self._http("POST", "/predict", 60 if warm else remaining, payload)
        received = time.monotonic_ns()
        age = (received - group.oldest_capture_ns)/1e9
        if generation != self.generation:
            raise RuntimeError("本次预测已取消。")
        if reply.get("protocol") != "AR5RGB01" or reply.get("input_sha256") != hashlib.sha256(payload).hexdigest():
            raise RuntimeError("返回动作与提交的三路画面不匹配。")
        actions = reply.get("actions")
        if (not isinstance(actions, list) or len(actions) != 16 or any(
                not isinstance(row, list) or len(row) != 7 or any(
                type(x) not in (float, int) or not math.isfinite(x) for x in row) for row in actions)):
            raise RuntimeError("模型输出必须为有限数值的 16×7 数组。")
        plan = {"seq":group.seq, "oldest_capture_ns":group.oldest_capture_ns,
                "received_ns":received, "actions":tuple(tuple(row) for row in actions)}
        if self.audit is not None:
            self.audit.write(json.dumps(dict(plan, warmup=warm, skew_ms=group.skew_ms,
                                              age_ms=round(1000*age,1), checkpoint=CHECKPOINT))+"\n")
            self.audit.flush()
        if not warm and age > MAX_AGE_S:
            raise ObservationExpired(f"第 {group.seq} 组画面到预测返回 {age*1000:.0f} 毫秒")
        return plan

    def request(self, after_ns):
        with self.lock:
            if self.future is not None and not self.future.done():
                raise RuntimeError("在前一请求结束前重复请求新动作。")
            self.future = self.executor.submit(self._predict, after_ns, self.generation)
            return self.future

    def warmup(self):
        self.health()
        # First GPU forward can compile or allocate. Neither warm-up result reaches the arm.
        self._predict(time.monotonic_ns(), self.generation, warm=True)
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            try:
                plan = self._predict(time.monotonic_ns(), self.generation, wait_until=until)
            except ObservationExpired:
                continue
            if time.monotonic() <= until:
                return (plan["received_ns"]-plan["oldest_capture_ns"])/1e6
        raise TimeoutError("预热期间持续未取得可执行的新画面预测")

    def cancel(self):
        with self.lock:
            self.generation += 1
            if self.future is not None:
                self.future.cancel()

    def close(self):
        self.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
