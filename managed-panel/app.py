"""Local interface for two addressed AR5 controllers."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import webbrowser

from controller import Control, ARM_ID, MODEL as LEFT_MODEL, REMOTE_IP
from right_monitor import ADDRESS as RIGHT_ADDRESS, MODEL as RIGHT_MODEL
from right_session import RightSession
from left_session import LeftSession


WEB = Path(__file__).resolve().parent / "web"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/ui.css": ("ui.css", "text/css; charset=utf-8"),
          "/base-axes.png": ("base-axes.png", "image/png"),
          "/ui.js": ("ui.js", "application/javascript; charset=utf-8")}


ARM_ACTIONS = frozenset({
    "connect", "disconnect", "automatic", "power", "move", "wrist", "alarms", "pico", "pico_arm_only", "frame_check",
    "stop", "prepare_recovery", "recover", "recover_hold", "recover_release", "save_pregrasp",
    "return_pregrasp", "diagnose_connection", "release_rt",
})
OPERATING = {"setup_wrist_can", "register_wrist_node", "prepare_recovery", "move", "return_pregrasp", "recover", "wrist", "power", "automatic", "release_rt"}
HANDOFF = {"frame_check", "pico", "pico_arm_only"}


def dual_status(left, right, *, arm_only=False):
    reasons = []
    for state, side, model, address in ((left, "左臂", LEFT_MODEL, REMOTE_IP),
                                        (right, "右臂", RIGHT_MODEL, RIGHT_ADDRESS)):
        if not state.get("connected") or not state.get("ready"):
            reasons.append(f"{side}尚未连接并读到七轴。")
            continue
        uid = state.get("arm_id")
        if (state.get("model") != model or state.get("address") != address or not uid
                or (uid == ARM_ID) != (side == "左臂")):
            reasons.append(f"{side}控制器地址、机型或 ID 未核对。")
        sampled = state.get("sample_monotonic") or 0.
        if (state.get("motion_uncertain") or state.get("busy") or state.get("handoff")
                or state.get("op") != "idle" or time.monotonic()-sampled > 4
                or sampled <= (state.get("last_motion_finished_monotonic") or 0)):
            reasons.append(f"{side}需要最新的空闲回读。")
        if state.get("mode") != "automatic" or state.get("power") != "on":
            reasons.append(f"{side}需要自动模式并已上电。")
        if not state.get("direction_calibrated") or state.get("station_error"):
            reasons.append(f"{side}需要有效的本臂手柄方向标定。")
        issue = state.get("arm_only_block_reason")
        if issue is None:
            reasons.append(f"{side}腕口状态未读到。")
        elif issue:
            reasons.append(f"{side}：{issue}")
        if not arm_only and side == "右臂" and not state.get("wrist_configured"):
            reasons.append("右工位尚未启用腕口夹爪。")
    return {"enabled": not reasons, "reasons": reasons}


class ArmCommands:
    """Serialize admission across HTTP threads while keeping stop available."""
    def __init__(self, left, right):
        self.arms = (left, right)
        self.lock = threading.Lock()
        self.leaving = None
        self.dual_handoff = threading.Event()
        self.dual_arm_only = False
        self.dual_ticket = None

    def prepare_dual(self, args):
        if (set(args) not in ({"confirmed"}, {"confirmed", "arm_only"})
                or args.get("confirmed") is not True or type(args.get("arm_only", False)) is not bool):
            raise ValueError("请先确认双侧空爪、两臂运动区域与停机条件。")
        arm_only = args.get("arm_only", False)
        check = dual_status(*(arm.snapshot() for arm in self.arms), arm_only=arm_only)
        if not check["enabled"]:
            raise RuntimeError(" ".join(check["reasons"]))
        ticket = secrets.token_hex(12)
        for arm in self.arms:
            arm.submit("dual_prepare", {"ticket": ticket})
        # The SDK owners independently acquire identity, live joint state,
        # limits and direction. Only fresh matched tickets may authorize exit.
        deadline = time.monotonic() + 20.
        while time.monotonic() < deadline:
            states = [arm.snapshot() for arm in self.arms]
            if all(s.get("dual_ticket") == ticket and not s.get("busy") for s in states):
                fresh = dual_status(*states, arm_only=arm_only)
                if not fresh["enabled"]:
                    raise RuntimeError(" ".join(fresh["reasons"]))
                self.dual_ticket = ticket
                self.dual_arm_only = arm_only
                self.dual_handoff.set()
                return
            for label, s in zip(("左柜", "右柜"), states):
                if not s.get("busy") and s.get("dual_ticket") != ticket:
                    if s.get("error") or not s.get("connected"):
                        raise RuntimeError(f"{label}复核失败：{s.get('error') or '连接已断开'}")
            time.sleep(.03)
        waiting = [label for label, arm in zip(("左柜", "右柜"), self.arms)
                   if arm.snapshot().get("dual_ticket") != ticket]
        raise RuntimeError(f"双臂复核超时，未完成本次复核的控制柜：{'、'.join(waiting) or '正在结束复核'}。")

    def submit(self, action, args):
        is_right = action.startswith("right_")
        name = action.removeprefix("right_") if is_right else action
        if name not in ARM_ACTIONS and action not in {"pico_dual", "right_register_wrist_node", "right_setup_wrist_can"}:
            raise ValueError("未知机械臂操作")
        if action == "right_setup_wrist_can" and (set(args) != {"confirmed"} or args["confirmed"] is not True):
            raise ValueError("请先确认写入右控制柜腕口参数")
        left, right = self.arms
        arm, other = (right, left) if is_right else (left, right)
        if name in {"stop", "recover_release", "recover_hold"}:
            arm.submit(name, args)
            return
        with self.lock:
            if self.dual_handoff.is_set() or any(a.handoff.is_set() for a in self.arms):
                raise RuntimeError("面板正在移交终端")
            if self.leaving is not None:
                if self.leaving.snapshot().get("busy") in HANDOFF or self.leaving.handoff.is_set():
                    raise RuntimeError("正在移交终端，请稍候")
                self.leaving = None
            if action == "pico_dual":
                self.prepare_dual(args)
                return
            if name in OPERATING or name in HANDOFF:
                for a in self.arms:
                    state = a.snapshot()
                    finished = state.get("last_motion_finished_monotonic")
                    if state.get("motion_uncertain") or (state.get("connected") and finished and (
                            (state.get("sample_monotonic") or 0.) <= finished or not state.get("ready"))):
                        raise RuntimeError("最近一次操作尚未获得完整的空闲回读，请先核对控制柜状态")
                peer = other.snapshot()
                if (peer.get("motion_uncertain") or peer.get("busy") in OPERATING | HANDOFF
                        or (peer.get("connected") and (not peer.get("ready") or peer.get("op") != "idle"))
                        or (name in HANDOFF and peer.get("busy"))):
                    raise RuntimeError("请先确认另一臂已结束操作并回到空闲")
            arm.submit(name, args)
            if name in HANDOFF:
                self.leaving = arm


def handler(control, token, host, right, commands=None):
    origin = "http://" + host
    commands = commands or ArmCommands(control, right)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def data(self, status, value):
            self.respond(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(),
                         "application/json; charset=utf-8")

        def authorized(self):
            return secrets.compare_digest(self.headers.get("X-AR5-Token", "").encode(), token.encode())

        def do_GET(self):
            if self.headers.get("Host") != host:
                self.data(403, {"error": "请使用本机面板地址"})
                return
            if self.path == "/state" and self.authorized():
                ls, rs = control.snapshot(), right.snapshot()
                self.data(200, {**ls, "right": rs, "dual": dual_status(ls, rs),
                                "dual_arm_only": dual_status(ls, rs, arm_only=True)})
            elif self.path in ASSETS:
                name, content_type = ASSETS[self.path]
                payload = (WEB / name).read_bytes()
                if self.path == "/":
                    payload = payload.replace(b"__AR5_TOKEN__", token.encode())
                self.respond(200, payload, content_type)
            else:
                self.data(404, {"error": "不存在"})

        def do_POST(self):
            if (self.path != "/action" or self.headers.get("Host") != host or
                    self.headers.get("Origin") != origin or not self.authorized()):
                self.data(403, {"error": "请求来自无效页面，请刷新本机面板"})
                return
            terminal_action = None
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048 or self.headers.get_content_type() != "application/json":
                    raise ValueError("无效请求")
                body = json.loads(self.rfile.read(size))
                if (not isinstance(body, dict) or set(body) != {"action", "args"}
                        or not isinstance(body["action"], str) or not isinstance(body["args"], dict)
                        or "arm" in body["args"]):
                    raise ValueError("无效操作参数")
                action = body["action"]
                if action == "pico_dual" or action.removeprefix("right_") in HANDOFF:
                    terminal_action = action
                    print(f"面板收到终端移交请求 {action}，正在核对控制器状态。", flush=True)
                commands.submit(action, body["args"])
            except (TypeError, ValueError, RuntimeError) as exc:
                if terminal_action:
                    print(f"移交请求 {terminal_action} 未受理：{exc}", file=sys.stderr, flush=True)
                self.data(409, {"error": str(exc)})
            else:
                self.data(202, {"accepted": True})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Ubuntu AR5 双臂上位机")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--sdk-root", type=Path, default=Path.home()/"projects/rokae/xcoresdk_python-v0.7.1.ar_10")
    parser.add_argument("--project", type=Path, default=Path(os.environ.get("AR5_PANEL_PROJECT") or Path.home()/"projects/XRoboToolkit-Teleop-Sample-Python"))
    parser.add_argument("--launcher", type=Path, default=Path.home()/".local/bin/ar5-teleop")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("端口须在 1024–65535")
    token = os.environ.get("AR5_CONSOLE_TOKEN") or secrets.token_urlsafe(24)
    if not token or not all(c.isascii() and (c.isalnum() or c in "_-") for c in token):
        parser.error("会话令牌格式无效")
    host = f"127.0.0.1:{args.port}"
    control = LeftSession(args.sdk_root, args.project, args.launcher)
    right = RightSession(args.sdk_root, args.project, args.launcher)
    commands = ArmCommands(control, right)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(control, token, host, right, commands))
    except OSError as exc:
        right.close()
        print(f"面板端口 {args.port} 无法使用：{exc}", file=sys.stderr)
        return 1
    with server:
        print(f"AR5 上位机  http://{host}", flush=True)
        if not args.no_browser:
            opener = threading.Timer(.2, webbrowser.open, args=(f"http://{host}",))
            # Some desktop browser handlers wait for the entire browser session.
            # The shell must receive the handoff code as soon as the SDKs exit.
            opener.daemon = True
            opener.start()
        control.start()
        right.start()
        server.timeout = .25
        code = 0
        try:
            while not (control.handoff.is_set() or right.handoff.is_set() or commands.dual_handoff.is_set()):
                server.handle_request()
            # Capture the authorizing event before cleanup can change the worker states.
            if commands.dual_handoff.is_set():
                code = 49 if commands.dual_arm_only else 48
            elif right.handoff.is_set():
                code = {"frame_check": 45, "pico_arm_only": 47, "pico": 44}[right.handoff_action]
            else:
                code = {"frame_check": 43, "pico_arm_only": 46, "pico": 42}[control.handoff_action]
        except KeyboardInterrupt:
            code = 0
            print("\n正在关闭 AR5 上位机。", flush=True)
        finally:
            # Active HTTP replies own separate sockets and can still complete.
            server.server_close()
            if code:
                print("面板已完成移交检查，正在退出面板 SDK 会话。", flush=True)
            try:
                control.close(terminal_handoff=code in (44, 47, 48, 49))
            finally:
                if code in (48, 49):
                    right.close(dual_ticket=commands.dual_ticket)
                else:
                    right.close()
    if code in (48, 49) and not right.clean_dual_shutdown:
        print("右柜 SDK 未确认空闲并正常释放，已取消双臂接管。请核对控制柜。", file=sys.stderr, flush=True)
        return 1
    if not control.clean_shutdown and not (code in (44, 45, 47) and control.right_handoff_safe()):
        print("左臂 SDK 未确认正常退出。请核对左柜后重启面板。", file=sys.stderr, flush=True)
        return 1
    if code and (right._thread.is_alive()):
        print("面板 SDK 线程尚未退出，已取消移交。请核对控制柜状态。", file=sys.stderr, flush=True)
        return 1
    if code:
        print(f"面板即将以移交码 {code} 退出，等待启动器接管终端。", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
