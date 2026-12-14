"""Run the left-arm VLA adapter inside the installed single-owner AR5 entry."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import socket
import sys
import time

from contextlib import contextmanager, nullcontext

from panel_handoff import run_panel, verify_panel

# 2026-12-03 site fingerprint and byte copies of the direct follower from the handover.
SIM = Path("scripts/simulation")
ENTRY = SIM / "teleop_ar5.py"
BOUNDED = SIM / "run_ar5_teleop_bounded.sh"
SIGS = {
    str(ENTRY): "c36081b00bd950d367a8b29faaa68fb5b0fd413d607184242291d875814e5e5a",
    str(BOUNDED): "bc8716dc7ff87d1d0127e8f4b75c934131c0deb29365b92a63a63040f78df4c1",
    str(SIM / "ar5_operator/left_live.py"): "aff07407506c59e6c4ea77cf2ad94e883d208eaccfea7448f94d213869d06a90",
    str(SIM / "ar5_operator/direct_live.py"): "b5e20c49526a973d0544408d7ec80f929725c399eb32a383b7cbb7a1f516cb81",
    str(SIM / "ar5_operator/left_live_sdk.py"): "f83d8ac6d259f94125b0b55d8cfe5e1bc8b4a8669f647c292a1f585cae8fe51c",
    str(SIM / "ar5_operator/left_live_can.py"): "64fec5d85a899cf061fc0ff5c5eed86015548065f4c33b6ebc96dad2d28daa5d",
    str(SIM / "ar5_operator/left_pico.py"): "a8545e20931cf08aa6ad1754e66f2bbca85ad0ed01a1b719f60a4e89c4fb2826",
    str(SIM / "ar5_operator/hand_follow.py"): "cca7a1d6a779d5aaa634fb03e556d56eeed6036158aa483021c9aa4a22a7bc75",
    str(SIM / "ar5_operator/workspace_guard.py"): "a7469a665b205283a14e4c22a02c2817c5f40968385659aead958540d463a692",
}
SERIAL_LOCK = Path("/tmp/ar5_test_serial.lock")
LEFT_ID = "__AR5_LEFT_ID__"
LEFT_MODEL = "AR5-5_0.8L-W4C5C11"
GUARD_ARG = "--ar5-verified-policy-child"
ARGS = (
    "--config", "configs/ar5_pick_camera_b.json",
    "--scene", "third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b/scene.xml",
    "--mapping-config", "configs/ar5_mapping_camera_b.json",
    "--active-mapping", "logs/ar5_operator/active_mapping_camera_b.json",
    "--left-hardware", "--no-translation-speed-cap",
)


def registered_station():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    app = data / "ar5-left-console-launcher"
    panel = Path((app / "panel-location").read_text().strip()).resolve(strict=True)
    xr = Path((panel / "project-location").read_text().strip()).resolve(strict=True)
    return app, panel, xr


def verify_tree(xr):
    for filename, expected in SIGS.items():
        path = xr / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"现场注册代码与这版控制适配所核对的源码不同：{path}。请保留本地版本并报告此路径。")
    for filename in (*ARGS[1:8:2], "configs/ar5_left_bottle_site.json"):
        if not (xr / filename).is_file():
            raise FileNotFoundError(xr / filename)
    return xr


def load_local_adapter(xr, station=None):
    """Load the control code and selected workspace without opening devices or sockets."""
    sys.path[:0] = [str(xr / SIM), str(xr)]
    try:
        from ar5_operator import direct_live
        from live_bridge import run_session
        from live_protocol import Planner
        from workspace_guard_vla import Workspace

        if os.environ.get("AR5_SITE_CONTROL") == "autonomous":
            from xrobotoolkit_teleop.common.xr_client import XrClient
            if not callable(getattr(XrClient, "get_button_state_by_name", None)):
                raise RuntimeError("当前 PICO 驱动缺少读 X、Y 按键的接口，无法人工接管")
        workspace = Workspace(station)
    except ImportError as exc:
        raise RuntimeError(f"工位 Python 无法加载左臂控制依赖：{exc}（{sys.executable}）") from exc
    return direct_live, run_session, Planner, workspace


def selected_station():
    if os.environ.get("AR5_SITE_CONTROL") not in ("1","autonomous"):
        return None
    from site_config import read_profile
    return read_profile()


@contextmanager
def console_owner(app):
    with (app / "launcher.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError("原 AR5 控制台或遥操仍在运行。请先正常停止，确认空闲、断开并退出原控制台。相机 8772 保持运行。") from err
        with socket.socket() as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", 8765)) == 0:
                raise RuntimeError("8765 原控制面板仍在运行，请先正常退出，保留 8772 相机。")
        # Keep the same console-menu exclusion alive after exec into the bounded shell.
        os.set_inheritable(handle.fileno(), True)
        yield


def guarded_child(argv):
    # The unmodified teleop parser rejects GUARD_ARG when any other interpreter
    # is used. Only the verified in-process adapter below may consume it.
    if "-B" not in argv[:3] or argv.count(GUARD_ARG) != 1:
        raise RuntimeError("现场启动器没有传来本次模型会话标记。")
    _, _, xr = registered_station()
    verify_tree(xr)
    paths = [i for i, arg in enumerate(argv) if Path(arg).name == ENTRY.name]
    if len(paths) != 1 or Path(argv[paths[0]]).resolve() != (xr / ENTRY).resolve():
        raise RuntimeError("拒绝从未登记的遥操入口启动。")
    flags = [x for x in argv[paths[0] + 1:] if x not in (GUARD_ARG, "--diagnostic")]
    if tuple(flags) != ARGS or Path.cwd().resolve() != xr:
        raise RuntimeError("启动参数与正式 B 工位的左臂带夹爪模式不符。")
    # Verify the original bounded launcher does own the same serial lock as the
    # left control panel. This is an extra check, not a substitute for that lock.
    with SERIAL_LOCK.open("rb") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("原 bounded 启动器尚未占有左工位串行锁。")
    station = selected_station()
    autonomous = os.environ.get("AR5_SITE_CONTROL") == "autonomous"
    if autonomous and station is None:
        raise RuntimeError("松手自主模式缺少现场配置")
    if station is not None and station.workspace_id != os.environ.get("AR5_HANDOFF_WORKSPACE_ID"):
        raise RuntimeError("面板移交后现场工作区配置已变更，请重新移交")
    direct_live, run_session, Planner, workspace = load_local_adapter(xr, station)

    run_dir = Path(os.environ["AR5_VLA_RUN_DIR"]).resolve(strict=True)
    with (run_dir / "plans.jsonl").open("x", encoding="utf-8") as plan_log:
        planner = Planner(port=int(os.environ["AR5_VLA_PORT"]), audit=plan_log)
        try:
            wait_ms = planner.warmup()
            print(f"三路相机、左臂权重与在线推理已核对。预热 {wait_ms:.0f} ms。", flush=True)

            def run_left(ctl, hw, wrist, pico, profile, emit, duration, *, side="left", pair_fault=None):
                if side != "left" or wrist is None or pair_fault is not None:
                    raise RuntimeError("本次模型只支持带夹爪的独立左臂。")
                # Match the physical controller ID and model already bound by the field panel.
                info = hw.call(hw.robot.robotInfo)
                if (hw.side, hw.address, info.id, info.type, info.joint_num) != (
                        "left", "__AR5_LEFT_ADDRESS__", LEFT_ID, LEFT_MODEL, 7):
                    raise RuntimeError("实机回读的控制器、左臂机型或七轴身份与工位不符。")
                if station is None:
                    print("GR00T 先控制左臂和夹爪。模型运行时可保持左侧握把、按住左 Y 申请遥操。"
                          "看到遥操接管提示后再松开侧握。", flush=True)
                elif autonomous:
                    print("模型自主模式。PICO 保持在线，松开左侧握把也会继续抓放。"
                          "要人工接管，握住左侧握把并单独按住 Y。", flush=True)
                else:
                    print("本轮左臂和夹爪由 GR00T 控制，运动许可来自现场系统。", flush=True)
                emit("vla_model_source", checkpoint=planner.health()["checkpoint"], plans_file=str(plan_log.name))
                # Preserve the unmodified XR session trace. Also make model events
                # available next to this session's images/predictions.
                with (run_dir / "execution.jsonl").open("x", encoding="utf-8", buffering=1) as events:
                    def record(event, **fields):
                        from numpy import ndarray, generic
                        def serial(v):
                            if isinstance(v, ndarray):
                                return v.tolist()
                            if isinstance(v, generic):
                                return v.item()
                            raise TypeError(type(v).__name__)
                        events.write(json.dumps(dict(event=event,t=time.monotonic(),**fields),
                                                default=serial, allow_nan=False) + "\n")
                        emit(event, **fields)
                    if station is None:
                        from operator_handoff import run_supervised
                        return run_supervised(ctl, hw, wrist, pico, profile, record, planner,
                                              workspace, duration, run_policy=run_session,
                                              run_manual=original_runner, native_emit=emit)
                    if autonomous:
                        from operator_handoff import run_site_supervised
                        return run_site_supervised(ctl, hw, wrist, pico, profile, record, planner,
                                                   workspace, duration, run_policy=run_session,
                                                   run_manual=original_runner, native_emit=emit,
                                                   receiver=station.receiver())
                    return run_session(ctl, hw, wrist, pico, profile, record, planner, workspace,
                                       site_permit=station.receiver())

            from ar5_operator import left_live
            original_input, original_runner = left_live.PicoInput, direct_live.run_direct_session
            try:
                if station is not None and not autonomous:
                    # The native entry opens this context before constructing the SDK.
                    # The external grant is subscribed later, after measuring the arm.
                    left_live.PicoInput = lambda *_args, **_kwargs: nullcontext(None)
                direct_live.run_direct_session = run_left
                sys.argv = [str(xr / ENTRY), *ARGS, "--diagnostic"]
                runpy.run_path(str(xr / ENTRY), run_name="__main__")
            finally:
                direct_live.run_direct_session = original_runner
                left_live.PicoInput = original_input
        finally:
            planner.close()


def main():
    if sys.argv[1:2] == ["--controller-from-bounded"]:
        return guarded_child(sys.argv[2:])
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--port", type=int, default=51685)
    args.add_argument("--check", action="store_true", help="核对工位文件并加载本机控制代码和工位配置")
    opts = args.parse_args()
    if not 1024 <= opts.port < 65536:
        args.error("--port 必须在 1024 至 65535 之间")
    app, panel, xr = registered_station()
    verify_tree(xr)
    verify_panel(panel)
    station = selected_station()
    if station is not None:
        with station.receiver() as source:
            source.probe()
    if opts.check:
        os.chdir(xr)
        load_local_adapter(xr, station)
        print(f"已核对原工位左臂入口：{xr / ENTRY}\n已加载本机控制代码：{sys.executable}", flush=True)
        return
    run_dir = Path(os.environ["AR5_VLA_RUN_DIR"]).resolve(strict=True)
    python = Path.home() / "miniconda3/envs/xrobo-mujoco/bin/python"
    if not os.access(python, os.X_OK):
        raise FileNotFoundError(python)
    with console_owner(app):
        run_panel(panel, xr, python)
        # Code 42 is the field panel's completed left-with-gripper transfer.
        # This file is a record only. A new invocation always needs a new transfer.
        with (run_dir / "panel_handoff.json").open("x", encoding="utf-8") as out:
            json.dump({"panel": str(panel), "exit_code": 42, "side": "left",
                       "completed_monotonic_ns": time.monotonic_ns()}, out)
        if registered_station() != (app, panel, xr):
            raise RuntimeError("本次移交期间工位登记发生改变，已取消接管。")
        print("左臂面板已完成移交。保持现场许可为停止，等待左臂就绪。" if station is not None
              else "左臂面板已完成移交。保持左侧握把松开，等待左臂策略就绪。", flush=True)
        shim = run_dir / "left-model-python"
        with shim.open("x", encoding="utf-8") as out:
            out.write("#!/bin/sh\nexec " + shlex.join([str(python), "-B", str(Path(__file__).resolve()),
                                                       "--controller-from-bounded"]) + ' "$@"\n')
        shim.chmod(0o700)
        env = dict(os.environ, AR5_PYTHON_BIN=str(shim), AR5_PANEL_PROJECT=str(xr),
                   AR5_VLA_PORT=str(opts.port), AR5_VLA_RUN_DIR=str(run_dir))
        if station is not None:
            env["AR5_HANDOFF_WORKSPACE_ID"] = station.workspace_id
        print(f"正在从原左工位入口启动。会话记录 {run_dir}", flush=True)
        os.chdir(xr)
        os.execve("/bin/bash", ["bash", str(xr / BOUNDED), *ARGS, GUARD_ARG], env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"左臂部署已停止：{exc}")
