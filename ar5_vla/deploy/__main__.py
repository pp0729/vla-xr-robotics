"""Deploy the evaluated left-arm checkpoint to the original AR5 workstation and __AR5_COMPUTE_NAME__."""
import argparse
import errno
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time
from zipfile import ZipFile

NODE = "__AR5_COMPUTE_HOST__"
MODEL_PY = "__AR5_COMPUTE_ROOT__/miniconda3/envs/gr00t-n15/bin/python"
ROOT = Path.home()/"projects/vla-robotics-pipeline/local-deploy/ar5_left_native"
PORT = 51685


def install_local(bundle):
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    releases = ROOT / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    release = releases/digest
    with ZipFile(bundle) as z:
        inventory = json.loads(z.read("manifest.json"))
        def verify_installed():
            for name, expected in inventory.items():
                if hashlib.sha256((release/name).read_bytes()).hexdigest()!=expected:
                    raise RuntimeError(f"现有部署副本的内容已改变：{release/name}")
        if release.exists():
            verify_installed()
        else:
            with tempfile.TemporaryDirectory(dir=releases) as tmp:
                stage = Path(tmp)/"release"
                stage.mkdir()
                for name, expected in inventory.items():
                    if name != Path(name).name:
                        raise ValueError("包内路径无效")
                    body = z.read(name)
                    if hashlib.sha256(body).hexdigest()!=expected:
                        raise ValueError(f"部署包不完整：{name}")
                    (stage/name).write_bytes(body)
                try:
                    stage.rename(release)
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
                    verify_installed()
    return release, digest


INSTALL_SERVER = """
import hashlib, os, sys, tempfile
from pathlib import Path
p = Path(sys.argv[1])
b = sys.stdin.buffer.read()
if hashlib.sha256(b).hexdigest() != sys.argv[2]:
    sys.exit("传输校验出错")
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():
    if p.read_bytes()!=b: sys.exit("既有推理服务与本次版本不符")
else:
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(b)
    try:
        try: os.link(f.name,p)
        except FileExistsError:
            if p.read_bytes()!=b: sys.exit("并发部署版本不一致")
    finally: os.unlink(f.name)
"""


def station_env(site_control, autonomous=False):
    env = os.environ.copy()
    if autonomous or site_control:
        env["AR5_SITE_CONTROL"] = "autonomous" if autonomous else "1"
    else:
        env.pop("AR5_SITE_CONTROL", None)
    return env


def request_new_handoff(proc):
    """Accept only a new local terminal decision after the last worker exited."""
    if not sys.stdin.isatty():
        print("本轮已结束。当前没有交互终端，正在释放模型。", flush=True)
        return False
    fd = sys.stdin.fileno()
    if not termios.tcgetattr(fd)[3] & termios.ICANON:
        print("本轮已结束。终端未启用行输入，正在释放模型。", flush=True)
        return False
    termios.tcflush(fd, termios.TCIFLUSH)
    print("模型仍在线。现场处理完本轮情况后，输入 RETRY 重新打开左臂准备页；输入 QUIT 退出。", flush=True)
    while True:
        if proc.poll() is not None:
            raise RuntimeError("等待现场操作时，__AR5_COMPUTE_NAME__ 推理连接已中断。")
        if select.select([fd], [], [], .25)[0]:
            data = os.read(fd, 4096)
            if not data or data.strip().upper() == b"QUIT":
                return False
            if data.strip().upper() == b"RETRY":
                return True
            print("请输入 RETRY 或 QUIT。", flush=True)


def serve_and_run(release, digest, gpu, site_python, run_dir, *, site_control=False, keep_model=False,
                  autonomous=False):
    remote = f"__AR5_COMPUTE_ROOT__/gr00t-deploy/ar5_left_native/{digest}/serve_policy.py"
    server = (release/"serve_policy.py").read_bytes()
    with tempfile.TemporaryDirectory(prefix="ar5-model-ssh-") as td:
        conn = ["-o","ControlMaster=auto","-o","ControlPersist=30","-o",f"ControlPath={td}/sock"]
        subprocess.run(["ssh",*conn,NODE,shlex.join(["python3","-c",INSTALL_SERVER,remote,hashlib.sha256(server).hexdigest()])],
                       input=server, check=True)
        command = ["ssh",*conn,"-T","-o","ExitOnForwardFailure=yes",
                   "-o","ServerAliveInterval=3","-o","ServerAliveCountMax=2",
                   "-L", f"127.0.0.1:{PORT}:127.0.0.1:{PORT}", NODE,
                   "exec "+shlex.join([MODEL_PY,"-B","-u",remote,"--owner-stdin","--gpu",str(gpu),"--port",str(PORT)])]
        ready, done = threading.Event(), threading.Event()
        with (run_dir/"__AR5_COMPUTE_NAME__.log").open("x",encoding="utf-8",buffering=1) as record:
            proc = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                    text=True,errors="replace",bufsize=1, start_new_session=True)
            def drain():
                for line in proc.stdout:
                    record.write(line)
                    if line.startswith("AR5_POLICY_READY "):
                        ready.set()
                    print(line,end="",flush=True)
            def ping():
                try:
                    while not done.is_set():
                        proc.stdin.write("PING\n")
                        proc.stdin.flush()
                        if done.wait(2):
                            break
                except (BrokenPipeError,OSError,ValueError):
                    pass
            reader = threading.Thread(target=drain,daemon=True)
            heartbeat = threading.Thread(target=ping,daemon=True)
            reader.start()
            heartbeat.start()
            site = None
            try:
                deadline = time.monotonic()+240
                while not ready.wait(.2):
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError(f"__AR5_COMPUTE_NAME__ 未进入推理就绪状态，详见 {record.name}")
                attempt_number = 0
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("__AR5_COMPUTE_NAME__ 推理连接已中断。")
                    attempt_dir = run_dir
                    if keep_model:
                        attempt_number += 1
                        attempt_dir = run_dir / f"attempt-{attempt_number:03d}"
                        attempt_dir.mkdir()
                        print(f"第 {attempt_number} 轮工位记录 {attempt_dir}", flush=True)
                    env = station_env(site_control, autonomous)
                    env.update(AR5_VLA_RUN_DIR=str(attempt_dir), PYTHONUNBUFFERED="1")
                    site = subprocess.Popen([str(site_python),"-B",str(release/"site_live.py"),"--port",str(PORT)],
                                            env=env, start_new_session=True)
                    while site.poll() is None:
                        if proc.poll() is not None:
                            raise RuntimeError("推理连接已中断，正在停止本轮左臂控制。")
                        time.sleep(.1)
                    if not keep_model:
                        if site.returncode:
                            raise RuntimeError(f"工位程序结束，退出码 {site.returncode}。请查看上方信息和 {run_dir}")
                        break
                    exit_record = {"exit_code": site.returncode, "ended": datetime.now().astimezone().isoformat()}
                    with (attempt_dir / "station_exit.json").open("x", encoding="utf-8") as out:
                        json.dump(exit_record, out, indent=2)
                        out.write("\n")
                    print(f"本轮工位程序已退出（{site.returncode}），记录 {attempt_dir}", flush=True)
                    if not request_new_handoff(proc):
                        break
            finally:
                # Revoke future model outputs immediately, independently of SDK stop latency.
                done.set()
                active = site is not None and site.poll() is None
                if active:
                    try:
                        os.killpg(site.pid,signal.SIGINT)
                    except ProcessLookupError:
                        active = False
                heartbeat.join(3)
                try:
                    proc.stdin.close()
                except (BrokenPipeError,OSError):
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                finally:
                    try:
                        subprocess.run(["ssh","-S",f"{td}/sock","-O","exit",NODE],stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=4)
                    except (OSError,subprocess.TimeoutExpired):
                        pass
                reader.join(2)
                proc.stdout.close()
                if active:
                    try:
                        site.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        print("尚未收到工位停臂退出确认。请撤销现场运动许可并核对左臂。",file=sys.stderr,flush=True)
                        # Keep supervising the existing controller owner. Its own stop/idle check
                        # must not be cut short by force-killing a process inside the robot SDK.
                        site.wait()


def main():
    p=argparse.ArgumentParser(description="在原 AR5 工位部署经评估的左臂抓放模型。")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--live",action="store_true",help="在工位接入真实左臂")
    action.add_argument("--check-site",action="store_true",help="只读核对现场许可接口和工作区配置")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--site-control",action="store_true",help="使用工位运动许可，不使用 PICO 输入")
    mode.add_argument("--autonomous",action="store_true",help="工位许可下松手自主运行，用 PICO 主动接管左臂")
    p.add_argument("--keep-model",action="store_true",help="本轮退出后保持模型在线，可从终端重新办理移交；默认使用 PICO 握把许可")
    p.add_argument("--gpu",type=int,default=0,help="__AR5_COMPUTE_NAME__ GPU 编号，默认 0")
    args=p.parse_args()
    if (args.site_control or args.autonomous or args.keep_model) and not args.live:
        p.error("运动模式和 --keep-model 需要 --live")
    if args.gpu<0:
        p.error("GPU 编号必须大于等于 0")
    release,digest=install_local(Path(sys.argv[0]).resolve())
    if args.check_site:
        sys.path.insert(0, str(release))
        from site_config import check_station_input
        try:
            check_station_input()
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"现场接口未就绪：{exc}。请由现场维护者核对部署包中的接口说明。") from exc
        print("已完成现场接口只读核对。", flush=True)
        return
    site_python=Path.home()/"miniconda3/envs/xrobo-mujoco/bin/python"
    if not site_python.is_file():
        raise FileNotFoundError(f"工位缺少已登记的真实 AR5 环境：{site_python}")
    subprocess.run([str(site_python),"-B",str(release/"site_live.py"),"--check"],
                   env=station_env(args.site_control, args.autonomous), check=True)
    runs=ROOT/"runs"
    runs.mkdir(parents=True,exist_ok=True)
    run_dir=Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"),dir=runs))
    print(f"本轮工位记录 {run_dir}",flush=True)
    print("连接 __AR5_COMPUTE_NAME__ 加载 checkpoint-10000，请保持工位运动许可处于停止状态。" if args.site_control or args.autonomous
          else "连接 __AR5_COMPUTE_NAME__ 加载 checkpoint-10000，左握把先保持松开。",flush=True)
    keep_model = args.keep_model or args.site_control
    release_info = {"release_sha256":digest, "gpu":args.gpu, "service":"127.0.0.1:51685",
                    "control_mode":"autonomous" if args.autonomous else "site" if args.site_control else "pico",
                    "keep_model":keep_model}
    (run_dir/"release.json").write_text(json.dumps(release_info,indent=2)+"\n")
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    serve_and_run(release,digest,args.gpu,site_python,run_dir,site_control=args.site_control,
                  keep_model=keep_model,autonomous=args.autonomous)
    print(f"本轮运行结束。工位记录 {run_dir}",flush=True)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("本次运行已中断。")
    except (OSError,RuntimeError,ValueError,subprocess.CalledProcessError) as e:
        sys.exit(str(e))
