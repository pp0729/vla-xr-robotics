"""Prepare a left GR00T trial through the field panel and its original, clean SDK handoff."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

# Field audit 2026-12-03 and the matching published P07 variant. Select one whole revision.
PANEL_FILES = {
    "app.py": ('995ba9291803af281354f60dea603da64969fd42874e2380006905a01b40d4ba', '57ca448b9a56ee9cf657ca12f81da66be2bd68e49e13db30be6bce9720fe1456'),
    "left_session.py": ('e0714bc3f212291c765004d30971ec77883920c8561889141319a5d62154f18e',),
    "controller.py": ('2a83d3ff1363eb5a445e2c16e2247215b26e70bc94446e65d3a0b37b84295246', '1be14dbee540dfeb1ec15742d67a1becfb41e8d930e5125b90e4796ceea509a7'),
    "ar5_frame_check.py": ('4da203571876a5db3fed8a9c3bd70a9baca138f990ec8631bacdb95b4e5f6e5e',),
    "panel_mode.py": ('4aff85f4b81bafa38617da981cf3e06912989b23b1e19753ee1178285a95ef4a',),
    "right_monitor.py": ('5361b4bcf3f575668ffafbc8adb36f1a950cfa6b315edbb94f312ab9c946f597',),
    "right_session.py": ('20b9b65cd6a20e706a83161da4274490cae3f02da00ddc44122ffdbe4f8b1615', '97117a729843b75fe33aa3747ac48db0c839872046269c274d5c67b93ddd4a0e'),
    "right_control.py": ('66f4b46ce20962ac87988439b70cd552b0273aa739c79708d8c99407dba3c8ba',),
    "right_wrist_trace.py": ('f8584860a0c5f6636e95709bb792fd9de254e15a31265b52625b9b16f2474379',),
    "wrist.py": ('d8a68a97757fb3e71025f6021342122fb5b337964a383632b9f34c0d4bff5018',),
    "web/ui.js": ('f1316fcdd739280e37419822c2f534b27c1c266137cf7572a73f7f24fbf9b3ca', '617df93a950b473a4e0eec0fef4efd9068728b7517bcf93d058937eb9f0e5ee6'),
    "web/index.html": ('5c5b0dbfe7e51881437bba571b4dc3e1b2b29c3546e65e27a98ae45ef5872ac8', 'ad8b827872400d3f64dd1a14572f362c6e44e9866cf15bf29dad082b1be83c5d'),
    "web/ui.css": ('796045de652bd7dbd09fa912b58f9b77470a15ea719bcc80b564514470d460e9',),
}

def verify_panel(panel):
    revisions = {0, 1}
    for name, accepted in PANEL_FILES.items():
        path = panel / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        revisions = {i for i in revisions if actual == accepted[i if len(accepted) == 2 else 0]}
        if not revisions:
            raise RuntimeError(f"已登记的上位机版本与移交程序不匹配，请保留本机文件：{path}")
    launcher = panel / "project-teleop"
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise RuntimeError(f"上位机缺少已登记的工位启动器：{launcher}")


# Keep the original control elements, confirmation dialogs and availability logic. The
# preparation page shows only the controls needed to connect the left cabinet and hand it off.
PREP_UI = """
;(() => {
  selectArm("left");
  const section = document.createElement("section");
  section.id = "model-prep";
  section.innerHTML = `
    <h1>GR00T 左臂抓放</h1>
    <p>从左到右按顺序操作。每一步都等左柜状态更新后再继续。</p>
    <div class="power-actions" id="model-actions"></div>
    <p>控制器状态　<span id="model-status"></span></p>
    <p>移交后等待终端显示左臂已就绪，再按本轮控制方式发出运动许可。</p>
    <div class="power-actions" id="model-secondary"></div>
    <div id="model-messages" aria-live="polite"></div>`;
  document.body.prepend(section);
  function move(ids, destination) {
    for (const id of ids) {
      destination.append(document.getElementById(id), document.createTextNode("　"));
    }
  }
  move(["connect", "auto", "power-on", "pico"], document.getElementById("model-actions"));
  move(["stop", "power-off"], document.getElementById("model-secondary"));
  move(["mode", "power-state", "operation"], document.getElementById("model-status"));
  move(["notice", "pico-reason", "events"], document.getElementById("model-messages"));
  document.getElementById("pico").textContent = "移交给 GR00T";
  document.title = "GR00T 左臂抓放";
})();
"""

PREP_CSS = """
body { display: block; }
body > aside, body > main { display: none !important; }
#model-prep { max-width: 50rem; margin: 3rem auto; padding: 2rem; color: #18242e; background: white; }
#model-prep p { margin: 1rem 0; }
#model-prep .power-actions { display: flex; flex-wrap: wrap; gap: .5rem; }
"""

def configure_panel(app):
    original_commands = app.ArmCommands
    original_handler = app.handler

    class LeftPreparationCommands(original_commands):
        def submit(self, action, args):
            if action == "power":
                if set(args) != {"on"} or type(args["on"]) is not bool:
                    raise ValueError("请在左臂准备页确认电机操作")
            elif action not in {"connect", "automatic", "pico", "disconnect", "stop", "alarms", "diagnose_connection"} or args:
                raise ValueError("本页只受理左臂准备及移交操作")
            return super().submit(action, args)

    def preparation_handler(*args):
        class PreparationPage(original_handler(*args)):
            def respond(self, status, payload, content_type):
                if status == 200 and self.path == "/ui.js":
                    # Keep the native dialog and its revalidation/dispatch for handoff.
                    payload = payload.replace("启动 PICO 遥操？".encode(), "将左臂和夹爪移交给 GR00T？".encode())
                    payload += PREP_UI.encode()
                elif status == 200 and self.path == "/ui.css":
                    payload += PREP_CSS.encode()
                super().respond(status, payload, content_type)
        return PreparationPage

    app.ArmCommands = LeftPreparationCommands
    app.handler = preparation_handler


def run_panel(panel, xr, python):
    """Called by the sole console owner. Never dispatch a stock/manual teleop executable."""
    verify_panel(panel)
    print("打开左臂准备页 http://127.0.0.1:8765 。点击「连接左臂」「切换自动」「上电」，"
          "等左柜显示自动、已上电、空闲后点击「移交给 GR00T」并确认。", flush=True)
    env = dict(os.environ, AR5_PANEL_PROJECT=str(xr), PYTHONUNBUFFERED="1")
    env.pop("AR5_CONSOLE_TOKEN", None)
    # Preserve the station owner's process group so the supervisor can interrupt
    # the field app and its SDK workers and wait for their original cleanup.
    proc = subprocess.Popen([str(python), "-B", str(Path(__file__).resolve()), str(panel), str(xr)],
                            cwd=panel, env=env)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        while proc.poll() is None:
            try:
                # The supervisor interrupted the process group, including the panel.
                # A second SIGINT could interrupt the native app while it releases its SDK.
                proc.wait()
            except KeyboardInterrupt:
                continue
        raise
    if rc != 42:
        raise RuntimeError(f"左臂准备页已退出（状态 {rc}），未收到完整左臂移交。")
    print("原上位机已完成左臂移交并退出，正在进入模型控制。", flush=True)


if __name__ == "__main__":
    panel = Path(sys.argv[1]).resolve(strict=True)
    xr = Path(sys.argv[2]).resolve(strict=True)
    verify_panel(panel)
    sys.path.insert(0, str(panel))
    import app
    configure_panel(app)
    sys.argv = [str(panel/"app.py"), "--launcher", str(panel/"project-teleop"), "--project", str(xr)]
    sys.exit(app.main())
