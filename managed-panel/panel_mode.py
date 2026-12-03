"""Field evidence and transport state for a panel-owned left SDK connection."""
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import threading
import time


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class LinkEvents:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = deque(maxlen=24)
        self.drops = 0
        self.validated = 0
        self.online = None

    def callback(self, online):
        # The SDK can invoke this on a native thread. Never call the SDK here.
        with self.lock:
            self.online = bool(online)
            if not online:
                self.drops += 1
            self.events.append({"at": now(), "online": bool(online)})

    def snapshot(self):
        with self.lock:
            return dict(last_callback_online=self.online, drops=self.drops,
                        needs_validation=self.drops != self.validated, events=list(self.events))

    def acknowledge(self, observed):
        with self.lock:
            if self.drops != observed:
                raise RuntimeError("读取左柜身份和状态期间 SDK 再次报告断线，请重新连接。")
            self.validated = self.drops


def read_logs(robot, sdk):
    ec = {}
    try:
        rows = robot.queryControllerLog(10, {sdk.LogInfoLevel.warning, sdk.LogInfoLevel.error}, ec)
        if ec.get("ec") != 0:
            return {"ec": ec, "records": None}
        return {"ec": ec, "records": [dict(time=str(row.timestamp), code=row.id,
                                            text=str(row.content), repair=str(row.repair)) for row in rows]}
    except Exception as exc:
        return {"ec": ec, "records": None, "error": str(exc)}


def save(control, record):
    path = control.project / "logs/ar5_panel_mode/left-latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(record, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    # The HTTP thread may be serializing a snapshot. Publish independent values.
    control.update(mode_attempt=json.loads(json.dumps(record)))


def readback(control, record):
    # Only repeat reads. Transport rejection is still recorded if auto later reads back.
    until = time.monotonic() + 5
    while not control.closed.is_set() and not control.cancel.is_set():
        try:
            state, _ = control.monitor()
        except Exception as exc:
            record["readback"].append(dict(at=now(), error=str(exc)))
            control.update(ready=False, mode=None, power=None, op=None, joints=[], flange=[])
            if control.link_events.snapshot()["needs_validation"]:
                break
        else:
            mode, power, op = state
            record["readback"].append(dict(at=now(), mode=mode, power=power, op=op))
            if mode == "automatic" and op == "idle" and power in {"on", "off"}:
                return True
            if power not in {"on", "off"} or op != "idle":
                break
            if record["sdk_ec"].get("ec") not in (0, None):
                break
        if time.monotonic() >= until or control.closed.wait(.15):
            break
    return False


def automatic(control):
    robot = control.require_robot()
    record = dict(address=control.address, arm_id=control.arm_id, at=now(),
                  stage="preflight", sdk_ec={}, write_attempted=False, readback=[])
    try:
        state, _ = control.idle()
        record["before"] = dict(zip(("mode", "power", "op"), state))
        if state[0] == "automatic":
            record["stage"] = "already_automatic"
            control.note("左柜已回读自动、空闲。")
            return
        record["logs_before"] = read_logs(robot, control.sdk)
        # The log read can block. Recheck state immediately before the command.
        state, _ = control.idle()
        if state[0] == "automatic":
            record["stage"] = "already_automatic"
            control.note("左柜已回读自动、空闲。")
            return
        control.confirm_not_cancelled()
        record.update(stage="write_pending", write_attempted=None, write_at=now())
        save(control, record)
        # A transport failure may occur after this call has reached the cabinet.
        # The operator's request is issued at most once.
        record["write_attempted"] = True
        try:
            robot.setOperateMode(control.sdk.OperateMode.automatic, record["sdk_ec"])
        except Exception as exc:
            record["sdk_exception"] = str(exc) or type(exc).__name__
        record.update(returned_at=now(), stage="readback")
        save(control, record)
        confirmed = readback(control, record)
        accepted = record["sdk_ec"].get("ec") == 0 and "sdk_exception" not in record
        if not (accepted and confirmed):
            result = record["readback"][-1] if record["readback"] else {}
            status = ("/".join(result[k] for k in ("mode", "power", "op")) if "mode" in result
                      else result.get("error", "未取得"))
            record["stage"] = "unconfirmed" if accepted else "sdk_error"
            if not control.link_events.snapshot()["needs_validation"]:
                record["logs_after"] = read_logs(robot, control.sdk)
            raise RuntimeError(f"左柜切换自动未正常完成。setOperateMode {record['sdk_ec']} "
                               f"{record.get('sdk_exception', '')}；切换后回读 {status}。"
                               "可导出本次切换和双腕记录。")
        record["stage"] = "confirmed"
        control.note("左柜已回读自动、空闲。")
    except Exception as exc:
        record["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        record.update(finished_at=now(), transport=control.link_events.snapshot())
        save(control, record)
