"""Receive a session-scoped motion grant from the workstation interlock bridge."""
import json
import math
import os
import select
import socket
import stat
import struct
import time
from pathlib import Path


_ENDPOINT = Path("/run/ar5-left-site/permit.sock")
_FIELDS = frozenset(("v", "controller_id", "workspace_id", "seq", "sample_ns", "grant", "enabled"))
_BAD_EVENTS = select.POLLHUP | select.POLLERR | select.POLLNVAL | select.POLLRDHUP


class SitePermitError(RuntimeError):
    """The site permit is unavailable or no longer valid for this session."""


def _unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate keys")
    return data


def _socket_owner():
    for directory in (_ENDPOINT.parent.parent, _ENDPOINT.parent):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise SitePermitError(f"工位许可目录的属主或权限不符：{directory}")
    info = _ENDPOINT.lstat()
    if not stat.S_ISSOCK(info.st_mode):
        raise SitePermitError("工位许可入口须为本机套接字")
    return info


class SitePermit:
    """A read-only subscriber. A revoked lease cannot be rearmed on this connection."""

    def __init__(self, controller_id, workspace_id, max_age_s):
        if any(type(x) is not str or not 1 <= len(x) <= 256 for x in (controller_id, workspace_id)):
            raise ValueError("控制器或工作区标识无效")
        if type(max_age_s) not in (float, int) or not math.isfinite(max_age_s) or not 0 < max_age_s <= 60:
            raise ValueError("工位许可的有效时间无效")
        self.controller_id, self.workspace_id = controller_id, workspace_id
        self.age_ns = int(max_age_s * 1e9)
        if self.age_ns < 1:
            raise ValueError("工位许可的有效时间不足 1 ns")
        self._socket = self._poll = self._last = None
        self._grant = None
        self._state = "new"

    def __enter__(self):
        if self._state != "new":
            raise SitePermitError("需要新的工位许可会话")
        try:
            info = _socket_owner()
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self._socket.settimeout(min(1., self.age_ns / 1e9))
            self._socket.connect(str(_ENDPOINT))
            self._socket.setblocking(False)
            creds = struct.Struct("iII")
            pid, uid, _ = creds.unpack(self._socket.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, creds.size))
            if pid <= 0 or (uid != 0 and (uid != info.st_uid or uid == os.geteuid())):
                raise SitePermitError("工位许可服务的进程身份未通过校验")
            current = _socket_owner()
            if (current.st_dev, current.st_ino, current.st_uid) != (info.st_dev, info.st_ino, info.st_uid):
                raise SitePermitError("连接期间工位许可入口发生改变")
            self._poll = select.poll()
            self._poll.register(self._socket, select.POLLIN | _BAD_EVENTS)
            self._state = "connected"
            return self
        except (OSError, SitePermitError) as exc:
            self.close()
            raise SitePermitError(f"无法接入工位运动许可：{exc}") from exc

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._state = "closed"
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def _poll_readable(self, timeout_ms):
        for _, flags in self._poll.poll(timeout_ms):
            if flags & _BAD_EVENTS:
                raise SitePermitError("工位运动许可已断开")
            if flags & select.POLLIN:
                return True
        return False

    def _decode(self, raw):
        try:
            msg = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError) as exc:
            raise SitePermitError("工位运动许可消息无效") from exc
        if type(msg) is not dict or set(msg) != _FIELDS:
            raise SitePermitError("工位运动许可消息字段不符")
        if (type(msg["v"]) is not int or msg["v"] != 1 or msg["controller_id"] != self.controller_id
                or msg["workspace_id"] != self.workspace_id or type(msg["enabled"]) is not bool):
            raise SitePermitError("工位许可协议、控制器或工作区不匹配")
        if any(type(msg[k]) is not int or not 0 <= msg[k] < 2**63 for k in ("seq", "sample_ns", "grant")):
            raise SitePermitError("工位许可序号、采样时间或启动编号无效")
        # A synchronous wrist transaction can leave older continuous samples in
        # the queue. Preserve every edge, then check the age of the newest one.
        if msg["sample_ns"] > time.monotonic_ns():
            raise SitePermitError("工位运动许可时钟不符")
        if msg["enabled"] and msg["grant"] == 0:
            raise SitePermitError("工位尚未签发启动许可")
        prior = self._last
        if prior is not None:
            interval = msg["sample_ns"] - prior["sample_ns"]
            if msg["seq"] != prior["seq"] + 1 or not 0 < interval <= self.age_ns:
                raise SitePermitError("工位许可采样不连续")
            rising = msg["enabled"] and not prior["enabled"]
            if (rising and msg["grant"] <= prior["grant"]) or (not rising and msg["grant"] != prior["grant"]):
                raise SitePermitError("工位启动许可编号不连续")
        return msg

    def _read_available(self, on_sample):
        # Do not authorize motion while any stop could still be hidden in the queue.
        for _ in range(64):
            if not self._poll_readable(0):
                return
            try:
                raw, ancillary, flags, _ = self._socket.recvmsg(2048)
            except BlockingIOError:
                return
            if not raw or ancillary or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise SitePermitError("工位运动许可连接关闭或消息不完整")
            msg = self._decode(raw)
            self._last = msg
            if self._grant is not None and (not msg["enabled"] or msg["grant"] != self._grant):
                raise SitePermitError("工位已撤销本轮运动许可")
            on_sample(msg)
        if self._poll_readable(0):
            raise SitePermitError("工位运动许可消息积压")

    def _consume(self, on_sample, done):
        started_ns = time.monotonic_ns()
        try:
            while True:
                self._read_available(on_sample)
                baseline = self._last["sample_ns"] if self._last is not None else started_ns
                remaining = baseline + self.age_ns - time.monotonic_ns()
                if remaining <= 0:
                    raise SitePermitError("工位运动许可心跳已过期")
                if done():
                    return
                self._poll_readable(max(1, (remaining + 999_999) // 1_000_000))
        except (OSError, SitePermitError) as exc:
            self.close()
            raise SitePermitError(str(exc)) from exc

    def probe(self):
        """Read a fresh status without accepting any start or sending to the site."""
        if self._state != "connected":
            raise SitePermitError("只读许可检查需要已连接且未启动的会话")
        initial = self._last
        self._consume(lambda _: None, lambda: self._last is not initial)
        return dict(self._last)

    def arm(self):
        if self._state != "connected":
            raise SitePermitError("需要新的工位启动许可")
        armed_at = time.monotonic_ns()
        stopped_grant = None

        def observe(msg):
            nonlocal stopped_grant
            if msg["sample_ns"] <= armed_at:
                return
            if not msg["enabled"]:
                stopped_grant = msg["grant"]
            elif stopped_grant is not None and msg["grant"] > stopped_grant:
                self._grant = msg["grant"]

        self._consume(observe, lambda: self._grant is not None)
        self._state = "active"

    def check(self):
        if self._state != "active":
            raise SitePermitError("缺少本轮有效的工位运动许可")
        # done() is true after one drain; this path never waits for a new sample.
        self._consume(lambda _: None, lambda: True)
        return True

    permit = check
