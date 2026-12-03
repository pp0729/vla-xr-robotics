"""Three synchronized RGB cameras for one live MuJoCo model.

The 100 Hz owner calls ``offer`` immediately after a physics cycle while it
holds the existing viewer lock. One worker owns one MjData, one Renderer, and
all file handles. Frames are sampled at most 20 Hz; a full one-slot queue
causes an explicit drop instead of delaying the robot or replaying old states.

The optional preview is local-only HTTP, independent of the free-view window.
The episode videos are ordinary MJPEG AVI files written with stdlib/Pillow;
no ffmpeg or OpenCV process is launched. Video frames and each JSONL row are
from the same immutable qpos snapshot. No physics step is made here.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
from socketserver import ThreadingMixIn
import struct
from threading import BoundedSemaphore, Event, Lock, Thread
import time
from typing import Any, Callable

import numpy as np
from .task_text import DEFAULT_TASK_DESCRIPTION


CAMERAS = ('cam_left_wrist', 'cam_right_wrist', 'cam_high')
REVIEW_RESULTS = ('success', 'failure', 'pending')
PREVIEW_HTML = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AR5 B 采集</title>
<style>
* {box-sizing:border-box} body {margin:0;height:100vh;height:100dvh;overflow:hidden;background:#161a20;color:#f3f6fa;font:14px sans-serif;display:flex;flex-direction:column}
#recording-status {flex:none;min-height:40px;padding:8px 12px;font-size:18px;font-weight:700;background:#3b4149;border-bottom:3px solid #aeb6c0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#recording-status[data-phase="recording"] {background:#681b22;border-color:#ff394d}
#recording-status[data-phase="saving"] {background:#624614;border-color:#ffca50}
#recording-status[data-phase="stopped"] {background:#173d33;border-color:#60d7a8}
#recording-status[data-phase="error"],#recording-status[data-phase="unknown"] {background:#5b241c;border-color:#ff876b}
.dot {display:inline-block;width:15px;height:15px;border-radius:50%;background:#ff3045;margin-right:8px;vertical-align:middle}
main {flex:1;min-height:0;display:flex;flex-direction:column;gap:5px;padding:6px 10px}
#toolbar {flex:none;display:flex;align-items:center;flex-wrap:wrap;gap:5px 14px;padding:5px 7px;background:#252d38;border:1px solid #687789;border-radius:5px}
#position-controls,#review-actions,#review-controls {display:flex;align-items:center;flex-wrap:wrap;gap:5px}
label {white-space:nowrap} input {width:61px;font-size:15px;padding:5px 3px;background:#f0f4f8;color:#10161d;border:1px solid #9bb0c3;border-radius:3px}
button,summary {font-size:14px;padding:7px 9px;color:white;background:#34485c;border:1px solid #9bb0c3;border-radius:4px;cursor:pointer;white-space:nowrap}
button[aria-pressed="true"] {box-shadow:inset 0 0 0 2px #ffca50} button:disabled {opacity:.45;cursor:default}
#export-success {background:#27634e} #selected-review {max-width:360px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#e9dfb4}
#bottle-result {font-size:13px;color:#cce0f5;flex:none;overflow-wrap:anywhere}
#review-error {color:#ff9a89;font-weight:bold;flex:none} #review-error:empty {display:none}
#export-summary {font-size:13px;color:#aadfc7;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
details {position:relative} summary {list-style:none;background:#343c48} summary::-webkit-details-marker {display:none}
.drawer {position:fixed;z-index:20;top:115px;right:10px;width:min(1000px,95vw);max-height:calc(100dvh - 135px);overflow:auto;padding:14px;background:#202833;border:2px solid #9bb0c3;box-shadow:0 8px 30px #000b;overflow-wrap:anywhere}
#review-lists {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px} #review-lists section {min-width:0;border:1px solid #637184;padding:6px}
#review-lists ul {padding-left:18px} #review-lists button {white-space:normal;overflow-wrap:anywhere;text-align:left;font-size:12px;padding:5px;margin:3px 0;max-width:100%}
#latest-saved,#export-status {margin:8px 0;white-space:normal;overflow-wrap:anywhere}
#camera-labels {display:grid;grid-template-columns:repeat(3,1fr);text-align:center;flex:none;color:#b7c9dc;font-size:13px}
#video-stage {flex:1;min-height:0;width:100%;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#0c1015}
#three {display:block;width:100%;height:100%;object-fit:contain;object-position:top center;min-height:0}
.camera-tile {flex:1;min-width:0;height:100%;display:flex;flex-direction:column;margin:0;gap:4px}
.camera-tile img {display:block;width:100%;height:100%;min-height:0;object-fit:contain;object-position:top center}
.camera-stream-state {flex:none;text-align:center;padding:5px;background:#29323d;color:#f5cd69;font-size:13px}
.camera-stream-state[data-phase="live"] {color:#82e1a6;background:#15382c}
.camera-stream-state[data-phase="stale"] {color:#ffb29c;background:#572d23}
@media(max-width:850px) {#toolbar {gap:4px} #selected-review {max-width:240px} #review-lists {grid-template-columns:1fr} #recording-status {font-size:16px}}
</style></head><body>
<div id="recording-status" role="status" aria-live="polite" data-phase="unknown">连接中断／状态未知</div>
<main>
<div id="toolbar">
<div id="position-controls">
<strong>偏移 cm</strong>
<label>瓶 X <input id="bottle-x" type="number" step="0.5" value="0"></label>
<label>Y <input id="bottle-y" type="number" step="0.5" value="0"></label>
<label>盘 X <input id="plate-x" type="number" step="0.5" value="0"></label>
<label>Y <input id="plate-y" type="number" step="0.5" value="0"></label>
<button id="bottle-apply" type="button" disabled>应用并复位</button>
</div>
<div id="review-controls"><span id="selected-review">暂无 episode</span>
<div id="review-actions"><button type="button" data-result="success">成功</button><button type="button" data-result="failure">失败</button><button type="button" data-result="pending">待确认</button></div>
<button id="export-success" type="button">导出成功示范</button><span id="export-summary">待导出</span>
</div>
<details id="history-panel"><summary>历史记录 ▾</summary><div class="drawer"><strong>历史与本次记录（点击选择）</strong><div id="review-lists"></div></div></details>
<details id="details-panel"><summary>说明／详细状态 ▾</summary><div class="drawer">
<div id="latest-saved">刚刚保存：暂无 episode</div><div id="export-status">待导出</div>
<p>V：开始／停止录制；R：复用最近成功摆位，复位准备下一条。录制中须先停止并等待保存完成，复位后松开握持再接管。</p>
<p>偏移使用机器人世界坐标：+X 前方、+Y 左方。瓶盘的 0,0 分别对应场景默认位置；默认盘心已沿 X 与瓶位对齐。高度和朝向沿用场景初值。</p>
<p>成功表示你确认完成抓取、抬升、放盘和松爪；文件完整性另行检查。</p>
</div></details>
</div>
<div id="bottle-result" role="status">位置状态未知</div><div id="review-error" role="alert"></div>
<div id="camera-labels"><span>左腕 · cam_left_wrist</span><span>右腕 · cam_right_wrist</span><span>固定 · cam_high</span></div>
<section id="video-stage">
<figure class="camera-tile"><div id="status-cam_left_wrist" class="camera-stream-state" data-phase="waiting" role="status">等待首帧</div><img id="image-cam_left_wrist" alt="左腕实时画面"></figure>
<figure class="camera-tile"><div id="status-cam_right_wrist" class="camera-stream-state" data-phase="waiting" role="status">等待首帧</div><img id="image-cam_right_wrist" alt="右腕实时画面"></figure>
<figure class="camera-tile"><div id="status-cam_high" class="camera-stream-state" data-phase="waiting" role="status">等待首帧</div><img id="image-cam_high" alt="固定相机实时画面"></figure>
</section>
</main>
<script>
const bar = document.getElementById('recording-status');
const latestSaved = document.getElementById('latest-saved');
const selectedReview = document.getElementById('selected-review');
const reviewLists = document.getElementById('review-lists');
const reviewError = document.getElementById('review-error');
const reviewButtons = [...document.querySelectorAll('#review-actions button')];
const exportButton = document.getElementById('export-success');
const exportStatus = document.getElementById('export-status');
const bottleButton = document.getElementById('bottle-apply');
const bottleResult = document.getElementById('bottle-result');
const bottleX = document.getElementById('bottle-x');
const bottleY = document.getElementById('bottle-y');
const plateX = document.getElementById('plate-x');
const plateY = document.getElementById('plate-y');
const exportSummary = document.getElementById('export-summary');
let bottleBusy = false;
let bottleInitialized = false;
let bottleClientError = '';
const resultNames = {success:'成功', failure:'失败', pending:'待确认'};
let lastStatusAt = 0;
let statusBusy = false;
let reviewBusy = false;
let selectedEpisode = null;
let lastSavedSeen = null;
let latestStatus = null;
let reviewClientError = '';
let exportClientError = '';
function unknown() {
  bar.dataset.phase = 'unknown'; bar.textContent = '连接中断／状态未知';
  reviewButtons.forEach(button => button.disabled = true);
  exportButton.disabled = true;
  bottleButton.disabled = true;
  bottleResult.textContent = '连接中断／位置状态未知';
}
function paintBottle(s) {
  const placement = s.bottle_placement;
  const plate = s.plate_placement;
  const request = s.bottle_position_request || {};
  const ready = placement && plate && ['idle', 'stopped'].includes(s.recording_phase) &&
    !s.record_transition_pending && !request.pending;
  bottleButton.disabled = !ready || bottleBusy;
  if (!placement) { bottleResult.textContent = '当前入口未启用 B 场景位置调节'; return; }
  if (!bottleInitialized) {
    bottleX.value = placement.offset_cm.x; bottleY.value = placement.offset_cm.y;
    if (plate) { plateX.value = plate.offset_cm.x; plateY.value = plate.offset_cm.y; }
    bottleInitialized = true;
  }
  const current = '已应用：瓶(' + placement.offset_cm.x + ', ' + placement.offset_cm.y + ') cm · 盘(' +
    (plate ? plate.offset_cm.x + ', ' + plate.offset_cm.y : '未配置') + ') cm · +X 前 / +Y 左。';
  bottleResult.textContent = current + (request.pending ? '正在校验并复位…' :
    (request.message || '可设置偏移后点击“应用并复位”。')) +
    (bottleClientError ? ' ' + bottleClientError : '');
}
function paintReviews(s) {
  latestStatus = s;
  const entries = Array.isArray(s.episode_reviews) ? s.episode_reviews : [];
  if (s.last_episode_name && s.last_episode_name !== lastSavedSeen) {
    lastSavedSeen = s.last_episode_name;
    selectedEpisode = s.last_episode_name;
  }
  if (!selectedEpisode && entries.length) selectedEpisode = entries[entries.length - 1].episode;
  const selected = entries.find(item => item.episode === selectedEpisode);
  latestSaved.textContent = '刚刚保存：' + (s.last_episode_name || '暂无 episode');
  selectedReview.textContent = selected ?
    '当前选择：' + selected.episode + ' · ' + resultNames[selected.result] +
      (selected.marked ? '（已标记）' : '（未标记，默认待确认）') :
    '当前选择：暂无已保存 episode';
  selectedReview.title = selectedReview.textContent;
  reviewError.textContent = s.review_error || reviewClientError;
  reviewButtons.forEach(button => {
    button.disabled = !selected || reviewBusy ||
      ['unknown', 'saving'].includes(bar.dataset.phase) ||
      performance.now() - lastStatusAt > 2500;
    button.setAttribute('aria-pressed', String(!!selected && button.dataset.result === selected.result));
  });
  const exportInfo = selected && selected.export ? selected.export : {state:'pending'};
  const exportNames = {pending:'待导出', running:'进行中', completed:'完成', error:'错误'};
  exportStatus.textContent = selected ?
    '导出：' + (exportInfo.stage === 'queued' ? '待导出（队列中）' :
      (exportNames[exportInfo.state] || '不可用')) +
      (exportInfo.state === 'running' ? ' · ' + exportInfo.stage : '') +
      (exportInfo.state === 'completed' && exportInfo.precomp_targets ?
        ' · ' + exportInfo.precomp_targets : '') +
      (exportInfo.error ? ' · ' + exportInfo.error : '') +
      (exportClientError ? ' · ' + exportClientError : '') : '导出：待导出';
  exportSummary.textContent = '导出：' + (exportInfo.stage === 'queued' ? '排队中' : (exportNames[exportInfo.state] || '不可用'));
  exportSummary.title = exportStatus.textContent;
  exportButton.disabled = !selected || !selected.marked || selected.result !== 'success' ||
    !selected.export || exportInfo.state === 'running' ||
    exportInfo.state === 'completed' || exportInfo.state === 'error' ||
    exportInfo.stage === 'queued' || reviewBusy ||
    ['unknown', 'saving'].includes(bar.dataset.phase) ||
    performance.now() - lastStatusAt > 2500;
  reviewLists.replaceChildren();
  for (const result of ['success', 'failure', 'pending']) {
    const group = entries.filter(item => item.result === result);
    const section = document.createElement('section');
    const heading = document.createElement('h4');
    heading.textContent = resultNames[result] + '（' + group.length + '）';
    const list = document.createElement('ul');
    for (const item of group) {
      const row = document.createElement('li');
      const choose = document.createElement('button');
      choose.type = 'button';
      choose.textContent = item.episode + (item.marked ? ' · 已标记' : ' · 未标记');
      choose.addEventListener('click', () => {
        selectedEpisode = item.episode;
        paintReviews(latestStatus);
      });
      row.append(choose); list.append(row);
    }
    section.append(heading, list); reviewLists.append(section);
  }
}
function paint(s) {
  const phase = s.recording_phase;
  bar.dataset.phase = phase;
  if (phase === 'recording') {
    const seconds = Number(s.episode_elapsed_s || 0).toFixed(1);
    bar.replaceChildren();
    const dot = document.createElement('span'); dot.className = 'dot';
    bar.append(dot, document.createTextNode('正在录制 · ' + seconds + ' 秒 · 已写 ' +
      s.episode_frames_written + ' 帧 · ' + (s.episode_name || '目录待建立')));
  } else if (phase === 'saving') {
    bar.textContent = '正在保存 · ' + (s.episode_name || 'episode');
  } else if (phase === 'stopped') {
    bar.textContent = '已停止 · ' + (s.last_episode_name || '未生成 episode');
  } else if (phase === 'error') {
    bar.textContent = '发生错误 · ' + (s.last_error || '记录器错误');
  } else {
    bar.dataset.phase = 'idle'; bar.textContent = '未录制';
  }
  bar.title = bar.textContent;
  paintReviews(s);
  paintBottle(s);
}
bottleButton.addEventListener('click', async () => {
  if (bottleButton.disabled) return;
  bottleBusy = true; bottleButton.disabled = true;
  try {
    const inputs = [bottleX,bottleY,plateX,plateY];
    if (inputs.some(input => input.value.trim() === '')) throw Error('请填写瓶子和盘子的 X、Y');
    const [x,y,px,py] = inputs.map(input => Number(input.value));
    if (![x,y,px,py].every(Number.isFinite)) throw Error('X、Y 必须为有限数值');
    const response = await fetch('/scene-positions', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({
        bottle:{x_cm:x,y_cm:y},plate:{x_cm:px,y_cm:py}})});
    const value = await response.json();
    if (!response.ok) throw Error(value.error || '应用失败');
    bottleClientError = '';
    if (latestStatus) latestStatus.bottle_position_request = value;
  } catch (error) { bottleClientError = '未应用：' + error.message; }
  finally { bottleBusy = false; if (latestStatus) paintBottle(latestStatus); }
});
reviewButtons.forEach(button => button.addEventListener('click', async () => {
  if (!latestStatus || !selectedEpisode || reviewBusy ||
      ['unknown', 'saving'].includes(bar.dataset.phase) ||
      performance.now() - lastStatusAt > 2500) return;
  reviewBusy = true;
  reviewButtons.forEach(item => item.disabled = true);
  try {
    const response = await fetch('/review', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({episode:selectedEpisode, result:button.dataset.result})});
    const value = await response.json();
    if (!response.ok) throw Error(value.error || '标记保存失败');
    const item = latestStatus.episode_reviews.find(entry => entry.episode === selectedEpisode);
    if (item) Object.assign(item, value);
    reviewClientError = '';
  } catch (error) {
    reviewClientError = '标记未保存：' + error.message;
  } finally {
    reviewBusy = false;
    if (latestStatus) paintReviews(latestStatus);
  }
}));
exportButton.addEventListener('click', async () => {
  if (!latestStatus || !selectedEpisode || exportButton.disabled) return;
  exportButton.disabled = true;
  try {
    const response = await fetch('/export', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({episode:selectedEpisode})});
    const value = await response.json();
    if (!response.ok) throw Error(value.error || '导出请求失败');
    const item = latestStatus.episode_reviews.find(entry => entry.episode === selectedEpisode);
    if (item) item.export = value;
    exportClientError = '';
  } catch (error) {
    exportClientError = '导出请求失败：' + error.message;
  }
  if (latestStatus) paintReviews(latestStatus);
});
async function pollStatus() {
  if (statusBusy) return;
  statusBusy = true;
  const abort = new AbortController();
  const timeout = setTimeout(() => abort.abort(), 1500);
  try {
    const response = await fetch('/status.json', {cache:'no-store', signal:abort.signal});
    if (!response.ok) throw Error('status HTTP ' + response.status);
    const s = await response.json();
    if (s.recording_phase !== 'error' && (!s.worker_alive ||
        s.worker_heartbeat_age_s === null || s.worker_heartbeat_age_s > 3)) {
      throw Error('recorder state stale');
    }
    lastStatusAt = performance.now(); paint(s);
  } catch (_) { unknown(); }
  finally { clearTimeout(timeout); statusBusy = false; }
}
setInterval(pollStatus, 500); pollStatus();
setInterval(() => { if (performance.now() - lastStatusAt > 2500) unknown(); }, 500);
// At most one fetch/decode per camera. Never replace an in-flight img.src,
// and retain the last decoded image when a stream or the server is down.
const cameraNames = ['cam_left_wrist','cam_right_wrist','cam_high'];
const cameraStreams = {};
window.ar5PreviewEvidence = {opened_epoch_ms:Date.now(), cameras:{}};
let previewClosed = false;
function paintStream(name) {
  const stream = cameraStreams[name];
  const label = document.getElementById('status-' + name);
  const age = stream.lastNewAt === null ? null : (performance.now() - stream.lastNewAt) / 1000;
  const backend = latestStatus && latestStatus.preview_cameras && latestStatus.preview_cameras[name];
  const backendAge = backend ? backend.age_s : null;
  const stale = stream.hasImage && (age > 2 || (backendAge !== null && backendAge > 2) ||
    performance.now() - lastStatusAt > 2500);
  label.dataset.phase = !stream.hasImage ? 'waiting' : stale ? 'stale' : 'live';
  label.textContent = !stream.hasImage ? '等待首帧 · ' +
    (backend && backend.renderer_ready ? '渲染器已就绪' : '等待渲染器') +
    ' · 自动重试' + (stream.error ? ' · ' + stream.error : '') :
    stale ? '停更 · 保留最后一帧 · 自动重连' + (stream.error ? ' · ' + stream.error : '') :
    '实时 · 帧 ' + stream.frame + ' · 仿真 ' + Number(stream.simTime).toFixed(2) + ' s';
  label.title = JSON.stringify({camera:name,backend,network_error:stream.error});
}
async function pollCamera(name) {
  const stream = cameraStreams[name];
  if (previewClosed || stream.busy) return;
  stream.busy = true;
  const abort = new AbortController(); stream.abort = abort;
  const timeout = setTimeout(() => abort.abort(), 2000);
  try {
    const response = await fetch('/' + name + '.jpg?t=' + Date.now(), {cache:'no-store',signal:abort.signal});
    if (!response.ok) {
      if (response.body) await response.body.cancel();
      throw Error('HTTP ' + response.status);
    }
    const key = response.headers.get('X-AR5-Generation') + ':' + response.headers.get('X-AR5-Frame');
    if (key !== stream.key) {
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      try {
        const decoded = new Image(); decoded.src = url; await decoded.decode();
        if (!decoded.naturalWidth || !decoded.naturalHeight) throw Error('图像解码失败');
        if (previewClosed) { URL.revokeObjectURL(url); return; }
        const previous = stream.url;
        document.getElementById('image-' + name).src = url;
        stream.url = url; stream.key = key; stream.hasImage = true;
        stream.frame = response.headers.get('X-AR5-Frame');
        stream.simTime = response.headers.get('X-AR5-Sim-Time');
        stream.lastNewAt = performance.now();
        if (previous) URL.revokeObjectURL(previous);
        const evidence = window.ar5PreviewEvidence.cameras[name];
        if (evidence.first_display_epoch_ms === undefined) {
          evidence.first_display_epoch_ms = Date.now();
          evidence.first_display_elapsed_ms = performance.now();
          evidence.first_frame = stream.frame;
        }
        evidence.last_generation_frame = key;
        evidence.last_display_epoch_ms = Date.now();
        evidence.decoded_width = decoded.naturalWidth; evidence.decoded_height = decoded.naturalHeight;
      } catch (error) { URL.revokeObjectURL(url); throw error; }
    } else if (response.body) {
      // A frozen/no-new-frame response still owns a network body.
      await response.body.cancel();
    }
    stream.error = '';
  } catch (error) { stream.error = error.name === 'AbortError' ? '请求超时' : error.message; }
  finally {
    clearTimeout(timeout); stream.busy = false; stream.abort = null; paintStream(name);
    if (!previewClosed) stream.timer = setTimeout(() => pollCamera(name), stream.error ? 250 : 50);
  }
}
for (const name of cameraNames) {
  cameraStreams[name] = {busy:false,hasImage:false,lastNewAt:null,key:null,url:null,error:''};
  window.ar5PreviewEvidence.cameras[name] = {};
  pollCamera(name);
}
setInterval(() => cameraNames.forEach(paintStream), 250);
window.addEventListener('pagehide', () => {
  previewClosed = true;
  for (const stream of Object.values(cameraStreams)) {
    clearTimeout(stream.timer); if (stream.abort) stream.abort.abort();
    if (stream.url) URL.revokeObjectURL(stream.url);
  }
});
window.addEventListener('pageshow', event => {
  if (!event.persisted) return;
  previewClosed = false;
  for (const name of cameraNames) {
    cameraStreams[name].key = null; cameraStreams[name].url = null;
    pollCamera(name);
  }
});
</script></body></html>'''
ACTION_SEMANTICS = ('actuator_position_ctrl is the post-cycle MuJoCo position-actuator '
                    'setpoint that drove the preceding cycle, not a command issued after '
                    'this RGB observation. control_trace_since_previous_frame records '
                    'each intervening 100 Hz cycle; it is neither joint position nor torque.')


@dataclass(frozen=True)
class Snapshot:
    qpos_bytes: bytes
    qvel_bytes: bytes
    ctrl_bytes: bytes
    sim_time_s: float
    host_time_ns: int
    monotonic_ns: int
    cycle_index: int | None
    state: dict[str, Any]
    action: dict[str, Any]
    control_ms: float | None
    generation: int
    control_trace: tuple[dict[str, Any], ...]
    control_trace_overflow: int


class _PreviewHTTPServer(ThreadingMixIn, HTTPServer):
    """Bounded local HTTP: an idle browser preconnect cannot stall all frames."""
    daemon_threads = True
    block_on_close = False

    def __init__(self, *args, **kwargs):
        self._request_slots = BoundedSemaphore(8)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    # Match the existing raw SDK recorder's best-effort fallback. A camera
    # diagnostic value must never terminate physical teleoperation.
    return repr(value)


def _write_chunk(file, tag: bytes, payload: bytes) -> int:
    start = file.tell()
    file.write(tag)
    file.write(struct.pack('<I', len(payload)))
    file.write(payload)
    if len(payload) & 1:
        file.write(b'\0')
    return start


class MjpegAvi:
    """One bounded, indexed RIFF AVI stream; 4 GiB OpenDML is not needed."""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        self.file = path.open('xb')
        self.width, self.height, self.fps = width, height, fps
        self.frames = 0
        self.index: list[tuple[int, int]] = []
        f = self.file
        f.write(b'RIFF\0\0\0\0AVI ')
        hdrl_at = f.tell()
        f.write(b'LIST\0\0\0\0hdrl')
        avih = struct.pack('<14I', 1_000_000 // fps, 0, 0, 0x10, 0, 0, 1,
                           width * height * 3, width, height, 0, 0, 0, 0)
        self.avih_count_at = f.tell() + 8 + 16
        _write_chunk(f, b'avih', avih)
        strl_at = f.tell()
        f.write(b'LIST\0\0\0\0strl')
        strh = struct.pack('<4s4sIHH8I4h', b'vids', b'MJPG', 0, 0, 0,
                           0, 1, fps, 0, 0, width * height * 3, 0, 0,
                           0, 0, width, height)
        self.strh_count_at = f.tell() + 8 + 32
        _write_chunk(f, b'strh', strh)
        strf = struct.pack('<IiiHH4sIiiII', 40, width, height, 1, 24, b'MJPG',
                           width * height * 3, 0, 0, 0, 0)
        _write_chunk(f, b'strf', strf)
        here = f.tell()
        f.seek(strl_at + 4)
        f.write(struct.pack('<I', here - strl_at - 8))
        f.seek(hdrl_at + 4)
        f.write(struct.pack('<I', here - hdrl_at - 8))
        f.seek(here)
        self.movi_at = f.tell()
        f.write(b'LIST\0\0\0\0movi')
        self.movi_type_at = self.movi_at + 8
        self.closed = False

    @property
    def bytes_written(self) -> int:
        return self.file.tell() if not self.closed else self.final_size

    def write(self, jpeg: bytes) -> None:
        if self.closed:
            raise ValueError('AVI writer is closed')
        offset = self.file.tell() - self.movi_type_at
        _write_chunk(self.file, b'00dc', jpeg)
        self.index.append((offset, len(jpeg)))
        self.frames += 1

    def close(self) -> int:
        if self.closed:
            return self.final_size
        f = self.file
        movi_end = f.tell()
        f.seek(self.movi_at + 4)
        f.write(struct.pack('<I', movi_end - self.movi_at - 8))
        f.seek(movi_end)
        f.write(b'idx1')
        f.write(struct.pack('<I', 16 * len(self.index)))
        for offset, size in self.index:
            f.write(struct.pack('<4sIII', b'00dc', 0x10, offset, size))
        end = f.tell()
        f.seek(4)
        f.write(struct.pack('<I', end - 8))
        f.seek(self.avih_count_at)
        f.write(struct.pack('<I', self.frames))
        f.seek(self.strh_count_at)
        f.write(struct.pack('<I', self.frames))
        f.flush()
        f.close()
        self.final_size = end
        self.closed = True
        return end


class CameraCapture:
    def __init__(self, model, output_root: Path, *, metadata: dict | None = None,
                 width: int = 640, height: int = 480, fps: int = 20,
                 preview_port: int = 8765, episode_max_s: float = 300.0,
                 episode_max_bytes: int = 512 * 1024 * 1024,
                 session_max_bytes: int = 1024 * 1024 * 1024,
                 max_episodes: int = 100,
                 on_event: Callable[[str, dict], None] | None = None,
                 on_frame: Callable[[Snapshot, dict[str, bytes]], None] | None = None,
                 raw_log_path: Path | None = None, export_manager=None, web_page=None):
        if (width, height, fps) != (640, 480, 20):
            raise ValueError('This temporary capture profile is fixed at 640x480 20 Hz')
        if episode_max_s <= 0 or not 0 < episode_max_bytes <= session_max_bytes < 4_000_000_000:
            raise ValueError('Invalid bounded capture limits')
        self.model = model
        self.output_root = Path(output_root)
        self.metadata = dict(metadata or {})
        self.width, self.height, self.fps = width, height, fps
        self.preview_port = int(preview_port)
        self.episode_max_s = float(episode_max_s)
        self.episode_max_bytes = int(episode_max_bytes)
        self.session_max_bytes = int(session_max_bytes)
        self.max_episodes = int(max_episodes)
        self.on_event = on_event
        # Optional nonblocking consumer of the same three-camera render.
        # It must not perform network inference in this renderer thread.
        self.on_frame = on_frame
        self.export_manager = export_manager
        self.web_page = web_page
        self.raw_log_path = str(Path(raw_log_path).resolve()) if raw_log_path else None
        self.last_frame_callback_error_ns = 0
        self.pending: Queue[Snapshot] = Queue(maxsize=1)
        self.commands: Queue[str] = Queue(maxsize=4)
        self.pending_toggles = 0
        self.stop_event = Event()
        self.lock = Lock()
        # Reset may relocate a fixed plate in the shared model. Keep that
        # infrequent write separate from renderer reads; control never takes it.
        self.model_read_lock = Lock()
        self.latest_jpeg: dict[str, bytes] = {}
        self.latest_mosaic: bytes | None = None
        self.latest_frame = -1
        self.latest_sim_time_s: float | None = None
        # Preview-only diagnostics. Episode JSONL/video schemas are unchanged.
        self.preview_started_ns: int | None = None
        self.preview_started_epoch_ns: int | None = None
        self.http_listening_ns: int | None = None
        self.renderer_ready_ns: int | None = None
        self.first_camera_frame_ns: dict[str, int] = {}
        self.latest_camera_frame_ns: dict[str, int] = {}
        self.worker: Thread | None = None
        self.http_thread: Thread | None = None
        self.http_server: HTTPServer | None = None
        self.next_due_sim_s: float | None = None
        self.last_offered_sim_s: float | None = None
        self.generation = 0
        self.queued = 0
        self.queue_drops = 0
        self.not_due_cycles = 0
        self.missed_due_frames = 0
        self.rendered = 0
        self.recorded = 0
        self.render_ms_sum = 0.0
        self.render_ms_max = 0.0
        self.last_error: str | None = None
        self.recording_path: Path | None = None
        self.last_episode_path: Path | None = None
        self.episode_count = 0
        self.session_bytes = 0
        self.recording_stop_reason: str | None = None
        # These are changed by the recorder worker, not by V-key requests.
        self.recording_phase = 'idle'
        self.episode_frames_written = 0
        self.episode_started_ns: int | None = None
        self.episode_elapsed_at_stop_s = 0.0
        self.worker_heartbeat_ns: int | None = None
        # Review labels live beside episodes, never inside recorded data files.
        self.review_index_path = self.output_root / 'episode_reviews.json'
        self.review_lock = Lock()
        self.review_labels: dict[str, dict[str, Any]] = {}
        self.available_episodes: list[str] = []
        self.review_error: str | None = None
        self.review_load_failed = False
        self._load_review_index()
        self._load_history()
        self._episode: dict | None = None
        self._trace_since_frame: list[dict[str, Any]] = []
        self._trace_overflow = 0
        self.bottle_placement = None
        self.plate_placement = None
        self.bottle_position_request = {'pending': False, 'message': ''}
        self._bottle_position_to_take = None

    def _emit(self, label: str, value: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(label, value)
            except Exception:
                pass

    def _load_review_index(self) -> None:
        """Read only the small label index; malformed existing data is preserved."""
        try:
            if not self.review_index_path.exists():
                return
            if self.review_index_path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError('review index exceeds 4 MiB')
            document = json.loads(self.review_index_path.read_text(encoding='utf-8'))
            labels = document.get('labels') if isinstance(document, dict) else None
            if document.get('schema') != 1 or not isinstance(labels, dict):
                raise ValueError('invalid review index schema')
            for name, entry in labels.items():
                if (not isinstance(name, str) or Path(name).name != name or
                        not name.startswith('ar5_rgb_') or not isinstance(entry, dict) or
                        entry.get('result') not in REVIEW_RESULTS or
                        not isinstance(entry.get('marked'), bool)):
                    raise ValueError('invalid review index entry')
            self.review_labels = labels
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self.review_error = f'review index unreadable: {type(exc).__name__}: {exc}'
            self.review_load_failed = True

    def _load_history(self) -> None:
        """Only inspect small summaries in this capture root, never video/log data."""
        if not self.output_root.is_dir():
            return
        try:
            names = []
            for folder in self.output_root.iterdir():
                if (not folder.name.startswith('ar5_rgb_') or folder.is_symlink() or
                        not folder.is_dir()):
                    continue
                summary_path = folder / 'summary.json'
                if (not summary_path.is_file() or summary_path.is_symlink() or
                        summary_path.stat().st_size > 65536):
                    continue
                try:
                    summary = json.loads(summary_path.read_text(encoding='utf-8'))
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
                if isinstance(summary, dict) and summary.get('episode') == folder.name:
                    names.append(folder.name)
                if len(names) > 10000:
                    raise ValueError('capture root has more than 10000 finalized episodes')
            self.available_episodes = sorted(names)
        except (OSError, ValueError) as exc:
            self.review_error = f'episode history unavailable: {type(exc).__name__}: {exc}'

    def _write_review_index(self, labels: dict[str, dict[str, Any]]) -> None:
        """Atomically replace only the separate label file."""
        self.output_root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({'schema': 1, 'labels': labels}, ensure_ascii=False,
                             indent=2).encode('utf-8') + b'\n'
        temp = self.output_root / f'.episode_reviews.{os.getpid()}.{time.monotonic_ns()}.tmp'
        try:
            with temp.open('xb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.review_index_path)
        finally:
            temp.unlink(missing_ok=True)

    def _register_review_episode(self, episode_name: str) -> None:
        """A completed episode starts as pending; review I/O cannot stop teleop."""
        with self.review_lock:
            if episode_name not in self.available_episodes:
                self.available_episodes.append(episode_name)
            if self.review_load_failed or episode_name in self.review_labels:
                return
            labels = dict(self.review_labels)
            labels[episode_name] = {'result': 'pending', 'marked': False,
                                    'updated_at_utc': None}
            try:
                self._write_review_index(labels)
            except (OSError, ValueError, TypeError) as exc:
                self.review_error = f'review save failed: {type(exc).__name__}: {exc}'
            else:
                self.review_labels = labels
                self.review_error = None

    def set_episode_review(self, episode_name: str, result: str) -> dict[str, Any]:
        """Mark only an episode finalized by this recorder session."""
        if (not isinstance(episode_name, str) or Path(episode_name).name != episode_name or
                not episode_name.startswith('ar5_rgb_') or result not in REVIEW_RESULTS):
            raise ValueError('invalid episode or result')
        with self.review_lock:
            if episode_name not in self.available_episodes:
                raise ValueError('episode is not a finalized recording in this capture root')
            if self.review_load_failed:
                raise RuntimeError(self.review_error or 'review index unavailable')
            entry = {'result': result, 'marked': True,
                     'updated_at_utc': datetime.now(timezone.utc).isoformat()}
            labels = dict(self.review_labels)
            labels[episode_name] = entry
            try:
                self._write_review_index(labels)
            except (OSError, ValueError, TypeError) as exc:
                self.review_error = f'review save failed: {type(exc).__name__}: {exc}'
                raise RuntimeError(self.review_error) from exc
            self.review_labels = labels
            self.review_error = None
            return {'episode': episode_name, **entry}

    def request_success_export(self, episode_name: str) -> dict:
        if self.export_manager is None:
            raise RuntimeError('export is not configured for this preview')
        with self.review_lock:
            label = self.review_labels.get(episode_name)
            if (episode_name not in self.available_episodes or label is None or
                    label.get('result') != 'success' or label.get('marked') is not True):
                raise ValueError('only explicitly marked successful episodes can be exported')
        return self.export_manager.submit(episode_name)

    def reset_allowed(self) -> bool:
        """Reject reset until a V request has actually finished saving."""
        with self.lock:
            return (self.recording_phase in ('idle', 'stopped') or
                    self.recording_phase == 'error' and self.recording_path is None) and (
                    self.pending_toggles == 0)

    def bind_bottle_placement(self, value: dict, plate: dict | None = None) -> None:
        with self.lock:
            self.bottle_placement = deepcopy(value)
            self.metadata['bottle_placement'] = deepcopy(value)
            if plate is not None:
                self.plate_placement = deepcopy(plate)
                self.metadata['plate_placement'] = deepcopy(plate)

    def request_bottle_position(self, x_cm, y_cm) -> dict:
        return self._request_positions(x_cm,y_cm)

    def request_scene_positions(self, bottle: dict, plate: dict) -> dict:
        if (not isinstance(bottle,dict) or not isinstance(plate,dict) or
                set(bottle) != {'x_cm','y_cm'} or set(plate) != {'x_cm','y_cm'}):
            raise ValueError('expected bottle and plate x_cm/y_cm')
        from .bottle_placement import BottlePlacement
        BottlePlacement.parse_offset(plate['x_cm'],plate['y_cm'])
        return self._request_positions(bottle['x_cm'],bottle['y_cm'],
                                       plate['x_cm'],plate['y_cm'])

    def _request_positions(self,x_cm,y_cm,plate_x_cm=None,plate_y_cm=None) -> dict:
        if self.web_page is not None:
            self.web_page.require_placement_allowed()
        from .bottle_placement import BottlePlacement
        offset = BottlePlacement.parse_offset(x_cm, y_cm)
        if plate_x_cm is not None or plate_y_cm is not None:
            offset += BottlePlacement.parse_offset(plate_x_cm,plate_y_cm)
        with self.lock:
            if self.bottle_placement is None:
                raise ValueError('当前入口未启用 B 场景位置调节')
            if self.recording_phase not in ('idle', 'stopped') or self.pending_toggles:
                raise ValueError('请先停止录制并等待保存完成')
            if self.bottle_position_request['pending']:
                raise ValueError('已有位置请求正在处理')
            self._bottle_position_to_take = offset
            self.bottle_position_request = {'pending': True, 'offset_cm': list(offset),
                                            'message': '正在校验并复位'}
            return deepcopy(self.bottle_position_request)

    def take_bottle_position_request(self):
        """Only the 100 Hz physics owner consumes this one-slot web request."""
        with self.lock:
            value = self._bottle_position_to_take
            self._bottle_position_to_take = None
            return value

    def finish_bottle_position_request(self, success: bool, message: str) -> None:
        with self.lock:
            self.bottle_position_request.update(pending=False, success=bool(success),
                                                message=str(message))

    def bind_raw_log(self, path: Path) -> None:
        """Bind the next camera episode to its independent 100 Hz log."""
        with self.lock:
            ready = (self.recording_phase in ('idle', 'stopped') or
                     self.recording_phase == 'error' and self.recording_path is None)
            if not ready or self.pending_toggles:
                raise RuntimeError('cannot change raw log while camera recording changes')
            self.raw_log_path = str(Path(path).resolve())

    def start(self) -> None:
        if self.worker is not None:
            raise RuntimeError('CameraCapture already started')
        self.preview_started_ns = time.monotonic_ns()
        self.preview_started_epoch_ns = time.time_ns()
        self.worker = Thread(target=self._work, name='ar5-camera-render', daemon=True)
        self.worker.start()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                # Also bound GET/header waits, including browser preconnects.
                self.request.settimeout(2.0)
                super().setup()

            def _send_json(self, code: int, value: dict) -> None:
                content = json.dumps(value, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(content)))
                self.end_headers()
                try:
                    self.wfile.write(content)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                path = self.path.split('?', 1)[0]
                frame_headers = None
                if owner.web_page is not None and owner.web_page.handle_get(self,path):
                    return
                if path == '/':
                    content = PREVIEW_HTML.encode('utf-8')
                    kind = 'text/html; charset=utf-8'
                elif path == '/status.json':
                    content = json.dumps(owner.status(include_exports=True),
                                         ensure_ascii=False).encode('utf-8')
                    kind = 'application/json; charset=utf-8'
                elif path in ('/mosaic.jpg', '/preview.jpg'):
                    with owner.lock:
                        content = owner.latest_mosaic
                        frame_headers = (owner.generation, owner.latest_frame,
                                         owner.latest_sim_time_s)
                    if content is None:
                        self.send_error(503, 'camera image not ready')
                        return
                    kind = 'image/jpeg'
                elif path.startswith('/') and path.endswith('.jpg') and path[1:-4] in CAMERAS:
                    name = path[1:-4]
                    with owner.lock:
                        content = owner.latest_jpeg.get(name)
                        frame_headers = (owner.generation, owner.latest_frame,
                                         owner.latest_sim_time_s)
                    if content is None:
                        self.send_error(503, 'camera image not ready')
                        return
                    kind = 'image/jpeg'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(content)))
                if frame_headers is not None:
                    generation, frame, sim_time = frame_headers
                    self.send_header('X-AR5-Generation', str(generation))
                    self.send_header('X-AR5-Frame', str(frame))
                    self.send_header('X-AR5-Sim-Time', str(sim_time))
                self.end_headers()
                try:
                    self.wfile.write(content)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):
                self.connection.settimeout(2.0)
                route = self.path.split('?', 1)[0]
                if route not in ('/review', '/export', '/bottle-position', '/scene-positions', '/model-start'):
                    self.send_error(404)
                    return
                origin = self.headers.get('Origin')
                allowed = (f'http://127.0.0.1:{owner.preview_port}',
                           f'http://localhost:{owner.preview_port}')
                if origin is not None and origin not in allowed:
                    self._send_json(403, {'error': 'review request origin rejected'})
                    return
                if self.headers.get('Content-Type', '').split(';', 1)[0].strip() != 'application/json':
                    self._send_json(415, {'error': 'expected application/json'})
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                except ValueError:
                    length = 0
                if not 0 < length <= 1024:
                    self._send_json(413, {'error': 'invalid review request size'})
                    return
                try:
                    value = json.loads(self.rfile.read(length))
                    if not isinstance(value, dict):
                        raise ValueError('expected JSON object')
                    if route == '/model-start':
                        if owner.web_page is None or set(value)-{'enabled_arms'}:
                            raise ValueError('model-start accepts optional enabled_arms only')
                        entry = owner.web_page.request_start(value.get('enabled_arms'))
                    elif route == '/review':
                        if set(value) != {'episode', 'result'}:
                            raise ValueError('expected episode and result')
                        entry = owner.set_episode_review(value['episode'], value['result'])
                    elif route == '/export':
                        if set(value) != {'episode'}:
                            raise ValueError('expected episode')
                        entry = owner.request_success_export(value['episode'])
                    elif route == '/bottle-position':
                        if set(value) != {'x_cm', 'y_cm'}:
                            raise ValueError('expected x_cm and y_cm')
                        entry = owner.request_bottle_position(value['x_cm'], value['y_cm'])
                    else:
                        if set(value) != {'bottle','plate'}:
                            raise ValueError('expected bottle and plate')
                        entry = owner.request_scene_positions(value['bottle'],value['plate'])
                except (ValueError, TypeError, OSError) as exc:
                    self._send_json(400, {'error': str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(500, {'error': str(exc)})
                    return
                self._send_json(200, entry)

            def log_message(self, *_args):
                return

        try:
            self.http_server = _PreviewHTTPServer(('127.0.0.1', self.preview_port), Handler)
            self.http_listening_ns = time.monotonic_ns()
            self.http_thread = Thread(target=self.http_server.serve_forever,
                                      kwargs={'poll_interval': 0.25},
                                      name='ar5-camera-http', daemon=True)
            self.http_thread.start()
            self._emit('AR5_CAMERA_PREVIEW', {
                'url': f'http://127.0.0.1:{self.preview_port}/',
                'monotonic_ns': self.http_listening_ns,
                'startup_elapsed_s': (self.http_listening_ns - self.preview_started_ns) / 1e9})
        except OSError as exc:
            self.last_error = f'preview unavailable: {type(exc).__name__}: {exc}'
            self._emit('AR5_CAMERA_PREVIEW_ERROR', {'reason': self.last_error})

    def configure_episode(self, output_root: Path, metadata: dict) -> None:
        """Rebind a stopped shared renderer to a new independent model run."""
        if not self.reset_allowed():
            raise RuntimeError('wait for the preceding episode to finish saving')
        with self.lock:
            self.output_root = Path(output_root)
            self.metadata = deepcopy(metadata)
            self.review_index_path = self.output_root/'episode_reviews.json'
            self.last_episode_path = None
            self.episode_frames_written = 0
            self.recording_stop_reason = None
            self.recording_phase = 'idle'
        with self.review_lock:
            self.available_episodes = []
            self.review_labels = {}
        # Flush preview snapshots without resetting physics: recording frame 0
        # and inference must begin from the same newly rendered actual state.
        self.on_sim_reset()

    def stop_recording(self, timeout_s: float = 15.) -> bool:
        """Finalize this episode while retaining the live preview renderer."""
        if self.status()['recording_phase']=='recording' and not self.toggle_recording():
            return False
        deadline = time.monotonic()+timeout_s
        while time.monotonic()<deadline:
            state = self.status()
            if not state['record_transition_pending'] and state['recording_path'] is None:
                return state['recording_phase'] in ('idle','stopped')
            time.sleep(.01)
        return False

    def offer(self, data, *, state: dict | Callable[[], dict] | None = None,
              action: dict | Callable[[], dict] | None = None,
              cycle_index: int | None = None, control_ms: float | None = None,
              control_started_ns: int | None = None,
              sim_time_before_s: float | None = None,
              fault_active: bool = False) -> bool:
        """Nonblocking handoff. Call under the main viewer lock after physics."""
        if self.worker is None or self.stop_event.is_set():
            return False
        sim_time_s = float(data.time)
        if not math.isfinite(sim_time_s):
            return False
        with self.lock:
            rolled_back = (self.last_offered_sim_s is not None and
                           sim_time_s < self.last_offered_sim_s - 1e-9)
        if rolled_back:
            self.on_sim_reset()
        if cycle_index is not None and sim_time_before_s is not None:
            self._trace_since_frame.append({
                'cycle_index': int(cycle_index),
                'sim_time_before_s': float(sim_time_before_s),
                'sim_time_after_s': sim_time_s,
                'actuator_position_ctrl': np.asarray(data.ctrl, dtype=np.float64).tolist(),
                'fault_active': bool(fault_active),
            })
            if len(self._trace_since_frame) > 32:
                self._trace_since_frame.pop(0)
                self._trace_overflow += 1
        period = 1.0 / self.fps
        with self.lock:
            self.last_offered_sim_s = sim_time_s
            if self.next_due_sim_s is not None and sim_time_s + 1e-9 < self.next_due_sim_s:
                self.not_due_cycles += 1
                return False
            if self.next_due_sim_s is not None:
                missed = max(0, int((sim_time_s - self.next_due_sim_s) / period))
                self.missed_due_frames += missed
            self.next_due_sim_s = sim_time_s + period
            generation = self.generation
        # With a single producer, a full slot cannot become available until
        # the worker removes its current item. Skip all state callbacks when
        # rendering is already behind instead of consuming control time.
        if self.pending.full():
            with self.lock:
                self.queue_drops += 1
            return False
        qpos = np.asarray(data.qpos, dtype=np.float64).tobytes()
        qvel = np.asarray(data.qvel, dtype=np.float64).tobytes()
        ctrl = np.asarray(data.ctrl, dtype=np.float64).tobytes()
        state_value = state() if callable(state) else state
        action_value = action() if callable(action) else action
        effective_control_ms = ((time.monotonic_ns() - control_started_ns) * 1e-6
                                if control_started_ns is not None else control_ms)
        snapshot = Snapshot(qpos, qvel, ctrl, sim_time_s, time.time_ns(),
                            time.monotonic_ns(), cycle_index,
                            deepcopy(state_value or {}), deepcopy(action_value or {}),
                            effective_control_ms, generation,
                            tuple(self._trace_since_frame), self._trace_overflow)
        try:
            self.pending.put_nowait(snapshot)
        except Full:
            with self.lock:
                self.queue_drops += 1
            return False
        with self.lock:
            self.queued += 1
        self._trace_since_frame.clear()
        self._trace_overflow = 0
        return True

    def toggle_recording(self) -> bool:
        """Queue a V-key toggle; recording starts or stops in the worker."""
        if self.worker is None or self.stop_event.is_set():
            return False
        with self.lock:
            if self.bottle_position_request['pending']:
                return False
            try:
                self.commands.put_nowait('toggle')
            except Full:
                return False
            self.pending_toggles += 1
            return True

    def on_sim_reset(self) -> None:
        """Discard pending pre-reset state and keep episodes time-monotonic."""
        self._trace_since_frame.clear()
        self._trace_overflow = 0
        with self.lock:
            self.generation += 1
            self.next_due_sim_s = None
            self.last_offered_sim_s = None
            self.latest_jpeg = {}
            self.latest_mosaic = None
            self.latest_frame = -1
            self.latest_sim_time_s = None
            self.latest_camera_frame_ns = {}
        try:
            self.pending.get_nowait()
            with self.lock:
                self.queue_drops += 1
        except Empty:
            pass
        try:
            self.commands.put_nowait('reset')
        except Full:
            self._emit('AR5_CAMERA_RESET_ERROR', {'reason':'camera command queue full'})

    def status(self, *, include_exports: bool = False) -> dict:
        with self.lock:
            count = self.rendered
            now_ns = time.monotonic_ns()
            elapsed_s = (max(0.0, (now_ns - self.episode_started_ns) / 1e9)
                         if self.recording_phase == 'recording' and
                         self.episode_started_ns is not None else
                         self.episode_elapsed_at_stop_s)
            state = {
                'camera_names': list(CAMERAS), 'preview_url':
                    f'http://127.0.0.1:{self.preview_port}/' if self.http_server else None,
                'recording_path': str(self.recording_path) if self.recording_path else None,
                'last_episode_path': str(self.last_episode_path) if self.last_episode_path else None,
                'recording_stop_reason': self.recording_stop_reason,
                'recording_phase': self.recording_phase,
                'record_transition_pending': self.pending_toggles > 0,
                'episode_name': self.recording_path.name if self.recording_path else None,
                'last_episode_name': self.last_episode_path.name if self.last_episode_path else None,
                'episode_frames_written': self.episode_frames_written,
                'episode_elapsed_s': elapsed_s,
                'worker_alive': self.worker is not None and self.worker.is_alive(),
                'worker_heartbeat_age_s':
                    (max(0.0, (now_ns - self.worker_heartbeat_ns) / 1e9)
                     if self.worker_heartbeat_ns is not None else None),
                'queued': self.queued, 'queue_drops': self.queue_drops,
                'not_due_cycles': self.not_due_cycles,
                'missed_due_frames': self.missed_due_frames,
                'rendered': count,
                'recorded': self.recorded,
                'render_ms_mean': self.render_ms_sum / count if count else None,
                'render_ms_max': self.render_ms_max,
                'latest_frame': self.latest_frame,
                'latest_sim_time_s': self.latest_sim_time_s,
                'preview_startup': {
                    'started_monotonic_ns': self.preview_started_ns,
                    'started_epoch_ns': self.preview_started_epoch_ns,
                    'http_listening_monotonic_ns': self.http_listening_ns,
                    'renderer_ready_monotonic_ns': self.renderer_ready_ns,
                    'first_camera_frame_monotonic_ns': dict(self.first_camera_frame_ns),
                },
                'preview_cameras': {name: {
                    'available': name in self.latest_jpeg,
                    'generation': self.generation,
                    'frame': self.latest_frame,
                    'sim_time_s': self.latest_sim_time_s,
                    'published_monotonic_ns': self.latest_camera_frame_ns.get(name),
                    'age_s': (max(0., (now_ns-self.latest_camera_frame_ns[name])/1e9)
                              if name in self.latest_camera_frame_ns else None),
                    'renderer_ready': self.renderer_ready_ns is not None,
                } for name in CAMERAS},
                'last_error': self.last_error,
                'bottle_placement': deepcopy(self.bottle_placement),
                'plate_placement': deepcopy(self.plate_placement),
                'bottle_position_request': deepcopy(self.bottle_position_request),
            }
        with self.review_lock:
            state['episode_reviews'] = [
                {'episode': name, **self.review_labels.get(name, {
                    'result': 'pending', 'marked': False, 'updated_at_utc': None})}
                for name in self.available_episodes]
            state['review_error'] = self.review_error
            state['review_index_path'] = str(self.review_index_path)
        if include_exports and self.export_manager is not None:
            for entry in state['episode_reviews']:
                try:
                    entry['export'] = self.export_manager.status(entry['episode'])
                except Exception as exc:
                    entry['export'] = {'state': 'error',
                                       'error': type(exc).__name__ + ': ' + str(exc)}
        return state

    def close(self, timeout_s: float = 15.0) -> bool:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout_s)
        worker_done = self.worker is None or not self.worker.is_alive()
        if self.http_server is not None:
            self.http_server.shutdown()
            self.http_server.server_close()
            if self.http_thread is not None:
                self.http_thread.join(2.0)
        return worker_done

    def _episode_bytes(self) -> int:
        episode = self._episode
        if episode is None:
            return 0
        # Include pending idx1 entries and a small row/summary reserve, so
        # finalizing AVI headers cannot silently exceed the episode budget.
        return (sum(writer.bytes_written + 8 + 16 * writer.frames
                    for writer in episode['videos'].values()) +
                episode['jsonl'].tell() + 65536)

    def _start_episode(self) -> None:
        if self.episode_count >= self.max_episodes or self.session_bytes >= self.session_max_bytes:
            with self.lock:
                self.recording_stop_reason = 'session_limit'
                self.recording_phase = 'stopped'
            self._emit('AR5_CAMERA_RECORD_LIMIT', {'reason': self.recording_stop_reason})
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        folder = self.output_root / f'ar5_rgb_{stamp}_{os.getpid()}_{self.episode_count:02d}'
        folder.mkdir(parents=True, exist_ok=False)
        videos = {}
        frames = None
        try:
            for name in CAMERAS:
                videos[name] = MjpegAvi(folder / f'{name}.avi', self.width, self.height, self.fps)
            frames = (folder / 'frames.jsonl').open('x', encoding='utf-8', buffering=1)
            meta = {
                'schema': 1, 'episode': folder.name, 'task_description':
                    self.metadata.get('task_description', DEFAULT_TASK_DESCRIPTION),
                'camera_names': list(CAMERAS), 'video_files':
                    {name: f'{name}.avi' for name in CAMERAS},
                'rgb_format': '640x480 RGB encoded as MJPEG AVI',
                'nominal_fps': self.fps, 'action_semantics': ACTION_SEMANTICS,
                'time_semantics': ('host_time_ns is Unix epoch; monotonic_ns is local host '
                                   'clock; sim_time_s is MuJoCo time after a control cycle'),
                'capture_bounds': {'episode_max_s': self.episode_max_s,
                                   'episode_max_bytes': self.episode_max_bytes,
                                   'session_max_bytes': self.session_max_bytes,
                                   'max_episodes': self.max_episodes},
                **deepcopy(self.metadata),
            }
            with self.lock:
                if self.raw_log_path is not None:
                    meta['source_raw_100hz_base_path'] = self.raw_log_path
            (folder / 'metadata.json').write_text(json.dumps(
                meta, ensure_ascii=False, indent=2, default=_json_default) + '\n', encoding='utf-8')
            self._episode = {'folder': folder, 'videos': videos, 'jsonl': frames,
                             'metadata': meta,
                             'generation': self.generation,
                             'first_monotonic_ns': None, 'last_monotonic_ns': None,
                             'first_sim_time_s': None, 'last_sim_time_s': None,
                             'frames': 0, 'render_ms_sum': 0.0,
                             'render_ms_max': 0.0, 'control_ms_max': 0.0,
                             'queue_drops_at_start': self.queue_drops,
                             'missed_due_at_start': self.missed_due_frames}
            self.episode_count += 1
            with self.lock:
                self.recording_path = folder
                self.recording_stop_reason = None
                self.recording_phase = 'recording'
                self.episode_frames_written = 0
                self.episode_started_ns = time.monotonic_ns()
                self.episode_elapsed_at_stop_s = 0.0
            self._emit('AR5_CAMERA_RECORD_START', {'path': str(folder)})
        except Exception:
            if frames is not None:
                frames.close()
            for writer in videos.values():
                writer.close()
            raise

    def _end_episode(self, reason: str) -> None:
        episode = self._episode
        if episode is None:
            return
        with self.lock:
            if self.recording_phase != 'error':
                self.recording_phase = 'saving'
            if self.episode_started_ns is not None:
                self.episode_elapsed_at_stop_s = max(
                    0.0, (time.monotonic_ns() - self.episode_started_ns) / 1e9)
        size_before = self._episode_bytes()
        for writer in episode['videos'].values():
            writer.close()
        episode['jsonl'].close()
        size = sum(p.stat().st_size for p in episode['folder'].iterdir() if p.is_file())
        self.session_bytes += size
        count = episode['frames']
        first, last = episode['first_monotonic_ns'], episode['last_monotonic_ns']
        duration = (last - first) / 1e9 if count >= 2 else 0.0
        sim_first, sim_last = episode['first_sim_time_s'], episode['last_sim_time_s']
        sim_duration = sim_last - sim_first if count >= 2 else 0.0
        summary = {'episode': episode['folder'].name, 'stop_reason': reason,
                   'frames_per_camera': count, 'camera_names': list(CAMERAS),
                   'nominal_fps': self.fps,
                   'measured_wall_fps': (count - 1) / duration if duration > 0 else 0.0,
                   'measured_sim_fps': (count - 1) / sim_duration if sim_duration > 0 else 0.0,
                   'wall_duration_s': duration, 'sim_duration_s': sim_duration,
                   'queue_drops_during_episode': self.queue_drops - episode['queue_drops_at_start'],
                   'missed_due_frames_during_episode':
                       self.missed_due_frames - episode['missed_due_at_start'],
                   'render_ms_mean': episode['render_ms_sum'] / count if count else None,
                   'render_ms_max': episode['render_ms_max'],
                   'control_ms_max_at_frames': episode['control_ms_max'],
                   'bytes_total': size, 'bytes_before_avi_index_and_summary': size_before}
        (episode['folder'] / 'summary.json').write_text(json.dumps(
            summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        self._register_review_episode(episode['folder'].name)
        self._episode = None
        with self.lock:
            self.recording_path = None
            self.last_episode_path = episode['folder']
            self.recording_stop_reason = reason
            if self.recording_phase != 'error':
                self.recording_phase = 'stopped'
        self._emit('AR5_CAMERA_RECORD_END', {'path': str(episode['folder']), **summary})

    def _work(self) -> None:
        renderer = None
        try:
            with self.lock:
                self.worker_heartbeat_ns = time.monotonic_ns()
            from PIL import Image
            import mujoco

            render_data = mujoco.MjData(self.model)
            renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            with self.lock:
                self.renderer_ready_ns = time.monotonic_ns()
            self._emit('AR5_CAMERA_RENDERER_READY', {
                'monotonic_ns': self.renderer_ready_ns,
                'startup_elapsed_s': (self.renderer_ready_ns-self.preview_started_ns)/1e9})
            camera_option = mujoco.MjvOption()
            # The operator viewer shows the camera housings (group 2). RGB
            # views hide those housings so a lens inside its own visual shell
            # is not occluded; collision proxies (group 0) stay hidden too.
            camera_option.geomgroup[0] = 0
            camera_option.geomgroup[1] = 1
            camera_option.geomgroup[2] = 0
            while (not self.stop_event.is_set() or
                   not self.pending.empty() or not self.commands.empty()):
                with self.lock:
                    self.worker_heartbeat_ns = time.monotonic_ns()
                try:
                    while True:
                        command = self.commands.get_nowait()
                        if command == 'reset':
                            if self._episode is not None:
                                self._end_episode('simulation_reset')
                        elif command == 'toggle':
                            try:
                                if self._episode is None:
                                    self._start_episode()
                                else:
                                    self._end_episode('user_stop')
                            finally:
                                with self.lock:
                                    self.pending_toggles -= 1
                except Empty:
                    pass
                try:
                    shot = self.pending.get(timeout=0.05)
                except Empty:
                    continue
                start_ns = time.monotonic_ns()
                with self.model_read_lock:
                    render_data.qpos[:] = np.frombuffer(shot.qpos_bytes, dtype=np.float64)
                    render_data.qvel[:] = np.frombuffer(shot.qvel_bytes, dtype=np.float64)
                    render_data.ctrl[:] = np.frombuffer(shot.ctrl_bytes, dtype=np.float64)
                    render_data.time = shot.sim_time_s
                    mujoco.mj_forward(self.model, render_data)
                    images = {}
                    tiles = []
                    for camera in CAMERAS:
                        renderer.update_scene(render_data, camera=camera,
                                              scene_option=camera_option)
                        rgb = renderer.render()
                        output = BytesIO()
                        tile = Image.fromarray(np.asarray(rgb), mode='RGB')
                        tiles.append(tile)
                        tile.save(
                            output, format='JPEG', quality=80, optimize=False)
                        images[camera] = output.getvalue()
                    mosaic = Image.new('RGB', (self.width * len(CAMERAS), self.height))
                    for index, tile in enumerate(tiles):
                        mosaic.paste(tile, (index * self.width, 0))
                    output = BytesIO()
                    mosaic.save(output, format='JPEG', quality=75, optimize=False)
                    mosaic_jpeg = output.getvalue()
                render_ms = (time.monotonic_ns() - start_ns) / 1e6
                first_camera_frame = False
                with self.lock:
                    if shot.generation != self.generation:
                        continue
                    self.latest_jpeg = images
                    self.latest_mosaic = mosaic_jpeg
                    published_ns = time.monotonic_ns()
                    self.latest_camera_frame_ns = {name: published_ns for name in images}
                    first_camera_frame = not self.first_camera_frame_ns
                    if first_camera_frame:
                        self.first_camera_frame_ns = dict(self.latest_camera_frame_ns)
                    self.latest_frame += 1
                    self.latest_sim_time_s = shot.sim_time_s
                    self.rendered += 1
                    self.render_ms_sum += render_ms
                    self.render_ms_max = max(self.render_ms_max, render_ms)
                if first_camera_frame:
                    self._emit('AR5_CAMERA_FIRST_FRAME', {
                        'camera_names': list(CAMERAS),
                        'monotonic_ns': published_ns, 'sim_time_s': shot.sim_time_s,
                        'startup_elapsed_s': (published_ns-self.preview_started_ns)/1e9})
                if self.on_frame is not None:
                    try:
                        self.on_frame(shot, images)
                    except Exception as exc:
                        now_ns = time.monotonic_ns()
                        if now_ns - self.last_frame_callback_error_ns >= 1_000_000_000:
                            self._emit('AR5_CAMERA_FRAME_CALLBACK_ERROR',
                                       {'reason': type(exc).__name__ + ': ' + str(exc)})
                            self.last_frame_callback_error_ns = now_ns
                episode = self._episode
                if episode is not None and shot.generation != episode['generation']:
                    self._end_episode('simulation_reset')
                    episode = None
                if episode is None:
                    continue
                if episode['first_monotonic_ns'] is None:
                    episode['first_monotonic_ns'] = shot.monotonic_ns
                    episode['first_sim_time_s'] = shot.sim_time_s
                if (shot.monotonic_ns - episode['first_monotonic_ns']) / 1e9 >= self.episode_max_s:
                    self._end_episode('episode_duration_limit')
                    continue
                predicted_bytes = self._episode_bytes() + sum(len(image) + 24 for image in images.values())
                if (predicted_bytes >= self.episode_max_bytes or
                        self.session_bytes + predicted_bytes >= self.session_max_bytes):
                    self._end_episode('byte_limit')
                    continue
                index = episode['frames']
                if index == 0 and 'bottle_placement' in episode['metadata']:
                    qpos = np.frombuffer(shot.qpos_bytes, dtype=np.float64)
                    address = int(self.model.joint('bottle_free').qposadr[0])
                    placement = episode['metadata']['bottle_placement']
                    placement['first_frame_actual_pose_xyz_wxyz'] = qpos[address:address + 7].tolist()
                    placement['first_frame_sim_time_s'] = shot.sim_time_s
                    placement['first_frame_cycle_index'] = shot.cycle_index
                    if 'plate_placement' in episode['metadata']:
                        plate_id = self.model.body('receiving_plate').id
                        plate = episode['metadata']['plate_placement']
                        plate['first_frame_actual_pose_xyz_wxyz'] = [
                            *render_data.xpos[plate_id],*render_data.xquat[plate_id]]
                        plate['first_frame_sim_time_s'] = shot.sim_time_s
                        plate['first_frame_cycle_index'] = shot.cycle_index
                    (episode['folder'] / 'metadata.json').write_text(json.dumps(
                        episode['metadata'], ensure_ascii=False, indent=2,
                        default=_json_default) + '\n', encoding='utf-8')
                for camera in CAMERAS:
                    episode['videos'][camera].write(images[camera])
                row = {'type': 'frame', 'episode': episode['folder'].name,
                       'task_description': self.metadata.get(
                           'task_description', DEFAULT_TASK_DESCRIPTION),
                       'frame': index, 'camera_names': list(CAMERAS),
                       'video_frame': {name: index for name in CAMERAS},
                       'sim_time_s': shot.sim_time_s,
                       'host_time_ns': shot.host_time_ns,
                       'monotonic_ns': shot.monotonic_ns,
                       'cycle_index': shot.cycle_index,
                       'actual_state': {'qpos_full_mixed':
                           np.frombuffer(shot.qpos_bytes, dtype=np.float64).tolist(),
                           'qvel_full_mixed':
                           np.frombuffer(shot.qvel_bytes, dtype=np.float64).tolist(),
                           **shot.state},
                       'action': {'actuator_position_ctrl':
                           np.frombuffer(shot.ctrl_bytes, dtype=np.float64).tolist(),
                           'control_trace_since_previous_frame': list(shot.control_trace),
                           'control_trace_overflow': shot.control_trace_overflow,
                           **shot.action},
                       'control_ms': shot.control_ms,
                       'render_ms': render_ms}
                if 'plate_placement' in episode['metadata']:
                    plate_id = self.model.body('receiving_plate').id
                    row['actual_state']['plate_pose_xyz_wxyz'] = [
                        *render_data.xpos[plate_id],*render_data.xquat[plate_id]]
                episode['jsonl'].write(json.dumps(row, ensure_ascii=False,
                                                  allow_nan=True,
                                                  default=_json_default) + '\n')
                episode['frames'] += 1
                episode['last_monotonic_ns'] = shot.monotonic_ns
                episode['last_sim_time_s'] = shot.sim_time_s
                episode['render_ms_sum'] += render_ms
                episode['render_ms_max'] = max(episode['render_ms_max'], render_ms)
                episode['control_ms_max'] = max(episode['control_ms_max'], shot.control_ms or 0.0)
                with self.lock:
                    self.recorded += 1
                    self.episode_frames_written = episode['frames']
        except Exception as exc:
            with self.lock:
                self.last_error = f'{type(exc).__name__}: {exc}'
                self.recording_phase = 'error'
                self.pending_toggles = 0
            self.stop_event.set()
            self._emit('AR5_CAMERA_ERROR', {'reason': self.last_error})
        finally:
            if self._episode is not None:
                try:
                    self._end_episode('worker_error' if self.last_error else 'program_exit')
                except Exception as exc:
                    with self.lock:
                        self.last_error = f'episode close: {type(exc).__name__}: {exc}'
                        self.recording_phase = 'error'
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
