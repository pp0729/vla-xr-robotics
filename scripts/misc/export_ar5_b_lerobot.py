#!/usr/bin/env python3
"""Convert one bounded B camera episode to GR00T N1.5 LeRobot v2 layout.

``--check-only`` uses only the standard library and never writes. Conversion
requires an existing PyArrow installation and GStreamer with x264enc; this
script does not install packages. All three source videos are transcoded
serially. JSONL is read line by line and only small derived vectors are kept
in memory (at most 6100 source frames). No simulator or SDK is imported.

The source recorder writes state and ctrl after each physics cycle. New
episodes also retain the intervening 100 Hz control trace, so observation i
is paired with the FIRST following control cycle, not the ctrl at the next
20 Hz camera frame. Old episodes lack that trace and are explicitly restricted
to format/loader smoke checks via --allow-legacy-timing. The final observation
has no future action and is omitted. Its video frame remains unindexed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


CAMERAS = ('cam_left_wrist', 'cam_right_wrist', 'cam_high')
VIDEO_KEYS = tuple('observation.images.' + name for name in CAMERAS)
MAX_SOURCE_FRAMES = 6100  # Current recorder is bounded at 300 s x 20 Hz.


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_vector(value: object, count: int, context: str) -> list[float]:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f'{context}: expected {count} values')
    result = []
    for item in value:
        if not isinstance(item, (float, int)) or isinstance(item, bool):
            raise ValueError(f'{context}: non-numeric value')
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f'{context}: nonfinite value')
        result.append(number)
    return result


def _layout(metadata: dict) -> tuple[list[str], list[int], list[str]]:
    joints = metadata.get('joint_layout')
    controls = metadata.get('actuator_ctrl_order')
    if not isinstance(joints, list) or not isinstance(controls, list):
        raise ValueError('episode lacks joint_layout or actuator_ctrl_order')
    if len(controls) != 16 or controls[-2:] != ['left_omni_close', 'right_omni_close']:
        raise ValueError('expected B 14 arm position actuators and two gripper actuators')
    arm = []
    for side, positions in (('L', controls[:7]), ('R', controls[7:14])):
        for index, name in enumerate(positions, start=1):
            suffix = f'_joint_{index}_position'
            if not isinstance(name, str) or not name.endswith(suffix) or f'08{side}' not in name:
                raise ValueError(f'unexpected {side} arm actuator at index {index}: {name!r}')
            arm.append(name.removesuffix('_position'))
    names = arm + ['left_omni_narrow_hinge', 'left_omni_wide_hinge',
                   'right_omni_narrow_hinge', 'right_omni_wide_hinge']
    by_name = {entry.get('name'): entry for entry in joints if isinstance(entry, dict)}
    if len(by_name) != len(joints):
        raise ValueError('joint names are missing or duplicated')
    indices = []
    for name in names:
        entry = by_name.get(name)
        if entry is None or entry.get('mujoco_joint_type') != 3:
            raise ValueError(f'missing hinge state address: {name}')
        address = entry.get('qpos_address')
        if not isinstance(address, int) or address < 0:
            raise ValueError(f'invalid qpos address for {name}')
        indices.append(address)
    if len(set(indices)) != 18:
        raise ValueError('state address duplication')
    return names, indices, controls


def inspect(episode: Path) -> dict:
    """Stream-validate one finalized episode and extract bounded numeric data."""
    episode = episode.resolve(strict=True)
    metadata_path = episode / 'metadata.json'
    summary_path = episode / 'summary.json'
    frames_path = episode / 'frames.jsonl'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if metadata.get('schema') != 1 or metadata.get('camera_names') != list(CAMERAS):
        raise ValueError('not the synchronized three-camera AR5 episode schema')
    if metadata.get('episode') != episode.name or summary.get('episode') != episode.name:
        raise ValueError('episode metadata/name mismatch')
    if metadata.get('nominal_fps') != 20 or summary.get('nominal_fps') != 20:
        raise ValueError('expected 20 Hz camera source')
    if (summary.get('queue_drops_during_episode') != 0 or
            summary.get('missed_due_frames_during_episode') != 0):
        raise ValueError('source has dropped frames; CFR conversion would hide timing gaps')
    if summary.get('stop_reason') == 'worker_error':
        raise ValueError('camera recorder stopped with an error')
    if metadata.get('camera_rigs', {}).get('camera_order') != list(CAMERAS):
        raise ValueError('camera rig order mismatch')
    if not metadata.get('scene_sha256') or not metadata.get('config_sha256'):
        raise ValueError('source lacks B scene/config hashes')
    # Headless smoke metadata records source_scene; live teleop metadata does
    # not. In the latter case use the B-only camera mount marker plus hashes
    # carried by the recorder, without inventing a source path.
    source_scene = metadata.get('source_scene')
    if source_scene is not None:
        if 'operator_pick_omni_camera_b' not in source_scene:
            raise ValueError('source_scene is not the B scene')
    elif not str(metadata['camera_rigs'].get('mount_review', '')).startswith('B-only'):
        raise ValueError('live episode lacks the B-only camera rig identity')
    state_names, qpos_indices, control_names = _layout(metadata)
    for name in CAMERAS:
        if metadata.get('video_files', {}).get(name) != name + '.avi':
            raise ValueError(f'AVI path mismatch: {name}')
        source_video = episode / (name + '.avi')
        if not source_video.is_file() or source_video.stat().st_size < 1024:
            raise ValueError(f'missing/empty camera stream: {source_video}')
    task = metadata.get('task_description')
    if not isinstance(task, str) or not task.strip():
        raise ValueError('missing task description')

    observations = []
    controls = []
    first_following_controls = []
    action_cycle_indices = []
    action_start_times = []
    action_end_times = []
    intervening_cycle_counts = []
    trace_available = None
    sim_times = []
    host_times = []
    monotonic_times = []
    cycle_indices = []
    digest = hashlib.sha256()
    with frames_path.open('rb') as source:
        for line_number, line in enumerate(source, start=1):
            if len(line) > 2 * 1024 * 1024:
                raise ValueError(f'oversize JSONL line {line_number}')
            digest.update(line)
            if len(observations) >= MAX_SOURCE_FRAMES:
                raise ValueError('source exceeds finite frame limit')
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f'invalid JSONL line {line_number}: {exc}') from exc
            frame = len(observations)
            placement = metadata.get('bottle_placement')
            plate_placement = metadata.get('plate_placement')
            if frame == 0 and plate_placement is not None:
                plate_pose = row['actual_state'].get('plate_pose_xyz_wxyz')
                if (not isinstance(plate_pose,list) or len(plate_pose)!=7 or
                        not all(math.isfinite(v) for v in plate_pose) or
                        plate_pose != plate_placement.get('first_frame_actual_pose_xyz_wxyz') or
                        row['cycle_index'] != plate_placement.get('first_frame_cycle_index') or
                        row['sim_time_s'] != plate_placement.get('first_frame_sim_time_s')):
                    raise ValueError('plate placement first-frame pose/time differs from source')
            if frame == 0 and placement is not None:
                joint = next((j for j in metadata['joint_layout']
                              if j['name'] == 'bottle_free'), None)
                if joint is None:
                    raise ValueError('bottle placement metadata lacks freejoint layout')
                address = int(joint['qpos_address'])
                actual = row['actual_state']['qpos_full_mixed'][address:address + 7]
                if (len(actual) != 7 or not all(math.isfinite(v) for v in actual) or
                        actual != placement.get('first_frame_actual_pose_xyz_wxyz') or
                        row['cycle_index'] != placement.get('first_frame_cycle_index') or
                        row['sim_time_s'] != placement.get('first_frame_sim_time_s')):
                    raise ValueError('bottle placement first-frame pose/time differs from source')
            if (row.get('type') != 'frame' or row.get('frame') != frame or
                    row.get('episode') != episode.name or
                    row.get('camera_names') != list(CAMERAS) or
                    row.get('video_frame') != {name: frame for name in CAMERAS}):
                raise ValueError(f'frame/camera index mismatch at source line {line_number}')
            if row.get('task_description') != task:
                raise ValueError(f'task changed at source line {line_number}')
            sim_time = float(row['sim_time_s'])
            if not math.isfinite(sim_time):
                raise ValueError(f'nonfinite sim time at source line {line_number}')
            if sim_times:
                interval = sim_time - sim_times[-1]
                if abs(interval - .05) > .0100001:
                    raise ValueError(f'irregular 20 Hz sim step {interval:.6f}s at line {line_number}')
                if abs((sim_time - sim_times[0]) - frame * .05) > .0200001:
                    raise ValueError(f'cumulative video/sim time drift at line {line_number}')
            host_time = row.get('host_time_ns')
            monotonic_time = row.get('monotonic_ns')
            cycle = row.get('cycle_index')
            if not isinstance(host_time, int) or host_time < 0:
                raise ValueError(f'invalid host time at line {line_number}')
            if (not isinstance(monotonic_time, int) or monotonic_time < 0 or
                    monotonic_times and monotonic_time <= monotonic_times[-1]):
                raise ValueError(f'invalid/nonincreasing monotonic time at line {line_number}')
            if (not isinstance(cycle, int) or cycle < 0 or
                    cycle_indices and cycle <= cycle_indices[-1]):
                raise ValueError(f'invalid control cycle at line {line_number}')
            qpos = row.get('actual_state', {}).get('qpos_full_mixed')
            if not isinstance(qpos, list) or max(qpos_indices) >= len(qpos):
                raise ValueError(f'incomplete qpos at line {line_number}')
            state = _finite_vector([qpos[i] for i in qpos_indices], 18,
                                   f'line {line_number} robot state')
            ctrl = _finite_vector(row.get('action', {}).get('actuator_position_ctrl'),
                                  16, f'line {line_number} actuator ctrl')
            trace = row.get('action', {}).get('control_trace_since_previous_frame')
            has_trace = isinstance(trace, list) and bool(trace)
            if trace_available is None:
                trace_available = has_trace
            elif trace_available != has_trace:
                raise ValueError(f'mixed traced and legacy frames at line {line_number}')
            if has_trace:
                if (len(trace) > 32 or row['action'].get('control_trace_overflow') != 0):
                    raise ValueError(f'incomplete 100 Hz control trace at line {line_number}')
                previous_cycle = cycle_indices[-1] if cycle_indices else None
                expected_first = previous_cycle + 1 if previous_cycle is not None else None
                for entry_index, entry in enumerate(trace):
                    expected = (expected_first + entry_index if expected_first is not None
                                else cycle - len(trace) + entry_index + 1)
                    if not isinstance(entry, dict) or entry.get('cycle_index') != expected:
                        raise ValueError(f'noncontiguous control trace at line {line_number}')
                    _finite_vector(entry.get('actuator_position_ctrl'), 16,
                                   f'line {line_number} trace {entry_index}')
                    if entry.get('fault_active') is not False:
                        raise ValueError(f'faulted control trace at line {line_number}')
                    start = entry.get('sim_time_before_s')
                    end = entry.get('sim_time_after_s')
                    if not isinstance(start, (float, int)) or not isinstance(end, (float, int)):
                        raise ValueError(f'control trace lacks interval at line {line_number}')
                    if not (math.isfinite(start) and math.isfinite(end) and
                            0 < end - start <= .0100001):
                        raise ValueError(f'invalid control interval at line {line_number}')
                    if entry_index and abs(start - trace[entry_index-1]['sim_time_after_s']) > 1e-6:
                        raise ValueError(f'control time gap at line {line_number}')
                if trace[-1]['cycle_index'] != cycle or abs(trace[-1]['sim_time_after_s'] - sim_time) > 1e-6:
                    raise ValueError(f'control trace does not end at RGB frame {line_number}')
                if sim_times and abs(trace[0]['sim_time_before_s'] - sim_times[-1]) > 1e-6:
                    raise ValueError(f'first future command does not follow observation at line {line_number}')
                first_following_controls.append(trace[0]['actuator_position_ctrl'])
                action_cycle_indices.append(trace[0]['cycle_index'])
                action_start_times.append(trace[0]['sim_time_before_s'])
                action_end_times.append(trace[0]['sim_time_after_s'])
                intervening_cycle_counts.append(len(trace))
            observations.append(state)
            controls.append(ctrl)
            sim_times.append(sim_time)
            host_times.append(host_time)
            monotonic_times.append(monotonic_time)
            cycle_indices.append(cycle)
    if len(observations) < 2 or summary.get('frames_per_camera') != len(observations):
        raise ValueError('episode has fewer than two frames or summary count disagrees')
    source_kind = ('synthetic' if metadata.get('synthetic_input') is True else
                   'live_sdk' if metadata.get('input_source') == 'xrobotoolkit_sdk_live' else
                   'unverified_input_source')
    return {'episode': episode, 'metadata': metadata, 'summary': summary,
            'task': task, 'source_kind': source_kind,
            'source_frames': len(observations), 'export_frames': len(observations) - 1,
            'frames_sha256': digest.hexdigest(), 'state_names': state_names,
            'state_indices': qpos_indices, 'control_names': control_names,
            'observations': observations, 'controls': controls,
            'trace_available': bool(trace_available),
            'first_following_controls': first_following_controls,
            'action_cycle_indices': action_cycle_indices,
            'action_start_times': action_start_times,
            'action_end_times': action_end_times,
            'intervening_cycle_counts': intervening_cycle_counts,
            'sim_times': sim_times, 'host_times': host_times,
            'monotonic_times': monotonic_times,
            'cycle_indices': cycle_indices}


def _quantile(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def _stats(vectors: list[list[float]]) -> dict[str, list[float]]:
    fields = list(zip(*vectors))
    return {'mean': [statistics.fmean(v) for v in fields],
            'std': [statistics.pstdev(v) for v in fields],
            'min': [min(v) for v in fields], 'max': [max(v) for v in fields],
            'q01': [_quantile(sorted(v), .01) for v in fields],
            'q99': [_quantile(sorted(v), .99) for v in fields]}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def _modality() -> dict:
    def fields(groups, original):
        cursor = 0
        result = {}
        for name, width in groups:
            result[name] = {'start': cursor, 'end': cursor + width,
                            'original_key': original, 'absolute': True,
                            'dtype': 'float64'}
            cursor += width
        return result
    return {
        'state': fields([('left_arm', 7), ('right_arm', 7),
                         ('left_hand', 2), ('right_hand', 2)], 'observation.state'),
        'action': fields([('left_arm', 7), ('right_arm', 7),
                          ('left_hand', 1), ('right_hand', 1)], 'action'),
        'video': {name: {'original_key': key} for name, key in zip(CAMERAS, VIDEO_KEYS)},
        'annotation': {'human.action.task_description': {
            'original_key': 'annotation.human.action.task_description'}},
    }


def _info(data: dict) -> dict:
    n = data['export_frames']
    video_features = {key: {
        'dtype': 'video', 'shape': [480, 640, 3],
        'names': ['height', 'width', 'channel'],
        'video_info': {'video.fps': 20.0, 'video.codec': 'h264',
                       'video.pix_fmt': 'yuv420p',
                       'video.is_depth_map': False, 'has_audio': False}}
        for key in VIDEO_KEYS}
    return {'codebase_version': 'v2.0', 'robot_type': 'AR5OmniPickerSim',
            'total_episodes': 1, 'total_frames': n, 'total_tasks': 1,
            'total_videos': 3, 'total_chunks': 1, 'chunks_size': 1000,
            'fps': 20.0, 'splits': {'train': '0:1'},
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
            'features': {
                **video_features,
                'observation.state': {'dtype': 'float64', 'shape': [18],
                                      'names': data['state_names']},
                'action': {'dtype': 'float64', 'shape': [16],
                           'names': data['control_names']},
                'timestamp': {'dtype': 'float64', 'shape': [1]},
                'frame_index': {'dtype': 'int64', 'shape': [1]},
                'episode_index': {'dtype': 'int64', 'shape': [1]},
                'annotation.human.action.task_description': {'dtype': 'int64', 'shape': [1]},
            }}


def _transcode(source: Path, destination: Path, timeout_s: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ['gst-launch-1.0', '-q', 'filesrc', f'location={source}', '!',
               'avidemux', '!', 'jpegdec', '!', 'videoconvert', '!',
               'video/x-raw,format=I420,framerate=20/1', '!',
               'x264enc', 'tune=zerolatency', 'speed-preset=ultrafast',
               'threads=1', 'key-int-max=20', 'bitrate=2000', '!',
               'video/x-h264,stream-format=avc,alignment=au', '!',
               'mp4mux', '!', 'filesink',
               f'location={destination}']
    try:
        result = subprocess.run(command, timeout=timeout_s,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'GStreamer conversion timed out: {source}') from exc
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size < 1024:
        raise RuntimeError(f'GStreamer failed on {source}: '
                           + result.stderr[-2000:].decode('utf-8', errors='replace'))


def convert(data: dict, destination: Path, timeout_s: int,
            allow_legacy_timing: bool = False) -> Path:
    """Create one dataset; publish its final path only after all files exist."""
    if shutil.which('gst-launch-1.0') is None:
        raise RuntimeError('GStreamer gst-launch-1.0 is required; no installation attempted')
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError('PyArrow is unavailable; N1.5 Parquet export was not run. '
                           'Use --check-only here or an existing environment with PyArrow.') from exc
    if not data['trace_available'] and not allow_legacy_timing:
        raise ValueError('legacy episode lacks 100 Hz action trace; pass '
                         '--allow-legacy-timing for format-only export')
    if destination.exists():
        raise FileExistsError(f'refusing to overwrite dataset: {destination}')
    staging = destination.with_name(destination.name + '.partial')
    if staging.exists():
        raise FileExistsError(f'previous incomplete export needs review: {staging}')
    staging.mkdir(parents=True, exist_ok=False)
    meta = staging / 'meta'
    meta.mkdir()
    _write_json(meta / 'modality.json', _modality())
    _write_json(meta / 'info.json', _info(data))
    used_state = data['observations'][:-1]
    used_action = (data['first_following_controls'][1:] if data['trace_available']
                   else data['controls'][1:])
    _write_json(meta / 'stats.json', {
        'observation.state': _stats(used_state), 'action': _stats(used_action)})
    (meta / 'episodes.jsonl').write_text(json.dumps({
        'episode_index': 0, 'tasks': [data['task']],
        'length': data['export_frames']}, ensure_ascii=False) + '\n', encoding='utf-8')
    (meta / 'tasks.jsonl').write_text(json.dumps({
        'task_index': 0, 'task': data['task']}, ensure_ascii=False) + '\n', encoding='utf-8')
    parquet_path = staging / 'data/chunk-000/episode_000000.parquet'
    parquet_path.parent.mkdir(parents=True)
    n = data['export_frames']
    table = pa.table({
        'observation.state': pa.array(used_state, type=pa.list_(pa.float64(), 18)),
        'action': pa.array(used_action, type=pa.list_(pa.float64(), 16)),
        'timestamp': pa.array([index / 20.0 for index in range(n)], type=pa.float64()),
        'frame_index': pa.array(range(n), type=pa.int64()),
        'episode_index': pa.array([0] * n, type=pa.int64()),
        'index': pa.array(range(n), type=pa.int64()),
        'task_index': pa.array([0] * n, type=pa.int64()),
        'annotation.human.action.task_description': pa.array([0] * n, type=pa.int64()),
        'source_sim_time_s': pa.array(data['sim_times'][:-1], type=pa.float64()),
        'source_host_time_ns': pa.array(data['host_times'][:-1], type=pa.int64()),
        'source_monotonic_ns': pa.array(data['monotonic_times'][:-1], type=pa.int64()),
        'source_cycle_index': pa.array(data['cycle_indices'][:-1], type=pa.int64()),
        'source_action_cycle_index': pa.array(
            data['action_cycle_indices'][1:] if data['trace_available']
            else data['cycle_indices'][1:], type=pa.int64()),
        'source_action_start_sim_time_s': pa.array(
            data['action_start_times'][1:] if data['trace_available']
            else [None] * n, type=pa.float64()),
        'source_action_end_sim_time_s': pa.array(
            data['action_end_times'][1:] if data['trace_available']
            else [None] * n, type=pa.float64()),
        'intervening_control_cycles': pa.array(
            data['intervening_cycle_counts'][1:] if data['trace_available']
            else [None] * n, type=pa.int32()),
    })
    pq.write_table(table, parquet_path, compression='zstd', row_group_size=256)
    for camera, key in zip(CAMERAS, VIDEO_KEYS):
        output_video = staging / 'videos/chunk-000' / key / 'episode_000000.mp4'
        _transcode(data['episode'] / (camera + '.avi'), output_video, timeout_s)
    provenance = {
        'schema': 'ar5_b_n1p5_lerobot_v1',
        'source_episode': str(data['episode']),
        'source_kind': data['source_kind'],
        'source_metadata_sha256': _sha(data['episode'] / 'metadata.json'),
        'source_summary_sha256': _sha(data['episode'] / 'summary.json'),
        'source_frames_sha256': data['frames_sha256'],
        'source_scene_sha256': data['metadata']['scene_sha256'],
        'source_config_sha256': data['metadata']['config_sha256'],
        'bottle_placement': data['metadata'].get('bottle_placement'),
        'plate_placement': data['metadata'].get('plate_placement'),
        'plate_placement_status': ('recorded_and_first_frame_verified'
                                 if data['metadata'].get('plate_placement') else
                                 'unrecorded_legacy_episode'),
        'bottle_placement_status': ('recorded_and_first_frame_verified'
                                  if data['metadata'].get('bottle_placement') else
                                  'unrecorded_legacy_episode'),
        'source_frames': data['source_frames'],
        'export_frames': n,
        'camera_order': list(CAMERAS),
        'state_joint_names': data['state_names'],
        'state_qpos_addresses': data['state_indices'],
        'action_actuator_names': data['control_names'],
        'state_semantics': 'actual post-physics hinge qpos, radians; bottle freejoint excluded',
        'action_semantics': ('final MuJoCo position-actuator ctrl in radians, including '
                             'gravity/contact compensation; not operator reference or torque'),
        'temporal_alignment': ('first 100 Hz cycle after RGB observation i, applied for '
                               'its recorded control interval' if data['trace_available'] else
                               'LEGACY APPROXIMATION: ctrl at next RGB frame (~50 ms later); '
                               'intervening 100 Hz commands unavailable'),
        'first_future_cycle_pairing_verified': data['trace_available'],
        'complete_100hz_action_trajectory_in_20hz_labels': False,
        'control_rate_hz': 100,
        'sample_rate_hz': 20,
        'unsampled_control_semantics': ('four or more later 100 Hz commands can occur '
                                        'before the next RGB frame; source JSONL retains '
                                        'them, but one 20 Hz action label does not'),
        'inference_status': ('no policy-to-controller adapter exists; final ctrl must '
                             'not be fed through goal_q or gripper operator targets'),
        'tail_frame_semantics': ('source final RGB frame retained in MP4 but omitted from '
                                 'Parquet because no following action was recorded'),
        'timestamp_semantics': ('Parquet timestamp=i/20 seconds to match CFR MP4; '
                                'original simulation/host/cycle timestamps retained in extra columns'),
        'video_semantics': ('source MJPEG AVI converted to 20 Hz H.264 MP4; no fabricated '
                            'frames accepted; RGB source has no depth or calibrated intrinsics'),
        'training_status': 'format conversion only; no demonstration validity claim',
    }
    _write_json(staging / 'provenance.json', provenance)
    staging.rename(destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--output', type=Path)
    parser.add_argument('--allow-legacy-timing', action='store_true',
                        help='export old 20 Hz ctrl snapshots for format checks only')
    parser.add_argument('--video-timeout-s', type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.video_timeout_s <= 600:
        parser.error('--video-timeout-s must be 1..600')
    data = inspect(args.episode)
    result = {'source_episode': str(data['episode']),
              'source_kind': data['source_kind'],
              'scene_sha256': data['metadata']['scene_sha256'],
              'config_sha256': data['metadata']['config_sha256'],
              'camera_order': list(CAMERAS),
              'source_frames': data['source_frames'],
              'export_frames': data['export_frames'],
              'action_alignment': ('first following 100 Hz control cycle' if data['trace_available']
                                   else 'legacy next-RGB-frame approximation; format-only'),
              'state_dimensions': 18, 'action_dimensions': 16}
    if args.output is not None:
        result['dataset_path'] = str(convert(data, args.output.resolve(),
                                             args.video_timeout_s,
                                             args.allow_legacy_timing))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, KeyError) as error:
        print(f'AR5 B export failed: {error}', file=sys.stderr)
        sys.exit(1)
