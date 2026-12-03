#!/usr/bin/env python3
"""Export a separate N1.5 B dataset with pre-compensation 14+2 targets.

The existing final-ctrl dataset and raw log are read-only inputs. This script
streams the raw 100 Hz JSONL and uses each existing Parquet row's verified
``source_action_cycle_index`` to recover that cycle's accepted arm and finger
references. No PICO button or logged control mode becomes a model action.

Run only after the independent 100 Hz and 20 Hz target-executor replays pass.
No model, SDK, Placo, or MuJoCo imports are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics


CAMERAS = ('cam_left_wrist', 'cam_right_wrist', 'cam_high')
VIDEO_KEYS = tuple('observation.images.' + name for name in CAMERAS)
MAX_FRAMES = 6100
MAX_LOG_LINE_BYTES = 2 * 1024 * 1024
MAX_RAW_BYTES = 512 * 1024 * 1024
CONTROL_DT_S = 0.01


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               indent=2) + '\n', encoding='utf-8')


def _finite_vector(value: object, count: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f'{label}: expected {count} numeric values')
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (float, int)):
            raise ValueError(f'{label}: nonnumeric value')
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f'{label}: nonfinite value')
        result.append(number)
    return result


def _quantile(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    low, high = math.floor(position), math.ceil(position)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def _stats(vectors: list[list[float]]) -> dict[str, list[float]]:
    fields = list(zip(*vectors))
    return {'mean': [statistics.fmean(v) for v in fields],
            'std': [statistics.pstdev(v) for v in fields],
            'min': [min(v) for v in fields],
            'max': [max(v) for v in fields],
            'q01': [_quantile(sorted(v), .01) for v in fields],
            'q99': [_quantile(sorted(v), .99) for v in fields]}


def _episode_cycles(episode: Path, provenance: dict,
                    allow_synthetic_validation: bool = False) -> tuple[list[int], dict]:
    metadata_path = episode / 'metadata.json'
    frames_path = episode / 'frames.jsonl'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    source_valid = (metadata.get('synthetic_input') is True
                    if allow_synthetic_validation else
                    metadata.get('input_source') == 'xrobotoolkit_sdk_live' and
                    metadata.get('synthetic_input') is not True)
    if (metadata.get('episode') != episode.name or not source_valid or
            metadata.get('camera_names') != list(CAMERAS) or
            metadata.get('scene_sha256') != provenance['source_scene_sha256'] or
            metadata.get('config_sha256') != provenance['source_config_sha256']):
        raise ValueError('camera episode identity, camera order, or scene/config hash mismatch')
    if _sha(metadata_path) != provenance['source_metadata_sha256']:
        raise ValueError('camera episode metadata hash changed since prior export')
    if _sha(episode / 'summary.json') != provenance['source_summary_sha256']:
        raise ValueError('camera episode summary hash changed since prior export')
    cycles = []
    with frames_path.open('rb') as source:
        for line_number, line in enumerate(source, 1):
            if len(line) > MAX_LOG_LINE_BYTES or line_number > MAX_FRAMES:
                raise ValueError('camera episode exceeded bounded line/frame limit')
            frame = json.loads(line)
            cycle = frame.get('cycle_index')
            if (frame.get('type') != 'frame' or frame.get('frame') != line_number-1 or
                    frame.get('episode') != episode.name or
                    not isinstance(cycle, int) or cycle <= 0 or
                    cycles and cycle <= cycles[-1]):
                raise ValueError(f'camera frame {line_number}: invalid identity or cycle')
            cycles.append(cycle)
    if (_sha(frames_path) != provenance['source_frames_sha256'] or
            len(cycles) != provenance['source_frames'] or len(cycles) < 2):
        raise ValueError('camera frame hash or count changed since prior export')
    return cycles, metadata


def _raw_segments(raw_path: Path) -> list[Path]:
    """Find the recorder's contiguous base, .part001, .part002... files."""
    if re.search(r'\.part\d{3}$', raw_path.stem):
        raise ValueError('--raw must name the base JSONL, not a rollover part')
    if raw_path.suffix != '.jsonl':
        raise ValueError('--raw must be a JSONL base path')
    base = raw_path.resolve(strict=True)
    expression = re.compile(re.escape(base.stem) + r'\.part(\d{3})' +
                            re.escape(base.suffix) + r'$')
    parts: dict[int, Path] = {}
    for candidate in base.parent.glob(base.stem + '.part*' + base.suffix):
        match = expression.fullmatch(candidate.name)
        if match is None:
            raise ValueError(f'unexpected raw rollover filename: {candidate.name}')
        index = int(match.group(1))
        if index == 0 or index in parts:
            raise ValueError('invalid or repeated raw rollover index')
        parts[index] = candidate.resolve(strict=True)
    if len(parts) > 128 or sorted(parts) != list(range(1, len(parts) + 1)):
        raise ValueError('raw rollover parts are missing or exceed the finite limit')
    segments = [base] + [parts[index] for index in range(1, len(parts) + 1)]
    if sum(path.stat().st_size for path in segments) > MAX_RAW_BYTES:
        raise ValueError('raw session segments exceed 512 MiB bound')
    return segments


def _read_targets(raw_path: Path, wanted_cycles: list[int], metadata: dict,
                  provenance: dict,
                  allow_synthetic_validation: bool = False) -> tuple[list[list[float]], dict]:
    segments = _raw_segments(raw_path)
    wanted = set(wanted_cycles)
    if len(wanted) != len(wanted_cycles):
        raise ValueError('repeated source action cycle in source dataset')
    found = {}
    digest = hashlib.sha256()
    consumed_segments = []
    cycle_index = 0
    previous_stamp = None
    consumed_bytes = 0
    for part_index, segment in enumerate(segments):
        part_digest = hashlib.sha256()
        part_bytes = 0
        with segment.open('rb') as source:
            for line_number, line in enumerate(source, 1):
                location = f'{segment.name}:{line_number}'
                if len(line) > MAX_LOG_LINE_BYTES or not line.endswith(b'\n'):
                    raise ValueError(f'oversize or incomplete raw log line {location}')
                consumed_bytes += len(line)
                if consumed_bytes > MAX_RAW_BYTES:
                    raise ValueError('consumed raw prefix exceeds 512 MiB bound')
                digest.update(line)
                part_digest.update(line)
                part_bytes += len(line)
                item = json.loads(line)
                if line_number == 1:
                    if item.get('type') != 'metadata' or item.get('schema') != 6:
                        raise ValueError(f'{location}: missing schema-6 segment metadata')
                    if part_index == 0:
                        if item.get('segment_index', 0) != 0:
                            raise ValueError('raw base has nonzero segment index')
                    elif (item.get('segment_index') != part_index or
                          not isinstance(item.get('continuation_of'), str) or
                          Path(item['continuation_of']).resolve() != raw_path):
                        raise ValueError(f'{location}: invalid rollover continuation header')
                    if item.get('scene_sha256') != metadata['scene_sha256']:
                        raise ValueError(f'{location}: raw scene hash differs from camera episode')
                    config = item.get('config')
                    if not isinstance(config, dict):
                        raise ValueError(f'{location}: raw log lacks effective B configuration')
                    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=False).encode('utf-8')
                    if hashlib.sha256(canonical).hexdigest() != metadata['config_sha256']:
                        raise ValueError(f'{location}: raw config hash differs from camera episode')
                    if allow_synthetic_validation and item.get('synthetic_input') is not True:
                        raise ValueError(f'{location}: synthetic raw log lacks explicit marker')
                    if not allow_synthetic_validation and item.get('synthetic_input') is True:
                        raise ValueError(f'{location}: synthetic raw log cannot be exported as live input')
                    continue
                if item.get('type') == 'reset' and cycle_index < wanted_cycles[-1]:
                    raise ValueError(f'{location}: reset before required action')
                if item.get('type') != 'cycle':
                    continue
                cycle_index += 1
                control = item.get('control')
                if not isinstance(control, dict):
                    raise ValueError(f'{location}: missing control timestamp')
                sim_time = control.get('physics_time_s')
                stamp = item.get('monotonic_ns')
                if (not isinstance(sim_time, (float, int)) or not math.isfinite(sim_time) or
                        abs(sim_time - cycle_index * CONTROL_DT_S) > 1e-5 or
                        not isinstance(stamp, int) or
                        previous_stamp is not None and stamp <= previous_stamp):
                    raise ValueError(f'{location}: missing/reordered 100 Hz cycle')
                previous_stamp = stamp
                if cycle_index in wanted:
                    goal = item.get('accepted_goal_q_rad')
                    fingers = item.get('gripper')
                    if not isinstance(goal, dict) or not isinstance(fingers, dict):
                        raise ValueError(f'{location}: missing accepted goals')
                    arm = (_finite_vector(goal.get('left'), 7, f'{location} left goal') +
                           _finite_vector(goal.get('right'), 7, f'{location} right goal'))
                    finger_values = []
                    for side in ('left', 'right'):
                        record = fingers.get(side)
                        value = record.get('accepted_target_rad') if isinstance(record, dict) else None
                        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                                not math.isfinite(value)):
                            raise ValueError(f'{location}: invalid {side} gripper target')
                        finger_values.append(float(value))
                    found[cycle_index] = (arm + finger_values, float(sim_time), stamp)
                if cycle_index >= wanted_cycles[-1]:
                    break
        consumed_segments.append({'path': str(segment), 'bytes': part_bytes,
                                  'sha256': part_digest.hexdigest()})
        if cycle_index >= wanted_cycles[-1]:
            break
    missing = wanted.difference(found)
    if missing:
        raise ValueError(f'raw log missing {len(missing)} required target cycles, first={min(missing)}')
    actions = [found[cycle][0] for cycle in wanted_cycles]
    return actions, {'sha256': digest.hexdigest(),
                     'hash_scope': 'consumed JSONL prefix through last required 100 Hz cycle',
                     'consumed_segments': consumed_segments,
                     'consumed_bytes': consumed_bytes,
                     'cycles_seen': cycle_index,
                     'first_action_cycle': wanted_cycles[0],
                     'last_action_cycle': wanted_cycles[-1],
                     'first_action_sim_time_s': found[wanted_cycles[0]][1],
                     'last_action_sim_time_s': found[wanted_cycles[-1]][1],
                     'first_action_monotonic_ns': found[wanted_cycles[0]][2],
                     'last_action_monotonic_ns': found[wanted_cycles[-1]][2]}


def export(source_dataset: Path, raw_path: Path, episode: Path, output: Path,
           allow_synthetic_validation: bool = False) -> dict:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError('PyArrow missing in selected environment; no install attempted') from exc
    source_dataset = source_dataset.resolve(strict=True)
    raw_path = raw_path.resolve(strict=True)
    episode = episode.resolve(strict=True)
    output = output.resolve()
    if output == source_dataset or source_dataset in output.parents:
        raise ValueError('output must be outside the old dataset')
    if output.exists() or output.with_name(output.name + '.partial').exists():
        raise FileExistsError('new dataset or its staging path already exists; refusing overwrite')
    provenance = json.loads((source_dataset / 'provenance.json').read_text(encoding='utf-8'))
    expected_kind = 'synthetic' if allow_synthetic_validation else 'live_sdk'
    if (provenance.get('schema') != 'ar5_b_n1p5_lerobot_v1' or
            provenance.get('source_kind') != expected_kind or
            Path(provenance.get('source_episode', '')).resolve() != episode):
        raise ValueError(f'old dataset is not the specified {expected_kind} B episode final-ctrl export')
    camera_cycles, camera_meta = _episode_cycles(
        episode, provenance, allow_synthetic_validation=allow_synthetic_validation)
    parquet_path = source_dataset / 'data/chunk-000/episode_000000.parquet'
    table = pq.read_table(parquet_path)
    if len(table) != provenance['export_frames'] or len(table) != len(camera_cycles)-1:
        raise ValueError('old Parquet rows do not match camera episode')
    required = ('action', 'source_cycle_index', 'source_action_cycle_index',
                'source_action_start_sim_time_s', 'source_action_end_sim_time_s')
    if not all(name in table.column_names for name in required):
        raise ValueError('old Parquet lacks verified first-following-cycle timing')
    observed_cycles = table['source_cycle_index'].to_pylist()
    action_cycles = table['source_action_cycle_index'].to_pylist()
    action_starts = table['source_action_start_sim_time_s'].to_pylist()
    action_ends = table['source_action_end_sim_time_s'].to_pylist()
    for row, (observed, action, start, end) in enumerate(zip(
            observed_cycles, action_cycles, action_starts, action_ends)):
        if (observed != camera_cycles[row] or action != observed+1 or
                not isinstance(start, (float, int)) or
                not isinstance(end, (float, int)) or
                abs(end-start-CONTROL_DT_S) > 1e-5):
            raise ValueError(f'row {row}: not the first 100 Hz action after observation')
    actions, raw_summary = _read_targets(
        raw_path, action_cycles, camera_meta, provenance,
        allow_synthetic_validation=allow_synthetic_validation)
    # Each action is the target accepted during the first 10 ms interval after
    # its paired RGB observation.  The raw log stores its state at interval end.
    for row, cycle in enumerate(action_cycles):
        if (abs(action_starts[row] - (cycle - 1) * CONTROL_DT_S) > 1e-5 or
                abs(action_ends[row] - cycle * CONTROL_DT_S) > 1e-5):
            raise ValueError(f'row {row}: action interval does not match raw cycle index')
    if abs(raw_summary['first_action_sim_time_s'] - action_ends[0]) > 1e-5:
        raise ValueError('first raw target time differs from old Parquet timing')
    new_action = pa.array(actions, type=pa.list_(pa.float64(), 16))
    table = table.set_column(table.schema.get_field_index('action'), 'action', new_action)
    info = json.loads((source_dataset/'meta/info.json').read_text(encoding='utf-8'))
    stats = json.loads((source_dataset/'meta/stats.json').read_text(encoding='utf-8'))
    modality = json.loads((source_dataset/'meta/modality.json').read_text(encoding='utf-8'))
    if any(not modality['action'][side]['absolute'] for side in
           ('left_arm','right_arm','left_hand','right_hand')):
        raise ValueError('target action metadata must preserve absolute-radian semantics')
    arm_names = provenance.get('state_joint_names', [])[:14]
    if len(arm_names) != 14 or len(set(arm_names)) != 14:
        raise ValueError('old provenance lacks unique 14-arm joint order')
    action_names = arm_names + ['left_omni_accepted_target_rad',
                                'right_omni_accepted_target_rad']
    info['features']['action']['names'] = action_names
    stats['action'] = _stats(actions)
    new_provenance = dict(provenance)
    new_provenance.pop('action_actuator_names', None)
    new_provenance.update({
        'schema': 'ar5_b_n1p5_lerobot_v2_precomp_target',
        'parent_final_ctrl_dataset': str(source_dataset),
        'parent_final_ctrl_provenance_sha256': _sha(source_dataset/'provenance.json'),
        'source_raw_100hz_log': str(raw_path),
        'source_raw_100hz_sha256': raw_summary['sha256'],
        'source_raw_100hz_hash_scope': raw_summary['hash_scope'],
        'source_raw_100hz_consumed_segments': raw_summary['consumed_segments'],
        'source_raw_100hz_consumed_bytes': raw_summary['consumed_bytes'],
        'raw_100hz_cycles_seen': raw_summary['cycles_seen'],
        'source_first_action_cycle': raw_summary['first_action_cycle'],
        'source_last_action_cycle': raw_summary['last_action_cycle'],
        'action_goal_names': action_names,
        'action_semantics': 'accepted 14 absolute arm joint goals plus 2 accepted gripper targets, radians, before arm gravity and gripper contact ctrl; not final MuJoCo ctrl, torque, PICO grip, or trigger',
        'temporal_alignment': 'for observation frame i, action is accepted target from raw 100 Hz cycle frame_i.cycle_index+1; one label per 20 Hz frame; final RGB frame has no following action and is omitted',
        'source_control_modes_used_as_action': False,
        'source_control_modes_used_in_export': False,
        'executor_contract': {'action_order': action_names,
            'left_arm_enabled_by_executor': True,
            'right_arm_held_by_executor': True,
            'action_expiry_and_fault_state': 'executor-owned; absent from 16D model action',
            'policy_to_executor_validation': 'required before training or deployment'},
        'inference_status': ('candidate pre-compensation target interface: PolicyExecutor '
                             'accepts 14 absolute arm goals plus 2 gripper targets, applies '
                             'servo and compensation once; only left-arm-active/right-arm-hold '
                             'execution is validated in this round; no model inference validated'),
        'training_status': ('synthetic format/loader validation only; not a human demonstration'
                            if allow_synthetic_validation else
                            'candidate target dataset after physical replay; no model training or policy inference'),
    })
    stage = output.with_name(output.name + '.partial')
    stage.mkdir(parents=True, exist_ok=False)
    (stage/'meta').mkdir()
    for name in ('episodes.jsonl','tasks.jsonl'):
        shutil.copy2(source_dataset/'meta'/name, stage/'meta'/name)
    _write_json(stage/'meta/info.json', info)
    _write_json(stage/'meta/stats.json', stats)
    _write_json(stage/'meta/modality.json', modality)
    target_parquet = stage/'data/chunk-000/episode_000000.parquet'
    target_parquet.parent.mkdir(parents=True)
    pq.write_table(table, target_parquet, compression='zstd', row_group_size=256)
    video_sha = {}
    for camera, key in zip(CAMERAS, VIDEO_KEYS):
        relative = Path('videos/chunk-000')/key/'episode_000000.mp4'
        source_video = source_dataset/relative
        if not source_video.is_file() or source_video.stat().st_size < 1024:
            raise ValueError(f'missing old dataset video: {source_video}')
        new_video = stage/relative
        new_video.parent.mkdir(parents=True)
        shutil.copy2(source_video, new_video)
        old_hash = _sha(source_video)
        if _sha(new_video) != old_hash:
            raise IOError(f'video copy changed content: {camera}')
        video_sha[camera] = old_hash
    new_provenance['copied_video_sha256'] = video_sha
    new_provenance['new_parquet_sha256'] = _sha(target_parquet)
    _write_json(stage/'provenance.json', new_provenance)
    stage.rename(output)
    return {'dataset': str(output), 'rows': len(actions),
            'source_scene_sha256': camera_meta['scene_sha256'],
            'source_config_sha256': camera_meta['config_sha256'],
            'raw_100hz_sha256': raw_summary['sha256'],
            'first_action_cycle': action_cycles[0],
            'last_action_cycle': action_cycles[-1],
            'action_semantics': new_provenance['action_semantics']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dataset', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-synthetic-validation', action='store_true',
                        help='only for explicitly marked synthetic input; never human training data')
    args = parser.parse_args()
    print(json.dumps(export(args.source_dataset, args.raw, args.episode,
                            args.output, args.allow_synthetic_validation),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
