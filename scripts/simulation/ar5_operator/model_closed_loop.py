"""Bounded B-scene model trial. No SDK input and no scene/parameter changes.

The first 371 cycles, when requested, replay recorded accepted goals through
PolicyExecutor and are explicitly excluded from model-control metrics. During
warmup, a stopped executor holds the physical state. Predicted goals only enter
the existing PolicyExecutor after transport warmup and per-row validation.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import time

import numpy as np

from .camera_capture import CameraCapture
from .model_action_scheduler import BlockScheduler
from .policy_executor import PolicyAction, PolicyExecutor
from .policy_replay import _source_cycle
from .target_replay import TaskEvidence, _bottom_clearance, _load_episode


CONTROL_DT_NS = 10_000_000
ACTION_DT_S = 0.05
MAX_SIM_S = 30.0
MAX_WALL_S = 180.0
INTERNAL_WALL_S = 150.0  # reserve time to finalize AVI and reap the child
MAX_CYCLES = 3000
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_ROW_BYTES = 64 * 1024
# The first bounded run received a fully legal sixth response just after the
# previous 1 s no-action cutoff. Allow several 250 ms serial requests while
# remaining much shorter than the overall 30 s simulation limit.
NO_USABLE_ACTION_S = 2.0
WARMUP_WAIT_S = 12.0


class _BoundedEvents:
    def __init__(self, path: Path):
        # Avoid a synchronous disk flush on every 100 Hz control cycle.
        self.file = path.open('x', encoding='utf-8', buffering=64 * 1024)
        self.bytes = 0
        self.rows = 0

    def write(self, row: dict) -> None:
        raw = (json.dumps(row, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':')) + '\n').encode('utf-8')
        if len(raw) > MAX_ROW_BYTES or self.bytes + len(raw) > MAX_LOG_BYTES:
            raise RuntimeError('bounded model trial JSONL size limit reached')
        self.file.write(raw.decode('utf-8'))
        self.bytes += len(raw)
        self.rows += 1

    def close(self) -> None:
        self.file.close()


class _Pacer:
    def __init__(self):
        self.next_ns = time.monotonic_ns() + CONTROL_DT_NS
        self.overruns = 0
        self.max_control_late_ms = 0.0

    def next(self) -> int:
        remaining = self.next_ns - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining * 1e-9)
        now = time.monotonic_ns()
        lateness = max(0, now - self.next_ns) * 1e-6
        self.max_control_late_ms = max(self.max_control_late_ms, lateness)
        if lateness >= 10:
            self.overruns += 1
        self.next_ns += CONTROL_DT_NS
        if now > self.next_ns:
            self.next_ns = now + CONTROL_DT_NS  # never consume a backlog
        return now


def _strict_preroll(controller, raw_path: Path, episode_path: Path,
                    events: _BoundedEvents, deadline_ns: int):
    """Stream only the recorded 371-cycle startup, with model execution off."""
    scene = controller.scene
    _, camera_meta, frames = _load_episode(episode_path, scene)
    first_cycle = frames[0][0]
    if first_cycle != 371:
        raise ValueError(f'expected recorded 371-cycle startup; got {first_cycle}')
    controller.reset(require_release=False)
    initial_state = {'full_qpos': scene.data.qpos.tolist(),
                     'full_qvel': scene.data.qvel.tolist(),
                     'full_ctrl': scene.data.ctrl.tolist()}
    executor = PolicyExecutor(controller, enabled_sides=('left',), action_valid_s=.12)
    executor.begin(0)
    canonical = json.dumps(scene.config, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False).encode('utf-8')
    if hashlib.sha256(canonical).hexdigest() != camera_meta['config_sha256']:
        raise ValueError('preroll B configuration hash differs from episode')
    count = 0
    first_stamp = last_stamp = None
    raw_meta = None
    last_raw = None
    with Path(raw_path).open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            if time.monotonic_ns() >= deadline_ns:
                raise TimeoutError('wall deadline during recorded startup')
            item = json.loads(line)
            if raw_meta is None:
                if item.get('type') != 'metadata' or item.get('schema') != 6:
                    raise ValueError('preroll log must start with schema-6 metadata')
                raw_meta = item
                if item.get('scene_sha256') != scene.metadata['scene_sha256']:
                    raise ValueError('preroll scene hash mismatch')
                if item.get('config') != scene.config:
                    raise ValueError('preroll config mismatch')
                continue
            if item.get('type') == 'reset':
                raise ValueError(f'preroll log line {line_number}: reset lacks checkpoint')
            if item.get('type') != 'cycle':
                continue
            count += 1
            if count > first_cycle:
                break
            raw = _source_cycle(item, line_number, count, scene)
            stamp = raw['stamp_ns']
            if first_stamp is None:
                first_stamp = stamp
            if last_stamp is not None and stamp <= last_stamp:
                raise ValueError(f'preroll cycle {count}: nonincreasing timestamp')
            last_stamp = stamp
            if abs(raw['sim_time_s'] - count * scene.control_dt) > 1e-5:
                raise ValueError(f'preroll cycle {count}: missing/reordered physics time')
            now_ns = count * CONTROL_DT_NS
            if not executor.submit(raw['action'], now_ns):
                raise ValueError(f'preroll cycle {count}: executor rejected source goal: '
                                 f'{executor.last_reject_reason}')
            executor.tick(now_ns)
            if controller.fault is not None:
                raise RuntimeError(f'preroll cycle {count}: {controller.fault}')
            last_raw = raw
    if raw_meta is None or count < first_cycle or last_raw is None:
        raise ValueError('raw log lacks complete recorded startup prefix')
    if abs(float(scene.data.time) - first_cycle * scene.control_dt) > 1e-5:
        raise ValueError('recorded startup did not advance all physics steps')
    errors = {
        'max_arm_qpos_error_rad': float(np.max(np.abs(
            scene.arm_qpos() - last_raw['qpos'][scene.arm_qpos_ids]))),
        'bottle_origin_error_m': float(np.linalg.norm(
            scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id + 3] -
            last_raw['qpos'][scene.bottle_qpos_id:scene.bottle_qpos_id + 3])),
    }
    executor.stop()  # physical hold; finger target remains the last accepted one
    result = {'kind': 'recorded_goal_startup_not_model_control',
              'source_raw_log': str(Path(raw_path).resolve()),
              'source_episode': str(Path(episode_path).resolve()),
              'cycles': first_cycle, 'sim_time_after_s': float(scene.data.time),
              'source_first_monotonic_ns': first_stamp,
              'source_last_monotonic_ns': last_stamp,
              'scene_sha256': scene.metadata['scene_sha256'],
              'config_sha256': camera_meta['config_sha256'],
              'initial_state_before_preroll': initial_state,
              'physical_state_after_preroll': {
                  'full_qpos': scene.data.qpos.tolist(),
                  'full_qvel': scene.data.qvel.tolist(),
                  'full_ctrl': scene.data.ctrl.tolist()}, **errors}
    events.write({'type': 'phase', 'phase': 'recorded_goal_startup', **result})
    return executor, result


def _validated_block(item: dict, scene):
    """Validate every 14+2 row independently; never clip model predictions."""
    if not isinstance(item, dict):
        raise ValueError('inference result must be a dictionary')
    for key in ('request_index', 'sim_time_s', 'return_monotonic_ns',
                'action_values_rad', 'row_valid'):
        if key not in item:
            raise ValueError(f'inference result missing {key}')
    request_index = item['request_index']
    obs_sim = item['sim_time_s']
    if not isinstance(request_index, int) or request_index < 0:
        raise ValueError('invalid inference request index')
    if not isinstance(obs_sim, (int, float)) or not math.isfinite(obs_sim):
        raise ValueError('invalid inference observation time')
    if not isinstance(item['return_monotonic_ns'], int):
        raise ValueError('invalid inference return monotonic time')
    values = np.asarray(item['action_values_rad'], dtype=float)
    if values.shape != (16, 16):
        raise ValueError(f'inference action shape {values.shape}, expected (16,16)')
    advertised = item['row_valid']
    if not isinstance(advertised, (list, tuple)) or len(advertised) != 16 or not all(
            isinstance(value, bool) for value in advertised):
        raise ValueError('inference row_valid must be 16 booleans')
    open_q = float(scene.config['gripper_open_joint_rad'])
    closed_q = float(scene.config['gripper_closed_joint_rad'])
    lower = np.concatenate([scene.lower, [open_q, open_q]])
    upper = np.concatenate([scene.upper, [closed_q, closed_q]])
    finite = np.isfinite(values).all(axis=1)
    in_range = np.zeros(16, bool)
    in_range[finite] = np.logical_and(
        values[finite] >= lower[None, :],
        values[finite] <= upper[None, :]).all(axis=1)
    valid = tuple(bool(advertised[i] and finite[i] and in_range[i])
                  for i in range(16))
    return {'request_index': request_index, 'obs_sim_s': float(obs_sim),
            'return_monotonic_ns': item['return_monotonic_ns'],
            'values': values, 'valid': valid,
            'lower': lower, 'upper': upper,
            'worker_violations': item.get('violations', []),
            'advertised_valid_rows': int(sum(advertised)),
            'validated_valid_rows': int(sum(valid)),
            'nonfinite_rows': int((~finite).sum()),
            'out_of_range_rows': int((finite & ~in_range).sum())}


def _invalid_row_detail(block: dict, index: int) -> dict:
    row = block['values'][index]
    invalid = np.where(~np.isfinite(row) | (row < block['lower']) |
                       (row > block['upper']))[0]
    if invalid.size:
        joint = int(invalid[0])
        return {'component': ('left_arm' if joint < 7 else
                              'right_arm' if joint < 14 else
                              'left_gripper' if joint == 14 else 'right_gripper'),
                'index': joint,
                'value_rad': float(row[joint]) if math.isfinite(row[joint]) else None,
                'lower_rad': float(block['lower'][joint]),
                'upper_rad': float(block['upper'][joint]),
                'reason': 'nonfinite' if not math.isfinite(row[joint]) else
                          'below' if row[joint] < block['lower'][joint] else 'above'}
    return {'reason': 'worker_rejected_row',
            'worker_violations': block['worker_violations'][:4]}


def _contact_brief(scene) -> list[dict]:
    contacts = []
    for item in scene.last_contacts[:24]:
        contacts.append({key: item.get(key) for key in
                         ('category', 'geoms', 'bodies', 'distance_m',
                          'normal_force_N', 'force_N') if key in item})
    return contacts


def run_model_closed_loop(controller, bridge, output_dir: Path, *,
                          raw_path: Path, episode_path: Path,
                          wall_started_ns: int | None = None,
                          max_sim_s: float = MAX_SIM_S,
                          max_wall_s: float = MAX_WALL_S) -> dict:
    """Run one bounded real-time model trial; return detailed physical result.

    The caller performs the local-tunnel preflight before loading MuJoCo.
    `bridge` owns the single remote request worker and exposes start(),
    offer_rendered(), poll_result(), status(), close().
    """
    if not 3.71 <= max_sim_s <= MAX_SIM_S or not 30 <= max_wall_s <= MAX_WALL_S:
        raise ValueError('model trial bounds exceed 30 simulated / 180 real seconds')
    scene = controller.scene
    if not (math.isclose(scene.control_dt, .01, abs_tol=1e-10) and
            math.isclose(scene.physics_dt, .002, abs_tol=1e-10) and scene.steps == 5):
        raise ValueError('model trial requires 100 Hz control / 500 Hz physics')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    events = _BoundedEvents(output_dir / 'events.jsonl')
    wall_started_ns = time.monotonic_ns() if wall_started_ns is None else wall_started_ns
    internal_wall_ns = wall_started_ns + int(min(max_wall_s - 20, INTERNAL_WALL_S) * 1e9)
    if internal_wall_ns <= time.monotonic_ns():
        raise TimeoutError('wall budget consumed before model trial')
    camera = None
    pacer = None
    camera_started = bridge_started = False
    stopped_by_signal = [None]
    old_handlers = {}
    def signal_stop(signum, _frame):
        stopped_by_signal[0] = signum
    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, signal_stop)
    stop_reason = None
    startup = None
    warmup = None
    model_start_sim_s = None
    model_start_ns = None
    first_model_action_sim_s = None
    control_cycles = accepted_actions = rejected_rows = 0
    stale_blocks = invalid_blocks = 0
    no_usable_since_ns = None
    scheduler = BlockScheduler(period_s=ACTION_DT_S, rows=16)
    block = None  # only for detailed diagnostics; scheduler owns timing
    policy = None
    task = TaskEvidence(scene)
    control_ms = []
    reason_counts = Counter()
    max_left_tcp_move_m = 0.0
    max_right_joint_move_rad = 0.0
    first_tcp = None
    first_right_q = None
    first_bottle_qpos = None
    video_result = None
    bridge_result = None
    try:
        preroll_executor, startup = _strict_preroll(
            controller, raw_path, episode_path, events, internal_wall_ns)
        camera = CameraCapture(
            scene.model, output_dir / 'video',
            metadata={'task_description': bridge.task_description,
                      'input_source': 'model_closed_loop_B_trial',
                      'scene_sha256': scene.metadata['scene_sha256'],
                      'config_sha256': scene.metadata['config_sha256'],
                      'camera_rigs': scene.metadata['camera_rigs'],
                      'startup_phase': 'recorded_goal_startup_not_model_control',
                      'startup_cycles': startup['cycles'],
                      'action_semantics': 'predicted 14+2 pre-compensation absolute targets in rad; model event log is authoritative'},
            preview_port=8768, episode_max_s=max_wall_s,
            episode_max_bytes=128 * 1024 * 1024,
            session_max_bytes=128 * 1024 * 1024, max_episodes=1,
            on_frame=bridge.offer_rendered)
        bridge.start()
        bridge_started = True
        camera.start()
        camera_started = True
        if not camera.toggle_recording():
            raise RuntimeError('could not request bounded camera recording')
        record_wait_deadline = min(internal_wall_ns, time.monotonic_ns() + 2_000_000_000)
        while not camera.status()['recording_path']:
            if stopped_by_signal[0] is not None:
                raise InterruptedError(f'signal {stopped_by_signal[0]} before recording')
            if time.monotonic_ns() >= record_wait_deadline:
                raise TimeoutError('camera recording did not start in 2 seconds')
            time.sleep(.01)
        events.write({'type': 'phase', 'phase': 'warmup_hold',
                      'sim_time_s': float(scene.data.time),
                      'video_path': camera.status()['recording_path'],
                      'model_execution_enabled': False})
        pacer = _Pacer()
        warmup_started_ns = time.monotonic_ns()
        while warmup is None:
            if stopped_by_signal[0] is not None:
                raise InterruptedError(f'signal {stopped_by_signal[0]} during warmup')
            if time.monotonic_ns() >= internal_wall_ns or (
                    time.monotonic_ns() - warmup_started_ns) * 1e-9 >= WARMUP_WAIT_S:
                raise TimeoutError('model warmup response not received within 12 seconds')
            if scene.data.time + scene.control_dt > max_sim_s + 1e-9:
                raise TimeoutError('simulation bound reached during model warmup')
            now_ns = pacer.next()
            before = float(scene.data.time)
            preroll_executor.tick(now_ns)  # stopped, no model action
            camera.offer(scene.data, cycle_index=round(scene.data.time / scene.control_dt),
                         control_started_ns=now_ns, sim_time_before_s=before)
            item = bridge.poll_result()
            if item is not None:
                if item.get('request_index') != 0 or item.get('warmup') is not True:
                    raise RuntimeError('first model response was not the disabled warmup')
                if item.get('execution_enabled') is not False:
                    raise RuntimeError('warmup response was not marked execution-disabled')
                if item.get('status') in ('request_error', 'invalid_observation'):
                    raise RuntimeError(f'model warmup transport/observation failed: {item.get("status")}')
                warmup = {'request_index': 0,
                          'response_status': item.get('status'),
                          'observation_sim_time_s': item.get('sim_time_s'),
                          'return_monotonic_ns': item.get('return_monotonic_ns'),
                          'sim_time_after_s': float(scene.data.time),
                          'model_execution_enabled': False}
                events.write({'type': 'phase', 'phase': 'warmup_complete', **warmup})
            if controller.fault is not None:
                raise RuntimeError(f'physical fault during warmup: {controller.fault}')
            status = camera.status()
            if status.get('last_error') and not str(status['last_error']).startswith('preview unavailable:'):
                raise RuntimeError('camera: ' + status['last_error'])
        bridge.activate_after_warmup()
        model_start_ns = time.monotonic_ns()
        model_start_sim_s = float(scene.data.time)
        first_tcp = scene.flange('left')[:3, 3].copy()
        first_right_q = scene.arm_qpos()[7:].copy()
        first_bottle_qpos = scene.data.qpos[
            scene.bottle_qpos_id:scene.bottle_qpos_id + 7].copy()
        no_usable_since_ns = model_start_ns
        events.write({'type': 'phase', 'phase': 'model_control_start',
                      'sim_time_s': model_start_sim_s,
                      'monotonic_ns': model_start_ns,
                      'left_enabled_after_first_valid_action': True,
                      'right_enabled': False,
                      'action_valid_s': .12, 'action_sample_period_s': ACTION_DT_S})
        while True:
            if stopped_by_signal[0] is not None:
                stop_reason = f'signal_{stopped_by_signal[0]}'
                break
            if time.monotonic_ns() >= internal_wall_ns:
                stop_reason = 'internal_wall_deadline_150s_reserving_cleanup'
                break
            if scene.data.time + scene.control_dt > max_sim_s + 1e-9 or (
                    round(scene.data.time / scene.control_dt) >= MAX_CYCLES):
                stop_reason = 'maximum_30s_simulation_time'
                break
            now_ns = pacer.next()
            before = float(scene.data.time)
            item = bridge.poll_result()
            if item is not None:
                if item.get('warmup') is True or item.get('execution_enabled') is not True:
                    invalid_blocks += 1
                    events.write({'type': 'block_rejected',
                                  'reason': 'response_not_execution_enabled',
                                  'request_index': item.get('request_index'),
                                  'sim_time_s': before})
                else:
                    try:
                        candidate = _validated_block(item, scene)
                    except (TypeError, ValueError) as exc:
                        invalid_blocks += 1
                        events.write({'type': 'block_rejected',
                                      'reason': str(exc),
                                      'request_index': item.get('request_index'),
                                      'sim_time_s': before})
                    else:
                        if candidate['obs_sim_s'] < model_start_sim_s - 1e-8:
                            stale_blocks += 1
                            events.write({'type': 'block_rejected',
                                          'reason': 'pre-enable observation',
                                          'request_index': candidate['request_index'],
                                          'observation_sim_time_s': candidate['obs_sim_s'],
                                          'sim_time_s': before})
                        else:
                            accepted_block = scheduler.offer({
                                'request_index': candidate['request_index'],
                                'sim_time_s': candidate['obs_sim_s'],
                                'return_monotonic_ns': candidate['return_monotonic_ns'],
                                'action_values_rad': candidate['values'].tolist(),
                                'row_valid': list(candidate['valid'])})
                            if not accepted_block:
                                stale_blocks += 1
                                events.write({'type': 'block_rejected',
                                              'reason': 'out_of_order_result',
                                              'request_index': candidate['request_index'],
                                              'sim_time_s': before})
                            else:
                                block = candidate  # detail only, not scheduling state
                                events.write({'type': 'block_received',
                                              'request_index': candidate['request_index'],
                                              'observation_sim_time_s': candidate['obs_sim_s'],
                                              'return_monotonic_ns': candidate['return_monotonic_ns'],
                                              'validated_valid_rows': candidate['validated_valid_rows'],
                                              'nonfinite_rows': candidate['nonfinite_rows'],
                                              'out_of_range_rows': candidate['out_of_range_rows']})
            selected = None
            decision = scheduler.choose(before)
            row_id = ((decision.request_index, decision.row_index)
                      if decision.request_index is not None and
                      decision.row_index is not None else None)
            if decision.reason == 'invalid_row':
                rejected_rows += 1
                events.write({'type': 'action_rejected',
                              'reason': 'nonfinite_or_outside_precomp_goal_range',
                              'detail': _invalid_row_detail(block, decision.row_index),
                              'request_index': decision.request_index,
                              'action_step': decision.row_index,
                              'nominal_start_sim_time_s': decision.nominal_start_sim_time_s,
                              'sim_time_s': before})
                if policy is not None and policy.status['left'] == 'following':
                    policy.stop()  # fixed measured hold, finger target preserved
            elif decision.reason == 'ready':
                row = np.asarray(decision.action_values_rad, dtype=float)
                if (row.shape != (16,) or not np.isfinite(row).all() or
                        np.any(row < block['lower']) or
                        np.any(row > block['upper'])):
                    rejected_rows += 1
                    events.write({'type': 'action_rejected',
                                  'reason': 'final_row_range_check_failed',
                                  'detail': _invalid_row_detail(block, decision.row_index),
                                  'request_index': decision.request_index,
                                  'action_step': decision.row_index,
                                  'sim_time_s': before})
                    if policy is not None and policy.status['left'] == 'following':
                        policy.stop()
                else:
                    candidate_action = PolicyAction(row[:14].copy(), row[14:16].copy())
                    if policy is None:
                        policy = PolicyExecutor(controller, enabled_sides=('left',),
                                                action_valid_s=.12)
                        policy.begin(now_ns)
                    elif policy.status['left'] not in ('takeover', 'following'):
                        policy.begin(now_ns)
                    if policy.submit(candidate_action, now_ns):
                        selected = candidate_action
                        accepted_actions += 1
                        no_usable_since_ns = now_ns
                        if first_model_action_sim_s is None:
                            first_model_action_sim_s = before
                        events.write({'type': 'action_accepted',
                                      'request_index': decision.request_index,
                                      'action_step': decision.row_index,
                                      'observation_sim_time_s': block['obs_sim_s'],
                                      'nominal_start_sim_time_s': decision.nominal_start_sim_time_s,
                                      'nominal_end_sim_time_s': decision.nominal_end_sim_time_s,
                                      'sim_time_s': before,
                                      'target_rad': row.tolist()})
                    else:
                        rejected_rows += 1
                        events.write({'type': 'action_rejected',
                                      'reason': policy.last_reject_reason,
                                      'request_index': decision.request_index,
                                      'action_step': decision.row_index,
                                      'sim_time_s': before})
            active_executor = policy if policy is not None else preroll_executor
            tick_start_ns = time.monotonic_ns()
            info = active_executor.tick(now_ns)
            control_ms.append((time.monotonic_ns() - tick_start_ns) * 1e-6)
            control_cycles += 1
            reason_counts[info.get('reason', 'unknown')] += 1
            camera.offer(scene.data, cycle_index=round(scene.data.time / scene.control_dt),
                         control_started_ns=now_ns, sim_time_before_s=before,
                         fault_active=controller.fault is not None,
                         state={'policy_status': active_executor.status.copy()},
                         action={'model_phase': True, 'request_index':
                                 decision.request_index,
                                 'action_step': row_id[1] if row_id else None,
                                 'schedule_reason': decision.reason,
                                 'accepted_goal_rad': selected.arm_goal_rad.tolist() +
                                  selected.gripper_goal_rad.tolist() if selected is not None else None})
            left_tcp = scene.flange('left')[:3, 3].copy()
            max_left_tcp_move_m = max(max_left_tcp_move_m,
                                      float(np.linalg.norm(left_tcp - first_tcp)))
            max_right_joint_move_rad = max(max_right_joint_move_rad,
                float(np.max(np.abs(scene.arm_qpos()[7:] - first_right_q))))
            bottle_xy = scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id + 2].copy()
            bottom = _bottom_clearance(scene, scene.data)
            task.add(float(scene.data.time), bottle_xy, bottom,
                     scene.last_contacts, active_executor.finger_hold)
            events.write({'type': 'control_cycle', 'phase': 'model_control',
                          'cycle_index': round(scene.data.time / scene.control_dt),
                          'sim_time_before_s': before,
                          'sim_time_after_s': float(scene.data.time),
                          'monotonic_ns': now_ns,
                          'request_index': decision.request_index,
                          'action_step': row_id[1] if row_id else None,
                          'schedule_reason': decision.reason,
                          'policy_status': active_executor.status.copy(),
                          'policy_reason': info.get('reason'),
                          'policy_reject_reason': active_executor.last_reject_reason,
                          'left_tcp_xyz_m': left_tcp.tolist(),
                          'right_tcp_xyz_m': scene.flange('right')[:3, 3].tolist(),
                          'arm_qpos_rad': scene.arm_qpos().tolist(),
                          'arm_ctrl_rad': scene.arm_ctrl().tolist(),
                          'finger_actual_rad': [float(scene.gripper_actual(s))
                                                for s in ('left', 'right')],
                          'finger_goal_rad': [float(active_executor.finger_hold[s])
                                              for s in ('left', 'right')],
                          'bottle_qpos': scene.data.qpos[
                              scene.bottle_qpos_id:scene.bottle_qpos_id + 7].tolist(),
                          'bottle_bottom_clearance_m': bottom,
                          'contacts': _contact_brief(scene),
                          'control_ms': control_ms[-1]})
            if controller.fault is not None:
                stop_reason = 'physical_fault: ' + str(controller.fault)
                break
            if policy is not None and policy.status['left'] in ('expired', 'invalid', 'fault'):
                stop_reason = 'policy_' + policy.status['left'] + ': ' + str(
                    policy.last_reject_reason)
                break
            if now_ns - no_usable_since_ns >= int(NO_USABLE_ACTION_S * 1e9):
                stop_reason = 'no_usable_model_action_for_2s'
                break
            child_rc = bridge.child_returncode
            if child_rc is not None and child_rc != 0:
                stop_reason = f'inference_worker_exited_{child_rc}'
                break
            if control_cycles % 100 == 0:
                bridge_status = bridge.status()  # bounded, low-frequency diagnostics
                if bridge_status.get('last_error'):
                    stop_reason = 'inference_bridge_error: ' + str(bridge_status['last_error'])
                    break
        if policy is not None and controller.fault is None:
            policy.stop()
        events.write({'type': 'phase', 'phase': 'model_control_stop',
                      'reason': stop_reason, 'sim_time_s': float(scene.data.time),
                      'monotonic_ns': time.monotonic_ns()})
    except Exception as exc:
        stop_reason = f'error_{type(exc).__name__}: {exc}'
        try:
            events.write({'type': 'phase', 'phase': 'aborted',
                          'reason': stop_reason, 'sim_time_s': float(scene.data.time)})
        except Exception:
            pass
    finally:
        if camera_started:
            try:
                video_result = {'closed': bool(camera.close(timeout_s=15)),
                                **camera.status()}
            except Exception as exc:
                video_result = {'closed': False,
                                'error': f'{type(exc).__name__}: {exc}'}
        if bridge_started:
            try:
                bridge_result = bridge.close(timeout_s=8)
            except Exception as exc:
                bridge_result = {'error': f'{type(exc).__name__}: {exc}'}
        for signum, prior in old_handlers.items():
            signal.signal(signum, prior)
        events.close()
    if video_result is not None and not video_result.get('closed'):
        stop_reason = f'{stop_reason};camera_shutdown_incomplete'
    result = {'kind': 'bounded_B_model_closed_loop',
              'model_execution_only_in_mujoco': True,
              'pico_input_used': False, 'scene_path': str(scene.scene_path),
              'scene_sha256': scene.metadata['scene_sha256'],
              'config_sha256': scene.metadata['config_sha256'],
              'startup': startup, 'warmup': warmup,
              'model_start_sim_time_s': model_start_sim_s,
              'first_model_action_sim_time_s': first_model_action_sim_s,
              'model_end_sim_time_s': float(scene.data.time),
              'model_control_sim_duration_s': (
                  float(scene.data.time) - model_start_sim_s
                  if model_start_sim_s is not None else 0.0),
              'total_sim_duration_s': float(scene.data.time),
              'total_wall_duration_s': (time.monotonic_ns() - wall_started_ns) * 1e-9,
              'max_sim_s': max_sim_s, 'max_wall_s': max_wall_s,
              'stop_reason': stop_reason,
              'accepted_actions': accepted_actions,
              'rejected_action_rows': rejected_rows,
              'invalid_blocks': invalid_blocks,
              'stale_blocks': stale_blocks,
              'expired_rows': scheduler.snapshot()['counters'].get('expired_rows', 0),
              'action_block_scheduler': scheduler.snapshot(),
              'model_control_cycles': control_cycles,
              'left_tcp_max_displacement_m': max_left_tcp_move_m,
              'left_tcp_start_xyz_m': first_tcp.tolist() if first_tcp is not None else None,
              'left_tcp_end_xyz_m': (scene.flange('left')[:3, 3].tolist()
                                     if first_tcp is not None else None),
              'bottle_start_qpos': (first_bottle_qpos.tolist()
                                    if first_bottle_qpos is not None else None),
              'bottle_end_qpos': (scene.data.qpos[
                  scene.bottle_qpos_id:scene.bottle_qpos_id + 7].tolist()
                  if first_bottle_qpos is not None else None),
              'final_physical_state': {
                  'full_qpos': scene.data.qpos.tolist(),
                  'full_qvel': scene.data.qvel.tolist(),
                  'full_ctrl': scene.data.ctrl.tolist(),
                  'left_tcp_world': (scene.flange('left').tolist()
                                     if first_tcp is not None else None),
                  'right_tcp_world': (scene.flange('right').tolist()
                                      if first_tcp is not None else None),
                  'bottle_bottom_clearance_m': (_bottom_clearance(scene, scene.data)
                                                if first_bottle_qpos is not None else None),
                  'last_contacts': _contact_brief(scene)},
              'right_arm_max_joint_displacement_rad': max_right_joint_move_rad,
              'task_evidence': task.result() if model_start_sim_s is not None else None,
              'control_cycle_ms': {
                  'max': max(control_ms) if control_ms else None,
                  'median': statistics.median(control_ms) if control_ms else None,
                  'p95': float(np.percentile(control_ms, 95)) if control_ms else None},
              'scheduler_timing': {
                  'late_control_ticks_ge_10ms': pacer.overruns if pacer is not None else None,
                  'max_tick_start_late_ms': (pacer.max_control_late_ms
                                             if pacer is not None else None)},
              'controller_reasons': dict(reason_counts),
              'camera': video_result, 'inference': bridge_result,
              'video_finalized': bool(video_result and video_result.get('closed') and
                                      video_result.get('last_episode_path')),
              'events_path': str(output_dir / 'events.jsonl'),
              'fixed_view_video': (
                  str(Path(video_result['last_episode_path']) / 'cam_high.avi')
                  if video_result and video_result.get('last_episode_path') else None)}
    (output_dir / 'summary.json').write_text(json.dumps(
        result, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8')
    return result
