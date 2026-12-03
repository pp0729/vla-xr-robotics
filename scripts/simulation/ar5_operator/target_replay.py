"""Bounded headless replay of recorded pre-compensation AR5 goals.

The SDK replay remains separate.  This module never sends a recorded final
MuJoCo ctrl to the model: accepted joint and gripper references enter the
existing DualOperator servo, contact controller and physical safety path.
"""
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .controller import TargetReplayCommand
from .records import safe_emit


SIDES = ('left', 'right')


def _array(value, shape, label):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label}: missing or nonnumeric value') from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{label}: expected finite shape {shape}, got {array.shape}')
    return array


def _required(item, key, label):
    if not isinstance(item, dict) or key not in item:
        raise ValueError(f'{label}: missing {key}')
    return item[key]


def _load_episode(episode, scene):
    episode = Path(episode).resolve()
    metadata = json.loads((episode / 'metadata.json').read_text(encoding='utf-8'))
    summary = json.loads((episode / 'summary.json').read_text(encoding='utf-8'))
    if metadata.get('scene_sha256') != scene.metadata['scene_sha256']:
        raise ValueError('camera episode scene hash differs from loaded B scene')
    if metadata.get('config_sha256') != scene.metadata['config_sha256']:
        raise ValueError('camera episode config hash differs from loaded B config')
    if Path(metadata['source_scene']).resolve() != scene.scene_path.resolve():
        raise ValueError('camera episode source_scene differs from loaded B scene')
    if metadata.get('input_source') != 'xrobotoolkit_sdk_live':
        raise ValueError('camera episode is not a live SDK capture')
    frames = []
    with (episode / 'frames.jsonl').open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            item = json.loads(line)
            if item.get('type') != 'frame' or item.get('episode') != metadata['episode']:
                raise ValueError(f'camera frame {line_number}: wrong episode/type')
            if item.get('frame') != line_number - 1:
                raise ValueError(f'camera frame {line_number}: noncontinuous frame index')
            cycle = _required(item, 'cycle_index', f'camera frame {line_number}')
            sim_time = _required(item, 'sim_time_s', f'camera frame {line_number}')
            if not isinstance(cycle, int) or cycle <= 0 or not math.isfinite(sim_time):
                raise ValueError(f'camera frame {line_number}: invalid cycle/time')
            if frames and cycle <= frames[-1][0]:
                raise ValueError(f'camera frame {line_number}: nonincreasing cycle')
            frames.append((cycle, float(sim_time)))
    if len(frames) != summary.get('frames_per_camera') or len(frames) < 2:
        raise ValueError('camera frame count differs from episode summary')
    return episode, metadata, frames


def _read_cycle(item, line_number, cycle, scene):
    label = f'raw log line {line_number} cycle {cycle}'
    control = _required(item, 'control', label)
    modes = _required(control, 'modes', label)
    goals = _required(item, 'accepted_goal_q_rad', label)
    grippers = _required(item, 'gripper', label)
    arm = {side: _array(_required(goals, side, label), (7,),
                        f'{label} {side} accepted_goal_q_rad') for side in SIDES}
    finger = {side: float(_required(_required(grippers, side, label),
                                    'accepted_target_rad', label)) for side in SIDES}
    if not all(math.isfinite(v) for v in finger.values()):
        raise ValueError(f'{label}: nonfinite gripper target')
    source_modes = {side: _required(modes, side, label) for side in SIDES}
    stamp = _required(item, 'monotonic_ns', label)
    sim_time = _required(control, 'physics_time_s', label)
    if not isinstance(stamp, int) or not math.isfinite(sim_time):
        raise ValueError(f'{label}: invalid monotonic/simulation time')
    qpos = _array(_required(item, 'qpos_full_mixed', label),
                  (scene.model.nq,), f'{label} physical qpos')
    qvel = _array(_required(item, 'qvel_full_mixed', label),
                  (scene.model.nv,), f'{label} physical qvel')
    ctrl = _array(_required(item, 'ctrl_rad', label),
                  (scene.model.nu,), f'{label} final ctrl')
    tcp = {side: _array(_required(_required(item, 'actual_tcp_world', label),
                                   side, label), (4, 4), f'{label} {side} TCP')
           for side in SIDES}
    contacts = _required(item, 'contacts', label)
    if not isinstance(contacts, list):
        raise ValueError(f'{label}: contacts must be a list')
    command = TargetReplayCommand(arm, finger, source_modes, cycle)
    return {'command': command, 'stamp_ns': stamp, 'sim_time_s': float(sim_time),
            'qpos': qpos, 'qvel': qvel, 'ctrl': ctrl, 'tcp': tcp,
            'contacts': contacts, 'fault': item.get('fault'),
            'reason': control.get('reason')}


def _bottom_clearance(scene, data):
    gid = scene.model.geom('bottle_body').id
    geom = data.geom(gid)
    normal_z = float(geom.xmat.reshape(3, 3)[2, 2])
    radius, half_height = (float(x) for x in scene.model.geom_size[gid, :2])
    bottom = (float(geom.xpos[2]) - half_height * abs(normal_z) -
              radius * math.sqrt(max(0., 1. - normal_z * normal_z)))
    return bottom - float(scene.config['temporary_table_top_z_m'])


class TaskEvidence:
    """Observe physical task stages without changing any control decision."""
    def __init__(self, scene):
        self.scene = scene
        self.first_bilateral_s = None
        self.grasp_side = None
        self.first_lift_s = None
        self.first_plate_support_s = None
        self.first_full_open_command_s = None
        self.first_release_s = None
        self.max_bottom_clearance_m = -math.inf
        self.max_lifted_xy_travel_m = 0.0
        self.lift_xy = None
        self.lifted_cycles = 0
        self.longest_lifted_run_cycles = 0
        self.current_lifted_run_cycles = 0
        self.danger_cycles = 0
        self.support_tail = deque(maxlen=50)
        self.last_bottle_xy = None

    def add(self, sim_time, bottle_xy, bottom, contacts, gripper_targets):
        def pair(contact, name):
            geoms = contact.get('geoms', [])
            return 'bottle_body' in geoms and any(name in geom for geom in geoms)
        bilateral_side = next((side for side in SIDES if all(
            any(pair(c, f'{side}_{kind}_finger_pad_') or pair(c, f'{side}_{kind}_finger_solid_3_') for c in contacts)
            for kind in ('narrow', 'wide'))), None)
        bilateral = bilateral_side is not None
        table = any('temporary_table_top' in c.get('geoms', []) and
                    any(g.startswith('bottle_') for g in c.get('geoms', []))
                    for c in contacts)
        any_plate_contact = any(any(g.startswith('plate_') for g in c.get('geoms', [])) and
                    any(g.startswith('bottle_') for g in c.get('geoms', []))
                    for c in contacts)
        support_names = self.scene.config.get('plate', {}).get('support_geom_names')
        plate = (any('bottle_body' in c.get('geoms', []) and
                     any(g in support_names for g in c.get('geoms', []))
                     for c in contacts) if support_names else any_plate_contact)
        pad = any(any(('_finger_pad_' in g or '_finger_solid_3_' in g) for g in c.get('geoms', [])) and
                  any(g.startswith('bottle_') for g in c.get('geoms', []))
                  for c in contacts)
        if any(c.get('category') == 'danger' for c in contacts):
            self.danger_cycles += 1
        if bilateral and self.first_bilateral_s is None:
            self.first_bilateral_s = sim_time
            self.grasp_side = bilateral_side
        lifted = bottom >= 0.05 and not (table or any_plate_contact)
        if lifted:
            self.lifted_cycles += 1
            self.current_lifted_run_cycles += 1
            if self.first_lift_s is None:
                self.first_lift_s = sim_time
                self.lift_xy = bottle_xy.copy()
            self.max_lifted_xy_travel_m = max(self.max_lifted_xy_travel_m,
                float(np.linalg.norm(bottle_xy - self.lift_xy)))
        else:
            self.longest_lifted_run_cycles = max(self.longest_lifted_run_cycles,
                                                  self.current_lifted_run_cycles)
            self.current_lifted_run_cycles = 0
        if self.first_lift_s is not None and plate and self.first_plate_support_s is None:
            self.first_plate_support_s = sim_time
        open_q = float(self.scene.config['gripper_open_joint_rad'])
        if (self.first_bilateral_s is not None and self.grasp_side is not None and
                gripper_targets[self.grasp_side] <= open_q + 0.10 and
                self.first_full_open_command_s is None):
            self.first_full_open_command_s = sim_time
        if (self.first_plate_support_s is not None and plate and not pad and
                self.grasp_side is not None and
                gripper_targets[self.grasp_side] <= open_q + 0.10 and
                self.first_release_s is None):
            self.first_release_s = sim_time
        self.max_bottom_clearance_m = max(self.max_bottom_clearance_m, bottom)
        self.support_tail.append(plate)
        self.last_bottle_xy = bottle_xy.copy()

    def result(self):
        self.longest_lifted_run_cycles = max(self.longest_lifted_run_cycles,
                                              self.current_lifted_run_cycles)
        plate_xy = (self.scene.plate_pose()[:2] if hasattr(self.scene,'plate_pose') else
                    np.asarray(self.scene.config['plate_center_xyz_m'][:2], float))
        plate_fraction = (sum(self.support_tail) / len(self.support_tail)
                          if self.support_tail else 0.0)
        offset = (float(np.linalg.norm(self.last_bottle_xy - plate_xy))
                  if self.last_bottle_xy is not None else None)
        stages = {'bilateral_body_contact': self.first_bilateral_s is not None,
                  'lift_50mm_without_support': self.first_lift_s is not None,
                  'transport_50mm_xy_while_lifted': self.max_lifted_xy_travel_m >= 0.05,
                  'plate_support_after_lift': self.first_plate_support_s is not None,
                  'release_on_plate': self.first_release_s is not None,
                  'final_plate_support_fraction_ge_90pct': plate_fraction >= 0.90,
                  'final_bottle_xy_within_40mm_of_plate': offset is not None and offset <= 0.04,
                  'no_danger_contacts': self.danger_cycles == 0}
        return {'stages': stages, 'complete': all(stages.values()),
                'evaluation_plate_center_xy_m':plate_xy.tolist(),
                'plate_support_geom_names': self.scene.config.get('plate', {}).get('support_geom_names'),
                'grasp_side': self.grasp_side,
                'first_bilateral_s': self.first_bilateral_s,
                'first_lift_s': self.first_lift_s,
                'first_plate_support_s': self.first_plate_support_s,
                'first_full_open_command_s': self.first_full_open_command_s,
                'first_release_s': self.first_release_s,
                'max_body_bottom_clearance_m': (self.max_bottom_clearance_m
                                                if math.isfinite(self.max_bottom_clearance_m)
                                                else None),
                'longest_lifted_without_support_s':
                    self.longest_lifted_run_cycles * self.scene.control_dt,
                'max_lifted_xy_travel_m': self.max_lifted_xy_travel_m,
                'final_plate_support_fraction_last_50_cycles': plate_fraction,
                'final_bottle_xy_plate_offset_m': offset,
                'danger_contact_cycles': self.danger_cycles}


def replay_targets(controller, raw_path, episode_path, rate_hz, output=None,
                   max_cycles=60_000, max_input_seconds=600.0):
    """Recompute 100 Hz actuation from saved references; 20 Hz mode holds samples."""
    if rate_hz not in (100, 20):
        raise ValueError('target replay rate must be 100 or 20 Hz')
    if max_cycles <= 0 or max_input_seconds <= 0:
        raise ValueError('target replay bounds must be positive')
    scene = controller.scene
    if not hasattr(scene, 'bottle_qpos_id'):
        raise ValueError('target replay requires the physical pick scene')
    episode, camera_meta, frames = _load_episode(episode_path, scene)
    first_frame_cycle, last_frame_cycle = frames[0][0], frames[-1][0]
    if last_frame_cycle > max_cycles or last_frame_cycle * scene.control_dt > max_input_seconds:
        raise ValueError('configured bounds do not cover the complete camera episode')
    frame_times = dict(frames)
    update_cycles = {cycle + 1 for cycle, _ in frames[:-1]}
    raw_path = Path(raw_path).resolve()
    controller.reset(require_release=False)
    initial = {'scene_time_s': float(scene.data.time),
               'full_qpos': scene.data.qpos.tolist(),
               'full_qvel': scene.data.qvel.tolist(),
               'full_ctrl': scene.data.ctrl.tolist(),
               'controller_last_rate': controller.last_rate.tolist(),
               'controller_gripper_body_hold': controller.gripper_body_hold.copy(),
               'source_pre_step_state_recorded': False,
               'restoration': 'scene/controller reset from matching B config; no mid-episode checkpoint'}
    source_task, replay_task = TaskEvidence(scene), TaskEvidence(scene)
    max_error = {key: 0.0 for key in ('arm_goal_rad','gripper_goal_rad',
        'held_vs_100hz_arm_goal_rad','held_vs_100hz_gripper_goal_rad',
        'arm_ctrl_rad','arm_qpos_rad','gripper_ctrl_rad','tcp_position_m',
        'bottle_origin_m','bottle_bottom_clearance_m')}
    first_fault = None
    reason_counts = Counter()
    source_reason_counts = Counter()
    step_ms = []
    first_stamp = previous_stamp = None
    held = None
    count = 0
    updates = 0
    first_cycle_errors = None
    raw_meta = None
    with raw_path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            item = json.loads(line)
            if raw_meta is None:
                if item.get('type') != 'metadata' or item.get('schema') != 6:
                    raise ValueError('raw log first line must be schema-6 metadata')
                raw_meta = item
                if raw_meta.get('scene_sha256') != scene.metadata['scene_sha256']:
                    raise ValueError('raw log scene hash differs from loaded B scene')
                if raw_meta.get('config') != scene.config:
                    raise ValueError('raw log config differs from loaded B config')
                canonical = json.dumps(scene.config, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=False).encode('utf-8')
                if hashlib.sha256(canonical).hexdigest() != camera_meta['config_sha256']:
                    raise ValueError('raw log B config differs from camera episode config hash')
                continue
            if item.get('type') == 'metadata':
                raise ValueError(f'raw log line {line_number}: unexpected segment metadata')
            if item.get('type') == 'reset':
                raise ValueError(f'raw log line {line_number}: reset requires an unavailable pre-step checkpoint')
            if item.get('type') != 'cycle':
                continue
            count += 1
            if count > last_frame_cycle:
                count -= 1
                break
            raw = _read_cycle(item, line_number, count, scene)
            if first_stamp is None:
                first_stamp = raw['stamp_ns']
            if previous_stamp is not None and raw['stamp_ns'] <= previous_stamp:
                raise ValueError(f'raw log line {line_number}: nonincreasing monotonic timestamp')
            previous_stamp = raw['stamp_ns']
            if raw['stamp_ns'] - first_stamp > max_input_seconds * 1e9:
                raise ValueError('raw log wall time exceeds replay bound')
            if abs(raw['sim_time_s'] - count * scene.control_dt) > 1e-5:
                raise ValueError(f'raw log cycle {count}: missing/reordered simulation interval')
            if count in frame_times and abs(raw['sim_time_s'] - frame_times[count]) > 1e-5:
                raise ValueError(f'camera frame at cycle {count}: simulation time mismatch')
            if rate_hz == 100 or count <= first_frame_cycle or count in update_cycles:
                held = raw['command']
                updates += 1
            if held is None:
                raise ValueError(f'cycle {count}: no valid held target')
            max_error['held_vs_100hz_arm_goal_rad'] = max(
                max_error['held_vs_100hz_arm_goal_rad'],
                max(float(np.max(np.abs(held.arm_goal_rad[s] -
                                        raw['command'].arm_goal_rad[s]))) for s in SIDES))
            max_error['held_vs_100hz_gripper_goal_rad'] = max(
                max_error['held_vs_100hz_gripper_goal_rad'],
                max(abs(held.gripper_goal_rad[s] - raw['command'].gripper_goal_rad[s])
                    for s in SIDES))
            start_ns = time.perf_counter_ns()
            info = controller.cycle(held, raw['stamp_ns'])
            step_ms.append((time.perf_counter_ns() - start_ns) * 1e-6)
            reason_counts[info['reason']] += 1
            source_reason_counts[raw['reason']] += 1
            arm_goal = np.concatenate([controller.arm[s].goal_q for s in SIDES])
            wanted_goal = np.concatenate([held.arm_goal_rad[s] for s in SIDES])
            max_error['arm_goal_rad'] = max(max_error['arm_goal_rad'],
                                             float(np.max(np.abs(arm_goal - wanted_goal))))
            max_error['gripper_goal_rad'] = max(max_error['gripper_goal_rad'],
                max(abs(controller.gripper_goal[s] - held.gripper_goal_rad[s]) for s in SIDES))
            max_error['arm_ctrl_rad'] = max(max_error['arm_ctrl_rad'],
                float(np.max(np.abs(scene.arm_ctrl() - raw['ctrl'][scene.arm_actuator_ids]))))
            max_error['arm_qpos_rad'] = max(max_error['arm_qpos_rad'],
                float(np.max(np.abs(scene.arm_qpos() - raw['qpos'][scene.arm_qpos_ids]))))
            max_error['gripper_ctrl_rad'] = max(max_error['gripper_ctrl_rad'],
                max(abs(scene.gripper_ctrl(s) - raw['ctrl'][scene.gripper_actuator_ids[s]])
                    for s in SIDES))
            max_error['tcp_position_m'] = max(max_error['tcp_position_m'],
                max(float(np.linalg.norm(scene.flange(s)[:3, 3] - raw['tcp'][s][:3, 3]))
                    for s in SIDES))
            replay_bottle = scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+3]
            source_bottle = raw['qpos'][scene.bottle_qpos_id:scene.bottle_qpos_id+3]
            max_error['bottle_origin_m'] = max(max_error['bottle_origin_m'],
                float(np.linalg.norm(replay_bottle - source_bottle)))
            if count >= first_frame_cycle:
                mujoco.mj_resetData(scene.model, scene.scratch)
                scene.scratch.qpos[:] = raw['qpos']
                scene.scratch.qvel[:] = raw['qvel']
                scene.scratch.ctrl[:] = raw['ctrl']
                mujoco.mj_forward(scene.model, scene.scratch)
                source_bottom = _bottom_clearance(scene, scene.scratch)
                source_task.add(raw['sim_time_s'], source_bottle[:2], source_bottom,
                                raw['contacts'], raw['command'].gripper_goal_rad)
                mujoco.mj_resetData(scene.model, scene.scratch)
                scene.scratch.qpos[:] = scene.data.qpos
                scene.scratch.qvel[:] = scene.data.qvel
                scene.scratch.ctrl[:] = scene.data.ctrl
                mujoco.mj_forward(scene.model, scene.scratch)
                replay_bottom = _bottom_clearance(scene, scene.scratch)
                replay_task.add(float(scene.data.time), replay_bottle[:2], replay_bottom,
                                scene.last_contacts, controller.gripper_goal)
                max_error['bottle_bottom_clearance_m'] = max(
                    max_error['bottle_bottom_clearance_m'], abs(replay_bottom-source_bottom))
            if count == 1:
                first_cycle_errors = {key: max_error[key] for key in
                    ('arm_ctrl_rad','arm_qpos_rad','gripper_ctrl_rad','tcp_position_m','bottle_origin_m')}
            if controller.fault is not None:
                first_fault = {'cycle': count, 'sim_time_s': float(scene.data.time),
                               'reason': controller.fault, 'event': info.get('fault_event')}
                break
    if raw_meta is None or count < first_frame_cycle:
        raise ValueError('raw log did not contain the complete pre-episode control prefix')
    expected_end = last_frame_cycle
    run_complete = count == expected_end and first_fault is None
    if not run_complete and first_fault is None:
        raise ValueError(f'raw log ended at cycle {count}, expected {expected_end}')
    source_result, replay_result = source_task.result(), replay_task.result()
    report = {
        'kind': 'precomp_target_replay', 'rate_hz': rate_hz,
        'source_raw_log': str(raw_path), 'source_camera_episode': str(episode),
        'source_scene_sha256': raw_meta['scene_sha256'],
        'source_config_sha256': camera_meta['config_sha256'],
        'input_semantics': '14 accepted absolute arm goal_q rad + 2 accepted gripper target rad; never final ctrl',
        'cycle_semantics': 'raw row N stores target used during its preceding 10ms physics interval and post-step state',
        'sampling_semantics': ('every original 100Hz target' if rate_hz == 100 else
            '100Hz pre-roll to first camera frame, then first raw 100Hz target after each 20Hz observation; hold until next observation'),
        'control_semantics': 'existing DualOperator arm servo, gravity offset, finger contact servo, motion/prediction checks and MuJoCo step',
        'initial_state': initial,
        'mid_episode_exact_restore_available': False,
        'missing_checkpoint_fields': ['MuJoCo integrator/warmstart at camera start',
            'controller servo last_rate and predicted brake state at camera start',
            'gripper contact-hold counters and takeover reference at camera start',
            'IK solver state at camera start'],
        'camera_first_cycle': first_frame_cycle, 'camera_last_cycle': last_frame_cycle,
        'source_cycles_executed': count, 'target_updates': updates,
        'episode_20hz_target_updates': (updates - first_frame_cycle
                                         if rate_hz == 20 else None),
        'pre_roll_100hz_cycles': min(count, first_frame_cycle),
        'run_complete_through_last_camera_frame': run_complete,
        'first_cycle_post_step_errors': first_cycle_errors,
        'max_source_replay_errors': max_error,
        'source_task': source_result, 'replay_task': replay_result,
        'replay_physical_task_complete': bool(run_complete and replay_result['complete']),
        'first_replay_fault': first_fault,
        'source_reasons': dict(source_reason_counts),
        'replay_reasons': dict(reason_counts),
        'control_cycle_ms': {'max': max(step_ms) if step_ms else None,
            'mean': float(np.mean(step_ms)) if step_ms else None,
            'p95': float(np.percentile(step_ms,95)) if step_ms else None},
        'no_model_training_or_policy_inference': True,
    }
    if output is not None:
        with Path(output).open('x', encoding='utf-8') as destination:
            json.dump(report, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write('\n')
    safe_emit('AR5_TARGET_REPLAY', report)
    return report
