"""Finite B-scene test of policy-owned modes using recorded 14+2 goals only."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .policy_executor import PolicyAction, PolicyExecutor
from .records import safe_emit
from .target_replay import TaskEvidence, _array, _bottom_clearance, _load_episode, _required


SIDES = ('left', 'right')


def _source_cycle(item, line_number, cycle, scene):
    """Read goals and comparison state; never inspect recorded control.modes."""
    label = f'raw line {line_number} cycle {cycle}'
    control = _required(item, 'control', label)
    goals = _required(item, 'accepted_goal_q_rad', label)
    grippers = _required(item, 'gripper', label)
    q = np.concatenate([_array(_required(goals, side, label), (7,), label)
                        for side in SIDES])
    finger = np.asarray([float(_required(_required(grippers, side, label),
                                         'accepted_target_rad', label))
                         for side in SIDES], float)
    if not np.isfinite(finger).all():
        raise ValueError(f'{label}: nonfinite finger target')
    stamp = _required(item, 'monotonic_ns', label)
    sim_time = _required(control, 'physics_time_s', label)
    if not isinstance(stamp, int) or not math.isfinite(sim_time):
        raise ValueError(f'{label}: invalid time')
    qpos = _array(_required(item, 'qpos_full_mixed', label),
                  (scene.model.nq,), f'{label} qpos')
    qvel = _array(_required(item, 'qvel_full_mixed', label),
                  (scene.model.nv,), f'{label} qvel')
    ctrl = _array(_required(item, 'ctrl_rad', label),
                  (scene.model.nu,), f'{label} ctrl')
    tcp = {side: _array(_required(_required(item, 'actual_tcp_world', label),
                                   side, label), (4, 4), f'{label} {side} tcp')
           for side in SIDES}
    contacts = _required(item, 'contacts', label)
    if not isinstance(contacts, list):
        raise ValueError(f'{label}: contacts must be a list')
    return {'action': PolicyAction(q, finger), 'stamp_ns': stamp,
            'sim_time_s': float(sim_time), 'qpos': qpos, 'qvel': qvel,
            'ctrl': ctrl, 'tcp': tcp, 'contacts': contacts}


def replay_policy_goals(controller, raw_path, episode_path, rate_hz, output=None,
                        max_cycles=60_000, max_input_seconds=600.0):
    if rate_hz not in (20, 100):
        raise ValueError('policy replay rate must be 20 or 100 Hz')
    scene = controller.scene
    episode, camera_meta, frames = _load_episode(episode_path, scene)
    first_frame, last_frame = frames[0][0], frames[-1][0]
    if last_frame > max_cycles or last_frame * scene.control_dt > max_input_seconds:
        raise ValueError('bounds do not cover the complete camera episode')
    frame_times = dict(frames)
    update_cycles = {cycle + 1 for cycle, _ in frames[:-1]}
    controller.reset(require_release=False)
    executor = PolicyExecutor(controller, enabled_sides=('left',), action_valid_s=0.12)
    executor.begin(0)
    initial = {'scene_time_s': float(scene.data.time),
               'full_qpos': scene.data.qpos.tolist(),
               'full_qvel': scene.data.qvel.tolist(),
               'full_ctrl': scene.data.ctrl.tolist(),
               'left_status': executor.status['left'],
               'right_status': executor.status['right']}
    raw_path = Path(raw_path).resolve()
    first_stamp = previous_stamp = None
    raw_meta = None
    count = updates = 0
    source_task, replay_task = TaskEvidence(scene), TaskEvidence(scene)
    source_bottle_max_delta = 0.0
    maximum = {name: 0.0 for name in ('held_vs_100hz_arm_goal_rad',
        'held_vs_100hz_gripper_goal_rad','arm_ctrl_rad','arm_qpos_rad',
        'gripper_ctrl_rad','tcp_position_m','bottle_origin_m',
        'bottle_bottom_clearance_m','right_arm_from_initial_rad',
        'left_ctrl_step_rad','right_ctrl_step_rad')}
    status_counts = Counter()
    reason_counts = Counter()
    first_fault = None
    step_ms = []
    held = None
    previous_ctrl = scene.arm_ctrl()
    with raw_path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            item = json.loads(line)
            if raw_meta is None:
                if item.get('type') != 'metadata' or item.get('schema') != 6:
                    raise ValueError('raw log must start with schema-6 metadata')
                raw_meta = item
                if raw_meta.get('scene_sha256') != scene.metadata['scene_sha256']:
                    raise ValueError('raw scene hash differs from B scene')
                if raw_meta.get('config') != scene.config:
                    raise ValueError('raw config differs from B config')
                canonical = json.dumps(scene.config,sort_keys=True,separators=(',', ':'),
                                       ensure_ascii=False).encode('utf-8')
                if hashlib.sha256(canonical).hexdigest() != camera_meta['config_sha256']:
                    raise ValueError('raw config hash differs from camera episode')
                continue
            if item.get('type') == 'reset':
                raise ValueError(f'raw line {line_number}: reset needs an unavailable checkpoint')
            if item.get('type') != 'cycle':
                continue
            count += 1
            if count > last_frame:
                count -= 1
                break
            raw = _source_cycle(item, line_number, count, scene)
            if first_stamp is None:
                first_stamp = raw['stamp_ns']
            if previous_stamp is not None and raw['stamp_ns'] <= previous_stamp:
                raise ValueError(f'raw cycle {count}: nonincreasing monotonic time')
            previous_stamp = raw['stamp_ns']
            if raw['stamp_ns'] - first_stamp > max_input_seconds * 1e9:
                raise ValueError('raw log elapsed time exceeds bound')
            if abs(raw['sim_time_s'] - count * scene.control_dt) > 1e-5:
                raise ValueError(f'raw cycle {count}: simulation interval missing/reordered')
            if count in frame_times and abs(raw['sim_time_s']-frame_times[count]) > 1e-5:
                raise ValueError(f'raw cycle {count}: camera frame time mismatch')
            if rate_hz == 100 or count <= first_frame or count in update_cycles:
                held = raw['action']
                updates += 1
                accepted = executor.submit(held, count * 10_000_000)
                if not accepted:
                    raise ValueError(f'policy rejected recorded action at cycle {count}: '
                                     f'{executor.last_reject_reason}')
            if held is None:
                raise ValueError(f'cycle {count}: no policy action')
            maximum['held_vs_100hz_arm_goal_rad'] = max(
                maximum['held_vs_100hz_arm_goal_rad'],
                float(np.max(np.abs(held.arm_goal_rad-raw['action'].arm_goal_rad))))
            maximum['held_vs_100hz_gripper_goal_rad'] = max(
                maximum['held_vs_100hz_gripper_goal_rad'],
                float(np.max(np.abs(held.gripper_goal_rad-raw['action'].gripper_goal_rad))))
            start_ns = time.perf_counter_ns()
            info = executor.tick(count * 10_000_000)
            step_ms.append((time.perf_counter_ns()-start_ns)*1e-6)
            reason_counts[info['reason']] += 1
            status_counts[executor.status['left']] += 1
            arm_ctrl = scene.arm_ctrl()
            maximum['left_ctrl_step_rad'] = max(maximum['left_ctrl_step_rad'],
                float(np.max(np.abs(arm_ctrl[:7]-previous_ctrl[:7]))))
            maximum['right_ctrl_step_rad'] = max(maximum['right_ctrl_step_rad'],
                float(np.max(np.abs(arm_ctrl[7:]-previous_ctrl[7:]))))
            previous_ctrl = arm_ctrl
            maximum['right_arm_from_initial_rad'] = max(
                maximum['right_arm_from_initial_rad'],
                float(np.max(np.abs(scene.arm_qpos()[7:]-scene.initial[7:]))))
            maximum['arm_ctrl_rad'] = max(maximum['arm_ctrl_rad'],
                float(np.max(np.abs(arm_ctrl-raw['ctrl'][scene.arm_actuator_ids]))))
            maximum['arm_qpos_rad'] = max(maximum['arm_qpos_rad'],
                float(np.max(np.abs(scene.arm_qpos()-raw['qpos'][scene.arm_qpos_ids]))))
            maximum['gripper_ctrl_rad'] = max(maximum['gripper_ctrl_rad'],
                max(abs(scene.gripper_ctrl(s)-raw['ctrl'][scene.gripper_actuator_ids[s]])
                    for s in SIDES))
            maximum['tcp_position_m'] = max(maximum['tcp_position_m'],
                max(float(np.linalg.norm(scene.flange(s)[:3, 3]-raw['tcp'][s][:3, 3]))
                    for s in SIDES))
            replay_bottle = scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+3]
            source_bottle = raw['qpos'][scene.bottle_qpos_id:scene.bottle_qpos_id+3]
            maximum['bottle_origin_m'] = max(maximum['bottle_origin_m'],
                float(np.linalg.norm(replay_bottle-source_bottle)))
            if count >= first_frame:
                mujoco.mj_resetData(scene.model,scene.scratch)
                scene.scratch.qpos[:] = raw['qpos']
                scene.scratch.qvel[:] = raw['qvel']
                scene.scratch.ctrl[:] = raw['ctrl']
                mujoco.mj_forward(scene.model,scene.scratch)
                source_bottom = _bottom_clearance(scene,scene.scratch)
                source_task.add(raw['sim_time_s'],source_bottle[:2],source_bottom,
                                raw['contacts'],{'left':float(raw['action'].gripper_goal_rad[0]),
                                                 'right':float(raw['action'].gripper_goal_rad[1])})
                mujoco.mj_resetData(scene.model,scene.scratch)
                scene.scratch.qpos[:] = scene.data.qpos
                scene.scratch.qvel[:] = scene.data.qvel
                scene.scratch.ctrl[:] = scene.data.ctrl
                mujoco.mj_forward(scene.model,scene.scratch)
                replay_bottom = _bottom_clearance(scene,scene.scratch)
                replay_task.add(float(scene.data.time),replay_bottle[:2],replay_bottom,
                                scene.last_contacts,executor.finger_hold)
                maximum['bottle_bottom_clearance_m'] = max(
                    maximum['bottle_bottom_clearance_m'],abs(replay_bottom-source_bottom))
            if controller.fault is not None:
                first_fault = {'cycle':count,'sim_time_s':float(scene.data.time),
                               'reason':controller.fault,'event':info.get('fault_event')}
                break
    if raw_meta is None or count < first_frame:
        raise ValueError('raw log lacks complete pre-episode control prefix')
    if count < last_frame and first_fault is None:
        raise ValueError(f'raw log ended at cycle {count}, expected {last_frame}')
    source_result,replay_result = source_task.result(),replay_task.result()
    complete = count == last_frame and first_fault is None
    report = {'kind':'independent_policy_goal_replay','rate_hz':rate_hz,
        'source_raw_log':str(raw_path),'source_episode':str(episode),
        'scene_sha256':raw_meta['scene_sha256'],
        'config_sha256':camera_meta['config_sha256'],
        'action_semantics':'left7+right7 accepted absolute joint goals; left/right accepted finger goals; rad',
        'source_control_modes_read_or_applied':False,
        'enable_contract':'left enabled from explicit strategy begin at t=0; right fixed physical hold',
        'clock_contract':'virtual monotonic 100Hz time; 20Hz action sampled at first control after each camera frame, held while servo/physics step',
        'action_valid_s':executor.valid_ns*1e-9,
        'initial':initial,'pre_roll_100hz_cycles':first_frame,
        'source_cycles_executed':count,'target_updates':updates,
        'episode_20hz_target_updates':updates-first_frame if rate_hz==20 else None,
        'complete_through_last_camera_frame':complete,
        'max_source_replay_errors':maximum,
        'source_task':source_result,'replay_task':replay_result,
        'replay_physical_task_complete':bool(complete and replay_result['complete']),
        'first_replay_fault':first_fault,
        'left_executor_status_cycles':dict(status_counts),
        'replay_reasons':dict(reason_counts),
        'control_cycle_ms':{'max':max(step_ms) if step_ms else None,
            'mean':float(np.mean(step_ms)) if step_ms else None,
            'p95':float(np.percentile(step_ms,95)) if step_ms else None},
        'right_hold_joint_limit_rad':0.020,
        'right_hold_pass':maximum['right_arm_from_initial_rad']<=0.020,
        'no_training_or_policy_model':True}
    if output is not None:
        with Path(output).open('x',encoding='utf-8') as destination:
            json.dump(report,destination,ensure_ascii=False,indent=2,allow_nan=False)
            destination.write('\n')
    safe_emit('AR5_POLICY_REPLAY',report)
    return report
