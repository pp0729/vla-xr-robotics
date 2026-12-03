#!/usr/bin/env python3
"""Finite, single-process camera/scene smoke for one derived AR5 variant.

Synthetic released hands exercise the real DualOperator physics path. No PICO,
GUI, grasp automation, or model regeneration is used. Run through the bounded
cgroup wrapper; each invocation loads only one variant.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import mujoco
import numpy as np
import placo

from check_ar5_tcp_fk import UrdfFK, error
from ar5_operator.camera_capture import CameraCapture, CAMERAS
from ar5_operator.controller import DualOperator
from ar5_operator.mapping import load_baseline
from ar5_operator.pick_model import PickScene


ROOT = Path(__file__).resolve().parents[2]


def run(variant: str, duration_s: float) -> dict:
    if not 0.5 <= duration_s <= 3.0:
        raise ValueError('capture duration must be 0.5..3 seconds')
    config_path = ROOT / f'configs/ar5_pick_camera_{variant}.json'
    scene_path = ROOT / ('third_party/rokae_ar5_v2/derived/'
                         f'operator_pick_omni_camera_{variant}/scene.xml')
    config = json.loads(config_path.read_text())
    scene = PickScene(ROOT, config, scene_path)
    profile = ROOT / ('configs/ar5_mapping_camera_b.json' if variant == 'b'
                      else 'configs/ar5_mapping.json')
    scene.mapping_baseline = load_baseline(profile, scene)
    scene.mapping = scene.mapping_baseline
    model, data = scene.model, scene.data
    camera_ids = {name: model.camera(name).id for name in CAMERAS}
    assert len(set(camera_ids.values())) == 3
    assert abs(float(model.opt.timestep) - 0.002) < 1e-12
    assert config['gripper_body_hold_torque_nm'] == 1.44
    assert config['gripper_force_limit_nm'] == 1.5
    assert config['contact_pad_friction'] == [1.35, .05, .01]
    for side in ('left', 'right'):
        expected = (0.05 if variant == 'a' else 0.10)
        assert abs(model.body(config[side+'_robot_name']+'_base').pos[2] - expected) < 1e-9
        act = scene.gripper_actuator_ids[side]
        assert np.allclose(model.actuator_forcerange[act], [-1.5, 1.5])

    full_fk, light_fk = UrdfFK(scene.full_urdf_path), UrdfFK(scene.urdf_path)
    robot = placo.RobotWrapper(str(scene.urdf_path))
    offsets = {name: robot.get_joint_offset(name) for name in scene.joint_names}
    fk_max_position_m, fk_max_rotation_rad = 0., 0.
    for q in (scene.initial.copy(), scene.initial.copy() + .05):
        values = dict(zip(scene.joint_names, map(float, q)))
        robot_q = robot.state.q.copy()
        for name, value in values.items():
            robot_q[offsets[name]] = value
        robot.state.q = robot_q
        robot.update_kinematics()
        for side in ('left', 'right'):
            frame = side + '_grasp_tcp'
            transforms = (full_fk.pose(frame, values), light_fk.pose(frame, values),
                          np.asarray(robot.get_T_world_frame(frame), dtype=float),
                          scene.flange_at(side, q))
            for target in transforms[1:]:
                delta = error(transforms[0], target)
                fk_max_position_m = max(fk_max_position_m, delta['position_m'])
                fk_max_rotation_rad = max(fk_max_rotation_rad, delta['rotation_rad'])
    assert fk_max_position_m < 1e-5 and fk_max_rotation_rad < 1e-4

    # Camera motion is measured on isolated MjData. The free physical state is
    # never teleported; the camera follows its actual gripper-base parent.
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.qvel[:] = data.qvel
    probe.ctrl[:] = data.ctrl
    mujoco.mj_forward(model, probe)
    original = {name: probe.cam_xpos[cid].copy() for name, cid in camera_ids.items()}
    camera_motion = {}
    for side in ('left', 'right'):
        probe.qpos[:] = data.qpos
        jid = model.joint(config[side+'_robot_name']+'_joint_1').id
        probe.qpos[model.jnt_qposadr[jid]] += .10
        mujoco.mj_forward(model, probe)
        camera_motion[side] = {
            name: float(np.linalg.norm(probe.cam_xpos[cid] - original[name]))
            for name, cid in camera_ids.items()}
        assert camera_motion[side][f'cam_{side}_wrist'] > .001
        other = 'right' if side == 'left' else 'left'
        assert camera_motion[side][f'cam_{other}_wrist'] < 1e-8
        assert camera_motion[side]['cam_high'] < 1e-8

    output = ROOT / 'logs/ar5_camera_examples' / (
        f'camera_{variant}_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    operator = DualOperator(scene)
    capture = CameraCapture(model, output, metadata={
        'task_description': 'bounded synthetic released-hand camera smoke',
        'source_scene': str(scene_path),
        'scene_sha256': scene.metadata['scene_sha256'],
        'config_sha256': scene.metadata['config_sha256'],
        'camera_rigs': scene.metadata['camera_rigs'],
        'joint_layout': [
            {'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
             'qpos_address': int(model.jnt_qposadr[i]),
             'qvel_address': int(model.jnt_dofadr[i]),
             'mujoco_joint_type': int(model.jnt_type[i])}
            for i in range(model.njnt)],
        'actuator_ctrl_order': [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(model.nu)],
        'actuator_ctrl_units': 'position setpoints in rad for arm/gripper hinges',
        'synthetic_input': True})
    cycles = min(300, round(duration_s / scene.control_dt))
    cycle_ms = []
    preview_http = None
    try:
        capture.start()
        deadline = time.monotonic() + 12
        while capture.status()['worker_heartbeat_age_s'] is None:
            if time.monotonic() >= deadline:
                raise TimeoutError('camera worker did not publish a heartbeat')
            time.sleep(.05)
        assert capture.status()['recording_phase'] == 'idle'
        with urlopen('http://127.0.0.1:8765/', timeout=2) as response:
            page = response.read().decode('utf-8')
        assert '连接中断／状态未知' in page and '/status.json' in page
        assert '成功表示你确认完成抓取、抬升、放盘和松爪；文件完整性另行检查。' in page
        assert all(f'data-result="{result}"' in page
                   for result in ('success', 'failure', 'pending'))
        if not capture.toggle_recording():
            raise RuntimeError('camera record toggle was rejected')
        deadline = time.monotonic() + 12
        while capture.status()['recording_path'] is None:
            problem = capture.status()['last_error']
            if problem:
                raise RuntimeError(problem)
            if time.monotonic() >= deadline:
                raise TimeoutError('camera renderer did not start within 12 s')
            time.sleep(.05)
        started_status = capture.status()
        assert started_status['recording_phase'] == 'recording'
        assert started_status['episode_frames_written'] == 0
        assert started_status['episode_name'] == Path(started_status['recording_path']).name
        premature = Request('http://127.0.0.1:8765/review', method='POST',
                            data=json.dumps({'episode': started_status['episode_name'],
                                             'result': 'success'}).encode('utf-8'),
                            headers={'Content-Type': 'application/json',
                                     'Origin': 'http://127.0.0.1:8765'})
        try:
            urlopen(premature, timeout=2)
        except HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError('unfinished episode review was accepted')
        epoch = time.monotonic_ns()
        sdk_stamp = 1_000_000_000
        for index in range(cycles):
            sample = {'timestamp_ns': sdk_stamp + index * 10_000_000,
                      'left': {'grip': 0., 'trigger': 0., 'pose': None},
                      'right': {'grip': 0., 'trigger': 0., 'pose': None}}
            began = time.monotonic_ns()
            info = operator.cycle(sample, began)
            if operator.fault:
                raise RuntimeError('control fault: ' + str(operator.fault))
            capture.offer(data, cycle_index=index, control_started_ns=began,
                          state={'actual_tcp_world': {side: scene.flange(side)
                                                       for side in ('left', 'right')},
                                 'bottle_pose_qpos': data.qpos[
                                     scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist()},
                          action={'source': 'synthetic released hands',
                                  'sdk_sample': sample,
                                  'accepted_arm_goal_q_rad': {
                                      side: operator.arm[side].goal_q.tolist()
                                      for side in ('left', 'right')}})
            cycle_ms.append((time.monotonic_ns() - began) * 1e-6)
            sleep_s = (epoch + (index + 1) * 10_000_000 - time.monotonic_ns()) / 1e9
            if sleep_s > 0:
                time.sleep(sleep_s)
        deadline = time.monotonic() + 4
        while capture.status()['rendered'] < 2 and time.monotonic() < deadline:
            time.sleep(.05)
        if capture.status()['last_error']:
            raise RuntimeError(capture.status()['last_error'])
        with urlopen('http://127.0.0.1:8765/mosaic.jpg', timeout=2) as response:
            preview = response.read()
        assert preview.startswith(b'\xff\xd8')
        preview_http = response.status
        with urlopen('http://127.0.0.1:8765/status.json', timeout=2) as response:
            live_status = json.loads(response.read())
        assert live_status['recording_phase'] == 'recording'
        assert live_status['episode_frames_written'] >= 2
        assert live_status['episode_elapsed_s'] > 0
        assert live_status['worker_alive'] and live_status['worker_heartbeat_age_s'] < 3
        if not capture.toggle_recording():
            raise RuntimeError('camera stop toggle was rejected')
        deadline = time.monotonic() + 12
        while capture.status()['recording_phase'] not in ('stopped', 'error'):
            if time.monotonic() >= deadline:
                raise TimeoutError('camera recorder did not finalize within 12 s')
            time.sleep(.05)
        with urlopen('http://127.0.0.1:8765/status.json', timeout=2) as response:
            stopped_status = json.loads(response.read())
        assert stopped_status['recording_phase'] == 'stopped', stopped_status
        assert stopped_status['last_episode_name'] == Path(stopped_status['last_episode_path']).name
        assert stopped_status['episode_frames_written'] >= live_status['episode_frames_written']
        episode_path = Path(stopped_status['last_episode_path'])
        episode_name = episode_path.name
        assert stopped_status['episode_reviews'] == [
            {'episode': episode_name, 'result': 'pending', 'marked': False,
             'updated_at_utc': None}]
        index_path = Path(stopped_status['review_index_path'])
        assert index_path == output / 'episode_reviews.json'
        assert json.loads(index_path.read_text())['labels'][episode_name]['result'] == 'pending'
        protected = ['frames.jsonl', 'metadata.json', 'summary.json'] + [
            f'{name}.avi' for name in CAMERAS]
        raw_hashes = {name: sha256((episode_path / name).read_bytes()).hexdigest()
                      for name in protected}

        def mark(result: str):
            request = Request('http://127.0.0.1:8765/review', method='POST',
                              data=json.dumps({'episode': episode_name,
                                               'result': result}).encode('utf-8'),
                              headers={'Content-Type': 'application/json',
                                       'Origin': 'http://127.0.0.1:8765'})
            with urlopen(request, timeout=2) as response:
                assert response.status == 200
                return json.loads(response.read())

        for result in ('success', 'failure', 'pending'):
            assert mark(result)['result'] == result
            with urlopen('http://127.0.0.1:8765/status.json', timeout=2) as response:
                current = json.loads(response.read())
            assert current['episode_reviews'][0]['result'] == result
            assert current['episode_reviews'][0]['marked'] is True
            assert json.loads(index_path.read_text())['labels'][episode_name]['result'] == result
        bad_request = Request('http://127.0.0.1:8765/review', method='POST',
                              data=json.dumps({'episode': '../not_an_episode',
                                               'result': 'success'}).encode('utf-8'),
                              headers={'Content-Type': 'application/json',
                                       'Origin': 'http://127.0.0.1:8765'})
        try:
            urlopen(bad_request, timeout=2)
        except HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError('invalid episode review was accepted')
        assert {name: sha256((episode_path / name).read_bytes()).hexdigest()
                for name in protected} == raw_hashes
    finally:
        if not capture.close():
            raise RuntimeError('camera worker did not stop within 15 s')
    with capture.lock:
        images = dict(capture.latest_jpeg)
        mosaic = capture.latest_mosaic
    for name, payload in images.items():
        (output / f'{name}_sample.jpg').write_bytes(payload)
    if mosaic is not None:
        (output / 'three_view_sample.jpg').write_bytes(mosaic)
    episode = capture.last_episode_path
    if episode is None:
        raise RuntimeError('no episode was finalized')
    summary = json.loads((episode / 'summary.json').read_text())
    assert summary['stop_reason'] == 'user_stop'
    assert stopped_status['episode_frames_written'] == summary['frames_per_camera']
    assert summary['frames_per_camera'] >= 2
    assert len(images) == 3 and mosaic is not None
    assert all((episode / f'{name}.avi').stat().st_size > 1000 for name in CAMERAS)
    assert sum(1 for _ in (episode / 'frames.jsonl').open()) == summary['frames_per_camera']
    plate_support = None
    if variant == 'b':
        # Asset placement probe only: release the free bottle above the new
        # plate in isolated MjData. This is not a synthetic grasp success.
        placement = mujoco.MjData(model)
        placement.qpos[:] = data.qpos
        placement.qvel[:] = 0
        placement.ctrl[:] = data.ctrl
        start = scene.bottle_qpos_id
        placement.qpos[start:start+7] = [*config['plate_center_xyz_m'][:2],
                                         .50, 1., 0., 0., 0.]
        mujoco.mj_forward(model, placement)
        support_steps = 0
        for _ in range(600):
            mujoco.mj_step(model, placement)
            if any(
                {'plate', 'bottle'} <= {
                    'plate' if model.geom(int(cid)).name.startswith('plate_robocasa_collision_')
                    else 'bottle' if model.geom(int(cid)).name.startswith('bottle_')
                    else 'other'
                    for cid in (c.geom1, c.geom2)}
                for c in placement.contact):
                support_steps += 1
        plate_support = {
            'probe': 'isolated free bottle released above plate; no grasp',
            'plate_contact_steps_of_600': support_steps,
            'bottle_origin_xyz_m': placement.qpos[start:start+3].tolist(),
        }
        assert support_steps >= 100
        assert placement.qpos[start+2] >= config['temporary_table_top_z_m'] + .07
    body = data.body('sealed_500ml_bottle')
    result = {'variant': variant, 'scene': str(scene_path), 'output': str(output),
              'episode': str(episode), 'preview_http_status': preview_http,
              'camera_motion_m_by_side': camera_motion,
              'urdf_ik_placo_mujoco_tcp_max_position_error_m': fk_max_position_m,
              'urdf_ik_placo_mujoco_tcp_max_rotation_error_rad': fk_max_rotation_rad,
              'actual_camera_frames': summary['frames_per_camera'],
              'nominal_fps': 20, 'actual_wall_fps': summary['measured_wall_fps'],
              'queue_drops': summary['queue_drops_during_episode'],
              'render_ms_mean': summary['render_ms_mean'],
              'render_ms_max': summary['render_ms_max'],
              'control_ms_mean': float(np.mean(cycle_ms)),
              'control_ms_max': max(cycle_ms),
              'control_period_overruns': sum(ms > 10. for ms in cycle_ms),
              'bottle_origin_z_m_after_smoke': float(body.xpos[2]),
              'contacts_after_smoke': scene.last_contacts,
              'plate_support_probe': plate_support,
              'camera_capture_error': capture.status()['last_error']}
    (output / 'validation.json').write_text(json.dumps(
        result, indent=2, ensure_ascii=False, default=lambda x: x.tolist()
        if isinstance(x, np.ndarray) else repr(x)) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=('a', 'b'), required=True)
    p.add_argument('--capture-seconds', type=float, default=2.0)
    args = p.parse_args()
    print(json.dumps(run(args.variant, args.capture_seconds), ensure_ascii=False,
                     default=lambda x: x.tolist() if isinstance(x, np.ndarray)
                     else repr(x)), flush=True)
