#!/usr/bin/env python3
"""Bounded, synthetic B placement/capture check; export in a separate process.

The two short recordings exercise data plumbing, not successful demonstrations.
Run capture and export serially inside the existing resource-protected workflow.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/simulation'))


def post(endpoint, route, value):
    request = Request(endpoint + route, data=json.dumps(value).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=3) as response:
        return json.load(response)


def capture(output):
    import mujoco
    import numpy as np
    from ar5_operator.bottle_placement import BottlePlacement
    from ar5_operator.camera_capture import CameraCapture
    from ar5_operator.controller import DualOperator
    from ar5_operator.mapping import load_baseline
    from ar5_operator.pick_model import PickScene
    from ar5_operator.records import InputRecorder
    from teleop_ar5 import reset_capture_for_next_episode
    from check_ar5_continuous_capture import cycle_once, wait_phase

    config = json.loads((ROOT / 'configs/ar5_pick_camera_b.json').read_text())
    source = ROOT / 'third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b/scene.xml'
    scene = PickScene(ROOT, config, source)
    scene.mapping = load_baseline(ROOT / 'configs/ar5_mapping_camera_b.json', scene)
    scene.mapping_baseline = scene.mapping
    operator = DualOperator(scene)
    scene.bottle_placement = BottlePlacement(scene)
    model = scene.model
    writer = InputRecorder(ROOT, operator, ROOT / 'logs/ar5_operator' /
        (output.name + '.jsonl'), synthetic_input=True)
    assert writer.file is not None
    first_raw = writer.path
    metadata = {
        'task_description': 'SYNTHETIC no-PICO bottle placement plumbing check; not a demonstration',
        'synthetic_input': True, 'input_source': 'synthetic_no_pico',
        'source_scene': str(source), 'scene_sha256': scene.metadata['scene_sha256'],
        'config_sha256': scene.metadata['config_sha256'],
        'camera_rigs': scene.metadata['camera_rigs'],
        'joint_layout': [{'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
                          'qpos_address': int(model.jnt_qposadr[i]),
                          'qvel_address': int(model.jnt_dofadr[i]),
                          'mujoco_joint_type': int(model.jnt_type[i])}
                         for i in range(model.njnt)],
        'actuator_ctrl_order': [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                                for i in range(model.nu)],
    }
    camera = CameraCapture(model, output, metadata=metadata, max_episodes=2,
                           raw_log_path=writer.path, preview_port=8771)
    camera.bind_bottle_placement(scene.bottle_placement.snapshot(),scene.bottle_placement.snapshot(plate=True))
    endpoint = 'http://127.0.0.1:8771'
    result = {'synthetic_no_pico': True, 'real_success_demonstrations': 0,
              'same_scene_and_camera_instance': True, 'episodes': []}
    reset_number = 0
    try:
        camera.start()
        # Bounds, obstacle and invalid-value rejection leave all live state alone.
        before = scene.data.qpos.copy()
        before_model=scene.model.body_pos.copy()
        for offset in ((100.,0.,0.,0.),(0.,0.,100.,0.),(0.,0.,0.,27.),(float('nan'),0.,0.,0.)):
            try:
                scene.bottle_placement.validate(*offset)
            except ValueError:
                pass
            else:
                raise AssertionError(f'invalid placement accepted: {offset}')
            assert np.array_equal(scene.data.qpos, before)
            assert np.array_equal(scene.model.body_pos,before_model)
        result['edge_obstacle_nonfinite_rejected_without_live_change'] = True

        for x,y,px,py in ((0.,0.,0.,0.),(-4.,-5.,-3.,3.)):
            request = post(endpoint, '/scene-positions',
                {'bottle':{'x_cm':x,'y_cm':y},'plate':{'x_cm':px,'y_cm':py}})
            assert request['pending'] and not camera.toggle_recording()
            offset = camera.take_bottle_position_request()
            assert offset == (x,y,px,py)
            reset_number += 1
            writer = reset_capture_for_next_episode(operator, camera, writer, ROOT,
                first_raw, reset_number, synthetic_input=True,
                bottle_offset_cm=offset[:2],plate_offset_cm=offset[2:])
            camera.finish_bottle_position_request(True, '已应用并复位')
            reset_pose = scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id + 7].copy()
            assert np.allclose(reset_pose[:2], np.array(config['bottle_start_xyz_m'][:2]) + [x/100, y/100])
            assert reset_pose[2] == config['bottle_start_xyz_m'][2]
            assert np.array_equal(reset_pose[3:], [1, 0, 0, 0])
            plate_pose=scene.plate_pose()
            assert np.allclose(plate_pose[:2],np.asarray(config['plate_center_xyz_m'][:2])+[px/100,py/100])
            assert plate_pose[2]==config['plate_center_xyz_m'][2]
            assert np.allclose(plate_pose[3:],scene.bottle_placement.nominal_plate_pose[3:],atol=1e-12)
            scene.bottle_placement.validate(x,y,px,py)
            vertices=np.concatenate([scene.bottle_placement._vertices(g) for g in scene.bottle_placement.plate_ids])
            bounds=[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()]
            # Independently check the physical collision broadphase follows the
            # relocated fixed support, not only the render/geomDistance probes.
            probe=scene.bottle_placement.probe
            contact_found=False
            for dz in (.081,.085,.09):
                mujoco.mj_copyData(probe,model,scene.data)
                probe.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+3]=[plate_pose[0],plate_pose[1],plate_pose[2]+dz]
                mujoco.mj_forward(model,probe)
                for contact in probe.contact[:probe.ncon]:
                    names=[model.geom(int(g)).name for g in contact.geom]
                    contact_found |= any(n.startswith('bottle_') for n in names) and any(n.startswith('plate_') for n in names)
            assert contact_found,'relocated plate missing physical bottle contacts'
            assert all(operator.arm[s].require_release and operator.arm[s].reference is None
                       for s in ('left', 'right'))
            # Exercise R without a new web offset: the last successful value persists.
            reset_number += 1
            writer = reset_capture_for_next_episode(operator, camera, writer, ROOT,
                first_raw, reset_number, synthetic_input=True)
            assert np.array_equal(scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id + 7], reset_pose)
            assert np.array_equal(scene.plate_pose(),plate_pose)
            assert camera.toggle_recording()
            wait_phase(camera, 'recording')
            try:
                post(endpoint, '/scene-positions', {'bottle':{'x_cm':1.,'y_cm':1.},'plate':{'x_cm':1.,'y_cm':1.}})
            except HTTPError as error:
                assert error.code == 400 and '停止录制' in json.load(error)['error']
            else:
                raise AssertionError('web accepted position while recording')
            began = time.monotonic_ns()
            raw_times = []
            for cycle in range(1, 101):
                cycle_once(operator, camera, writer, cycle, 1_000_000_000 + cycle*10_000_000)
                remaining = (began + cycle*10_000_000 - time.monotonic_ns())/1e9
                if remaining > 0:
                    time.sleep(remaining)
            assert camera.toggle_recording()
            wait_phase(camera, 'stopped')
            episode = Path(camera.status()['last_episode_path'])
            camera.set_episode_review(episode.name, 'success')  # isolated synthetic fixture only
            meta = json.loads((episode/'metadata.json').read_text())
            with (episode/'frames.jsonl').open() as stream:
                frames = [json.loads(line) for line in stream]  # <=20 bounded fixture rows
            placement = meta['bottle_placement']
            plate_placement=meta['plate_placement']
            assert plate_placement['offset_cm']=={'x':px,'y':py}
            assert plate_placement['first_frame_actual_pose_xyz_wxyz']==frames[0]['actual_state']['plate_pose_xyz_wxyz']
            assert placement['offset_cm'] == {'x': x, 'y': y}
            address = scene.bottle_qpos_id
            assert placement['first_frame_actual_pose_xyz_wxyz'] == frames[0]['actual_state']['qpos_full_mixed'][address:address+7]
            with writer.path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get('type') == 'cycle':
                        raw_times.append(row['monotonic_ns'])
            assert len(raw_times) == 100
            for frame in frames:
                assert 0 <= frame['monotonic_ns'] - raw_times[frame['cycle_index'] - 1] < 50_000_000
            result['episodes'].append({'episode': str(episode), 'raw_log': str(writer.path),
                'offset_cm': placement['offset_cm'], 'reset_pose_xyz_wxyz': reset_pose.tolist(),
                'plate_offset_cm':plate_placement['offset_cm'],
                'plate_first_actual_pose_xyz_wxyz':plate_placement['first_frame_actual_pose_xyz_wxyz'],
                'plate_bounds_xyz_m':bounds,
                'first_frame_actual_pose_xyz_wxyz': placement['first_frame_actual_pose_xyz_wxyz'],
                'frames': len(frames), 'raw_cycles': len(raw_times),
                'first_cycle_index': frames[0]['cycle_index'],
                'last_cycle_index': frames[-1]['cycle_index']})
            (output/('default_three.jpg' if x==0 else 'offset_three.jpg')).write_bytes(camera.latest_mosaic)
        # HTTP result and current offset agree after both operations.
        with urlopen(endpoint + '/status.json', timeout=3) as response:
            status = json.load(response)
        assert status['bottle_placement']['offset_cm'] == {'x': -4., 'y': -5.}
        assert status['plate_placement']['offset_cm']=={'x':-3.,'y':3.}
        assert status['bottle_position_request']['success'] is True
        result['recording_rejected_and_R_reuses_last_position'] = True
        (output/'browser_fixture_status.json').write_text(json.dumps(status,ensure_ascii=False,default=lambda x:x.tolist())+'\n')
    finally:
        writer.close()
        assert camera.close(timeout_s=15)
    return result


def export(output, result):
    # No MuJoCo scene remains alive when the conversion subprocesses run.
    from ar5_operator.episode_export import EpisodeExportManager
    import numpy as np
    import pyarrow.parquet as pq
    manager = EpisodeExportManager(ROOT, output, allow_synthetic=True,
        output_root=output/'exports', stage_timeout_s=120)
    try:
        for episode in result['episodes']:
            name = Path(episode['episode']).name
            manager.submit(name)
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                status = manager.status(name)
                if status['state'] == 'completed':
                    break
                if status['state'] == 'error':
                    raise RuntimeError(status['error'])
                time.sleep(.1)
            else:
                raise TimeoutError('bounded export did not complete')
            episode['export'] = status
            provenance = json.loads((Path(status['precomp_targets'])/'provenance.json').read_text())
            assert provenance['bottle_placement']['offset_cm'] == episode['offset_cm']
            assert provenance['bottle_placement_status'] == 'recorded_and_first_frame_verified'
            assert provenance['plate_placement']['offset_cm']==episode['plate_offset_cm']
            assert provenance['plate_placement_status']=='recorded_and_first_frame_verified'
            assert provenance['source_raw_100hz_log'] == episode['raw_log']
            assert provenance['source_first_action_cycle'] == episode['first_cycle_index'] + 1
            assert provenance['source_last_action_cycle'] == episode['last_cycle_index'] - 4
            table = pq.read_table(next(Path(status['precomp_targets']).glob('data/*/*.parquet'))).to_pylist()
            with (Path(episode['episode'])/'frames.jsonl').open() as stream:
                frames = [json.loads(line) for line in stream]
            raw = {}
            with Path(episode['raw_log']).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get('type') == 'cycle':
                        raw[len(raw) + 1] = row
            assert len(table) == len(frames) - 1
            for row, frame in zip(table, frames[:-1]):
                assert row['source_cycle_index'] == frame['cycle_index']
                assert row['source_action_cycle_index'] == frame['cycle_index'] + 1
                following = raw[row['source_action_cycle_index']]
                goals = following['accepted_goal_q_rad']
                action = goals['left'] + goals['right'] + [
                    following['gripper'][s]['accepted_target_rad'] for s in ('left','right')]
                state = [frame['actual_state']['qpos_full_mixed'][i]
                         for i in provenance['state_qpos_addresses']]
                assert np.allclose(row['action'], action, rtol=0, atol=1e-7)
                assert np.allclose(row['observation.state'], state, rtol=0, atol=1e-7)
                assert row['source_monotonic_ns'] == frame['monotonic_ns']
                assert abs(row['source_action_end_sim_time_s'] -
                           following['control']['physics_time_s']) < 1e-9
                assert following['plate_pose_xyz_wxyz']==provenance['plate_placement']['first_frame_actual_pose_xyz_wxyz']
            episode['export_rows'] = len(table)
            episode['source_frame_state_and_following_100hz_targets_verified'] = True
    finally:
        assert manager.close(timeout_s=5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('capture', 'export'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = args.output/'bottle_position_validation.json'
    if args.stage == 'capture':
        args.output.mkdir(parents=True, exist_ok=False)
        result = capture(args.output)
    else:
        result = export(args.output, json.loads(report.read_text()))
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
