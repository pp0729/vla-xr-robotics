"""Synthetic hand-space usability regression through XR->IK->ctrl->MuJoCo.

These are authored motions, never a claim of real PICO replay.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import time

import meshcat.transformations as tf
import mujoco
import numpy as np

from ar5_dual_runtime import R_HEADSET_TO_WORLD
from check_ar5_closed_loop import make_sim
from teleop_dual_ar5_mujoco import InputRecord, cycle_record, replay_record, safe_emit


# Declared before the cases run. 10 cm hand -> 25 mm nominal flange; the
# 20% tolerance permits transient servo lag but rejects tiny/no motion.
LIMITS = {
    'axis_10cm_min_gain': 0.80,
    'axis_10cm_max_gain': 1.25,
    'axis_final_offset_m': 0.005,
    'axis_reverse_latency_s': 0.5,
    'small_5mm_min_motion_m': 0.00045,
    'small_10mm_min_motion_m': 0.0012,
    'small_max_gain': 1.6,
    'small_final_offset_m': 0.002,
    'fast_min_outward_m': 0.015,
    'fast_min_return_fraction': 0.75,
    'fast_max_reverse_latency_s': 0.5,
    'fast_final_offset_m': 0.008,
    'boundary_min_outward_m': 0.065,
    'boundary_max_outward_m': 0.085,
    'boundary_first_10cm_reverse_min_m': 0.001,
    'boundary_reverse_latency_s': 0.7,
    'boundary_final_offset_m': 0.008,
    'max_rejected_active_fraction': 0.05,
    'max_ctrl_speed_rad_s': 0.8,
    'max_actual_speed_rad_s': 0.8,
    'max_control_p99_ms': 10.0,
    'stop_residual_m': 0.006,
    'takeover_ctrl_jump_rad': 1e-9,
}


def xr_pose(world_delta, wrist_rad=0.0):
    position = R_HEADSET_TO_WORLD.T @ np.asarray(world_delta, dtype=float)
    quat = tf.quaternion_about_axis(wrist_rad, [0, 0, 1])
    return [*position, quat[1], quat[2], quat[3], quat[0]]


def triangular(t, outward_s, pause_s=0.0):
    if t < 1:
        return 0.0
    if t < 1+outward_s:
        return (t-1)/outward_s
    if t < 1+outward_s+pause_s:
        return 1.0
    if t < 1+2*outward_s+pause_s:
        return 1-(t-1-outward_s-pause_s)/outward_s
    return 0.0


def ctrl_flange(sim, data, side):
    mujoco.mj_resetData(sim.model, data)
    data.qpos[:] = sim.data.ctrl
    data.ctrl[:] = sim.data.ctrl
    mujoco.mj_forward(sim.model, data)
    return data.body(sim.flange_names[side]).xpos.copy()


def run_motion(root, cfg, name, directions, hand_m, outward_s,
               pause_s=0.0, wrist_rad=0.0, boundary=False):
    sim = make_sim(root, cfg)
    for _ in range(200):
        sim.control_cycle()
    ctrl_data = mujoco.MjData(sim.model)
    axes = {side: np.asarray(direction, dtype=float)/np.linalg.norm(direction)
            for side, direction in directions.items()}
    origins = {side: sim.current_flange_pose(side)[:3, 3].copy() for side in axes}
    rows = {side: [] for side in axes}
    reasons = Counter()
    modes = {side: Counter() for side in axes}
    contact_events = []
    max_ctrl_speed = 0.0
    max_actual_speed = 0.0
    max_force_fraction = 0.0
    times_ms = []
    total_s = 17.0 if boundary else 1+2*outward_s+pause_s+2
    for cycle in range(round(total_s/sim.dt)):
        t = cycle*sim.dt
        if boundary:
            if t < 1: fraction = 0.0
            elif t < 7: fraction = 0.8*(t-1)/6
            elif t < 9: fraction = 0.8+0.2*(t-7)/2
            elif t < 15: fraction = 1-(t-9)/6
            else: fraction = 0.0
        else:
            fraction = triangular(t, outward_s, pause_s)
        sample = {'timestamp_ns': 20_000_000_000+cycle*10_000_000}
        for side in ('left', 'right'):
            sample[side] = {'pose': xr_pose(axes[side]*hand_m*fraction,
                    wrist_rad*fraction*(1 if side == 'left' else -1))
                    if side in axes else None,
                    'grip': 1.0 if side in axes else 0.0}
        tick = time.perf_counter()
        reason = sim.update_xr(sample, now=100+t)
        event = sim.control_cycle()
        reasons[reason] += 1
        if event is not None:
            contact_events.append(event)
        max_ctrl_speed = max(max_ctrl_speed, sim.last_diagnostic['ctrl_rate_rad_s'])
        max_actual_speed = max(max_actual_speed, float(np.max(np.abs(sim.data.qvel))))
        max_force_fraction = max(max_force_fraction, float(np.max(np.abs(
            sim.data.actuator_force/sim.model.actuator_forcerange[:,1]))))
        for side, axis in axes.items():
            modes[side][sim.arm_mode[side]] += 1
            origin = origins[side]
            request = sim.last_diagnostic['request_pose'][side]
            bounded = sim.last_diagnostic['bounded_request_pose'][side]
            executable = sim.executable_target[side]
            pos = lambda pose: None if pose is None else float(np.dot(
                np.asarray(pose)[:3, 3]-origin, axis))
            rows[side].append({'t': t, 'hand_m': hand_m*fraction,
                'request_m': pos(request), 'bounded_request_m': pos(bounded),
                'executable_m': pos(executable),
                'ctrl_flange_m': float(np.dot(ctrl_flange(sim, ctrl_data, side)-origin,axis)),
                'actual_m': float(np.dot(sim.current_flange_pose(side)[:3, 3]-origin,axis)),
                'mode': sim.arm_mode[side],
                'rejected': sim.last_diagnostic['arm_rejection'][side]})
        times_ms.append((time.perf_counter()-tick)*1000)
    reverse_s = 9.0 if boundary else 1+outward_s+pause_s
    reverse_index = round(reverse_s/sim.dt)
    baseline_index = round(1.0/sim.dt)-1
    response = {}
    for side, series in rows.items():
        baseline = series[baseline_index]['actual_m']
        values = np.asarray([entry['actual_m']-baseline for entry in series])
        at_reverse = float(values[reverse_index])
        crossing = 0.0005 if hand_m <= 0.01 else 0.001
        latency = next(((j-reverse_index)*sim.dt for j in range(reverse_index+1,len(values))
                        if values[j] <= at_reverse-crossing), None)
        stage_max = {stage: max((entry[stage] or 0.0) for entry in series)
                     for stage in ('request_m','bounded_request_m','executable_m',
                                   'ctrl_flange_m')}
        response[side] = {'hand_peak_m': hand_m,
            'nominal_flange_peak_m': hand_m*sim.config['scale_factor'],
            'stage_peak_m': stage_max,
            'actual_peak_m': float(np.max(values[:reverse_index+1])),
            'actual_at_reverse_m': at_reverse,
            'actual_final_offset_m': float(values[-1]),
            'actual_gain': float(np.max(values[:reverse_index+1]))/
                           (hand_m*sim.config['scale_factor']),
            'return_fraction': 1-abs(float(values[-1]))/max(float(np.max(values[:reverse_index+1])),1e-9),
            'reverse_latency_s': latency,
            'first_10cm_hand_reverse_m': (float(values[round(10/sim.dt)]-at_reverse)
                                          if boundary else None),
            'post_stop_motion_m': float(np.max(values[-round(1/sim.dt):])-
                                        np.min(values[-round(1/sim.dt):])),
            'rejected_cycles': sum(entry['rejected'] is not None for entry in series),
            'trace_10hz': [entry for entry in series[::10]]}
    return {'name': name, 'source': 'synthetic hand-space, not PICO',
        'sim_time_s': float(sim.data.time), 'outward_s': outward_s,
        'pause_s': pause_s, 'wrist_rad': wrist_rad,
        'response': response, 'reasons': dict(reasons),
        'modes': {side: dict(counter) for side,counter in modes.items()},
        'contact_count': len(contact_events), 'faulted': sim.faulted,
        'max_ctrl_speed_rad_s': max_ctrl_speed,
        'max_actual_speed_rad_s': max_actual_speed,
        'max_force_fraction': max_force_fraction,
        'control_p99_ms': float(np.percentile(times_ms,99)),
        'control_over_10ms': sum(t>10 for t in times_ms)}


def state_and_record_case(root, cfg, record_path):
    sim = make_sim(root, cfg)
    writer = InputRecord(record_path, sim)
    if writer.file is None:
        raise AssertionError('Input recording could not open')
    results = {}
    class FailedDiagnosticStream:
        def write(self, value):
            raise BrokenPipeError('injected diagnostic output failure')
        def flush(self):
            pass
    with redirect_stdout(FailedDiagnosticStream()):
        safe_emit('AR5_DIAG', {'injected': True})
    results['diagnostic_write_failure_survives'] = True
    stamp = 30_000_000_000
    now = 100.0
    current_pose = xr_pose(np.zeros(3))
    grip = 0.0
    def step(*, new_stamp=True):
        nonlocal stamp, now
        if new_stamp: stamp += 10_000_000
        sample = {'timestamp_ns': stamp,
            'left': {'pose': current_pose.copy() if grip else None, 'grip': grip},
            'right': {'pose': None, 'grip': 0.0}}
        before = sim.data.ctrl.copy()
        now_ns = int(now*1e9)
        reason = sim.update_xr(sample, now=now_ns*1e-9)
        event = sim.control_cycle()
        writer.write(cycle_record(sim, sample, {'before_ns':stamp,'after_ns':stamp,
            'read_window_ns':0,'atomic':False}, now_ns, reason, None, event))
        now += sim.dt
        return reason, float(np.max(np.abs(sim.data.ctrl-before)))
    for _ in range(100): step()
    grip = 1.0
    step()
    for i in range(100):
        current_pose = xr_pose(np.array([0,0.10*i/100,0]))
        step()
    flange_before_release = sim.current_flange_pose('left')[:3,3].copy()
    grip = 0.0
    step()
    for _ in range(100): step()
    flange_after_release = sim.current_flange_pose('left')[:3,3].copy()
    results['release_residual_m'] = float(np.linalg.norm(
        flange_after_release-flange_before_release))
    current_pose = xr_pose(np.array([0.20,0,0]))
    for _ in range(10):step()
    grip = 1.0
    _, jump = step()
    results['regrip_ctrl_jump_rad'] = jump
    for _ in range(5):step()
    current_pose = xr_pose(np.array([0.205,0,0]))
    reason, _ = step(new_stamp=False)
    results['duplicate_ignored'] = bool(sim.timestamp_info['updated'] is False
        and np.array_equal(sim.last_xr_sample['left']['pose'],
                           xr_pose(np.array([0.20,0,0]))))
    step()
    results['fresh_after_duplicate'] = sim.arm_mode['left'] in ('following','limited')
    frozen_stamp = stamp
    for _ in range(15):step(new_stamp=False)
    results['short_pause_mode'] = sim.arm_mode['left']
    step()
    results['short_pause_recovered'] = sim.arm_mode['left'] in ('following','limited')
    for _ in range(30):step(new_stamp=False)
    results['long_pause_mode'] = sim.arm_mode['left']
    ctrl_before = sim.data.ctrl.copy()
    step()
    results['held_after_long_pause_no_jump'] = bool(np.array_equal(
        ctrl_before,sim.data.ctrl))
    grip = 0.0
    step()
    grip = 1.0
    _, jump = step()
    results['post_pause_regrip_jump_rad'] = jump
    sim.reset_simulation()
    writer.write({'type':'reset','monotonic_ns':int(now*1e9)})
    results['reset_modes'] = sim.arm_mode.copy()
    results['reset_physics'] = bool(np.array_equal(sim.data.qpos,sim.initial)
        and np.array_equal(sim.data.ctrl,sim.initial)
        and np.array_equal(sim.data.qvel,np.zeros(14)) and not sim.faulted)
    _, jump = step()
    results['held_after_reset_no_jump'] = jump
    grip = 0.0
    step()
    grip = 1.0
    _, jump = step()
    results['post_reset_takeover_jump_rad'] = jump
    writer.close()
    replay = replay_record(make_sim(root,cfg),record_path)
    results['record_path'] = str(record_path)
    results['replay'] = replay
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,
        default=Path(__file__).resolve().parents[2])
    parser.add_argument('--config',type=Path)
    parser.add_argument('--report',type=Path,default=Path('/tmp/ar5_usability_report.json'))
    args=parser.parse_args()
    root=args.project_root.resolve()
    cfg=args.config or root/'configs/rokae_ar5_v2.json'
    report={'input_source':'synthetic hand-space; not real PICO replay',
            'limits_predeclared':LIMITS,'cases':{},'failures':[]}
    for side in ('left','right'):
        for axis in range(3):
            for sign in (-1,1):
                name=f'{side}_axis_{axis}_{"neg" if sign<0 else "pos"}'
                direction=sign*np.eye(3)[axis]
                case=run_motion(root,cfg,name,{side:direction},.10,3)
                report['cases'][name]=case
                response=case['response'][side]
                if not (LIMITS['axis_10cm_min_gain'] <= response['actual_gain']
                        <= LIMITS['axis_10cm_max_gain']):
                    report['failures'].append(name+' gain')
                if abs(response['actual_final_offset_m'])>LIMITS['axis_final_offset_m']:
                    report['failures'].append(name+' final offset')
                if response['reverse_latency_s'] is None or response['reverse_latency_s']>LIMITS['axis_reverse_latency_s']:
                    report['failures'].append(name+' reverse latency')
    for hand_m in (.005,.010):
        name=f'small_{int(hand_m*1000)}mm_both'
        case=run_motion(root,cfg,name,{'left':[0,1,0],'right':[0,1,0]},hand_m,1)
        report['cases'][name]=case
        for side,response in case['response'].items():
            minimum=LIMITS['small_5mm_min_motion_m'] if hand_m==.005 else LIMITS['small_10mm_min_motion_m']
            if not minimum<=response['actual_peak_m']<=hand_m*.25*LIMITS['small_max_gain']:
                report['failures'].append(name+' '+side+' small motion')
            if abs(response['actual_final_offset_m'])>LIMITS['small_final_offset_m']:
                report['failures'].append(name+' '+side+' final offset')
    for pause in (0.0,.5):
        name='fast_both_immediate_reverse' if pause==0 else 'fast_both_stop_reverse'
        case=run_motion(root,cfg,name,{'left':[-1,0,0],'right':[1,0,0]},.20,.6,pause,.10)
        report['cases'][name]=case
        for side,response in case['response'].items():
            if response['actual_peak_m']<LIMITS['fast_min_outward_m']:
                report['failures'].append(name+' '+side+' outward too small')
            if response['return_fraction']<LIMITS['fast_min_return_fraction']:
                report['failures'].append(name+' '+side+' return incomplete')
            if response['reverse_latency_s'] is None or response['reverse_latency_s']>LIMITS['fast_max_reverse_latency_s']:
                report['failures'].append(name+' '+side+' reverse latency')
            if abs(response['actual_final_offset_m'])>LIMITS['fast_final_offset_m']:
                report['failures'].append(name+' '+side+' final offset')
    boundary=run_motion(root,cfg,'soft_boundary_both_reverse',
        {'left':[-1,0,0],'right':[1,0,0]},.60,6,boundary=True)
    report['cases']['soft_boundary_both_reverse']=boundary
    for side,response in boundary['response'].items():
        if not LIMITS['boundary_min_outward_m']<=response['actual_peak_m']<=LIMITS['boundary_max_outward_m']:
            report['failures'].append('boundary '+side+' outward')
        if (response['first_10cm_hand_reverse_m'] is None or
                response['first_10cm_hand_reverse_m']>-LIMITS['boundary_first_10cm_reverse_min_m']):
            report['failures'].append('boundary '+side+' did not reverse while outside')
        if response['reverse_latency_s'] is None or response['reverse_latency_s']>LIMITS['boundary_reverse_latency_s']:
            report['failures'].append('boundary '+side+' reversal latency')
        if abs(response['actual_final_offset_m'])>LIMITS['boundary_final_offset_m']:
            report['failures'].append('boundary '+side+' final offset')
    for name,case in report['cases'].items():
        if case['contact_count'] or case['faulted']:
            report['failures'].append(name+' contact/fault')
        if case['max_ctrl_speed_rad_s']>LIMITS['max_ctrl_speed_rad_s']+1e-6:
            report['failures'].append(name+' ctrl speed')
        if case['max_actual_speed_rad_s']>LIMITS['max_actual_speed_rad_s']+1e-6:
            report['failures'].append(name+' actual speed')
        if case['control_p99_ms']>LIMITS['max_control_p99_ms']:
            report['failures'].append(name+' control time')
        for side,response in case['response'].items():
            if response['rejected_cycles']/max(1,round((case['sim_time_s']-2)/.01))>LIMITS['max_rejected_active_fraction']:
                report['failures'].append(name+' '+side+' rejection ratio')
            if response['post_stop_motion_m']>LIMITS['stop_residual_m']:
                report['failures'].append(name+' '+side+' moving after stop')
    state=state_and_record_case(root,cfg,
        Path('/tmp')/f'ar5_synthetic_input_record_{time.time_ns()}.jsonl')
    report['state_and_record']=state
    if (state['release_residual_m']>LIMITS['stop_residual_m']
            or state['regrip_ctrl_jump_rad']>LIMITS['takeover_ctrl_jump_rad']
            or state['post_pause_regrip_jump_rad']>LIMITS['takeover_ctrl_jump_rad']
            or state['post_reset_takeover_jump_rad']>LIMITS['takeover_ctrl_jump_rad']
            or not state['duplicate_ignored'] or not state['fresh_after_duplicate']
            or state['short_pause_mode']=='regrip_required'
            or not state['short_pause_recovered']
            or state['long_pause_mode']!='regrip_required'
            or not state['held_after_long_pause_no_jump']
            or not state['reset_physics']
            or state['reset_modes']!={'left':'regrip_required','right':'regrip_required'}
            or state['held_after_reset_no_jump']>LIMITS['takeover_ctrl_jump_rad']
            or state['replay']['reason_mismatches_from_record']
            or not state['replay']['record_config_matches']
            or not state['diagnostic_write_failure_survives']
            or state['replay']['max_ctrl_difference_rad']>1e-7
            or state['replay']['max_qpos_difference_rad']>1e-7):
        report['failures'].append('takeover/pause/reset/record replay')
    report['status']='PASS' if not report['failures'] else 'FAIL'
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    safe_emit('AR5_USABILITY', {'status':report['status'],
        'report':str(args.report),'failures':report['failures'],
        'cases':{name:{side:{key:response[key] for key in
                ('actual_peak_m','actual_gain','actual_final_offset_m','reverse_latency_s')}
                for side,response in case['response'].items()}
                for name,case in report['cases'].items()}})
    if report['failures']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
