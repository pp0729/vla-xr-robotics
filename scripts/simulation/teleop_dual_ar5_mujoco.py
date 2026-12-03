"""Dual AR5 temporary-layout preview, automated check, and PICO teleoperation."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from threading import Event
import time
import os

import mujoco
import numpy as np

from ar5_dual_runtime import DualAR5


def safe_emit(label, payload):
    """Diagnostics must not terminate the physical control loop."""
    try:
        print(label+' '+json.dumps(payload, ensure_ascii=False,
                                   default=lambda value: value.tolist() if isinstance(value, np.ndarray)
                                   else value.item() if isinstance(value, np.generic)
                                   else repr(value)), flush=True)
    except (OSError, TypeError, ValueError):
        pass


def read_sdk_sample(client, grip_threshold):
    """Sequential SDK getters, bracketed by timestamps; not an atomic snapshot."""
    before = int(client.get_timestamp_ns())
    sample = {'timestamp_ns': None,
              'left': {'pose': None, 'grip': None},
              'right': {'pose': None, 'grip': None}}
    for side in ('left', 'right'):
        sample[side]['grip'] = float(client.get_key_value_by_name(side+'_grip'))
    for side in ('left', 'right'):
        if sample[side]['grip'] > grip_threshold:
            sample[side]['pose'] = client.get_pose_by_name(side+'_controller')
    after = int(client.get_timestamp_ns())
    sample['timestamp_ns'] = after
    return sample, {'before_ns': before, 'after_ns': after,
                    'read_window_ns': after-before, 'atomic': False}


class InputRecord:
    """Best-effort JSONL for one local teleop session; no training data semantics."""
    def __init__(self, path, sim):
        self.path = path
        self.file = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open('x', encoding='utf-8', buffering=1)
            self.write({'type': 'metadata', 'schema': 1,
                'description': 'Local XR input and AR5 simulation output; sequential SDK reads are not atomic',
                'clock': 'monotonic_ns is local; sdk timestamp origin is unknown',
                'pose_units': 'metres and quaternion xyzw',
                'joint_units': 'radians and radians/second',
                'config': {key: value for key, value in sim.config.items()
                           if key != 'vendor_velocity_limits_rad_s'},
                'vendor_velocity_limits_rad_s': sim.velocity_limits.tolist()})
        except (OSError, TypeError, ValueError) as exc:
            self.close()
            safe_emit('AR5_RECORD_ERROR', {'path': str(path), 'reason': str(exc)})

    def write(self, value):
        if self.file is None:
            return
        try:
            self.file.write(json.dumps(value, ensure_ascii=False, allow_nan=True,
                default=lambda item: item.tolist() if isinstance(item, np.ndarray)
                else item.item() if isinstance(item, np.generic) else repr(item))+'\n')
        except (OSError, TypeError, ValueError) as exc:
            self.close()
            safe_emit('AR5_RECORD_ERROR', {'path': str(self.path), 'reason': str(exc)})

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
            self.file = None


def cycle_record(sim, sample, read_info, now_ns, reason, sdk_error, event):
    return {'type': 'cycle', 'monotonic_ns': now_ns, 'sdk_read': read_info,
        'sample': sample, 'sdk_error': sdk_error, 'reason': reason,
        'arm_mode': sim.arm_mode.copy(),
        'request_pose_world': sim.last_diagnostic['request_pose'],
        'executable_pose_world': sim.last_diagnostic['executable_pose'],
        'arm_rejection': sim.last_diagnostic['arm_rejection'],
        'ctrl_rad': sim.data.ctrl.tolist(), 'qpos_rad': sim.data.qpos.tolist(),
        'qvel_rad_s': sim.data.qvel.tolist(),
        'actual_flange_pose_world': {side: sim.current_flange_pose(side).tolist()
                                      for side in ('left', 'right')},
        'faulted': sim.faulted, 'actual_contact_count': sim.data.ncon,
        'contact_event': event}


def load_config(path, mapping_path):
    config = json.loads(path.read_text())
    mapping = json.loads(mapping_path.read_text())
    if not mapping.get('layout_is_temporary') or len(mapping['joint_order']) != 14:
        raise ValueError('Missing temporary-layout joint mapping')
    config['vendor_velocity_limits_rad_s'] = [entry['velocity_rad_s'] for entry in mapping['joint_order']]
    return config


def check(sim):
    """Short structural and safety checks; 60 s cases live in closed-loop regression."""
    anchored, late, skipped = next_control_deadline(1.0, 1.055, 0.01)
    if (not np.isclose(anchored, 1.065) or not np.isclose(late, 0.055)
            or skipped != 6):
        raise AssertionError('Overrun scheduler would create catch-up bursts')
    model, data, robot = sim.model, sim.data, sim.robot
    if (model.nq, model.nu, model.nbody, model.nmesh, model.nexclude) != (14, 14, 19, 16, 4):
        raise AssertionError('Dual model topology/exclusions changed')
    if data.ncon or not np.allclose(model.actuator_ctrlrange, sim.bounds):
        raise AssertionError('Initial contacts or actuator limits changed')
    if not (np.all(model.jnt_limited) and np.all(model.jnt_actfrclimited)
            and np.all(model.actuator_ctrllimited) and np.all(model.actuator_forcelimited)):
        raise AssertionError('Position/effort constraints inactive')
    samples = [sim.initial.copy(), np.zeros(14)]
    for i in range(14):
        pose = sim.initial.copy()
        pose[i] += 0.05
        samples.append(pose)
    rng = np.random.default_rng(1405)
    samples += [rng.uniform(sim.bounds[:, 0]+0.1, sim.bounds[:, 1]-0.1)
                for _ in range(20)]
    max_fk_error = 0.0
    for pose in samples:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        sim.update_placo_from_mujoco()
        for side in ('left', 'right'):
            pl = robot.get_T_world_frame(sim.flange_names[side])
            mj = sim.current_flange_pose(side)
            max_fk_error = max(max_fk_error, float(np.max(np.abs(pl-mj))))
    if max_fk_error > 1e-8:
        raise AssertionError('Placo/MuJoCo flange FK mismatch')
    sim.reset_simulation()
    hold_error = 0.0
    for _ in range(30):
        sim.control_cycle()
        hold_error = max(hold_error, float(np.max(np.abs(data.qpos-sim.initial))))
    if hold_error > 0.015 or sim.faulted:
        raise AssertionError('Initial bent-pose hold failed')
    tracking = {}
    for i, name in enumerate(sim.joints):
        sim.reset_simulation()
        target = sim.initial.copy()
        target[i] += 0.03
        data.ctrl[:] = target
        for _ in range(30):
            sim.control_cycle()
        error = float(abs(data.qpos[i]-target[i]))
        if error > 0.015 or sim.faulted:
            raise AssertionError(name+' small tracking failed')
        tracking[name] = error
    sim.reset_simulation()
    sample = {'timestamp_ns': 1_000_000_000,
              'left': {'pose': [0, 0, 0, 0, 0, 0, 1], 'grip': 0.0},
              'right': {'pose': None, 'grip': 0.0}}

    def feed(now, *, fresh=True):
        if fresh:
            sample['timestamp_ns'] += 10_000_000
        return sim.update_xr(sample, now=now)

    feed(9.99)
    sample['left']['grip'] = 1.0
    if sim.arm_mode['left'] != 'ungripped':
        raise AssertionError('Grip changed without a new timestamp')
    if 'holding target' not in feed(10.0) or sim.arm_mode['left'] != 'takeover':
        raise AssertionError('Left grip takeover failed')
    sample['left']['pose'][0] = 0.02
    if feed(10.005, fresh=False) != 'holding target; no following arm':
        raise AssertionError('Repeated SDK stamp changed target')
    if feed(10.01) != 'accepted' or np.array_equal(data.ctrl, sim.initial):
        raise AssertionError('Fresh left input did not change ctrl')
    sample['left']['pose'][0] = 1.0
    feed(10.02)
    if not sim.blocked_until_release['left'] or sim.arm_mode['left'] != 'regrip_required':
        raise AssertionError('XR tracking jump did not require regrip')
    sample['left']['pose'][0] = 0.0
    feed(10.03)
    if not sim.blocked_until_release['left']:
        raise AssertionError('Tracking jump silently reacquired while held')
    sample['left']['grip'] = 0.0
    feed(10.04)
    if sim.blocked_until_release['left']:
        raise AssertionError('Release did not clear regrip requirement')
    sample['left']['grip'] = 1.0
    ctrl_before = data.ctrl.copy()
    feed(10.05)
    if sim.arm_mode['left'] != 'takeover' or not np.array_equal(ctrl_before, data.ctrl):
        raise AssertionError('Regrip jumped to an old target')
    sample['left']['grip'] = 0.0
    sample['right'] = {'pose': [0, 0, 0, 0, 0, 0, 1], 'grip': 1.0}
    feed(10.06)
    if sim.arm_mode['right'] != 'takeover':
        raise AssertionError('Right grip takeover failed')
    left_before = data.ctrl[:7].copy()
    sample['right']['pose'][0] = 0.02
    if feed(10.07) != 'accepted':
        raise AssertionError('Fresh right input rejected')
    if not np.array_equal(left_before, data.ctrl[:7]):
        raise AssertionError('Inactive left arm moved')
    sample['right']['pose'][0] = float('nan')
    feed(10.08)
    if (any(sim.refs.values()) or not sim.blocked_until_release['right']
            or not np.array_equal(data.ctrl, data.qpos)):
        raise AssertionError('Nonfinite XR input did not brake and require regrip')

    class InjectedSolver:
        def __init__(self, real, mode):
            self.real = real
            self.mode = mode
        def mask_dof(self, name):
            self.real.mask_dof(name)
        def unmask_dof(self, name):
            self.real.unmask_dof(name)
        def solve(self, apply):
            if self.mode == 'failure':
                raise RuntimeError('injected IK failure')
            q = sim.robot.state.q.copy()
            q[sim.placo_offsets[0]] = float('nan')
            sim.robot.state.q = q

    for mode in ('failure', 'nonfinite'):
        sim.reset_simulation()
        sample = {'timestamp_ns': 10**18,
                  'left': {'pose': [0, 0, 0, 0, 0, 0, 1], 'grip': 0.0},
                  'right': {'pose': None, 'grip': 0.0}}
        sim.update_xr(sample, now=20.0)
        sample['left']['grip'] = 1.0
        sample['timestamp_ns'] += 10_000_000
        sim.update_xr(sample, now=20.01)
        sample['timestamp_ns'] += 10_000_000
        sample['left']['pose'][0] = 0.02
        prior_q = robot.state.q.copy()
        real_solver = sim.solver
        sim.solver = InjectedSolver(real_solver, mode)
        try:
            reason = sim.update_xr(sample, now=20.02)
        finally:
            sim.solver = real_solver
        if (not reason.startswith('IK/control numerical fault') or not sim.faulted
                or not np.array_equal(data.ctrl, data.qpos)
                or not np.allclose(robot.state.q, prior_q, atol=1e-12)):
            raise AssertionError(mode+' IK fault did not brake and restore state')
    sim.reset_simulation()
    if sim.faulted or sim.arm_mode != {'left': 'regrip_required', 'right': 'regrip_required'}:
        raise AssertionError('R reset did not clear fault and require new takeover')

    print(json.dumps({'status': 'PASS', 'flange_fk_samples': len(samples),
                      'max_flange_fk_matrix_error': max_fk_error,
                      'initial_hold_s': 30*sim.dt, 'hold_max_joint_error_rad': hold_error,
                      'small_joint_tracking_errors_rad': tracking,
                      'safety_cases': ['stale poll', 'independent-clock timestamp',
                                       'left/right mapping', 'reversible soft boundary',
                                       'release/regrip', 'nonfinite input brake',
                                       'IK failure', 'nonfinite IK', 'full reset'],
                      'physics_timestep_s': sim.physics_dt,
                      'steps_per_control': sim.steps_per_control}, indent=2))


def run_preview(sim):
    from mujoco import viewer as mj_viewer
    with mj_viewer.launch_passive(sim.model, sim.data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.43]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 125
            viewer.cam.elevation = -18
            viewer.opt.geomgroup[0] = 0
            viewer.opt.geomgroup[1] = 1
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        while viewer.is_running():
            with viewer.lock():
                mujoco.mj_forward(sim.model, sim.data)
            viewer.sync()
            time.sleep(1/30)


def diagnostic_category(reason, sdk_error, diag, qpos_change):
    if reason.startswith('actual MuJoCo contact'):
        return 'actual_contact_fault_latched'
    if reason.startswith('IK/control numerical fault'):
        return 'numerical_fault_latched'
    if reason.startswith('candidate contact predicted'):
        return 'candidate_contact_rejected'
    if sdk_error:
        return 'no_input'
    if reason.startswith('XR timestamp') or reason.startswith('XR input'):
        return 'input_rejected'
    if reason.startswith('input blocked'):
        return 'input_blocked_until_release'
    if any(diag['arm_rejection'].values()):
        return 'arm_target_held_or_blocked'
    if reason.startswith('IK rejected'):
        return 'ik_no_action'
    if reason == 'accepted':
        if diag['ctrl_step_delta_rad'] <= 1e-9:
            return 'ik_no_action'
        if qpos_change <= 1e-9:
            return 'ctrl_changed_but_physics_static'
        return 'ctrl_changed_and_physics_moving'
    return 'waiting_for_grip_or_reference'


def next_control_deadline(deadline, completed_at, period):
    """Re-anchor after an overrun so wall-clock delay cannot cause catch-up bursts."""
    late = completed_at-deadline
    if late > 0:
        return completed_at+period, late, max(1, int(late//period)+1)
    return deadline+period, 0.0, 0


def run_teleop(sim, diagnostic=False, record_path=None):
    from mujoco import viewer as mj_viewer
    from xrobotoolkit_teleop.common.xr_client import XrClient
    client = XrClient()
    record = InputRecord(record_path, sim) if record_path is not None else None
    if record is not None:
        safe_emit('AR5_RECORD', {'path': str(record_path), 'enabled': record.file is not None})
    deadline = time.monotonic()+sim.dt
    last_report = time.monotonic()
    last_rejection = None
    rejection_report_time = float('-inf')
    overruns = 0
    max_late = 0.0
    reset_requested = Event()

    def on_key(key):
        if key in (ord('R'), ord('r')):
            reset_requested.set()

    try:
        with mj_viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0, 0, 0.43]
                viewer.cam.distance = 2.2
                viewer.cam.azimuth = 125
                viewer.cam.elevation = -18
                viewer.opt.geomgroup[0] = 0
                viewer.opt.geomgroup[1] = 1
            while viewer.is_running():
                if reset_requested.is_set():
                    with viewer.lock():
                        sim.reset_simulation()
                    reset_requested.clear()
                    deadline = time.monotonic()+sim.dt
                    if record is not None:
                        record.write({'type': 'reset', 'monotonic_ns': time.monotonic_ns()})
                    safe_emit('AR5_RESET', {'arm_mode': sim.arm_mode,
                        'instruction': 'release both grips, then grip again for takeover'})
                sample = {'timestamp_ns': None,
                          'left': {'pose': None, 'grip': None},
                          'right': {'pose': None, 'grip': None}}
                read_info = None
                sdk_error = None
                try:
                    sample, read_info = read_sdk_sample(client, sim.config['grip_threshold'])
                except (RuntimeError, ValueError, TypeError, KeyError) as exc:
                    sdk_error = str(exc)
                now_ns = time.monotonic_ns()
                with viewer.lock():
                    qpos_before = sim.data.qpos.copy()
                    reason = sim.update_xr(sample, now=now_ns*1e-9)
                    event = sim.control_cycle()
                    qpos_change = float(np.max(np.abs(sim.data.qpos-qpos_before)))
                category = diagnostic_category(reason, sdk_error,
                                               sim.last_diagnostic, qpos_change)
                viewer.sync()
                if event is not None:
                    safe_emit('AR5_CONTACT_EVENT', event)
                if record is not None:
                    record.write(cycle_record(sim, sample, read_info, now_ns,
                                              reason, sdk_error, event))
                rejected = {side: detail for side, detail in
                            sim.last_diagnostic['arm_rejection'].items() if detail}
                signature = (reason, tuple(sorted(rejected.items()))) if rejected else None
                now = time.monotonic()
                if signature is not None and (signature != last_rejection
                        or now-rejection_report_time >= 1.0):
                    safe_emit('AR5_REJECTION', {'reason': reason, 'arm_mode': sim.arm_mode,
                        'arm_rejection': rejected,
                        'target_delta_m': sim.last_diagnostic['target_delta_m'],
                        'target_delta_rad': sim.last_diagnostic['target_delta_rad'],
                        'raw_to_executable_m': sim.last_diagnostic['raw_to_executable_m'],
                        'flange_errors': sim.last_diagnostic['flange_errors'],
                        'candidate_contacts': sim.last_diagnostic['candidate_contacts'],
                        'actual_contact_count': sim.data.ncon})
                    rejection_report_time = now
                last_rejection = signature
                next_deadline, late, _ = next_control_deadline(deadline, now, sim.dt)
                if late:
                    overruns += 1
                    max_late = max(max_late, late)
                else:
                    time.sleep(deadline-now)
                if now-last_report >= 1.0:
                    safe_emit('AR5_STATE', {'left': sim.arm_mode['left'],
                        'right': sim.arm_mode['right'], 'reason': reason,
                        'category': category,
                        'timestamp_status': sim.timestamp_info['status'],
                        'grips': {side: sample[side]['grip'] for side in ('left', 'right')},
                        'faulted': sim.faulted, 'actual_contacts': sim.data.ncon})
                    if diagnostic:
                        safe_emit('AR5_DIAG', {'arm_mode': sim.arm_mode,
                            'category': category,
                            'sdk_read': read_info, 'sdk_error': sdk_error,
                            'timestamp': sim.timestamp_info,
                            'target_delta_m': sim.last_diagnostic['target_delta_m'],
                            'target_delta_rad': sim.last_diagnostic['target_delta_rad'],
                            'raw_to_executable_m': sim.last_diagnostic['raw_to_executable_m'],
                            'raw_to_executable_rad': sim.last_diagnostic['raw_to_executable_rad'],
                            'hand_increment_clipped': sim.last_diagnostic['hand_increment_clipped'],
                            'ik_status': sim.last_diagnostic['ik_status'],
                            'flange_errors': sim.last_diagnostic['flange_errors'],
                            'ctrl_step_delta_rad': sim.last_diagnostic['ctrl_step_delta_rad'],
                            'ctrl_rate_rad_s': sim.last_diagnostic['ctrl_rate_rad_s'],
                            'actual_rate_rad_s': sim.last_diagnostic['actual_rate_rad_s'],
                            'joint_tracking_error_rad': float(np.max(np.abs(
                                sim.data.ctrl-sim.data.qpos))),
                            'blocked_until_release': sim.blocked_until_release,
                            'arm_rejection': sim.last_diagnostic['arm_rejection'],
                            'control_overruns_last_second': overruns,
                            'max_late_ms_last_second': max_late*1000})
                    overruns = 0
                    max_late = 0.0
                    last_report = now
                deadline = next_deadline
    finally:
        if record is not None:
            record.close()
        client.close()


def replay_record(sim, path, report_path=None, diagnostic=False):
    """Headless reproduction through update_xr, Placo, ctrl and MuJoCo physics."""
    first_ns = None
    cycles = 0
    max_ctrl_diff = 0.0
    max_qpos_diff = 0.0
    reason_changes = 0
    contact_events = 0
    counts = Counter()
    last_report_second = -1
    record_config_matches = None
    with path.open(encoding='utf-8') as source:
        for line in source:
            item = json.loads(line)
            if item['type'] == 'metadata':
                record_config_matches = (item.get('config') == {
                    key: value for key, value in sim.config.items()
                    if key != 'vendor_velocity_limits_rad_s'} and
                    item.get('vendor_velocity_limits_rad_s') ==
                    sim.velocity_limits.tolist())
                continue
            if item['type'] == 'reset':
                sim.reset_simulation()
                continue
            if item['type'] != 'cycle':
                continue
            now_ns = int(item['monotonic_ns'])
            if first_ns is None:
                first_ns = now_ns
            reason = sim.update_xr(item['sample'], now=now_ns*1e-9)
            event = sim.control_cycle()
            elapsed_second = int((now_ns-first_ns)*1e-9)
            if diagnostic and elapsed_second != last_report_second:
                safe_emit('AR5_DIAG', {'replay': True, 'time_s': elapsed_second,
                    'arm_mode': sim.arm_mode, 'reason': reason,
                    'timestamp': sim.timestamp_info,
                    'flange_errors': sim.last_diagnostic['flange_errors'],
                    'arm_rejection': sim.last_diagnostic['arm_rejection'],
                    'ctrl_rate_rad_s': sim.last_diagnostic['ctrl_rate_rad_s'],
                    'actual_rate_rad_s': sim.last_diagnostic['actual_rate_rad_s']})
                last_report_second = elapsed_second
            cycles += 1
            counts[reason] += 1
            reason_changes += reason != item['reason']
            contact_events += event is not None
            max_ctrl_diff = max(max_ctrl_diff, float(np.max(np.abs(
                sim.data.ctrl-np.asarray(item['ctrl_rad'])))))
            max_qpos_diff = max(max_qpos_diff, float(np.max(np.abs(
                sim.data.qpos-np.asarray(item['qpos_rad'])))))
    if cycles == 0:
        raise ValueError('No XR cycles in replay input')
    result = {'source': str(path), 'cycles': cycles,
        'sim_time_s': float(sim.data.time), 'reason_counts': dict(counts),
        'reason_mismatches_from_record': reason_changes,
        'max_ctrl_difference_rad': max_ctrl_diff,
        'max_qpos_difference_rad': max_qpos_diff,
        'record_config_matches': record_config_matches,
        'contact_events': contact_events, 'final_arm_mode': sim.arm_mode}
    if report_path is not None:
        report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    safe_emit('AR5_REPLAY', result)
    return result


def check_contact(sim, report_path):
    """No-PICO direct-servo collision regression for the temporary dual layout."""
    target = np.array([-0.144, 0.474, -0.345, 0.519, -0.406, 0.384, -0.364,
                       0.299, 0.49, 0.35, 0.516, 0.47, -0.421, -0.432])
    before = sim.state_record()
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    physics_before = np.empty(mujoco.mj_stateSize(sim.model, state_spec))
    mujoco.mj_getState(sim.model, sim.data, physics_before, state_spec)
    qacc_before = sim.data.qacc.copy()
    candidate_contacts = sim.probe_candidate_contacts(target)
    physics_after = np.empty_like(physics_before)
    mujoco.mj_getState(sim.model, sim.data, physics_after, state_spec)
    if (not candidate_contacts or sim.state_record() != before
            or not np.array_equal(physics_before, physics_after)
            or not np.array_equal(qacc_before, sim.data.qacc)):
        raise AssertionError('Candidate probe did not detect contact or changed live physics state')
    if any(contact['normal_force_N'] is not None for contact in candidate_contacts):
        raise AssertionError('Static candidate incorrectly reported a physical force')
    event = None
    for cycle in range(100):
        sim.data.ctrl[:] = np.clip(target, sim.data.ctrl-sim.velocity_limits*sim.dt,
                                   sim.data.ctrl+sim.velocity_limits*sim.dt)
        sim.last_good_target = sim.data.ctrl.copy()
        sim.last_candidate_target = target.copy()
        event = sim.control_cycle()
        if event is not None:
            break
    if event is None or not sim.faulted:
        raise AssertionError('Direct-servo regression did not reach the expected contact')
    if not all(c['normal_force_N'] is not None for c in event['contacts_actual']):
        raise AssertionError('Actual contact force missing')
    held_ctrl = sim.data.ctrl.copy()
    sample = {'timestamp_ns': 5_000_000_000,
              'left': {'pose': [0, 0, 0, 0, 0, 0, 1], 'grip': 0.0},
              'right': {'pose': [0, 0, 0, 0, 0, 0, 1], 'grip': 1.0}}
    rejection = sim.update_xr(sample, now=10.0)
    if 'contact' not in rejection or not np.array_equal(held_ctrl, sim.data.ctrl):
        raise AssertionError('Fault latch accepted a new target or changed ctrl')
    for _ in range(20):
        if sim.control_cycle() is not None:
            raise AssertionError('Contact event emitted repeatedly')
    sim.reset_simulation()
    if (sim.faulted or sim.fault_snapshot is not None or sim.last_candidate_target is not None
            or any(sim.refs.values()) or any(sim.active.values()) or sim.last_timestamp is not None
            or not np.array_equal(sim.data.qpos, sim.initial)
            or not np.array_equal(sim.data.ctrl, sim.initial)
            or not np.array_equal(sim.data.qvel, np.zeros(14)) or sim.data.ncon):
        raise AssertionError('Reset did not restore complete physical and input state')
    for side in ('left', 'right'):
        if not np.allclose(sim.tasks[side].T_world_frame, sim.current_flange_pose(side)):
            raise AssertionError(side+' IK task was not reset to flange pose')
    sim.update_xr(sample, now=11.0)
    if sim.arm_mode['right'] != 'regrip_required':
        raise AssertionError('Post-reset held grip bypassed release requirement')
    sample['timestamp_ns'] += 10_000_000
    sample['right']['grip'] = 0.0
    sim.update_xr(sample, now=11.01)
    sample['timestamp_ns'] += 10_000_000
    sample['right']['grip'] = 1.0
    sim.update_xr(sample, now=11.02)
    if sim.arm_mode['right'] != 'takeover':
        raise AssertionError('Post-reset release/regrip did not establish a new reference')
    if not np.array_equal(sim.data.ctrl, sim.initial):
        raise AssertionError('Post-reset grip chased an old joint target')
    # Force only the rejection decision; IK and its state changes are real.
    # This checks that the candidate-refusal branch restores the Placo state
    # and physical qpos/qvel while braking ctrl but allowing a safe reverse.
    sample['timestamp_ns'] += 10_000_000
    sample['right']['pose'][0] = 0.04
    prior_robot_q = sim.robot.state.q.copy()
    prior_qpos = sim.data.qpos.copy()
    prior_qvel = sim.data.qvel.copy()
    prior_time = float(sim.data.time)
    original_probe = sim.probe_candidate_contacts
    sim.probe_candidate_contacts = lambda candidate: candidate_contacts
    try:
        predicted_rejection = sim.update_xr(sample, now=11.03)
    finally:
        sim.probe_candidate_contacts = original_probe
    if (not predicted_rejection.startswith('candidate contact predicted')
            or not np.array_equal(prior_qpos, sim.data.qpos)
            or not np.array_equal(prior_qvel, sim.data.qvel)
            or prior_time != sim.data.time
            or not np.allclose(prior_robot_q, sim.robot.state.q, atol=1e-12)
            or not np.array_equal(sim.data.ctrl, sim.data.qpos)
            or sim.blocked_until_release['right']
            or sim.arm_mode['right'] != 'limited'):
        raise AssertionError('Candidate rejection failed to brake or changed physical state')
    report = {'status': 'PASS', 'method': 'direct position-servo trajectory without PICO/IK',
              'candidate_target_rad': target.tolist(),
              'candidate_static_contacts': candidate_contacts,
              'candidate_probe_preserved_live_state': True,
              'first_contact_cycle': cycle, 'first_actual_contact': event,
              'post_fault_rejection': rejection,
              'ctrl_held_on_fault_rad': held_ctrl.tolist(),
              'event_emitted_once': True, 'reset_complete': True,
              'post_reset_grip_rebased_without_jump': True,
              'candidate_rejection_preserved_physical_state': True,
              'candidate_rejection_braked_ctrl': True,
              'candidate_rejection_reason': predicted_rejection}
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'status': 'PASS', 'report': str(report_path),
                      'first_contact_time_s': event['pre_step']['time_s'],
                      'actual_contacts': len(event['contacts_actual']),
                      'predicted_contacts_at_endpoint': len(candidate_contacts),
                      'max_actual_normal_force_N': max(c['normal_force_N'] for c in event['contacts_actual']),
                      'max_torque_saturation_fraction': event['max_torque_saturation_fraction'],
                      'reset_complete': True}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['preview', 'check', 'contact-check', 'teleop', 'replay'], required=True)
    parser.add_argument('--diagnostic', action='store_true', help='Print one AR5 input/IK/control diagnostic record per second in teleop mode')
    parser.add_argument('--record-input', type=Path, help='Override the default unique /tmp JSONL input record path')
    parser.add_argument('--no-record', action='store_true', help='Disable the default real-input recording')
    parser.add_argument('--replay-input', type=Path, help='Saved JSONL input to replay without PICO or GUI')
    parser.add_argument('--replay-report', type=Path, help='Optional JSON replay comparison report')
    parser.add_argument('--contact-report', type=Path, default=Path('/tmp/ar5_contact_check.json'),
                        help='JSON evidence path for the no-PICO contact check')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--urdf', type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    dual = root/'third_party/rokae_ar5_v2/derived/dual'
    cfg = args.config or root/'configs/rokae_ar5_v2.json'
    model = args.model or dual/'dual.xml'
    urdf = args.urdf or dual/'dual.urdf'
    config = load_config(cfg, model.parent/'layout_and_mapping.json')
    sim = DualAR5(model, urdf, config)
    print(f'AR5 V2 temporary layout; {sim.model.nq} joints/actuators; '
          f'{sim.physics_dt:g}s physics; {sim.steps_per_control} steps per {sim.dt:g}s control cycle', flush=True)
    print(f'AR5 mapping: translation={config["scale_factor"]:g} m flange/m hand; '
          f'orientation=1:1 relative rotation (no scale); '
          f'executable target caps={sim.hand_linear_speed:g} m/s, '
          f'{sim.hand_angular_speed:g} rad/s; final joint ctrl caps='
          f'{sim.work_velocity:g} rad/s, {sim.work_acceleration:g} rad/s^2', flush=True)
    print(f'AR5 frames: SDK pose [x,y,z,qx,qy,qz,qw] in headset tracking axes -> fixed '
          f'R_HEADSET_TO_WORLD -> MuJoCo world; relative world rotation left-multiplies '
          f'the acquired flange pose. Left controller -> left arm; right -> right. '
          f'Working radius={sim.workspace_radius:g} m flange / '
          f'{sim.workspace_radius/config["scale_factor"]:g} m hand; '
          f'orientation={sim.workspace_angle:g} rad. Boundary is reversible while gripping.', flush=True)
    if args.mode == 'check':
        check(sim)
    elif args.mode == 'contact-check':
        check_contact(sim, args.contact_report)
    elif args.mode == 'preview':
        run_preview(sim)
    elif args.mode == 'replay':
        if args.replay_input is None:
            parser.error('--mode replay requires --replay-input')
        replay_record(sim, args.replay_input, args.replay_report, args.diagnostic)
    else:
        record_path = (None if args.no_record else args.record_input or
            Path('/tmp')/('ar5_pico_input_'+datetime.now().strftime('%Y%m%d_%H%M%S')+
                          f'_{os.getpid()}.jsonl'))
        run_teleop(sim, diagnostic=args.diagnostic, record_path=record_path)


if __name__ == '__main__':
    main()
