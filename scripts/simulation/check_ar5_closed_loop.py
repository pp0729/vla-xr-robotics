"""Deterministic, headless XR-to-IK-to-MuJoCo AR5 regression (synthetic input)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import meshcat.transformations as tf
import mujoco
import numpy as np

from ar5_dual_runtime import DualAR5, R_HEADSET_TO_WORLD, angular_distance
from teleop_dual_ar5_mujoco import load_config


LIMITS = {
    'normal_min_actual_flange_range_m': 0.012,
    'normal_min_actual_orientation_range_rad': 0.015,
    'normal_min_accepted_fraction': 0.95,
    'normal_max_actual_target_error_m': 0.03,
    'normal_max_joint_tracking_error_rad': 0.03,
    'max_ctrl_speed_rad_s': 0.8,
    'max_actual_joint_speed_rad_s': 0.8,
    'max_torque_fraction': 1.0,
    'roundtrip_min_actual_outward_m': 0.012,
    'roundtrip_min_return_completion': 0.75,
    'roundtrip_max_final_offset_m': 0.01,
    'roundtrip_max_reverse_latency_s': 0.5,
    'roundtrip_min_wrist_rotation_rad': 0.03,
}


def make_sim(root, config_path):
    dual = root/'third_party/rokae_ar5_v2/derived/dual'
    config = load_config(config_path, dual/'layout_and_mapping.json')
    return DualAR5(dual/'dual.xml', dual/'dual.urdf', config)


def pose(x=0.0, y=0.0, z=0.0, angle=0.0):
    quat = tf.quaternion_about_axis(angle, [0, 0, 1])
    return [x, y, z, quat[1], quat[2], quat[3], quat[0]]


def wave(t, side, *, amplitude=0.06):
    phase = 0.0 if side == 'left' else 1.0
    x = amplitude*(np.sin(2*np.pi*t/18+phase)-np.sin(phase))
    y = 0.015*(np.sin(2*np.pi*t/23+phase)-np.sin(phase))
    z = 0.01*(np.sin(2*np.pi*t/19+phase)-np.sin(phase))
    a = 0.05*(np.sin(2*np.pi*t/21+phase)-np.sin(phase))
    return pose(x, y, z, a)


def sample(stamp, left_pose, left_grip, right_pose, right_grip):
    return {'timestamp_ns': int(stamp),
            'left': {'pose': left_pose, 'grip': float(left_grip)},
            'right': {'pose': right_pose, 'grip': float(right_grip)}}


def normal_sample(t):
    stamp = 1_000_000_000+int(t*1e9)
    if t < 15:
        return 'left_only', sample(stamp, wave(t, 'left'), 1, None, 0)
    if t < 29.8:
        return 'right_only', sample(stamp, None, 0, wave(t-15, 'right'), 1)
    if t < 30.2:
        return 'transition_release', sample(stamp, None, 0, None, 0)
    if t < 45:
        return 'both', sample(stamp, wave(t-30.2, 'left'), 1,
                              wave(t-30.2, 'right'), 1)
    if t < 45.15:
        return 'short_input_pause', sample(1_000_000_000+int(45*1e9),
                                     wave(44.8-30.2, 'left'), 1,
                                     wave(44.8-30.2, 'right'), 1)
    if t < 48:
        return 'input_recovered', sample(stamp, wave(t-30.2, 'left'), 1,
                                         wave(t-30.2, 'right'), 1)
    if t < 50:
        return 'input_recovery', sample(stamp, wave(t-48, 'left'), 1,
                                        wave(t-48, 'right'), 1)
    if t < 52:
        return 'released', sample(stamp, None, 0, None, 0)
    return 'regrip_both', sample(stamp, wave(t-52, 'left'), 1,
                                 wave(t-52, 'right'), 1)


def overlimit_sample(t):
    stamp = 2_000_000_000+int(t*1e9)
    right = wave(t, 'right')
    if t < 15:
        return 'ramp_out', sample(stamp, pose(0.48*t/15), 1, right, 1)
    if t < 30:
        return 'push_beyond_soft_boundary', sample(stamp, pose(0.48+0.12*(t-15)/15), 1, right, 1)
    if t < 45:
        return 'reverse_while_gripping', sample(stamp, pose(0.60*(1-(t-30)/15)), 1, right, 1)
    if t < 47:
        return 'release', sample(stamp, None, 0, right, 1)
    return 'regrip', sample(stamp, pose(0.04*np.sin(2*np.pi*(t-47)/12)), 1,
                            right, 1)


class Metrics:
    def __init__(self, sim, name):
        self.sim = sim
        self.name = name
        self.initial = {side: sim.current_flange_pose(side).copy() for side in ('left', 'right')}
        self.max_actual_pos = {side: 0.0 for side in self.initial}
        self.max_actual_angle = {side: 0.0 for side in self.initial}
        self.max_target_pos = {side: 0.0 for side in self.initial}
        self.max_target_angle = {side: 0.0 for side in self.initial}
        self.max_tracking_m = {side: 0.0 for side in self.initial}
        self.max_tracking_rad = {side: 0.0 for side in self.initial}
        self.max_ctrl_q_error = 0.0
        self.max_ctrl_speed = 0.0
        self.max_nominal_ctrl_speed = 0.0
        self.max_actual_speed = 0.0
        self.max_torque_fraction = 0.0
        self.min_joint_margin = float('inf')
        self.reasons = Counter()
        self.segment_counts = {}
        self.events = []
        self.times_ms = []
        self.active_cycles = 0
        self.accepted_active_cycles = 0
        self.braking_cycles = 0
        self.arm_cycles = {side: {'accepted': 0, 'blocked': 0, 'active': 0}
                           for side in ('left', 'right')}
        self.first_block_time = None
        self.last_block_time = None
        self.blocked_qpos_first = None
        self.blocked_qpos_last = None

    def record(self, label, reason, event, elapsed_s, previous_ctrl):
        sim = self.sim
        self.reasons[reason] += 1
        self.segment_counts.setdefault(label, Counter())[reason] += 1
        self.times_ms.append(elapsed_s*1000)
        if event is not None:
            self.events.append(event)
        if any(sim.active.values()) or any(sim.blocked_until_release.values()):
            self.active_cycles += 1
            if reason == 'accepted':
                self.accepted_active_cycles += 1
        if any(sim.blocked_until_release.values()):
            self.braking_cycles += 1
        self.max_ctrl_q_error = max(self.max_ctrl_q_error,
                                    float(np.max(np.abs(sim.data.ctrl-sim.data.qpos))))
        self.max_ctrl_speed = max(self.max_ctrl_speed,
                                  float(np.max(np.abs(sim.data.ctrl-previous_ctrl)))/sim.dt)
        if reason == 'accepted':
            self.max_nominal_ctrl_speed = max(self.max_nominal_ctrl_speed,
                float(np.max(np.abs(sim.data.ctrl-previous_ctrl)))/sim.dt)
        for side in ('left', 'right'):
            if sim.active[side]:
                self.arm_cycles[side]['active'] += 1
                if reason == 'accepted':
                    self.arm_cycles[side]['accepted'] += 1
            if sim.blocked_until_release[side]:
                self.arm_cycles[side]['blocked'] += 1
        self.max_actual_speed = max(self.max_actual_speed,
                                    float(np.max(np.abs(sim.data.qvel))))
        caps = sim.model.actuator_forcerange[:, 1]
        self.max_torque_fraction = max(self.max_torque_fraction,
            float(np.max(np.abs(sim.data.actuator_force)/caps)))
        self.min_joint_margin = min(self.min_joint_margin,
            float(np.min(np.minimum(sim.data.qpos-sim.bounds[:, 0],
                                    sim.bounds[:, 1]-sim.data.qpos))))
        for side in ('left', 'right'):
            actual = sim.current_flange_pose(side)
            target = sim.tasks[side].T_world_frame
            origin = self.initial[side]
            self.max_actual_pos[side] = max(self.max_actual_pos[side],
                float(np.linalg.norm(actual[:3, 3]-origin[:3, 3])))
            self.max_actual_angle[side] = max(self.max_actual_angle[side],
                angular_distance(origin, actual))
            if sim.active[side] and reason == 'accepted':
                self.max_target_pos[side] = max(self.max_target_pos[side],
                    float(np.linalg.norm(target[:3, 3]-origin[:3, 3])))
                self.max_target_angle[side] = max(self.max_target_angle[side],
                    angular_distance(origin, target))
                self.max_tracking_m[side] = max(self.max_tracking_m[side],
                    float(np.linalg.norm(target[:3, 3]-actual[:3, 3])))
                self.max_tracking_rad[side] = max(self.max_tracking_rad[side],
                    angular_distance(target, actual))

    def summary(self):
        sim = self.sim
        return {'name': self.name, 'simulation_time_s': float(sim.data.time),
            'target_flange_range_m': self.max_target_pos,
            'actual_flange_range_m': self.max_actual_pos,
            'target_flange_rotation_range_rad': self.max_target_angle,
            'actual_flange_rotation_range_rad': self.max_actual_angle,
            'max_target_actual_flange_error_m': self.max_tracking_m,
            'max_target_actual_flange_error_rad': self.max_tracking_rad,
            'max_joint_ctrl_tracking_error_rad': self.max_ctrl_q_error,
            'max_ctrl_speed_rad_s': self.max_ctrl_speed,
            'max_nominal_ctrl_speed_rad_s': self.max_nominal_ctrl_speed,
            'max_actual_speed_rad_s': self.max_actual_speed,
            'max_actuator_force_fraction': self.max_torque_fraction,
            'min_vendor_joint_margin_rad': self.min_joint_margin,
            'reasons': dict(self.reasons),
            'segments': {k: dict(v) for k, v in self.segment_counts.items()},
            'active_cycles': self.active_cycles,
            'accepted_active_cycles': self.accepted_active_cycles,
            'accepted_active_fraction': self.accepted_active_cycles/max(1, self.active_cycles),
            'arm_cycles': self.arm_cycles,
            'contact_events': self.events,
            'control_ms_p50': float(np.percentile(self.times_ms, 50)),
            'control_ms_p99': float(np.percentile(self.times_ms, 99)),
            'control_ms_max': float(np.max(self.times_ms)),
            'cycles_over_10ms': int(np.sum(np.array(self.times_ms)>10.0))}


def run_60s(sim, name, generator):
    metrics = Metrics(sim, name)
    first_block = None
    last_block = None
    for cycle in range(6000):
        t = cycle*sim.dt
        label, xr = generator(t)
        previous_ctrl = sim.data.ctrl.copy()
        tick = time.perf_counter()
        reason = sim.update_xr(xr, now=100+t)
        event = sim.control_cycle()
        elapsed = time.perf_counter()-tick
        metrics.record(label, reason, event, elapsed, previous_ctrl)
        if sim.blocked_until_release['left'] and t < 45 and name == 'overlimit_60s':
            if first_block is None:
                first_block = {'time_s': t, 'qpos': sim.data.qpos[:7].copy().tolist(),
                               'ctrl': sim.data.ctrl[:7].copy().tolist()}
            last_block = {'time_s': t, 'qpos': sim.data.qpos[:7].copy().tolist(),
                          'ctrl': sim.data.ctrl[:7].copy().tolist()}
    result = metrics.summary()
    if name == 'overlimit_60s':
        result['first_left_block'] = first_block
        result['last_left_block_before_release'] = last_block
        if first_block and last_block:
            result['left_post_block_joint_drift_rad'] = float(np.max(np.abs(
                np.array(last_block['qpos'])-np.array(first_block['qpos']))))
    return result


def initial_hold(sim, seconds=10):
    metrics = Metrics(sim, 'initial_hold')
    for cycle in range(int(seconds/sim.dt)):
        t = cycle*sim.dt
        xr = sample(4_000_000_000+cycle*10_000_000, None, 0, None, 0)
        prior = sim.data.ctrl.copy()
        tick = time.perf_counter()
        reason = sim.update_xr(xr, now=400+t)
        event = sim.control_cycle()
        metrics.record('hold', reason, event, time.perf_counter()-tick, prior)
    return metrics.summary()


def run_roundtrip(sim, name, sides, hand_out_m, out_time_s, wrist_rad=0.0):
    """Held-grip hand travel, then immediate reverse, through the real simulation path."""
    outward = {'left': np.array([-1.0, 0.0, 0.0]),
               'right': np.array([1.0, 0.0, 0.0])}
    origin = {side: sim.current_flange_pose(side).copy() for side in sides}
    measured = {side: [] for side in sides}
    executable = {side: [] for side in sides}
    max_exec_linear_speed = 0.0
    max_exec_angular_speed = 0.0
    metrics = Metrics(sim, name)
    total_s = 1+2*out_time_s+2
    first_rejection = None
    for cycle in range(round(total_s/sim.dt)):
        t = cycle*sim.dt
        if t < 1:
            fraction = 0.0
        elif t < 1+out_time_s:
            fraction = (t-1)/out_time_s
        elif t < 1+2*out_time_s:
            fraction = 1-(t-1-out_time_s)/out_time_s
        else:
            fraction = 0.0
        xr = {'timestamp_ns': 6_000_000_000+cycle*10_000_000}
        before_exec = {side: sim.executable_target[side].copy()
                       for side in sides if sim.executable_target[side] is not None}
        for side in ('left', 'right'):
            if side not in sides:
                xr[side] = {'pose': None, 'grip': 0.0}
                continue
            raw_position = R_HEADSET_TO_WORLD.T @ (outward[side]*hand_out_m*fraction)
            angle = (1 if side == 'left' else -1)*wrist_rad*fraction
            quat = tf.quaternion_about_axis(angle, [0, 0, 1])
            xr[side] = {'pose': [*raw_position, quat[1], quat[2], quat[3], quat[0]],
                        'grip': 1.0}
        previous_ctrl = sim.data.ctrl.copy()
        tick = time.perf_counter()
        reason = sim.update_xr(xr, now=500+t)
        for side in sides:
            after = sim.executable_target[side]
            if side in before_exec and after is not None:
                prior = before_exec[side]
                max_exec_linear_speed = max(max_exec_linear_speed,
                    float(np.linalg.norm(after[:3, 3]-prior[:3, 3]))/sim.dt)
                max_exec_angular_speed = max(max_exec_angular_speed,
                    angular_distance(prior, after)/sim.dt)
            executable[side].append(None if after is None else
                float(np.dot(after[:3, 3]-origin[side][:3, 3], outward[side])))
        event = sim.control_cycle()
        metrics.record('outward_return', reason, event, time.perf_counter()-tick, previous_ctrl)
        if first_rejection is None and (reason.startswith('IK rejected')
                or any(sim.last_diagnostic['arm_rejection'].values())):
            first_rejection = {'time_s': t, 'reason': reason,
                'arm_rejection': sim.last_diagnostic['arm_rejection'].copy(),
                'flange_errors': sim.last_diagnostic['flange_errors'].copy()}
        for side in sides:
            actual = sim.current_flange_pose(side)
            measured[side].append(float(np.dot(actual[:3, 3]-origin[side][:3, 3],
                                               outward[side])))
    result = metrics.summary()
    reverse_index = round((1+out_time_s)/sim.dt)
    responses = {}
    for side in sides:
        distances = np.asarray(measured[side])
        at_reverse = float(distances[reverse_index])
        reverse_latency = None
        for index in range(reverse_index+1, len(distances)):
            if distances[index] <= at_reverse-0.001:
                reverse_latency = (index-reverse_index)*sim.dt
                break
        outward_peak = float(np.max(distances[:reverse_index+1]))
        final = float(distances[-1])
        responses[side] = {'actual_outward_peak_m': outward_peak,
            'actual_at_reverse_m': at_reverse, 'actual_final_offset_m': final,
            'return_completion_fraction': 1-abs(final)/max(outward_peak, 1e-9),
            'reverse_latency_s': reverse_latency,
            'executable_at_reverse_m': executable[side][reverse_index],
            'executable_final_offset_m': executable[side][-1]}
    result.update({'input_source': 'synthetic held-grip XR, not PICO replay',
        'hand_outward_m': hand_out_m, 'outward_duration_s': out_time_s,
        'wrist_rotation_rad': wrist_rad, 'response': responses,
        'max_executable_linear_speed_m_s': max_exec_linear_speed,
        'max_executable_angular_speed_rad_s': max_exec_angular_speed,
        'configured_executable_linear_speed_m_s': sim.hand_linear_speed,
        'configured_executable_angular_speed_rad_s': sim.hand_angular_speed,
        'first_rejection': first_rejection})
    return result


def seeded_case(sim, seed, goal, sides, name, seconds=10):
    sim.data.qpos[:] = seed
    sim.data.qvel[:] = 0
    sim.data.ctrl[:] = seed
    sim.data.time = 0
    mujoco.mj_forward(sim.model, sim.data)
    if sim.data.ncon:
        raise AssertionError(name+' seed already contacts')
    sim.last_good_target = np.array(seed, dtype=float)
    sim.last_ctrl_rate[:] = 0
    sim.invalidate('synthetic near-contact seed', brake=False)
    goal_data = mujoco.MjData(sim.model)
    goal_data.qpos[:] = goal
    mujoco.mj_forward(sim.model, goal_data)
    goal_contacts = sim.contact_records(goal_data, actual=False)
    if not goal_contacts:
        raise AssertionError(name+' goal does not contain expected model contact')
    # Compare exactly the same joint pose in Placo's URDF collision backend.
    # Do not use Placo's default all-pair constraint without this audit.
    placo_goal = sim.robot.state.q.copy()
    for i, offset in enumerate(sim.placo_offsets):
        placo_goal[offset] = goal[i]
    sim.robot.state.q = placo_goal
    sim.robot.update_kinematics()
    placo_pairs = [[collision.bodyA.removesuffix('_0'), collision.bodyB.removesuffix('_0')]
                   for collision in sim.robot.self_collisions(False)]
    sim.update_placo_from_mujoco()
    mu_pairs = {frozenset(contact['body_names']) for contact in goal_contacts}
    matched_pairs = [pair for pair in placo_pairs if frozenset(pair) in mu_pairs]
    basis = np.eye(4)
    basis[:3, :3] = R_HEADSET_TO_WORLD
    basis_quat = tf.quaternion_from_matrix(basis)
    raw_goals = {}
    for side in sides:
        initial = sim.current_flange_pose(side)
        body = goal_data.body(sim.flange_names[side])
        final = tf.quaternion_matrix(body.xquat.copy())
        final[:3, 3] = body.xpos.copy()
        delta_pos = R_HEADSET_TO_WORLD.T @ ((final[:3, 3]-initial[:3, 3])
                                               /sim.config['scale_factor'])
        world_delta = np.eye(4)
        world_delta[:3, :3] = final[:3, :3] @ initial[:3, :3].T
        world_quat = tf.quaternion_from_matrix(world_delta)
        raw_quat = tf.quaternion_multiply(
            tf.quaternion_multiply(tf.quaternion_conjugate(basis_quat), world_quat), basis_quat)
        raw_goals[side] = (delta_pos, raw_quat)
    metrics = Metrics(sim, name)
    first_reject = None
    for cycle in range(int(seconds/sim.dt)):
        t = cycle*sim.dt
        fraction = min(1.0, t/5.0)
        state = {}
        for side in ('left', 'right'):
            if side in sides:
                delta_pos, delta_quat = raw_goals[side]
                quat = tf.quaternion_slerp([1, 0, 0, 0], delta_quat, fraction)
                state[side] = {'pose': [*(delta_pos*fraction), quat[1], quat[2], quat[3], quat[0]],
                               'grip': 1.0}
            else:
                state[side] = {'pose': None, 'grip': 0.0}
        xr = {'timestamp_ns': 3_000_000_000+cycle*10_000_000, **state}
        prior = sim.data.ctrl.copy()
        tick = time.perf_counter()
        reason = sim.update_xr(xr, now=200+t)
        event = sim.control_cycle()
        metrics.record('near_contact', reason, event, time.perf_counter()-tick, prior)
        if first_reject is None and reason not in ('accepted', 'holding target; no following arm'):
            first_reject = {'time_s': t, 'reason': reason,
                            'candidate_contacts': sim.last_diagnostic['candidate_contacts'],
                            'arm_rejection': sim.last_diagnostic['arm_rejection']}
    result = metrics.summary()
    result['goal_static_contacts'] = goal_contacts
    result['goal_placo_collision_pairs'] = placo_pairs
    result['goal_mujoco_placo_matching_pairs'] = matched_pairs
    result['first_rejection'] = first_reject
    result['reset_after_case'] = None
    sim.reset_simulation()
    result['reset_after_case'] = {'no_contact': sim.data.ncon == 0,
        'qpos_initial': bool(np.array_equal(sim.data.qpos, sim.initial)),
        'qvel_zero': bool(np.array_equal(sim.data.qvel, np.zeros(14))),
        'ctrl_initial': bool(np.array_equal(sim.data.ctrl, sim.initial)),
        'fault_clear': not sim.faulted,
        'input_refs_clear': not any(sim.refs.values())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--report', type=Path, default=Path('/tmp/ar5_closed_loop_regression.json'))
    args = parser.parse_args()
    root = args.project_root.resolve()
    cfg = args.config or root/'configs/rokae_ar5_v2.json'
    report = {'input_source': 'deterministic synthetic XR samples; not exact PICO replay',
              'control_path': 'DualAR5.update_xr -> Placo IK -> ctrl -> MuJoCo mj_step',
              'predeclared_limits': LIMITS, 'cases': {}, 'failures': []}
    normal_sim = make_sim(root, cfg)
    hold_sim = make_sim(root, cfg)
    hold = initial_hold(hold_sim)
    report['cases']['initial_hold'] = hold
    if (hold['contact_events'] or hold['max_joint_ctrl_tracking_error_rad'] > 0.03
            or max(hold['actual_flange_range_m'].values()) > 0.03):
        report['failures'].append('initial hold drift or contact')
    normal = run_60s(normal_sim, 'normal_60s', normal_sample)
    report['cases']['normal_60s'] = normal
    for side in ('left', 'right'):
        if normal['actual_flange_range_m'][side] < LIMITS['normal_min_actual_flange_range_m']:
            report['failures'].append('normal '+side+' actual flange displacement too small')
        if normal['actual_flange_rotation_range_rad'][side] < LIMITS['normal_min_actual_orientation_range_rad']:
            report['failures'].append('normal '+side+' actual flange rotation too small')
        if normal['max_target_actual_flange_error_m'][side] > LIMITS['normal_max_actual_target_error_m']:
            report['failures'].append('normal '+side+' flange tracking error too large')
    if normal['accepted_active_fraction'] < LIMITS['normal_min_accepted_fraction']:
        report['failures'].append('normal accepted fraction too low')
    if normal['max_joint_ctrl_tracking_error_rad'] > LIMITS['normal_max_joint_tracking_error_rad']:
        report['failures'].append('normal joint tracking error too large')
    if normal['contact_events']:
        report['failures'].append('normal actual contact occurred')
    for name, sides, hand_out, outward_s, wrist in (
            ('roundtrip_slow_left', ('left',), 0.15, 4.0, 0.0),
            ('roundtrip_slow_right', ('right',), 0.15, 4.0, 0.0),
            ('roundtrip_fast_both_wrist', ('left', 'right'), 0.20, 0.6, 0.10)):
        case = run_roundtrip(make_sim(root, cfg), name, sides, hand_out, outward_s, wrist)
        report['cases'][name] = case
        for side, response in case['response'].items():
            if response['actual_outward_peak_m'] < LIMITS['roundtrip_min_actual_outward_m']:
                report['failures'].append(name+' '+side+' did not move outward')
            if response['return_completion_fraction'] < LIMITS['roundtrip_min_return_completion']:
                report['failures'].append(name+' '+side+' did not return')
            if abs(response['actual_final_offset_m']) > LIMITS['roundtrip_max_final_offset_m']:
                report['failures'].append(name+' '+side+' final offset too large')
            if (response['reverse_latency_s'] is None
                    or response['reverse_latency_s'] > LIMITS['roundtrip_max_reverse_latency_s']):
                report['failures'].append(name+' '+side+' reverse response too slow')
        if wrist and any(case['actual_flange_rotation_range_rad'][side]
                         < LIMITS['roundtrip_min_wrist_rotation_rad'] for side in sides):
            report['failures'].append(name+' wrist did not rotate')
        if (case['first_rejection'] or case['contact_events']
                or case['max_nominal_ctrl_speed_rad_s'] > LIMITS['max_ctrl_speed_rad_s']+1e-6
                or case['max_actual_speed_rad_s'] > LIMITS['max_actual_joint_speed_rad_s']+1e-6
                or case['max_executable_linear_speed_m_s'] > case['configured_executable_linear_speed_m_s']+1e-6
                or case['max_executable_angular_speed_rad_s'] > case['configured_executable_angular_speed_rad_s']+1e-6):
            report['failures'].append(name+' rejection/contact/speed limit')
    if normal['max_nominal_ctrl_speed_rad_s'] > LIMITS['max_ctrl_speed_rad_s']+1e-6:
        report['failures'].append('normal actuator target exceeded working speed')
    if normal['max_actual_speed_rad_s'] > LIMITS['max_actual_joint_speed_rad_s']+1e-6:
        report['failures'].append('normal physical speed exceeded working speed')
    over_sim = make_sim(root, cfg)
    over = run_60s(over_sim, 'overlimit_60s', overlimit_sample)
    report['cases']['overlimit_60s'] = over
    if over['arm_cycles']['left']['blocked']:
        report['failures'].append('ordinary soft workspace bound blocked left arm')
    if over['actual_flange_range_m']['right'] < LIMITS['normal_min_actual_flange_range_m']:
        report['failures'].append('right arm did not move independently of blocked left')
    if over['contact_events']:
        report['failures'].append('overlimit actual contact occurred')
    if over['accepted_active_fraction'] < LIMITS['normal_min_accepted_fraction']:
        report['failures'].append('overlimit ordinary motion had excessive rejection')
    dual_sim = make_sim(root, cfg)
    old = json.loads((root/'third_party/rokae_ar5_v2/derived/dual/contact_diagnostics/pre_fix_direct_servo.json').read_text())
    contact_q = np.array(old['pre_step']['qpos'], dtype=float)
    report['cases']['dual_contact_near'] = seeded_case(
        dual_sim, 0.8*contact_q, contact_q, ('left', 'right'), 'dual_contact_near')
    base_sim = make_sim(root, cfg)
    base_seed = np.array([0, -.3, 0, .5, 0, .2, 0,
                          .753, -1.82, -.158, 1.303, -.739, -.11, -.318])
    base_goal = base_seed.copy()
    base_goal[8] = -1.95
    report['cases']['right_base_link2_near'] = seeded_case(
        base_sim, base_seed, base_goal, ('right',), 'right_base_link2_near')
    for name in ('dual_contact_near', 'right_base_link2_near'):
        case = report['cases'][name]
        if case['contact_events']:
            report['failures'].append(name+' actual contact before rejection')
        if not case['first_rejection']:
            report['failures'].append(name+' unsafe goal was never rejected')
        elif not case['first_rejection']['candidate_contacts']:
            report['failures'].append(name+' rejected for a reason other than candidate contact')
        if not all(case['reset_after_case'].values()):
            report['failures'].append(name+' full reset failed')
    if not report['cases']['dual_contact_near']['goal_mujoco_placo_matching_pairs']:
        report['failures'].append('Placo missed the known dual-arm collision pair')
    for name, case in report['cases'].items():
        required_s = (60 if name.endswith('60s') else
                      (case['outward_duration_s']*2+3 if name.startswith('roundtrip_') else 10))
        if case['simulation_time_s'] < required_s-1e-6:
            report['failures'].append(name+' simulation duration too short')
        if case['max_ctrl_speed_rad_s'] > LIMITS['max_ctrl_speed_rad_s']+1e-6:
            # Emergency braking intentionally steps ctrl to measured qpos; it
            # is reported separately and cannot count as nominal target speed.
            case['max_ctrl_speed_includes_emergency_brake'] = True
        if case['max_actuator_force_fraction'] > LIMITS['max_torque_fraction']+1e-6:
            report['failures'].append(name+' actuator force exceeded vendor cap')
        if case['min_vendor_joint_margin_rad'] < -1e-6:
            report['failures'].append(name+' crossed vendor joint limit')
    report['status'] = 'PASS' if not report['failures'] else 'FAIL'
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'status': report['status'], 'report': str(args.report),
                      'failures': report['failures'],
                      'case_summary': {name: {'time_s': c['simulation_time_s'],
                         'actual_range_m': c['actual_flange_range_m'],
                         'accepted_fraction': c['accepted_active_fraction'],
                         'contact_events': len(c['contact_events']),
                         'first_rejection': c.get('first_rejection') and c['first_rejection']['reason']}
                         for name, c in report['cases'].items()}}, indent=2))
    if report['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
