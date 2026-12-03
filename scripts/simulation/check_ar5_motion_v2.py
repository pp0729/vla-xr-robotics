"""Synthetic SDK-shaped dual-arm motion regression on the active pick scene.

This tests real IK, actuator ctrl and MuJoCo integration. It never connects
PICO and never moves a joint by assigning qpos during a case.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import meshcat.transformations as tf
import numpy as np

from check_ar5_pick import make_default

SCENE_PATH = None
CONFIG_PATH = None


def json_fallback(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Unsupported JSON value {type(value).__name__}')


THRESHOLDS = {
    'hand_excursion_m': .10,
    'minimum_tcp_excursion_m': .030,
    'settled_position_error_m': .010,
    'settled_rotation_error_deg': 5.,
    'return_error_m': .010,
    'micro_5mm_min_tcp_m': .001,
    'micro_10mm_min_tcp_m': .0025,
    'micro_return_error_m': .003,
    'max_release_motion_m': .010,
    'max_regrip_jump_m': .002,
    'min_post_regrip_tcp_motion_m': .005,
    'reversal_latency_s': .50,
    'max_vendor_joint_limit_violation_rad': 1e-6,
}


def rotation_error_deg(actual, expected):
    relative = actual[:3, :3] @ expected[:3, :3].T
    cosine = float(np.clip((np.trace(relative) - 1.) / 2., -1., 1.))
    return math.degrees(math.acos(cosine))


def attach_monitor(d):
    original = d.tick
    rows = []
    prior_ctrl = d.scene.arm_ctrl()
    prior_rate = np.zeros(14)

    def tick():
        nonlocal prior_ctrl, prior_rate
        info = original()
        ctrl = d.scene.arm_ctrl()
        rate = (ctrl - prior_ctrl) / d.scene.control_dt
        accel = (rate - prior_rate) / d.scene.control_dt
        rows.append({'sim_time_s': float(d.scene.data.time),
                     'ctrl_speed_max_rad_s': float(np.max(np.abs(rate))),
                     'ctrl_accel_max_rad_s2': float(np.max(np.abs(accel))),
                     'actual_speed_max_rad_s': float(np.max(np.abs(d.scene.arm_qvel()))),
                     'modes': info['modes'], 'limits': info['limits'],
                     'control_cycle_ms': d.timing[-1],
                     'predicted_contact': info.get('predicted_contact'),
                     'predicted_actuation': info.get('predicted_actuation')})
        prior_ctrl = ctrl
        prior_rate = rate
        return info
    d.tick = tick
    return rows


def finish(d, rows):
    limited = [r for r in rows if any(v for v in r['limits'].values())]
    return {'drive': d.report(),
            'max_ctrl_speed_rad_s': max((r['ctrl_speed_max_rad_s'] for r in rows), default=0.),
            'max_ctrl_accel_rad_s2': max((r['ctrl_accel_max_rad_s2'] for r in rows), default=0.),
            'limited_cycles': len(limited),
            'limited_control_ms_p99': float(np.percentile([r['control_cycle_ms'] for r in limited], 99)) if limited else None,
            'limited_control_ms_max': max((r['control_cycle_ms'] for r in limited), default=None),
            'limit_samples': [r for r in limited[:5]],
            'fault': d.operator.fault}


def safe_run(label, fn):
    d = make_default(SCENE_PATH, CONFIG_PATH)
    rows = attach_monitor(d)
    try:
        d.hold(.5)
        result = fn(d, rows)
    except (AssertionError, ValueError, RuntimeError) as exc:
        result = {'pass': False, 'error': str(exc),
                  'fault_snapshot': d.operator.fault_snapshot}
    result['label'] = label
    result['metrics'] = finish(d, rows)
    return result


def axis_case(side, name, axis):
    axis = np.asarray(axis, float)
    t = THRESHOLDS

    def body(d, rows):
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = d.tcp(side)
        request = axis * t['hand_excursion_m']
        d.move(side, request, 2.)
        d.hold(1.)
        peak = d.tcp(side)
        d.move(side, np.zeros(3), 2.)
        d.hold(1.)
        final = d.tcp(side)
        expected = initial[:3, 3] + request * d.scene.config['translation_scale']
        excursion = float(np.dot(peak[:3, 3] - initial[:3, 3], axis))
        peak_error = float(np.linalg.norm(peak[:3, 3] - expected))
        returned = float(np.linalg.norm(final[:3, 3] - initial[:3, 3]))
        peak_rot = rotation_error_deg(peak, initial)
        final_rot = rotation_error_deg(final, initial)
        passing = (excursion >= t['minimum_tcp_excursion_m'] and
                   peak_error <= t['settled_position_error_m'] and
                   returned <= t['return_error_m'] and
                   max(peak_rot, final_rot) <= t['settled_rotation_error_deg'] and
                   not d.danger and not d.operator.fault and
                   d.max_vendor_limit_violation <= t['max_vendor_joint_limit_violation_rad'])
        return {'pass': passing, 'side': side, 'motion': name,
                'hand_request_m': request.tolist(), 'tcp_excursion_m': excursion,
                'peak_position_error_m': peak_error, 'return_error_m': returned,
                'peak_rotation_error_deg': peak_rot,
                'return_rotation_error_deg': final_rot}
    return safe_run(f'{side}_{name}', body)


def wrist_case(side, axis_name, axis, sign):
    t = THRESHOLDS
    angle = sign * math.pi / 6.
    rotation = tf.rotation_matrix(angle, axis)[:3, :3]
    name = f'{axis_name}_{"+" if sign > 0 else "-"}30deg'

    def body(d, rows):
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = d.tcp(side)
        d.hand_rot[side] = np.eye(3)
        d.move(side, np.zeros(3), 2.5, rotvec=np.asarray(axis) * angle)
        d.hold(1.)
        peak = d.tcp(side)
        d.move(side, np.zeros(3), 2.5, rotvec=[0., 0., 0.])
        d.hold(1.)
        final = d.tcp(side)
        expected = initial.copy()
        expected[:3, :3] = rotation @ initial[:3, :3]
        peak_error = rotation_error_deg(peak, expected)
        returned = rotation_error_deg(final, initial)
        drift = float(np.linalg.norm(peak[:3, 3] - initial[:3, 3]))
        passing = (peak_error <= t['settled_rotation_error_deg'] and
                   returned <= t['settled_rotation_error_deg'] and
                   drift <= t['settled_position_error_m'] and
                   not d.danger and not d.operator.fault and
                   d.max_vendor_limit_violation <= t['max_vendor_joint_limit_violation_rad'])
        return {'pass': passing, 'side': side, 'motion': name,
                'requested_rotation_deg': sign * 30.,
                'peak_rotation_error_deg': peak_error,
                'return_rotation_error_deg': returned,
                'position_drift_m': drift}
    return safe_run(f'{side}_{name}', body)


def micro_case(side, hand_mm):
    t = THRESHOLDS
    required = t[f'micro_{hand_mm}mm_min_tcp_m']

    def body(d, rows):
        def snapshot():
            state=d.operator.arm[side]
            ctrl=d.scene.arm_ctrl()
            goal=ctrl.copy()
            sl=slice(0,7) if side=='left' else slice(7,14)
            if state.goal_q is not None:
                goal[sl]=state.goal_q
            def xyz(pose):
                return None if pose is None else pose[:3,3].tolist()
            return {'raw_request_xyz_m':xyz(state.raw_requested_pose),
                    'accepted_xyz_m':xyz(state.constrained_pose),
                    'goal_fk_xyz_m':xyz(d.scene.flange_at(side,goal)),
                    'ctrl_fk_xyz_m':xyz(d.scene.flange_at(side,ctrl)),
                    'actual_xyz_m':xyz(d.tcp(side)),
                    'ik_status':state.ik_info}
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = d.tcp(side)
        initial_stages=snapshot()
        d.move(side, [hand_mm * .001, 0., 0.], 1.)
        d.hold(1.)
        peak = d.tcp(side)
        peak_stages=snapshot()
        d.move(side, [0., 0., 0.], 1.)
        d.hold(1.)
        final = d.tcp(side)
        final_stages=snapshot()
        excursion = float(peak[0, 3] - initial[0, 3])
        returned = float(np.linalg.norm(final[:3, 3] - initial[:3, 3]))
        return {'pass': excursion >= required and returned <= t['micro_return_error_m'] and
                not d.danger and not d.operator.fault,
                'side': side, 'hand_mm': hand_mm,
                'tcp_excursion_m': excursion, 'return_error_m': returned,
                'stages':{'initial':initial_stages,'peak':peak_stages,
                          'return':final_stages}}
    return safe_run(f'{side}_micro_{hand_mm}mm', body)


def combined_case(side):
    sign = 1. if side == 'left' else -1.
    t = THRESHOLDS

    def body(d, rows):
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = d.tcp(side)
        translation = np.array([.06, sign * .06, .04])
        angle = math.pi / 12
        d.move(side, translation, 2.5, rotvec=[0., 0., sign * angle])
        d.hold(1.)
        peak = d.tcp(side)
        d.move(side, [0., 0., 0.], 2.5, rotvec=[0., 0., 0.])
        d.hold(1.)
        final = d.tcp(side)
        expected = initial.copy()
        expected[:3, 3] += translation * d.scene.config['translation_scale']
        expected[:3, :3] = tf.rotation_matrix(sign * angle, [0, 0, 1])[:3, :3] @ initial[:3, :3]
        pos_error = float(np.linalg.norm(peak[:3, 3] - expected[:3, 3]))
        rot_error = rotation_error_deg(peak, expected)
        returned = float(np.linalg.norm(final[:3, 3] - initial[:3, 3]))
        return {'pass': pos_error <= t['settled_position_error_m'] and
                rot_error <= t['settled_rotation_error_deg'] and
                returned <= t['return_error_m'] and not d.danger and not d.operator.fault,
                'side': side, 'peak_position_error_m': pos_error,
                'peak_rotation_error_deg': rot_error, 'return_error_m': returned}
    return safe_run(f'{side}_combined', body)


def boundary_case(side='right'):
    sign = 1. if side == 'left' else -1.
    t = THRESHOLDS

    def body(d, rows):
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = d.tcp(side)[:3, 3].copy()
        modes = []
        for f in np.linspace(0, 1, 301)[1:]:
            d.hand_xyz[side] = np.array([0, sign * .70 * f, 0])
            modes.append(d.tick()['modes'][side])
        peak = d.tcp(side)[:3, 3].copy()
        reverse_start = float(d.scene.data.time)
        latency = None
        for f in np.linspace(1, 0, 301)[1:]:
            d.hand_xyz[side] = np.array([0, sign * .70 * f, 0])
            modes.append(d.tick()['modes'][side])
            if latency is None and sign * (d.tcp(side)[1, 3] - peak[1]) < -.003:
                latency = float(d.scene.data.time) - reverse_start
        d.hold(1.)
        final = d.tcp(side)[:3, 3].copy()
        excursion = sign * float(peak[1] - initial[1])
        returned = float(np.linalg.norm(final - initial))
        return {'pass': latency is not None and latency <= t['reversal_latency_s'] and
                returned <= t['return_error_m'] and 'limited' in modes and
                not d.danger and not d.operator.fault,
                'side': side, 'tcp_excursion_m': excursion,
                'reversal_latency_s': latency, 'return_error_m': returned,
                'limited_mode_cycles': modes.count('limited')}
    return safe_run(f'{side}_boundary_reverse', body)


def regrip_pause_reset_case(side='left'):
    t = THRESHOLDS

    def body(d, rows):
        d.grip[side] = 1.
        d.tick(); d.hold(.5)
        d.move(side, [.04, 0, 0], 1.)
        d.hold(.5)
        before = d.tcp(side)
        d.grip[side] = 0.
        d.hold(1.)
        released = d.tcp(side)
        release_motion = float(np.linalg.norm(released[:3, 3] - before[:3, 3]))
        d.grip[side] = 1.
        d.tick()
        taken = d.tcp(side)
        jump = float(np.linalg.norm(taken[:3, 3] - released[:3, 3]))
        d.move(side, [.06, 0, 0], .8)
        d.hold(.5)
        moved = float(np.linalg.norm(d.tcp(side)[:3, 3] - taken[:3, 3]))
        # One shared SDK timestamp held over 0.3 s makes both arms require
        # release. Repeating a cached sample is not a fresh controller pose.
        frozen_stamp = d.stamp
        for _ in range(35):
            d.stamp = frozen_stamp
            d.tick()
        stalled = d.operator.arm[side].mode
        d.stamp = frozen_stamp + 10_000_000
        d.tick()
        without_release = d.operator.arm[side].mode
        d.grip[side] = 0.
        d.tick()
        d.grip[side] = 1.
        d.tick()
        after_retake = d.operator.arm[side].mode
        d.operator.reset(require_release=True)
        q_error = float(np.max(np.abs(d.scene.arm_qpos() - d.scene.initial)))
        ctrl_error = float(np.max(np.abs(d.scene.arm_ctrl() - d.scene.initial)))
        bottle_error = float(np.linalg.norm(d.bottle() - d.scene.config['bottle_start_xyz_m']))
        passing = (release_motion <= t['max_release_motion_m'] and
                   jump <= t['max_regrip_jump_m'] and
                   moved >= t['min_post_regrip_tcp_motion_m'] and
                   stalled == 'regrip_required' and without_release == 'regrip_required' and
                   after_retake in ('takeover', 'following') and
                   q_error < 1e-9 and ctrl_error < 1e-9 and bottle_error < 1e-9 and
                   not d.danger)
        return {'pass': passing, 'release_motion_m': release_motion,
                'regrip_jump_m': jump, 'post_regrip_tcp_motion_m': moved,
                'stalled_mode': stalled, 'resume_without_release_mode': without_release,
                'post_release_retake_mode': after_retake,
                'reset_qpos_error_rad': q_error, 'reset_ctrl_error_rad': ctrl_error,
                'reset_bottle_position_error_m': bottle_error}
    return safe_run(f'{side}_regrip_pause_reset', body)


def both_case():
    t = THRESHOLDS

    def body(d, rows):
        for side in ('left', 'right'):
            d.grip[side] = 1.
        d.tick(); d.hold(.5)
        initial = {side: d.tcp(side).copy() for side in ('left', 'right')}
        for k in range(1, 151):
            f = k / 150
            for side, sign in (('left', 1.), ('right', -1.)):
                d.hand_xyz[side] = [0., sign * .10 * f, 0.]
                d.hand_rot[side] = tf.rotation_matrix(sign * math.pi / 12 * f, [0, 0, 1])[:3, :3]
            d.tick()
        d.hold(1.)
        peak = {side: d.tcp(side).copy() for side in ('left', 'right')}
        for k in range(1, 151):
            f = 1 - k / 150
            for side, sign in (('left', 1.), ('right', -1.)):
                d.hand_xyz[side] = [0., sign * .10 * f, 0.]
                d.hand_rot[side] = tf.rotation_matrix(sign * math.pi / 12 * f, [0, 0, 1])[:3, :3]
            d.tick()
        d.hold(1.)
        final = {side: d.tcp(side).copy() for side in ('left', 'right')}
        arms = {side: {'outward_tcp_m': float(sign * (peak[side][1, 3] - initial[side][1, 3])),
                       'return_error_m': float(np.linalg.norm(final[side][:3, 3] - initial[side][:3, 3]))}
                for side, sign in (('left', 1.), ('right', -1.))}
        return {'pass': all(a['outward_tcp_m'] >= t['minimum_tcp_excursion_m'] and
                            a['return_error_m'] <= t['return_error_m'] for a in arms.values()) and
                not d.danger and not d.operator.fault,
                'arms': arms}
    return safe_run('both_outward_wrist_return', body)


def main():
    global SCENE_PATH, CONFIG_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--scene', type=Path,
                        help='isolated scene for bounded layout validation')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--case',
                        help='run only one named case; default runs the full suite')
    args = parser.parse_args()
    SCENE_PATH, CONFIG_PATH = args.scene, args.config
    def want(label):
        return args.case is None or args.case == label
    cases = {}
    for side in ('left', 'right'):
        sign = 1. if side == 'left' else -1.
        cases[side] = {}
        for name, axis in {'front': [1, 0, 0], 'backward': [-1, 0, 0],
                           'outward': [0, sign, 0], 'inward': [0, -sign, 0],
                           'up': [0, 0, 1], 'down': [0, 0, -1]}.items():
            if want(f'{side}_{name}'):
                cases[side][name] = axis_case(side, name, axis)
        for name, axis in {'roll': [1, 0, 0], 'pitch': [0, 1, 0],
                           'yaw': [0, 0, 1]}.items():
            for sign_angle in (-1, 1):
                key = f'{name}_{"+" if sign_angle > 0 else "-"}30deg'
                if want(f'{side}_{key}'):
                    cases[side][key] = wrist_case(side, name, axis, sign_angle)
        for mm in (5, 10):
            if want(f'{side}_micro_{mm}mm'):
                cases[side][f'micro_{mm}mm'] = micro_case(side, mm)
        if want(f'{side}_combined'):
            cases[side]['combined'] = combined_case(side)
    if want('left_boundary_reverse'):
        cases['left_boundary_reverse'] = boundary_case('left')
    if want('right_boundary_reverse'):
        cases['right_boundary_reverse'] = boundary_case('right')
    if want('left_regrip_pause_reset'):
        cases['left_regrip_pause_reset'] = regrip_pause_reset_case('left')
    if want('both_outward_wrist_return'):
        cases['both_outward_wrist_return'] = both_case()
    if (args.case is not None and
            not any(bool(cases[side]) for side in ('left','right')) and
            args.case not in cases):
        parser.error(f'unknown case: {args.case}')
    result = {'kind': 'synthetic SDK-shaped control/IK/ctrl/MuJoCo, no PICO',
              'thresholds_fixed_before_run': THRESHOLDS, 'cases': cases}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                          default=json_fallback) + '\n')
    failures = []
    for side, items in cases.items():
        if isinstance(items, dict) and 'pass' not in items:
            failures += [f'{side}/{name}' for name, case in items.items() if not case['pass']]
        elif not items['pass']:
            failures.append(side)
    print(json.dumps({'output': str(args.output) if args.output else None,
                      'failures': failures, 'pass': not failures},
                     ensure_ascii=False, default=json_fallback))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
