"""Synthetic SDK-shaped closed-loop body grasp/placement, never a PICO replay.

The same Drive.sample -> DualOperator.cycle -> Placo IK -> actuator ctrl ->
MuJoCo integration path is used throughout. The right case is an independent
start with the free bottle on the right; it is not an in-air handoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from check_ar5_pick import Drive, ROOT
from ar5_operator.frames import pose_error
from ar5_operator.mapping import load_baseline
from ar5_operator.pick_model import PickScene


def json_fallback(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError(f'Unsupported JSON value {type(value).__name__}')

THRESHOLDS = {
    'settled_tcp_position_error_m': .010,
    'settled_tcp_rotation_error_deg': 5.0,
    'min_body_bottom_clearance_m': .050,
    'max_hold_relative_slip_m': .003,
    'max_transfer_relative_slip_m': .015,
    'min_bilateral_body_contact_fraction': .90,
    'min_plate_support_fraction': .90,
    'max_plate_center_offset_m': .040,
    'max_vendor_limit_violation_rad': 1e-6,
    'max_force_limit_fraction': 1.01,
    'max_idle_arm_joint_displacement_rad': .020,
    'max_preclose_bottle_displacement_m': .005,
}
MAX_CYCLES = 6000


def body_bottom_clearance(scene):
    gid = scene.model.geom('bottle_body').id
    geom = scene.data.geom(gid)
    normal_z = float(geom.xmat.reshape(3, 3)[2, 2])
    radius, half_height = scene.model.geom_size[gid, :2]
    bottom = (float(geom.xpos[2]) - half_height * abs(normal_z) -
              radius * math.sqrt(max(0., 1. - normal_z * normal_z)))
    return bottom - float(scene.config['temporary_table_top_z_m'])


def site_xyz(scene, name):
    return np.asarray(scene.data.site(name).xpos, float).copy()


class Monitor:
    def __init__(self, drive, side, wrist_yaw_rad=0.):
        self.drive = drive
        self.side = side
        self.phase = 'init'
        self.cycles = []
        self.steps = []
        self.error = None
        self.original_tick = drive.tick
        c, s = math.cos(wrist_yaw_rad), math.sin(wrist_yaw_rad)
        self.expected_rotation_world = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        drive.tick = self.tick

    def tick(self):
        if len(self.cycles) >= MAX_CYCLES:
            raise RuntimeError(f'finite test iteration limit {MAX_CYCLES} reached')
        info = None
        try:
            info = self.original_tick()
            return info
        except (AssertionError, ValueError, RuntimeError) as exc:
            self.error = str(exc)
            info = self.drive.operator.last_info
            raise
        finally:
            self.capture(info)

    def capture(self, info):
        scene = self.drive.scene
        side = self.side
        contacts = scene.last_contacts
        tcp = scene.flange(side)
        bottle = scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7].copy()
        relative = tcp[:3, :3].T @ (bottle[:3] - tcp[:3, 3])
        pad_body = {kind: any(
            'bottle_body' in c['geoms'] and
            any(f'{side}_{kind}_finger_pad_' in n for n in c['geoms'])
            for c in contacts) for kind in ('narrow', 'wide')}
        support = {which: any(
            any(n.startswith('bottle_') for n in c['geoms']) and
            any((n == 'temporary_table_top' if which == 'table'
                 else n.startswith('plate_')) for n in c['geoms'])
            for c in contacts) for which in ('table', 'plate')}
        pad_forces = {kind: {'normal_N': 0., 'tangent_N': 0.} for kind in ('narrow', 'wide')}
        for contact in contacts:
            if 'bottle_body' not in contact['geoms']:
                continue
            for kind in pad_forces:
                if any(f'{side}_{kind}_finger_pad_' in name for name in contact['geoms']):
                    pad_forces[kind]['normal_N'] += float(contact['normal_force_N'] or 0.)
                    pad_forces[kind]['tangent_N'] += float(contact.get('tangent_force_norm_N') or 0.)
        other = slice(7, 14) if side == 'left' else slice(0, 7)
        gripper_status = self.drive.operator.gripper_control_status.get(side, {})
        self.cycles.append({
            'phase': self.phase,
            'sim_time_s': float(scene.data.time),
            'control_cycle_ms': float(self.drive.timing[-1]) if self.drive.timing else None,
            'tcp_xyz_m': tcp[:3, 3].tolist(),
            'bottle_pose_qpos': bottle.tolist(),
            'relative_bottle_tcp_xyz_m': relative.tolist(),
            'body_bottom_clearance_m': body_bottom_clearance(scene),
            'narrow_pad_body': pad_body['narrow'],
            'wide_pad_body': pad_body['wide'],
            'table_support': support['table'],
            'plate_support': support['plate'],
            'danger_contacts': [c for c in contacts if c['category'] == 'danger'],
            'contact_pairs': [{'geoms':c['geoms'], 'category':c['category'],
                               'normal_force_N':c['normal_force_N'],
                               'tangent_force_norm_N':c.get('tangent_force_norm_N')}
                              for c in contacts],
            'pad_body_forces_N': pad_forces,
            'modes': info.get('modes') if info else None,
            'limits': info.get('limits') if info else None,
            'gripper_trigger': self.drive.trigger[side],
            'gripper_target_rad': self.drive.operator.gripper_goal[side],
            'gripper_ctrl_rad': scene.gripper_ctrl(side),
            'gripper_actual_rad': scene.gripper_actual(side),
            'gripper_velocity_rad_s': scene.gripper_velocity(side),
            'gripper_actuator_force_nm': scene.gripper_actuator_force(side),
            'gripper_control_mode': gripper_status.get('mode'),
            'gripper_desired_torque_nm': gripper_status.get('desired_torque_nm'),
            'gripper_contact_ctrl_target_rad': gripper_status.get('contact_ctrl_target_rad'),
            'idle_arm_max_joint_displacement_rad': float(np.max(np.abs(
                scene.arm_qpos()[other] - scene.initial[other]))),
        })

    def stage(self, label, target=None):
        scene = self.drive.scene
        tcp = scene.flange(self.side)
        row = {'stage':label, 'sim_time_s':float(scene.data.time),
               'tcp_xyz_m':tcp[:3, 3].tolist(),
               'bottle_pose_qpos':scene.data.qpos[
                   scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
               'body_bottom_clearance_m':body_bottom_clearance(scene),
               'gripper_actual_rad':scene.gripper_actual(self.side),
               'arm_mode':self.drive.operator.arm[self.side].mode,
               'limit_reason':self.drive.operator.arm[self.side].limit_reason}
        if target is not None:
            row['target_xyz_m'] = np.asarray(target).tolist()
            row['tcp_position_error_m'] = float(np.linalg.norm(tcp[:3, 3]-target))
            desired = self.drive.initial[self.side].copy()
            desired[:3, 3] = target
            desired[:3, :3] = self.expected_rotation_world @ desired[:3, :3]
            row['tcp_orientation_error_deg'] = math.degrees(pose_error(desired, tcp)[1])
        self.steps.append(row)

    def phase_rows(self, label):
        return [r for r in self.cycles if r['phase'] == label]


def run_case(side, scene_path, *, config_path=None, mapping_config_path=None,
             transfer_duration_s=8.,
             force_multiplier=1., hold_seconds=5., grasp_offset_y_m=0.,
             wrist_yaw_deg=0.):
    config = json.loads((config_path or ROOT/'configs/ar5_pick.json').read_text())
    scene = PickScene(ROOT, config, scene_path)
    # The integrity check above binds this run to the current generated scene.
    # This isolated in-memory intervention changes only the finite contact
    # torque request and both compiled actuator force limits. A changed config
    # file alone would fail its hash check and leave the MJCF limits unchanged.
    if force_multiplier not in (1., 1.5, 2.):
        raise ValueError('Only the predeclared 1x/1.5x/2x levels are allowed')
    base_torque = float(config['gripper_body_hold_torque_nm'])
    base_cap = float(config['gripper_force_limit_nm'])
    config['gripper_body_hold_torque_nm'] = base_torque * force_multiplier
    config['gripper_force_limit_nm'] = base_cap * force_multiplier
    for actuator_id in scene.gripper_actuator_ids.values():
        scene.model.actuator_forcerange[actuator_id] = [-base_cap * force_multiplier,
                                                       base_cap * force_multiplier]
        if not scene.model.actuator_forcelimited[actuator_id]:
            raise ValueError('Gripper force limit is not active')
    actuation = {
        'force_multiplier': force_multiplier,
        'automatic_grasp_assist_enabled': bool(config.get('grasp_assist_enabled', False)),
        'controller_body_hold_torque_nm': config['gripper_body_hold_torque_nm'],
        'controller_force_limit_nm': config['gripper_force_limit_nm'],
        'bottle_mass_kg': config['bottle']['mass_kg'],
        'bottle_friction': config['bottle']['friction'],
        'contact_pad_friction': config['contact_pad_friction'],
        'physics_timestep_s': scene.physics_dt,
        'compiled_actuator_forcerange_nm': {
            side: scene.model.actuator_forcerange[actuator_id].tolist()
            for side, actuator_id in scene.gripper_actuator_ids.items()},
        'compiled_actuator_gear': {
            side: scene.model.actuator_gear[actuator_id].tolist()
            for side, actuator_id in scene.gripper_actuator_ids.items()},
        'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest(),
        'metadata_config_sha256': scene.metadata['config_sha256'],
    }
    scene.mapping_baseline = load_baseline(
        mapping_config_path or ROOT/'configs/ar5_mapping.json', scene)
    scene.mapping = scene.mapping_baseline
    start_bottle = np.asarray(config['bottle_start_xyz_m'], float).copy()
    if side == 'right':
        # A separate initial condition in isolated MjData, before any control
        # cycle. Keep the verified scene/config hash and generated model intact.
        start_bottle[1] = -.22
        scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+3] = start_bottle
        mujoco.mj_forward(scene.model, scene.data)
        initial_danger = [c for c in scene.contact_details(scene.data, 'right_initial')
                          if c['category'] == 'danger']
        if initial_danger:
            raise ValueError('Dangerous right-side initial condition: '+str(initial_danger[:2]))
    drive = Drive(scene)
    monitor = Monitor(drive, side, math.radians(wrist_yaw_deg))
    marker_y_shift = start_bottle[1] - float(scene.metadata['bottle_start_xyz_m'][1])
    pickup_shift = [0, marker_y_shift + grasp_offset_y_m, 0]
    approach = site_xyz(scene, 'pick_approach') + pickup_shift
    grasp = site_xyz(scene, 'pick_tcp') + pickup_shift
    lift = site_xyz(scene, 'pick_lift') + pickup_shift
    plate_approach = site_xyz(scene, 'plate_approach')
    place = site_xyz(scene, 'plate_place_tcp')
    plate = np.asarray(config['plate_center_xyz_m'], float)
    targets = {k:v.tolist() for k,v in {
        'approach':approach, 'grasp':grasp, 'lift':lift,
        'plate_approach':plate_approach, 'place':place}.items()}
    wrist_yaw_rad = math.radians(wrist_yaw_deg)
    def move_tcp(point, seconds):
        # Drive.move carries an absolute mapped hand rotation. Keep the same
        # yaw through approach, lift, transfer and release, including at zero.
        mapped_hand_xyz = (np.asarray(point) - drive.initial[side][:3, 3]) / config['translation_scale']
        drive.move(side, mapped_hand_xyz, seconds, rotvec=[0., 0., wrist_yaw_rad])
    # Above-cap route avoids touching the cap before a body-side grasp.
    high_z = max(.65, float(start_bottle[2])+.094+.006+.08)
    try:
        monitor.phase = 'initial_settle'
        drive.hold(.5)
        drive.initial[side] = scene.flange(side).copy()
        high_raise = drive.initial[side][:3,3].copy();high_raise[2]=high_z
        high_retreat = np.array([approach[0],high_raise[1],high_z])
        high_align = np.array([approach[0],approach[1],high_z])
        targets.update(high_raise=high_raise.tolist(),
                       high_retreat=high_retreat.tolist(),high_align=high_align.tolist())
        drive.grip[side]=1.;drive.trigger[side]=0.;drive.tick()
        monitor.phase='settle';drive.hold(.5);monitor.stage('settle')
        for label,point,duration in (
            ('high_raise',high_raise,1.5),('high_retreat',high_retreat,2.),
            ('high_align',high_align,2.),('approach',approach,1.5),
            ('grasp',grasp,1.5)):
            monitor.phase=label
            move_tcp(point,duration)
            drive.hold(.5 if label.startswith('high_') else 1.)
            monitor.stage(label,point)
        monitor.phase='close'
        for k in range(1,51):
            drive.trigger[side]=k/50;drive.tick()
        drive.hold(1.5);monitor.stage('close',grasp)
        monitor.phase='lift'
        move_tcp(lift,3.);drive.hold(1.);monitor.stage('lift',lift)
        monitor.phase='hold';drive.hold(hold_seconds);monitor.stage('hold',lift)
        monitor.phase='transfer'
        move_tcp(plate_approach,transfer_duration_s)
        drive.hold(.5);monitor.stage('plate_approach',plate_approach)
        monitor.phase='place'
        move_tcp(place,2.);drive.hold(1.);monitor.stage('place',place)
        monitor.phase='release'
        for k in range(1,51):
            drive.trigger[side]=1.-k/50;drive.tick()
        drive.hold(1.);monitor.stage('release',place)
        monitor.phase='withdraw'
        move_tcp(plate_approach,1.5)
        drive.hold(1.);monitor.stage('withdraw',plate_approach)
    except (AssertionError, ValueError, RuntimeError) as exc:
        monitor.error=str(exc)
    hold = monitor.phase_rows('hold')
    transfer = monitor.phase_rows('transfer')
    final = monitor.phase_rows('withdraw')
    preclose = [r for r in monitor.cycles if r['phase'] in (
        'initial_settle','settle','high_raise','high_retreat','high_align','approach','grasp')]
    def slip(rows):
        if not rows:return None
        first=np.asarray(rows[0]['relative_bottle_tcp_xyz_m'])
        return max(float(np.linalg.norm(np.asarray(r['relative_bottle_tcp_xyz_m'])-first)) for r in rows)
    def force_stats(rows):
        if not rows:
            return None
        torque = np.abs([r['gripper_actuator_force_nm'] for r in rows])
        return {
            'actual_actuator_torque_abs_max_nm': float(np.max(torque)),
            'actual_actuator_torque_abs_mean_nm': float(np.mean(torque)),
            'actual_actuator_torque_abs_p95_nm': float(np.percentile(torque, 95)),
            'actuator_at_99pct_force_limit_fraction': float(np.mean(
                torque >= .99 * config['gripper_force_limit_nm'])),
            'ctrl_minus_actual_mean_rad': float(np.mean([
                r['gripper_ctrl_rad'] - r['gripper_actual_rad'] for r in rows])),
            'narrow_pad_normal_mean_N': float(np.mean([
                r['pad_body_forces_N']['narrow']['normal_N'] for r in rows])),
            'wide_pad_normal_mean_N': float(np.mean([
                r['pad_body_forces_N']['wide']['normal_N'] for r in rows])),
            'narrow_pad_tangent_mean_N': float(np.mean([
                r['pad_body_forces_N']['narrow']['tangent_N'] for r in rows])),
            'wide_pad_tangent_mean_N': float(np.mean([
                r['pad_body_forces_N']['wide']['tangent_N'] for r in rows])),
        }
    settled = [r for r in monitor.steps if 'target_xyz_m' in r]
    grasp_stage = next((r for r in monitor.steps if r['stage'] == 'grasp'), None)
    final_bottle = np.asarray(monitor.cycles[-1]['bottle_pose_qpos'][:3]) if monitor.cycles else np.full(3,np.nan)
    metrics = {
        'min_hold_body_bottom_clearance_m':min((r['body_bottom_clearance_m'] for r in hold),default=None),
        'min_transfer_body_bottom_clearance_m':min((r['body_bottom_clearance_m'] for r in transfer),default=None),
        'max_hold_relative_slip_m':slip(hold),
        'max_transfer_relative_slip_m':slip(transfer),
        'close_force': force_stats(monitor.phase_rows('close')),
        'lift_force': force_stats(monitor.phase_rows('lift')),
        'hold_force': force_stats(hold),
        'transfer_force': force_stats(transfer),
        'bilateral_body_contact_fraction':sum(r['narrow_pad_body'] and r['wide_pad_body'] for r in hold)/len(hold) if hold else 0.,
        'hold_support_cycles':sum(r['table_support'] or r['plate_support'] for r in hold),
        'transfer_support_cycles':sum(r['table_support'] or r['plate_support'] for r in transfer),
        'plate_support_fraction':sum(r['plate_support'] for r in final)/len(final) if final else 0.,
        'final_bottle_xy_plate_offset_m':float(np.linalg.norm(final_bottle[:2]-plate[:2])),
        'max_preclose_bottle_displacement_m':max((float(np.linalg.norm(np.asarray(r['bottle_pose_qpos'][:3])-start_bottle)) for r in preclose),default=None),
        'final_finger_body_contact_cycles':sum(r['narrow_pad_body'] or r['wide_pad_body'] for r in final),
        'max_settled_tcp_position_error_m':max((r['tcp_position_error_m'] for r in settled),default=None),
        'max_settled_tcp_orientation_error_deg':max((r['tcp_orientation_error_deg'] for r in settled),default=None),
        'grasp_target_y_error_m':(abs(grasp_stage['tcp_xyz_m'][1] - grasp_stage['target_xyz_m'][1])
                                  if grasp_stage is not None else None),
        'grasp_orientation_target_error_deg':(grasp_stage['tcp_orientation_error_deg']
                                              if grasp_stage is not None else None),
        'max_idle_arm_joint_displacement_rad':max((r['idle_arm_max_joint_displacement_rad'] for r in monitor.cycles),default=None),
        'danger_cycle_count':sum(bool(r['danger_contacts']) for r in monitor.cycles),
        'finite_physics':bool(np.isfinite(scene.data.qpos).all() and np.isfinite(scene.data.qvel).all()),
        'drive':drive.report(),
    }
    t=THRESHOLDS
    checks={
        'completed_all_phases':len(monitor.steps)==13 and monitor.error is None,
        'preclose_bottle_untouched':metrics['max_preclose_bottle_displacement_m'] is not None and metrics['max_preclose_bottle_displacement_m']<=t['max_preclose_bottle_displacement_m'],
        'tcp_position':metrics['max_settled_tcp_position_error_m'] is not None and metrics['max_settled_tcp_position_error_m']<=t['settled_tcp_position_error_m'],
        'tcp_orientation':metrics['max_settled_tcp_orientation_error_deg'] is not None and metrics['max_settled_tcp_orientation_error_deg']<=t['settled_tcp_rotation_error_deg'],
        'offset_y_reached':(grasp_offset_y_m == 0. or
                            (metrics['grasp_target_y_error_m'] is not None and
                             metrics['grasp_target_y_error_m'] <= .003)),
        'wrist_yaw_reached':(wrist_yaw_deg == 0. or
                             (metrics['grasp_orientation_target_error_deg'] is not None and
                              metrics['grasp_orientation_target_error_deg'] <= 2.)),
        'real_lift':bool(hold) and metrics['min_hold_body_bottom_clearance_m']>=t['min_body_bottom_clearance_m'],
        'held_requested_seconds':len(hold)>=round(hold_seconds/.01),
        'hold_no_support':bool(hold) and metrics['hold_support_cycles']==0,
        'hold_bilateral_body_contact':metrics['bilateral_body_contact_fraction']>=t['min_bilateral_body_contact_fraction'],
        'hold_slip':metrics['max_hold_relative_slip_m'] is not None and metrics['max_hold_relative_slip_m']<=t['max_hold_relative_slip_m'],
        'transfer_no_support':bool(transfer) and metrics['transfer_support_cycles']==0,
        'transfer_body_clearance':bool(transfer) and metrics['min_transfer_body_bottom_clearance_m']>=t['min_body_bottom_clearance_m'],
        'transfer_slip':metrics['max_transfer_relative_slip_m'] is not None and metrics['max_transfer_relative_slip_m']<=t['max_transfer_relative_slip_m'],
        'plate_support':metrics['plate_support_fraction']>=t['min_plate_support_fraction'],
        'plate_center':metrics['final_bottle_xy_plate_offset_m']<=t['max_plate_center_offset_m'],
        'gripper_clear_after_release':bool(final) and metrics['final_finger_body_contact_cycles']==0,
        'no_danger_contact':metrics['danger_cycle_count']==0 and not drive.operator.fault,
        'vendor_limit':drive.max_vendor_limit_violation<=t['max_vendor_limit_violation_rad'],
        'force_limit':drive.max_force_ratio<=t['max_force_limit_fraction'] and drive.max_gripper_force_ratio<=t['max_force_limit_fraction'],
        'idle_arm':metrics['max_idle_arm_joint_displacement_rad'] is not None and metrics['max_idle_arm_joint_displacement_rad']<=t['max_idle_arm_joint_displacement_rad'],
        'finite_physics':metrics['finite_physics'],
    }
    return {'side':side,'kind':'synthetic SDK-shaped input through IK/ctrl/MuJoCo physics',
            'actuation_intervention':actuation,
            'hold_seconds':hold_seconds,
            'grasp_offset_y_m':grasp_offset_y_m,
            'wrist_yaw_deg':wrist_yaw_deg,
            'independent_right_bottle_start':side=='right',
            'actual_initial_bottle_xyz_m':start_bottle.tolist(),
            'initial_condition_note':('right bottle is placed once in isolated test MjData before '
                                      'control starts; generated scene and config hashes are unchanged'
                                      if side=='right' else 'generated scene initial bottle position'),
            'targets_xyz_m':targets,'transfer_duration_s':transfer_duration_s,
            'error':monitor.error,'steps':monitor.steps,'metrics':metrics,
            'checks':checks,'cycles':monitor.cycles}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--config',type=Path,help='isolated candidate config; default is active config')
    parser.add_argument('--mapping-config',type=Path,
                        help='mapping profile for an independently mounted derived scene')
    parser.add_argument('--side',choices=('left','right','both'),default='both')
    parser.add_argument('--force-multiplier',type=float,choices=(1.,1.5,2.),default=1.)
    parser.add_argument('--hold-seconds',type=float,default=5.)
    parser.add_argument('--hold-slip-limit-m',type=float,default=.003)
    parser.add_argument('--grasp-offset-y-mm',type=float,default=0.)
    parser.add_argument('--wrist-yaw-deg',type=float,default=0.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.hold_seconds <= 0 or args.hold_seconds > 10:
        parser.error('hold seconds must be in (0, 10]')
    if args.hold_slip_limit_m <= 0 or args.hold_slip_limit_m > .015:
        parser.error('hold slip limit must be in (0, .015]')
    if abs(args.grasp_offset_y_mm) > 10 or abs(args.wrist_yaw_deg) > 10:
        parser.error('representative perturbations are limited to +/-10 mm and +/-10 deg')
    THRESHOLDS['max_hold_relative_slip_m']=args.hold_slip_limit_m
    sides=('left','right') if args.side=='both' else (args.side,)
    evidence={'thresholds_fixed_before_run':THRESHOLDS,
              'max_control_cycles_per_case': MAX_CYCLES,
              'note':'synthetic input; no live PICO; right bottle start is independent',
              'scene':str(args.scene),'config':str(args.config or ROOT/'configs/ar5_pick.json'),
              'mapping_config':str(args.mapping_config or ROOT/'configs/ar5_mapping.json'),
              'cases':{s:run_case(s,args.scene,config_path=args.config,
                                   mapping_config_path=args.mapping_config,
                                   force_multiplier=args.force_multiplier,
                                   hold_seconds=args.hold_seconds,
                                   grasp_offset_y_m=args.grasp_offset_y_mm / 1000.,
                                   wrist_yaw_deg=args.wrist_yaw_deg) for s in sides}}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(evidence,indent=2,ensure_ascii=False,
                                          default=json_fallback)+'\n')
    summary={s:{'pass':all(c['checks'].values()),
                'failed':[name for name,ok in c['checks'].items() if not ok],
                'error':c['error'],
                'metrics':{k:c['metrics'][k] for k in (
                    'min_hold_body_bottom_clearance_m','max_hold_relative_slip_m',
                    'bilateral_body_contact_fraction','min_transfer_body_bottom_clearance_m',
                    'max_transfer_relative_slip_m','plate_support_fraction',
                    'final_bottle_xy_plate_offset_m','danger_cycle_count',
                    'max_settled_tcp_position_error_m','hold_force',
                    'transfer_force')}} for s,c in evidence['cases'].items()}
    print(json.dumps({'summary':summary,'output':str(args.output)},ensure_ascii=False,
                     default=json_fallback),flush=True)
    if not all(item['pass'] for item in summary.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
