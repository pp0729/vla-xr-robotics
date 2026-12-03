"""Predeclared hand-space acceptance tests through IK, ctrl and MuJoCo physics.

All generated hand input is synthetic. The historical PICO JSONL files are
separately replayed by teleop_ar5.py and are never described as this test.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import meshcat.transformations as tf
import mujoco
import numpy as np

from ar5_operator.controller import DualOperator
from ar5_operator.frames import R_HEADSET_TO_WORLD, matrix, pose_error
from ar5_operator.model import V2Scene


LIMITS={
    'position_after_one_second_m':.010,
    'orientation_after_one_second_rad':math.radians(5),
    '10cm_hand_min_flange_motion_m':.040,
    '5mm_hand_min_flange_motion_m':.0015,
    '10mm_hand_min_flange_motion_m':.003,
    '30deg_hand_min_flange_rotation_rad':math.radians(25),
    'normal_return_position_m':.010,
    'normal_return_rotation_rad':math.radians(5),
    'normal_contact_cycles':0,
    'normal_fault_cycles':0,
    'normal_limited_fraction':.05,
    'max_actual_joint_speed_rad_s':.8,
    'max_ctrl_rate_rad_s':.8,
    'fixed_ctrl_joint_drift_rad':.015,
    'fixed_target_ctrl_drift_rad':.001,
    'fixed_target_flange_drift_m':.002,
    'marker_min_jacobian_singular_m_per_rad':.08,
    'marker_min_joint_margin_rad':.15,
    'boundary_return_within_s':1.0,
    'boundary_first_10cm_actual_reversal_m':.005,
    'boundary_final_offset_m':.010,
    'fast_reversal_response_s':.5,
    'fast_reversal_return_m':.010,
    'fast_reversal_return_rotation_rad':math.radians(5),
    'release_residual_m':.010,
    'takeover_ctrl_jump_rad':1e-9,
    'control_p99_ms':10.0,
}


def xr_pose(world_xyz,world_axis_angle):
    xyz=R_HEADSET_TO_WORLD.T@np.asarray(world_xyz,dtype=float)
    delta=np.asarray(world_axis_angle,dtype=float)
    angle=float(np.linalg.norm(delta))
    q_world=tf.quaternion_about_axis(angle,delta/angle) if angle>1e-10 else np.array([1.,0,0,0])
    basis=np.eye(4)
    basis[:3,:3]=R_HEADSET_TO_WORLD
    b=tf.quaternion_from_matrix(basis)
    q_sdk=tf.quaternion_multiply(tf.quaternion_multiply(tf.quaternion_conjugate(b),q_world),b)
    return [*xyz.tolist(),*q_sdk[1:].tolist(),float(q_sdk[0])]


def send(operator,number,hands,grips=None,stamp_step=10_000_000):
    grips=grips or {side:1.0 if side in hands else 0.0 for side in ('left','right')}
    sample={'timestamp_ns':1_000_000_000+number*stamp_step}
    for side in ('left','right'):
        if side in hands:
            xyz,rot=hands[side]
            pose=xr_pose(xyz,rot)
        else:
            pose=None
        sample[side]={'pose':pose,'grip':grips[side]}
    now_ns=100_000_000_000+number*10_000_000
    return operator.cycle(sample,now_ns)


def triangular(t,outward_s,hold_s,return_s):
    if t<1:return 0.0
    if t<1+outward_s:return (t-1)/outward_s
    if t<1+outward_s+hold_s:return 1.0
    if t<1+outward_s+hold_s+return_s:return 1-(t-1-outward_s-hold_s)/return_s
    return 0.0


def motion_case(operator,name,motions,outward_s=3.0,hold_s=1.0,return_s=3.0,boundary=False):
    operator.reset(require_release=False)
    scene=operator.scene
    for _ in range(100):scene.step()
    start={side:scene.flange(side) for side in ('left','right')}
    duration=1+outward_s+hold_s+return_s+1
    rows=[]
    times=[]
    max_speed=max_ctrl_rate=max_force_fraction=0.0
    contact_cycles=fault_cycles=limited_cycles=0
    prior_ctrl=scene.data.ctrl.copy()
    for number in range(round(duration/scene.control_dt)):
        t=number*scene.control_dt
        f=triangular(t,outward_s,hold_s,return_s)
        hands={side:(np.asarray(spec[0])*f,np.asarray(spec[1])*f)
               for side,spec in motions.items()}
        before=time.perf_counter()
        info=send(operator,number,hands)
        times.append((time.perf_counter()-before)*1000)
        contact_cycles+=bool(info['actual_contact'])
        fault_cycles+=operator.fault is not None
        limited_cycles+=any(info['modes'][side]=='limited' for side in motions)
        max_speed=max(max_speed,float(np.max(np.abs(scene.data.qvel))))
        max_ctrl_rate=max(max_ctrl_rate,float(np.max(np.abs(scene.data.ctrl-prior_ctrl)))/scene.control_dt)
        max_force_fraction=max(max_force_fraction,float(np.max(np.abs(scene.data.actuator_force)/scene.model.actuator_forcerange[:,1])))
        prior_ctrl=scene.data.ctrl.copy()
        if number%10==0:
            rows.append({'t_s':t,'hand_fraction':f,'modes':info['modes'],
                         'limits':info['limits'],
                         'request':{side:operator.arm[side].requested_pose.tolist() if operator.arm[side].requested_pose is not None else None for side in motions},
                         'constrained':{side:operator.arm[side].constrained_pose.tolist() if operator.arm[side].constrained_pose is not None else None for side in motions},
                         'ctrl_rad':scene.data.ctrl.tolist(),
                         'actual':{side:scene.flange(side).tolist() for side in motions}})
    endpoint_s=1+outward_s+hold_s-.01
    baseline=min(rows,key=lambda row:abs(row['t_s']-1.0))
    endpoint=min(rows,key=lambda row:abs(row['t_s']-endpoint_s))
    final=rows[-1]
    per_side={}
    for side,spec in motions.items():
        actual=np.asarray(endpoint['actual'][side])
        motion_start=np.asarray(baseline['actual'][side])
        requested=np.asarray(endpoint['request'][side])
        constrained=np.asarray(endpoint['constrained'][side])
        final_actual=np.asarray(final['actual'][side])
        movement_pos,movement_rot=pose_error(motion_start,actual)
        hand_translation=np.asarray(spec[0],dtype=float)
        direction_norm=float(np.linalg.norm(hand_translation))
        actual_delta=actual[:3,3]-motion_start[:3,3]
        projected=float(np.dot(actual_delta,hand_translation/direction_norm)) if direction_norm>0 else None
        orthogonal=float(np.linalg.norm(actual_delta-projected*hand_translation/direction_norm)) if direction_norm>0 else None
        target_error=pose_error(actual,requested)
        constrained_error=pose_error(actual,constrained)
        return_error=pose_error(motion_start,final_actual)
        per_side[side]={'actual_position_m':movement_pos,
            'actual_rotation_rad':movement_rot,
            'projected_translation_m':projected,
            'orthogonal_translation_m':orthogonal,
            'expected_translation_m':direction_norm*scene.config['translation_scale'],
            'pre_motion_settling_m':pose_error(start[side],motion_start)[0],
            'requested_position_m':pose_error(start[side],requested)[0],
            'constrained_position_m':pose_error(start[side],constrained)[0],
            'error_after_one_second_m':target_error[0],
            'orientation_error_after_one_second_rad':target_error[1],
            'constrained_error_after_one_second_m':constrained_error[0],
            'return_position_error_m':return_error[0],
            'return_rotation_error_rad':return_error[1],
            'reference_offsets':operator.arm[side].reference_offsets}
    return {'name':name,'input_source':'synthetic hand-space',
            'simulation_time_s':float(scene.data.time),'sides':per_side,
            'limited_fraction':limited_cycles/max(1,round(duration/scene.control_dt)),
            'contact_cycles':contact_cycles,'fault_cycles':fault_cycles,
            'max_actual_joint_speed_rad_s':max_speed,
            'max_ctrl_rate_rad_s':max_ctrl_rate,
            'max_vendor_effort_fraction':max_force_fraction,
            'control_p99_ms':float(np.percentile(times,99)),
            'trace_10hz':rows}


def fixed_ctrl_and_target(operator):
    operator.reset(require_release=False)
    scene=operator.scene
    q_start=scene.data.qpos.copy()
    for _ in range(1000):scene.step()
    fixed_ctrl_drift=float(np.max(np.abs(scene.data.qpos-q_start)))
    # One stationary full-pose request after reaching a table marker.
    marker=scene.metadata['markers']['left'][0]
    delta=np.asarray(marker['offset_from_initial_flange_m'])
    for number in range(600):
        f=min(1,max(0,(number*.01-1)/3))
        send(operator,number,{'left':(delta/scene.config['translation_scale']*f,np.zeros(3))})
    before_ctrl=scene.data.ctrl.copy()
    before_pose=scene.flange('left')
    max_ctrl_drift=0.0
    for number in range(600,1100):
        send(operator,number,{'left':(delta/scene.config['translation_scale'],np.zeros(3))})
        max_ctrl_drift=max(max_ctrl_drift,float(np.max(np.abs(scene.data.ctrl-before_ctrl))))
    flange_drift=pose_error(before_pose,scene.flange('left'))[0]
    return {'fixed_ctrl_joint_drift_rad':fixed_ctrl_drift,
            'fixed_target_ctrl_drift_rad':max_ctrl_drift,
            'fixed_target_flange_drift_m':flange_drift,
            'fault':operator.fault,'actual_contacts':scene.data.ncon}


def marker_case(operator,side,index):
    scene=operator.scene
    marker=scene.metadata['markers'][side][index]
    offset=np.asarray(marker['offset_from_initial_flange_m'])
    result=motion_case(operator,marker['name'],{side:(offset/scene.config['translation_scale'],np.zeros(3))})
    # IK endpoint with the other arm held at the same initial pose.
    from ar5_operator.frames import matrix
    target=matrix(np.asarray(marker['position_world_m']),np.asarray(marker['flange_quaternion_wxyz']))
    q,ik=operator.ik[side].solve(target,scene.initial.copy())
    if q is not None:
        scene.scratch.qpos[:]=q
        mujoco.mj_forward(scene.model,scene.scratch)
        jp=np.zeros((3,scene.model.nv));jr=np.zeros((3,scene.model.nv))
        mujoco.mj_jacBody(scene.model,scene.scratch,jp,jr,scene.model.body(scene.flange_names[side]).id)
        sl=slice(0,7) if side=='left' else slice(7,14)
        result['marker_verification']={'ik':ik,'endpoint_contacts':scene.check_pose(q),
            'jacobian_min_singular_m_per_rad':float(np.linalg.svd(jp[:,sl],compute_uv=False)[-1]),
            'joint_margin_rad':float(np.min(np.minimum(q[sl]-scene.lower[sl],scene.upper[sl]-q[sl]))),
            'above_table_m':marker['position_world_m'][2]-scene.metadata['table']['top_z_m']}
    else:
        result['marker_verification']={'ik':ik}
    return result


def boundary_case(operator):
    operator.reset(require_release=False)
    scene=operator.scene
    for _ in range(100):scene.step()
    axes={'left':np.array([1.,0,0]),'right':np.array([1.,0,0])}
    initial={side:scene.flange(side)[:3,3].copy() for side in axes}
    series={side:[] for side in axes}
    contacts=0
    control_times=[]
    for number in range(1700):
        t=number*.01
        if t<1:f=0
        elif t<7:f=(t-1)/6
        elif t<9:f=1
        elif t<15:f=(15-t)/6
        else:f=0
        started=time.perf_counter()
        info=send(operator,number,{side:(axis*.5*f,np.zeros(3)) for side,axis in axes.items()})
        control_times.append((time.perf_counter()-started)*1000)
        contacts+=bool(info['actual_contact'])
        for side,axis in axes.items():
            request=operator.arm[side].requested_pose
            constrained=operator.arm[side].constrained_pose
            series[side].append({'t':t,'hand_m':.5*f,
                'request_m':float(np.dot(request[:3,3]-initial[side],axis)) if request is not None else None,
                'constrained_m':float(np.dot(constrained[:3,3]-initial[side],axis)) if constrained is not None else None,
                'actual_m':float(np.dot(scene.flange(side)[:3,3]-initial[side],axis)),
                'mode':info['modes'][side],
                'reference_offsets':operator.arm[side].reference_offsets})
    response={}
    for side,rows in series.items():
        at_reverse=rows[900]['actual_m']
        after_10cm=rows[1020]['actual_m']
        first_return=next(((i-900)*.01 for i in range(901,len(rows))
            if rows[i]['actual_m']<=at_reverse-.005),None)
        response[side]={'peak_actual_m':max(row['actual_m'] for row in rows),
             'at_reverse_m':at_reverse,'first_10cm_actual_delta_m':after_10cm-at_reverse,
             'first_10cm_constrained_delta_m':rows[1020]['constrained_m']-rows[900]['constrained_m'],
             'return_response_s':first_return,
             'final_actual_m':rows[-1]['actual_m'],
             'reference_offsets':operator.arm[side].reference_offsets,
             'trace_10hz':rows[::10]}
    return {'source':'synthetic held-grip 50cm hand push beyond ordinary boundary and reverse',
            'control_p99_ms':float(np.percentile(control_times,99)),
            'control_max_ms':float(max(control_times)),
            'response':response,'actual_contact_cycles':contacts,'fault':operator.fault}


def fast_reversal_case(operator):
    """Ten-centimetre hand demand in 0.5 s, held briefly, then reversed."""
    operator.reset(require_release=False)
    scene=operator.scene
    for _ in range(100):scene.step()
    sides=('left','right')
    axes={'left':np.array([1.,0,0]),'right':np.array([1.,0,0])}
    start={side:scene.flange(side) for side in sides}
    rows=[]
    contact_cycles=limited_cycles=0
    max_speed=0.0
    for number in range(450):
        t=number*.01
        fraction=(0 if t<1 else (t-1)/.5 if t<1.5 else 1 if t<2
                  else (2.5-t)/.5 if t<2.5 else 0)
        hands={side:(axes[side]*.1*fraction,
               np.array([0,0,math.pi/12*(1 if side=='left' else -1)*fraction]))
               for side in sides}
        info=send(operator,number,hands)
        contact_cycles+=bool(info['actual_contact'])
        limited_cycles+=any(mode=='limited' for mode in info['modes'].values())
        max_speed=max(max_speed,info['max_actual_joint_speed_rad_s'])
        rows.append({'t_s':t,'hand_fraction':fraction,
            'actual':{side:float(np.dot(scene.flange(side)[:3,3]-start[side][:3,3],axes[side]))
                      for side in sides},
            'rotation_rad':{side:pose_error(start[side],scene.flange(side))[1] for side in sides},
            'ctrl_rad':scene.data.ctrl.tolist()})
    result={'source':'synthetic 10cm both hands + opposite 15deg wrists, 0.5s out/in',
            'contact_cycles':contact_cycles,'limited_cycles':limited_cycles,
            'fault':operator.fault,'max_actual_joint_speed_rad_s':max_speed,
            'sides':{},'trace_100hz':rows}
    for side in sides:
        at_reverse=rows[200]['actual'][side]
        response=next(((row['t_s']-2) for row in rows[201:]
                       if row['actual'][side]<=at_reverse-.005),None)
        result['sides'][side]={'outward_m':at_reverse,
             'outward_rotation_rad':rows[200]['rotation_rad'][side],
             'response_s':response,
             'actual_after_0.5s_reverse_m':rows[250]['actual'][side],
             'final_offset_m':rows[-1]['actual'][side],
             'final_rotation_error_rad':rows[-1]['rotation_rad'][side]}
    return result


def state_case(operator,root):
    operator.reset(require_release=False)
    scene=operator.scene
    for _ in range(100):scene.step()
    for number in range(300):
        f=min(1,max(0,(number*.01-1)/2))
        send(operator,number,{'left':(np.array([0,.10*f,0]),np.zeros(3))})
    before_release=scene.flange('left')[:3,3].copy()
    inactive_ctrl_moved=float(np.max(np.abs(scene.data.ctrl[7:]-scene.initial[7:])))
    for number in range(300,400):
        send(operator,number,{},grips={'left':0.0,'right':0.0})
    release_residual=float(np.linalg.norm(scene.flange('left')[:3,3]-before_release))
    before=scene.data.ctrl.copy()
    send(operator,400,{'left':(np.array([.20,0,0]),np.zeros(3))})
    regrip_jump=float(np.max(np.abs(scene.data.ctrl-before)))
    sample={'timestamp_ns':1_000_000_000+400*10_000_000,
            'left':{'grip':1.0,'pose':xr_pose(np.array([.25,0,0]),np.zeros(3))},
            'right':{'grip':0.0,'pose':None}}
    for k in range(15):
        info=operator.cycle(sample,104_010_000_000+k*10_000_000)
    short_mode=operator.arm['left'].mode
    for k in range(15,30):
        info=operator.cycle(sample,104_010_000_000+k*10_000_000)
    stale_mode=operator.arm['left'].mode
    blocked_ctrl=scene.data.ctrl.copy()
    sample['timestamp_ns']+=400_000_000
    operator.cycle(sample,104_310_000_000)
    stale_held=operator.arm['left'].mode=='regrip_required' and np.array_equal(scene.data.ctrl,blocked_ctrl)
    sample['timestamp_ns']+=10_000_000
    sample['left']['grip']=0.0
    sample['left']['pose']=None
    operator.cycle(sample,104_320_000_000)
    before=scene.data.ctrl.copy()
    sample['timestamp_ns']+=10_000_000
    sample['left']['grip']=1.0
    sample['left']['pose']=xr_pose(np.array([.25,0,0]),np.zeros(3))
    operator.cycle(sample,104_330_000_000)
    post_pause_jump=float(np.max(np.abs(scene.data.ctrl-before)))
    operator.reset(require_release=True)
    reset_complete=(np.array_equal(scene.data.qpos,scene.initial) and
                    np.array_equal(scene.data.ctrl,scene.initial) and
                    np.array_equal(scene.data.qvel,np.zeros(14)) and
                    operator.modes()=={'left':'regrip_required','right':'regrip_required'} and
                    all(operator.arm[s].reference is None for s in ('left','right')))
    sample['timestamp_ns']+=10_000_000
    operator.cycle(sample,104_340_000_000)
    reset_held=operator.arm['left'].mode=='regrip_required'
    evidence=json.loads((root/'third_party/rokae_ar5_v2/derived/dual/contact_diagnostics/post_fix_direct_servo.json').read_text())
    before_physics=(scene.data.qpos.copy(),scene.data.qvel.copy(),scene.data.ctrl.copy(),float(scene.data.time))
    problem=scene.check_pose(np.asarray(evidence['candidate_target_rad']))
    after_physics=(scene.data.qpos,scene.data.qvel,scene.data.ctrl,float(scene.data.time))
    probe_independent=bool(problem and all(np.array_equal(a,b) for a,b in zip(before_physics[:3],after_physics[:3])) and before_physics[3]==after_physics[3])
    return {'release_residual_m':release_residual,'inactive_right_ctrl_moved_rad':inactive_ctrl_moved,
            'regrip_ctrl_jump_rad':regrip_jump,'short_pause_mode':short_mode,
            'stale_mode':stale_mode,'stale_held_no_jump':stale_held,
            'post_pause_regrip_ctrl_jump_rad':post_pause_jump,
            'reset_complete':reset_complete,'reset_held_until_release':reset_held,
            'known_collision_probe_independent':probe_independent,
            'known_collision_probe':problem}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--report',type=Path,default=Path('/tmp/ar5_operator_acceptance.json'))
    args=parser.parse_args()
    root=args.root.resolve()
    cfg=json.loads((args.config or root/'configs/ar5_operator.json').read_text())
    scene=V2Scene(root,cfg,args.scene or root/'third_party/rokae_ar5_v2/derived/operator_scene_shoulder/scene.xml')
    operator=DualOperator(scene)
    report={'source':'synthetic hand-space; not real PICO',
            'limits_predeclared':LIMITS,'cases':{},'failures':[]}
    fixed=fixed_ctrl_and_target(operator)
    report['fixed']=fixed
    if fixed['fixed_ctrl_joint_drift_rad']>LIMITS['fixed_ctrl_joint_drift_rad'] or fixed['fixed_target_ctrl_drift_rad']>LIMITS['fixed_target_ctrl_drift_rad'] or fixed['fixed_target_flange_drift_m']>LIMITS['fixed_target_flange_drift_m'] or fixed['fault'] or fixed['actual_contacts']:
        report['failures'].append('fixed ctrl or fixed flange target drift')
    for side in ('left','right'):
        for axis in range(3):
            for sign in (-1,1):
                name=f'{side}_translation_{axis}_{"neg" if sign<0 else "pos"}'
                motion={side:(sign*np.eye(3)[axis]*.10,np.zeros(3))}
                case=motion_case(operator,name,motion)
                report['cases'][name]=case
                result=case['sides'][side]
                if result['projected_translation_m']<LIMITS['10cm_hand_min_flange_motion_m']:
                    report['failures'].append(name+' movement too small')
    report['cases']['both_out_and_back']=motion_case(operator,'both_out_and_back',
        {'left':(np.array([.10,0,0]),np.zeros(3)),
         'right':(np.array([.10,0,0]),np.zeros(3))})
    for hand_m in (.005,.010):
        name=f'both_micro_{int(hand_m*1000)}mm'
        case=motion_case(operator,name,
            {side:(np.array([0,hand_m,0]),np.zeros(3)) for side in ('left','right')},
            outward_s=1,return_s=1)
        report['cases'][name]=case
        minimum=LIMITS['5mm_hand_min_flange_motion_m'] if hand_m==.005 else LIMITS['10mm_hand_min_flange_motion_m']
        for side,result in case['sides'].items():
            if result['projected_translation_m']<minimum:
                report['failures'].append(name+' '+side+' micro motion too small')
    for side in ('left','right'):
        for axis in range(3):
            for sign in (-1,1):
                name=f'{side}_rotation_{axis}_{"neg" if sign<0 else "pos"}'
                case=motion_case(operator,name,{side:(np.zeros(3),sign*np.eye(3)[axis]*math.pi/6)})
                report['cases'][name]=case
                if case['sides'][side]['actual_rotation_rad']<LIMITS['30deg_hand_min_flange_rotation_rad']:
                    report['failures'].append(name+' rotation too small')
    report['cases']['both_combined']=motion_case(operator,'both_combined',
        {'left':(np.array([.08,.02,.01]),np.array([0,0,math.pi/12])),
         'right':(np.array([.08,-.02,.01]),np.array([0,0,-math.pi/12]))})
    for side in ('left','right'):
        for index in range(3):
            case=marker_case(operator,side,index)
            report['cases'][case['name']]=case
            v=case['marker_verification']
            if (v['ik']['status']!='solved' or v['endpoint_contacts'] or
                    v['jacobian_min_singular_m_per_rad']<LIMITS['marker_min_jacobian_singular_m_per_rad'] or
                    v['joint_margin_rad']<LIMITS['marker_min_joint_margin_rad']):
                report['failures'].append(case['name']+' marker geometry')
    boundary=boundary_case(operator)
    report['boundary']=boundary
    fast=fast_reversal_case(operator)
    report['fast_reversal']=fast
    for side,result in fast['sides'].items():
        if (result['outward_m']<LIMITS['10cm_hand_min_flange_motion_m'] or
                result['response_s'] is None or
                result['response_s']>LIMITS['fast_reversal_response_s'] or
                abs(result['final_offset_m'])>LIMITS['fast_reversal_return_m'] or
                result['final_rotation_error_rad']>LIMITS['fast_reversal_return_rotation_rad']):
            report['failures'].append('fast reversal '+side)
    if (fast['contact_cycles'] or fast['limited_cycles'] or fast['fault'] or
            fast['max_actual_joint_speed_rad_s']>LIMITS['max_actual_joint_speed_rad_s']):
        report['failures'].append('fast reversal contact/limit/fault/speed')
    for side,response in boundary['response'].items():
        if (response['first_10cm_actual_delta_m']>-LIMITS['boundary_first_10cm_actual_reversal_m'] or
                response['first_10cm_constrained_delta_m']>=0 or
                response['return_response_s'] is None or
                response['return_response_s']>LIMITS['boundary_return_within_s'] or
                abs(response['final_actual_m'])>LIMITS['boundary_final_offset_m']):
            report['failures'].append('boundary '+side+' did not return while held')
    if boundary['actual_contact_cycles'] or boundary['fault']:
        report['failures'].append('boundary contact/fault')
    states=state_case(operator,root)
    report['state']=states
    if (states['release_residual_m']>LIMITS['release_residual_m'] or
            states['inactive_right_ctrl_moved_rad']>1e-9 or
            states['regrip_ctrl_jump_rad']>LIMITS['takeover_ctrl_jump_rad'] or
            states['short_pause_mode']=='regrip_required' or
            states['stale_mode']!='regrip_required' or not states['stale_held_no_jump'] or
            states['post_pause_regrip_ctrl_jump_rad']>LIMITS['takeover_ctrl_jump_rad'] or
            not states['reset_complete'] or not states['reset_held_until_release'] or
            not states['known_collision_probe_independent']):
        report['failures'].append('release/pause/regrip/reset/contact-probe state')
    for name,case in report['cases'].items():
        if case['contact_cycles']>LIMITS['normal_contact_cycles'] or case['fault_cycles']>LIMITS['normal_fault_cycles']:
            report['failures'].append(name+' contact/fault')
        if case['limited_fraction']>LIMITS['normal_limited_fraction']:
            report['failures'].append(name+' excessive limitation')
        if case['max_actual_joint_speed_rad_s']>LIMITS['max_actual_joint_speed_rad_s']+1e-4:
            report['failures'].append(name+' actual joint speed')
        if case['max_ctrl_rate_rad_s']>LIMITS['max_ctrl_rate_rad_s']+1e-4:
            report['failures'].append(name+' ctrl rate')
        if case['control_p99_ms']>LIMITS['control_p99_ms']:
            report['failures'].append(name+' control time')
        for side,result in case['sides'].items():
            if result['error_after_one_second_m']>LIMITS['position_after_one_second_m']:
                report['failures'].append(name+' '+side+' position after 1s')
            if result['orientation_error_after_one_second_rad']>LIMITS['orientation_after_one_second_rad']:
                report['failures'].append(name+' '+side+' orientation after 1s')
            if result['return_position_error_m']>LIMITS['normal_return_position_m']:
                report['failures'].append(name+' '+side+' return position')
            if result['return_rotation_error_rad']>LIMITS['normal_return_rotation_rad']:
                report['failures'].append(name+' '+side+' return orientation')
    report['status']='PASS' if not report['failures'] else 'FAIL'
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':report['status'],'failures':report['failures'],
                      'report':str(args.report),'case_count':len(report['cases'])},ensure_ascii=False))
    if report['failures']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
