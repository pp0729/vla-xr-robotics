"""Headless synthetic PICO-sample regression through IK, ctrl and MuJoCo.

No hand/controller is connected. Right-arm pickup uses an independent starting
condition with the bottle on the right side; it does not claim cross-body reach.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import meshcat.transformations as tf

ROOT=Path(os.environ.get('AR5_ROOT',Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts/simulation'))
sys.path.insert(0,str(ROOT/'scripts/misc'))
from ar5_operator.controller import DualOperator
from ar5_operator.frames import R_HEADSET_TO_WORLD,pose_error
from ar5_operator.mapping import load_baseline
from ar5_operator.pick_model import PickScene
from build_ar5_pick_scene import SOURCE,build

THRESHOLDS={'settled_tcp_position_error_m':.010,'settled_tcp_rotation_error_deg':5.,
            'min_bottle_lift_m':.050,'max_bottle_hold_drift_m':.015,
            'max_plate_center_offset_m':.040,'micro_5mm_min_tcp_m':.001,
            'micro_10mm_min_tcp_m':.0025,'return_error_m':.010,
            'reverse_latency_s':.50,'max_release_motion_m':.010}

class Drive:
 def __init__(self,scene):
  self.scene=scene;self.operator=DualOperator(scene)
  self.initial={s:scene.flange(s).copy() for s in ('left','right')}
  self.hand_xyz={s:np.zeros(3) for s in ('left','right')}
  self.hand_rot={s:np.eye(3) for s in ('left','right')}
  self.grip={s:0. for s in ('left','right')};self.trigger={s:0. for s in ('left','right')}
  self.stamp=1_000_000_000;self.now=time.monotonic_ns();self.timing=[];self.limits=Counter();self.danger=[]
  self.max_qspeed=0.;self.max_track=0.;self.max_force_ratio=0.;self.max_gripper_force_ratio=0.
  self.max_vendor_limit_violation=0.;self.contact_categories=Counter()
 def sample(self):
  out={'timestamp_ns':self.stamp}
  for s in ('left','right'):
   transform=np.eye(4);transform[:3,:3]=R_HEADSET_TO_WORLD.T@self.hand_rot[s]@R_HEADSET_TO_WORLD
   q_wxyz=tf.quaternion_from_matrix(transform)
   q=q_wxyz[[1,2,3,0]]
   out[s]={'grip':self.grip[s],'trigger':self.trigger[s],
           'pose':[*(R_HEADSET_TO_WORLD.T@self.hand_xyz[s]),*q] if self.grip[s] else None}
  return out
 def tick(self):
  start=time.perf_counter_ns();info=self.operator.cycle(self.sample(),self.now)
  elapsed=(time.perf_counter_ns()-start)*1e-6;self.timing.append(elapsed)
  self.stamp+=10_000_000;self.now+=10_000_000
  self.max_qspeed=max(self.max_qspeed,info['max_actual_joint_speed_rad_s'])
  self.max_track=max(self.max_track,info['max_joint_tracking_error_rad'])
  self.max_force_ratio=max(self.max_force_ratio,float(np.max(np.abs(
    self.scene.data.actuator_force[self.scene.arm_actuator_ids])/self.scene.effort)))
  grip_ids=list(self.scene.gripper_actuator_ids.values())
  self.max_gripper_force_ratio=max(self.max_gripper_force_ratio,float(np.max(np.abs(
    self.scene.data.actuator_force[grip_ids])/self.scene.config['gripper_force_limit_nm'])))
  q=self.scene.arm_qpos()
  self.max_vendor_limit_violation=max(self.max_vendor_limit_violation,float(np.max(np.maximum(
    np.maximum(self.scene.bounds[:,0]-q,q-self.scene.bounds[:,1]),0))))
  for c in self.scene.last_contacts:self.contact_categories[c['category']]+=1
  if info['predicted_contact']:
   e=info['predicted_contact'][0];self.limits[(e['source'],e.get('probe',''))]+=1
  if info['actual_contact']:self.danger.extend(info['actual_contact'])
  if self.operator.fault:raise AssertionError(self.operator.fault)
  return info
 def hold(self,seconds):
  for _ in range(round(seconds/.01)):self.tick()
 def move(self,side,world_xyz,seconds,rotvec=None):
  goal=np.asarray(world_xyz,float);initial=self.hand_xyz[side].copy()
  r0=self.hand_rot[side].copy()
  rv=np.asarray(rotvec if rotvec is not None else [0,0,0],float)
  r1=tf.rotation_matrix(np.linalg.norm(rv),rv/np.linalg.norm(rv))[:3,:3] if np.linalg.norm(rv)>1e-12 else np.eye(3)
  relative=np.eye(4);relative[:3,:3]=r1@r0.T
  angle,axis,_=tf.rotation_from_matrix(relative)
  for k in range(round(seconds/.01)):
   f=(k+1)/round(seconds/.01)
   self.hand_xyz[side]=initial+f*(goal-initial)
   self.hand_rot[side]=tf.rotation_matrix(f*angle,axis)[:3,:3]@r0
   self.tick()
 def move_tcp(self,side,xyz,seconds):
  self.move(side,(np.asarray(xyz)-self.initial[side][:3,3])/
            self.scene.config['translation_scale'],seconds)
 def tcp(self,side):return self.scene.flange(side).copy()
 def bottle(self):return self.scene.data.qpos[self.scene.bottle_qpos_id:self.scene.bottle_qpos_id+3].copy()
 def report(self):
  return {'cycles':len(self.timing),'sim_time_s':float(self.scene.data.time),
          'control_ms_mean':float(np.mean(self.timing)),'control_ms_p99':float(np.percentile(self.timing,99)),
          'control_ms_max':max(self.timing),'control_over_10ms':sum(t>10 for t in self.timing),
          'max_arm_speed_rad_s':self.max_qspeed,'max_arm_tracking_rad':self.max_track,
          'max_arm_effort_fraction':self.max_force_ratio,
          'max_gripper_effort_fraction':self.max_gripper_force_ratio,
          'max_vendor_joint_limit_violation_rad':self.max_vendor_limit_violation,
          'contact_categories':dict(self.contact_categories),
          'prediction_limit_counts':{str(k):v for k,v in self.limits.items()},
          'danger_contacts':self.danger}

def make_default(scene_path=None,config_path=None):
 config=json.loads((Path(config_path) if config_path is not None else ROOT/'configs/ar5_pick.json').read_text())
 scene=PickScene(ROOT,config,Path(scene_path) if scene_path is not None else
                 ROOT/'third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml')
 scene.mapping_baseline=load_baseline(ROOT/'configs/ar5_mapping.json',scene)
 scene.mapping=scene.mapping_baseline
 return Drive(scene)

def full_pick(d,side):
 # All xyz are TCP targets in world metres. The sole robot actuator path is
 # hand sample -> relative mapping -> IK -> braking governor -> mj_step.
 y=.11 if side=='left' else -.22
 x0=d.initial[side][:3,3].copy();d.grip[side]=1.;d.tick();d.hold(1.)
 rows=[]
 def snap(stage,target=None):
  t=d.tcp(side);b=d.bottle();actual=d.scene.gripper_actual(side)
  row={'stage':stage,'tcp_m':t[:3,3].tolist(),'bottle_m':b.tolist(),
       'tcp_rotation_error_deg':math.degrees(pose_error(d.initial[side],t)[1]),
       'narrow_rad':actual,'mode':d.operator.arm[side].mode,
       'limit':d.operator.arm[side].limit_reason,
       'support':sum(c['category']=='bottle_support' for c in d.scene.last_contacts),
       'finger_contacts':sum(c['category']=='finger_bottle' for c in d.scene.last_contacts)}
  if target is not None:row['tcp_position_error_m']=float(np.linalg.norm(t[:3,3]-target))
  rows.append(row)
 snap('settle')
 stages=[('approach',[.395,y,.53],1.5),('grasp_pose',[.42,y,.53],1.5)]
 for name,point,t in stages:d.move_tcp(side,point,t);d.hold(1.);snap(name,point)
 d.trigger[side]=1.;d.hold(2.);snap('close',[.42,y,.53])
 d.move_tcp(side,[.42,y,.61],2.);d.hold(1.);snap('lift',[.42,y,.61])
 d.hold(3.);snap('hold',[.42,y,.61])
 route=[('transfer1',[.38,0 if side=='left' else -.16,.61],2.),
        ('transfer2',[.34,-.09,.61],2.),('place',[.34,-.09,.54],2.)]
 for name,point,t in route:d.move_tcp(side,point,t);d.hold(1.);snap(name,point)
 d.trigger[side]=0.;d.move_tcp(side,[.34,-.09,.555],1.5);d.hold(1.);snap('open',[.34,-.09,.555])
 d.move_tcp(side,[.34,-.09,.61],2.);d.hold(1.);snap('withdraw',[.34,-.09,.61])
 height0=.46
 checks={
  'gripper_closes':rows[3]['narrow_rad']>-.55 and rows[3]['narrow_rad']<-.15,
  'bottle_lift':rows[5]['bottle_m'][2]-height0>=THRESHOLDS['min_bottle_lift_m'],
  'hold_drift':abs(rows[5]['bottle_m'][2]-rows[4]['bottle_m'][2])<=THRESHOLDS['max_bottle_hold_drift_m'],
  'held_without_support':rows[5]['support']==0 and rows[6]['support']==0 and rows[7]['support']==0,
  'plate_support':rows[-1]['support']>0 and math.hypot(rows[-1]['bottle_m'][0]-.34,rows[-1]['bottle_m'][1]+.09)<=THRESHOLDS['max_plate_center_offset_m'],
  'gripper_opens':rows[-1]['narrow_rad']<-.85,
  'tcp_settled':all(row.get('tcp_position_error_m',0)<=THRESHOLDS['settled_tcp_position_error_m'] for row in rows[1:]),
  'tcp_rotation':all(row['tcp_rotation_error_deg']<=THRESHOLDS['settled_tcp_rotation_error_deg'] for row in rows),
  'vendor_limits':d.max_vendor_limit_violation<1e-6,
  'no_danger':not d.danger and not d.operator.fault}
 return {'side':side,'steps':rows,'checks':checks,'metrics':d.report()}

def motions(d,side):
 result={};d.grip[side]=1.;d.tick();d.hold(1.)
 start=d.tcp(side)
 for name,axis in [('front',[1,0,0]),('backward',[-1,0,0]),
                   ('outward',[0,1 if side=='left' else -1,0]),
                   ('inward',[0,-1 if side=='left' else 1,0]),
                   ('up',[0,0,1]),('down',[0,0,-1])]:
  before=d.tcp(side);d.move(side,np.array(axis)*.10,1.5);d.hold(1.)
  peak=d.tcp(side);d.move(side,np.zeros(3),1.5);d.hold(1.)
  final=d.tcp(side)
  result[name]={'out_m':float(np.dot(peak[:3,3]-before[:3,3],axis)),
                'return_m':float(np.linalg.norm(final[:3,3]-start[:3,3])),
                'pass':float(np.dot(peak[:3,3]-before[:3,3],axis))>=.03 and
                       float(np.linalg.norm(final[:3,3]-start[:3,3]))<=THRESHOLDS['return_error_m']}
 for mm,required in [(5,THRESHOLDS['micro_5mm_min_tcp_m']),(10,THRESHOLDS['micro_10mm_min_tcp_m'])]:
  d.move(side,[mm*.001,0,0],1.);d.hold(1.)
  motion=float(d.tcp(side)[0,3]-start[0,3])
  result[f'micro_{mm}mm']={'tcp_forward_m':motion,'pass':motion>=required}
  d.move(side,np.zeros(3),1.);d.hold(1.)
 for axis,vec in [('yaw',[0,0,1]),('roll',[1,0,0]),('pitch',[0,1,0])]:
  for sign in (1,-1):
   d.move(side,np.zeros(3),1.5,rotvec=(np.array(vec)*sign*math.pi/6).tolist());d.hold(1.)
   p=d.tcp(side)
   expected=tf.rotation_matrix(sign*math.pi/6,vec)[:3,:3]@start[:3,:3]
   relative=p[:3,:3]@expected.T
   angle=math.degrees(math.acos(float(np.clip((np.trace(relative)-1)/2,-1,1))))
   result[f'{axis}_{sign:+d}30deg']={'rotation_error_deg':angle,
                                    'pass':angle<=THRESHOLDS['settled_tcp_rotation_error_deg']}
   d.move(side,np.zeros(3),1.0,rotvec=[0,0,0]);d.hold(.5)
 # One combined translation and wrist request.
 d.move(side,[.05,.04,.03],1.5,rotvec=[0,0,.25]);d.hold(1.)
 combined=d.tcp(side);result['combined']={'tcp_translation_m':float(np.linalg.norm(combined[:3,3]-start[:3,3])),
                      'pass':float(np.linalg.norm(combined[:3,3]-start[:3,3]))>=.02}
 d.move(side,np.zeros(3),1.5,rotvec=[0,0,0]);d.hold(1.)
 # Release holds the current servo goal and regrip at the current hand pose.
 before=d.tcp(side);d.grip[side]=0.;d.hold(1.)
 after=d.tcp(side);release_motion=float(np.linalg.norm(after[:3,3]-before[:3,3]))
 d.grip[side]=1.;d.tick();takeover=d.tcp(side)
 d.move(side,[.01,0,0],.5);d.hold(1.)
 result['release_regrip']={'release_motion_m':release_motion,
  'takeover_jump_m':float(np.linalg.norm(takeover[:3,3]-after[:3,3])),
  'post_regrip_motion_m':float(np.linalg.norm(d.tcp(side)[:3,3]-takeover[:3,3])),
  'pass':release_motion<=THRESHOLDS['max_release_motion_m'] and
   float(np.linalg.norm(takeover[:3,3]-after[:3,3]))<.002}
 d.operator.reset(require_release=True)
 result['reset']={'qpos_arm_error_rad':float(np.max(np.abs(d.scene.arm_qpos()-d.scene.initial))),
                  'ctrl_arm_error_rad':float(np.max(np.abs(d.scene.arm_ctrl()-d.scene.initial))),
                  'bottle_position_error_m':float(np.linalg.norm(d.bottle()-d.scene.config['bottle_start_xyz_m'])),
                  'modes':d.operator.modes()}
 result['reset']['pass']=result['reset']['qpos_arm_error_rad']<1e-9 and result['reset']['ctrl_arm_error_rad']<1e-9 and result['reset']['bottle_position_error_m']<1e-9
 return {'side':side,'cases':result,'metrics':d.report()}

def boundary(d,side):
 d.grip[side]=1.;d.tick();d.hold(.5)
 start=d.tcp(side)[:3,3].copy();modes=Counter()
 # 70 cm hand / 35 cm requested TCP exceeds the fixed 28 cm station radius.
 # Slow outward request avoids the sample-jump guard.
 for f in np.linspace(0,1,301)[1:]:
  d.hand_xyz[side]=np.array([0,f*.70,0])
  info=d.tick();modes[info['modes'][side]]+=1
 far=d.tcp(side)[:3,3].copy();reverse_start=d.scene.data.time
 latency=None
 for f in np.linspace(1,0,301)[1:]:
  d.hand_xyz[side]=np.array([0,f*.70,0])
  info=d.tick();modes[info['modes'][side]]+=1
  if latency is None and d.tcp(side)[1,3]<far[1]-.003:latency=d.scene.data.time-reverse_start
 d.hold(1.)
 final=d.tcp(side)[:3,3].copy()
 return {'outward_m':float(far[1]-start[1]),'return_error_m':float(np.linalg.norm(final-start)),
         'reverse_latency_s':latency,'modes':dict(modes),'metrics':d.report(),
         'pass':latency is not None and latency<=THRESHOLDS['reverse_latency_s'] and
                float(np.linalg.norm(final-start))<=THRESHOLDS['return_error_m'] and
                modes['limited']>0 and not d.operator.fault}

def grippers_and_pause(d):
    result={}
    for side in ('left','right'):
        d.grip[side]=1.;d.tick();d.hold(.5)
        d.trigger[side]=1.;d.hold(2.)
        closed=d.scene.gripper_actual(side)
        wide=float(d.scene.data.qpos[d.scene.gripper_wide_qpos_ids[side]])
        d.grip[side]=0.;d.hold(1.)
        released=d.scene.gripper_actual(side)
        d.grip[side]=1.;d.tick()  # trigger still 1: no takeover jump
        regrip=d.scene.gripper_ctrl(side)
        d.trigger[side]=0.;d.hold(2.)
        opened=d.scene.gripper_actual(side)
        result[side]={'closed_narrow_rad':closed,'closed_wide_rad':wide,
            'released_hold_rad':released,'regrip_ctrl_rad':regrip,'opened_rad':opened,
            'pass':closed>-.15 and abs(closed+wide)<.01 and abs(released-closed)<.01
                   and abs(regrip-closed)<.02 and opened<-.85}
        d.grip[side]=0.;d.tick()
    # A shared SDK timestamp may repeat under polling; after 0.25 s with no
    # change the input requires release, then regrip, without a TCP jump.
    side='left';d.grip[side]=1.;d.tick();d.hold(.1)
    stamp=d.operator.last_stamp
    for _ in range(30):
        d.stamp=stamp;d.tick()
    invalid=d.operator.arm[side].mode
    d.stamp=stamp+10_000_000;d.tick();still_blocked=d.operator.arm[side].mode
    before=d.tcp(side)[:3,3].copy()
    d.grip[side]=0.;d.tick();d.grip[side]=1.;d.tick()
    after=d.tcp(side)[:3,3].copy()
    result['input_pause']={'after_stall':invalid,'on_resume_without_release':still_blocked,
        'takeover_jump_m':float(np.linalg.norm(after-before)),
        'pass':invalid=='regrip_required' and still_blocked=='regrip_required' and
               float(np.linalg.norm(after-before))<.002}
    return {'cases':result,'metrics':d.report()}

def kinematics(d):
    result={}
    for side in ('left','right'):
        solver=d.operator.ik[side]
        errors=[]
        for shift in (0.,.12,-.10):
            q=d.scene.initial.copy()
            q[(0 if side=='left' else 7)+2]+=shift
            q[(0 if side=='left' else 7)+4]-=shift*.5
            solver.set_seed(q)
            placo=solver.robot.get_T_world_frame(d.scene.flange_names[side])
            mujoco=d.scene.flange_at(side,q)
            errors.append(pose_error(placo,mujoco))
        result[side]={'max_position_error_m':max(x[0] for x in errors),
                      'max_rotation_error_rad':max(x[1] for x in errors),
                      'pass':max(x[0] for x in errors)<1e-5 and max(x[1] for x in errors)<1e-5}
    return {'cases':result}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
 args=parser.parse_args()
 evidence={'kind':'synthetic SDK-shape input, not a real PICO recording',
           'thresholds_fixed_before_run':THRESHOLDS,'default_scene':str(ROOT/'third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml'),
           'cases':{}}
 d=make_default();evidence['cases']['left_pick']=full_pick(d,'left')
 d=make_default();evidence['cases']['urdf_mjcf_tcp']=kinematics(d)
 d=make_default();evidence['cases']['left_motion']=motions(d,'left')
 d=make_default();evidence['cases']['left_boundary']=boundary(d,'left')
 d=make_default();evidence['cases']['right_motion']=motions(d,'right')
 d=make_default();evidence['cases']['grippers_and_pause']=grippers_and_pause(d)
 # Independent physical starting condition: bottle starts on operator right.
 with tempfile.TemporaryDirectory(prefix='ar5_pick_right_') as tmp:
  config=json.loads((ROOT/'configs/ar5_pick.json').read_text())
  config['initial_joint_positions_rad'][0]=.8
  config['initial_joint_positions_rad'][7]=0
  config['bottle_start_xyz_m']=[.42,-.22,.46]
  path=Path(tmp);cfg=path/'right_config.json';cfg.write_text(json.dumps(config))
  build(ROOT,SOURCE,path/'right_scene',cfg)
  d=Drive(PickScene(ROOT,config,path/'right_scene/scene.xml'))
  evidence['cases']['right_pick_own_side']=full_pick(d,'right')
 out=args.output or ROOT/'logs/ar5_pick_regression'/('pick_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')
 results={
  name:(all(case['checks'].values()) if 'checks' in case else
        all(row['pass'] for row in case['cases'].values()) if 'cases' in case else case['pass'])
  for name,case in evidence['cases'].items()}
 print(json.dumps({'evidence':str(out),'results':results},ensure_ascii=False))
 if not all(results.values()):raise SystemExit(1)

if __name__=='__main__':main()
