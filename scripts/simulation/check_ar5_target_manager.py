"""Predeclared synthetic hand-space cases through IK, ctrl and MuJoCo."""
import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from ar5_operator.controller import DualOperator
from ar5_operator.frames import pose_error
from ar5_operator.model import V2Scene
from check_ar5_operator import motion_case,send

THRESHOLDS={'normal_10cm_hand_actual_m':[.040,.060],
            'normal_return_m':.010,'normal_return_rad':math.radians(5),
            'large_wrist_position_m':.040,
            'large_wrist_rotation_ceiling_rad':.72,
            'boundary_reverse_response_s':1.0,
            'boundary_final_m':.010,
            'table_link4_clearance_m':.010,
            'boundary_regrip_reverse_s':1.0,
            'boundary_regrip_max_front_actual_x_m':.470,
            'normal_contact_cycles':0,'normal_fault_cycles':0,
            'control_p99_ms':10.0}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--config',type=Path)
parser.add_argument('--report',type=Path)
args=parser.parse_args()
root=args.root.resolve()
config=json.loads((args.config or root/'configs/ar5_operator.json').read_text())
scene=V2Scene(root,config,root/'third_party/rokae_ar5_v2/derived/operator_scene_shoulder/scene.xml')
op=DualOperator(scene)
report={'source':'synthetic hand-space; not saved PICO input',
        'thresholds_predeclared':THRESHOLDS,'cases':{},'failures':[]}

def record_case(name,case,movement_min=.04,limited_ok=False):
    report['cases'][name]={k:v for k,v in case.items() if k!='trace_10hz'}
    if case['contact_cycles'] or case['fault_cycles'] or case['control_p99_ms']>10:
        report['failures'].append(name+' contact/fault/control time')
    if not limited_ok and case['limited_fraction']>.05:
        report['failures'].append(name+' unexpectedly limited')
    for side,row in case['sides'].items():
        if row['expected_translation_m']>=.04:
            if row['projected_translation_m']<movement_min:
                report['failures'].append(name+' '+side+' insufficient movement')
        if row['return_position_error_m']>.010 or row['return_rotation_error_rad']>math.radians(5):
            report['failures'].append(name+' '+side+' did not return')

large=motion_case(op,'large_wrist_plus_translation',
    {'left':(np.array([0,.10,0]),np.array([0,0,1.])),
     'right':(np.array([0,-.10,0]),np.array([0,0,-1.]))},
    outward_s=4,hold_s=1,return_s=4)
record_case('large_wrist_plus_translation',large,limited_ok=True)
for side,row in large['sides'].items():
    if row['actual_rotation_rad']>.72:
        report['failures'].append('large wrist '+side+' exceeded fixed angular boundary')

# Slow outward, fast return with independent hand-space position command.
op.reset(require_release=False)
for _ in range(100):scene.step()
start={s:scene.flange(s).copy() for s in ('left','right')}
trace=[]; times=[]; contacts=0
for n in range(650):
    t=n*.01
    f=0 if t<1 else (t-1)/3 if t<4 else 1 if t<4.5 else (5-t)/.5 if t<5 else 0
    before=time.perf_counter()
    info=send(op,n,{s:(np.array([.1*f,0,0]),np.zeros(3)) for s in ('left','right')})
    times.append((time.perf_counter()-before)*1000)
    contacts+=bool(info['actual_contact'])
    trace.append({s:float(scene.flange(s)[0,3]-start[s][0,3]) for s in ('left','right')})
response={}
for side in ('left','right'):
    at=trace[450][side]
    response[side]={'outward_m':at,'first_5mm_reverse_s':next(((n-450)*.01 for n in range(451,650)
        if trace[n][side]<=at-.005),None),'return_m':trace[-1][side]}
    if response[side]['outward_m']<.04 or response[side]['first_5mm_reverse_s'] is None or response[side]['first_5mm_reverse_s']>.5 or abs(response[side]['return_m'])>.01:
        report['failures'].append('slow out fast return '+side)
report['cases']['slow_out_fast_return']={'response':response,'contacts':contacts,'fault':op.fault,
    'control_p99_ms':float(np.percentile(times,99))}
if contacts or op.fault:report['failures'].append('slow out fast return contact/fault')

# Four held-grip cycles; each peak and trough must preserve position mapping.
op.reset(require_release=False)
for _ in range(100):scene.step()
start={s:scene.flange(s).copy() for s in ('left','right')}
checkpoints={};contacts=0
for n in range(1800):
    t=n*.01
    f=0 if t<1 else max(0,1-abs(((t-1)%4)-2)/2) if t<17 else 0
    info=send(op,n,{s:(np.array([0,(.1 if s=='left' else -.1)*f,0]),np.zeros(3)) for s in ('left','right')})
    contacts+=bool(info['actual_contact'])
    if n in [300,500,700,900,1100,1300,1500,1700]:
        checkpoints[str(n)]={s:float((scene.flange(s)[:3,3]-start[s][:3,3])[1])*(1 if s=='left' else -1)
                             for s in ('left','right')}
for n,row in checkpoints.items():
    expected=.05 if int(n)%400==300 else 0.0
    for side,value in row.items():
        if abs(value-expected)>.01:report['failures'].append(f'four roundtrips {n} {side}')
report['cases']['four_roundtrips']={'checkpoints_m':checkpoints,'contacts':contacts,'fault':op.fault}
if contacts or op.fault:report['failures'].append('four roundtrips contact/fault')

# Eight grid targets beyond the six display markers, each physically visited.
grid={side:[] for side in ('left','right')}
for side in ('left','right'):
    sign=1 if side=='left' else -1
    initial=scene.flange(side) if op.fault is None else None
    op.reset(require_release=False)
    initial=scene.flange(side)
    for x in (.36,.43):
        for y in (.14,.20):
            target=np.array([x,sign*y,.60])
            hand=(target-initial[:3,3])/.5
            case=motion_case(op,f'{side}_table_grid_{x}_{y}',
                             {side:(hand,np.zeros(3))},outward_s=3,hold_s=1,return_s=3)
            row=case['sides'][side]
            grid[side].append({'target_xyz_m':target.tolist(),
                'actual_position_m':row['actual_position_m'],
                'endpoint_error_m':row['error_after_one_second_m'],
                'return_error_m':row['return_position_error_m'],
                'limited_fraction':case['limited_fraction'],
                'contact_cycles':case['contact_cycles'],'fault_cycles':case['fault_cycles']})
            if row['error_after_one_second_m']>.010 or row['return_position_error_m']>.010 or case['contact_cycles'] or case['fault_cycles']:
                report['failures'].append(f'table grid {side} {x} {y}')
report['cases']['table_grid']=grid

# Push toward the physical table until the fixed station edge, then exit
# without releasing either grip. Measure the actual link4/table clearance.
op.reset(require_release=False)
for _ in range(100):scene.step()
start={s:scene.flange(s).copy() for s in ('left','right')}
table=scene.model.geom('temporary_table_top').id
link4={side:next(g for g in range(scene.model.ngeom) if
    scene.model.body(int(scene.model.geom_bodyid[g])).name==config[side+'_robot_name']+'_link4'
    and scene.model.geom_contype[g]) for side in ('left','right')}
minimum={s:float('inf') for s in ('left','right')}
contact_cycles=0
return_response={s:None for s in ('left','right')}
at_reverse={}
for n in range(1700):
    t=n*.01
    f=0 if t<1 else (t-1)/6 if t<7 else 1 if t<9 else (15-t)/6 if t<15 else 0
    info=send(op,n,{s:(np.array([.5*f,0,0]),np.zeros(3)) for s in ('left','right')})
    contact_cycles+=bool(info['actual_contact'])
    for side in ('left','right'):
        distance=float(mujoco.mj_geomDistance(scene.model,scene.data,table,link4[side],1.0,np.zeros(6)))
        minimum[side]=min(minimum[side],distance)
        x=scene.flange(side)[0,3]-start[side][0,3]
        if n==900:at_reverse[side]=x
        if n>900 and return_response[side] is None and x<=at_reverse[side]-.005:
            return_response[side]=(n-900)*.01
table_exit={'min_link4_clearance_m':minimum,'reverse_response_s':return_response,
    'final_offset_m':{s:float(scene.flange(s)[0,3]-start[s][0,3]) for s in ('left','right')},
    'contact_cycles':contact_cycles,'fault':op.fault}
report['cases']['near_table_exit']=table_exit
for side in ('left','right'):
    if (minimum[side]<.01 or return_response[side] is None or return_response[side]>1 or
            abs(table_exit['final_offset_m'][side])>.01):
        report['failures'].append('near table exit '+side)
if contact_cycles or op.fault:report['failures'].append('near table exit contact/fault')

# Pure event attribution: one joint outside working margin must identify
# exactly its arm and name without modifying physical qpos.
op.reset(require_release=False)
q=scene.initial.copy();q[3]=scene.lower[3]-.001
before=(scene.data.qpos.copy(),scene.data.qvel.copy(),scene.data.ctrl.copy())
event=scene.check_pose(q)
report['cases']['left_joint_margin_event']={'event':event,'physical_untouched':all(np.array_equal(a,b)
    for a,b in zip(before,(scene.data.qpos,scene.data.qvel,scene.data.ctrl)))}
if not event or event[0].get('sides')!=['left'] or event[0].get('joint_name')!=scene.joint_names[3]:
    report['failures'].append('left joint margin attribution')

# Frozen right-arm states from real SDK replay at 135.196 s. The candidate
# improves over lagged qpos yet worsens the current ctrl clearance. The old
# recovery rule accepted this and ratcheted link5 into the temporary table.
fixture={
 'actual':[.06708787893166723,.16525844819006372,-.08226160546248877,1.3239766283925283,-.5632695724739447,.07063923191358068,.19977009508626403],
 'ctrl':[.05096796037017844,.1507251257657808,-.09622006691991913,1.3325997974952883,-.5476992501077063,.07941189491356468,.2137150641508758],
 'candidate':[-.015535754086711304,.13558735686092854,-.12077130530757468,1.368479580215849,-.492716249877008,.028264791579791573,.2235602154462169]}
full={key:np.r_[scene.initial[:7],value] for key,value in fixture.items()}
pair=next((a,b) for a,b,_ in scene.table_pairs if
    scene.model.body(int(scene.model.geom_bodyid[b])).name==config['right_robot_name']+'_link5')
distances={key:scene.clearance_distances(q)[pair] for key,q in full.items()}
ratchet_event=scene.check_pose(full['candidate'],recovery_from=(full['actual'],full['ctrl']))
report['cases']['recorded_link5_clearance_ratchet']={'clearance_m':distances,'event':ratchet_event}
if not (distances['actual']<distances['candidate']<distances['ctrl']<.01 and
        any(e.get('source')=='candidate_clearance' and e.get('sides')==['right'] and
            'link5' in e.get('bodies',[''])[-1] for e in ratchet_event)):
    report['failures'].append('recorded link5 clearance ratchet was accepted')

# Inject the known left-only margin event at the execution gate while both
# synthetic hands move. The right ctrl and physical right flange must continue.
op.reset(require_release=False)
for _ in range(100):scene.step()
right_start=scene.flange('right')
injected=None
for n in range(300):
    f=min(1,n/250)
    if n==100:
        original_check=scene.check_motion
        calls=[0]
        def one_event(next_ctrl):
            calls[0]+=1
            return event if calls[0]==1 else original_check(next_ctrl)
        scene.check_motion=one_event
        before_ctrl=scene.data.ctrl.copy()
        info=send(op,n,{s:(np.array([.10*f,0,0]),np.zeros(3)) for s in ('left','right')})
        scene.check_motion=original_check
        injected={'left_ctrl_delta_rad':float(np.max(np.abs(scene.data.ctrl[:7]-before_ctrl[:7]))),
                  'right_ctrl_delta_rad':float(np.max(np.abs(scene.data.ctrl[7:]-before_ctrl[7:]))),
                  'left_limit':info['limits']['left'],'right_limit':info['limits']['right'],
                  'modes':info['modes']}
    else:
        send(op,n,{s:(np.array([.10*f,0,0]),np.zeros(3)) for s in ('left','right')})
injected['right_actual_motion_m']=pose_error(right_start,scene.flange('right'))[0]
injected['contact']=scene.data.ncon
injected['fault']=op.fault
report['cases']['injected_left_margin_right_continues']=injected
if (injected['left_ctrl_delta_rad']>1e-12 or
        injected['right_ctrl_delta_rad']<=1e-8 or
        injected['right_actual_motion_m']<.04 or injected['right_limit'] is not None or
        injected['contact'] or injected['fault']):
    report['failures'].append('injected left margin cross-coupled right arm')

# At the fixed front edge, release/regrip with a changed hand reference,
# continue pushing, then reverse while still gripping. The front plane must
# remain fixed and the first reverse must move the actual flange inward.
op.reset(require_release=False)
for _ in range(100):scene.step()
edge_rows=[]
max_front=-float('inf')
contact_cycles=0
at_reverse=None
response_s=None
clutch_active=False
for n in range(1300):
    t=n*.01
    if t<1:hand_x=0;grip=1
    elif t<7:hand_x=(t-1)/6*.5;grip=1
    elif t<8:hand_x=.5;grip=1
    elif t<8.5:hand_x=.5;grip=0
    elif t<9:hand_x=.5;grip=1
    elif t<11:hand_x=.5+(t-9)/2*.2;grip=1
    else:hand_x=.7-(t-11)/2*.2;grip=1
    info=send(op,n,{'left':(np.array([hand_x,0,0]),np.zeros(3))} if grip else {},
              grips={'left':float(grip),'right':0.0})
    x=float(scene.flange('left')[0,3])
    max_front=max(max_front,x)
    contact_cycles+=bool(info['actual_contact'])
    clutch_active|=op.arm['left'].position_incremental_clutch
    if n==1100:at_reverse=x
    if n>1100 and response_s is None and x<=at_reverse-.005:
        response_s=(n-1100)*.01
    if n%50==0:edge_rows.append({'t_s':t,'hand_x_m':hand_x,'flange_x_m':x,
        'mode':info['modes']['left'],'incremental_clutch':op.arm['left'].position_incremental_clutch})
edge={'max_actual_front_x_m':max_front,'reverse_response_s':response_s,
      'actual_at_reverse_x_m':at_reverse,'final_actual_x_m':float(scene.flange('left')[0,3]),
      'position_incremental_clutch_entered':clutch_active,
      'contact_cycles':contact_cycles,'fault':op.fault,'trace_2hz':edge_rows}
report['cases']['regrip_at_fixed_front_boundary']=edge
if (max_front>.470 or response_s is None or response_s>1 or
        not clutch_active or contact_cycles or op.fault):
    report['failures'].append('regrip fixed front boundary reverse')

report['status']='PASS' if not report['failures'] else 'FAIL'
out=args.report or root/'logs/ar5_operator/target_manager_acceptance.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'status':report['status'],'failures':report['failures'],'report':str(out)},ensure_ascii=False))
if report['failures']:raise SystemExit(1)
