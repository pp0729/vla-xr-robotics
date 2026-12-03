import argparse
from collections import Counter
import json
from pathlib import Path
import time

import mujoco
import numpy as np

import numpy as np

from ar5_operator.controller import DualOperator
from ar5_operator.frames import pose_error
from ar5_operator.model import V2Scene

parser=argparse.ArgumentParser()
parser.add_argument('record',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--root',type=Path,default=(Path(__file__).resolve().parents[2]
    if len(Path(__file__).resolve().parents)>2 else Path.cwd()))
parser.add_argument('--config',type=Path)
args=parser.parse_args()
root=args.root.resolve()
config=json.loads((args.config or root/'configs/ar5_operator.json').read_text())
scene=V2Scene(root,config,root/'third_party/rokae_ar5_v2/derived/operator_scene_shoulder/scene.xml')
operator=DualOperator(scene)
table=scene.model.geom('temporary_table_top').id
right_link5=next(g for g in range(scene.model.ngeom) if
    scene.model.body(int(scene.model.geom_bodyid[g])).name==config['right_robot_name']+'_link5'
    and scene.model.geom_contype[g])
counts={s:Counter() for s in ('left','right')}
window=[]
first=None
last=None
transitions=[]
grip_prior={s:False for s in ('left','right')}
stamp_prior=None
stamp_updates=0
stamp_repeats=0
contact_cycles=0
fault_cycles=0
control_ms=[]
initial_flange={s:scene.flange(s) for s in ('left','right')}
max_actual_travel={s:0.0 for s in ('left','right')}
contact_events=[]
fault_events=[]
reset_events=[]
previous_fault=None
min_recorded_link5_clearance=None
for line in args.record.open():
    row=json.loads(line)
    if row.get('type')=='reset':
        reset_events.append({'monotonic_ns':row.get('monotonic_ns'),
                             'elapsed_s':(int(row.get('monotonic_ns') or first)-first)*1e-9 if first else None})
        operator.reset()
        previous_fault=None
        continue
    if row.get('type')!='cycle':continue
    now=int(row['monotonic_ns'])
    if first is None:first=now
    last=now
    stamp=row['sample'].get('timestamp_ns')
    if isinstance(stamp,int) and stamp>0:
        if stamp_prior is None or stamp>stamp_prior:stamp_updates+=1
        elif stamp==stamp_prior:stamp_repeats+=1
        stamp_prior=stamp
    for side in ('left','right'):
        gripped=bool((row['sample'].get(side) or {}).get('grip',0) and
                     row['sample'][side]['grip']>config['grip_threshold'])
        if gripped!=grip_prior[side]:
            transitions.append({'elapsed_s':(now-first)*1e-9,'side':side,
                                'gripped':gripped,'sdk_timestamp_ns':stamp})
            grip_prior[side]=gripped
    started=time.perf_counter()
    info=operator.cycle(row['sample'],now)
    control_ms.append((time.perf_counter()-started)*1000)
    contact_cycles+=bool(info['actual_contact'])
    fault_cycles+=operator.fault is not None
    if info['actual_contact']:
        contact_events.append({'elapsed_s':(now-first)*1e-9,
                               'monotonic_ns':now,'contacts':info['actual_contact'],
                               'snapshot':operator.fault_snapshot,
                               'sample':row['sample'],
                               'limits':info['limits']})
    if operator.fault and operator.fault!=previous_fault:
        fault_events.append({'elapsed_s':(now-first)*1e-9,'reason':operator.fault,
                             'sample':row['sample'],'limits':info['limits'],
                             'snapshot':operator.fault_snapshot})
    previous_fault=operator.fault
    elapsed=(now-first)*1e-9
    if 133<=elapsed<=137:
        distance=float(mujoco.mj_geomDistance(scene.model,scene.data,table,right_link5,1.0,np.zeros(6)))
        min_recorded_link5_clearance=(distance if min_recorded_link5_clearance is None
                                      else min(min_recorded_link5_clearance,distance))
    for side in ('left','right'):
        counts[side][operator.arm[side].limit_reason or 'none']+=1
        max_actual_travel[side]=max(max_actual_travel[side],
            pose_error(initial_flange[side],scene.flange(side))[0])
    if 56<=elapsed<=67 and len(window)<10000:
        item={'elapsed_s':round(elapsed,3),'grips':{s:row['sample'][s]['grip'] for s in ('left','right')},
              'modes':info['modes'],'limits':info['limits'],'offsets':info['reference_offsets']}
        for side in ('left','right'):
            arm=operator.arm[side]
            raw=arm.raw_requested_pose
            accepted=arm.constrained_pose
            item[side]={'raw_vs_accepted':pose_error(raw,accepted) if raw is not None and accepted is not None else None,
                        'request_vs_accepted':pose_error(arm.requested_pose,accepted) if arm.requested_pose is not None and accepted is not None else None,
                        'raw_from_anchor':pose_error(arm.anchor_flange,raw) if raw is not None and arm.anchor_flange is not None else None,
                        'accepted_from_anchor':pose_error(arm.anchor_flange,accepted) if accepted is not None and arm.anchor_flange is not None else None,
                        'request_ik':arm.request_ik_info}
            item[side]['accepted_goal_q_rad']=arm.goal_q.tolist() if arm.goal_q is not None else None
        window.append(item)
summary={'record':str(args.record),'duration_s':(last-first)*1e-9,'counts':{s:dict(v) for s,v in counts.items()},
         'window':window,'fault':operator.fault,'sim_s':scene.data.time,
         'grip_transitions':transitions,'sdk_stamp_updates':stamp_updates,
         'sdk_stamp_repeats':stamp_repeats,'physical_contact_cycles':contact_cycles,
         'fault_cycles':fault_cycles,'max_actual_flange_travel_m':max_actual_travel,
         'control_p99_ms':float(np.percentile(control_ms,99)),
         'control_max_ms':max(control_ms),
         'control_cycles_over_10ms':sum(value>10 for value in control_ms),
         'right_link5_table_min_clearance_133_137_s_m':min_recorded_link5_clearance,
         'contact_events':contact_events,'fault_events':fault_events,
         'reset_events':reset_events}
args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'record':args.record.name,'duration_s':summary['duration_s'],'limit_counts':{
                  s:{k:v for k,v in values.items() if k not in ('none',) and not k.startswith('SDK timestamp')}
                  for s,values in summary['counts'].items()},
                  'window_rows':len(window),'fault':summary['fault'],'output':str(args.output)},ensure_ascii=False))
