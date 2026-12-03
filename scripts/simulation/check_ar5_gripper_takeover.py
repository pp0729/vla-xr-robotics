"""Synthetic SDK-shaped trigger takeover through controller and MuJoCo.

The test uses the production DualOperator.cycle path and real physical steps.
It is not a PICO recording. No free body is attached or moved by the test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco

from check_ar5_pick import Drive,make_default
from ar5_operator.pick_model import PickScene


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--scene',type=Path,help='isolated candidate scene for pre-install validation')
    args=parser.parse_args()
    if args.scene:
        root=Path(__file__).resolve().parents[2]
        config=json.loads((root/'configs/ar5_pick.json').read_text())
        d=Drive(PickScene(root,config,args.scene))
    else:
        d=make_default()
    scene=d.scene
    open_q=float(scene.config['gripper_open_joint_rad'])
    close_q=float(scene.config['gripper_closed_joint_rad'])
    span=close_q-open_q
    limit=float(scene.config['gripper_speed_rad_s'])*scene.control_dt
    cases=[]
    max_step=0.0
    for side in ('left','right'):
        for held in (open_q,(open_q+close_q)/2,close_q):
            for first_trigger in (0.,.5,1.):
                d.operator.reset(require_release=False)
                scene.data.qpos[scene.gripper_qpos_ids[side]]=held
                scene.data.qpos[scene.gripper_wide_qpos_ids[side]]=-held
                scene.set_gripper_ctrl(side,held)
                d.operator.gripper_goal[side]=held
                mujoco.mj_forward(scene.model,scene.data)
                d.grip={'left':0.,'right':0.}
                d.trigger={'left':0.,'right':0.}
                d.grip[side]=1.
                d.trigger[side]=first_trigger
                old_ctrl=scene.gripper_ctrl(side)
                d.tick()
                takeover=d.operator.gripper_takeover_info(side)
                initial_goal=d.operator.gripper_goal[side]
                initial_ctrl=scene.gripper_ctrl(side)
                assert abs(initial_goal-held)<1e-12
                assert abs(initial_ctrl-old_ctrl)<=limit+1e-10
                match=(held-open_q)/span
                d.trigger[side]=match
                d.tick()
                assert d.operator.gripper_takeover_info(side)['state']=='active'
                assert abs(d.operator.gripper_goal[side]-held)<1e-12
                # Every case must reach both absolute endpoints after match.
                endpoint=[]
                for trigger,target in ((1.,close_q),(0.,open_q)):
                    d.trigger[side]=trigger
                    previous=scene.gripper_ctrl(side)
                    d.tick()
                    assert abs(d.operator.gripper_goal[side]-target)<1e-12
                    step=abs(scene.gripper_ctrl(side)-previous)
                    max_step=max(max_step,step)
                    assert step<=limit+1e-10
                    for _ in range(95):
                        previous=scene.gripper_ctrl(side)
                        d.tick()
                        step=abs(scene.gripper_ctrl(side)-previous)
                        max_step=max(max_step,step)
                        assert step<=limit+1e-10
                    endpoint.append({'trigger':trigger,'goal_rad':d.operator.gripper_goal[side],
                                     'ctrl_rad':scene.gripper_ctrl(side),
                                     'actual_rad':scene.gripper_actual(side)})
                    assert abs(scene.gripper_ctrl(side)-target)<1e-9
                cases.append({'side':side,'held_before_regrip_rad':held,
                              'first_trigger':first_trigger,
                              'first_takeover':takeover,
                              'match_trigger':match,'endpoint':endpoint,
                              'fault':d.operator.fault,'pass':d.operator.fault is None})
    # Release keeps the closed goal; regrip at released trigger waits in the
    # displayed direction until the input matches the held target.
    d.operator.reset(require_release=False)
    d.grip={'left':0.,'right':0.}
    d.trigger={'left':0.,'right':0.}
    d.grip['left']=1.; d.tick()
    d.trigger['left']=1.; d.tick(); d.hold(.6)
    held_goal=d.operator.gripper_goal['left']
    d.grip['left']=0.; d.tick()
    released_goal=d.operator.gripper_goal['left']
    d.trigger['left']=0.; d.grip['left']=1.; d.tick()
    waiting=d.operator.gripper_takeover_info('left')
    assert waiting['state']=='waiting_match' and waiting['match_direction']=='press'
    assert abs(held_goal-released_goal)<1e-12
    assert abs(d.operator.gripper_goal['left']-released_goal)<1e-12
    d.trigger['left']=1.; d.tick()
    matched=d.operator.gripper_takeover_info('left')
    assert matched['state']=='active'
    d.trigger['left']=0.; d.tick(); d.hold(.6)
    assert abs(d.operator.gripper_goal['left']-open_q)<1e-12
    # Stall requires an explicit release/regrip, and R restores all targets.
    stalled_stamp=d.operator.last_stamp
    for _ in range(27):
        d.stamp=stalled_stamp
        d.tick()
    stalled=d.operator.arm['left'].mode
    assert stalled=='regrip_required'
    d.stamp+=10_000_000
    d.tick()
    assert d.operator.arm['left'].mode=='regrip_required'
    d.grip['left']=0.; d.tick()
    d.operator.reset(require_release=True)
    reset_arm=float(max(abs(scene.arm_qpos()-scene.initial)))
    reset_ctrl=float(max(abs(scene.arm_ctrl()-scene.initial)))
    reset_grip=scene.gripper_ctrl('left')
    assert reset_arm<1e-12 and reset_ctrl<1e-12 and abs(reset_grip-open_q)<1e-12
    result={'kind':'synthetic SDK-shaped full controller plus MuJoCo physics',
            'grid_cases':len(cases),'cases':cases,'max_ctrl_step_rad':max_step,
            'ctrl_limit_rad_per_cycle':limit,
            'release_regrip':{'held_goal_rad':held_goal,'released_goal_rad':released_goal,
                              'waiting':waiting,'matched':matched},
            'stall_mode':stalled,
            'reset':{'arm_qpos_error_rad':reset_arm,'arm_ctrl_error_rad':reset_ctrl,
                     'left_gripper_ctrl_rad':reset_grip},
            'cycles':len(d.timing),'pass':all(c['pass'] for c in cases)}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:result[k] for k in ('kind','grid_cases','max_ctrl_step_rad',
                                         'ctrl_limit_rad_per_cycle','stall_mode','cycles','pass')}))
    if not result['pass']:raise SystemExit(1)


if __name__=='__main__':main()
