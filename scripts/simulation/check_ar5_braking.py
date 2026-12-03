"""Focused command-generation regression for the isolated controller draft.

This uses a deterministic fake forecast. It does not claim MuJoCo contact
stability or a real PICO replay; those require separate bounded physical tests.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from ar5_operator.controller import ArmState, DualOperator, GripperTakeover


class FakeScene:
    control_dt=.01

    def __init__(self, kind):
        self.kind=kind
        self.ctrl=np.zeros(14)
        self.q=np.zeros(14)
        self.qvel=np.zeros(14)
        self.data=SimpleNamespace(qpos=self.q,qvel=self.qvel,time=0.)
        self.steps=0
        self.grip={'left':-.1,'right':-.9}
        self.lower=np.full(14,-2.)
        self.upper=np.full(14,2.)
        self.bounds=np.column_stack([self.lower,self.upper])
        self.config={
            'sim_gravity_feedforward':True,
            'working_joint_velocity_rad_s':.8,
            'working_joint_acceleration_rad_s2':2.,
            'gripper_speed_rad_s':2.,
            'gripper_open_joint_rad':-.9,
            'gripper_closed_joint_rad':-.1,
        }

    def arm_ctrl(self):return self.ctrl.copy()
    def set_arm_ctrl(self,q):self.ctrl=np.asarray(q,float).copy()
    def arm_qpos(self):return self.q.copy()
    def arm_qvel(self):return self.qvel.copy()
    def arm_gravity_ctrl_offset(self):return np.full(14,.005)
    def gripper_ctrl(self,side):return self.grip[side]
    def set_gripper_ctrl(self,side,value):self.grip[side]=float(value)
    def step(self,**kwargs):
        self.steps+=1
        return None

    def check_motion(self,arm_ctrl):
        if self.kind=='base_clearance' and arm_ctrl[0]>.0075:
            return [dict(source='candidate_clearance',
                         geoms=['left_link7_collision','temporary_table_top'],
                         sides=['left'],probe='final_ctrl',distance_m=.005,
                         required_m=.01)]
        return []

    def predict_actuation(self,arm_ctrl,gripper_ctrl):
        if self.kind in ('base','base_clearance') and arm_ctrl[0]>.0079:
            return [dict(source='predicted_physics',
                         geoms=['bottle_cap','left_omni_base_collision'],
                         sides=['left'],time_ahead_s=.06,
                         distance_m=-.0001,normal_force_N=3.)]
        if self.kind=='fingers' and gripper_ctrl['left']>-.11:
            return [dict(source='predicted_physics',
                         geoms=['left_narrow_finger_pad_0','left_wide_finger_pad_0'],
                         sides=['left'],time_ahead_s=.06,
                         distance_m=-.001,normal_force_N=10.)]
        if self.kind=='unavoidable':
            return [dict(source='predicted_physics',
                         geoms=['bottle_cap','left_omni_base_collision'],
                         sides=['left'],time_ahead_s=.03,
                         distance_m=-.0002,normal_force_N=5.)]
        return []


def operator(kind):
    scene=FakeScene(kind)
    result=DualOperator.__new__(DualOperator)
    result.scene=scene
    result.config=scene.config
    result.arm={side:ArmState(goal_q=np.zeros(7)) for side in ('left','right')}
    result.has_gripper=True
    result.gripper_goal={'left':-.1,'right':-.9}
    result.gripper_takeover={side:GripperTakeover(mode='active',input_trigger=1.)
                             for side in ('left','right')}
    result.last_rate=np.zeros(14)
    result.last_rate[0]=.8
    result.last_gravity_offset=np.zeros(14)
    result.predicted_brake_targets={side:None for side in ('left','right')}
    result._fresh_goal_update={side:False for side in ('left','right')}
    result.last_finite_arm_qpos=np.zeros(14)
    result.last_finite_gripper_actual={'left':-.1,'right':-.9}
    return result


def run():
    proposed=np.zeros(14)
    proposed[0]=.008
    rate=np.zeros(14)
    rate[0]=.8
    results={}
    for kind in ('base','base_clearance','fingers','unavoidable'):
        controller=operator(kind)
        scene=controller.scene
        info={'new_sdk_sample':True}
        controller._apply_predicted_actuation(
            proposed,rate,{'left':-.1,'right':-.9},info)
        arm_step=float(scene.ctrl[0])
        finger_step=float(scene.grip['left']+.1)
        assert arm_step<=.008+1e-12, (kind,arm_step)
        assert abs(controller.last_rate[0]-.8)<=.02+1e-12, kind
        assert abs(finger_step)<=.02+1e-12, (kind,finger_step)
        assert controller.arm['left'].goal_q[0]==0, kind
        assert controller.gripper_takeover['left'].hazard_trigger is None or kind=='fingers'
        if kind=='base':
            assert info['actuation_brake_candidate_safe'] and scene.grip['left']==-.1
            assert info['actuation_brake_candidate']=='bounded_arm_brake_finger_hold'
        elif kind=='base_clearance':
            # The 80 ms contact forecast clears, but the arm brake violates
            # the configured 10 mm static clearance. It is never called safe.
            assert not info['actuation_brake_candidate_safe']
            assert info['reason']=='predicted_contact_pending'
            assert info['contact_pending']['event']['source']=='candidate_clearance'
            assert scene.grip['left']==-.1
        elif kind=='fingers':
            assert info['actuation_brake_candidate_safe'] and scene.grip['left']<-.1
            assert controller.gripper_takeover['left'].hazard_trigger is not None
        else:
            assert not info['actuation_brake_candidate_safe']
            assert info['reason']=='predicted_contact_pending'
            assert info['contact_pending']['risk_after_bounded_brake']
        results[kind]={'candidate':info['actuation_brake_candidate'],
                       'candidate_safe':info['actuation_brake_candidate_safe'],
                       'arm_ctrl_step_rad':arm_step,
                       'finger_ctrl_step_rad':finger_step,
                       'forecast_calls':info['predicted_candidate_count']}
    controller=operator('base')
    controller.scene.q[0]=.02
    before=controller.scene.arm_ctrl()
    fault=controller._fault_brake('actual_contact',('left',),
        [{'sides':['left'],'geoms':['bottle_cap','left_omni_base_collision']}])
    assert fault['continuous_brake']
    assert controller.scene.grip['left']==-.1  # no bottle/base auto-release
    assert np.max(np.abs(controller.scene.arm_ctrl()-before))<=.008+1e-12
    assert controller.arm['left'].goal_q[0]==0
    results['actual_contact_fault']={'arm_ctrl_step_rad':float(np.max(np.abs(
        controller.scene.arm_ctrl()-before))),
        'finger_ctrl_rad':controller.scene.grip['left']}
    controller=operator('base')
    controller.fault='actual dangerous contact bottle_cap / left_omni_base_collision; press R'
    controller.fault_kind='actual_contact'
    controller.fault_snapshot={'kind':'actual_contact','reason':controller.fault,
        'contacts':[{'geoms':['bottle_cap','left_omni_base_collision']} ]}
    controller.fault_stop_anchor=None
    controller.scene.data.qpos[0]=float('nan')
    info=controller.cycle(None,0)
    assert controller.scene.steps==0, 'nonfinite state must not integrate'
    assert controller.fault_kind=='numeric_actual'
    assert 'bottle_cap / left_omni_base_collision' in controller.fault
    assert info['fault_event']['subsequent_numeric_events'][0]['source']=='numeric_actual'
    results['contact_then_numeric']={'physics_steps':controller.scene.steps,
        'fault_kind':controller.fault_kind,
        'retained_contact_pair':controller.fault_snapshot['contacts'][0]['geoms']}
    return results


if __name__=='__main__':
    print(json.dumps({'kind':'isolated command-generation test, no MuJoCo',
                      'results':run()},indent=2))
