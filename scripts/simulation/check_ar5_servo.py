"""Command-governor and integrated-physics regression, distinct measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
from ar5_operator.controller import DualOperator
from ar5_operator.model import V2Scene

LIMITS={'command_step_overshoot_rad':1e-5,'command_final_error_rad':1e-4,
        'command_rate_rad_s':.8,'command_acceleration_rad_s2':2.0,
        'physical_final_error_rad':.01,'physical_contact_cycles':0}

def run_profile(goals,scene=None):
    dt=.01
    if scene is None:
        x=np.zeros(14); rate=np.zeros(14)
    else:
        scene.reset(); x=scene.data.ctrl.copy(); rate=np.zeros(14)
    peak=-1e9; maxrate=maxacc=0.; contacts=0; actual=[]; commands=[]
    for goal_value in goals:
        goal=x.copy(); goal[0]=(scene.initial[0] if scene is not None else 0.)+goal_value
        nxt,new_rate=DualOperator._advance_joint_targets(x,rate,goal,dt,.8,2.)
        maxacc=max(maxacc,float(np.max(np.abs(new_rate-rate)))/dt)
        maxrate=max(maxrate,float(np.max(np.abs(new_rate))))
        x,rate=nxt,new_rate
        commands.append(float(x[0]-(scene.initial[0] if scene is not None else 0.)))
        peak=max(peak,commands[-1])
        if scene is not None:
            scene.data.ctrl[:]=x
            contacts+=bool(scene.step())
            actual.append(float(scene.data.qpos[0]-scene.initial[0]))
    return {'command_peak_rad':peak,'command_final_rad':commands[-1],
            'max_command_speed_rad_s':maxrate,'max_command_acceleration_rad_s2':maxacc,
            'physical_peak_rad':max(actual) if actual else None,
            'physical_final_rad':actual[-1] if actual else None,
            'physical_contact_cycles':contacts,
            'command_at_reversal_rad':commands[len(goals)//2],
            'command_trace_rad':commands,'actual_trace_rad':actual}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--scene',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--report',type=Path,default=Path('/tmp/ar5_servo_regression.json'))
    a=p.parse_args(); root=a.root
    cfg=json.loads((a.config or root/'configs/ar5_operator.json').read_text())
    scene=V2Scene(root,cfg,a.scene or root/'third_party/rokae_ar5_v2/derived/operator_scene_shoulder/scene.xml')
    profiles={
      'step_0.05':[.05]*300,
      'step_0.10':[.10]*300,
      'slow_moving':[min(.08,k*.0002) for k in range(400)]+[.08]*100,
      'rapid_out_reverse':[min(.10,k*.002) for k in range(50)]+[max(0.,.10-(k-50)*.002) for k in range(50,100)]+[0.]*200,
      'release_regrip':[.08]*150+[0.]*150+[.05]*150,
    }
    report={'limits_predeclared':LIMITS,'results':{},'failures':[]}
    for name,goals in profiles.items():
        command=run_profile(goals)
        physical=run_profile(goals,scene)
        report['results'][name]={
          'command':{k:v for k,v in command.items() if not k.endswith('_trace_rad')},
          'physical':{k:v for k,v in physical.items() if not k.endswith('_trace_rad')}}
        if command['max_command_speed_rad_s']>LIMITS['command_rate_rad_s']+1e-9 or command['max_command_acceleration_rad_s2']>LIMITS['command_acceleration_rad_s2']+1e-9:
            report['failures'].append(name+' command speed/acceleration')
        if physical['physical_contact_cycles']:
            report['failures'].append(name+' physical contact')
        if abs(physical['physical_final_rad']-goals[-1])>LIMITS['physical_final_error_rad']:
            report['failures'].append(name+' physical tracking')
        if name.startswith('step_'):
            target=goals[-1]
            if command['command_peak_rad']>target+LIMITS['command_step_overshoot_rad'] or abs(command['command_final_rad']-target)>LIMITS['command_final_error_rad']:
                report['failures'].append(name+' command overshoot/final')
        if name=='rapid_out_reverse':
            trace=command['command_trace_rad']
            if not any(trace[k+1]<trace[k] for k in range(50,75)) or abs(trace[-1])>LIMITS['command_final_error_rad']:
                report['failures'].append(name+' did not reverse/stop')
    report['status']='PASS' if not report['failures'] else 'FAIL'
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'failures':report['failures'],'report':str(a.report)}))
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
