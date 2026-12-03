#!/usr/bin/env python3
"""Bounded formal-B tray geometry, placement and free-body settling acceptance.

No SDK, inference request or GUI. Four 4-second trials; bottle pose is assigned
once before each trial, then only MuJoCo integrates it. Existing arm controller
holds the reset pose. Test outputs are independent of human demonstrations.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT/'third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b'
CONFIG = ROOT/'configs/ar5_pick_camera_b.json'
CAMERAS = ('cam_left_wrist', 'cam_right_wrist', 'cam_high')


def require(value, message):
    if not value:
        raise AssertionError(message)


def without_plate(root):
    root = copy.deepcopy(root)
    for body in root.iter('body'):
        if body.get('name') == 'receiving_plate':
            for child in list(body):
                body.remove(child)
    for asset in list(root.find('asset')):
        if asset.get('name', '').startswith('rc_plate_'):
            root.find('asset').remove(asset)
    def canonical(element):
        return (element.tag, sorted(element.attrib.items()), (element.text or '').strip(),
                [canonical(c) for c in element])
    return canonical(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT/'scripts/simulation'))
    from ar5_operator.pick_model import PickScene
    from ar5_operator.controller import DualOperator, PolicyReferenceCommand
    from ar5_operator.bottle_placement import BottlePlacement
    from ar5_operator.mapping import load_baseline, load_active
    from ar5_operator.target_replay import TaskEvidence, _bottom_clearance
    cfg = json.loads(CONFIG.read_text())
    current = ET.parse(MODEL/'scene.xml').getroot()
    with tarfile.open(args.backup) as archive:
        old_xml = ET.fromstring(archive.extractfile(str((MODEL/'scene.xml').relative_to(ROOT))).read())
        old_cfg = json.load(archive.extractfile(str(CONFIG.relative_to(ROOT))))
        old_mapping = json.load(archive.extractfile('logs/ar5_operator/active_mapping_camera_b.json'))
    require(without_plate(current) == without_plate(old_xml), 'Non-plate MJCF changed')
    require({k:v for k,v in cfg.items() if k != 'plate'} ==
            {k:v for k,v in old_cfg.items() if k != 'plate'}, 'Non-plate config changed')
    active = json.loads((ROOT/'logs/ar5_operator/active_mapping_camera_b.json').read_text())
    for doc in (old_mapping, active):
        for key in ('scene_sha256', 'scene_config_sha256'):
            doc['mapping'].pop(key)
    require(active == old_mapping, 'Direction mapping changed beyond integrity hashes')
    scene = PickScene(ROOT, cfg, MODEL/'scene.xml')
    controller = DualOperator(scene)
    scene.bottle_placement = BottlePlacement(scene)
    mapping = load_baseline(ROOT/'configs/ar5_mapping_camera_b.json', scene)
    load_active(mapping, ROOT/'logs/ar5_operator/active_mapping_camera_b.json')
    m,d = scene.model,scene.data
    plate_ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == scene.plate_body_id]
    physical = [g for g in plate_ids if m.geom_contype[g] or m.geom_conaffinity[g]]
    require(len(physical) == 5 and len(plate_ids) == 10, 'Expected five plate boxes + visual twins')
    for g in physical:
        name=m.geom(g).name
        visual=m.geom(name.removesuffix('_collision')+'_visual').id
        require(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX, 'Non-box plate collision')
        for array in (m.geom_size,m.geom_pos,m.geom_quat):
            require(np.array_equal(array[g],array[visual]), 'Visual/collision geometry mismatch')
        require(np.allclose(m.geom_friction[g],old_cfg['plate']['friction']), 'Tray friction changed')
    require(not any(m.geom(g).name.startswith('plate_robocasa') for g in range(m.ngeom)), 'Old plate remains')
    require(all(m.site(n).rgba[3] == 0 for n in
        ('pick_approach','pick_tcp','pick_lift','plate_approach','plate_place_tcp')), 'Fixed waypoint visible')
    require(math.isclose(m.body('sealed_500ml_bottle').mass[0],.53), 'Bottle mass changed')
    floor_id=m.geom('plate_floor_collision').id
    report={'scene_sha256':scene.metadata['scene_sha256'],'config_sha256':scene.metadata['config_sha256'],
        'non_plate_mjcf_unchanged':True,'non_plate_config_unchanged':True,'calibration_unchanged':True,
        'tray':cfg['plate'],'physical_geoms':[m.geom(g).name for g in physical],
        'limits':{'trial_sim_s':4,'max_control_cycles_per_trial':400,
            'tail_window_s':1,'tilt_deg_max':1,'xy_drift_m_max':.001,
            'bottle_speed_m_s_max':.002,'support_fraction_min':.99},
        'cases':[], 'reset':[], 'route_stages':[]}
    option=mujoco.MjvOption();option.geomgroup[0]=0
    renderer=mujoco.Renderer(m,height=480,width=640)
    def pictures(label):
        views=[]
        for name in CAMERAS:
            renderer.update_scene(d,camera=name,scene_option=option)
            raw=Image.fromarray(renderer.render().copy())
            raw.save(args.output/(label+'_'+name+'.png'))
            annotated=Image.new('RGB',(640,510));annotated.paste(raw,(0,30))
            ImageDraw.Draw(annotated).text((10,8),label+' | '+name,fill='white')
            views.append(annotated)
        joined=Image.new('RGB',(1920,510))
        for i,im in enumerate(views):joined.paste(im,(640*i,0))
        joined.save(args.output/(label+'_three_views.png'))
    command=PolicyReferenceCommand(
        {s:scene.initial[7*i:7*i+7].copy() for i,s in enumerate(('left','right'))},
        {'left':-1.,'right':-1.},{'left':False,'right':False},
        {'left':'hold','right':'hold_disabled'},False)
    try:
        for label,bo,po in [('default',(0.,0.),(0.,0.)),('suggested',(-3.,-1.),(-3.,8.))]:
            candidate=scene.bottle_placement.validate(*bo,*po)
            scene.bottle_placement.commit(candidate);controller.reset()
            initial_contacts=scene.contact_details(d,'reset',True)
            require(not any(c['category']=='danger' for c in initial_contacts), 'Initial dangerous overlap')
            require(not any('plate_' in g for c in initial_contacts for g in c['geoms']), 'Initial bottle/tray overlap')
            report['reset'].append({'layout':label,'bottle_offset_cm':bo,'plate_offset_cm':po,
                'bottle_pose':d.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
                'plate_pose':scene.plate_pose().tolist(),'contacts':initial_contacts})
            pictures(label+'_reset')
            # Reuse the previously checked static arm route, not a new grasp strategy.
            previous=ROOT/'logs/ar5_workspace_checks/check_20261116T092633Z'/('suggested_route.json' if label=='suggested' else 'current_page_route.json')
            if label=='suggested' and previous.exists():
                for phase,row in json.loads(previous.read_text())['stage_results'].items():
                    scene.set_arm_on_data(d,np.asarray(row['q']))
                    finger=-1. if phase in ('over_approach','approach','release_open','retreat','retreat_up') else -.44
                    d.qpos[scene.gripper_qpos_ids['left']]=finger
                    d.qpos[scene.gripper_wide_qpos_ids['left']]=-finger
                    mujoco.mj_forward(m,d)
                    dangerous=[c for c in scene.contact_details(d,'static_route') if c['category']=='danger']
                    require(not dangerous,'New tray intersects existing suggested route: '+phase)
                    report['route_stages'].append({'phase':phase,'danger_contacts':dangerous})
                controller.reset()
            for name,local_xy in [('center',(0.,0.)),('near_edge',(0.040,0.))]:
                controller.reset()
                top=float(d.geom_xpos[floor_id,2]+m.geom_size[floor_id,2])
                # Once-only initial free-body placement, 10 mm above floor.
                pose=np.r_[scene.plate_pose()[:2]+local_xy,top+.080+.010,1.,0.,0.,0.]
                d.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7]=pose
                mujoco.mj_forward(m,d)
                require(not [c for c in scene.contact_details(d,'drop_initial') if c['category']=='danger'], 'Drop starts intersecting arm')
                rows=[]; tail=[]; times=[];case=label+'_'+name
                with (args.output/(case+'.jsonl')).open('x') as log:
                    for k in range(400):
                        started=time.monotonic()
                        info=controller.cycle(command,(k+1)*10_000_000)
                        times.append(time.monotonic()-started)
                        contacts=scene.last_contacts
                        require(controller.fault is None,'Numerical fault during drop')
                        body=d.body('sealed_500ml_bottle');R=body.xmat.reshape(3,3)
                        tilt=math.degrees(math.acos(float(np.clip(R[2,2],-1,1))))
                        bvel=d.qvel[m.jnt_dofadr[m.joint('bottle_free').id]:][:6]
                        pc=[c for c in contacts if 'bottle_body' in c['geoms'] and any(g.startswith('plate_') for g in c['geoms'])]
                        row={'sim_s':float(d.time),'bottle_pose':d.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
                            'tilt_deg':tilt,'bottom_above_floor_m':_bottom_clearance(scene,d)+cfg['temporary_table_top_z_m']-top,
                            'floor_support':any('plate_floor_collision' in c['geoms'] and c['normal_force_N']>0 for c in pc),
                            'edge_contact':any(c['category']=='bottle_plate_edge' for c in pc),
                            'contacts':pc,'danger':[c for c in contacts if c['category']=='danger'],
                            'bottle_speed_m_s':float(np.linalg.norm(bvel[:3])),'controller_s':times[-1]}
                        log.write(json.dumps(row,allow_nan=False)+'\n')
                        if k>=300:tail.append(row)
                        require(not row['danger'],'Dangerous contact during drop')
                support=sum(r['floor_support'] for r in tail)/len(tail)
                max_tilt=max(r['tilt_deg'] for r in tail)
                max_drift=max(np.linalg.norm(np.asarray(r['bottle_pose'][:2])-pose[:2]) for r in tail)
                max_speed=max(r['bottle_speed_m_s'] for r in tail)
                force=[sum(c['normal_force_N'] for c in r['contacts'] if 'plate_floor_collision' in c['geoms']) for r in tail]
                footprint_margin=np.asarray(cfg['plate']['inner_size_xy_m'])/2-np.abs(local_xy)-cfg['bottle']['radius_m']
                passed=support>=.99 and max_tilt<=1 and max_drift<=.001 and max_speed<=.002 and min(footprint_margin)>0
                report['cases'].append({'case':case,'sim_duration_s':float(d.time),'plate_support_z_m':top,
                    'initial_pose':pose.tolist(),'final_pose':tail[-1]['bottle_pose'],
                    'tail_floor_support_fraction':support,'tail_max_tilt_deg':max_tilt,
                    'tail_max_xy_drift_m':float(max_drift),'tail_max_speed_m_s':max_speed,
                    'tail_floor_normal_force_range_N':[min(force),max(force)],
                    'tail_bottom_above_floor_range_m':[min(r['bottom_above_floor_m'] for r in tail),max(r['bottom_above_floor_m'] for r in tail)],
                    'footprint_margin_xy_m':footprint_margin.tolist(),'edge_contact_tail_cycles':sum(r['edge_contact'] for r in tail),
                    'control_mean_ms':float(np.mean(times)*1000),'control_max_ms':max(times)*1000,'pass':bool(passed)})
                pictures(case+'_settled')
                require(passed,'Tray settling criteria failed: '+case)
        # Scoring regression: a rim-only contact must not claim plate placement/release.
        evidence=TaskEvidence(scene);evidence.first_lift_s=0.;evidence.first_bilateral_s=0.;evidence.grasp_side='left'
        edge={'geoms':['bottle_body','plate_edge_x_plus_collision'],'category':'bottle_plate_edge'}
        evidence.add(1.,scene.plate_pose()[:2],.06,[edge],{'left':-1.,'right':-1.})
        require(evidence.first_plate_support_s is None and evidence.first_release_s is None and not evidence.support_tail[-1], 'Rim-only false support')
        require(evidence.current_lifted_run_cycles==0,'Rim contact falsely treated as free lift')
        floor={'geoms':['bottle_body','plate_floor_collision'],'category':'bottle_support'}
        evidence.add(1.01,scene.plate_pose()[:2],.008,[floor],{'left':-1.,'right':-1.})
        require(evidence.first_plate_support_s==1.01 and evidence.first_release_s==1.01,'Floor support not recognized')
        report['edge_only_not_placement']=True
        report['floor_support_recognized']=True
        report['all_pass']=True
        print(json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
    finally:
        renderer.close()
        (args.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
