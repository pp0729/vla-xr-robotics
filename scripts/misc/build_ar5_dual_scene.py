"""Generate a temporary-layout dual AR5 URDF and MuJoCo scene from the two vendor arms."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def fmt(values):
    return ' '.join(format(float(value), '.17g') for value in values)


def build(project_root: Path, output: Path, config: dict):
    output.mkdir(parents=True, exist_ok=False)
    source_root = project_root/'third_party/rokae_ar5_v2/derived'
    urdf_root = ET.Element('robot', name='rokae_ar5_v2_dual_temporary_layout')
    ET.SubElement(urdf_root, 'link', name='world')
    mj_root = ET.Element('mujoco', model='rokae_ar5_v2_dual_temporary_layout')
    ET.SubElement(mj_root, 'compiler', angle='radian', inertiafromgeom='false', autolimits='true')
    ET.SubElement(mj_root, 'option', timestep=fmt([config['physics_timestep_s']]), integrator='implicitfast')
    mj_assets = ET.SubElement(mj_root, 'asset')
    mj_world = ET.SubElement(mj_root, 'worldbody')
    contact = ET.SubElement(mj_root, 'contact')
    actuators = ET.SubElement(mj_root, 'actuator')
    joints = []
    all_meshes = set()
    for side in ('left', 'right'):
        arm = config['arms'][side]
        source = source_root/side
        single_urdf = ET.parse(source/'model.urdf').getroot()
        single_mj = ET.parse(source/'model.xml').getroot()
        prefix = single_urdf.get('name')
        assert prefix == arm['robot_name']
        # A single world link owns both fixed mount joints; no floating roots.
        for link in single_urdf.findall('link'):
            if link.get('name') != 'world':
                urdf_root.append(copy.deepcopy(link))
        for joint in single_urdf.findall('joint'):
            copied = copy.deepcopy(joint)
            if copied.find('parent').get('link') == 'world':
                copied.set('name', side+'_world_mount_fixed')
                origin = copied.find('origin')
                if origin is None:
                    origin = ET.SubElement(copied, 'origin')
                origin.set('xyz', fmt(arm['base_xyz_m']))
                origin.set('rpy', fmt([0, 0, arm['base_yaw_rad']]))
            urdf_root.append(copied)
        for mesh in urdf_root.findall('.//mesh'):
            uri = mesh.get('filename')
            if uri and uri.startswith('meshes/'):
                path = source/uri
                if not path.is_file():
                    raise FileNotFoundError(path)
                mesh.set('filename', os.path.relpath(path, output))
        for mesh in single_mj.findall('asset/mesh'):
            asset = copy.deepcopy(mesh)
            name = asset.get('name')
            if name in all_meshes:
                raise ValueError('Duplicate mesh name: '+name)
            all_meshes.add(name)
            path = source/asset.get('file')
            if not path.is_file():
                raise FileNotFoundError(path)
            asset.set('file', os.path.relpath(path, output))
            mj_assets.append(asset)
        bases = single_mj.findall('worldbody/body')
        assert len(bases) == 1 and bases[0].get('name') == prefix+'_base'
        body = copy.deepcopy(bases[0])
        body.set('pos', fmt(arm['base_xyz_m']))
        body.set('euler', fmt([0, 0, arm['base_yaw_rad']]))
        mj_world.append(body)
        # The vendor's detailed collision meshes overlap at these assembled
        # body pairs even in neutral and modestly bent poses. This narrow
        # exclusion does not disable other self or cross-arm contacts.
        ET.SubElement(contact, 'exclude', name=side+'_base_link1_assembly',
                      body1=prefix+'_base', body2=prefix+'_link1')
        ET.SubElement(contact, 'exclude', name=side+'_link5_link7_assembly',
                      body1=prefix+'_link5', body2=prefix+'_link7')
        source_joints = [j for j in single_urdf.findall('joint') if j.get('type') == 'revolute']
        assert len(source_joints) == 7
        for joint in source_joints:
            name = joint.get('name')
            bounds = [float(joint.find('limit').get(k)) for k in ('lower', 'upper')]
            effort = float(joint.find('limit').get('effort'))
            velocity = float(joint.find('limit').get('velocity'))
            joints.append({'name': name, 'side': side, 'bounds_rad': bounds,
                           'effort_nm': effort, 'velocity_rad_s': velocity})
            ET.SubElement(actuators, 'position', name=name+'_position', joint=name,
                          kp=fmt([config['sim_kp']]), kv=fmt([config['sim_kv']]),
                          ctrllimited='true', ctrlrange=fmt(bounds),
                          forcelimited='true', forcerange=fmt([-effort, effort]))
    assert len(joints) == 14
    assert len({x.get('name') for x in urdf_root.findall('link')}) == 19
    assert len({x.get('name') for x in urdf_root.findall('joint')}) == 18
    assert len(all_meshes) == 16
    ET.SubElement(urdf_root, 'mujoco')
    ET.SubElement(urdf_root[-1], 'compiler', strippath='false', discardvisual='false',
                  fusestatic='false', inertiafromgeom='false')
    ET.ElementTree(urdf_root).write(output/'dual.urdf', encoding='utf-8', xml_declaration=True)
    ET.ElementTree(mj_root).write(output/'dual.xml', encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(output/'dual.xml'))
    urdf_model = mujoco.MjModel.from_xml_path(str(output/'dual.urdf'))
    if model.njnt != urdf_model.njnt or model.nbody != urdf_model.nbody:
        raise ValueError('URDF/MJCF topology mismatch')
    summary = {'layout_is_temporary': True, 'source': [str(source_root/s) for s in ('left', 'right')],
               'arms': config['arms'], 'joint_order': joints, 'nq': model.nq,
               'world_axes': {'front':'+X','left':'+Y','up':'+Z'},
               'initial_joint_positions_rad': config['initial_joint_positions_rad'],
               'nbody': model.nbody, 'nmesh': model.nmesh, 'ngeom': model.ngeom,
               'nu': model.nu, 'physics_timestep_s': model.opt.timestep,
               'control_period_s': config['control_period_s'],
               'steps_per_control': config['control_period_s']/model.opt.timestep,
               'sim_kp': config['sim_kp'], 'sim_kv': config['sim_kv']}
    (output/'layout_and_mapping.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--config', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    config_path = args.config or args.project_root/'configs/rokae_ar5_shoulder.json'
    output = args.output or args.project_root/'third_party/rokae_ar5_v2/derived/dual_shoulder'
    summary = build(args.project_root.resolve(), output.resolve(), json.loads(config_path.read_text()))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('joint_order','source')}, indent=2))


if __name__ == '__main__':
    main()
