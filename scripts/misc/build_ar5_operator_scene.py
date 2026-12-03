"""Add a temporary physical table and visual targets to the vetted dual V2 model.

The source XML and both vendor arms remain untouched. Output is regenerated in
an ignored directory and is explicitly not an installation or calibration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE_REL = Path('third_party/rokae_ar5_v2/derived/dual_shoulder')
DEST_REL = Path('third_party/rokae_ar5_v2/derived/operator_scene_shoulder')
ARCHIVE_SHA = 'dd809bbe7309c498481627f04a25f143dd5483a974aef0650ee48852bc288dc7'


def fmt(values):
    return ' '.join(f'{float(value):.17g}' for value in values)


def build(root, output, source=None, operator_config=None):
    source = source or root/SOURCE_REL
    operator_config = operator_config or root/'configs/ar5_operator.json'
    control = json.loads(operator_config.read_text())
    manifest = json.loads((root/'third_party/rokae_ar5_v2/source_manifest.json').read_text())
    if manifest['archive_sha256'] != ARCHIVE_SHA:
        raise ValueError('Vendor V2 archive identity changed')
    for side, code in (('left','L'),('right','R')):
        name = f'AR5-5_08{code}-W4C4A6-ZY2'
        path = root/'third_party/rokae_ar5_v2/raw'/f'{name}_description/urdf/{name}.urdf'
        expected = next(item['sha256'] for item in manifest['files'] if item['path'].endswith(f'/urdf/{name}.urdf'))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(side+' vendor URDF differs from archive manifest')
    mapping = json.loads((source/'layout_and_mapping.json').read_text())
    if (not mapping['layout_is_temporary'] or mapping['nq'] != 14 or mapping['nu'] != 14
            or mapping.get('world_axes') != {'front':'+X','left':'+Y','up':'+Z'}
            or any(mapping['arms'][side]['base_yaw_rad'] != 0 for side in ('left','right'))
            or mapping['arms']['left']['base_xyz_m'][1] <= 0
            or mapping['arms']['right']['base_xyz_m'][1] >= 0
            or [entry['side'] for entry in mapping['joint_order']] != ['left']*7+['right']*7):
        raise ValueError('Existing derived dual model mapping is unexpected')
    root_xml = ET.parse(source/'dual.xml').getroot()
    for asset in root_xml.findall('asset/mesh'):
        old = (source/asset.get('file')).resolve()
        if not old.is_file():
            raise FileNotFoundError(old)
        asset.set('file', os.path.relpath(old, output))
    world = root_xml.find('worldbody')
    table = {'top_z_m': 0.46, 'half_size_xy_m': [0.23,0.34],
             'center_x_m':0.46,
             'notice': 'TEMPORARY visual/physical simulation table, not a real installation'}
    ET.SubElement(world, 'geom', name='temporary_table_top', type='box',
                  pos=fmt([.46,0,.44]), size=fmt([.23,.34,.02]),
                  rgba=fmt([.38,.31,.23,1]), contype='1', conaffinity='1', group='1')
    for x in (.26,.66):
        for y in (-.30,.30):
            ET.SubElement(world, 'geom', name=f'temporary_table_leg_{"b" if x<.46 else "f"}_{"r" if y<0 else "l"}',
                          type='box', pos=fmt([x,y,.21]), size=fmt([.015,.015,.21]),
                          rgba=fmt([.28,.28,.28,1]), contype='1', conaffinity='1', group='1')
    model = mujoco.MjModel.from_xml_path(str(source/'dual.xml'))
    data = mujoco.MjData(model)
    initial = np.array(mapping['initial_joint_positions_rad']['left']+
                       mapping['initial_joint_positions_rad']['right'], dtype=float)
    if not np.allclose(initial,control['initial_joint_positions_rad']):
        raise ValueError('Operator config and derived dual model initial posture differ')
    data.qpos[:] = initial
    data.ctrl[:] = initial
    mujoco.mj_forward(model,data)
    if data.ncon:
        raise ValueError('Vetted initial pose unexpectedly contacts before adding the table')
    marker_targets = {'left': [[.32,.13,.60],[.45,.20,.61],[.41,.14,.59]],
                      'right': [[.32,-.13,.60],[.45,-.20,.61],[.41,-.14,.59]]}
    markers = {}
    for side, code in (('left','L'),('right','R')):
        flange = f'AR5-5_08{code}-W4C4A6-ZY2_flan_link'
        pose = data.body(flange)
        center = pose.xpos.copy()
        orientation_wxyz = pose.xquat.copy().tolist()
        markers[side] = []
        for index, coordinates in enumerate(marker_targets[side],1):
            target = np.asarray(coordinates)
            offset = target-center
            if (target[2]-table['top_z_m'] < .06 or
                    np.linalg.norm(offset) > control['workspace_radius_m']-.002 or
                    np.linalg.norm(offset) < .09):
                raise ValueError('Marker outside useful above-table workspace')
            name = f'{side}_table_target_{index}'
            ET.SubElement(world, 'site', name=name, type='sphere',
                          pos=fmt(target), size='.012',
                          rgba=('0.9 0.25 0.8 1' if side=='left' else '1 0.82 0.15 1'))
            markers[side].append({'name':name,'position_world_m':target.tolist(),
                                  'flange_quaternion_wxyz':orientation_wxyz,
                                  'offset_from_initial_flange_m':offset.tolist()})
        flange_body = next(body for body in root_xml.findall('.//body') if body.get('name')==flange)
        for axis, color, pos, size in (
                ('x','1 0.1 0.1 1',[.03,0,0],[.03,.002,.002]),
                ('y','0.1 1 0.1 1',[0,.03,0],[.002,.03,.002]),
                ('z','0.1 0.3 1 1',[0,0,.03],[.002,.002,.03])):
            ET.SubElement(flange_body,'site',name=f'{side}_flange_axis_{axis}',
                          type='box',pos=fmt(pos),size=fmt(size),rgba=color)
    output.mkdir(parents=True, exist_ok=False)
    xml_path = output/'scene.xml'
    ET.ElementTree(root_xml).write(xml_path,encoding='utf-8',xml_declaration=True)
    scene = mujoco.MjModel.from_xml_path(str(xml_path))
    state = mujoco.MjData(scene)
    state.qpos[:] = initial
    state.ctrl[:] = initial
    mujoco.mj_forward(scene,state)
    if state.ncon or scene.nq != 14 or scene.nu != 14 or scene.nmesh != 16:
        raise ValueError('Temporary table intersects the initial robot or model topology changed')
    metadata = {'temporary_layout':True,'source_archive_sha256':ARCHIVE_SHA,
                'world_axes':mapping['world_axes'],'mounts':mapping['arms'],
                'source_dual_xml_sha256':hashlib.sha256((source/'dual.xml').read_bytes()).hexdigest(),
                'source_dual_urdf_sha256':hashlib.sha256((source/'dual.urdf').read_bytes()).hexdigest(),
                'table':table,'markers':markers,'initial_qpos_rad':initial.tolist(),
                'initial_contacts':state.ncon,'scene_xml_sha256':hashlib.sha256(xml_path.read_bytes()).hexdigest()}
    (output/'scene_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--operator-config',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    output=(args.output or root/DEST_REL).resolve()
    metadata=build(root,output,args.source,args.operator_config)
    print(json.dumps({'scene':str(output/'scene.xml'),'initial_contacts':metadata['initial_contacts'],
                      'markers':metadata['markers']},ensure_ascii=False))


if __name__=='__main__':
    main()
