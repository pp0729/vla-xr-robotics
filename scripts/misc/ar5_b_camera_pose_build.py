"""B-only camera extrinsics and tested reset pose, with unchanged task physics."""
import copy
import math

from ar5_camera_rig_build import (
    _one_body, _fmt, _look_axes, _mount_position,
    GEMINI_BOTTOM_TO_COLOR, D405_BOTTOM_TO_COLOR,
)


def apply_b_camera_pose(xml_root, config, metadata, recipe):
    """Apply a measured-in-simulation recipe; no model-control or geometry edits."""
    if recipe['schema'] != 1:
        raise ValueError('Unknown B camera/reset recipe')
    q=recipe['initial_joint_positions_rad']
    if len(q)!=14 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError('Expected fourteen finite reset joint angles')
    rigs=metadata['camera_rigs']
    for side in ('left','right','high'):
        spec=recipe['cameras'][side]
        eye=spec['lens_xyz_m'];target=spec['look_at_xyz_m'];up=spec['up_hint']
        offset=D405_BOTTOM_TO_COLOR if side=='high' else GEMINI_BOTTOM_TO_COLOR
        bodyname='d405_high_bottom_screw' if side=='high' else side+'_gemini305_bottom_screw'
        body=_one_body(xml_root,bodyname)
        basis=_look_axes(eye,target,up);bottom=_mount_position(eye,basis,offset)
        for orientation in ('quat','euler','axisangle','zaxis'):body.attrib.pop(orientation,None)
        body.set('pos',_fmt(bottom));body.set('xyaxes',_fmt((*basis[0],*basis[1])))
        camera_name='cam_high' if side=='high' else 'cam_'+side+'_wrist'
        camera=next(c for c in body.iter('camera') if c.get('name')==camera_name)
        camera.set('fovy',str(spec['nominal_fovy_deg']))
        if side=='high':
            info=rigs['d405']
            info['temporary_world_lens_xyz_m']=list(eye)
            info['temporary_world_look_at_xyz_m']=list(target)
            info['temporary_bottom_screw_world_xyz_m']=list(bottom)
            info['temporary_bottom_screw_world_xyaxes']=list((*basis[0],*basis[1]))
            info['nominal_rgb_fovy_deg']=spec['nominal_fovy_deg']
            info['horizontal_offset_deg']=spec['horizontal_offset_deg']
            info['depression_from_horizontal_deg']=spec['depression_from_horizontal_deg']
        else:
            parent=_one_body(xml_root,side+'_omni_base_link')
            if body not in parent.findall('body'):raise ValueError('Wrist camera is not a fixed gripper-base child')
            for i,lateral in enumerate((-.010,.010)):
                geom=next(g for g in parent.findall('geom') if g.get('name')==f'{side}_gemini305_temporary_bracket_{i}_visual')
                geom.set('fromto',_fmt((-.028,bottom[1]+lateral,.020,bottom[0],bottom[1]+lateral,bottom[2])))
                if any(geom.get(key)!='0' for key in ('mass','contype','conaffinity')):
                    raise ValueError('Camera bracket must remain visual only')
            info=rigs['gemini305_usb']['wrist'][side]
            info['temporary_mount_bottom_screw_xyz_m']=list(bottom)
            info['temporary_mount_bottom_screw_xyaxes']=list((*basis[0],*basis[1]))
            info['nominal_rgb_fovy_deg']=spec['nominal_fovy_deg']
            info['lens_center_in_gripper_base_m']=list(eye)
            info['look_at_in_gripper_base_m']=list(target)
            info['mount_note']=spec['selection_reason']+'; temporary simulation extrinsics, not hardware calibration'
        for geom in body.iter('geom'):
            if any(geom.get(key)!='0' for key in ('mass','contype','conaffinity')):
                raise ValueError('Camera housing must remain visual only')
    config['initial_joint_positions_rad']=list(q)
    metadata['initial_arm_qpos_rad']=list(q)
    # Keep both top-level and structured layout identity in agreement.
    metadata['bottle_start_xyz_m']=list(config['bottle_start_xyz_m'])
    metadata['plate_center_xyz_m']=list(config['plate_center_xyz_m'])
    metadata['camera_and_reset_review']=copy.deepcopy(recipe)
    rigs['mount_review']='B camera/reset comparison: retained left wrist, right side offset, far-side 58-degree overview'
