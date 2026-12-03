"""Add visual-only Gemini 305 USB wrist cameras and a fixed D405 to AR5 MJCF.

The caller saves ``xml_root`` as scene.xml beside ``asset_dir``. Camera mounts
and views are temporary simulation placements, not measured robot extrinsics.
Only six vendor mesh files are copied. No camera mass or collision is added.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET


GEMINI_MESHES = (
    'RGB_L.STL', 'RGB_R.STL', 'camera_bottom_screw.STL',
    'camera_rear_screw_L.STL', 'camera_rear_screw_R.STL',
)
D405_MESH = 'd405.stl'
GEMINI_BOTTOM_TO_COLOR = (0.008126703388352, 0.009, 0.021)
D405_BOTTOM_TO_COLOR = (0.01085, 0.009, 0.021)
ROS_OPTICAL_FROM_COLOR_RPY = (-math.pi / 2, 0.0, -math.pi / 2)
# In a ROS optical frame +Z is forward, +X right, +Y down. MuJoCo cameras
# look along local -Z, with +X right and +Y up. R_optical_from_mj = Rx(pi).
MUJOCO_FROM_COLOR_QUAT_WXYZ = (0.5, 0.5, -0.5, -0.5)


def _fmt(values):
    return ' '.join(format(float(value), '.17g') for value in values)


def _sha(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(v):
    norm = math.sqrt(_dot(v, v))
    if norm < 1e-9:
        raise ValueError('degenerate camera look direction')
    return tuple(x / norm for x in v)


def _rpy_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def _look_axes(eye, target, up_hint):
    forward = _unit(tuple(t - e for e, t in zip(eye, target)))
    projected_up = tuple(u - _dot(up_hint, forward) * f
                         for u, f in zip(up_hint, forward))
    up = _unit(projected_up)
    left = _unit(_cross(up, forward))
    return forward, left, up


def _mount_position(eye, basis, bottom_to_color):
    forward, left, up = basis
    return tuple(eye[i] - sum(basis[j][i] * bottom_to_color[j]
                              for j in range(3)) for i in range(3))


def _one_body(xml_root, name):
    matches = [body for body in xml_root.iter('body') if body.get('name') == name]
    if len(matches) != 1:
        raise ValueError(f'expected one body {name!r}, got {len(matches)}')
    return matches[0]


def _visual(body, name, mesh, *, pos=(0, 0, 0), quat=None, rgba):
    attrs = {'name': name, 'type': 'mesh', 'mesh': mesh,
             'pos': _fmt(pos), 'rgba': rgba, 'group': '2',
             'contype': '0', 'conaffinity': '0', 'mass': '0'}
    if quat is not None:
        attrs['quat'] = _fmt(quat)
    return ET.SubElement(body, 'geom', attrs)


def _camera(body, name, fovy):
    return ET.SubElement(body, 'camera',
                         name=name, pos='0 0 0',
                         quat=_fmt(MUJOCO_FROM_COLOR_QUAT_WXYZ),
                         fovy=format(fovy, '.17g'))


def reposition_b_wrist_cameras(xml_root: ET.Element, camera_rigs: dict) -> None:
    """Move only B's two fixed wrist rigs to the gripper-center viewing line.

    The existing A rig remains an immutable comparison. The optical centers
    are outside the fixed OmniPicker base and the original Xacro screw-to-RGB
    transform is retained, so each camera shell moves with its optical frame.
    These are temporary simulation extrinsics, not hardware calibration.
    """
    for side in ('left', 'right'):
        parent = _one_body(xml_root, f'{side}_omni_base_link')
        mounts = [b for b in parent.findall('body')
                  if b.get('name') == f'{side}_gemini305_bottom_screw']
        if len(mounts) != 1:
            raise ValueError(f'B {side} camera mount missing or duplicated')
        mount = mounts[0]
        color = _one_body(mount, f'{side}_gemini305_left_color_frame')
        cameras = [c for c in color.findall('camera')
                   if c.get('name') == f'cam_{side}_wrist']
        if len(cameras) != 1 or cameras[0].get('pos') != '0 0 0':
            raise ValueError(f'B {side} optical center is no longer at the RGB frame')
        # The old side/rear view aimed 32 degrees away from the TCP and the
        # near finger hid the bottle. The closest centered probe made the
        # bottle fill the frame at grasp. This bounded rear/high placement
        # shows the finger opening and full bottle at the same grasp pose.
        eye = (-0.110, 0.0, 0.035)
        target = (0.0, 0.0, 0.180)
        basis = _look_axes(eye, target, (-1.0, 0.0, 0.0))
        bottom = _mount_position(eye, basis, GEMINI_BOTTOM_TO_COLOR)
        mount.set('pos', _fmt(bottom))
        mount.set('xyaxes', _fmt((*basis[0], *basis[1])))
        # A visual-only temporary bracket makes the intentional lens offset
        # legible in the operator view. It is rigid to the same fixed base,
        # excluded from RGB rendering with the rest of the camera shell, and
        # has no inertial or contact effect on the successful grasp model.
        for index, lateral in enumerate((-0.010, 0.010)):
            name = f'{side}_gemini305_temporary_bracket_{index}_visual'
            geoms = [g for g in parent.findall('geom') if g.get('name') == name]
            if len(geoms) > 1:
                raise ValueError(f'duplicate B camera bracket {name}')
            points = (-0.028, bottom[1] + lateral, 0.020,
                      bottom[0], bottom[1] + lateral, bottom[2])
            attrs = {'name': name, 'type': 'capsule', 'fromto': _fmt(points),
                     'size': '0.003', 'rgba': '.17 .20 .24 1',
                     'group': '2', 'contype': '0', 'conaffinity': '0',
                     'mass': '0'}
            if geoms:
                geoms[0].attrib.update(attrs)
            else:
                ET.SubElement(parent, 'geom', attrs)
        info = camera_rigs['gemini305_usb']['wrist'][side]
        if info['parent_body'] != parent.get('name'):
            raise ValueError(f'B {side} camera metadata parent mismatch')
        info['temporary_mount_bottom_screw_xyz_m'] = list(bottom)
        info['temporary_mount_bottom_screw_xyaxes'] = list((*basis[0], *basis[1]))
        info['lens_center_in_gripper_base_m'] = list(eye)
        info['look_at_in_gripper_base_m'] = list(target)
        info['mount_note'] = ('B-only centered fixed-base view with two visual-only '
                              'temporary bracket rods; Xacro screw-to-RGB and shell '
                              'geometry retained; not a measured hardware mount')


def add_three_cameras(xml_root: ET.Element, asset_dir: Path,
                      source_orbbec: Path, source_realsense: Path) -> dict:
    """Mutate an MJCF tree and copy only used vendor visual STLs.

    ``asset_dir`` must be a new child of the directory where the caller will
    write scene.xml. ROS Xacro link frames and visual mesh origins are kept.
    The virtual 640x480 RGB images use nominal vertical FOV, not calibrated
    device intrinsics or a claim about a specific hardware crop mode.
    """
    asset_dir = Path(asset_dir)
    source_orbbec = Path(source_orbbec)
    source_realsense = Path(source_realsense)
    if asset_dir.exists():
        raise FileExistsError(asset_dir)
    asset = xml_root.find('asset')
    world = xml_root.find('worldbody')
    if asset is None or world is None:
        raise ValueError('MJCF needs asset and worldbody elements')
    for side in ('left', 'right'):
        _one_body(xml_root, f'{side}_omni_base_link')
    if any(camera.get('name') in ('cam_left_wrist', 'cam_right_wrist', 'cam_high')
           for camera in xml_root.iter('camera')):
        raise ValueError('one of the three camera names already exists')

    source_files = {
        f'gemini305/{name}': source_orbbec / 'meshes/gemini305' / name
        for name in GEMINI_MESHES
    }
    source_files['d405/d405.stl'] = source_realsense / 'meshes' / D405_MESH
    for relative, source in source_files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
    asset_dir.mkdir(parents=True, exist_ok=False)
    copied = {}
    for relative, source in source_files.items():
        target = asset_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[relative] = {'source_path': str(source.resolve()),
                            'sha256': _sha(target),
                            'bytes': target.stat().st_size}
    source_specs = {
        'orbbec/gemini_305.urdf.xacro': source_orbbec / 'urdf/gemini_305.urdf.xacro',
        'orbbec/package.xml': source_orbbec / 'package.xml',
        'realsense/_d405.urdf.xacro': source_realsense / 'urdf/_d405.urdf.xacro',
        'realsense/package.xml': source_realsense / 'package.xml',
    }
    for relative, source in source_specs.items():
        target = asset_dir / 'sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied['sources/' + relative] = {'source_path': str(source.resolve()),
                                        'sha256': _sha(target),
                                        'bytes': target.stat().st_size}

    mesh_names = {}
    for name in GEMINI_MESHES:
        mesh_name = 'gemini305_' + name.removesuffix('.STL').lower()
        mesh_names[name] = mesh_name
        ET.SubElement(asset, 'mesh', name=mesh_name,
                      file=f'{asset_dir.name}/gemini305/{name}',
                      scale='1 1 1')
    ET.SubElement(asset, 'mesh', name='d405_shell',
                  file=f'{asset_dir.name}/d405/d405.stl',
                  scale='0.001 0.001 0.001')

    gemini_visual_quat = _rpy_quat(math.pi, 0, math.pi / 2)
    wrist = {}
    for side in ('left', 'right'):
        # A second image showed that the rear/high lens was blocked by the
        # fixed base. Place the lens beyond its 0.0835 m front end, offset
        # above it, and look down across the mouth toward the task side.
        outward = 1.0 if side == 'left' else -1.0
        eye = (-0.070, 0.040 * outward, 0.085)
        target = (0.110, 0.060 * outward, 0.170)
        basis = _look_axes(eye, target, (1.0, 0.0, 0.0))
        bottom = _mount_position(eye, basis, GEMINI_BOTTOM_TO_COLOR)
        mount = ET.SubElement(_one_body(xml_root, f'{side}_omni_base_link'),
                              'body', name=f'{side}_gemini305_bottom_screw',
                              pos=_fmt(bottom),
                              xyaxes=_fmt((*basis[0], *basis[1])))
        _visual(mount, f'{side}_gemini305_bottom_visual',
                mesh_names['camera_bottom_screw.STL'],
                quat=gemini_visual_quat, rgba='.24 .27 .30 1')
        for hand, position in (
            ('L', (-0.01091969797964, 0.00999680631556896, 0.0209990315919259)),
            ('R', (-0.01091969797964, -0.0100031936844311, 0.0209990315919259)),
        ):
            _visual(mount, f'{side}_gemini305_rear_screw_{hand}_visual',
                    mesh_names[f'camera_rear_screw_{hand}.STL'],
                    pos=position, quat=gemini_visual_quat,
                    rgba='.68 .72 .77 1')
        color = ET.SubElement(mount, 'body',
                              name=f'{side}_gemini305_left_color_frame',
                              pos=_fmt(GEMINI_BOTTOM_TO_COLOR))
        _visual(color, f'{side}_gemini305_rgb_left_visual',
                mesh_names['RGB_L.STL'], quat=gemini_visual_quat,
                rgba='.21 .24 .29 1')
        _visual(color, f'{side}_gemini305_rgb_right_visual',
                mesh_names['RGB_R.STL'], pos=(0, -0.018, 0),
                quat=gemini_visual_quat, rgba='.21 .24 .29 1')
        _camera(color, f'cam_{side}_wrist', 68.0)
        wrist[side] = {
            'parent_body': f'{side}_omni_base_link',
            'temporary_mount_bottom_screw_xyz_m': list(bottom),
            'temporary_mount_bottom_screw_xyaxes': list((*basis[0], *basis[1])),
            'bottom_screw_to_left_rgb_xyz_m': list(GEMINI_BOTTOM_TO_COLOR),
            'lens_center_in_gripper_base_m': list(eye),
            'look_at_in_gripper_base_m': list(target),
            'right_rgb_from_left_rgb_xyz_m': [0, -0.018, 0],
        }

    # The fixed overview camera is ahead of and above the tabletop. This
    # short-range nominal RGB placement covers the two claws and the task area.
    high_eye = (0.80, 0.04, 1.00)
    high_target = (0.43, 0.04, 0.43)
    high_basis = _look_axes(high_eye, high_target, (0.0, 0.0, 1.0))
    high_bottom = _mount_position(high_eye, high_basis, D405_BOTTOM_TO_COLOR)
    high = ET.SubElement(world, 'body', name='d405_high_bottom_screw',
                         pos=_fmt(high_bottom),
                         xyaxes=_fmt((*high_basis[0], *high_basis[1])))
    color = ET.SubElement(high, 'body', name='d405_high_color_frame',
                          pos=_fmt(D405_BOTTOM_TO_COLOR))
    _visual(color, 'd405_high_shell_visual', 'd405_shell',
            pos=(0.0038, -0.009, 0),
            quat=_rpy_quat(math.pi / 2, 0, math.pi / 2),
            rgba='.62 .65 .68 1')
    _camera(color, 'cam_high', 58.0)

    return {
        'camera_order': ['cam_left_wrist', 'cam_right_wrist', 'cam_high'],
        'rgb_capture': {'width': 640, 'height': 480, 'target_hz': 20,
                        'intrinsics_status': 'virtual nominal vertical FOV; not device calibrated'},
        'mount_status': 'temporary simulation placements; not measured physical brackets',
        'physical_effect': 'visual-only mass=0 contype=0 conaffinity=0; no camera inertia/contact',
        'ros_optical_from_color_rpy_rad': list(ROS_OPTICAL_FROM_COLOR_RPY),
        'mujoco_camera_from_color_quat_wxyz': list(MUJOCO_FROM_COLOR_QUAT_WXYZ),
        'gemini305_usb': {
            'source_xacro': str((source_orbbec / 'urdf/gemini_305.urdf.xacro').resolve()),
            'source_xacro_sha256': _sha(source_orbbec / 'urdf/gemini_305.urdf.xacro'),
            'mesh_scale': [1, 1, 1],
            'nominal_rgb_fovy_deg': 68.0,
            'nominal_rgb_hfov_deg_at_native_1280x800': 94.0,
            'nominal_rgb_source': 'https://store.orbbec.com/products/gemini-305',
            'license': 'Apache-2.0 declared in orbbec_description/package.xml',
            'wrist': wrist,
        },
        'd405': {
            'source_xacro': str((source_realsense / 'urdf/_d405.urdf.xacro').resolve()),
            'source_xacro_sha256': _sha(source_realsense / 'urdf/_d405.urdf.xacro'),
            'mesh_scale': [0.001, 0.001, 0.001],
            'nominal_rgb_fovy_deg': 58.0,
            'nominal_rgb_hfov_deg_at_native_1280x720': 87.0,
            'nominal_rgb_source': 'https://www.realsenseai.com/products/stereo-depth-camera-d405/',
            'license': 'Apache-2.0 header in _d405.urdf.xacro and package.xml',
            'temporary_world_lens_xyz_m': list(high_eye),
            'temporary_world_look_at_xyz_m': list(high_target),
            'temporary_bottom_screw_world_xyz_m': list(high_bottom),
            'bottom_screw_to_color_xyz_m': list(D405_BOTTOM_TO_COLOR),
            'visual_mesh_from_color_xyz_m': [0.0038, -0.009, 0],
        },
        'copied_meshes': copied,
    }
