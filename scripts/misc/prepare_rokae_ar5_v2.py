"""Audit vendor URDFs and prepare path-only MuJoCo copies. No dynamics steps."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def vector(node, attr, default='0 0 0'):
    return np.fromstring(node.get(attr, default) if node is not None else default, sep=' ')


def rotation(rpy):
    r, p, y = rpy
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def transform(origin):
    t = np.eye(4)
    t[:3, :3] = rotation(vector(origin, 'rpy'))
    t[:3, 3] = vector(origin, 'xyz')
    return t


def matrix(values):
    return np.array([[values['ixx'], values['ixy'], values['ixz']],
                     [values['ixy'], values['iyy'], values['iyz']],
                     [values['ixz'], values['iyz'], values['izz']]])


def fk(root, q):
    links = {n.get('name') for n in root.findall('link')}
    children = {j.find('child').get('link') for j in root.findall('joint')}
    poses = {name: np.eye(4) for name in links - children}
    todo = list(root.findall('joint'))
    while todo:
        progressed = False
        for joint in todo[:]:
            parent = joint.find('parent').get('link')
            if parent not in poses:
                continue
            t = transform(joint.find('origin'))
            angle = q.get(joint.get('name'), 0.0)
            if joint.get('type') == 'revolute':
                axis = vector(joint.find('axis'), 'xyz', '1 0 0')
                axis /= np.linalg.norm(axis)
                x, y, z = axis
                k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                t[:3, :3] = t[:3, :3] @ (np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k))
            poses[joint.find('child').get('link')] = poses[parent] @ t
            todo.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError('URDF graph is disconnected or cyclic')
    return poses


def mesh_file(package, uri):
    prefix = f'package://{package.name}/'
    if not uri.startswith(prefix):
        raise ValueError('Unexpected mesh URI: ' + uri)
    p = package / uri[len(prefix):]
    if not p.resolve().is_relative_to(package.resolve()) or not p.is_file():
        raise ValueError('Missing or escaping mesh: ' + uri)
    return p


def stl_vertices(path):
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], 'little')
    if len(data) != 84 + 50*count:
        raise ValueError('Not a complete binary STL: ' + str(path))
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
    vertices = np.frombuffer(data, dtype=dtype, count=count, offset=84)['vertices'].reshape(-1, 3).astype(float)
    if not np.isfinite(vertices).all():
        raise ValueError('Nonfinite mesh coordinates')
    return vertices, count


def check_model(model, root, package):
    joints = root.findall("joint[@type='revolute']")
    names = [j.get('name') for j in joints]
    expected_links = {n.get('name') for n in root.findall('link')}
    assert {model.body(i).name for i in range(model.nbody)} == expected_links
    assert [model.joint(i).name for i in range(model.njnt)] == names
    assert model.nq == model.nv == model.njnt == len(joints) == 7
    assert model.nmesh == 8 and model.ngeom == 16 and model.nu == 0
    assert np.all(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    raw_meshes = {}
    for link in root.findall('link'):
        body = model.body(link.get('name'))
        for role in ['visual', 'collision']:
            for element in link.findall(role):
                mesh = element.find('geometry/mesh')
                source = mesh_file(package, mesh.get('filename'))
                vertices, _ = stl_vertices(source)
                raw_meshes[(link.get('name'), role)] = (vertices*vector(mesh, 'scale', '1 1 1'), transform(element.find('origin')))
        inertial = link.find('inertial')
        if inertial is not None:
            assert np.isclose(body.mass[0], float(inertial.find('mass').get('value')), atol=1e-12)
            assert np.allclose(body.ipos, vector(inertial.find('origin'), 'xyz'), atol=1e-12)
            raw_i = matrix({k: float(v) for k, v in inertial.find('inertia').attrib.items()})
            r = rotation(vector(inertial.find('origin'), 'rpy'))
            raw_i = r @ raw_i @ r.T
            compiled_r = np.empty(9)
            mujoco.mju_quat2Mat(compiled_r, body.iquat)
            compiled_r = compiled_r.reshape(3, 3)
            compiled_i = compiled_r @ np.diag(body.inertia) @ compiled_r.T
            assert np.allclose(raw_i, compiled_i, rtol=1e-5, atol=1e-10)
    for i, joint in enumerate(joints):
        assert np.allclose(model.jnt_axis[i], vector(joint.find('axis'), 'xyz'))
        assert np.allclose(model.jnt_range[i], [float(joint.find('limit').get(k)) for k in ['lower', 'upper']])
        assert model.jnt_limited[i]
        effort = float(joint.find('limit').get('effort'))
        assert np.allclose(model.jnt_actfrcrange[i], [-effort, effort])
    data = mujoco.MjData(model)
    samples = [np.zeros(7)]
    for i in range(7):
        for angle in [-0.05, 0.05]:
            sample = np.zeros(7); sample[i] = angle; samples.append(sample)
    samples.append(np.array([.03, -.04, .02, .04, -.03, .02, -.04]))
    max_pos_error = max_rot_error = max_bbox_error = 0.0
    motions = []
    flange = root.get('name') + '_flan_link'
    for sample_idx, sample in enumerate(samples):
        data.qpos[:] = sample
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        poses = fk(root, dict(zip(names, sample)))
        for name, pose in poses.items():
            body = data.body(name)
            max_pos_error = max(max_pos_error, float(np.max(np.abs(body.xpos - pose[:3, 3]))))
            max_rot_error = max(max_rot_error, float(np.max(np.abs(body.xmat.reshape(3, 3) - pose[:3, :3]))))
        if sample_idx == 0:
            zero_position = data.body(flange).xpos.copy()
            zero_rotation = data.body(flange).xmat.reshape(3, 3).copy()
            for geom_id in range(model.ngeom):
                body_name = model.body(model.geom_bodyid[geom_id]).name
                role = 'visual' if model.geom_contype[geom_id] == model.geom_conaffinity[geom_id] == 0 else 'collision'
                vertices, local = raw_meshes[(body_name, role)]
                world = poses[body_name] @ local
                expected = vertices @ world[:3, :3].T + world[:3, 3]
                mesh_id = model.geom_dataid[geom_id]
                start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
                compiled = model.mesh_vert[start:start+count] @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
                error = max(np.max(np.abs(compiled.min(0)-expected.min(0))), np.max(np.abs(compiled.max(0)-expected.max(0))))
                max_bbox_error = max(max_bbox_error, float(error))
        elif sample_idx <= 14 and sample_idx % 2 == 0:
            pos_delta = float(np.linalg.norm(data.body(flange).xpos-zero_position))
            relative = zero_rotation.T @ data.body(flange).xmat.reshape(3, 3)
            angle = float(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))
            motions.append({'joint': names[(sample_idx-1)//2], 'qpos_rad': 0.05, 'flange_position_change_m': pos_delta, 'flange_orientation_change_rad': angle})
            assert angle > 0.04
        assert data.time == 0
    assert max_pos_error < 1e-9 and max_rot_error < 1e-9
    assert max_bbox_error < 2e-6
    return {'nbody_including_world': model.nbody, 'njnt': model.njnt, 'nq': model.nq, 'nv': model.nv,
            'nmesh': model.nmesh, 'ngeom': model.ngeom, 'nu': model.nu,
            'all_link_names_preserved': True, 'all_joint_names_axes_ranges_preserved': True,
            'vendor_inertias_preserved': True, 'fk_sample_count': len(samples),
            'max_fk_position_error_m': max_pos_error, 'max_fk_rotation_matrix_error': max_rot_error,
            'max_mesh_world_bbox_error_m': max_bbox_error, 'zero_flange_position_m': zero_position.tolist(),
            'joint_motion_checks': motions, 'simulation_steps': 0}


def audit_arm(path, output):
    tree = ET.parse(path)
    root = tree.getroot()
    package = path.parent.parent
    links, joints = root.findall('link'), root.findall('joint')
    parent_names = {j.find('parent').get('link') for j in joints}
    child_names = {j.find('child').get('link') for j in joints}
    report = {'robot': root.get('name'), 'raw_urdf': str(path.relative_to(output.parent.parent)),
              'root_links': sorted({n.get('name') for n in links}-child_names),
              'terminal_links': sorted({n.get('name') for n in links}-parent_names),
              'links': [], 'joints': [], 'mesh_references': [],
              'requires_xacro_expansion': any('xacro}' in n.tag for n in root.iter()) or '${' in path.read_text() or '$(' in path.read_text(),
              'gripper_present': False}
    for j in joints:
        report['joints'].append({'name': j.get('name'), 'type': j.get('type'), 'parent': j.find('parent').get('link'),
                                'child': j.find('child').get('link'), 'origin_xyz_m': vector(j.find('origin'), 'xyz').tolist(),
                                'origin_rpy_rad': vector(j.find('origin'), 'rpy').tolist(),
                                'axis': vector(j.find('axis'), 'xyz').tolist() if j.get('type') != 'fixed' else None,
                                'limit': {k: float(v) for k, v in j.find('limit').attrib.items()} if j.find('limit') is not None else None})
    for link in links:
        entry = {'name': link.get('name'), 'inertial': None}
        inertial = link.find('inertial')
        if inertial is not None:
            values = {k: float(v) for k, v in inertial.find('inertia').attrib.items()}
            eig = np.linalg.eigvalsh(matrix(values))
            entry['inertial'] = {'mass_kg': float(inertial.find('mass').get('value')),
                                 'com_xyz_m': vector(inertial.find('origin'), 'xyz').tolist(),
                                 'rpy_rad': vector(inertial.find('origin'), 'rpy').tolist(),
                                 'inertia_kg_m2': values, 'principal_moments': eig.tolist(),
                                 'positive_definite': bool(np.all(eig > 0)),
                                 'triangle_inequality': bool(eig[2] <= eig[0]+eig[1]+1e-12),
                                 'all_finite': bool(np.isfinite(eig).all())}
        report['links'].append(entry)
        for role in ['visual', 'collision']:
            for element in link.findall(role):
                mesh = element.find('geometry/mesh')
                p = mesh_file(package, mesh.get('filename'))
                vertices, count = stl_vertices(p)
                scale = vector(mesh, 'scale', '1 1 1')
                assert np.all(scale > 0) and np.isfinite(scale).all()
                scaled = vertices*scale
                report['mesh_references'].append({'link': link.get('name'), 'role': role,
                    'uri': mesh.get('filename'), 'scale': scale.tolist(), 'exists': True,
                    'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'triangles': count,
                    'origin_xyz_m': vector(element.find('origin'), 'xyz').tolist(),
                    'origin_rpy_rad': vector(element.find('origin'), 'rpy').tolist(),
                    'bbox_min_m': scaled.min(0).tolist(), 'bbox_max_m': scaled.max(0).tolist()})
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
        report['raw_import'] = {'success': True, 'nbody': model.nbody}
    except ValueError as exc:
        report['raw_import'] = {'success': False, 'error': str(exc)}
    output.mkdir(parents=True, exist_ok=False)
    (output/'meshes').mkdir()
    for mesh in root.findall('.//mesh'):
        p = mesh_file(package, mesh.get('filename'))
        target = output/'meshes'/p.name
        if not target.exists():
            shutil.copyfile(p, target)
        mesh.set('filename', 'meshes/' + p.name)
    extension = ET.SubElement(root, 'mujoco')
    ET.SubElement(extension, 'compiler', strippath='false', discardvisual='false', fusestatic='false', inertiafromgeom='false')
    tree.write(output/'model.urdf', encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(output/'model.urdf'))
    original = ET.parse(path).getroot()
    report['adapted_import'] = check_model(model, original, package)
    mujoco.mj_saveLastXML(str(output/'model.xml'), model)
    # Preserve vendor tensor precision: mj_saveLastXML rounds diagonal inertia
    # and quaternion values. Write the original full tensors in body coordinates.
    # Also prevent an invented base inertia from being inferred on MJCF reload.
    saved = ET.parse(output/'model.xml')
    saved.getroot().find('compiler').set('inertiafromgeom', 'false')
    for link in original.findall('link'):
        source = link.find('inertial')
        body = saved.getroot().find(f'.//body[@name="{link.get("name")}"]')
        if source is None or body is None or float(source.find('mass').get('value')) == 0:
            continue
        inertial = body.find('inertial')
        inertial.attrib.clear()
        inertial.set('mass', source.find('mass').get('value'))
        inertial.set('pos', source.find('origin').get('xyz', '0 0 0'))
        values = {k: float(v) for k, v in source.find('inertia').attrib.items()}
        r = rotation(vector(source.find('origin'), 'rpy'))
        tensor = r @ matrix(values) @ r.T
        inertial.set('fullinertia', ' '.join(format(float(v), '.17g') for v in
            [tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]))
    saved.write(output/'model.xml', encoding='utf-8', xml_declaration=True)
    model2 = mujoco.MjModel.from_xml_path(str(output/'model.xml'))
    report['mjcf_reload'] = check_model(model2, original, package)
    assert np.allclose(model.body_mass, model2.body_mass)
    report['changes'] = ['Only derived mesh URIs replaced with relative meshes/<filename>; STL bytes unchanged.',
        'Added MuJoCo compiler flags: strippath=false, discardvisual=false, fusestatic=false, inertiafromgeom=false.',
        'Saved MuJoCo-generated MJCF with original full inertia tensors to avoid diagonal/quaternion export rounding; retained inertiafromgeom=false.',
        'URDF joint axes, origins, limits, masses, centers of mass and inertias unchanged.',
        'No actuators, grippers, free joints, ground plane or arm mounts added.',
        'MuJoCo 3.17 imports angle bounds and effort as joint actuator force bounds; no actuators exist. URDF velocity limits remain audit data, not enforced speed controllers.']
    return report


def markdown(report):
    lines = ['# ROKAE AR5 V2 single-arm audit', '', f"Python: {report['python']}", f"MuJoCo: {report['mujoco']}", '',
        'Kinematic loading checks only; no mj_step, actuators, hardware, PICO or teleoperation.',
        'Vendor source files and all derived assets are under ignored third_party/rokae_ar5_v2/.', '',
        'Compiler settings follow https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions and https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler.', '']
    for side in ['left', 'right']:
        a = report[side]
        lines += [f'## {side}: {a["robot"]}', '', f'Roots: {a["root_links"]}; terminal links: {a["terminal_links"]}', '',
            f'Xacro expansion required: {a["requires_xacro_expansion"]}; gripper present: {a["gripper_present"]}', '',
            '| Joint | Type | Parent -> child | origin xyz (m) | origin rpy (rad) | axis | limits |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for j in a['joints']:
            lines.append(f'| {j["name"]} | {j["type"]} | {j["parent"]} -> {j["child"]} | {j["origin_xyz_m"]} | {j["origin_rpy_rad"]} | {j["axis"]} | {j["limit"]} |')
        lines += ['', '| Link | Mass (kg) | CoM (m) | Inertia | Principal moments |', '| --- | --- | --- | --- | --- |']
        for link in a['links']:
            i = link['inertial']
            lines.append(f'| {link["name"]} | {i["mass_kg"] if i else "missing"} | {i["com_xyz_m"] if i else "missing"} | {i["inertia_kg_m2"] if i else "missing"} | {i["principal_moments"] if i else "missing"} |')
        lines += ['', '| Link / role | Mesh URI | Scale | Bounds (m) | SHA256 |', '| --- | --- | --- | --- | --- |']
        for mesh in a['mesh_references']:
            lines.append(f'| {mesh["link"]} / {mesh["role"]} | {mesh["uri"]} | {mesh["scale"]} | {mesh["bbox_min_m"]} .. {mesh["bbox_max_m"]} | {mesh["sha256"]} |')
        lines += ['', 'Raw import: `' + str(a['raw_import']) + '`', '', 'Adapted import:', '```json', json.dumps(a['adapted_import'], indent=2), '```', '',
            'MJCF reload:', '```json', json.dumps(a['mjcf_reload'], indent=2), '```', '', 'Changes:', *['- '+c for c in a['changes']], '']
    lines += ['## Left / right differences', '```json', json.dumps(report['differences'], indent=2), '```', '',
        '## Items requiring vendor confirmation', '',
        '- Correct mechanical variant / revision and the physical installation transforms of each arm.',
        '- Both URDFs use identical joint axes, origins, angle, speed and effort limits: confirm left/right positive directions and zero calibration.',
        '- Joint 4 has an alternative limit in a source comment: confirm active -1.0472 .. 2.5307 rad is the correct V2 limit.',
        '- Confirm the +/-0.9599 rad limits of joints 6 and 7 and the meaning of effort limits (rated/peak/output-side).',
        '- Base and world have no inertial elements. The fixed flange frame has zero mass/inertia: confirm this is intentional.',
        '- Moving-link inertias are finite, positive definite and satisfy the principal-moment triangle inequality; CAD provenance, units and physical accuracy remain unverified.',
        '- Mesh scale is 0.001; both visual and collision use the same detailed STL. Confirm CAD units and do not treat loading as collision/dynamics validation.',
        '- No gripper or calibrated TCP is provided; confirm flange frame and the separate tool transform before later integration.', '',
        'No hardware, ROS, PICO, dual-arm assembly, recorder or dynamics controller was installed or run.', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset-root', type=Path, required=True)
    args = p.parse_args()
    root = args.asset_root.resolve()
    if (root/'derived').exists() or (root/'audit.json').exists():
        raise FileExistsError('Refusing to overwrite previous derived models or audit')
    manifest = json.loads((root/'source_manifest.json').read_text())
    for file in manifest['files']:
        assert hashlib.sha256((root/'raw'/file['path']).read_bytes()).hexdigest() == file['sha256']
    report = {'python': sys.version, 'interpreter': sys.executable, 'mujoco': mujoco.__version__,
              'archive_sha256': manifest['archive_sha256']}
    for side, letter in [('left', 'L'), ('right', 'R')]:
        matches = list((root/'raw').glob(f'*08{letter}*/urdf/*.urdf'))
        assert len(matches) == 1
        report[side] = audit_arm(matches[0], root/'derived'/side)
    left, right = report['left'], report['right']
    def normalized(j, robot):
        return {k: (v.replace(robot, 'ARM') if isinstance(v, str) else v) for k, v in j.items()}
    report['differences'] = {'joint_parameters_equal_after_name_normalization':
        [normalized(j, left['robot']) for j in left['joints']] == [normalized(j, right['robot']) for j in right['joints']],
        'inertial_differences': [], 'mesh_sha256_equal': {}}
    for l, r in zip(left['links'], right['links']):
        if l['inertial'] != r['inertial']:
            report['differences']['inertial_differences'].append({'left_link': l['name'], 'right_link': r['name'], 'left': l['inertial'], 'right': r['inertial']})
    for l, r in zip(left['mesh_references'], right['mesh_references']):
        if l['role'] == 'visual':
            report['differences']['mesh_sha256_equal'][l['link'].replace(left['robot'], 'ARM')] = l['sha256'] == r['sha256']
    (root/'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (root/'AUDIT.md').write_text(markdown(report))
    for file in manifest['files']:
        assert hashlib.sha256((root/'raw'/file['path']).read_bytes()).hexdigest() == file['sha256']
    for side in ['left', 'right']:
        print(side, json.dumps(report[side]['adapted_import'], ensure_ascii=False))
    print('DIFFERENCES', json.dumps({k:v for k,v in report['differences'].items() if k!='inertial_differences'}))
    print('INERTIAL_DIFFERENCE_COUNT',len(report['differences']['inertial_differences']))


if __name__ == '__main__':
    main()
