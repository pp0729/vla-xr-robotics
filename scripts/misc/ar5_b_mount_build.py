"""Temporary B-only base spacing; leaves joint/control/camera-local data intact."""
from __future__ import annotations
import math

B_BASE_CENTER_DISTANCE_M = 0.45


def _xyz(text):
    values = [float(x) for x in text.split()]
    if len(values) != 3 or not all(math.isfinite(x) for x in values):
        raise ValueError('Expected finite base xyz')
    return values


def _fmt(values):
    return ' '.join(format(x, '.17g') for x in values)


def apply_base_spacing(xml_root, urdf_roots, config, profile, metadata,
                       target_distance_m=B_BASE_CENTER_DISTANCE_M):
    """Move only AR5 world roots and matching URDF mounts, symmetrically.

    Current B has no separate pedestal: base link geometry belongs to each
    root, so its installation face, inertial, arm and wrist camera move with
    that root. Table/world bodies and gripper-local transforms are untouched.
    This is an absolute generator recipe, not a repeatedly applied multiplier.
    """
    sides = ('left', 'right')
    bodies = {}
    original = {}
    for side in sides:
        name = config[side+'_robot_name']+'_base'
        matches = [b for b in xml_root.findall('worldbody/body') if b.get('name') == name]
        if len(matches) != 1:
            raise ValueError('Expected fixed world-root AR5 base: '+name)
        bodies[side] = matches[0]
        original[side] = _xyz(matches[0].get('pos'))
        if any(abs(a-b)>1e-12 for a,b in zip(original[side],profile['base_world_xyz_m'][side])):
            raise ValueError('Mapping/base source mismatch: '+side)
    delta = [original['left'][i]-original['right'][i] for i in (0,1)]
    distance = math.hypot(*delta)
    target_distance_m = float(target_distance_m)
    if distance <= 0 or not math.isfinite(target_distance_m) or target_distance_m <= 0:
        raise ValueError('Invalid positive horizontal base spacing')
    midpoint = [(original['left'][i]+original['right'][i])/2 for i in range(3)]
    target = {}
    for side,sign in (('left',1),('right',-1)):
        # Do not rewrite a settled absolute mount for floating-point roundoff.
        target[side] = (original[side].copy() if math.isclose(
            distance, target_distance_m, rel_tol=0., abs_tol=1e-12) else
            [midpoint[i]+sign*target_distance_m/2*(delta[i]/distance)
             for i in (0,1)] + [original[side][2]])
    # Validate every lightweight/full URDF before mutating any element.
    joints = []
    for root in urdf_roots:
        for side in sides:
            name = side+'_world_mount_fixed'
            found = [j for j in root.findall('joint') if j.get('name') == name]
            if len(found)!=1 or found[0].get('type')!='fixed':
                raise ValueError('Expected fixed URDF installation joint: '+name)
            origin = found[0].find('origin')
            if any(abs(a-b)>1e-12 for a,b in zip(_xyz(origin.get('xyz')),original[side])):
                raise ValueError('URDF/MJCF installation mismatch: '+name)
            joints.append((side,origin))
    for side,origin in joints:
        origin.set('xyz',_fmt(target[side]))
    for side in sides:
        bodies[side].set('pos',_fmt(target[side]))
        profile['base_world_xyz_m'][side] = target[side]
    config['temporary_base_y_m'] = abs(target['left'][1])
    metadata['temporary_base_y_m'] = config['temporary_base_y_m']
    metadata['base_mount_layout'] = {
        'notice':'Temporary simulation layout; not a physical installation calibration',
        'horizontal_center_distance_m':target_distance_m,
        'world_positions_m':target,'midpoint_world_m':midpoint,
        'source_horizontal_center_distance_m':distance,
        'translations_world_m':{s:[target[s][i]-original[s][i] for i in range(3)] for s in sides},
        'separate_pedestal':'none in current B; original AR5 base geometry remains rigid to root',
    }
    return metadata['base_mount_layout']


def apply_base_height_to_table(xml_root, urdf_roots, config, profile, metadata):
    """Align both fixed base-frame installation planes with the tabletop.

    The supported table is the current axis-aligned, world-child collision
    box. Only world-root Z and the corresponding full/IK URDF fixed mounts
    change. No pedestal is invented; the original base geometry and wrist
    cameras remain children of their respective arm roots.

    Validate all XML/profile/URDF sources before modifying any element. The
    absolute target comes from the scene, not a hard-coded height increment.
    """
    sides = ('left', 'right')
    tables = [g for g in xml_root.findall('worldbody/geom')
              if g.get('name') == 'temporary_table_top']
    if len(tables) != 1 or tables[0].get('type') != 'box':
        raise ValueError('Expected world-child box temporary_table_top')
    table = tables[0]
    if any(key in table.attrib for key in
           ('quat', 'euler', 'axisangle', 'xyaxes', 'zaxis', 'fromto')):
        raise ValueError('Rotated/non-axis-aligned tabletop needs an explicit world-plane calculation')
    if not (int(table.get('contype', '1')) or int(table.get('conaffinity', '1'))):
        raise ValueError('Tabletop must retain its collision geometry')
    center = _xyz(table.get('pos', '0 0 0'))
    half_size = _xyz(table.get('size', ''))
    if any(value <= 0 for value in half_size):
        raise ValueError('Table collision box must have positive half sizes')
    top_z = center[2] + half_size[2]
    if not math.isfinite(top_z):
        raise ValueError('Nonfinite tabletop world upper surface')

    bodies, original, target = {}, {}, {}
    for side in sides:
        name = config[side + '_robot_name'] + '_base'
        found = [body for body in xml_root.findall('worldbody/body')
                 if body.get('name') == name]
        if len(found) != 1 or found[0].findall('joint') or found[0].findall('freejoint'):
            raise ValueError('Expected fixed world-root AR5 base: ' + name)
        bodies[side] = found[0]
        original[side] = _xyz(found[0].get('pos', ''))
        recorded = _xyz(' '.join(str(v) for v in profile['base_world_xyz_m'][side]))
        if any(abs(a - b) > 1e-12 for a, b in zip(original[side], recorded)):
            raise ValueError('Mapping/MJCF base source mismatch: ' + side)
        if top_z < original[side][2] - 1e-12:
            raise ValueError('Table alignment would lower this base: ' + side)
        target[side] = original[side].copy()
        target[side][2] = top_z
    if len(urdf_roots) != 2:
        raise ValueError('Pass both complete and lightweight IK URDF roots')
    origins = []
    for root in urdf_roots:
        for side in sides:
            name = side + '_world_mount_fixed'
            found = [j for j in root.findall('joint') if j.get('name') == name]
            if len(found) != 1 or found[0].get('type') != 'fixed':
                raise ValueError('Expected fixed URDF world mount: ' + name)
            joint = found[0]
            if (joint.find('parent') is None or joint.find('parent').get('link') != 'world'
                    or joint.find('child') is None
                    or joint.find('child').get('link') != config[side + '_robot_name'] + '_base'):
                raise ValueError('Unexpected URDF world mount endpoints: ' + name)
            origin = joint.find('origin')
            if origin is None or any(abs(a - b) > 1e-12 for a, b in
                                     zip(_xyz(origin.get('xyz', '')), original[side])):
                raise ValueError('URDF/MJCF base source mismatch: ' + name)
            origins.append((side, origin))

    # Keep the first applied vertical translation as provenance. Reapplying
    # the same absolute recipe should not rewrite it as a zero-height move.
    previous = metadata.get('base_height_alignment')
    unchanged = (isinstance(previous, dict)
                 and previous.get('table_upper_surface_world_z_m') == top_z
                 and previous.get('target_world_positions_m') == target
                 and original == target)
    record = previous if unchanged else {
        'notice': 'Temporary simulation mounts; no hardware stand dimensions assumed',
        'installation_plane_definition': 'z=0 of each fixed AR5 base frame / world_mount_fixed origin',
        'source_table_geom': 'temporary_table_top',
        'table_center_world_xyz_m': center,
        'table_half_size_xyz_m': half_size,
        'table_upper_surface_world_z_m': top_z,
        'source_world_positions_m': original,
        'target_world_positions_m': target,
        'translations_world_m': {
            side: [0.0, 0.0, target[side][2] - original[side][2]] for side in sides},
        'separate_pedestal': 'none; existing AR5 base geometry stays rigid to its root',
    }
    for side, origin in origins:
        origin.set('xyz', _fmt(target[side]))
    for side in sides:
        bodies[side].set('pos', _fmt(target[side]))
        profile['base_world_xyz_m'][side] = target[side].copy()
    config['temporary_base_z_m'] = top_z
    config['temporary_table_top_z_m'] = top_z
    metadata['temporary_base_z_m'] = top_z
    metadata['base_height_alignment'] = record
    layout = metadata.setdefault('base_mount_layout', {})
    layout['world_positions_m'] = {side: target[side].copy() for side in sides}
    layout['midpoint_world_m'] = [(target['left'][i] + target['right'][i]) / 2 for i in range(3)]
    layout['horizontal_center_distance_m'] = math.hypot(
        target['left'][0] - target['right'][0], target['left'][1] - target['right'][1])
    layout['vertical_alignment_record'] = 'base_height_alignment'
    # Existing translations_world_m/source_horizontal_center_distance_m are
    # retained as the preceding horizontal-spacing recipe's provenance.
    return record
