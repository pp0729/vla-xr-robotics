"""B-only shallow square tray; primitives shared by visual and contact twins.

Project simulation geometry, not a manufacturer asset. The floor height is
the previous B RoboCasa plate's measured central collision support height.
The receiving_plate body origin and XY placement interface are retained.
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET


TRAY_DEFAULTS = {
    'kind': 'shallow_square_tray',
    'inner_size_xy_m': [0.160, 0.160],
    'wall_height_m': 0.004,
    'wall_thickness_m': 0.002,
    'floor_top_local_z_m': 0.0081597961697409,
    'floor_bottom_local_z_m': 0.0,
    'support_geom_names': ['plate_floor_collision'],
}


def _fmt(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def apply_square_tray(xml_root, config):
    """Replace only receiving_plate geoms and now-unused rc_plate assets."""
    matches = [b for b in xml_root.iter('body') if b.get('name') == 'receiving_plate']
    if len(matches) != 1:
        raise ValueError('Expected one fixed receiving_plate body')
    plate = matches[0]
    if plate.find('joint') is not None or plate.find('freejoint') is not None:
        raise ValueError('Adjustable tray must remain fixed to world')
    previous = config['plate']
    settings = copy.deepcopy(TRAY_DEFAULTS)
    if previous.get('kind') == settings['kind']:
        settings.update({key: copy.deepcopy(previous[key])
                         for key in TRAY_DEFAULTS if key in previous})
    settings['friction'] = list(previous['friction'])
    sx, sy = map(float, settings['inner_size_xy_m'])
    h, w = float(settings['wall_height_m']), float(settings['wall_thickness_m'])
    z0, z1 = float(settings['floor_bottom_local_z_m']), float(settings['floor_top_local_z_m'])
    if not all(math.isfinite(v) for v in (sx, sy, h, w, z0, z1)) or min(sx, sy, h, w, z1-z0) <= 0:
        raise ValueError('Invalid finite tray dimensions')
    if settings['support_geom_names'] != ['plate_floor_collision']:
        raise ValueError('Tray support must refer to its horizontal floor')
    removed = []
    for geom in list(plate.findall('geom')):
        if not geom.get('name', '').startswith('plate_'):
            raise ValueError('Unrecognized receiving_plate geom; refuse broad replacement')
        removed.append(geom.get('name'))
        plate.remove(geom)
    # The retired resource files remain on disk for provenance and rollback.
    # They no longer participate in the compiled model.
    asset = xml_root.find('asset')
    if asset is not None:
        for item in list(asset):
            if item.get('name', '').startswith('rc_plate_'):
                asset.remove(item)
    ox, oy = sx/2+w, sy/2+w
    parts = [('floor', (0, 0, (z0+z1)/2), (ox, oy, (z1-z0)/2))]
    for sign, label in ((-1, 'minus'), (1, 'plus')):
        parts.append(('edge_x_'+label, (sign*(sx/2+w/2), 0, z1+h/2), (w/2, oy, h/2)))
        # Shorter Y walls abut X walls; corners do not have duplicate volumes.
        parts.append(('edge_y_'+label, (0, sign*(sy/2+w/2), z1+h/2), (sx/2, w/2, h/2)))
    collision_names = []
    for label, pos, size in parts:
        name = 'plate_'+label+'_collision'
        collision_names.append(name)
        geometry = {'type': 'box', 'pos': _fmt(pos), 'size': _fmt(size)}
        ET.SubElement(plate, 'geom', name=name, **geometry, group='0',
                      contype='1', conaffinity='1', friction=_fmt(settings['friction']),
                      rgba='.8 .8 .73 1')
        ET.SubElement(plate, 'geom', name='plate_'+label+'_visual', **geometry,
                      group='1', contype='0', conaffinity='0', mass='0',
                      rgba='.78 .80 .77 1')
    config['plate'] = settings
    return {
        'model_id': 'project/shallow_square_tray_v1',
        'source': 'project-authored MuJoCo box primitives; no external mesh',
        'inner_size_xy_m': [sx, sy], 'outer_size_xy_m': [2*ox, 2*oy],
        'floor_bottom_local_z_m': z0, 'floor_top_local_z_m': z1,
        'floor_thickness_m': z1-z0, 'wall_height_above_floor_m': h,
        'wall_thickness_m': w, 'collision_geom_names': collision_names,
        'support_geom_names': settings['support_geom_names'],
        'edge_geom_names': collision_names[1:],
        'collision_friction': settings['friction'],
        'visual_collision_match': 'five identical box twins; visual twins mass=0 and collision disabled',
        'support_height_source': 'old B plate central collision ray: world Z=0.3881597961697409 m at body Z=0.38 m',
        'center_definition': 'XY center of horizontal inner floor; existing body origin Z retained',
        'fixed_body': True, 'removed_geom_names': removed,
        'bottle_upright_full_footprint_center_half_range_xy_m': [
            sx/2-float(config['bottle']['radius_m']), sy/2-float(config['bottle']['radius_m'])],
    }
