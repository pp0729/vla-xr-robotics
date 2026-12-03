"""Apply selected RoboCasa object assets and an ALOHA-style floor to AR5 B.

The helper mutates an ElementTree MJCF root and copies only the selected
source files into ``output_model_dir``.  It does not load MuJoCo or change
the control code.  The bottle's existing physical geoms and inertial remain
authoritative; RoboCasa bottle meshes are visual only. The receiving tray
is five project-authored box primitives with matching visual twins.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import xml.etree.ElementTree as ET


BOTTLE_ID = 'objaverse/bottled_water/bottled_water_10'
PLATE_ID = 'objaverse/plate/plate_4'
RC_SOURCE = 'https://huggingface.co/datasets/robocasa/robocasa-assets'
ALOHA_SOURCE = 'https://github.com/google-deepmind/mujoco_menagerie/blob/main/aloha/scene.xml'


def _fmt(values):
    return ' '.join(f'{float(x):.17g}' for x in values)


def _vec(value, size=3):
    result = [float(x) for x in value.split()]
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError(f'Expected {size} finite numbers: {value}')
    return result


def _one(parent, tag, name):
    hits = [x for x in parent.iter(tag) if x.get('name') == name]
    if len(hits) != 1:
        raise ValueError(f'Expected one {tag} named {name}, found {len(hits)}')
    return hits[0]


def _safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ('', '.', '..') for p in path.parts):
        raise ValueError(f'Unsafe asset reference: {name}')
    return path


def _load_source(source_root: Path, model_id: str):
    folder = source_root / model_id
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    source = ET.parse(folder / 'model.xml').getroot()
    bbox = _one(source, 'geom', 'reg_bbox')
    center = _vec(bbox.get('pos'))
    half = _vec(bbox.get('size'))
    if any(x <= 0 for x in half):
        raise ValueError(f'Invalid source bounding box for {model_id}')
    return folder, source, center, half


def _copy_asset(source_folder: Path, output_model_dir: Path, asset_id: str,
                relative: str, hashes: dict[str, str]):
    rel = _safe_relative(relative)
    source = source_folder.joinpath(*rel.parts)
    target_rel = PurePosixPath('assets/robocasa') / asset_id / rel
    target = output_model_dir.joinpath(*target_rel.parts)
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError(f'Copied asset hash mismatch: {relative}')
    hashes[str(target_rel)] = digest
    return str(target_rel)


def _add_visual_assets(asset: ET.Element, source: ET.Element,
                       source_folder: Path, output_model_dir: Path,
                       asset_id: str, prefix: str,
                       keep_collision_meshes: bool, hashes: dict[str, str]):
    mesh_map = {}
    source_meshes = source.findall('asset/mesh')
    for index, original in enumerate(source_meshes):
        mesh_file = original.get('file')
        if not mesh_file:
            raise ValueError(f'Missing source mesh file in {asset_id}')
        if not keep_collision_meshes and not mesh_file.startswith('visual/'):
            continue
        name = f'{prefix}_mesh_{index:02d}'
        attrs = dict(original.attrib)
        attrs['name'] = name
        attrs['file'] = _copy_asset(source_folder, output_model_dir, asset_id,
                                    mesh_file, hashes)
        ET.SubElement(asset, 'mesh', attrs)
        mesh_map[original.get('name')] = name
    texture_map = {}
    for index, original in enumerate(source.findall('asset/texture')):
        attrs = dict(original.attrib)
        old_name = attrs.get('name')
        texture_file = attrs.get('file')
        if not old_name or not texture_file:
            raise ValueError(f'Unexpected source texture in {asset_id}')
        attrs['name'] = f'{prefix}_texture_{index:02d}'
        attrs['file'] = _copy_asset(source_folder, output_model_dir, asset_id,
                                    texture_file, hashes)
        ET.SubElement(asset, 'texture', attrs)
        texture_map[old_name] = attrs['name']
    material_map = {}
    for index, original in enumerate(source.findall('asset/material')):
        attrs = dict(original.attrib)
        old_name = attrs.get('name')
        if not old_name:
            raise ValueError(f'Unnamed source material in {asset_id}')
        attrs['name'] = f'{prefix}_material_{index:02d}'
        if attrs.get('texture'):
            attrs['texture'] = texture_map[attrs['texture']]
        ET.SubElement(asset, 'material', attrs)
        material_map[old_name] = attrs['name']
    # MuJoCo's OBJ loader may consult the sidecar MTL and its texture even
    # though the MJCF also explicitly names a material.  Keep those files.
    visual = source_folder / 'visual'
    for sidecar in sorted(visual.iterdir()):
        if sidecar.suffix.lower() in ('.mtl', '.jpeg', '.jpg'):
            _copy_asset(source_folder, output_model_dir, asset_id,
                        'visual/' + sidecar.name, hashes)
    _copy_asset(source_folder, output_model_dir, asset_id, 'model.xml', hashes)
    if (source_folder / 'info.json').is_file():
        _copy_asset(source_folder, output_model_dir, asset_id, 'info.json', hashes)
    return mesh_map, material_map


def _visual_geoms(source: ET.Element):
    return [g for g in source.findall('.//worldbody//geom')
            if g.get('type') == 'mesh' and g.get('contype') == '0'
            and g.get('conaffinity') == '0' and g.get('group') == '1']


def _source_collision_geoms(source: ET.Element):
    return [g for g in source.findall('.//worldbody//geom')
            if g.get('type') == 'mesh' and
            (g.get('class') == 'collision' or g.get('group') == '0')]


def _bottle_visual(xml_root: ET.Element, asset: ET.Element,
                   output_model_dir: Path, source_root: Path,
                   config: dict, hashes: dict[str, str]):
    source_folder, source, bbox_center, bbox_half = _load_source(source_root, BOTTLE_ID)
    bottle = _one(xml_root, 'body', 'sealed_500ml_bottle')
    physical = [_one(bottle, 'geom', name)
                for name in ('bottle_body', 'bottle_neck', 'bottle_cap')]
    if not all(g.get('type') == 'cylinder' and g.get('group') == '0' for g in physical):
        raise ValueError('The existing three physical bottle cylinders must be preserved')
    before = {g.get('name'): dict(g.attrib) for g in physical}
    old_visual = [g for g in bottle.findall('geom') if
                  g.get('name') in ('bottle_body_visual', 'bottle_neck_visual', 'bottle_cap_visual')]
    if len(old_visual) != 3:
        raise ValueError('Expected the three old bottle visual twins')
    for g in old_visual:
        bottle.remove(g)

    mesh_map, material_map = _add_visual_assets(
        asset, source, source_folder, output_model_dir, 'bottled_water_10',
        'rc_bottle', False, hashes)
    body_radius = float(config['bottle']['radius_m'])
    old_min = min(_vec(g.get('pos'))[2] - _vec(g.get('size'), 2)[1] for g in physical)
    old_max = max(_vec(g.get('pos'))[2] + _vec(g.get('size'), 2)[1] for g in physical)
    target_dim = [2 * body_radius, 2 * body_radius, old_max - old_min]
    source_dim = [2 * h for h in bbox_half]
    factors = [target_dim[i] / source_dim[i] for i in range(3)]
    target_center = [0., 0., (old_min + old_max) / 2]
    offset = [target_center[i] - bbox_center[i] * factors[i] for i in range(3)]
    visual_geoms = _visual_geoms(source)
    if len(visual_geoms) != 2:
        raise ValueError('Expected two visual meshes in selected water bottle')
    for index, original in enumerate(visual_geoms):
        old_mesh = original.get('mesh')
        original_asset = next(m for m in source.findall('asset/mesh') if m.get('name') == old_mesh)
        base_scale = _vec(original_asset.get('scale'))
        target_scale = [base_scale[i] * factors[i] for i in range(3)]
        added_asset = next(m for m in asset.findall('mesh') if m.get('name') == mesh_map[old_mesh])
        added_asset.set('scale', _fmt(target_scale))
        attrs = {'name': f'bottle_robocasa_visual_{index}', 'type': 'mesh',
                 'mesh': mesh_map[old_mesh], 'pos': _fmt(offset),
                 'group': '1', 'contype': '0', 'conaffinity': '0'}
        if original.get('material'):
            attrs['material'] = material_map[original.get('material')]
        ET.SubElement(bottle, 'geom', attrs)
    if {g.get('name'): dict(g.attrib) for g in physical} != before:
        raise AssertionError('Bottle physical geoms changed unexpectedly')
    return {'model_id': BOTTLE_ID,
            'license': 'Dataset page: CC BY 4.0; per-object Objaverse license not separately supplied',
            'source_bbox_xyz_m': source_dim, 'target_visual_bbox_xyz_m': target_dim,
            'visual_scale_factors_xyz': factors, 'visual_geom_offset_xyz_m': offset,
            'physical_collision': 'unchanged bottle_body/bottle_neck/bottle_cap cylinders',
            'physical_mass_kg': float(config['bottle']['mass_kg']),
            'physical_friction': list(config['bottle']['friction'])}


def _plate(xml_root: ET.Element, asset: ET.Element,
           output_model_dir: Path, source_root: Path,
           config: dict, hashes: dict[str, str]):
    from ar5_b_tray_build import apply_square_tray
    return apply_square_tray(xml_root, config)


def _checker_floor(xml_root: ET.Element):
    asset = xml_root.find('asset')
    world = xml_root.find('worldbody')
    if asset is None or world is None:
        raise ValueError('MJCF requires asset and worldbody')
    if any(g.get('type') == 'plane' for g in world.findall('geom')):
        raise ValueError('Refusing a duplicate world ground plane')
    ET.SubElement(asset, 'texture', {
        'name': 'ar5_aloha_style_checker_texture', 'type': '2d',
        'builtin': 'checker', 'mark': 'edge',
        'rgb1': '0.2 0.3 0.4', 'rgb2': '0.1 0.2 0.3',
        'markrgb': '0.8 0.8 0.8', 'width': '300', 'height': '300',
    })
    ET.SubElement(asset, 'material', {
        'name': 'ar5_aloha_style_checker_material',
        'texture': 'ar5_aloha_style_checker_texture', 'texuniform': 'true',
        'texrepeat': '5 5', 'reflectance': '0.2',
    })
    ET.SubElement(world, 'geom', {
        'name': 'separate_checker_floor', 'type': 'plane',
        'size': '2 2 .05', 'pos': '0 0 -.005',
        'material': 'ar5_aloha_style_checker_material',
        'contype': '1', 'conaffinity': '1',
    })
    return {'reference': ALOHA_SOURCE, 'reference_license': 'BSD 3-Clause, aloha/ directory',
            'plane_top_z_m': -0.005, 'size_xy_m': [4., 4.], 'texrepeat': [5, 5],
            'separate_from_table': True}


def add_b_assets(xml_root: ET.Element, output_model_dir: Path,
                 source_root: Path, config: dict) -> dict:
    """Mutate only B's MJCF tree; copy selected assets; return provenance metadata.

    ``xml_root`` should be a parsed copy of complete A's scene.  The output
    directory should exist and be distinct from A; existing resource paths
    are never overwritten.  This function must be called before writing
    B's scene XML and computing integrity hashes.
    """
    output_model_dir = Path(output_model_dir)
    source_root = Path(source_root)
    if not output_model_dir.is_dir():
        raise FileNotFoundError(output_model_dir)
    asset = xml_root.find('asset')
    if asset is None:
        raise ValueError('MJCF asset element missing')
    provenance = json.loads((source_root / 'PROVENANCE.json').read_text())
    if provenance.get('source_commit') != '1b92c3d02ca4354984fec961357db0bff7b32166':
        raise ValueError('RoboCasa selected source revision mismatch')
    if float(config['bottle']['mass_kg']) != 0.53:
        raise ValueError('B must preserve the successful 0.53 kg bottle mass')
    copied_sha256 = {}
    manifest_source = source_root / 'PROVENANCE.json'
    manifest_target_rel = PurePosixPath('assets/robocasa/PROVENANCE.json')
    manifest_target = output_model_dir.joinpath(*manifest_target_rel.parts)
    if manifest_target.exists():
        raise FileExistsError(manifest_target)
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_source, manifest_target)
    copied_sha256[str(manifest_target_rel)] = hashlib.sha256(manifest_target.read_bytes()).hexdigest()
    bottle = _bottle_visual(xml_root, asset, output_model_dir,
                            source_root, config, copied_sha256)
    plate = _plate(xml_root, asset, output_model_dir,
                   source_root, config, copied_sha256)
    floor = _checker_floor(xml_root)
    return {
        'source_dataset': RC_SOURCE,
        'source_zip_commit': provenance['source_commit'],
        'source_zip_lfs_etag_not_locally_verified': provenance['zip_lfs_etag_unverified_full_download_sha256'],
        'source_license': provenance['license'],
        'source_provenance_manifest': str(manifest_target_rel),
        'object_info_json': {
            'bottle': (source_root / BOTTLE_ID / 'info.json').is_file(),
            'plate': (source_root / PLATE_ID / 'info.json').is_file(),
        },
        'bottle': bottle,
        'plate': plate,
        'checker_floor': floor,
        'copied_resource_sha256': copied_sha256,
    }
