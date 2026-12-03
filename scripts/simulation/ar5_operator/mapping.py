"""Explicit SDK-to-station mapping, separate from the generated robot model.

The SDK's reported physical axes are not independently calibrated here.  The
fixed rotation is the checked-in official XRoboToolkit sample convention;
only an explicit, validated horizontal yaw calibration may augment it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _rotation(array, label):
    value = np.asarray(array, dtype=float)
    if (value.shape != (3, 3) or not np.isfinite(value).all() or
            not np.allclose(value.T @ value, np.eye(3), atol=1e-12) or
            not np.isclose(np.linalg.det(value), 1.0, atol=1e-12)):
        raise ValueError(f'{label} must be a proper 3D rotation')
    return value


def _vec3(value, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{label} must be three finite numbers')
    return result


def _positive(value, label):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{label} must be positive and finite')
    return result


def _near(actual, expected, label, atol=1e-9):
    if not np.allclose(actual, expected, rtol=0.0, atol=atol):
        raise ValueError(f'mapping {label} differs from the active scene')


@dataclass(frozen=True)
class OperatorMapping:
    """A fixed SO(3) map plus a yaw set only by explicit calibration."""

    fixed: np.ndarray
    yaw_rad: float
    translation_gain: float
    rotation_gain: float
    profile_sha256: str
    scene_sha256: str
    scene_config_sha256: str
    profile_path: str
    verified: bool = False
    calibration_path: str | None = None

    @property
    def station_from_sdk(self):
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return yaw @ self.fixed

    def snapshot(self):
        return {
            'schema': 1,
            'profile_path': self.profile_path,
            'profile_sha256': self.profile_sha256,
            'scene_sha256': self.scene_sha256,
            'scene_config_sha256': self.scene_config_sha256,
            'sdk_pose_order': 'x y z qx qy qz qw',
            'sdk_position_unit_assumption': 'metres; native SDK axes not independently calibrated',
            'station_axes': '+X forward, +Y left, +Z up',
            'fixed_station_from_sdk': self.fixed.tolist(),
            'horizontal_correction_yaw_rad': self.yaw_rad,
            'effective_station_from_sdk': self.station_from_sdk.tolist(),
            'translation_gain_m_per_m': self.translation_gain,
            'rotation_gain_rad_per_rad': self.rotation_gain,
            'verified_by_user_directions': self.verified,
            'calibration_path': self.calibration_path,
        }

    def with_calibration(self, yaw_rad, calibration_path):
        yaw = float(yaw_rad)
        if not math.isfinite(yaw) or abs(yaw) > math.pi:
            raise ValueError('calibrated yaw must be finite and within [-pi, pi]')
        return replace(self, yaw_rad=yaw, verified=True,
                       calibration_path=str(calibration_path))


def _validate_scene(profile, scene):
    """Bind the operator map to the actual pick scene, not a stale layout."""
    metadata = scene.metadata
    if (profile['left_controller_to_arm'] != 'left' or
            profile['right_controller_to_arm'] != 'right'):
        raise ValueError('operator mapping must preserve same-side controller identity')
    for side in ('left', 'right'):
        if profile['tcp_frames'][side] != scene.flange_names[side]:
            raise ValueError(f'{side} TCP frame differs from active scene')
        base = scene.model.body(scene.config[side + '_robot_name'] + '_base')
        _near(base.pos, profile['base_world_xyz_m'][side], side + ' base position')
        _near(base.quat, profile['base_world_quat_wxyz'][side], side + ' base quaternion')
    _near(metadata['gripper_mount_rpy_rad'],
          profile['flange_to_omni_base_rpy_rad'], 'flange mount rpy')
    _near(profile['flange_to_omni_base_xyz_m'], [0, 0, 0],
          'flange mount translation (current metadata specifies zero)')
    _near(metadata['tcp_in_gripper_base_m'],
          profile['omni_base_to_tcp_xyz_m'], 'gripper TCP translation')
    _near(profile['omni_base_to_tcp_rpy_rad'], [0, 0, 0],
          'TCP rpy (current metadata specifies zero)')
    if (metadata.get('temporary_base_y_m') != abs(profile['base_world_xyz_m']['left'][1]) or
            metadata.get('temporary_base_z_m') != profile['base_world_xyz_m']['left'][2]):
        raise ValueError('mapping base placement differs from active scene metadata')


def load_baseline(profile_path, scene):
    path = Path(profile_path).resolve()
    raw = path.read_bytes()
    profile = json.loads(raw)
    if profile.get('schema') != 1:
        raise ValueError('unsupported operator mapping schema')
    fixed = _rotation(profile['station_from_sdk_fixed'], 'station_from_sdk_fixed')
    _near(fixed, R_HEADSET_TO_WORLD, 'official fixed rotation', atol=0.0)
    yaw = float(profile['horizontal_correction_yaw_rad'])
    if not math.isfinite(yaw) or abs(yaw) > math.pi:
        raise ValueError('baseline horizontal yaw must be finite within [-pi, pi]')
    _validate_scene(profile, scene)
    mapping = OperatorMapping(
        fixed=fixed, yaw_rad=yaw,
        translation_gain=_positive(profile['translation_gain_m_per_m'], 'translation gain'),
        rotation_gain=_positive(profile['rotation_gain_rad_per_rad'], 'rotation gain'),
        profile_sha256=_digest(raw), scene_sha256=scene.metadata['scene_sha256'],
        scene_config_sha256=scene.metadata['config_sha256'],
        profile_path=str(path))
    _rotation(mapping.station_from_sdk, 'effective station_from_sdk')
    return mapping


def from_snapshot(baseline, snapshot, *, strict_profile=False):
    """Recover the exact recorded map, including its yaw and both gains.

    A replay may outlive edits to the operator mapping profile.  Its full
    saved rotation/gains remain authoritative when the robot scene and fixed
    SDK axis convention still match.  Live active calibration loading keeps
    the stricter profile hash check so changed gains require revalidation.
    """
    if snapshot.get('schema') != 1:
        raise ValueError('unsupported recorded mapping schema')
    recorded_profile_sha=snapshot.get('profile_sha256')
    if not isinstance(recorded_profile_sha,str) or not recorded_profile_sha:
        raise ValueError('recorded mapping has no profile hash')
    if strict_profile and recorded_profile_sha != baseline.profile_sha256:
        raise ValueError('recorded mapping binding mismatch: profile_sha256')
    for key, expected in (
            ('scene_sha256', baseline.scene_sha256),
            ('scene_config_sha256', baseline.scene_config_sha256)):
        if snapshot.get(key) != expected:
            raise ValueError('recorded mapping binding mismatch: ' + key)
    _near(snapshot['fixed_station_from_sdk'], baseline.fixed,
          'recorded fixed rotation', atol=0.0)
    yaw = float(snapshot['horizontal_correction_yaw_rad'])
    if not math.isfinite(yaw) or abs(yaw) > math.pi:
        raise ValueError('invalid recorded horizontal yaw')
    result = replace(
        baseline, yaw_rad=yaw,
        translation_gain=_positive(snapshot['translation_gain_m_per_m'], 'recorded translation gain'),
        rotation_gain=_positive(snapshot['rotation_gain_rad_per_rad'], 'recorded rotation gain'),
        profile_sha256=recorded_profile_sha,
        profile_path=str(snapshot.get('profile_path') or baseline.profile_path),
        verified=bool(snapshot.get('verified_by_user_directions', False)),
        calibration_path=snapshot.get('calibration_path'))
    _near(snapshot['effective_station_from_sdk'], result.station_from_sdk,
          'recorded effective rotation')
    return result


def load_active(baseline, path):
    active_path = Path(path)
    if not active_path.is_file():
        return baseline
    record = json.loads(active_path.read_text(encoding='utf-8'))
    mapping = from_snapshot(baseline, record['mapping'], strict_profile=True)
    if not mapping.verified:
        raise ValueError('active mapping was not direction-validated')
    return mapping
