"""The official relative XR mapping, with explicit coordinate conventions."""
from dataclasses import dataclass

import meshcat.transformations as tf
import numpy as np

from xrobotoolkit_teleop.utils.geometry import (
    R_HEADSET_TO_WORLD, apply_delta_pose, quat_diff_as_angle_axis,
)


@dataclass
class HandPose:
    xyz_world_m: np.ndarray
    quat_world_wxyz: np.ndarray


def read_hand(raw, mapping=None, *, strict_unit=True):
    """Map one SDK pose with a fixed SO(3) operator-to-station rotation.

    SDK quaternion arrives xyzw; all internal quaternions are wxyz.  Both
    translation and orientation use the same effective rotation.  A mapping
    object is supplied by the active scene; without one, preserve the pinned
    official fixed-axis convention for old replay/arm-only tests.
    """
    value = np.asarray(raw, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError('controller pose must have seven finite numbers')
    q = value[[6,3,4,5]]
    if not strict_unit:
        scale=float(np.max(np.abs(q)))
        if scale==0:
            raise ValueError('zero controller quaternion')
        q=q/scale
    norm = np.linalg.norm(q)
    if strict_unit and not .99 <= norm <= 1.01:
        raise ValueError('controller quaternion norm outside [0.99, 1.01]')
    rotation = R_HEADSET_TO_WORLD if mapping is None else mapping.station_from_sdk
    basis = np.eye(4)
    basis[:3,:3] = rotation
    basis_q = tf.quaternion_from_matrix(basis)
    q_world = tf.quaternion_multiply(
        tf.quaternion_multiply(basis_q,q/norm),tf.quaternion_conjugate(basis_q))
    q_world /= np.linalg.norm(q_world)
    return HandPose(rotation@value[:3],q_world)


def matrix(xyz, quat_wxyz):
    result = tf.quaternion_matrix(quat_wxyz)
    result[:3,3] = xyz
    return result


def quaternion(transform):
    q = tf.quaternion_from_matrix(transform)
    return q/np.linalg.norm(q)


def pose_error(actual, target):
    position = float(np.linalg.norm(actual[:3,3]-target[:3,3]))
    angle = float(np.linalg.norm(quat_diff_as_angle_axis(quaternion(actual),quaternion(target))))
    return position,angle


def interpolate(first, second, fraction):
    p = first[:3,3]+fraction*(second[:3,3]-first[:3,3])
    q1,q2 = quaternion(first),quaternion(second)
    delta = quat_diff_as_angle_axis(q1,q2)*fraction
    _,q = apply_delta_pose(first[:3,3].copy(),q1,np.zeros(3),delta)
    return matrix(p,q)


@dataclass
class RelativeReference:
    hand: HandPose
    flange_world: np.ndarray

    def request(self, hand, translation_scale, rotation_scale=1.0):
        """World-relative pose about the measured TCP at grip takeover.

        The angle-axis rotation difference is scaled in radians before
        conversion back to a unit quaternion by apply_delta_pose.  Neither
        rotation matrices nor quaternion components are scaled directly.
        """
        if not np.isfinite(translation_scale) or translation_scale <= 0:
            raise ValueError('translation gain must be positive and finite')
        if not np.isfinite(rotation_scale) or rotation_scale <= 0:
            raise ValueError('rotation gain must be positive and finite')
        delta_xyz = (hand.xyz_world_m-self.hand.xyz_world_m)*translation_scale
        delta_rot = quat_diff_as_angle_axis(self.hand.quat_world_wxyz,
                                            hand.quat_world_wxyz)*rotation_scale
        xyz,q = apply_delta_pose(self.flange_world[:3,3].copy(),
                                 quaternion(self.flange_world),delta_xyz,delta_rot)
        return matrix(xyz,q)
