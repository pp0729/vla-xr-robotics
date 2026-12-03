"""Independent literal SDK-axis fixtures for the AR5 operator mapping.

The expected signs are written explicitly from the station convention.  This
test deliberately does not synthesize inputs by applying the inverse of the
mapping under test.  It has no SDK, MuJoCo, or physical robot side effects.
"""
import math
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar5_operator.calibration import DirectionCalibrator
from ar5_operator.controller import ArmState,DualOperator
from ar5_operator.frames import RelativeReference, matrix, read_hand
from ar5_operator.mapping import OperatorMapping,from_snapshot


def axis_rotation(axis, angle):
    """Analytic reference matrix independent of the production quaternion path."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1-c
    return np.array([[c+x*x*C, x*y*C-z*s, x*z*C+y*s],
                     [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
                     [z*x*C-y*s, z*y*C+x*s, c+z*z*C]])


def sdk_pose(xyz, axis=None, degrees=0):
    if axis is None:
        return [*xyz, 0.0, 0.0, 0.0, 1.0]
    magnitude = math.sqrt(sum(value*value for value in axis))
    scalar = math.sin(math.radians(degrees)/2)/magnitude
    return [*xyz, *(value*scalar for value in axis),
            math.cos(math.radians(degrees)/2)]


def fixture_mapping(yaw=0.0, translation_gain=.5, rotation_gain=1.0):
    return OperatorMapping(
        fixed=np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]]),
        yaw_rad=yaw, translation_gain=translation_gain,
        rotation_gain=rotation_gain, profile_sha256='fixture',
        scene_sha256='fixture', scene_config_sha256='fixture',
        profile_path='literal fixture')


def test_six_translation_signs():
    mapping = fixture_mapping()
    origin = read_hand(sdk_pose([0, 0, 0]), mapping)
    target = matrix([.43, .18, .56], [1., 0., 0., 0.])
    reference = RelativeReference(origin, target)
    # These literal SDK displacements encode the known fixed-axis convention:
    # SDK -Z=station forward, SDK +X=station right, SDK +Y=station up.
    cases = [([0, 0, -.10], [.05, 0, 0]),
             ([0, 0, +.10], [-.05, 0, 0]),
             ([+.10, 0, 0], [0, -.05, 0]),
             ([-.10, 0, 0], [0, +.05, 0]),
             ([0, +.10, 0], [0, 0, +.05]),
             ([0, -.10, 0], [0, 0, -.05])]
    for sdk_xyz, expected in cases:
        hand = read_hand(sdk_pose(sdk_xyz), mapping)
        request = reference.request(hand, mapping.translation_gain,
                                    mapping.rotation_gain)
        np.testing.assert_allclose(request[:3,3]-target[:3,3], expected,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(request[:3,:3], np.eye(3), atol=1e-12, rtol=0)


def test_wrist_sign_gain_and_tcp_pivot():
    mapping = fixture_mapping(rotation_gain=.5)
    origin = read_hand(sdk_pose([0,0,0]), mapping)
    initial = np.eye(4)
    initial[:3,:3] = axis_rotation([0,1,0], math.radians(10))
    initial[:3,3] = [.47, .20, .54]
    reference = RelativeReference(origin, initial)
    # Expected world axes are literal: SDK +X -> world -Y;
    # SDK +Y -> world +Z; SDK +Z -> world -X.
    for sdk_axis, world_axis in (([1,0,0], [0,-1,0]),
                                 ([0,1,0], [0,0,1]),
                                 ([0,0,1], [-1,0,0])):
        for direction in (-1, 1):
            hand = read_hand(sdk_pose([0,0,0], sdk_axis, 30*direction), mapping)
            request = reference.request(hand, mapping.translation_gain,
                                        mapping.rotation_gain)
            expected = axis_rotation(world_axis, math.radians(15*direction)) @ initial[:3,:3]
            np.testing.assert_allclose(request[:3,:3], expected, atol=1e-10, rtol=0)
            np.testing.assert_allclose(request[:3,3], initial[:3,3], atol=1e-12, rtol=0)


def test_yaw_applies_to_position_and_orientation():
    mapping = fixture_mapping(yaw=math.pi/2)
    np.testing.assert_allclose(mapping.station_from_sdk.T @ mapping.station_from_sdk,
                               np.eye(3), atol=1e-12, rtol=0)
    assert abs(np.linalg.det(mapping.station_from_sdk)-1) < 1e-12
    np.testing.assert_allclose(read_hand(sdk_pose([0,0,-.10]),mapping).xyz_world_m,
                               [0,.10,0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(read_hand(sdk_pose([.10,0,0]),mapping).xyz_world_m,
                               [.10,0,0], atol=1e-12, rtol=0)
    hand = read_hand(sdk_pose([0,0,0], [0,0,1], 30), mapping)
    np.testing.assert_allclose(matrix([0,0,0],hand.quat_world_wxyz)[:3,:3],
                               axis_rotation([0,-1,0], math.radians(30)),
                               atol=1e-10, rtol=0)


def test_release_regrip_reanchors_without_jump():
    mapping = fixture_mapping()
    first = read_hand(sdk_pose([0,0,0]),mapping)
    first_tcp = matrix([.45,.20,.55],[1.,0.,0.,0.])
    old_reference = RelativeReference(first,first_tcp)
    moved = read_hand(sdk_pose([0,0,-.12]),mapping)
    assert old_reference.request(moved,.5)[0,3] > first_tcp[0,3]
    # The operator releases, repositions the hand and regrips.  A new
    # reference uses the measured TCP, not the old hand or target.
    new_hand = read_hand(sdk_pose([-.2,.1,.3],[0,1,0],25),mapping)
    actual_tcp = matrix([.485,.215,.548],[1.,0.,0.,0.])
    new_reference = RelativeReference(new_hand,actual_tcp)
    np.testing.assert_allclose(new_reference.request(new_hand,.5),actual_tcp,
                               atol=1e-12,rtol=0)


def _feed_stage(calibrator,index,delta,head_end=None):
    base = (index+1)*1_000_000_000
    now = (index+1)*5_000_000_000
    start=sdk_pose([0,0,0])
    end=sdk_pose(delta)
    head_start=sdk_pose([0,0,0])
    head_end=head_end or head_start
    def sample(stamp,grip,pose):
        return {'timestamp_ns':stamp,
                'left':{'grip':0.0,'trigger':0.0,'pose':None},
                'right':{'grip':grip,'trigger':0.0,'pose':pose}}
    calibrator.feed(sample(base,1.0,start),head_start,now)
    calibrator.feed(sample(base+10_000_000,1.0,end),head_end,now+10_000_000)
    calibrator.feed(sample(base+20_000_000,0.0,None),head_end,now+20_000_000)


def test_calibration_uses_independent_moves_and_rejects_turn():
    mapping = fixture_mapping()
    calibrator=DirectionCalibrator(mapping,.9)
    calibrator.start()
    # Literal raw SDK vectors for a +20-degree correction.  Right and up
    # are not used to fit yaw and must validate the result independently.
    _feed_stage(calibrator,0,[+.0342020143,0,-.0939692621])
    _feed_stage(calibrator,1,[+.0939692621,0,+.0342020143])
    _feed_stage(calibrator,2,[0,+.10,0])
    assert calibrator.result is not None
    assert abs(calibrator.result['horizontal_correction_yaw_rad']-math.radians(20))<1e-8
    assert max(calibrator.result['validation_direction_error_rad'].values())<1e-8
    contradictory=DirectionCalibrator(mapping,.9)
    contradictory.start()
    _feed_stage(contradictory,0,[+.0342020143,0,-.0939692621])
    _feed_stage(contradictory,1,[-.0939692621,0,-.0342020143])
    _feed_stage(contradictory,2,[0,+.10,0])
    assert contradictory.result is None and contradictory.stage_index==0
    turning=DirectionCalibrator(mapping,.9)
    turning.start()
    _feed_stage(turning,0,[0,0,-.10],sdk_pose([0,0,0],[0,0,1],20))
    assert turning.result is None and turning.stage_index==0
    assert 'head rotated' in turning.reason


def test_calibration_rejects_head_turn_that_returns():
    calibrator=DirectionCalibrator(fixture_mapping(),.9)
    calibrator.start()
    head_still=sdk_pose([0,0,0])
    head_turned=sdk_pose([0,0,0],[0,0,1],20)
    def sample(stamp,grip,pose):
        return {'timestamp_ns':stamp,
                'left':{'grip':0.0,'trigger':0.0,'pose':None},
                'right':{'grip':grip,'trigger':0.0,'pose':pose}}
    calibrator.feed(sample(1_000_000_000,1.0,sdk_pose([0,0,0])),
                    head_still,10_000_000_000)
    calibrator.feed(sample(1_010_000_000,1.0,sdk_pose([0,0,-.05])),
                    head_turned,10_010_000_000)
    # A later return to the initial headset orientation cannot validate the
    # rejected stage; every fresh sample is checked, not only endpoints.
    calibrator.feed(sample(1_020_000_000,0.0,None),
                    head_still,10_020_000_000)
    assert calibrator.result is None and calibrator.stage_index==0
    assert 'head rotated' in calibrator.reason


def test_recorded_mapping_survives_profile_gain_edit():
    current=fixture_mapping()
    recorded=replace(current,profile_sha256='old-profile',yaw_rad=.2,
                     translation_gain=.4,rotation_gain=.75)
    restored=from_snapshot(current,recorded.snapshot())
    assert restored.profile_sha256=='old-profile'
    assert abs(restored.yaw_rad-.2)<1e-12
    assert abs(restored.translation_gain-.4)<1e-12
    assert abs(restored.rotation_gain-.75)<1e-12
    try:
        from_snapshot(current,recorded.snapshot(),strict_profile=True)
    except ValueError as exc:
        assert 'profile_sha256' in str(exc)
    else:
        raise AssertionError('live active mapping must reject a profile edit')


def test_controller_consumes_nondefault_gains_in_free_and_clutch_paths():
    """Exercise the active controller update, with only IK/physics stubbed."""
    class Scene:
        mapping=fixture_mapping(translation_gain=.25,rotation_gain=.4)
        def flange(self,side):
            return matrix([.45,.20,.55],[1.,0.,0.,0.])
        def arm_ctrl(self):
            return np.zeros(14)
        def arm_qpos(self):
            return np.zeros(14)
    operator=DualOperator.__new__(DualOperator)
    operator.scene=Scene()
    operator.config={'translation_scale':.5,'sim_gravity_feedforward':False,
                     'sample_translation_jump_m':.12,
                     'sample_rotation_jump_rad':.8,
                     'ik_position_tolerance_m':.005,
                     'ik_rotation_tolerance_rad':math.radians(3)}
    operator.arm={side:ArmState(goal_q=np.zeros(7)) for side in ('left','right')}
    operator.predicted_brake_targets={side:None for side in ('left','right')}
    operator._fresh_goal_update={side:False for side in ('left','right')}
    operator._advance_request=lambda side,request,prior,plan_q:(
        request.copy(),np.zeros(14),{'status':'fixture'},
        {'status':'fixture'}, {})
    plan=np.zeros(14)
    operator._update_hand('left',sdk_pose([0,0,0]),True,plan)
    operator._update_hand('left',sdk_pose([0,0,-.10],[0,1,0],30),True,plan)
    state=operator.arm['left']
    np.testing.assert_allclose(state.raw_requested_pose[:3,3],
                               [.475,.20,.55],atol=1e-12,rtol=0)
    np.testing.assert_allclose(state.requested_pose[:3,:3],
                               axis_rotation([0,0,1],math.radians(12)),
                               atol=1e-10,rtol=0)
    # A clipped state switches components to an incremental clutch. Its next
    # hand increment must still use the profile gains, not config defaults.
    five=math.radians(5)/2
    state.constrained_pose=matrix([.48,.20,.55],
                                  [math.cos(five),0,0,math.sin(five)])
    state.position_incremental_clutch=True
    state.rotation_incremental_clutch=True
    operator._update_hand('left',sdk_pose([0,0,-.12],[0,1,0],40),True,plan)
    np.testing.assert_allclose(state.requested_pose[:3,3],
                               [.485,.20,.55],atol=1e-12,rtol=0)
    np.testing.assert_allclose(state.requested_pose[:3,:3],
                               axis_rotation([0,0,1],math.radians(9)),
                               atol=1e-10,rtol=0)


def test_malformed_calibration_sample_is_rejected_without_exception():
    calibrator=DirectionCalibrator(fixture_mapping(),.9)
    calibrator.start()
    calibrator.feed({'timestamp_ns':1,
                     'left':{'grip':'invalid'},
                     'right':{'grip':1.0,'pose':sdk_pose([0,0,0])}},
                    sdk_pose([0,0,0]),1_000_000_000)
    assert calibrator.result is None
    assert 'left grip' in calibrator.reason


def test_calibration_hold_overrides_a_repeated_sdk_stamp():
    operator=DualOperator.__new__(DualOperator)
    operator.config={'sdk_stall_limit_s':.25}
    operator.last_stamp=1_000_000_000
    operator.stamp_changed_ns=10_000_000_000
    operator.cached_sample={'timestamp_ns':operator.last_stamp,
                            'left':{'grip':1.0,'pose':sdk_pose([0,0,0])},
                            'right':{'grip':1.0,'pose':sdk_pose([0,0,0])}}
    hold={'timestamp_ns':operator.last_stamp,'_force_input_hold':True,
          'left':{'grip':0.0,'pose':None},
          'right':{'grip':0.0,'pose':None}}
    valid,new,reason=operator._fresh_sample(hold,10_010_000_000)
    assert valid and not new and reason is None
    assert all(operator.cached_sample[side]['grip']==0.0 for side in ('left','right'))


def main():
    test_six_translation_signs()
    test_wrist_sign_gain_and_tcp_pivot()
    test_yaw_applies_to_position_and_orientation()
    test_release_regrip_reanchors_without_jump()
    test_calibration_uses_independent_moves_and_rejects_turn()
    test_calibration_rejects_head_turn_that_returns()
    test_recorded_mapping_survives_profile_gain_edit()
    test_controller_consumes_nondefault_gains_in_free_and_clutch_paths()
    test_malformed_calibration_sample_is_rejected_without_exception()
    test_calibration_hold_overrides_a_repeated_sdk_stamp()
    print('AR5 mapping math and calibration fixtures: PASS (synthetic only)')


if __name__=='__main__':
    main()
