"""Physical AR5 clutch-relative targets and measured ServoL following checks."""
import math

import numpy as np

from .frames import matrix, quaternion
from .left_live_sdk import SERVO_PERIOD_S, transform
from xrobotoolkit_teleop.utils.geometry import apply_delta_pose, quat_diff_as_angle_axis


class FollowDiscontinuity(RuntimeError):
    """End this clutch and take a new anchor after motion/input continuity is lost."""


# Source pose discontinuity thresholds, also used by check_ar5_mapping.py.
HAND_JUMP_M = .12
HAND_JUMP_RAD = .8
# Source-sample plausibility for the AR5 bottle station. These are input
# discontinuity screens, independent of the robot's execution/feedback limits.
HAND_RATE_M_S = 1.0
HAND_RATE_RAD_S = 5.0
HAND_NOISE_M = .003
HAND_NOISE_RAD = math.radians(1.5)
MAX_RATE_WINDOW_S = .060
OUTLIER_CONFIRM_S = .080
# Small static deviations are low-passed, with no spatial dead band. Timed
# Cartesian motion gets increasing bandwidth as the source motion speeds up.
FILTER_SLOW_HZ, FILTER_FAST_HZ = 3., 25.
FAST_TRANSLATION_M_S, FAST_ROTATION_RAD_S = .20, 1.20
# Distance from measured RT feedback, not distance per second. The XYZ
# values match the earlier physical tracker. These bounds cap each streamed
# command while retaining the full latest spatial intention for this clutch.
LEAD_M, ERROR_M = .008, .010
LEAD_RAD, ERROR_RAD = math.radians(4.), math.radians(5.)
PROGRESS_WINDOW_S = .4

# Host trajectory shaping for this pick-and-place station. Units are m/s,
# m/s², rad/s and rad/s². These do not represent controller safety ratings.
COMMAND_SPEED_M_S = .30
COMMAND_ACCEL_M_S2 = 3.
COMMAND_SPEED_RAD_S = math.radians(70.)
COMMAND_ACCEL_RAD_S2 = math.radians(500.)
# Limit outstanding displacement of the controlled point to 25 mm and
# orientation to seven degrees. Apply excess once to the paired anchor.
PENDING_DISTANCE_M = .025
PENDING_ANGLE_RAD = math.radians(7.)


def _trajectory_step(error, velocity, speed, acceleration, dt):
    """One bounded step in base coordinates toward the latest point or SO(3) goal."""
    distance = float(np.linalg.norm(error))
    if distance < 1e-12:
        return np.zeros(3)
    # Allow enough distance to brake if the latest goal remains fixed.
    # Discrete stopping distance sums the current step and all subsequent
    # steps at velocities v-a*dt, v-2a*dt, ... until the first zero.
    step_speed = acceleration * dt
    braking_steps = int((math.sqrt(1. + 8. * distance / (step_speed * dt)) - 1.) / 2.)
    stopping_speed = distance / ((braking_steps + 1) * dt) + .5 * braking_steps * step_speed
    desired = (min(speed, stopping_speed) / distance) * error
    change = desired - velocity
    change_norm = float(np.linalg.norm(change))
    if change_norm > acceleration * dt:
        change *= acceleration * dt / change_norm
    step = (velocity + change) * dt
    # With a sudden reversal or an explicit hold, braking along the old
    # velocity could advance away from the operator. Prefer holding now.
    squared = float(step @ step)
    projection = float(step @ error)
    if squared == 0. or projection <= 0.:
        return np.zeros(3)
    # At acute turns this ends the step at or before the closest point on
    # its ray to the current target. Honor the speed budget even after a short preceding interval.
    return step * min(1., projection / squared, speed * dt / math.sqrt(squared))


def _rigid(value, label):
    try:
        return transform(value)
    except (TypeError, ValueError) as exc:
        raise FollowDiscontinuity(f"invalid {label}") from exc


def _stamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise FollowDiscontinuity("invalid PICO source timestamp")
    return int(value)


def _pose_step(previous, current):
    distance = float(np.linalg.norm(current[:3, 3] - previous[:3, 3]))
    trace = np.sum(current[:3, :3] * previous[:3, :3])
    angle = math.acos(np.clip((trace - 1.) * .5, -1., 1.))
    return distance, angle


def _alpha(dt, speed, fast_speed):
    cutoff = FILTER_SLOW_HZ + (FILTER_FAST_HZ - FILTER_SLOW_HZ) * min(1., speed / fast_speed)
    return -math.expm1(-2. * math.pi * cutoff * dt)


def _filtered_pose(previous, raw, dt, distance, angle):
    xyz_fraction = _alpha(dt, distance / dt, FAST_TRANSLATION_M_S)
    rot_fraction = _alpha(dt, angle / dt, FAST_ROTATION_RAD_S)
    xyz = previous[:3, 3] + xyz_fraction * (raw[:3, 3] - previous[:3, 3])
    old_q, new_q = quaternion(previous), quaternion(raw)
    if old_q @ new_q < 0.:
        new_q = -new_q
    q = old_q + rot_fraction * (new_q - old_q)
    return matrix(xyz, q / np.linalg.norm(q))


def check_feedback(previous, measured, stamp, now, max_age):
    """Validate the receipt time and the previous accepted command against fresh RT."""
    if (not all(isinstance(x, (int, float, np.floating)) and math.isfinite(x)
                for x in (stamp, now, max_age))
            or max_age <= 0 or not 0 <= now - stamp <= max_age):
        raise FollowDiscontinuity("ServoL RT feedback unavailable or expired")
    prior = _rigid(previous, "previous ServoL command")
    actual = _rigid(measured, "RT flange")
    error_m = float(np.linalg.norm(prior[:3, 3] - actual[:3, 3]))
    relative = prior[:3, :3] @ actual[:3, :3].T
    error_rad = math.acos(np.clip((np.trace(relative) - 1.) * .5, -1., 1.))
    if error_m > ERROR_M + 1e-9 or error_rad > ERROR_RAD + 1e-9:
        raise FollowDiscontinuity(f"flange tracking error: {1000 * error_m:.1f} mm, "
                                  f"{math.degrees(error_rad):.2f} deg")
    return prior, actual


def _position_step(start, end, measured):
    """Clip the requested segment to a feedback-centred sphere; allow inward reversals."""
    offset = start - measured
    radius = max(LEAD_M, float(np.linalg.norm(offset)))
    if np.linalg.norm(end - measured) <= radius:
        return end
    step = end - start
    length = float(np.linalg.norm(step))
    if length < 1e-12:
        return start
    axis = step / length
    along = float(axis @ offset)
    radicand = radius**2 - float(offset @ offset) + along**2
    travel = max(0., math.sqrt(max(0., radicand)) - along)
    return start + min(length, travel) * axis


def _orientation_step(start, end, measured):
    """Clip the shortest quaternion arc to the measured angular error envelope."""
    start = start if start @ measured >= 0 else -start
    end = end if end @ start >= 0 else -end
    # Quaternion sphere angles are half the corresponding physical angles.
    cos_limit = min(math.cos(LEAD_RAD * .5), float(start @ measured))
    if abs(float(end @ measured)) >= cos_limit:
        return end
    along = float(np.clip(start @ end, -1., 1.))
    tangent = end - along * start
    sine = float(np.linalg.norm(tangent))
    if sine < 1e-10:
        return start
    tangent /= sine
    # At arc parameter t the dot product with measured is a*cos(t)+b*sin(t).
    # Its exit through cos_limit is the furthest permissible forward step.
    a, b = float(start @ measured), float(tangent @ measured)
    amplitude = math.hypot(a, b)
    boundary = math.atan2(b, a) + math.acos(np.clip(cos_limit / amplitude, -1., 1.))
    travel = max(0., min(math.atan2(sine, along), boundary))
    return math.cos(travel) * start + math.sin(travel) * tangent


def _grasp_command(previous, measured, goal, start_q, next_q, offset, max_step_m=math.inf):
    """Pace translation and rotation together so that the grasp point stays on its requested line."""
    start_center = previous[:3, 3] + previous[:3, :3] @ offset
    end_center = goal[:3, 3] + goal[:3, :3] @ offset
    if next_q @ start_q < 0:
        next_q = -next_q
    def at(fraction):
        # Normalized linear quaternion interpolation stays on the same short arc.
        q = start_q + fraction * (next_q - start_q)
        pose = matrix(start_center + fraction * (end_center - start_center), q)
        pose[:3, 3] -= pose[:3, :3] @ offset
        return pose

    actual_xyz = measured[:3, 3]
    radius = max(LEAD_M, np.linalg.norm(previous[:3, 3] - actual_xyz))
    def allowed(pose):
        return (np.linalg.norm(pose[:3, 3] - actual_xyz) <= radius
                and np.linalg.norm(pose[:3, 3] - previous[:3, 3]) <= max_step_m)

    end = at(1.)
    if allowed(end):
        return end
    # Rotation about a long tool can itself use the flange's entire position
    # allowance. Clipping only the flange XYZ here would move the TCP sideways.
    low, high = 0., 1.
    admissible = previous
    for _ in range(16):
        middle = (low + high) * .5
        candidate = at(middle)
        if allowed(candidate):
            low, admissible = middle, candidate
        else:
            high = middle
    return admissible


def _tracks_moving_xyz(origin, measured, old_lead, lead, old_goal, goal, radius):
    """Resolve a persistent lead only when the measured path follows both moving targets."""
    actual_travel = measured - origin
    command_travel = actual_travel + (lead - old_lead)
    hand_travel = goal - old_goal
    travel = float(np.linalg.norm(actual_travel))
    # A flange can precede a moving command by a nearly fixed tracking
    # offset. Judging only progress along that offset can report a false stall.
    # Require observable co-motion across the same window, and reject growth
    # in either the hand-to-flange or the command-to-flange error.
    tolerance = radius / 8
    if travel <= tolerance:
        return False
    for requested in (command_travel, hand_travel):
        distance = float(np.linalg.norm(requested))
        if (distance <= tolerance or actual_travel @ requested < .85 * travel * distance
                or np.linalg.norm(actual_travel - requested) > min(radius / 2, .35 * distance)):
            return False
    return (np.linalg.norm(lead) <= np.linalg.norm(old_lead) + tolerance
            and np.linalg.norm(goal - measured) <= np.linalg.norm(old_goal - origin) + tolerance)


def _check_progress(sample, lead, measured, radius, now, *, angular, goal=None):
    length = float(np.linalg.norm(lead))
    if length < .9 * radius:
        return None
    direction = lead / length
    if sample is not None:
        began, origin, old_lead, old_goal = sample
        old_direction = old_lead / np.linalg.norm(old_lead)
        if direction @ old_direction > .8:
            if now - began < PROGRESS_WINDOW_S:
                return sample
            motion = quat_diff_as_angle_axis(origin, measured) if angular else measured - origin
            if float(motion @ old_direction) < radius / 16 and (
                    angular or not _tracks_moving_xyz(origin, measured, old_lead, lead,
                                                      old_goal, goal, radius)):
                part = "rotation" if angular else "translation"
                raise FollowDiscontinuity(f"RT flange {part} not advancing toward submitted command")
    return (now, measured.copy(), lead.copy(), None if angular else goal.copy())


class HandFollow:
    """Relative 1:1 mapping. Inputs are HandPose values returned by read_hand()."""

    def __init__(self, hand_anchor, flange_anchor, base_from_station, *, lock_wrist=False, lock_pose=False,
                 grasp_center_m=(0., 0., 0.), stamp_ns=None, linear_speed_m_s=COMMAND_SPEED_M_S):
        if not math.isfinite(linear_speed_m_s) or not 0. < linear_speed_m_s <= COMMAND_SPEED_M_S:
            raise ValueError("invalid Cartesian follow speed")
        self.linear_speed_m_s = linear_speed_m_s
        self.pending_distance_m = PENDING_DISTANCE_M * (linear_speed_m_s / COMMAND_SPEED_M_S)
        basis = np.eye(4)
        basis[:3, :3] = np.asarray(base_from_station, dtype=float).reshape(3, 3)
        self.axes = _rigid(basis, "base-from-station rotation")[:3, :3].copy()
        self.offset = np.asarray(grasp_center_m, dtype=float).copy()
        if self.offset.shape != (3,) or not np.isfinite(self.offset).all():
            raise ValueError("invalid flange-local grasp center")
        self.use_grasp_center = bool(np.any(self.offset))
        self.timed_input = stamp_ns is not None
        self.input_event = None
        self.reanchor(hand_anchor, flange_anchor, lock_wrist=lock_wrist, lock_pose=lock_pose,
                      stamp_ns=stamp_ns)
        self.last_hand = self.anchor

    def reanchor(self, hand, flange, *, lock_wrist=False, lock_pose=False, stamp_ns=None):
        """Pair a fresh physical anchor and hand reference without resetting input continuity."""
        self.flange = _rigid(flange, "clutch anchor").copy()
        self.anchor = self._hand_pose(hand)
        self.filtered_hand = self.anchor.copy()
        self.pending_input = None
        if self.timed_input:
            self.last_stamp_ns = _stamp(stamp_ns)
        self.pose_locked = lock_pose
        self.wrist_locked = lock_wrist or lock_pose
        self.hand_xyz_anchor = self.anchor[:3, 3].copy()
        self.center_xyz_anchor = self.flange[:3, 3] + self.flange[:3, :3] @ self.offset
        self.hand_rot_anchor = self.anchor[:3, :3].copy()
        self.flange_rot_anchor = self.flange[:3, :3].copy()
        self.reset_progress()

    def reseed_flange(self, flange):
        """Move the provisional jaw-edge reference to the actual first RT command.

        All relative hand rotations left-multiply the flange anchor, so the
        correction between old and fresh flange orientations acts on the right.
        Preserve any lock/release transitions already observed during CAN.
        """
        fresh = _rigid(flange, "fresh RT flange").copy()
        correction = self.flange[:3, :3].T @ fresh[:3, :3]
        self.flange_rot_anchor = self.flange_rot_anchor @ correction
        self.center_xyz_anchor += (fresh[:3, 3] - self.flange[:3, 3]
                                   + (fresh[:3, :3] - self.flange[:3, :3]) @ self.offset)
        self.flange = fresh
        self.reset_progress()

    def reset_progress(self):
        """Discard stall timing after a within-clutch idle wrist transaction."""
        self.xyz_progress = self.rot_progress = None
        self.center_velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.backlog_stats = dict(trim_count=0, discarded_distance_m=0., discarded_angle_rad=0.)

    @staticmethod
    def _hand_pose(hand):
        xyz = np.asarray(hand.xyz_world_m, dtype=float)
        quat = np.asarray(hand.quat_world_wxyz, dtype=float)
        if (xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all()
                or not math.isclose(float(quat @ quat), 1., rel_tol=1e-5)):
            raise FollowDiscontinuity("invalid mapped PICO hand")
        return matrix(xyz, quat)

    def target(self, hand, *, lock_wrist=False, lock_pose=False, commanded=None, stamp_ns=None, parked=False):
        self.input_event = None
        raw = self._hand_pose(hand)
        prior = self.last_hand
        distance, angle = _pose_step(prior, raw)
        if distance > HAND_JUMP_M or angle > HAND_JUMP_RAD:
            raise FollowDiscontinuity(f"PICO pose jump: {1000 * distance:.1f} mm, "
                                      f"{math.degrees(angle):.1f} deg")
        wrist_hold = lock_pose or lock_wrist
        pose_press = lock_pose and not self.pose_locked
        if self.timed_input:
            stamp = _stamp(stamp_ns)
            dt = (stamp - self.last_stamp_ns) * 1e-9
            if dt <= 0.:
                raise FollowDiscontinuity("PICO source timestamp did not advance")
            self.last_stamp_ns = stamp
            self.last_hand = raw
            # RT already released for wrist CAN. Its I/O can span many source
            # frames. No parked motion is replayed: keep the submitted flange
            # and resume only after an explicit fresh physical and hand anchor.
            # A suspect pose first seen while active still needs resolution.
            if parked and self.pending_input is None:
                return _rigid(commanded, "parked handoff pose").copy()
            rate_window = min(dt, MAX_RATE_WINDOW_S)
            if self.pending_input is None and (distance > HAND_NOISE_M + HAND_RATE_M_S * rate_window
                                              or angle > HAND_NOISE_RAD + HAND_RATE_RAD_S * rate_window):
                self.pending_input = (stamp, prior.copy(), _rigid(commanded, "last submitted pose").copy())
                self.input_event = dict(action="hold", stamp_ns=stamp, dt_ms=1000. * dt,
                                        step_mm=1000. * distance, step_deg=math.degrees(angle))
            if self.pending_input is not None:
                start, trusted_pose, held = self.pending_input
                elapsed = (stamp - start) * 1e-9
                if elapsed >= OUTLIER_CONFIRM_S:
                    raise FollowDiscontinuity(
                        f"PICO pose outlier persisted for {1000. * elapsed:.0f} ms; release and regrip")
                if stamp > start:
                    return_m, return_rad = _pose_step(trusted_pose, raw)
                    if return_m <= .008 and return_rad <= math.radians(3.):
                        # Preserve the last submitted physical pose throughout the
                        # gap and discard any motion before the recovered sample.
                        self.reanchor(hand, held, lock_wrist=lock_wrist, lock_pose=lock_pose, stamp_ns=stamp)
                        self.input_event = dict(action="reanchored", stamp_ns=stamp, held_ms=1000. * elapsed)
                return held.copy()
            current = _filtered_pose(self.filtered_hand, raw, dt, distance, angle)
            # Never release a stored filter tail when an operator unlocks an axis.
            if lock_pose != self.pose_locked:
                current[:3, 3] = raw[:3, 3]
            if wrist_hold != self.wrist_locked or pose_press:
                current[:3, :3] = raw[:3, :3]
            self.filtered_hand = current
        else:
            # Existing offline callers without source timestamps use the original
            # spatial mapping. The hardware entry point always supplies a stamp.
            self.last_hand = current = raw
            if parked:
                return _rigid(commanded, "parked handoff pose").copy()
        goal = self.flange.copy()
        # Y freezes XYZ and rotation for a squeeze. X freezes rotation only.
        # On release, take the current hand as origin and discard all motion
        # made while that component was held.
        if pose_press or (wrist_hold and not self.wrist_locked):
            submitted = _rigid(commanded, "last submitted pose")
        if lock_pose != self.pose_locked:
            self.hand_xyz_anchor = current[:3, 3].copy()
            if pose_press:
                self.center_xyz_anchor = submitted[:3, 3] + submitted[:3, :3] @ self.offset
                self.xyz_progress = None
            self.pose_locked = lock_pose
        if wrist_hold != self.wrist_locked or pose_press:
            self.hand_rot_anchor = current[:3, :3].copy()
            if wrist_hold:
                # Freeze the most recently submitted orientation. An older,
                # unreached hand target must not continue rotating the wrist.
                self.flange_rot_anchor = submitted[:3, :3].copy()
                self.rot_progress = None
            self.wrist_locked = wrist_hold
        if wrist_hold:
            goal[:3, :3] = self.flange_rot_anchor
        else:
            delta = current[:3, :3] @ self.hand_rot_anchor.T
            goal[:3, :3] = self.axes @ delta @ self.axes.T @ self.flange_rot_anchor
        goal[:3, 3] = self.center_xyz_anchor - goal[:3, :3] @ self.offset
        if not lock_pose:
            goal[:3, 3] += self.axes @ (current[:3, 3] - self.hand_xyz_anchor)
        return goal

    def bound_backlog(self, goal, previous):
        """Limit unissued point/angle travel; discard overload at the mapping anchor.

        Called once per distinct active source sample, after target() and
        before command(). A steady hand cannot recreate discarded travel.
        """
        goal_center = goal[:3, 3] + goal[:3, :3] @ self.offset
        issued_center = previous[:3, 3] + previous[:3, :3] @ self.offset
        displacement = goal_center - issued_center
        distance = float(np.linalg.norm(displacement))
        previous_q = quaternion(previous)
        rotation = quat_diff_as_angle_axis(previous_q, quaternion(goal))
        angle = float(np.linalg.norm(rotation))
        excess_m = max(0., distance - self.pending_distance_m)
        excess_rad = max(0., angle - PENDING_ANGLE_RAD)
        if excess_m < 1e-10 and excess_rad < 1e-10:
            return goal

        bounded = goal.copy()
        if excess_m > 0.:
            shift = -(excess_m / distance) * displacement
            self.center_xyz_anchor += shift
            goal_center = goal_center + shift
        if excess_rad > 0.:
            kept = rotation * (PENDING_ANGLE_RAD / angle)
            _, kept_q = apply_delta_pose(previous[:3, 3], previous_q, np.zeros(3), kept)
            bounded[:3, :3] = matrix(np.zeros(3), kept_q)[:3, :3]
            # target() left-multiplies the operator rotation onto its anchor.
            # Right-correct the anchor so replaying this hand pose yields
            # exactly the same limited target even as the robot catches up.
            revised_anchor = np.eye(4)
            revised_anchor[:3, :3] = self.flange_rot_anchor @ (goal[:3, :3].T @ bounded[:3, :3])
            # Successive trims feed this anchor back through goal.T. Keep it
            # on SO(3) so roundoff cannot compound across a long clutch.
            self.flange_rot_anchor = matrix(np.zeros(3), quaternion(revised_anchor))[:3, :3]
        bounded[:3, 3] = goal_center - bounded[:3, :3] @ self.offset
        self.backlog_stats["trim_count"] += 1
        self.backlog_stats["discarded_distance_m"] += excess_m
        self.backlog_stats["discarded_angle_rad"] += excess_rad
        return bounded

    def record_sent(self, previous, issued, previous_send_s, send_s):
        """Remember actual issued velocity only after an acknowledged send."""
        elapsed = send_s - previous_send_s
        # A skipped slot starts a new ramp. Never spend a missed slot's
        # time budget or extrapolate a stale velocity into the next command.
        if not math.isfinite(elapsed) or not 0. < elapsed < 2. * SERVO_PERIOD_S:
            self.center_velocity.fill(0.)
            self.angular_velocity.fill(0.)
            return
        delta = (issued[:3, 3] - previous[:3, 3]
                 + (issued[:3, :3] - previous[:3, :3]) @ self.offset)
        self.center_velocity = delta / elapsed
        self.angular_velocity = quat_diff_as_angle_axis(quaternion(previous), quaternion(issued)) / elapsed

    def command(self, goal, previous, measured, stamp, now, max_age):
        previous, measured = check_feedback(previous, measured, stamp, now, max_age)
        goal = _rigid(goal, "hand target")
        prev_q, measured_q = quaternion(previous), quaternion(measured)
        goal_q = quaternion(goal)
        # The sender schedules one SDK period between calls. A late read
        # never authorizes a larger step. Keep position in controlled-point
        # coordinates until the final flange conversion and feedback checks.
        dt = SERVO_PERIOD_S
        start_center = previous[:3, 3] + previous[:3, :3] @ self.offset
        end_center = goal[:3, 3] + goal[:3, :3] @ self.offset
        point_step = _trajectory_step(end_center - start_center, self.center_velocity,
                                      self.linear_speed_m_s, COMMAND_ACCEL_M_S2, dt)
        rotation_step = _trajectory_step(quat_diff_as_angle_axis(prev_q, goal_q),
                                         self.angular_velocity, COMMAND_SPEED_RAD_S,
                                         COMMAND_ACCEL_RAD_S2, dt)
        _, shaped_q = apply_delta_pose(previous[:3, 3], prev_q, np.zeros(3), rotation_step)
        next_q = _orientation_step(prev_q, shaped_q, measured_q)
        if self.use_grasp_center:
            shaped = matrix(start_center + point_step, next_q)
            shaped[:3, 3] -= shaped[:3, :3] @ self.offset
            command = _grasp_command(previous, measured, shaped, prev_q, next_q, self.offset,
                                     self.linear_speed_m_s * dt)
            xyz = command[:3, 3]
            next_q = quaternion(command)
        else:
            xyz = _position_step(previous[:3, 3], start_center + point_step, measured[:3, 3])
            command = matrix(xyz, next_q)
        self.xyz_progress = _check_progress(self.xyz_progress, xyz - measured[:3, 3],
                                            measured[:3, 3], LEAD_M, now, angular=False,
                                            goal=goal[:3, 3])
        rot_lead = quat_diff_as_angle_axis(measured_q, next_q)
        self.rot_progress = _check_progress(self.rot_progress, rot_lead, measured_q,
                                            LEAD_RAD, now, angular=True)
        return command
