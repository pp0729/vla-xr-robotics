"""Physical single-arm hand-pose follow, with a serialized analog wrist CAN channel."""
from collections import deque
import math
import time

import numpy as np

from .frames import interpolate, read_hand
from .workspace_guard import blocked_direction
from .hand_follow import FollowDiscontinuity, HandFollow
from .left_live_sdk import (
    ANCHOR_ANGLE_TOL_RAD, ANCHOR_POSITION_TOL_M, LeftSDK, RTAnchorMismatch,
    SERVO_PERIOD_S, SERVO_STATUS_MAX_AGE_S, ServoStatusExpired, pose_difference,
)
from .left_pico import PicoUnavailable, Released


class JawChanged(Exception):
    """The index finger changed the requested jaw opening during RT acquisition."""


class WristLockChanged(Exception):
    """Recompute the pending command with the latest X/Y button state."""


def engagement_goal(previous, goal, offset, elapsed):
    """Ease into a newly acquired stream over five ServoL periods."""
    phase = min(1., max(0., elapsed / (5 * SERVO_PERIOD_S)))
    if phase == 1.:
        return goal
    gain = phase * phase * (3. - 2. * phase)
    eased = interpolate(previous, goal, gain)
    # Interpolate the point the operator controls, even while rotating.
    mixed_rotation = (1. - gain) * previous[:3, :3] + gain * goal[:3, :3]
    eased[:3, 3] += (mixed_rotation - eased[:3, :3]) @ offset
    return eased


def grasp_point(pose, offset_m):
    return pose[:3, 3] + pose[:3, :3] @ offset_m


def direction_trace(raw_pose, raw_anchor, base_from_pico, offset_m, point_anchor,
                    request, issued, readback, previous_issue):
    """Compare one selected point to one RT acquisition origin. All outputs in mm."""
    raw_delta = (np.asarray(raw_pose[:3]) - raw_anchor) * 1000
    def displacement(pose):
        return (grasp_point(pose, offset_m) - point_anchor) * 1000
    return {
        "hand_raw_mm": raw_delta,
        "hand_mapped_base_mm": base_from_pico @ raw_delta,
        "requested_point_base_mm": displacement(request),
        "issued_point_base_mm": displacement(issued),
        "prior_issued_point_base_mm": displacement(previous_issue),
        "measured_point_base_mm": displacement(readback),
    }


def trigger_opening(trigger):
    if not math.isfinite(trigger) or not 0 <= trigger <= 1:
        raise ValueError("invalid PICO trigger")
    return round(255 * (1 - trigger))


class JawIntent:
    """Commit a settled analog position or an endpoint using distinct PICO samples."""

    SETTLE_S = 3 * SERVO_PERIOD_S
    NOISE_COUNTS = 1

    def __init__(self, side="left"):
        self.side = side
        self.samples = deque()
        self.raw = self.goal = None
        self.settled = False

    def update(self, packet):
        sample, sampled_at, _ = packet
        stamp = sample["timestamp_ns"]
        if self.samples and self.samples[-1][0] == stamp:
            return
        self.raw = trigger_opening(sample[self.side]["trigger"])
        self.samples.append((stamp, sampled_at, self.raw))
        # Keep the first receipt on or immediately before the window.
        while len(self.samples) >= 2 and self.samples[1][1] <= sampled_at - self.SETTLE_S:
            self.samples.popleft()
        counts = [value for _, _, value in self.samples]
        lo, hi = min(counts), max(counts)
        self.settled = (len(self.samples) >= 2 and sampled_at - self.samples[0][1] >= self.SETTLE_S
                        and hi - lo <= 2 * self.NOISE_COUNTS)
        self.goal = ((lo + hi + 1) // 2 if self.settled and self.raw not in (0, 255) else self.raw)

    def pending(self, sent):
        if self.goal == sent:
            return False
        return sent is None or self.raw in (0, 255) or abs(self.goal - sent) > self.NOISE_COUNTS

    def due(self, packet, sent):
        self.update(packet)
        return self.pending(sent) and (sent is None or self.raw in (0, 255) or self.settled)


def run_direct_session(ctl, hw, wrist, pico, profile, emit, duration, *, side="left", pair_fault=None):
    if side not in ("left", "right"):
        raise ValueError("unknown teleop arm")
    mapping = ctl.scene.mapping
    if not ctl.vendor_sim or not mapping.verified:
        raise RuntimeError(f"{side} hardware requires the calibrated B operator mapping")
    threshold = ctl.config["grip_threshold"]
    age = ctl.config["sdk_stall_limit_s"]
    open_q = ctl.config["gripper_open_joint_rad"]
    jaw_span = ctl.config["gripper_closed_joint_rad"] - open_q
    axes = np.asarray(profile["base_from_station_rotation"], dtype=float)
    center_m = np.asarray(profile.get("grasp_center_in_flange_mm", [0., 0., 0.]), dtype=float) * .001
    base_from_pico = axes @ mapping.station_from_sdk
    guard = blocked_direction if side == "left" else hw.right_workspace_guard
    hw.prepare()
    start = time.monotonic()
    next_notice = start + 5
    ready = input_ready = False
    lease = None
    follow = paused_state = None
    handoff = last_rt_state = None
    jaw = JawIntent(side)
    jaw_resume_deadline = 0.
    first_servo_tick = False
    last_goal_stamp = None
    last_log = -math.inf
    last_send = read_lead = 0.

    fast_feedback = getattr(hw, "servo_feedback", hw.state)
    begin_servo_cycle = getattr(hw, "begin_servo_cycle", None)
    cycle_status = None
    workspace_boundary = None
    tick_samples = []
    recent_ticks = deque(maxlen=32)
    burst = 0
    last_successful_issue = None

    def sent_at():
        stamp = getattr(hw, "last_servo_send_at", None)
        return time.monotonic() if stamp is None else stamp

    def live():
        if time.monotonic() - start >= duration:
            raise TimeoutError(f"{side} hardware session expired")
        pkt = pico.get(lease)
        if pkt is None or time.monotonic() - pkt[1] > age:
            raise PicoUnavailable("PICO input expired")
        if lease is not None and (pkt[2] != lease or pkt[0][side]["grip"] <= threshold):
            raise Released(f"{side} grip released or PICO continuity lost")
        return pkt

    def observe_hand(packet):
        nonlocal last_goal_stamp, desired
        sample = packet[0]
        if follow is not None and sample["timestamp_ns"] != last_goal_stamp:
            raw = sample[side]
            hand = read_hand(raw["pose"], mapping, strict_unit=False)
            reference = previous if handoff is None else handoff["submitted"]
            desired = follow.target(hand, lock_wrist=raw.get("lock_wrist", False),
                                    lock_pose=raw.get("lock_pose", False),
                                    commanded=reference, stamp_ns=sample["timestamp_ns"],
                                    parked=paused_state is not None)
            if handoff is None and paused_state is None:
                desired = follow.bound_backlog(desired, reference)
            if follow.input_event:
                emit("pico_pose_guard", sdk_stamp=sample["timestamp_ns"], burst=burst,
                     **follow.input_event)
            last_goal_stamp = sample["timestamp_ns"]

    def jaw_changed(packet):
        """Latch the first actionable finger change; a sweep has one handoff origin."""
        nonlocal handoff, desired
        if wrist is None:
            return False
        if first_servo_tick:
            # Complete one active servo tick after acquisition. A trigger event
            # cannot tear down that acquisition or queue superseded jaw goals.
            jaw.update(packet)
            return False
        if not jaw.due(packet, wrist.last_sent_raw):
            return False
        if follow is not None and handoff is None:
            observe_hand(packet)
            sample, sampled_at, _ = packet
            handoff = dict(stamp=sample["timestamp_ns"], sampled_at=sampled_at,
                           raw_pose=list(sample[side]["pose"]), trigger=sample[side]["trigger"],
                           edge_lock=sample[side].get("lock_wrist", False),
                           edge_pose_lock=sample[side].get("lock_pose", False),
                           sent_raw=wrist.last_sent_raw, requested_raw=jaw.goal,
                           desired=desired.copy(), submitted=previous.copy())
            emit("wrist_intent_accepted", edge_stamp=handoff["stamp"], from_raw=wrist.last_sent_raw,
                 target_raw=jaw.goal, stable_window=jaw.settled)
        return True

    def check_parked(state):
        if paused_state is None:
            return
        distance, angle = pose_difference(paused_state["pose"], state["pose"])
        joint_delta = float(np.max(np.abs(np.asarray(state["q"]) - paused_state["q"])))
        if (distance > ANCHOR_POSITION_TOL_M
                or max(angle, joint_delta) > ANCHOR_ANGLE_TOL_RAD):
            raise FollowDiscontinuity("arm moved independently during wrist handoff; release and regrip")

    def idle_for_wrist():
        nonlocal paused_state
        if hw.following:
            hw.stop()
        state = hw.state()  # Confirm automatic/on/idle, compare like-for-like NRT fields.
        if follow is not None and paused_state is None:
            paused_state = {"q": np.array(state["q"], copy=True), "pose": state["pose"].copy()}
            if handoff is not None:
                # This is emitted after stopping. Log both NRT flange samples for
                # a like-for-like view of settling; RT and NRT may differ slightly.
                before = last_rt_state
                emit("wrist_handoff_parked", edge_stamp=handoff["stamp"],
                     edge_hand=handoff["raw_pose"], edge_trigger=handoff["trigger"],
                     edge_lock_wrist=handoff["edge_lock"], edge_lock_pose=handoff["edge_pose_lock"],
                     from_raw=handoff["sent_raw"], requested_raw=handoff["requested_raw"],
                     requested_before_stop=handoff["desired"], submitted_before_stop=handoff["submitted"],
                     last_nrt_flange=(before["pose"] if before is not None
                                      and before.get("nrt_host_s") is not None else None),
                     last_rt_flange=None if before is None else before["command_pose"],
                     last_nrt_host_s=None if before is None else before.get("nrt_host_s"),
                     last_rt_host_s=None if before is None else before["rt_receive_window"]["host_end_s"],
                     parked_nrt_flange=paused_state["pose"], parked_joints_rad=paused_state["q"])
        return state

    def permit_acquire():
        pkt = live()
        observe_hand(pkt)
        jaw.update(pkt)
        return True

    def record_fault(stage, exc, pending=None):
        # This record must never delay stop for another controller read or
        # replace the original failure if telemetry itself is unavailable.
        try:
            emit("servo_exception", stage=stage, detail=str(exc),
                 last_successful_issue=last_successful_issue,
                 pending_base_flange=pending, buffered_servo_samples=tick_samples,
                 recent_servo_samples=list(recent_ticks))
        except Exception:
            pass

    emit("waiting_for_pico", **pico.diagnostics())
    while time.monotonic() - start < duration:
        candidate = None
        stage = "pico_poll"
        try:
            pkt = pico.get(lease)
            if pkt is None:
                if lease is not None:
                    raise PicoUnavailable("PICO input expired")
                now = time.monotonic()
                if now >= next_notice:
                    emit("pico_waiting_for_sample", **pico.diagnostics())
                    next_notice = now + 5
                time.sleep(.005)
                continue
            sample, sampled_at, epoch = pkt
            if not input_ready:
                emit("ready_for_clutch", grip_threshold=threshold, **pico.diagnostics())
                input_ready = True
            if sample[side]["grip"] <= threshold:
                if lease is not None:
                    raise Released(f"{side} grip released or PICO continuity lost")
                ready = True
                time.sleep(.004)
                continue
            if not ready:
                time.sleep(.004)
                continue

            first = lease is None
            if first:
                last_successful_issue = None
                stage = "clutch_state"
                first_servo_tick = False
                jaw = JawIntent(side)
                lease = epoch
                pkt = live()
                sample, sampled_at, _ = pkt
                emit("clutch_anchor", sdk_stamp=sample["timestamp_ns"], hand=sample[side],
                     feedback=hw.state(), pico_input=pico.diagnostics())
            # Arm motion and jaw motion share this wrist transport. An accepted
            # command is always checked while idle before starting a fresh RT stream.
            if wrist is not None and (first or jaw_changed(pkt)):
                observe_hand(pkt)
                stage = "park_for_wrist"
                check_parked(idle_for_wrist())
                pkt = live()
                observe_hand(pkt)
                due = jaw.due(pkt, wrist.last_sent_raw)
                if first or due:
                    began_can = time.monotonic()
                    stage = "wrist_can"
                    wrist.command_position(jaw.goal)
                    emit("wrist_position_applied", sample_stamp=pkt[0]["timestamp_ns"],
                         target_raw=jaw.goal, trigger_raw=jaw.raw, fresh_clutch=first,
                         can_transaction_s=time.monotonic() - began_can)
                # A short sweep may finish while already parked. Give it one
                # settling window to avoid a second handoff, then resume the arm.
                jaw_resume_deadline = time.monotonic() + JawIntent.SETTLE_S
                continue

            if not hw.following:
                observe_hand(pkt)
                if wrist is not None and jaw.pending(wrist.last_sent_raw):
                    if time.monotonic() < jaw_resume_deadline:
                        time.sleep(.002)
                        continue
                    # A varying intermediate trigger is deferred until it becomes
                    # actionable. Regripping should never be needed just because
                    # the analog trigger keeps moving.
                    emit("wrist_analog_deferred", sent_raw=wrist.last_sent_raw,
                         latest_raw=jaw.raw)
                stage = "state_before_acquire"
                measured = hw.state()
                check_parked(measured)
                acquisition_begin = time.monotonic()
                stage = "acquire_rt_and_seed"
                previous = hw.start_follow(measured["pose"], permit=permit_acquire)
                last_successful_issue = dict(burst=burst+1, pose=previous,
                                             host_s=getattr(hw, "last_servo_send_at", None))
                stage = "pair_hand_to_seed"
                if paused_state is not None:
                    # Only preserve the old grip mapping if the arm stayed in
                    # place. start_follow separately checks FK and anchors the
                    # very first transmitted pose to its own fresh RT packet.
                    check_parked(hw.state())
                pkt = live()
                jaw.update(pkt)
                first_servo_tick = True
                sample, sampled_at, _ = pkt
                raw = sample[side]
                resumed = follow is not None
                if resumed:
                    if handoff is None:
                        raise FollowDiscontinuity("missing handoff origin; release and regrip")
                    # Enforce hand continuity across the blocking I/O, but pair the
                    # latest hand with the measured first RT pose. Motion observed
                    # while the arm was parked must never replay into the grasp.
                    observe_hand(pkt)
                    if follow.pending_input is not None:
                        raise FollowDiscontinuity("PICO pose not recovered after wrist handoff")
                    edge = handoff
                    hand = read_hand(raw["pose"], mapping, strict_unit=False)
                    follow.reanchor(hand, previous, lock_wrist=raw.get("lock_wrist", False),
                                    lock_pose=raw.get("lock_pose", False), stamp_ns=sample["timestamp_ns"])
                    handoff = None
                    raw_anchor = np.asarray(raw["pose"][:3], dtype=float)
                    base_anchor = previous[:3, 3].copy()
                    desired = previous.copy()
                    last_goal_stamp = sample["timestamp_ns"]
                    emit("wrist_handoff_resumed", edge_stamp=edge["stamp"],
                         resume_stamp=last_goal_stamp, edge_hand=edge["raw_pose"],
                         current_hand=raw["pose"], lock_wrist=raw.get("lock_wrist", False),
                         lock_pose=raw.get("lock_pose", False),
                         sent_raw=wrist.last_sent_raw, discarded_hand_delta_raw_m=(raw_anchor - edge["raw_pose"][:3]),
                         anchor_policy="pair_current_hand_and_measured_rt_flange",
                         parked_nrt_flange=paused_state["pose"], seed_rt_flange=previous,
                         requested_after_resume=desired,
                         elapsed_from_edge_sample_s=time.monotonic() - edge["sampled_at"])
                else:
                    hand = read_hand(raw["pose"], mapping, strict_unit=False)
                    follow_args = {"linear_speed_m_s": profile["speed_mm_s"] / 1000.} if side == "right" else {}
                    if "grasp_center_in_flange_mm" in profile:
                        follow_args["grasp_center_m"] = center_m
                    follow = HandFollow(hand, previous, axes, lock_wrist=raw.get("lock_wrist", False),
                                        lock_pose=raw.get("lock_pose", False), stamp_ns=sample["timestamp_ns"],
                                        **follow_args)
                    base_anchor = previous[:3, 3].copy()
                    raw_anchor = np.asarray(raw["pose"][:3], dtype=float)
                    last_goal_stamp = sample["timestamp_ns"]
                    desired = previous.copy()
                paused_state = None
                last_rt_state = None
                burst += 1
                recent_ticks.clear()
                # Keep this diagnostic origin throughout the RT stream, including
                # button and workspace reanchors internal to the control law.
                trace_raw_anchor = raw_anchor.copy()
                trace_point_anchor = grasp_point(previous, center_m)
                last_send = sent_at()
                cycle_status = None
                engagement_start = last_send
                last_log = -math.inf
                read_lead = SERVO_PERIOD_S / 2
                emit("follow_input", burst=burst, point_anchor_base_mm=trace_point_anchor * 1000,
                     sdk_stamp=last_goal_stamp, sample_t_s=sampled_at,
                     sample_age_ms=(time.monotonic() - sampled_at) * 1000, resumed_after_wrist=resumed,
                     acquisition_s=time.monotonic() - acquisition_begin,
                     wrist_sent_raw=wrist.last_sent_raw if wrist else None, wrist_latest_raw=jaw.raw if wrist is not None else None,
                     raw_xyz_anchor=raw_anchor, base_xyz_anchor=base_anchor,
                     hand_at_start=raw["pose"], flange_at_start=previous)
                continue

            deadline = last_send + SERVO_PERIOD_S
            # Use the time immediately following the preceding send for the
            # three blocking NRT status queries. No SDK client or thread
            # shares this arm. The PICO lease is rechecked after the blocking poll.
            if begin_servo_cycle is not None and cycle_status is None:
                stage = "read_controller_status"
                cycle_status = begin_servo_cycle()
                live()
            delay = deadline - read_lead - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, .002))
                continue
            began = time.monotonic()
            log_full = deadline - last_log >= .1
            stage = "read_rt_feedback"
            if begin_servo_cycle is not None:
                measured = fast_feedback(prechecked=cycle_status)
                cycle_status = None
                last_rt_state = measured
            elif log_full:
                measured = hw.state()
                last_rt_state = measured.copy()
            else:
                measured = fast_feedback()
                # Keep the independent NRT posture (and its own timestamp) for
                # jaw diagnostics. All RT fields are from this fresh tick.
                last_rt_state.update(command_pose=measured["command_pose"],
                                     rt_receive_window=measured["rt_receive_window"],
                                     rt_joints_rad=measured.get("rt_joints_rad"))
            stage = "compute_target"
            feedback_stamp = measured["rt_receive_window"]["host_end_s"]
            pkt = live()
            sample, sampled_at, _ = pkt
            if jaw_changed(pkt):
                raise JawChanged
            raw = sample[side]
            observe_hand(pkt)
            # Preserve the hand-requested target even when the workspace guard
            # discards it and reanchors before the SDK is called.
            requested_before_guard = desired
            tick_goal = previous if first_servo_tick and wrist is not None and jaw.pending(wrist.last_sent_raw) else desired
            tick_goal = engagement_goal(previous, tick_goal, center_m, deadline - engagement_start)
            target = follow.command(tick_goal, previous, measured["command_pose"],
                                    feedback_stamp, time.monotonic(), SERVO_PERIOD_S)
            # Live hardware supplies same-packet joints with every flange pose.
            # Older replay transports have only an ideal Cartesian pose.
            boundary = None
            if "rt_joints_rad" not in measured and isinstance(hw, LeftSDK):
                raise FollowDiscontinuity("工作空间校验缺少与法兰位姿同帧的七轴回读")
            if "rt_joints_rad" in measured:
                try:
                    boundary = guard(measured["rt_joints_rad"], measured["command_pose"], target)
                except ValueError as exc:
                    raise FollowDiscontinuity(str(exc)) from exc
            if boundary:
                # Discard blocked hand travel. The next movement in an available
                # direction starts at the last accepted pose, within this grip.
                if boundary != workspace_boundary:
                    emit("workspace_boundary", reason=boundary, sdk_stamp=last_goal_stamp,
                         rt_joints_rad=measured["rt_joints_rad"], rejected_flange=target,
                         held_flange=previous, measured_flange=measured["command_pose"])
                if follow.pending_input is None:
                    hand = read_hand(raw["pose"], mapping, strict_unit=False)
                    follow.reanchor(hand, previous, lock_wrist=raw.get("lock_wrist", False),
                                    lock_pose=raw.get("lock_pose", False), stamp_ns=sample["timestamp_ns"])
                    raw_anchor = np.asarray(raw["pose"][:3], dtype=float)
                    base_anchor = previous[:3, 3].copy()
                target = desired = previous.copy()
            workspace_boundary = boundary
            changed = not np.allclose(target, previous, rtol=0, atol=1e-12)

            def permit_servo():
                nonlocal read_lead
                # Build the target and perform the SDK checks before its due
                # time; always separate actual send starts by at least one
                # period, including after a late read or missed deadline.
                prepared = time.monotonic()
                read_lead = min(.8 * SERVO_PERIOD_S, max(.002, .8 * read_lead,
                                                        prepared - began + .0005))
                remaining = deadline - prepared
                if remaining > 0:
                    time.sleep(remaining)
                latest = live()
                if jaw_changed(latest):
                    raise JawChanged
                if any(latest[0][side].get(key, False) != raw.get(key, False)
                       for key in ("lock_wrist", "lock_pose")):
                    observe_hand(latest)
                    raise WristLockChanged
                if time.monotonic() - sampled_at > age:
                    raise PicoUnavailable("PICO command sample expired")
                if time.monotonic() - feedback_stamp > SERVO_PERIOD_S:
                    raise FollowDiscontinuity("ServoL RT feedback expired before send")
                if begin_servo_cycle is not None and (
                        measured["status_after_send_s"] != last_send
                        or time.monotonic() - measured["status_begin_s"] > SERVO_STATUS_MAX_AGE_S):
                    raise FollowDiscontinuity("ServoL controller status expired before send")
                return True

            stage = "servo_update"
            candidate = target
            hw.update_follow(target, permit=permit_servo, changed=changed)
            first_servo_tick = False
            prior_pose, prior_send = previous, last_send
            previous = target
            last_send = sent_at()
            follow.record_sent(prior_pose, target, prior_send, last_send)
            last_successful_issue = dict(burst=burst, pose=target, host_s=last_send)
            stage = "write_telemetry"
            if last_send - prior_send > 1.5 * SERVO_PERIOD_S:
                emit("servo_interval_late", burst=burst, prior_send_s=prior_send, send_s=last_send,
                     planned_s=deadline, status_begin_s=measured.get("status_begin_s"),
                     status_end_s=measured.get("status_end_s"), rt_host_s=feedback_stamp)
            # Batch per-send observations into the existing 10 Hz telemetry
            # record. Round only the diagnostic copies; metres retain 1 µm.
            tick_samples.append(dict(burst=burst, workspace_boundary=workspace_boundary, sdk_stamp=sample["timestamp_ns"],
                input_host_s=sampled_at, prior_send_host_s=prior_send,
                rt_host_s=feedback_stamp, send_host_s=last_send,
                status_begin_s=measured.get("status_begin_s"), status_end_s=measured.get("status_end_s"),
                trigger=raw["trigger"], lock_wrist=raw.get("lock_wrist", False),
                lock_pose=raw.get("lock_pose", False), hand_pose=list(raw["pose"]),
                goal_base_3x4=desired[:3].round(6).tolist(),
                sent_base_3x4=target[:3].round(6).tolist(),
                measured_base_3x4=measured["command_pose"][:3].round(6).tolist()))
            if boundary:
                tick_samples[-1]["pre_guard_goal_base_3x4"] = requested_before_guard[:3].round(6).tolist()
            recent_ticks.append(tick_samples[-1])
            if log_full:
                trace = direction_trace(raw["pose"], trace_raw_anchor, base_from_pico, center_m,
                                        trace_point_anchor, requested_before_guard, target,
                                        measured["command_pose"], prior_pose)
                emit("targets", burst=burst, direction_trace=trace,
                     prior_servo_send_s=prior_send, feedback_to_send_ms=(last_send - feedback_stamp) * 1000,
                     input_to_send_ms=(last_send - sampled_at) * 1000,
                     workspace_boundary=boundary, sdk_stamp=last_goal_stamp, sample_t_s=sampled_at, pico=raw,
                     servo_samples=tick_samples, goal_backlog=follow.backlog_stats.copy(),
                     servo_deadline_s=deadline, servo_send_s=last_send,
                     feedback=measured, flange_base_requested=desired, flange_base_paced=target,
                     submitted=changed, hand_tracking_goal_m=desired[:3, 3] + desired[:3, :3] @ center_m,
                     grasp_point_command_base_m=target[:3, 3] + target[:3, :3] @ center_m,
                     grasp_point_measured_base_m=(measured["command_pose"][:3, 3]
                                                  + measured["command_pose"][:3, :3] @ center_m),
                     gripper_goal_rad=(open_q + raw["trigger"] * jaw_span) if wrist is not None else None,
                     hand_delta_raw_m=np.asarray(raw["pose"][:3]) - raw_anchor,
                     desired_delta_base_m=desired[:3, 3] - base_anchor,
                     submitted_delta_base_m=target[:3, 3] - base_anchor,
                     measured_delta_base_m=measured["command_pose"][:3, 3] - base_anchor,
                     wrist_requested_raw=jaw.raw if wrist else None, wrist_sent_raw=wrist.last_sent_raw if wrist else None,
                     wrist_feedback=wrist.last_feedback if wrist else None,
                     wrist_feedback_age_s=(last_send - wrist.feedback_at if wrist and wrist.feedback_at is not None else None))
                tick_samples = []
                last_log = last_send
        except WristLockChanged:
            # No SDK command was sent. Keep RT and immediately recompute.
            continue
        except JawChanged:
            # This transport serializes CAN and RT; preserve one wrist handoff
            # record through the transaction and subsequent RT acquisition.
            try:
                idle_for_wrist()
            except RuntimeError as exc:
                record_fault("park_for_wrist", exc)
                raise
        except RTAnchorMismatch as exc:
            if pair_fault is not None:
                pair_fault(exc)
            # start_follow released any RT ownership it acquired before rejecting.
            ready, lease, follow, paused_state = False, None, None, None
            handoff = last_rt_state = None
            emit("clutch_rejected", reason=str(exc))
        except (Released, PicoUnavailable, FollowDiscontinuity, ServoStatusExpired) as exc:
            if pair_fault is not None and not isinstance(exc, Released):
                pair_fault(exc)
            if lease is not None:
                try:
                    hw.stop()
                    stopped_state = hw.state()
                except RuntimeError as stop_error:
                    record_fault("stop_and_read_idle", stop_error)
                    raise
                reason = f"{side}_grip_released" if isinstance(exc, Released) else str(exc)
                emit("clutch_stop", reason=reason, detail=str(exc), feedback=stopped_state,
                     last_wrist_feedback=wrist.last_feedback if wrist else None, pico_input=pico.diagnostics(),
                     servo_samples=tick_samples,
                     recent_servo_samples=list(recent_ticks) if isinstance(exc, (FollowDiscontinuity, ServoStatusExpired)) else [])
                tick_samples = []
            if isinstance(exc, PicoUnavailable) and input_ready:
                emit("pico_unavailable", reason=str(exc), **pico.diagnostics())
                input_ready = False
            ready, lease, follow, paused_state = False, None, None, None
            handoff = last_rt_state = None
            last_successful_issue = None
            time.sleep(.004)
        except RuntimeError as exc:
            if pair_fault is not None:
                pair_fault(exc)
            if "16-kCartesianPositionMotionGeneratorInvalidFrame" not in str(exc):
                record_fault(stage, exc, candidate if stage == "servo_update" else None)
                raise
            # The SDK can surface an earlier command failure during a later
            # read. Record the pending candidate separately from the last send.
            active = lease is not None and follow is not None and hw.following and handoff is None
            arm_after_stop = None
            try:
                if active:
                    hw.stop()  # Release only the stream we actually started.
                    arm_after_stop = hw.state()
                    if arm_after_stop.get("op") != "idle":
                        raise RuntimeError("SDK did not confirm idle")
            except Exception as release_error:
                raise RuntimeError(f"{exc}; ServoL stop/idle verification failed: {release_error}") from release_error
            finally:
                try:
                    emit("cartesian_singularity", error=str(exc),
                         pending_base_flange=candidate,
                         last_sent_base_flange=previous if active else None,
                         requested_base_flange=desired if active else None,
                         last_observed_rt=last_rt_state,
                         last_received_input_stamp=last_goal_stamp,
                         last_servo_updates=tick_samples, recent_servo_samples=list(recent_ticks),
                         after_stop=arm_after_stop)
                except (OSError, ValueError, TypeError, RuntimeError):
                    pass
            if not active:
                raise
            emit("clutch_stop", reason="servo_ik_rejected", detail=str(exc),
                 feedback=arm_after_stop, last_wrist_feedback=wrist.last_feedback if wrist else None,
                 pico_input=pico.diagnostics())
            tick_samples = []
            ready, lease, follow, paused_state = False, None, None, None
            handoff = last_rt_state = None
            last_successful_issue = None
    return "session_time_limit"
