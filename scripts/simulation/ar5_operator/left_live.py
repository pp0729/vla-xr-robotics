"""Operator-enabled left hardware backend of the calibrated B teleop entry."""
from datetime import datetime, timezone
import faulthandler
import json
import math
import signal
import time

import numpy as np

from .controller import GripperTakeover, filter_pico_pose
from .frames import RelativeReference, interpolate, quaternion, read_hand
from .left_live_sdk import LeftSDK, RTAnchorMismatch, SERVO_PERIOD_S
from .left_live_can import LeftWrist
from .left_live_site import resolve_live_axes
from .left_pico import PicoInput, PicoUnavailable, Released
from xrobotoolkit_teleop.utils.geometry import quat_diff_as_angle_axis

SESSION_S = 180
FOLLOW_PERIOD_S = SERVO_PERIOD_S
ROTATION_SPEED_DEG_S = 5.0
# Reject a discontinuous target in hand-paced mode instead of chasing it.
HAND_TRANSLATION_GAP_M = .010
CARRY_TRIGGER_MIN = .95
LOG_LIMIT = 16 * 1024 * 1024


class ServoFeedbackExpired(Exception):
    """Feedback used for this ServoL command is older than one control period."""


class CarryTriggerReleased(Exception):
    """Stop carrying before processing a new finger-trigger command."""


class WristGoalChanged(Exception):
    """The operator changed the trigger before the pending wrist write."""


class HandTranslationGap(Exception):
    """Stop the current grip when the hand, command, or feedback loses continuity."""


def check_translation_gap(source, delta):
    distance = float(np.linalg.norm(delta))
    if not math.isfinite(distance) or distance > HAND_TRANSLATION_GAP_M:
        raise HandTranslationGap(f"hand_translation_gap: {source} {distance * 1000:.1f} mm")


class HandTranslationTracker:
    """Advance only within the live RT envelope and discard excess hand travel."""
    LEAD_M = .008
    RAMP_M_S2 = .8
    PROGRESS_WINDOW_S = .40
    MIN_PROGRESS_M = .0005

    def __init__(self, anchor):
        self.last_request = anchor.copy()
        self.goal = anchor.copy()
        self.velocity = np.zeros(3)
        self.progress_sample = None

    def _check_progress(self, lead, measured, now):
        distance = float(np.linalg.norm(lead))
        if distance < self.LEAD_M * .9:
            self.progress_sample = None
            return
        direction = lead / distance
        if self.progress_sample is not None:
            started, origin, axis = self.progress_sample
            if float(axis @ direction) > .8:
                if now - started < self.PROGRESS_WINDOW_S:
                    return
                if float((measured - origin) @ axis) < self.MIN_PROGRESS_M:
                    raise HandTranslationGap("hand_translation_gap: RT flange not advancing toward submitted target")
        self.progress_sample = (now, measured.copy(), direction)

    def advance(self, desired, previous, measured, now, elapsed_s, *, stop_in_s=None):
        lead = previous - measured
        check_translation_gap("submitted target to RT flange", lead)
        # Consume each filtered hand delta once. On reversal, immediately discard
        # any unserved distance along the direction the operator just reversed.
        hand_step = desired - self.last_request
        self.last_request = desired.copy()
        hand_travel = float(np.linalg.norm(hand_step))
        if not math.isfinite(hand_travel):
            raise HandTranslationGap("hand_translation_gap: invalid hand translation")
        pending = self.goal - previous
        if hand_travel > 1e-9:
            axis = hand_step / hand_travel
            pending = pending - min(0., float(pending @ axis)) * axis
        pending += hand_step
        distance = float(np.linalg.norm(pending))
        if distance > HAND_TRANSLATION_GAP_M:
            pending *= HAND_TRANSLATION_GAP_M / distance
            distance = HAND_TRANSLATION_GAP_M
        self.goal = previous + pending
        dt = min(max(elapsed_s, 0.), FOLLOW_PERIOD_S)
        result = previous.copy()
        if distance > 1e-10 and dt > 0:
            direction = pending / distance
            # Intersect the requested segment with the soft lead sphere. If the
            # arm overshot, allow an inward step but never chase its displacement.
            along = float(lead @ direction)
            discriminant = self.LEAD_M**2 - float(lead @ lead) + along**2
            allowed = max(0., -along + math.sqrt(max(0., discriminant)))
            speed = max(0., float(self.velocity @ direction)) + self.RAMP_M_S2 * dt
            if stop_in_s is not None:
                # Bring translation demand down before the scheduled idle wrist read.
                speed = min(speed, self.RAMP_M_S2 * max(0., stop_in_s - dt))
            result += min(distance, allowed, speed * dt) * direction
        self.velocity = (result - previous) / max(elapsed_s, 1e-6)
        self._check_progress(result - measured, measured, now)
        return result

    def held(self):
        self.velocity.fill(0.)


class HandRotationTracker:
    """Keep at most one nominal angular step of unsent hand rotation."""

    def __init__(self, anchor):
        self.last_request = anchor.copy()
        self.goal = anchor.copy()

    def advance(self, desired, previous, previous_q):
        hand_step = quat_diff_as_angle_axis(quaternion(self.last_request), quaternion(desired))
        pending = quat_diff_as_angle_axis(previous_q, quaternion(self.goal))
        if float(hand_step @ pending) < 0:
            # A reversal starts from the submitted pose, not the old hand goal.
            self.goal = previous.copy()
        rotation = desired[:3, :3] @ self.last_request[:3, :3].T
        self.goal[:3, :3] = rotation @ self.goal[:3, :3]
        self.last_request = desired.copy()
        distance = float(np.linalg.norm(quat_diff_as_angle_axis(previous_q, quaternion(self.goal))))
        allowance = math.radians(ROTATION_SPEED_DEG_S) * FOLLOW_PERIOD_S
        if distance > allowance:
            self.goal = interpolate(previous, self.goal, allowance / distance)
        return self.goal


def base_target(accepted_world, model_anchor, real_anchor, station_rotation):
    """Apply a station-frame relative pose about the measured real flange origin."""
    axes = np.asarray(station_rotation, dtype=float)
    result = real_anchor.copy()
    result[:3, 3] += axes @ (accepted_world[:3, 3] - model_anchor[:3, 3])
    delta = accepted_world[:3, :3] @ model_anchor[:3, :3].T
    result[:3, :3] = axes @ delta @ axes.T @ real_anchor[:3, :3]
    return result


def paced_target(desired, previous, measured, speed_mm_s, elapsed_s, *, tracker=None, rotation_tracker=None,
                 stop_in_s=None):
    """Use hand-paced or speed-limited XYZ and pace rotation independently."""
    target = previous.copy()
    dt = min(max(elapsed_s, 0.), FOLLOW_PERIOD_S)
    delta = desired[:3, 3] - previous[:3, 3]
    distance = float(np.linalg.norm(delta))
    if tracker is not None:
        target[:3, 3] = tracker.advance(desired[:3, 3], previous[:3, 3], measured[:3, 3],
                                        time.monotonic(), elapsed_s, stop_in_s=stop_in_s)
    elif speed_mm_s is None:
        check_translation_gap("target step", delta)
        check_translation_gap("target to RT flange", desired[:3, 3] - measured[:3, 3])
        target[:3, 3] = desired[:3, 3]
    elif distance:
        direction = delta / distance
        allowance = speed_mm_s * .001 * dt
        # Do not increase the lead on an arm that is not tracking. A reversal
        # toward the feedback remains possible on the very next update.
        lead = max(0., float((previous[:3, 3] - measured[:3, 3]) @ direction))
        travel = min(distance, max(0., allowance - lead))
        target[:3, 3] = previous[:3, 3] + direction * travel
    prev_q = quaternion(previous)
    rotation_goal = (desired if rotation_tracker is None else
                     rotation_tracker.advance(desired, previous, prev_q))
    rot_delta = quat_diff_as_angle_axis(prev_q, quaternion(rotation_goal))
    angle = float(np.linalg.norm(rot_delta))
    if angle:
        rot_lead = quat_diff_as_angle_axis(quaternion(measured), prev_q)
        lead = max(0., float(rot_lead @ (rot_delta / angle)))
        allowance = math.radians(ROTATION_SPEED_DEG_S) * dt
        travel = min(angle, max(0., allowance - lead))
        if travel:
            target[:3, :3] = interpolate(previous, rotation_goal, travel / angle)[:3, :3]
    return target


def opening_raw(goal, config):
    """Encode the accepted B position goal in OmniPicker counts (255 open, 0 closed)."""
    open_q, closed_q = config["gripper_open_joint_rad"], config["gripper_closed_joint_rad"]
    close = (goal - open_q) / (closed_q - open_q)
    if not math.isfinite(close) or not 0 <= close <= 1:
        raise ValueError("invalid accepted B gripper goal")
    return round(255 * (1 - close))


def run_session(ctl, hw, wrist, pico, profile, emit, duration=None, *, hand_translation=False):
    if duration is None:
        duration = math.inf if hand_translation else SESSION_S
    if hand_translation:
        from .direct_live import run_direct_session
        return run_direct_session(ctl, hw, wrist, pico, profile, emit, duration)
    if not ctl.vendor_sim or not ctl.scene.mapping.verified:
        raise RuntimeError("left hardware requires the calibrated B operator mapping")
    hw.prepare()
    threshold, age = ctl.config["grip_threshold"], ctl.config["sdk_stall_limit_s"]
    gains = ctl._operator_gains()
    axes = profile["base_from_station_rotation"]
    speed_mm_s = None if hand_translation else profile["speed_mm_s"]
    previous_hand_xyz = None
    tracker = rotation_tracker = None
    start = time.monotonic()
    ready, lease, last_stamp = False, None, None
    last_goal_stamp = None
    carrying = False
    last_feedback_log_at = -math.inf
    input_ready = False
    state_read_lead = 0.

    def feedback_for_send(deadline):
        nonlocal state_read_lead
        began = time.monotonic()
        feedback = hw.state()
        received = time.monotonic()
        state_read_lead = min(FOLLOW_PERIOD_S / 2, received - began)
        remaining = deadline - received
        if remaining > 0:
            time.sleep(remaining)
        return feedback, feedback.get("rt_receive_window", {}).get("host_end_s", received)

    next_input_notice = start + 5
    emit("waiting_for_pico", **pico.diagnostics())
    while time.monotonic() - start < duration:
        try:
            pkt = pico.get(lease)
            if pkt is None:
                now = time.monotonic()
                if now >= next_input_notice:
                    emit("pico_waiting_for_sample", **pico.diagnostics())
                    next_input_notice = now + 5
                time.sleep(.005)
                continue
            sample, sampled_at, epoch = pkt
            drop_reported = getattr(wrist, "drop_reported", False)
            if not input_ready:
                emit("ready_for_clutch", grip_threshold=threshold, **pico.diagnostics())
                input_ready = True
            finger_held = wrist is not None and sample["left"]["trigger"] >= CARRY_TRIGGER_MIN
            if carrying and not finger_held:
                raise CarryTriggerReleased
            if sample["left"]["grip"] <= threshold:
                ready = True
            if wrist is not None and wrist.target is not None:
                was_stalled = wrist.stalled
                wrist.poll()  # ServoL is stopped during blocking CAN I/O.
                now_dropped = getattr(wrist, "drop_reported", False)
                if was_stalled and not wrist.stalled and not now_dropped:
                    ready, lease = False, None
                    ctl.gripper_takeover["left"] = GripperTakeover()
                if was_stalled != wrist.stalled or drop_reported != now_dropped:
                    # Ignore hand motion during jaw contact/reopening and RT acquisition.
                    real_anchor = None
                    last_goal_stamp = last_stamp = None
                continue
            if sample["left"]["grip"] <= threshold or not ready:
                time.sleep(.005)
                continue

            live_packet = None

            def live_clutch():
                nonlocal live_packet
                live_packet = pico.get(lease)
                if carrying and live_packet[0]["left"]["trigger"] < CARRY_TRIGGER_MIN:
                    raise CarryTriggerReleased
                if time.monotonic() - start >= duration:
                    raise TimeoutError("left hardware session expired")
                return True

            def permit():
                live_clutch()
                if time.monotonic() - sampled_at > age:
                    raise PicoUnavailable("PICO command sample expired")
                return True

            def permit_servo():
                permit()
                if time.monotonic() - feedback_stamp > FOLLOW_PERIOD_S:
                    raise ServoFeedbackExpired("ServoL RT feedback expired before send")
                return True

            if (sample["timestamp_ns"] == last_stamp
                    and (not hw.following or last_goal_stamp == last_stamp)):
                if hw.following and time.monotonic() >= last_command + FOLLOW_PERIOD_S - state_read_lead:
                    # Poll RT state before the deadline, then recheck the live clutch before sending.
                    measured, feedback_stamp = feedback_for_send(last_command + FOLLOW_PERIOD_S)
                    if hand_translation:
                        check_translation_gap("held target to RT flange",
                                              previous[:3, 3] - measured["command_pose"][:3, 3])
                    if tracker is not None:
                        tracker.held()
                    hw.update_follow(previous, permit=permit_servo, changed=False)
                    last_command = time.monotonic()
                else:
                    time.sleep(.002)
                continue

            raw = sample["left"]
            first = lease is None
            if first or sample["timestamp_ns"] != last_stamp:
                hand = read_hand(raw["pose"], ctl.scene.mapping, strict_unit=False)
                if hand_translation and hw.following:
                    check_translation_gap("mapped hand step",
                                          gains[0] * (hand.xyz_world_m - previous_hand_xyz))
                    previous_hand_xyz = hand.xyz_world_m.copy()
                if not math.isfinite(raw["trigger"]) or not 0 <= raw["trigger"] <= 1:
                    raise ValueError("invalid left trigger")
                if first:
                    lease = epoch
                    permit()
                    measured = hw.state()
                    real_anchor = None  # Established from the first accepted RT start of this grip.
                    reference = RelativeReference(hand, np.eye(4))
                    filtered, previous_sample = None, sampled_at
                    emit("clutch_anchor", feedback=measured, hand=raw, sdk_stamp=sample["timestamp_ns"],
                         pico_input=pico.diagnostics())
                last_stamp = sample["timestamp_ns"]
                request = reference.request(hand, *gains)
                filtered = filter_pico_pose(filtered, request, sampled_at - previous_sample)
                previous_sample = sampled_at
                if wrist is not None:
                    ctl._update_gripper("left", raw["trigger"])
            grip_goal = ctl.gripper_goal["left"] if wrist is not None else None
            opening = opening_raw(grip_goal, ctl.config) if wrist is not None else None
            if not carrying and finger_held and wrist.stalled and wrist.carry_candidate():
                # The close replies are read while ServoL is already idle. The
                # continuously held side grip authorizes the same manual lease.
                hw.state()
                live_clutch()
                real_anchor = None
                last_goal_stamp = last_stamp = None
                if live_packet[0]["left"]["trigger"] < CARRY_TRIGGER_MIN:
                    continue
                carrying = wrist.verify_carry()
                if carrying:
                    live_clutch()
                    emit("carry_confirmed", opening_raw=wrist.last_feedback["opening_raw"],
                         torque_raw=wrist.last_feedback["torque_raw"], controls=list(wrist.controls))
                elif not wrist.drop_reported:
                    emit("carry_unconfirmed", reason="contact_check")
                continue
            if drop_reported:
                # A dropped-object indication invalidates the carry claim. The
                # side grip still owns the arm and the index still owns the jaw.
                hold_closed = wrist.last_sent_raw == 0 and finger_held
                if hold_closed:
                    opening = 0  # Preserve the held-close trigger range across a drop report.
                # A regrip is a natural idle opportunity for a fresh wrist
                # sample. Never interrupt an unchanged manual carry on a timer.
                if first or opening != wrist.last_sent_raw or wrist.opening_pending:
                    if hw.following:
                        hw.stop()
                    real_anchor = None
                    last_goal_stamp = last_stamp = None
                    if (not first and opening == wrist.last_sent_raw
                            and time.monotonic() - wrist.feedback_at < wrist.MOVING_STATUS_INTERVAL_S):
                        time.sleep(.002)
                        continue
                    hw.state()
                    requested_trigger_raw = round(255 * (1 - raw["trigger"]))

                    def permit_wrist_goal():
                        live_clutch()
                        trigger = live_packet[0]["left"]["trigger"]
                        current = (trigger >= CARRY_TRIGGER_MIN if hold_closed
                                   else round(255 * (1 - trigger)) == requested_trigger_raw)
                        if not current:
                            raise WristGoalChanged
                        return True

                    wrist.refresh_after_drop(opening, permit=permit_wrist_goal)
                    continue
            elif carrying:
                opening = 0  # Hold the last close command until the trigger changes.
            elif wrist is not None and (opening != wrist.last_sent_raw or not wrist.at_target(opening)):
                if hw.following:
                    hw.stop()
                    real_anchor = None
                hw.state()  # Verify externally enabled / idle before a wrist transaction.
                permit()
                if not wrist.follow(opening, takeover=first):
                    continue

            now = time.monotonic()
            if hw.following:
                deadline = last_command + FOLLOW_PERIOD_S
                if now < deadline - state_read_lead:
                    continue
                measured, feedback_stamp = feedback_for_send(deadline)
                permit_servo()
                now = time.monotonic()
            else:
                measured = hw.state()
                permit()
            if not hw.following:
                # This path also restarts the arm after a wrist CAN transaction.
                try:
                    previous = hw.start_follow(measured["pose"], permit=live_clutch)
                except RTAnchorMismatch as exc:
                    # start_follow has already released RT and read back idle.
                    # A held grip must never retry a rejected anchor.
                    ready, lease = False, None
                    last_stamp = last_goal_stamp = None
                    ctl.gripper_takeover["left"] = GripperTakeover()
                    carrying = False
                    emit("clutch_rejected", reason=str(exc))
                    continue
                start_sample, start_at, _ = live_packet
                emit("follow_input", sdk_stamp=start_sample["timestamp_ns"], sample_t_s=start_at,
                     sample_age_ms=(time.monotonic() - start_at) * 1000)
                if real_anchor is None or hand_translation:
                    start_hand = read_hand(start_sample["left"]["pose"], ctl.scene.mapping,
                                           strict_unit=False)
                    if real_anchor is None:
                        real_anchor = previous.copy()
                        reference = RelativeReference(start_hand, np.eye(4))
                        filtered = None
                    else:
                        # Discard XYZ motion during CAN/acquisition, but keep the
                        # existing orientation reference and filtered rotation.
                        real_anchor[:3, 3] = previous[:3, 3]
                        reference.hand.xyz_world_m = start_hand.xyz_world_m.copy()
                        filtered[:3, 3] = reference.flange_world[:3, 3]
                    if hand_translation:
                        tracker = HandTranslationTracker(previous[:3, 3])
                        rotation_tracker = HandRotationTracker(previous)
                    previous_hand_xyz = start_hand.xyz_world_m.copy()
                    previous_sample = start_at
                    last_stamp = start_sample["timestamp_ns"]
                last_goal_stamp = last_stamp
                last_command = time.monotonic()
                last_feedback_log_at = -math.inf
                state_read_lead = 0.
                continue

            desired = base_target(filtered, reference.flange_world, real_anchor, axes)
            target = paced_target(desired, previous, measured["command_pose"],
                                  speed_mm_s, now - last_command, tracker=tracker, rotation_tracker=rotation_tracker)
            changed = not np.allclose(target, previous, rtol=0, atol=1e-12)
            hw.update_follow(target if changed else previous, permit=permit_servo, changed=changed)
            last_goal_stamp = last_stamp
            if changed:
                previous = target
            last_command = time.monotonic()
            # All sends and changed commands are logged by LeftSDK. Sample
            # the larger input/feedback record at 10 Hz to bound log traffic.
            if last_command - last_feedback_log_at >= .1:
                emit("targets", sdk_stamp=last_stamp, sample_t_s=sampled_at, pico=raw,
                     feedback=measured, flange_base_requested=desired, flange_base_paced=target,
                     hand_tracking_goal_m=tracker.goal.tolist() if tracker is not None else None,
                     submitted=changed, wrist_requested_raw=opening, gripper_goal_rad=grip_goal,
                     wrist_feedback=wrist.last_feedback if wrist is not None else None,
                     wrist_feedback_age_s=(None if getattr(wrist, "feedback_at", None) is None
                                           else last_command - wrist.feedback_at))
                last_feedback_log_at = last_command
        except WristGoalChanged:
            continue  # The arm is idle. Decode the newer trigger sample.
        except CarryTriggerReleased:
            hw.stop()
            carrying = False
            last_goal_stamp = last_stamp = None
            emit("carry_paused", reason="index_trigger_released")
        except (Released, PicoUnavailable, HandTranslationGap, ServoFeedbackExpired) as exc:
            carrying = False
            if lease is not None:
                hw.stop()
                emit("clutch_stop", reason="left_grip_released" if isinstance(exc, Released) else str(exc),
                     detail=str(exc), feedback=hw.state(), last_wrist_feedback=wrist.last_feedback if wrist is not None else None,
                     pico_input=pico.diagnostics())
                ctl.gripper_takeover["left"] = GripperTakeover()
            if isinstance(exc, PicoUnavailable) and input_ready:
                emit("pico_unavailable", reason=str(exc), **pico.diagnostics())
                input_ready = False
            ready, lease = False, None
            time.sleep(.005)
    return "session_time_limit"


def run_left_hardware(controller, root, profile, path, *, hand_translation=False, arm_only=False):
    return run_hardware(controller, root, profile, path, hand_translation=hand_translation, side="left", arm_only=arm_only)


def run_hardware(controller, root, profile, path, *, hand_translation, side, arm_only=False):
    if side not in ("left", "right") or side == "right" and not hand_translation:
        raise ValueError("invalid arm or right follow mode")
    arm = "右" if side == "right" else "左"
    wrist_key, hold_key = ("A", "B") if side == "right" else ("X", "Y")
    wrist_enabled = not arm_only
    if wrist_enabled and side == "right":
        from .right_station import bind_wrist_node, wrist_node_id
        wrist_enabled = profile["wrist_enabled"]

    wrist_node = None
    if wrist_enabled:
        wrist_node = wrist_node_id(profile) if side == "right" else LeftWrist.NODE_ID
    faulthandler.enable()
    site_profile = profile
    profile = resolve_live_axes(profile, controller.scene.mapping)
    directory = root / f"logs/ar5_{side}_hardware" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory.mkdir(parents=True, exist_ok=False)
    print(f"会话日志 {directory / 'session.jsonl'}", flush=True)
    calibration = profile.get("pico_direction_check", {})
    calibration_method = calibration.get("method", "legacy" if calibration else "unrecorded")
    if hand_translation:
        from . import hand_follow
        speed_m_s = profile["speed_mm_s"] / 1000. if side == "right" else hand_follow.COMMAND_SPEED_M_S
        if side == "right":
            print(f"右臂平移倍率 1:1，抓取控制点速度上限 {speed_m_s * 1000:g} mm/s。", flush=True)
        offset = profile.get("grasp_center_in_flange_mm")
        if offset is None:
            print("本次控制法兰中心。若要围绕指垫中心转腕，请先在「校准基座方向」中设置抓取中心。", flush=True)
        else:
            print(f"本次控制两指抓取中心，法兰局部偏移 {offset} mm。", flush=True)
        print("已启用平滑遥操 R1。等待新鲜手柄位姿和机械臂反馈。", flush=True)
        left = calibration.get("operator_left_unit_base")
        right = calibration.get("operator_right_unit_base")
        if left is not None and right is not None:
            for name, vec in (("左", left), ("右", right)):
                print(f"标定站位向{name}水平移动 100 mm，基座预期分量 "
                      f"X {vec[0]*100:+.0f}  Y {vec[1]*100:+.0f}  Z {vec[2]*100:+.0f} mm。", flush=True)
        else:
            print("当前配置缺少独立实测的身体左右方向，可在面板「校准基座方向」记录。", flush=True)
    motion = (f"平移和转腕 1:1。{arm} {wrist_key} 可锁腕，{arm} {hold_key} 可临时定住整臂" if hand_translation
              else f"平移目标速度 {profile['speed_mm_s']:g} mm/s，姿态指令上限 {ROTATION_SPEED_DEG_S:g}°/s")
    print(f"现场配置 {path}　{motion}", flush=True)
    if wrist_enabled:
        print(f"{arm}食指扳机控制夹爪开度 255→0。保持侧握可以夹住并抬起物体。"
              f"CAN ID 0x{wrist_node:03X}，D2–D5 (hex) {bytes(profile['bottle_can_d2_d5']).hex(' ')}", flush=True)
    elif arm_only:
        print(f"本次仅跟随{arm}臂。已停用本次会话的腕口 CAN 和扳机夹爪控制。", flush=True)
    else:
        print("右工位已停用腕口夹爪，食指扳机无动作。", flush=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, interrupted)
    try:
        with (directory / "session.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            compact = False
            next_sample = 0.
            def emit(event, **data):
                nonlocal compact, next_sample
                now = time.monotonic()
                if not compact and log.tell() >= LOG_LIMIT:
                    compact = True
                    log.write(json.dumps(dict(event="log_detail_reduced", t=now,
                                              limit_bytes=LOG_LIMIT, target_samples_hz=1)) + "\n")
                if compact:
                    # Preserve every changed arm command, CAN request/reply,
                    # failure and ownership transition, including stop cleanup.
                    ec = data.get("ec")
                    if event == "servo_tx" or (event == "sdk" and isinstance(ec, dict)
                                               and ec.get("ec") == 0 and not data.get("exception")):
                        return
                    if event == "targets":
                        if now < next_sample:
                            return
                        next_sample = now + 1.
                def array(value):
                    if isinstance(value, np.ndarray):
                        return value.tolist()
                    if isinstance(value, np.generic):
                        return value.item()
                    raise TypeError(type(value).__name__)
                log.write(json.dumps(dict(event=event, t=now, **data),
                                     default=array, allow_nan=False) + "\n")
                if event == "waiting_for_pico":
                    print(f"等待 PICO {arm}手柄数据，保持{arm}握把松开。", flush=True)
                elif event == "pico_waiting_for_sample":
                    print(f"等待 PICO 数据：已读取 {data.get('reads', 0)} 次，"
                          f"最新 SDK 时间戳 {data.get('after_ns', 0)}。", flush=True)
                elif event == "ready_for_clutch":
                    print(f"{arm}臂就绪。先松开再握紧{arm}握把开始跟随；松握停臂。", flush=True)
                elif event == "clutch_rejected":
                    print(f"本次接管已取消，{arm}臂已回到空闲。{data['reason']}。"
                          f"松开{arm}握把，再握紧才会重新核对。", flush=True)
                elif event == "follow_started":
                    print(f"follow_started　{arm}握把已接管，首目标取自本次实时反馈。", flush=True)
                elif event == "clutch_stop" and data["reason"].startswith("hand_translation_gap"):
                    print(f"平移目标不连续，已停臂。{data['detail']}。松开{arm}握把后可重新接管。", flush=True)
                elif event == "workspace_boundary":
                    boundary = {"wrist_pitch": "J6 接近腕部限位", "extension": f"{arm}臂接近伸直", "joint_limit": "接近右臂关节或 J6/J7 联动限位", "no_nearby_branch": "当前构型接近工作空间边界"}[data["reason"]]
                    print(f"{boundary}，已保持上一指令。保持握把，向工作空间内移回即可继续。", flush=True)
                elif event == "clutch_stop" and data["reason"] == "servo_ik_rejected":
                    print(f"控制柜拒绝了当前笛卡尔位姿（逆解错误 16），已确认{arm}臂空闲。"
                          "松开侧握把，再握紧后可从当前位置向回移动。", flush=True)
                elif event == "clutch_stop" and "PICO" in data["reason"]:
                    print(f"手柄位姿不连续，已停止跟随。{data['reason']}。"
                          "待追踪稳定后，松开侧握再握紧，从当前位置继续。", flush=True)
                elif event == "clutch_stop" and "not advancing" in data["reason"]:
                    print("实测法兰没有跟上已发送的指令，本次跟随已停止。"
                          "松开侧握把，检查接触、关节和控制器告警。", flush=True)
                elif event == "rt_release_unconfirmed":
                    print(f"控制器未确认回到空闲。首次异常环节 {data['stage']}，"
                          f"{data['first_error']}；释放异常 {data['release_error']}。"
                          "请松开侧握把，在控制台查看实时控制占用。", flush=True)
                elif event == "wrist_stalled":
                    if data.get("carry_candidate"):
                        print("闭合检测到接触。保持侧握把和食指扳机，正在读取第二次夹爪反馈。", flush=True)
                    else:
                        print(f"夹爪堵转，实测 {data['opening_raw']}。保持支撑，松食指扳机可全开。", flush=True)
                elif event == "carry_confirmed":
                    print(f"两次夹爪反馈一致，继续移动手柄即可跟随。开度 {data['opening_raw']}，"
                          f"反馈力矩原始值 {data['torque_raw']}。持续移动时不轮询夹爪，"
                          "请观察瓶身，放稳后可松食指扳机。", flush=True)
                elif event == "carry_unconfirmed":
                    print("夹持状态复核未通过，手臂已停。确认物体有支撑后可松扳机全开。", flush=True)
                elif event == "wrist_drop_warning":
                    print(f"夹爪报告可能滑移。保持侧握把可继续移动{arm}臂，松开侧握把停臂。", flush=True)
                elif event == "carry_paused":
                    print("食指扳机已松，带物跟随暂停。放稳后可完全松开扳机张爪。", flush=True)
                elif event == "wrist_reopened":
                    print(f"夹爪已张开。松开{arm}侧握把，再握紧接管。", flush=True)
                elif event == "clutch_stop":
                    print(f"本次跟随停止。{data['reason']}。", flush=True)
                elif event in ("arm_stop", "pico_unavailable", "end"):
                    print(event, data, flush=True)
            hw = None
            reason = "startup_interrupted"
            try:
                emit("session", arm=side, arm_only=arm_only, wrist_enabled=wrist_enabled, profile=site_profile, profile_path=str(path), mapping=controller.scene.mapping.snapshot(),
                     effective_base_from_station_rotation=profile["base_from_station_rotation"],
                     teleop_revision=("smooth-follow-20261130-r1" if hand_translation else "frame-audit-20261130"),
                     direction_calibration_method=calibration_method,
                     direction_trace_semantics=(
                         "Displacements from this follow_input/burst. hand_raw_mm is in PICO tracking axes; "
                         f"other vectors are XYZ mm in {side.upper()} base axes for the configured flange-local point. "
                         "requested is after hand input conditioning and locks, before output pacing/workspace checks. issued means SDK send returned, "
                         "including repeated holds. measured is calculated from pre-send measured RT tcpPose_m "
                         "converted to flange; not an independent observation of the pads or bottle. "
                         "prior_servo_send_s and RT receive window are host monotonic times, not controller "
                         "execution timestamps. Device sample stamp belongs to PICO. "
                         "16 MiB compact logging reduces targets to 1 Hz. Guard-stop rows may contain overlapping recent_servo_samples."
                         if hand_translation else None),
                     effective_base_from_pico=(np.asarray(profile["base_from_station_rotation"])
                                               @ controller.scene.mapping.station_from_sdk),
                     grasp_center_in_flange_mm=profile.get("grasp_center_in_flange_mm") if hand_translation else None,
                     hardware_target="ServoL flangeInBase; RT TCP converted to flange at each clutch; relative XYZ and SO(3)",
                     follow_period_s=FOLLOW_PERIOD_S, session_limit_s=None if hand_translation else SESSION_S,
                     rotation_speed_deg_s=(math.degrees(hand_follow.COMMAND_SPEED_RAD_S) if hand_translation
                                           else ROTATION_SPEED_DEG_S),
                     translation_mode="hand" if hand_translation else "site_speed",
                     rotation_mode="conditioned_relative" if hand_translation else "paced_orientation",
                     orientation_hold_button=f"{side}_{wrist_key}" if hand_translation else None,
                     pose_hold_button=f"{side}_{hold_key}" if hand_translation else None,
                     grip_handoff_policy="fresh_hand_and_rt_pose_on_resume" if hand_translation else None,
                     translation_gain_m_per_m=1.0 if hand_translation else controller._operator_gains()[0],
                     effective_translation_speed_mm_s=(1000. * speed_m_s if hand_translation
                                                       else profile["speed_mm_s"]),
                     pending_point_limit_mm=(1000. * hand_follow.PENDING_DISTANCE_M * (speed_m_s / hand_follow.COMMAND_SPEED_M_S)
                                             if hand_translation else None),
                     pending_angle_limit_deg=(math.degrees(hand_follow.PENDING_ANGLE_RAD) if hand_translation else None),
                     translation_gap_limit_m=None,
                     wrist_feedback_policy=("disabled" if not wrist_enabled else "idle CAN on settled analog goal, endpoint or new clutch" if hand_translation
                                            else "idle CAN on contact, trigger change or new carry clutch"),
                     wrist_can_node_id=wrist_node,
                     wrist_controls=profile["bottle_can_d2_d5"] if wrist_enabled else None,
                     wrist_mapping=("disabled" if not wrist_enabled else
                                    f"CAN opening=round(255*(1-{side} trigger)); valid motion states advisory"
                                    if hand_translation else "accepted B open..closed goal (rad) -> CAN position 255..0"))
                pico_options = {"side": side} if side == "right" else {}
                with PicoInput(controller.config["grip_threshold"], controller.config["sdk_stall_limit_s"], **pico_options) as pico:
                    hw = (LeftSDK(emit, side=side, project=root, profile_id=profile["arm_id"])
                          if side == "right" else LeftSDK(emit))
                    try:
                        wrist = (LeftWrist(hw.robot, hw.sdk, emit, profile["bottle_can_d2_d5"],
                                           drop_is_warning=True) if wrist_enabled else None)
                        if side == "right" and wrist is not None:
                            bind_wrist_node(wrist, profile)
                        if side == "right":
                            from .direct_live import run_direct_session
                            reason = run_direct_session(controller, hw, wrist, pico, profile, emit, math.inf, side=side)
                        else:
                            reason = run_session(controller, hw, wrist, pico, profile, emit,
                                                 hand_translation=hand_translation)
                    except BaseException as exc:
                        reason = "operator_stop" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}"
                        raise
                    finally:
                        try:
                            try:
                                hw.stop()
                            finally:
                                hw.close()
                        except Exception as stop_error:
                            raise RuntimeError(f"{reason}; stop: {stop_error}") from stop_error
            except KeyboardInterrupt:
                reason = "operator_stop"
            except BaseException as exc:
                reason = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                emit("end", reason=reason)
    finally:
        signal.signal(signal.SIGTERM, old)
