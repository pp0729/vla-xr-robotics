"""Read-only evidence supplements for the pinned handover trajectory_audit.py.

All positions in JSONL files are 1-based lines; servo_samples indexes are 0-based.
Never imports a device SDK. Only opens episode-local files.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import trajectory_audit as ta


# The following are diagnostic budgets. Candidates must be re-evaluated on the training timebase.
IMAGE_GAP_NS = 100_000_000
STOP = ta.FAULT_EVENTS | {
    "arm_stop", "clutch_stop", "clutch_anchor", "end", "clutch_rejected",
    "wrist_handoff_parked", "wrist_intent_accepted",
}
CUT = STOP | {"follow_started", "follow_input", "workspace_boundary", "pico_pose_guard"}
JAW_RESET = STOP | {"wrist_drop_warning", "wrist_stalled"}
ROW_COLUMNS = ["frame", "burst", "continuity_id", "rt_line", "rt_sample", "send_line",
               "send_sample", "rt_ns", "prior_send_ns", "send_ns", "q_line", "q_ns",
               "tx_line", "rx_line", "follow_input_line"]
MODES = ("eef", "eef_q", "eef_jaw", "eef_q_jaw")


def _inside(folder, rel):
    path = folder / rel
    if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError("Missing file or link outside episode: " + str(rel))
    return path


def _document(folder, rel):
    return ta._safe_json(_inside(folder, rel).read_text(encoding="utf-8"))


def _runs(images, support):
    """support maps frame to a list/tuple of provenance tokens that must stay stable."""
    if not images:
        return {"frames": None, "run_count": None, "runs": [], "reason": "no_verified_image_anchors"}
    runs = []
    last = None
    for im in images:
        f, token = im["frame"], support.get(im["frame"])
        if token is None:
            last = None
            continue
        t = im["t"]
        if (last is None or im.get("break_before", False) or token != last[2] or f != last[0] + 1
                or not 0 < t - last[1] <= IMAGE_GAP_NS or im["segment"] != last[3]):
            runs.append({"first_frame": f, "last_frame": f, "first_ns": t, "last_ns": t,
                         "frames": 1, "segment": im["segment"], "provenance": token})
        else:
            runs[-1].update(last_frame=f, last_ns=t, frames=f-runs[-1]["first_frame"]+1)
        last = (f, t, token, im["segment"])
    return {"frames": len(support), "run_count": len(runs), "runs": runs}


def _arm(folder, spec, session, side, verified, begin, end, images, segments, episode_blocks):
    rel = spec["file"]
    path = _inside(folder, rel)
    st = ta.Stream()
    checks = ta.Findings()
    st.node = verified.get("expected_can_id")
    st.enabled = verified.get("wrist_enabled")
    enrolled_node = {"left": 1, "right": 2}[side]
    ticks_ref, q_ref = {}, {}
    cuts, faults, starts = [], [], []
    bound_jaw, receipts = {}, []
    pending = valid_rx = None
    jaw_breaks = []
    seen_boot = set()
    last_line_t = None
    seen_bursts = set()
    with path.open(encoding="utf-8") as fp:
        for ln, line in enumerate(fp, 1):
            row = ta._safe_json(line)
            t, ev = ta._ns(row["t"]), row["event"]
            if not line.endswith("\n"):
                checks.add("FAIL", "incomplete_jsonl_line", ln)
            if last_line_t is not None and t < last_line_t:
                checks.add("FAIL", "outer_event_timestamp_reversal", ln)
            last_line_t = t
            if not begin <= t <= end:
                raise ValueError("event outside episode at line " + str(ln))
            if "boot_id" in row and row["boot_id"]:
                seen_boot.add(str(row["boot_id"]))
            if ev in CUT:
                cuts.append(t)
            if ev in ta.FAULT_EVENTS or (ev == "clutch_stop" and row.get("reason") == "servo_ik_rejected"):
                faults.append(t)
            if ev in JAW_RESET:
                pending = valid_rx = None
                jaw_breaks.append(t)
            if ev in ("wrist_tx", "wrist_rx"):
                jaw_breaks.append(t)
                before = (len(st.tx), len(st.rx))
                ta._wrist(row, st, t, checks, str(ln))
                if ev == "wrist_tx":
                    valid_rx = pending = None
                    if len(st.tx) > before[0]:
                        pending = (ln, t, st.tx[-1][1], st.tx[-1][2])
                else:
                    valid_rx = None
                    if (len(st.rx) > before[1] and pending is not None
                            and pending[1] <= t and pending[2] == row.get("frame_id")
                            and pending[3] == row.get("target_raw")):
                        valid_rx = {"tx_line": pending[0], "tx_ns": pending[1], "node": pending[2],
                                    "target_raw": pending[3], "rx_line": ln, "rx_ns": t,
                                    "opening_raw": st.rx[-1][2], "status": row.get("status"),
                                    "arrived": row.get("arrived")}
                        receipts.append(valid_rx)
                    pending = None
            if ev == "follow_input":
                burst = row.get("burst")
                starts.append(t)
                if burst in seen_bursts:
                    checks.add("FAIL", "duplicate_takeover_for_burst", ln)
                seen_bursts.add(burst)
                if (valid_rx and type(burst) is int and burst > 0 and st.enabled is True
                        and st.node == valid_rx["node"] == enrolled_node
                        and valid_rx["target_raw"] == row.get("wrist_sent_raw")):
                    bound_jaw[burst] = (ln, t, valid_rx)
                # New takeovers must independently establish jaw state.
                valid_rx = pending = None
            if ev in ("targets", "clutch_stop"):
                ta._ticks(row, st, begin, end, t, checks, str(ln))
                for ix, sample in enumerate(row.get("servo_samples") or []):
                    if not isinstance(sample, dict) or not ta._number(sample.get("send_host_s")):
                        continue
                    cmd = ta._ns(sample["send_host_s"])
                    if cmd in st.ticks:
                        ticks_ref.setdefault(cmd, (ln, ix))
                fb = row.get("feedback", {})
                if ev == "targets" and isinstance(fb, dict) and "rt_joints_rad" in fb:
                    window = fb.get("rt_receive_window")
                    if isinstance(window, dict) and ta._number(window.get("host_end_s")):
                        qt = ta._ns(window["host_end_s"])
                        if qt in st.q:
                            q_ref.setdefault(qt, ln)
    cuts.sort()
    faults.sort()
    starts.sort()
    jaw_breaks.sort()
    ticks = sorted(st.ticks)
    rt_records = sorted((st.ticks[c][0], c) for c in ticks)
    rt_times = [v[0] for v in rt_records]
    q_times = sorted(st.q)
    chains, chain = {}, 0
    last = None
    for cmd in ticks:
        rt, burst, _, _, prev = st.ticks[cmd]
        if (last is None or st.ticks[last][1] != burst or prev != last
                or cmd-last > ta.EEF_BUDGET_NS
                or bisect_right(cuts, last) != bisect_right(cuts, cmd)):
            chain += 1
        chains[cmd] = chain
        last = cmd

    identity = verified.get("identity") or {}
    blocks = list(episode_blocks)
    if (identity.get("type") != ta.EXPECTED_MODELS[side] or identity.get("joint_num") != 7
            or identity.get("id") != ta.PREVIOUS_IDS[side]):
        blocks.append("controller_identity_missing_or_differs_from_enrollment")
    if seen_boot and seen_boot != {str(verified["_boot"])}:
        blocks.append("raw_event_boot_id_mismatch")
    if any(m["level"] == "FAIL" for m in checks.values()):
        blocks.append("invalid_events_in_stream")
    supports = {mode: {} for mode in MODES}
    rows, examples, reasons = [], [], Counter()
    best = -1
    for im in images:
        f, t = im["frame"], im["t"]
        i, j = bisect_right(rt_times, t)-1, bisect_right(ticks, t)
        if i < 0 or j == len(ticks):
            reasons["no_past_rt_or_no_future_send"] += 1
            continue
        rt, rtcmd = rt_records[i]
        cmd = ticks[j]
        rt_tick, command = st.ticks[rtcmd], st.ticks[cmd]
        burst, prev = command[1], command[4]
        last_fault = bisect_right(faults, cmd)
        if last_fault and not (bisect_right(starts, rt) > bisect_right(starts, faults[last_fault-1])):
            reasons["fault_without_confirmed_retakeover"] += 1
            continue
        if (rt_tick[1] != burst or bisect_right(cuts, rt) != bisect_right(cuts, cmd)
                or chains[rtcmd] != chains[cmd]):
            reasons["crossed_control_boundary_or_send_gap"] += 1
            continue
        if prev is None or prev > t or (j and prev < ticks[j-1]):
            reasons["first_successor_unproven_or_contradictory"] += 1
            continue
        if max(t-rt, cmd-t) > ta.EEF_BUDGET_NS:
            reasons["pose_or_send_outside_diagnostic_budget"] += 1
            continue
        qi = bisect_right(q_times,t)-1
        qt = q_times[qi] if qi >= 0 else None
        if qt is not None and (t-qt > ta.Q_BUDGET_NS or st.q[qt][0] != burst
                               or bisect_right(cuts, qt) != bisect_right(cuts, cmd)):
            qt = None
        bound = bound_jaw.get(burst)
        jaw = None
        if bound is not None:
            fl, ft, transaction = bound
            if (transaction["tx_ns"] <= transaction["rx_ns"] <= ft <= t
                    and t-transaction["tx_ns"] <= ta.WRIST_BUDGET_NS
                    and bisect_right(jaw_breaks, ft) == bisect_right(jaw_breaks, cmd)):
                jaw = transaction
        ref_rt, ref_send = ticks_ref[rtcmd], ticks_ref[cmd]
        record = [f,burst,chains[cmd],*ref_rt,*ref_send,rt,prev,cmd,
                  q_ref.get(qt),qt,jaw["tx_line"] if jaw else None,
                  jaw["rx_line"] if jaw else None,bound[0] if jaw else None]
        rows.append(record)
        token = [session, side, burst, chains[cmd]]
        supports["eef"][f] = token
        if qt is not None:
            supports["eef_q"][f] = token
        if jaw:
            supports["eef_jaw"][f] = token + [jaw["tx_line"],jaw["rx_line"]]
            if qt is not None:
                supports["eef_q_jaw"][f] = supports["eef_jaw"][f]
        # Only the most informative sample needs full numerical copies; all frames retain raw row links.
        score = 2*bool(jaw) + (qt is not None)
        if score > best:
            example = {"image": dict(im), "frames_jsonl_line": f+1,
                       "video_files": segments.get(im["segment"],{}), "row": record,
                       "measured_base_3x4": rt_tick[2], "sent_base_3x4": command[3],
                       "q_measured_rad": st.q[qt][1] if qt is not None else None,
                       "jaw_transaction": jaw, "state_age_ns": t-rt, "action_lead_ns": cmd-t}
            examples = [example]
            best = score
    result = {"file": rel, "origin_path_recorded_by_recorder": spec.get("source"),
              "identity": identity, "control_fault_ns": faults, "gate_reasons": sorted(set(blocks)),
              "jaw_identity_review": bool(st.enabled and st.node != enrolled_node),
              "stream_findings": checks.values(),
              "raw_paired_can_transactions": receipts, "provenance_rows": rows, "examples": examples,
              "rejected_anchors_by_first_reason": dict(reasons),
              "diagnostic": {m: _runs(images, supports[m]) for m in MODES}}
    rows_by_frame = {r[0]:r for r in rows}
    anchors = [im["t"] for im in images]
    def window(label, t, source):
        j = bisect_left(anchors,t)
        near = []
        for im in images[max(0,j-1):min(len(images),j+2)]:
            near.append({"image": dict(im), "frames_jsonl_line": im["frame"]+1,
                         "videos": segments.get(im["segment"],{}), "decision_minus_event_ns": im["t"]-t,
                         "eef_provenance_row": rows_by_frame.get(im["frame"])})
        return {"event": label, "host_ns": t, "source":source, "around":near}
    windows = []
    if ticks:
        ln, ix = ticks_ref[ticks[0]]
        windows.append(window("first_recorded_servo_send", ticks[0], {"line":ln, "sample":ix}))
    seen_direction = set()
    for old, new in zip(receipts,receipts[1:]):
        delta = new["target_raw"] - old["target_raw"]
        if not delta:
            continue
        direction = "smaller_opening_requested" if delta < 0 else "larger_opening_requested"
        if direction not in seen_direction:
            windows.append(window(direction,new["tx_ns"],new))
            seen_direction.add(direction)
        if len(seen_direction)==2:
            break
    result["event_windows"] = windows
    return result, supports, not blocks


def detail(folder, rec, images):
    """Return candidate anchored intervals and line-level evidence, never labels or training counts."""
    folder = Path(folder)
    trajectory = rec.get("trajectory_audit") or {}
    result = {"schema":"ar5-offline-qc-evidence/1", "sessions": {}, "unique": {},
              "row_columns": ROW_COLUMNS, "diagnostic_budgets_ms":{"eef_past_and_next":100,
              "joint_past":150, "jaw_tx_age":500, "max_frame_gap_for_runs":100},
              "semantics": ("eef is causal flange feedback plus the first provable post-image SDK send. "
                    "jaw requires a paired valid past TX/RX and an explicit same-burst follow_input "
                    "confirming the active target. It is recent historical command and measured opening, "
                    "not a future jaw label. Arm and wrist transactions serialize; this test is conservative. "
                    "Raw event boot may be absent; same host is inferred from the recorder's local copy and "
                    "declared clock. Trials need visual, task and temporal review; no training counts. "
                    "Severity FAIL at episode level withholds unique counts even for an opposite-side fault; "
                    "individual stream diagnostics remain available. left_only/right_only mean only that side "
                    "has unambiguous evidence for the specified fields, not proof that the other arm never moved. "
                    "Line numbers refer to the episode-local byte-preserving log copy, not the full workstation log.")}
    blocks = set()
    for item in rec.get("findings") or []:
        if isinstance(item,dict) and (item.get("level") in ("FAIL","UNKNOWN") or item.get("code") in {
                "episode_name", "identical_pixels_across_roles"}):
            blocks.add(item["code"])
    if rec.get("image_audit") in ("FAIL","UNKNOWN"):
        blocks.add("image_gate_" + rec["image_audit"])
    for item in trajectory.get("findings", []):
        if not isinstance(item,dict):
            blocks.add("upstream_trajectory_unknown")
        elif item.get("level") == "FAIL" or item.get("code") in {
                "camera_clock_or_boot_unconfirmed","trajectory_clock_declaration_missing",
                "recorder_trajectory_warnings"}:
            blocks.add(item["code"])
    result["gate_reasons"] = sorted(blocks)
    if not images:
        result["gate_reasons"].append("no_verified_image_anchors")
    try:
        meta = _document(folder,"metadata.json")
        summary = _document(folder,"summary.json")
        begin,end = summary["start_host_ns"],summary["end_host_ns"]
        if (not meta.get("boot_id") or meta.get("sync_clock") != "CLOCK_MONOTONIC"
                or meta.get("start_host_ns") != begin or
                summary.get("trajectory",{}).get("clock") != "CLOCK_MONOTONIC"):
            blocks.add("clock_unconfirmed")
        if (trajectory.get("status") not in {"REVIEW","PASS","FAIL","UNKNOWN"}
                or not all(type(v) is int for v in [begin,end]) or begin >= end):
            blocks.add("upstream_invalid_or_recording_window_invalid")
        if any(not (begin <= im["t"] <= end and (i == 0 or images[i-1]["t"] < im["t"]))
               or (i > 0 and images[i-1]["frame"] >= im["frame"]) for i,im in enumerate(images)):
            blocks.add("image_anchor_order_or_time")
        result["gate_reasons"] = sorted(set(result["gate_reasons"]) | blocks)
        segments = {s["index"]:s.get("files",{}) for s in summary.get("segments",[]) if isinstance(s,dict)}
        by_side = defaultdict(list)
        for spec in summary.get("trajectory",{}).get("sources",[]):
            rel = spec["file"]
            role = ta._file_role(rel)
            if role is None or role[1] == "supervisor":
                continue
            session,side = role
            arm_data = trajectory.get("sessions",{}).get(session,{}).get("arms",{}).get(side,{})
            arm_data = dict(arm_data, _boot=meta.get("boot_id"))
            local_blocks = set(blocks)
            supervisor_events = trajectory.get("sessions",{}).get(session,{}).get("supervisor_events",{})
            if set(supervisor_events) & ta.FAULT_EVENTS:
                local_blocks.add("supervisor_fault_requires_session_review")
            arm, support, allowed = _arm(folder,spec,session,side,arm_data,begin,end,images,segments,local_blocks)
            result["sessions"].setdefault(session,{})[side] = arm
            by_side[side].append((session,support,allowed))
        if not images or blocks or not by_side:
            result["assessment"] = ("no_verified_image_anchors" if not images else
                                    "withheld_due_to_global_gate" if blocks else "no_arm_streams_in_copy")
            return result
        result["assessment"] = "evaluated_candidate_evidence"
        for mode in MODES:
            per_side = {}
            unique_result = {}
            ambiguous = {}
            ambiguous_frame_ids = set()
            unverified = set()
            for side in ("left","right"):
                candidates = defaultdict(list)
                possible_owners = Counter()
                for _, support, allowed in by_side[side]:
                    possible_owners.update(support["eef"].keys())
                    if allowed:
                        for f, key in support[mode].items():
                            candidates[f].append(key)
                    else:
                        unverified.update(support["eef"])
                per_side[side] = {f:keys[0] for f,keys in candidates.items() if possible_owners[f] == 1}
                conflicts = {f for f, count in possible_owners.items() if count > 1}
                ambiguous[side] = len(conflicts)
                ambiguous_frame_ids.update(conflicts)
                unique_result[side] = _runs(images,per_side[side])
            dual = {f: [key,per_side["right"][f]] for f,key in per_side["left"].items()
                    if f in per_side["right"] and key[0].startswith("ar5_dual_hardware/")
                    and key[0] == per_side["right"][f][0]}
            unique_result["both_same_session"] = _runs(images,dual)
            unique_result["ambiguous_competing_sessions"] = ambiguous
            left, right = per_side["left"], per_side["right"]
            unresolved = ambiguous_frame_ids | unverified
            frame_sets = {
                "left_only": set(left) - set(right) - unresolved,
                "right_only": set(right) - set(left) - unresolved,
                "both_same_session": set(dual) - unresolved,
                "different_sessions_overlap": (left.keys() & right.keys()) - set(dual) - unresolved,
                "ambiguous_session": ambiguous_frame_ids,
                "withheld_stream_identity_or_integrity": unverified - ambiguous_frame_ids,
            }
            classified = set().union(*frame_sets.values())
            frame_sets["without_qualifying_evidence"] = {im["frame"] for im in images} - classified
            unique_result["exclusive_frame_counts"] = {k:len(v) for k,v in frame_sets.items()}
            unique_result["exclusive_runs"] = {
                k: _runs(images, {f:[left.get(f),right.get(f)] for f in fs})
                for k,fs in frame_sets.items() if k in ("left_only","right_only","different_sessions_overlap")
            }
            result["unique"][mode] = unique_result
    except (ValueError,KeyError,TypeError,AttributeError,OSError,UnicodeError,OverflowError) as e:
        result["gate_reasons"].append("incomplete_detail: "+str(e))
        result["unique"] = {}
    return result
