"""Read archived AR5 telemetry only. No SDK, device or network access.

Public entry: audit_trajectory(folder, metadata, summary, observations_ns).
Coverage is diagnostic: samples per camera group, not training labels. Do not
substitute an unobserved resting arm, an IK solution, or an unconfirmed jaw.
"""
import bisect
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path


# Explicit audit budgets, not assumed controller timing or GR00T configuration.
EEF_BUDGET_NS = 100_000_000
Q_BUDGET_NS = 150_000_000
WRIST_BUDGET_NS = 500_000_000
# Previous field export 2026-12-01T07-29-09-337Z. A replacement device requires
# enrollment review; this software cannot interrogate the presently active station.
PREVIOUS_IDS = {"left":"__AR5_LEFT_ID__",
                "right":"__AR5_RIGHT_ID__"}
EXPECTED_MODELS = {"left": "AR5-5_0.8L-W4C5C11", "right": "AR5-5_0.8R-W4C5C11"}
FAULT_EVENTS = {"servo_exception", "cartesian_singularity", "rt_release_unconfirmed",
                "session_error", "fault", "cleanup_failed", "wrist_stalled",
                "wrist_drop_warning", "pico_unavailable"}
MOTION_EVENTS = {"targets", "servo_tx", "follow_updated"}


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _ns(v):
    if not _number(v) or not 0 <= v < 1e10:
        raise ValueError("invalid monotonic seconds")
    return round(v * 1_000_000_000)


def _byte(v):
    return type(v) is int and 0 <= v <= 255


def _pose(p):
    if not (isinstance(p, list) and len(p) == 3 and all(
            isinstance(row, list) and len(row) == 4 and all(_number(v) for v in row)
            for row in p)):
        return False
    # 3x4 is a rigid transform. Tolerance allows six-place telemetry rounding.
    for a in range(3):
        for b in range(a, 3):
            if abs(sum(p[a][j] * p[b][j] for j in range(3)) - (a == b)) > 0.003:
                return False
    det = sum(p[0][i] * (p[1][(i+1)%3]*p[2][(i+2)%3] -
                          p[1][(i+2)%3]*p[2][(i+1)%3]) for i in range(3))
    return abs(det - 1) < 0.005


def _safe_json(text):
    def reject(_):
        raise ValueError("non-finite JSON number")
    return json.loads(text, parse_constant=reject)


def _file_role(rel):
    # Never follow summary's absolute source paths back into the user's computer.
    parts = Path(rel).parts
    if len(parts) != 4 or parts[0] != "trajectory":
        return None
    family = parts[1]
    side_files = {"session.jsonl": "supervisor", "left.jsonl": "left", "right.jsonl": "right"}
    if family in ("ar5_left_hardware", "ar5_right_hardware") and parts[3] == "session.jsonl":
        return family + "/" + parts[2], family.split("_")[1]
    if family == "ar5_dual_hardware" and parts[3] in side_files:
        return family + "/" + parts[2], side_files[parts[3]]
    return None


@dataclass
class Stream:
    ticks: dict = field(default_factory=dict)  # send_ns -> (rt_ns, burst, measured, sent, immediately preceding send_ns)
    q: dict = field(default_factory=dict)  # rt_host_ns -> (burst, J1..J7 in rad)
    tx: list = field(default_factory=list)
    rx: list = field(default_factory=list)
    events: Counter = field(default_factory=Counter)
    ignored: Counter = field(default_factory=Counter)
    node: int = None
    enabled: bool = None
    robot: dict = field(default_factory=dict)
    invalid_ticks: set = field(default_factory=set)


class Findings:
    def __init__(self):
        self.messages = {}
    def add(self, level, code, evidence):
        key = level, code
        item = self.messages.setdefault(key, {"level": level, "code": code, "count": 0, "examples": []})
        item["count"] += 1
        example = str(evidence)[:240]
        if len(item["examples"]) < 3 and example not in item["examples"]:
            item["examples"].append(example)
    def values(self):
        return list(self.messages.values())


def _context(row, side, st, found, ref):
    ev = row["event"]
    if side == "supervisor":
        return
    if ev in ("paired_session", "session"):
        if row.get("arm") not in (None, side):
            found.add("FAIL", "side_mismatch", ref)
        enabled = row.get("wrist_enabled")
        if isinstance(enabled, bool):
            if st.enabled is not None and enabled != st.enabled:
                found.add("FAIL", "wrist_mode_conflict", ref)
            st.enabled = enabled
        profile = row.get("profile")
        profile = profile if isinstance(profile, dict) else {}
        node = row.get("wrist_can_node_id", profile.get("wrist_can_node_id"))
        if node is None and ev == "paired_session" and enabled is True:
            node = 1  # pair worker uses LeftWrist.NODE_ID or right_station.wrist_node_id default
        if type(node) is int:
            if st.node is not None and node != st.node:
                found.add("FAIL", "wrist_node_conflict", ref)
            st.node = node
    elif ev == "sdk_identity":
        info = row.get("robot")
        if not isinstance(info, dict):
            found.add("REVIEW", "missing_robot_identity", ref)
            return
        if info.get("type") != EXPECTED_MODELS[side] or info.get("joint_num") != 7:
            found.add("FAIL", "robot_model_or_dof_mismatch", ref)
        if info.get("id") and info["id"] != PREVIOUS_IDS[side]:
            found.add("REVIEW","hardware_id_differs_from_previous_enrollment",ref)
        if st.robot and st.robot.get("id") != info.get("id"):
            found.add("FAIL", "robot_uuid_conflict", ref)
        st.robot = {k: info.get(k) for k in ("type", "joint_num", "version", "id")}


def _ticks(row, st, begin, end, wall, found, ref):
    # The history/recent arrays are rolling duplicates. Exception-time pending
    # commands lack an accepted-send guarantee; only regular batch/tail used.
    for key in ("recent_servo_samples", "buffered_servo_samples", "last_servo_updates"):
        if isinstance(row.get(key), list):
            st.ignored["diagnostic_" + key] += len(row[key])
    if row["event"] not in ("targets", "clutch_stop"):
        return
    batch = row.get("servo_samples", [])
    if not isinstance(batch, list):
        found.add("FAIL", "invalid_servo_batch", ref)
        return
    for sample in batch:
        try:
            rt, cmd = _ns(sample["rt_host_s"]), _ns(sample["send_host_s"])
            burst = sample["burst"]
            if type(burst) is not int or burst <= 0 or rt > cmd or cmd > wall + 1:
                raise ValueError("RT/send/emit order or burst")
            previous = sample.get("prior_send_host_s")
            if previous is None:
                found.add("REVIEW", "prior_send_clock_unavailable", ref)
            else:
                previous = _ns(previous)
                if not previous < cmd or previous > rt + 1:
                    raise ValueError("previous send / RT / send order")
            measured, sent = sample["measured_base_3x4"], sample["sent_base_3x4"]
            if not (_pose(measured) and _pose(sent)):
                raise ValueError("missing/non-rigid 3x4")
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            found.add("FAIL", "invalid_nested_servo_sample", ref + " " + str(e))
            continue
        if not begin <= rt <= cmd <= end:
            st.ignored["nested_outside_window"] += 1
            continue
        item = (rt, burst, measured, sent, previous)
        if cmd in st.invalid_ticks:
            continue
        if cmd in st.ticks:
            if st.ticks[cmd] != item:
                found.add("FAIL", "conflicting_same_send_time", ref)
                del st.ticks[cmd]
                st.invalid_ticks.add(cmd)
            else:
                st.ignored["identical_duplicate_send"] += 1
            continue
        if st.ticks and cmd <= next(reversed(st.ticks)):
            found.add("FAIL", "send_time_reversal", ref)
        st.ticks[cmd] = item
    if row["event"] != "targets":
        return
    fb = row.get("feedback")
    if not isinstance(fb, dict) or "rt_joints_rad" not in fb:
        return
    try:
        t = _ns(fb["rt_receive_window"]["host_end_s"])
        q = fb["rt_joints_rad"]
        burst = row["burst"]
        if not (isinstance(q, list) and len(q) == 7 and all(_number(v) for v in q)
                and type(burst) is int and burst > 0 and t <= wall+1):
            raise ValueError("RT clock/burst/q[7]")
        if begin <= t <= end:
            if t in st.q and st.q[t] != (burst, q):
                found.add("FAIL", "conflicting_same_q_time", ref)
            else:
                st.q[t] = (burst, q)
    except (ValueError, TypeError, KeyError, OverflowError):
        found.add("FAIL", "invalid_same_packet_joints", ref)


def _wrist(row, st, t, found, ref):
    ev = row["event"]
    if ev not in ("wrist_tx", "wrist_rx"):
        return
    data, node = row.get("data"), row.get("frame_id")
    ec = row.get("ec")
    # Errors are preserved as observations; never count them as successful commands.
    if (not isinstance(ec, dict) or type(ec.get("ec")) is not int
            or ec["ec"] != 0 or row.get("error")):
        found.add("REVIEW", "wrist_transport_failed", ref)
        return
    if type(node) is not int or not isinstance(data, list) or len(data) != 8 or not all(_byte(x) for x in data):
        found.add("FAIL", "invalid_wrist_receipt", ref)
        return
    if st.node is not None and st.node != node:
        found.add("FAIL", "wrist_wrong_node", ref)
        return
    target = row.get("target_raw")
    if not _byte(target):
        found.add("FAIL", "invalid_wrist_target", ref)
        return
    if ev == "wrist_tx":
        if data[1] != target or data[0] != 0:
            found.add("FAIL", "wrist_tx_target_disagrees", ref)
            return
        st.tx.append((t,node,target))
    else:
        if row.get("valid") is not True or row.get("timely") is not True or row.get("fault") != 0:
            found.add("REVIEW", "wrist_feedback_invalid_late_or_fault", ref)
            return
        if (row.get("valid_length") != 8 or not _byte(row.get("opening_raw")) or
                row.get("opening_raw") != data[2] or data[0] != 0 or row.get("status") != data[1]
                or data[1] not in (0,1,2,3)):
            found.add("FAIL", "wrist_rx_payload_disagrees", ref)
            return
        if st.tx:
            tx_t,tx_node,tx_goal = st.tx[-1]
            if tx_t > t or tx_goal != target or tx_node != node:
                found.add("REVIEW", "wrist_rx_lacks_matching_preceding_tx", ref)
        else:
            found.add("REVIEW", "wrist_tx_may_precede_episode", ref)
        # 'arrived' is a separate test; a moving jaw may have a valid state.
        st.rx.append((t,node,data[2]))


def _coverage(st, observations):
    commands = sorted(st.ticks)
    rt = sorted((info[0], cmd, info[1]) for cmd,info in st.ticks.items())
    rt_times = [v[0] for v in rt]
    joints = sorted(st.q)
    tx = sorted(x[0] for x in st.tx)
    rx = sorted(x[0] for x in st.rx)
    valid = set()
    counts = Counter()
    lag, lead = [], []
    for i, obs in enumerate(observations):
        j, k = bisect.bisect_right(rt_times, obs)-1, bisect.bisect_right(commands, obs)
        if j >= 0 and obs-rt_times[j] <= EEF_BUDGET_NS:
            counts["past_measured_pose"] += 1
            successor = st.ticks[commands[k]] if k < len(commands) else None
            # Compact logging can omit complete batches. A later logged send is
            # only the FIRST real successor when its recorded preceding send is
            # at or before the observation anchor.
            if (successor is not None and successor[4] is not None and successor[4] <= obs
                    and commands[k]-obs <= EEF_BUDGET_NS and rt[j][2] == successor[1]):
                valid.add(i)
                lag.append((obs-rt_times[j])/1e6)
                lead.append((commands[k]-obs)/1e6)
        qj = bisect.bisect_right(joints, obs)-1
        if qj >= 0 and obs-joints[qj] <= Q_BUDGET_NS:
            counts["past_q"] += 1
            if i in valid and st.q[joints[qj]][0] == st.ticks[commands[k]][1]:
                counts["past_q_and_eef_pair_same_burst"] += 1
        for key, times in (("recent_wrist_tx",tx), ("recent_wrist_rx",rx)):
            a = bisect.bisect_right(times,obs)-1
            if a >= 0 and obs-times[a] <= WRIST_BUDGET_NS:
                counts[key] += 1
    counts["cartesian_causal_pairs"] = len(valid)
    coverage = {k:counts[k] for k in ("past_measured_pose", "cartesian_causal_pairs", "past_q",
            "past_q_and_eef_pair_same_burst","recent_wrist_tx","recent_wrist_rx")}
    coverage["paired_state_lag_ms"] = _distribution(lag)
    coverage["paired_action_lead_ms"] = _distribution(lead)
    return coverage, valid


def _distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"p50":ordered[(len(ordered)-1)//2], "p95":ordered[math.ceil(.95*len(ordered))-1],
            "max":ordered[-1]}


def _pose_step(first, following):
    distance = math.dist([a[3] for a in first], [a[3] for a in following]) * 1000
    trace = sum(first[i][j]*following[i][j] for i in range(3) for j in range(3))
    angle_deg = math.degrees(math.acos(min(1., max(-1., (trace-1.)/2.))))
    return distance, angle_deg


def _span(rows):
    return [min(rows),max(rows)] if rows else None


def _stream_result(st, obs):
    coverage, anchors = _coverage(st, obs)
    times = sorted(st.ticks)
    gaps_ms, sent_mm, sent_deg, measured_mm = [], [], [], []
    for a,b in zip(times,times[1:]):
        ainfo,binfo = st.ticks[a],st.ticks[b]
        if ainfo[1] == binfo[1]:
            gaps_ms.append((b-a)/1e6)
            step_mm,step_deg = _pose_step(ainfo[3],binfo[3])
            sent_mm.append(step_mm)
            sent_deg.append(step_deg)
            measured_mm.append(_pose_step(ainfo[2],binfo[2])[0])
    qranges = [_span([rec[1][j] for rec in st.q.values()]) for j in range(7)] if st.q else None
    return {"identity": st.robot, "wrist_enabled":st.enabled, "expected_can_id":st.node,
            "events":dict(st.events), "ignored":dict(st.ignored),
            "successful_servo_samples":len(st.ticks), "send_span_host_ns":_span(st.ticks),
            "same_burst_send_gap_ms":_distribution(gaps_ms),
            "same_burst_sent_translation_step_mm":_distribution(sent_mm),
            "same_burst_sent_rotation_step_deg":_distribution(sent_deg),
            "same_burst_measured_translation_step_mm":_distribution(measured_mm),
            "q_minmax_rad_J1_to_J7":qranges,
            "same_packet_q_samples":len(st.q), "q_span_host_ns":_span(st.q),
            "wrist_tx_accepted":len(st.tx), "wrist_rx_healthy_timely":len(st.rx),
            "wrist_tx_raw_range":_span([x[2] for x in st.tx]),
            "wrist_rx_raw_range":_span([x[2] for x in st.rx]), "coverage":coverage}, anchors


def audit_trajectory(folder, metadata, summary, observations_ns):
    """Report field evidence and per-side causal pairing coverage; never create labels."""
    folder = Path(folder)
    found = Findings()
    obs = [x for x in observations_ns if type(x) is int and x >= 0]
    result = {"status":"UNKNOWN","findings":[], "sessions":{}, "sides":[], "coverage":{
        "camera_group_denominator":len(obs),"anchor":"max(camera_host_ns.values())",
        "eef_past_and_next_budget_ms":EEF_BUDGET_NS/1e6,"joint_past_budget_ms":Q_BUDGET_NS/1e6,
        "wrist_past_diagnostic_budget_ms":WRIST_BUDGET_NS/1e6,
        "single_session_both_sides_cartesian_pairs":0},
        "label_scope":"Cartesian flange in the corresponding robot base, host-clock evidence only; no joint command stream inferred."}
    if not isinstance(metadata, dict) or not isinstance(summary, dict):
        found.add("FAIL","missing_episode_metadata_or_summary",folder.name)
        return _done(result,found)
    begin, end = summary.get("start_host_ns"), summary.get("end_host_ns")
    if (type(begin) is not int or type(end) is not int or not 0 <= begin <= end
            or metadata.get("start_host_ns") != begin):
        found.add("FAIL","invalid_episode_clock_window",folder.name)
        return _done(result,found)
    if metadata.get("sync_clock") != "CLOCK_MONOTONIC" or not metadata.get("boot_id"):
        found.add("REVIEW","camera_clock_or_boot_unconfirmed",folder.name)
    if (not obs or len(obs)!=len(observations_ns) or any(b<=a for a,b in zip(obs,obs[1:]))
            or any(x < begin or x > end for x in obs)):
        found.add("FAIL","invalid_or_missing_camera_anchors",folder.name)
    trajectory = summary.get("trajectory")
    if not isinstance(trajectory,dict):
        trajectory = {}
    if trajectory.get("clock") != "CLOCK_MONOTONIC":
        found.add("REVIEW","trajectory_clock_declaration_missing",folder.name)
    if trajectory.get("warnings"):
        found.add("REVIEW","recorder_trajectory_warnings",trajectory.get("warnings"))
    declared = {}
    declarations = trajectory.get("sources")
    if not isinstance(declarations,list):
        if trajectory:
            found.add("FAIL","invalid_trajectory_source_manifest",folder.name)
        declarations = []
    for spec in declarations:
        if not isinstance(spec,dict) or not isinstance(spec.get("file"),str) or not _file_role(spec["file"]):
            found.add("FAIL","invalid_trajectory_source_path",folder.name)
            continue
        key = spec["file"]
        if key in declared:
            found.add("FAIL","duplicate_traj_source",key)
        declared[key] = spec
    base = folder / "trajectory"
    actual = {p.relative_to(folder).as_posix():p for p in base.glob("*/*/*.jsonl")} if base.is_dir() else {}
    if set(declared) != set(actual):
        found.add("FAIL","declared_vs_actual_trajectory_files",str(sorted(set(declared)^set(actual))[:5]))
    if not actual:
        found.add("UNKNOWN","no_copied_trajectory",folder.name)
    streams = {}
    total = Counter()
    for rel,path in sorted(actual.items()):
        role = _file_role(rel)
        if not role or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
            found.add("FAIL","invalid_actual_source",rel)
            continue
        session,side = role
        st = streams.setdefault(session,{}).setdefault(side,Stream())
        context = path.with_suffix(".context.json")
        if context.is_file():
            try:
                if not context.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("path escaped episode directory")
                ctx = _safe_json(context.read_text(encoding="utf-8"))
                for row in ctx["startup_events"]:
                    _context(row,side,st,found,rel+":startup context")
            except (OSError,UnicodeError,ValueError,KeyError,TypeError,AttributeError) as e:
                found.add("FAIL","malformed_session_context",rel+" "+str(e))
        earliest = latest = None
        try:
            with path.open(encoding="utf-8") as f:
                for lineno,line in enumerate(f,1):
                    ref = f"{rel}:{lineno}"
                    if not line.endswith("\n"):
                        found.add("FAIL","incomplete_jsonl_line",ref)
                    try:
                        row = _safe_json(line)
                        ts,ev = _ns(row["t"]), row["event"]
                        if not isinstance(ev,str):
                            raise ValueError("event type")
                    except (ValueError,KeyError,TypeError,OverflowError):
                        found.add("FAIL","malformed_event",ref)
                        continue
                    if latest is not None and ts < latest:
                        found.add("FAIL","event_time_reversal",ref)
                    earliest = ts if earliest is None else min(ts,earliest)
                    latest = ts if latest is None else max(ts,latest)
                    st.events[ev]+=1
                    if not begin <= ts <= end:
                        found.add("FAIL","outer_event_outside_episode",ref)
                        continue
                    _context(row,side,st,found,ref)
                    if ev in FAULT_EVENTS or (ev == "clutch_stop" and row.get("reason") == "servo_ik_rejected"):
                        found.add("REVIEW","recorded_control_fault",ref+" "+ev)
                    if ev == "log_detail_reduced":
                        found.add("REVIEW","teleop_log_decimated",ref)
                    if side != "supervisor":
                        _ticks(row,st,begin,end,ts,found,ref)
                        _wrist(row,st,ts,found,ref)
        except (OSError,UnicodeError) as e:
            found.add("FAIL","unreadable_jsonl",ref if earliest is not None else rel)
        spec = declared.get(rel,{})
        if (spec.get("events") != dict(st.events) or spec.get("first_host_ns") != earliest
                or spec.get("last_host_ns") != latest):
            found.add("FAIL","source_event_summary_disagrees",rel)
        total.update(st.events)
    if trajectory and (trajectory.get("events") != sum(total.values()) or
            trajectory.get("motion_events") != sum(total[k] for k in MOTION_EVENTS)):
        found.add("FAIL","trajectory_event_totals_disagree",folder.name)
    if len(streams)>1:
        found.add("REVIEW","multiple_teleop_sessions_no_automatic_merge",list(streams))
    all_sides = set()
    both = Counter()
    for session,rolemap in streams.items():
        sides={}
        cover={}
        for side,st in rolemap.items():
            if side == "supervisor":
                continue
            all_sides.add(side)
            sides[side],cover[side] = _stream_result(st,obs)
            if not st.robot.get("id"):
                found.add("REVIEW","missing_controller_identity",session+'/'+side)
            if not st.ticks:
                found.add("UNKNOWN","no_canonical_cartesian_ticks",session+'/'+side)
            elif len(cover[side]) != len(obs):
                found.add("REVIEW","partial_frame_to_servo_coverage",session+'/'+side)
            coverage = sides[side]["coverage"]
            if not st.q:
                found.add("REVIEW","no_time_verified_seven_joint_state",session+'/'+side)
            elif coverage["past_q_and_eef_pair_same_burst"] != len(obs):
                found.add("REVIEW","partial_causal_seven_joint_coverage",session+'/'+side)
            if st.enabled is False:
                found.add("REVIEW","arm_only_without_jaw_labels",session+'/'+side)
            elif st.enabled is not True or st.node is None or not st.tx or not st.rx:
                found.add("REVIEW","jaw_command_or_feedback_unverified",session+'/'+side)
            elif min(coverage["recent_wrist_rx"],coverage["recent_wrist_tx"]) != len(obs):
                found.add("REVIEW","sparse_jaw_evidence_at_image_times",session+'/'+side)
        if set(sides)=={"left","right"}:
            both.update(cover["left"] & cover["right"])
            lid=sides["left"]["identity"].get("id")
            if lid is not None and lid==sides["right"]["identity"].get("id"):
                found.add("FAIL","same_uuid_on_both_arms",session)
        if session.startswith("ar5_dual_hardware") and set(sides)!={"left","right"}:
            found.add("REVIEW","missing_dual_worker",session)
        result["sessions"][session]={"arms":sides,"supervisor_events":dict(rolemap["supervisor"].events) if "supervisor" in rolemap else {}}
    if all_sides and (len(all_sides)<2 or not both):
        found.add("REVIEW","no_same_session_bimanual_coverage",folder.name)
    if actual and not all_sides:
        found.add("UNKNOWN","only_supervisor_data",folder.name)
    result["sides"] = sorted(all_sides)
    result["coverage"]["single_session_both_sides_cartesian_pairs"] = sum(n == 1 for n in both.values())
    result["coverage"]["ambiguous_between_dual_sessions"] = sum(n > 1 for n in both.values())
    return _done(result,found)


def _done(result, found):
    results = found.values()
    levels = {m["level"] for m in results}
    result["findings"] = results
    result["status"] = next((l for l in ("FAIL","UNKNOWN","REVIEW") if l in levels), "PASS")
    return result
