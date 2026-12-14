"""Read sealed frame indexes against the file/decoder evidence in the handover audit."""

import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

ROLES = ("cam_high", "cam_left_wrist", "cam_right_wrist")
# A diagnostic discontinuity threshold. The training grid needs its own gap policy.
GAP_NS = 100_000_000
# These REVIEW findings do not establish trustworthy frame time / camera identity.
REVIEW_BLOCKERS = {
    "host_dequeue_camera_clock", "episode_name", "identical_pixels_across_roles",
    "all_pixels_identical_in_segment", "unindexed_video",
}


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _read_images(folder, capture):
    images = []
    previous = None
    segment_counts = Counter()
    start, end = capture.get("start_host_ns"), capture.get("end_host_ns")
    ms = capture.get("sync_tolerance_ms")
    if not (_integer(start, 1) and (end is None or _integer(end, start + 1)) and
            type(ms) in (int, float) and math.isfinite(ms) and 0 < ms <= 1e8):
        return [], "recording window or tolerance missing"
    path = folder / "frames.jsonl"
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        return [], "frame index unavailable"
    line_num = 0
    run = -1
    try:
        with path.open("rb") as stream:
            for line_num, raw in enumerate(stream, 1):
                row = json.loads(raw)
                if not isinstance(row, dict) or not raw.endswith(b"\n"):
                    raise ValueError("incomplete frame index row")
                frame = row.get("frame")
                segment, local = row.get("segment"), row.get("video_frame")
                ts = row.get("camera_host_ns")
                if not (_integer(frame) and frame == line_num - 1 and _integer(segment)
                        and _integer(local) and segment_counts[segment] == local):
                    raise ValueError("invalid frame/segment offset")
                if not isinstance(ts, dict) or set(ts) != set(ROLES) or not all(
                        _integer(t, start) and (end is None or t <= end) for t in ts.values()):
                    raise ValueError("invalid camera times")
                lo, median, hi = sorted(ts.values())
                if not (_integer(row.get("monotonic_ns")) and row["monotonic_ns"] == median
                        and _integer(row.get("skew_ns")) and hi-lo == row["skew_ns"]
                        and hi-lo <= round(ms*1_000_000)):
                    raise ValueError("invalid triplet median/skew")
                if previous is None:
                    if segment != 0:
                        raise ValueError("invalid first segment")
                    boundary = True
                else:
                    if segment not in (previous["segment"], previous["segment"]+1):
                        raise ValueError("nonconsecutive segment")
                    gaps = [ts[r]-previous["camera_host_ns"][r] for r in ROLES]
                    if min(gaps) <= 0:
                        raise ValueError("nonmonotonic camera time")
                    boundary = segment != previous["segment"] or max(gaps) > GAP_NS
                run += int(boundary)
                current = dict(frame=frame, segment=segment, video_frame=local, t=hi,
                               camera_host_ns=ts, break_before=boundary, image_run=run)
                segment_counts[segment] += 1
                images.append(current)
                previous = current
    except (ValueError, UnicodeError, OSError, RecursionError) as error:
        return [], f"frames.jsonl:{line_num}: {error}"
    return images, None if images else "empty frame index"


def _orphan_video(path):
    """Describe independent media evidence without assigning it to an index or view."""
    result = dict(file=path.name, role_from_filename=None, segment_from_filename=None,
                  decoded_frames=None, indexed_frame_linkage=None, errors=[])
    match = re.fullmatch(r"(cam_high|cam_left_wrist|cam_right_wrist)(?:_part([0-9]{3,}))?\.avi", path.name)
    if not match:
        result["errors"].append("unrecognized filename, skipped")
        return result
    part = match[2]
    if part and (int(part) < 2 or part != f"{int(part):03d}"):
        result["errors"].append("noncanonical part number, skipped")
        return result
    result.update(role_from_filename=match[1], segment_from_filename=int(part or 1)-1)
    if path.is_symlink() or not path.is_file():
        result["errors"].append("symlink or non-regular file, skipped")
        return result
    # Force local AVI demuxing. A truncated header may fail a probe or strict decode.
    source = ["-protocol_whitelist", "file", "-f", "avi", "-i", str(path)]
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                "stream=codec_type,codec_name,width,height,nb_frames",
                                "-of", "json", *source], capture_output=True, text=True)
        if probe.returncode or probe.stderr.strip():
            raise ValueError(probe.stderr.strip()[-500:] or "probe failed")
        streams = json.loads(probe.stdout)["streams"]
        result["probe_streams"] = streams
        if len(streams) != 1 or streams[0].get("codec_name") != "mjpeg":
            result["errors"].append("unexpected stream count or codec")
    except (OSError, ValueError, KeyError) as exc:
        result["errors"].append(f"ffprobe: {exc}")
    try:
        decode = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror",
                                 "-err_detect", "explode", *source, "-map", "0:v:0", "-an",
                                 "-vsync", "0", "-threads", "1", "-progress", "pipe:1",
                                 "-nostats", "-f", "null", "-"], capture_output=True, text=True)
        if decode.returncode or decode.stderr.strip() or "progress=end" not in decode.stdout.splitlines():
            raise ValueError(decode.stderr.strip()[-500:] or "strict decode incomplete")
        counts = [int(s[6:]) for s in decode.stdout.splitlines() if s.startswith("frame=")]
        if not counts:
            raise ValueError("missing decoded frame count")
        result["decoded_frames"] = counts[-1]
    except (OSError, ValueError) as exc:
        result["errors"].append(f"ffmpeg: {exc}")
    return result


def camera_detail(folder, rec):
    """Return candidate frame anchors and measurements. Read inputs only."""
    folder = Path(folder)
    capture = rec.get("capture") or {}
    findings = [f["code"] for f in rec.get("findings", []) if isinstance(f, dict) and "code" in f]
    status = rec.get("image_audit", "UNKNOWN")
    blocked = set(findings) & REVIEW_BLOCKERS
    if status not in ("PASS", "REVIEW"):
        blocked.add("image_audit_" + str(status))
    images, index_error = _read_images(folder, capture)
    if index_error:
        blocked.add(index_error)
    count = Counter(im["segment"] for im in images)
    videos = rec.get("videos") or []
    by_key = {(v["segment"], v["role"]): v for v in videos}
    segments = sorted(set(count) | {s for s, r in by_key})
    declared = set()
    totals = {}
    evidence = []
    for role in ROLES:
        missing_total = 0
        known = bool(segments)
        for seg in segments:
            video = by_key.get((seg, role), {})
            path = video.get("path")
            if path:
                declared.add(path)
            expected = count.get(seg) if not index_error else None
            decoded = video.get("decoded_frames")
            deficit = surplus = None
            if expected is None or not _integer(decoded):
                reason = "invalid_or_missing_index" if expected is None else "decode_count_unavailable"
                if not video:
                    reason += ":no_segment_video_evidence"
                known = False
            else:
                deficit, surplus = max(0, expected-decoded), max(0, decoded-expected)
                missing_total += deficit
                reason = None
            if deficit or surplus or reason:
                blocked.add("unresolved_index_decode_counts")
            evidence.append(dict(role=role, segment=seg, file=path, indexed_frames=expected,
                                 handover_expected_frames=video.get("expected_frames"),
                                 decoded_frames=decoded, missing_vs_index=deficit, extra_vs_index=surplus,
                                 reason=reason))
        totals[role] = missing_total if known else None
    orphan_avi = []
    if folder.is_dir() and not folder.is_symlink():
        orphan_avi = sorted(p.name for p in folder.glob("*.avi") if p.name not in declared)
        if orphan_avi:
            blocked.add("avi_without_audited_segment")
    start, end = capture.get("start_host_ns"), capture.get("end_host_ns")
    duration = (end-start)/1e9 if _integer(start, 1) and _integer(end, start+1) else None
    if duration is None:
        blocked.add("recording_window_incomplete")
    return ([] if blocked else images), dict(
        image_audit=status, image_finding_codes=findings, candidate_blockers=sorted(blocked),
        capture_duration_s=duration,
        recorded_span_s=(images[-1]["t"]-images[0]["t"])/1e9 if images else None,
        recorded_span_basis="latest camera_host_ns, last minus first validated indexed group",
        strict_index_rows=len(images) if not index_error else None,
        diagnostic_continuity_gap_ms=GAP_NS/1e6, segment_decode_evidence=evidence,
        missing_vs_index_by_role=totals, unaudited_avi=orphan_avi,
        unindexed_avi_media_evidence=[_orphan_video(folder/name) for name in orphan_avi],
        queue_dropped_triplets=capture.get("queue_drops"),
        matcher_dropped_individual_frames=capture.get("matcher_drops"),
        upstream_exposure_loss=None,
        stop_reason=capture.get("stop_reason"), image_capture_complete=capture.get("image_capture_complete"),
    )
