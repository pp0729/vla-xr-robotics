"""Offline QC for the frozen 2026-12-03 left-arm batch and its confirmed wrist-camera roles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import audit_episodes as original
from qc_camera import camera_detail
from qc_detail import detail

DOCUMENTED_ZIP = "2bfdf1469d50d75083ae526ce18a03fe0e51bf7bbc18f2d1c446e2713188298a"
HUMAN = ("operator_participating_side", "operator_task_language", "operator_success",
         "operator_view_identity_privacy", "operator_background_people", "operator_split_group",
         "operator_disposition", "operator_reason")
PRESENT = ("audit.json", "episodes.csv", "batch_files.sha256")
COUNT_MODES = ("eef", "eef_q", "eef_jaw", "eef_q_jaw")
COUNT_SIDES = ("left", "right", "both_same_session")


def small_json(path):
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


def candidate_meta(root, name):
    folder = root/name
    if folder.is_symlink() or not folder.is_dir():
        return {"episode":name, "directory_status":"missing_or_link"}
    m, s = (small_json(folder/f) for f in ("metadata.json","summary.json"))
    trajectory = s.get("trajectory")
    sources = trajectory.get("sources",[]) if isinstance(trajectory,dict) else []
    sessions = set()
    for item in sources if isinstance(sources,list) else ():
        rel = item.get("file") if isinstance(item,dict) else None
        if isinstance(rel,str):
            parts = Path(rel).parts
            if len(parts)==4 and parts[0]=="trajectory":
                sessions.add("/".join(parts[1:3]))
    return {"episode":name, "start_utc":m.get("start_utc"), "phase":m.get("phase"),
            "stop_reason":s.get("stop_reason"), "frames":s.get("frames_per_camera"), "sessions":sorted(sessions)}


def git_id(repository, ref):
    if not repository.is_dir() or not shutil.which("git"):
        return None
    p = subprocess.run(["git", "-C", str(repository), "rev-parse", "--verify", ref+"^{commit}"],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def stamp(root, name):
    path = root/name
    if path.is_symlink() or not path.is_dir():
        return None
    try:
        return original.directory_stamp(path)
    except OSError:
        return None


def coverage_columns():
    for mode in COUNT_MODES:
        for side in COUNT_SIDES:
            for field in ("frames", "run_count"):
                yield mode, side, field, f"{side}_{mode}_{field}"


def left_windows(aligned, camera, mode):
    if camera.get("candidate_blockers") or aligned.get("gate_reasons"):
        return None
    streams = [sides["left"] for sides in aligned.get("sessions", {}).values() if "left" in sides]
    if not streams or any(stream.get("gate_reasons") for stream in streams):
        return None
    if "jaw" in mode and any(stream.get("jaw_identity_review") for stream in streams):
        return None
    coverage = aligned.get("unique", {}).get(mode, {}).get("left")
    if not coverage or coverage.get("frames") is None:
        return None
    return sum(max(0, run["frames"] - 15) for run in coverage["runs"])


def enrich(path, root, project, names, selected_by, before, scope):
    records = json.loads((path/"audit.json").read_text(encoding="utf-8"))
    with (path/"episodes.csv").open(encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        fields, rows = list(rdr.fieldnames), list(rdr)
    adds = ["start_utc","capture_duration_s","recorded_span_s","telemetry_log_sides","machine_review_reasons",
            *[k for *_,k in coverage_columns()],
            *[f"left_{mode}_16_frame_windows" for mode in COUNT_MODES],*HUMAN]
    fields.extend(x for x in adds if x not in fields)
    rows = {row["episode"]:row for row in rows}
    if list(rows)!=names or records["selection"]!=names:
        raise ValueError("基础报告与冻结的 ID 清单不符")
    unstable = []
    for ep in records["episodes"]:
        name = ep["episode"]
        folder, row = root/name, rows[name]
        flags = [str(f.get("code")) for f in ep.get("findings",[]) + ep["trajectory_audit"].get("findings",[]) if isinstance(f,dict)]
        supplement = {"kind":"offline diagnostic coverage; pending visual review and action-contract validation"}
        camera = {}
        if before[name] is None or stamp(root,name)!=before[name] or "source_changed" in flags:
            supplement["unavailable_reason"] = "input_unavailable_or_changed"
        else:
            try:
                images, camera = camera_detail(folder,ep)
                supplement["camera"] = camera
                supplement["aligned"] = detail(folder,ep,images)
            except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
                supplement["unavailable_reason"] = "detail_incomplete: "+repr(exc)
        if stamp(root,name)!=before[name]:
            camera = {}
            supplement = {"unavailable_reason":"input_changed_during_audit; hashes and results require a stable rerun"}
        if "unavailable_reason" in supplement:
            flags.append(supplement["unavailable_reason"])
            if "changed" in supplement["unavailable_reason"]:
                unstable.append(name)
        aligned = supplement.get("aligned", {})
        flags.extend(camera.get("candidate_blockers", []))
        flags.extend(aligned.get("gate_reasons", []))
        session_gates = []
        for session, sides in aligned.get("sessions", {}).items():
            for side, stream in sides.items():
                for reason in stream.get("gate_reasons", []):
                    session_gates.append(f"{session}/{side}: {reason}")
                if stream.get("jaw_identity_review"):
                    session_gates.append(f"{session}/{side}: wrist_node_requires_review")
        flags.extend(session_gates)
        # A failed prerequisite leaves coverage unknown. Measured zero in an
        # assessable scope is retained as zero in the corresponding diagnostic fields.
        if not aligned.get("gate_reasons") and not camera.get("candidate_blockers"):
            for mode, side, field, col in coverage_columns():
                row[col] = aligned.get("unique", {}).get(mode, {}).get(side, {}).get(field)
        row.update(start_utc=ep.get("capture",{}).get("start_utc"),
                   capture_duration_s=camera.get("capture_duration_s"),
                   recorded_span_s=camera.get("recorded_span_s"),
                   telemetry_log_sides="|".join(ep["trajectory_audit"].get("sides",[])),
                   machine_review_reasons="|".join(dict.fromkeys(flags)))
        for mode in COUNT_MODES:
            row[f"left_{mode}_16_frame_windows"] = left_windows(aligned, camera, mode)
        ep["field_qc"] = supplement
    xr, groot = project/"managed-repos/xr", project/"managed-repos/groot"
    records["field_qc_context"] = {"selection_provenance":selected_by,
        "source_archive_sha256":DOCUMENTED_ZIP,
        "prior_report_sha256": scope["previous_audit_json_sha256"],
        "previous_qc_zip_sha256": scope["previous_qc_zip_sha256"],
        "previous_batch_manifest_sha256": scope["previous_batch_manifest_sha256"],
        "same_file_inventory_as_previous_qc": (
            hashlib.sha256((path / "batch_files.sha256").read_bytes()).hexdigest()
            == scope["previous_batch_manifest_sha256"]),
        "training_side_declared_by_operator": "left",
        "camera_role_serials": {role: sn for role, (_, sn) in original.DEVICES.items()},
        "camera_assignment_evidence": "2026-12-03 operator confirmed VD is physically on the left wrist; right BK and overhead serial agree with the batch metadata and the operator preview.",
        "window_count_semantics": "Overlapping starts within single qualified left-arm runs of at least 16 consecutive recorded camera groups. No padding, no bridging across runs. Blank means unavailable. Jaw evidence certifies a historical command and opening, not a future target; windows are diagnostic candidates.",
        "unavailable_or_unstable_inputs":unstable,
        "review_program_sha256": hashlib.sha256(Path(sys.argv[0]).read_bytes()).hexdigest(),
        "local_git_refs_at_qc_not_runtime": {"management_HEAD":git_id(project,"HEAD"),
            "xr_integration":git_id(xr,"refs/vla/integration"),
            "groot_training":git_id(groot,"refs/heads/managed/ar5-training"),
            "xr_p07":git_id(xr,"refs/tags/field-associated/p07-dual-code")},
        "assessment":"Coverage is diagnostic. Actual episode outcome, privacy, task language, split and release require review. CSV holds operator annotations. Null means unknown.",
        "source_rows":"Line numbers in episode copies of SDK/CAN JSONL are 1-based. Original event bytes were retained by the recorder. See batch_files.sha256 for file identities."}
    if not records["field_qc_context"]["same_file_inventory_as_previous_qc"]:
        print("提示：本轮文件清单与上次 30 条质检的清单不同。请对照两份 batch_files.sha256。", flush=True)
    with (path/"audit.json").open("w",encoding="utf-8") as out_json:
        json.dump(records,out_json,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        out_json.write("\n")
    with (path/"episodes.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows.values())


def main():
    parser = argparse.ArgumentParser(description="2026-12-03 左臂 30 条离线质检。自动复用已核实的原始 ID；物理左腕 VD。")
    parser.add_argument("--root",type=Path,help="已核实的原始采集目录，用于外盘/迁移副本")
    args = parser.parse_args()
    if sys.version_info < (3,10):
        raise ValueError("需要 Python 3.10+")
    for binary in ("ffprobe","ffmpeg"):
        if not shutil.which(binary):
            print(f"提示：找不到 {binary}，视频解码将记为未核实。", file=sys.stderr)
    with ZipFile(sys.argv[0]) as package:
        scope = json.loads(package.read("batch_scope.json"))
    root = (args.root or Path(scope["original_data_root"])).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("采集根目录不存在："+str(root))
    names = scope["episodes"]
    selected_by = {"method": "reuse_operator_confirmed_episode_ids_from_prior_report",
                   "basis": scope["basis"], "identified_count": len(names),
                   "operator_reported_count": 30, "roster": [candidate_meta(root, name) for name in names]}
    project = (Path.home()/"projects/vla-robotics-pipeline").resolve()
    if not project.is_dir():
        raise ValueError("找不到既有管理工程："+str(project))
    base = (project/"local-audit/real-data").resolve()
    if base==root or root in base.parents:
        raise ValueError("审计输出须位于原始目录外")
    base.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="ar5-left-vd-",dir=base))
    print("选入 %d/30，审计输出 %s"%(len(names),run),flush=True)
    before = {name:stamp(root,name) for name in names}
    with tempfile.TemporaryDirectory(dir=run) as td:
        work = Path(td)
        chosen = work/"selection.txt"
        chosen.write_text("\n".join(names)+"\n",encoding="utf-8")
        partial = work/"review"
        original.run(root,30,partial,chosen)
        enrich(partial,root,project,names,selected_by,before,scope)
        for fn in PRESENT:
            if not (partial/fn).is_file():
                raise ValueError("报告不完整，缺少 "+fn)
        partial.rename(run/"report")
    result_zip = run / "AR5_LeftVD_QC_results.zip"
    work_zip = run / ".pending-results.zip"
    with ZipFile(work_zip, "x", compression=ZIP_DEFLATED) as archive:
        for name in PRESENT:
            archive.write(run / "report" / name, arcname=name)
    work_zip.rename(result_zip)
    print("质检完成，请上传此文件：", result_zip, sep="\n", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print("质检未完成：", exc, file=sys.stderr)
        sys.exit(1)
