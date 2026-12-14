#!/usr/bin/env python3
"""Read-only audit of the AR5 ar5-real-rgb/1 recorder output (standard library + FFmpeg)."""
import argparse
from collections import Counter
from fractions import Fraction
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

ROLES = ("cam_high", "cam_left_wrist", "cam_right_wrist")
DEVICES = dict(zip(ROLES, (
    ("usb-8086-0b3a-sn-__AR5_CAM_HIGH_SERIAL__", "__AR5_CAM_HIGH_SERIAL__"),
    ("usb-2bc5-0840-sn-__AR5_CAM_LEFT_WRIST_SERIAL__", "__AR5_CAM_LEFT_WRIST_SERIAL__"),
    ("usb-2bc5-0840-sn-__AR5_CAM_RIGHT_WRIST_SERIAL__", "__AR5_CAM_RIGHT_WRIST_SERIAL__"))))
SEVERITY = ("PASS", "REVIEW", "UNKNOWN", "FAIL")


class Checks:
    def __init__(self):
        self.items = {}

    def flag(self, level, code, detail):
        finding = self.items.setdefault(code, {"level": level, "code": code, "count": 0, "examples": []})
        finding["count"] += 1
        if len(finding["examples"]) < 3:
            finding["examples"].append(str(detail))

    def status(self):
        return max(["PASS"] + [v["level"] for v in self.items.values()], key=SEVERITY.index)


def jint(v, lower=0):
    return type(v) is int and v >= lower


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def obj(v):
    return v if isinstance(v, dict) else {}


def medstats(values, divisor=1):
    if not values:
        return {}
    s = sorted(values)
    return {"n": len(s), "min": s[0]/divisor, "p50": statistics.median(s)/divisor,
            "p95": s[math.ceil(.95*len(s))-1]/divisor, "max": s[-1]/divisor}


def clock_stats(values):
    d = [b-a for a,b in zip(values, values[1:])]
    return {"samples": len(values), "fps_observed": (len(d)*1e9/(values[-1]-values[0])
            if d and values[-1] > values[0] else None), "gap_ms": medstats(d, 1e6)}


def strict_json(raw):
    def invalid(value):
        raise ValueError("nonfinite JSON number " + value)
    return json.loads(raw, parse_constant=invalid)


def read_doc(folder, name, ck):
    try:
        p = folder/name
        if p.is_symlink():
            raise ValueError("refusing symlink")
        data = strict_json(p.read_text(encoding="utf-8"))
        if not isinstance(data,dict):
            raise ValueError("not an object")
        return data
    except (OSError, ValueError, UnicodeError) as exc:
        ck.flag("FAIL", "read_"+name, exc)
        return {}


def directory_stamp(folder):
    """Cheap post-read race check in addition to the per-file content manifest."""
    stamp = {}
    for path in sorted(folder.rglob("*")):
        stat = path.lstat()
        stamp[path.relative_to(folder).as_posix()] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return stamp


def file_inventory(folder, ck):
    rows = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            ck.flag("FAIL", "symlink_input", p.relative_to(folder))
            continue
        if not p.is_file():
            continue
        try:
            name = p.relative_to(folder).as_posix()
            if any(c in name for c in ("\n","\r","\\")):
                raise ValueError("not representable in sha256sum manifest")
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda:f.read(4*1024*1024), b""):
                    h.update(block)
            rows[name] = h.hexdigest()
        except (OSError,ValueError) as exc:
            ck.flag("FAIL", "unreadable_input", str(p)+": "+str(exc))
    return rows


def inspect_headers(folder, meta, summ, ck):
    if meta.get("format")!="ar5-real-rgb/1" or summ.get("format")!="ar5-real-rgb/1":
        ck.flag("FAIL","schema","Expected ar5-real-rgb/1 in metadata and summary")
    if meta.get("episode") != folder.name:
        ck.flag("REVIEW","episode_name","directory differs from metadata.episode")
    if meta.get("frame_index") != "frames.jsonl" or meta.get("summary") != "summary.json":
        ck.flag("FAIL","manifest_paths","expected frames.jsonl and finalized summary.json")
    if meta.get("sync_clock") != "CLOCK_MONOTONIC" or not meta.get("boot_id"):
        ck.flag("UNKNOWN","clock_identity","missing/unsupported sync_clock or boot_id")
    start,end=meta.get("start_host_ns"),summ.get("end_host_ns")
    if not jint(start,1) or not jint(end,1) or end <= start or summ.get("start_host_ns")!=start:
        ck.flag("FAIL","bounds","inconsistent recording window")
    if meta.get("phase")!="saved" or summ.get("phase")!="saved" or summ.get("error"):
        ck.flag("FAIL","unfinished", str((meta.get("phase"),summ.get("phase"),summ.get("error"))))
    if meta.get("camera_names")!=list(ROLES) or set(obj(meta.get("cameras")))!=set(ROLES):
        ck.flag("FAIL","role_manifest","camera name/order or camera mapping mismatches site profile")
    for role in ROLES:
        cam=obj(obj(meta.get("cameras")).get(role))
        uid,sn=DEVICES[role]
        if cam.get("device_id")!=uid or cam.get("serial")!=sn or cam.get("role")!=role:
            ck.flag("FAIL","camera_identity", (role,cam.get("device_id"),cam.get("serial"),cam.get("role")))
        if "id" in cam and cam["id"] != uid:
            ck.flag("FAIL","camera_id_disagrees",role)
        if cam.get("timestamp_source") == "host_dequeue":
            ck.flag("REVIEW","host_dequeue_camera_clock",role)
        elif cam.get("timestamp_source") != "v4l2_monotonic":
            ck.flag("UNKNOWN","unknown_camera_clock",role)
    q=summ.get("queue_drops")
    md=summ.get("matcher_drops")
    if not jint(q) or not isinstance(md,dict) or set(md)-set(ROLES) or not all(jint(x) for x in obj(md).values()):
        ck.flag("FAIL","drop_counters","invalid queue_drops/matcher_drops")
    elif q or any(md.values()):
        ck.flag("REVIEW","reported_drops",{"queue":q,"matcher":md})
    if summ.get("stop_reason")!="operator":
        ck.flag("REVIEW","interrupted",summ.get("stop_reason"))
    if summ.get("image_capture_complete") is not True:
        ck.flag("REVIEW","image_capture_incomplete",summ.get("image_capture_complete"))
    elif (q or any(obj(md).values()) or summ.get("stop_reason")!="operator" or summ.get("error")
          or not jint(summ.get("frames_per_camera"),1)):
        ck.flag("FAIL","contradictory_complete_flag","complete flag contradicts stop/counter/error fields")


def read_index(folder, meta, summ, ck):
    group,by_role,skews,available,seg_times=[],{k:[] for k in ROLES},[],[],{}
    total=0
    tol=meta.get("sync_tolerance_ms")
    if not number(tol) or tol<=0:
        ck.flag("FAIL","sync_tolerance",tol)
        tol=0.
    start,end=meta.get("start_host_ns"),summ.get("end_host_ns")
    prev_seg=-1
    try:
        path=folder/"frames.jsonl"
        if path.is_symlink():
            raise ValueError("refusing symlink")
        with path.open("rb") as f:
            for idx,line in enumerate(f):
                total+=1
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("incomplete final line")
                    r=strict_json(line)
                    if not isinstance(r,dict):
                        raise ValueError("non-object")
                    if r.get("frame")!=idx or not jint(r.get("frame")):
                        ck.flag("FAIL","global_frame_index",(idx,r.get("frame")))
                    seg,local=r.get("segment"),r.get("video_frame")
                    if not jint(seg) or not jint(local):
                        raise ValueError("invalid segment or video_frame")
                    ts=r.get("camera_host_ns")
                    if set(obj(ts))!=set(ROLES) or not all(jint(x,1) for x in ts.values()):
                        raise ValueError("invalid camera_host_ns")
                    lo,mid,hi=sorted(ts.values())
                    if not jint(r.get("monotonic_ns"),1) or r["monotonic_ns"]!=mid:
                        ck.flag("FAIL","median",idx)
                    if not jint(r.get("skew_ns")) or r["skew_ns"]!=hi-lo or hi-lo>round(tol*1e6):
                        ck.flag("FAIL","skew",idx)
                    if (jint(start) and lo<start) or (jint(end) and hi>end):
                        ck.flag("FAIL","outside_window",idx)
                    if group and mid<=group[-1]:
                        ck.flag("FAIL","group_not_increasing",idx)
                    if (prev_seg==-1 and seg!=0) or (prev_seg!=-1 and seg not in (prev_seg,prev_seg+1)):
                        ck.flag("FAIL","segment_order",idx)
                    bucket=seg_times.setdefault(seg,[])
                    if local!=len(bucket):
                        ck.flag("FAIL","video_frame_offset",(idx,seg,local))
                    bucket.append(mid)
                    prev_seg=seg
                    for role in ROLES:
                        if by_role[role] and ts[role]<=by_role[role][-1]:
                            ck.flag("FAIL","camera_not_increasing",(role,idx))
                        by_role[role].append(ts[role])
                    group.append(mid); skews.append(hi-lo); available.append(hi)
                except (ValueError,KeyError,UnicodeError,TypeError) as exc:
                    ck.flag("FAIL","malformed_frame",(idx,str(exc)))
    except (OSError,ValueError) as exc:
        ck.flag("FAIL","missing_frame_index",exc)
    if total==0 or not jint(summ.get("frames_per_camera"),1) or summ.get("frames_per_camera")!=total:
        ck.flag("FAIL","image_count",(total,summ.get("frames_per_camera")))
    if total==1:
        ck.flag("REVIEW","single_frame_group","one triplet cannot establish temporal motion")
    if skews and (not number(summ.get("max_skew_ms")) or abs(summ["max_skew_ms"]*1e6-max(skews))>.51):
        ck.flag("FAIL","max_skew_summary",summ.get("max_skew_ms"))
    return {"index_rows":total,"valid_timestamp_rows":len(group),"groups":clock_stats(group),
            "skew_ms":medstats(skews,1e6),"per_camera":{k:clock_stats(v) for k,v in by_role.items()}},available,seg_times


def check_video(p,expected,res,ck):
    result={"path":p.name,"expected_frames":expected}
    if p.is_symlink() or not p.is_file():
        ck.flag("FAIL","missing_video",p.name)
        return result
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        ck.flag("UNKNOWN","video_tools_unavailable",p.name)
        return result
    try:
        proc=subprocess.run(["ffprobe","-v","error","-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of","json",str(p)],capture_output=True,text=True,check=True)
        streams=json.loads(proc.stdout)["streams"]
        if len(streams)!=1 or streams[0].get("codec_type")!="video":
            raise ValueError("expected one video stream")
        info=streams[0]
        result["probe"]=info
        if info.get("codec_name")!="mjpeg" or [info.get("width"),info.get("height")]!=res:
            ck.flag("FAIL","codec_or_resolution",(p.name,info,res))
        if info.get("nb_frames") not in (None,"N/A") and int(info["nb_frames"])!=expected:
            ck.flag("FAIL","avi_header_count",(p.name,info["nb_frames"],expected))
        # framehash operates on decoded rawvideo. Per-frame hashes distinguish repeated decoded
        # pixels from duplicate timestamps; a static scene is possible and merits visual review.
        run=subprocess.run(["ffmpeg","-nostdin","-hide_banner","-v","error","-xerror","-err_detect","explode",
            "-i",str(p),"-map","0:v:0","-an","-vsync","0","-threads","1","-c:v","rawvideo",
            "-f","framehash","-hash","sha256","pipe:1"],capture_output=True,text=True)
        if run.returncode or run.stderr.strip():
            raise ValueError(run.stderr.strip()[-700:] or "FFmpeg decoder failed")
        hashes=[s.rsplit(",",1)[-1].strip() for s in run.stdout.splitlines() if s and not s.startswith("#")]
        n=len(hashes)
        result["decoded_frames"]=n
        result["decoded_stream_sha256"]=hashlib.sha256("".join(hashes).encode()).hexdigest()
        result["different_pixel_hashes"]=len(set(hashes))
        longest=0; streak=0; prev=None
        for h in hashes:
            streak=streak+1 if h==prev else 1
            longest=max(longest,streak);prev=h
        result["longest_identical_run_frames"]=longest
        if n!=expected:
            ck.flag("FAIL","decoded_count",(p.name,n,expected))
        if n>1 and longest==n:
            ck.flag("REVIEW","all_pixels_identical_in_segment",p.name)
    except (OSError,ValueError,KeyError,TypeError,subprocess.CalledProcessError) as exc:
        ck.flag("FAIL","decode_error",(p.name,str(exc)))
    return result


def inspect_segments(folder,summ,seg_times,ck):
    videos=[]
    segments=summ.get("segments")
    if not isinstance(segments,list) or not segments:
        ck.flag("FAIL","missing_segments","no finalized segment list")
        return videos
    first=0
    declared=set()
    for idx,record in enumerate(segments):
        s=obj(record)
        times=seg_times.get(idx,[])
        if (s.get("index")!=idx or not jint(s.get("index")) or s.get("first_frame")!=first
                or not jint(s.get("first_frame")) or s.get("frames")!=len(times)
                or not jint(s.get("frames"),1) or not times):
            ck.flag("FAIL","segment_counts",(idx,s.get("first_frame"),s.get("frames"),len(times)))
        if times and (s.get("first_host_ns")!=times[0] or s.get("last_host_ns")!=times[-1]):
            ck.flag("FAIL","segment_bounds",idx)
        first+=len(times)
        declared_rate=s.get("avi_playback_fps")
        if not number(declared_rate) or declared_rate<=0:
            ck.flag("FAIL","segment_playback_rate",(idx,declared_rate))
        elif len(times)>1 and times[-1]>times[0]:
            # The writer clamps playback FPS and uses a rational approximation.
            expected_rate=max(Fraction(1,3600), min(Fraction(1000),Fraction((len(times)-1)*10**9,times[-1]-times[0]))).limit_denominator(1000)
            if expected_rate==0:
                expected_rate=Fraction(1,3600)
            if not math.isclose(declared_rate,float(expected_rate),rel_tol=1e-6):
                ck.flag("FAIL","segment_rate_vs_timestamps",(idx,declared_rate,float(expected_rate)))
        if set(obj(s.get("files")))!=set(ROLES) or set(obj(s.get("resolution")))!=set(ROLES):
            ck.flag("FAIL","segment_camera_roles",idx)
        for role in ROLES:
            filename=obj(s.get("files")).get(role)
            expected_name=role+("" if not idx else f"_part{idx+1:03d}")+".avi"
            if filename!=expected_name:
                ck.flag("FAIL","video_filename",(idx,role,filename))
                continue
            size=obj(s.get("resolution")).get(role)
            if not isinstance(size,list) or len(size)!=2 or not all(jint(x,1) for x in size):
                ck.flag("FAIL","segment_resolution",(idx,role,size))
            declared.add(filename)
            v=check_video(folder/filename,len(times),size,ck)
            v.update(role=role,segment=idx)
            probe=v.get("probe",{})
            raw_rate=probe.get("avg_frame_rate") or probe.get("r_frame_rate")
            if probe and number(declared_rate):
                try:
                    rate=Fraction(raw_rate)
                except (ValueError,TypeError,ZeroDivisionError):
                    rate=None
                if rate is None or not math.isclose(float(rate),declared_rate,rel_tol=1e-5,abs_tol=1e-6):
                    ck.flag("REVIEW","avi_rate_vs_summary",(filename,raw_rate,declared_rate))
            videos.append(v)
    if set(seg_times)!=set(range(len(segments))):
        ck.flag("FAIL","unknown_segment",sorted(set(seg_times)^set(range(len(segments)))))
    extras={p.name for p in folder.glob("*.avi")}-declared
    if extras:
        ck.flag("REVIEW","unindexed_video",sorted(extras))
    return videos


def audit_one(path):
    ck=Checks()
    initial_stamp=directory_stamp(path)
    hashes=file_inventory(path,ck)
    meta=read_doc(path,"metadata.json",ck)
    summ=read_doc(path,"summary.json",ck)
    inspect_headers(path,meta,summ,ck)
    timestamps,observations,seg_times=read_index(path,meta,summ,ck)
    videos=inspect_segments(path,summ,seg_times,ck)
    # Camera gaps show the measurements; sampling-rate acceptance depends on the task and conversion rate.
    gaps=timestamps["groups"].get("gap_ms",{})
    if gaps.get("max",0)>3000:
        ck.flag("REVIEW","gap_exceeds_recorder_timeout",gaps["max"])
    signatures = {}
    for video in videos:
        digest = video.get("decoded_stream_sha256")
        if video.get("decoded_frames",0)>1 and digest:
            key=(video["segment"],digest)
            if key in signatures:
                ck.flag("REVIEW","identical_pixels_across_roles",(signatures[key],video["role"],video["segment"]))
            signatures[key]=video["role"]
    image_status=ck.status()
    try:
        from trajectory_audit import audit_trajectory
        trajectory=audit_trajectory(path,meta,summ,observations)
        if not isinstance(trajectory,dict) or trajectory.get("status") not in SEVERITY:
            raise ValueError("unrecognized trajectory audit result")
    except Exception as exc:
        trajectory={"status":"UNKNOWN","findings":["trajectory audit could not complete: "+str(exc)]}
    if directory_stamp(path) != initial_stamp:
        ck.flag("UNKNOWN","source_changed","files changed during hashing/decoding; repeat on a stable capture")
        image_status=ck.status()
    status=max((image_status,trajectory["status"]),key=SEVERITY.index)
    return {"episode":path.name,"status":status,"image_audit":image_status,"trajectory_audit":trajectory,
        "findings":list(ck.items.values()),"timing":timestamps,"videos":videos,
        "capture":{"format":meta.get("format"),"boot_id":meta.get("boot_id"),"start_utc":meta.get("start_utc"),
        "start_host_ns":meta.get("start_host_ns"),"end_host_ns":summ.get("end_host_ns"),
        "camera_metadata":meta.get("cameras"),"sync_tolerance_ms":meta.get("sync_tolerance_ms"),
        "stop_reason":summ.get("stop_reason"),"image_capture_complete":summ.get("image_capture_complete"),
        "queue_drops":summ.get("queue_drops"),"matcher_drops":summ.get("matcher_drops"),
        "warnings":summ.get("warnings")},"input_file_count":len(hashes)},hashes


def select(root,listing):
    if not root.is_dir():
        raise ValueError("missing capture root: "+str(root))
    if listing:
        names=[s.strip() for s in listing.read_text(encoding="utf-8").splitlines() if s.strip()]
        if len(names)!=len(set(names)):
            raise ValueError("duplicate names in --episode-list")
    else:
        names=sorted(p.name for p in root.glob("ar5_real_rgb_*") if p.is_dir())
    if not names:
        raise ValueError("no selected episodes")
    if any(Path(n).name!=n or n in (".","..") or "\\" in n or "\n" in n or "\r" in n for n in names):
        raise ValueError("episode list requires one directory basename per line")
    return names


def run(root,expected,out,listing=None):
    root,out=root.resolve(),out.resolve()
    if out.exists() or out==root or root in out.parents:
        raise ValueError("--out must be a new directory outside raw capture root")
    names=select(root,listing)
    out.parent.mkdir(parents=True,exist_ok=True)
    reports=[]
    image_counts=Counter()
    trajectory_counts=Counter()
    all_counts=Counter()
    exact_videos={}
    duplicate_pairs=set()
    batch_findings=[]
    if len(names)!=expected:
        batch_findings.append(f"selected {len(names)} directories, expected {expected}; use --episode-list to freeze the intended batch")
    with tempfile.TemporaryDirectory(prefix=".ar5-audit-",dir=out.parent) as tmp:
        stage=Path(tmp)/"report"
        stage.mkdir()
        with (stage/"batch_files.sha256").open("x",encoding="utf-8") as manifest:
            for index,name in enumerate(names,1):
                print(f"[{index}/{len(names)}] {name}",file=sys.stderr,flush=True)
                folder=root/name
                try:
                    if folder.is_symlink() or not folder.is_dir():
                        raise ValueError("missing or symbolic-link episode directory")
                    rec,hashes=audit_one(folder)
                except Exception as exc:
                    rec={"episode":name,"status":"FAIL","image_audit":"FAIL","trajectory_audit":{"status":"UNKNOWN"},
                         "findings":[{"level":"FAIL","code":"episode_unreadable","count":1,"examples":[repr(exc)]}]}
                    hashes={}
                for fn,digest in hashes.items():
                    manifest.write(f"{digest}  {name}/{fn}\n")
                videos=rec.get("videos",[])
                if videos and all(v.get("decoded_frames",0)>0 for v in videos):
                    identity=tuple((v["role"],v["decoded_stream_sha256"]) for v in videos)
                    prior=exact_videos.setdefault(identity,name)
                    if prior!=name:
                        duplicate_pairs.add((prior,name))
                reports.append(rec)
        if duplicate_pairs:
            batch_findings.append("identical three-view decoded video streams in different directories; review capture identity and split leakage")
        for rec in reports:
            image_counts[rec["image_audit"]]+=1
            trajectory_counts[rec["trajectory_audit"]["status"]]+=1
            all_counts[rec["status"]]+=1
        batch_status=max([r["status"] for r in reports]+(["REVIEW"] if batch_findings else []),key=SEVERITY.index)
        summary={"audit_format":"ar5-batch-audit/1","status":batch_status,"expected_count":expected,
            "selected_count":len(names),"selection":names,"source_root":str(root),"episode_counts":dict(all_counts),
            "image_counts":dict(image_counts),"trajectory_counts":dict(trajectory_counts),
            "batch_findings":batch_findings,"identical_video_pairs":sorted(duplicate_pairs),
            "limits":["Automated checks cover recorded traces. Task result/language, physically correct arms/views, privacy and split grouping require human review.",
                      "Image timestamps are host-domain captures of each stream; a median frame-group timestamp is not a common hardware exposure time.",
                      "PASS is an offline candidate only. Unverified or incomplete action/state fields cannot be filled with zeros."],
            "episodes":reports}
        (stage/"audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        with (stage/"episodes.csv").open("x",encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(["episode","auto_status","image_audit","trajectory_audit","group_rows","valid_timing_rows",
                "actual_group_fps","p95_skew_ms","max_skew_ms","image_findings","stop_reason",
                "image_complete","queue_drops","operator_task_language","operator_success","operator_view_identity_privacy","operator_split_group"])
            for rec in reports:
                timing=rec.get("timing",{});capture=rec.get("capture",{})
                w.writerow([rec["episode"],rec["status"],rec["image_audit"],rec["trajectory_audit"]["status"],
                    timing.get("index_rows"),timing.get("valid_timestamp_rows"),timing.get("groups",{}).get("fps_observed"),
                    timing.get("skew_ms",{}).get("p95"),timing.get("skew_ms",{}).get("max"),
                    "|".join(v["code"] for v in rec["findings"]),capture.get("stop_reason"),
                    capture.get("image_capture_complete"),capture.get("queue_drops"),"","","",""])
        if out.exists():
            raise ValueError("--out appeared during auditing, refusing overwrite")
        stage.rename(out)
    print(f"{batch_status}: episodes={len(reports)}/{expected}, episode_counts={dict(all_counts)}, report={out}")
    return 0 if batch_status=="PASS" else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True,help="registered capture output root")
    parser.add_argument("--out",type=Path,required=True,help="new report directory outside raw data root")
    parser.add_argument("--expected",type=int,default=30)
    parser.add_argument("--episode-list",type=Path,help="UTF-8 text, one directory basename per line, no glob")
    args=parser.parse_args()
    if args.expected<1:
        parser.error("--expected must be positive")
    try:
        return run(args.root,args.expected,args.out,args.episode_list)
    except (ValueError,OSError) as exc:
        print("audit:",exc,file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
