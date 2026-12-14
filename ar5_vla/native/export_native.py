"""Write ordinary N1.5 LeRobot v2 episodes from source-proven AR5 labels."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROLES = ("cam_left_wrist", "cam_right_wrist", "cam_high")
ANN = "annotation.human.action.task_description"
DPATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VPATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def dump(path, obj, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        items = obj if lines else [obj]
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False,
                                    indent=None if lines else 2) + "\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(command):
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[-3500:])
    return proc.stdout


def encode(parts, dest, fps, times):
    # Each exported image is the corresponding original packet-group frame.
    # All views get the same group time; exact per-camera sensor times are in provenance.
    import av

    dest.parent.mkdir(parents=True, exist_ok=True)
    scale = Fraction(1, 1_000_000)
    pts_us = [round(t * 1_000_000) for t in times]
    out_index = 0
    shape = None
    with av.open(str(dest), "w", options={"movflags":"+faststart", "video_track_timescale":"1000000"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.time_base = scale
        stream.codec_context.time_base = scale
        stream.options = {"preset":"veryfast","crf":"20","bf":"0","g":str(fps),"threads":"1"}
        for src, numbers in parts:
            targets = iter(numbers)
            needed = next(targets)
            with av.open(str(src)) as recording:
                for frame_index, video_frame in enumerate(recording.decode(video=0)):
                    if frame_index != needed:
                        continue
                    size = [video_frame.height, video_frame.width, 3]
                    if shape is None:
                        shape = size
                        stream.width, stream.height = video_frame.width, video_frame.height
                        stream.pix_fmt = "yuv420p"
                    elif shape != size:
                        raise ValueError(f"Resolution changed inside a view: {src}")
                    encoded = video_frame.reformat(format="yuv420p")
                    encoded.time_base = scale
                    encoded.pts = pts_us[out_index]
                    for packet in stream.encode(encoded):
                        container.mux(packet)
                    out_index += 1
                    needed = next(targets, None)
                    if needed is None:
                        break
                if needed is not None:
                    raise ValueError(f"Cannot decode required source frame {needed}: {src}")
        for packet in stream.encode():
            container.mux(packet)
    probe = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,pix_fmt,width,height:frame=best_effort_timestamp_time", "-of", "json", str(dest)]))
    stream = probe["streams"][0]
    actual = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
    if (len(actual) != len(times) or any(abs(a-b) > .000002 for a,b in zip(actual,times))
            or stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p"):
        raise ValueError(f"Video count/timestamps/format do not match source mapping: {dest}")
    return shape


def stats(values):
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
            "q01": np.quantile(values, .01, axis=0).tolist(), "q99": np.quantile(values, .99, axis=0).tolist()}


def source_info(ep, raw):
    name = ep["episode"]
    if Path(name).name != name:
        raise ValueError("Invalid source episode ID")
    source = raw/name
    meta = json.loads((source/"metadata.json").read_text())
    summary = json.loads((source/"summary.json").read_text())
    if meta["episode"] != name or summary["phase"] != "saved":
        raise ValueError(f"Source metadata differs for {name}")
    index_path = source/"frames.jsonl"
    if "frames_sha256" in ep and sha(index_path) != ep["frames_sha256"]:
        raise ValueError(f"Source frame index checksum mismatch: {name}")
    frames = list(map(json.loads, index_path.read_bytes().splitlines()))
    segments = {s["index"]: s for s in summary["segments"]}
    for k in ROLES:
        suffix = {"cam_left_wrist": "VD", "cam_right_wrist": "BK", "cam_high": "__AR5_CAM_HIGH_SERIAL__"}[k]
        if not meta["cameras"][k]["serial"].endswith(suffix):
            raise ValueError(f"Wrong camera assignment: {name} {k}")
    return source, frames, segments


def export(records, raw, output, *, interface_test=False):
    """Each record is one confirmed complete demo with all retained original picture groups.

    interface_test=True is solely for on-disk QA of explicitly marked real excerpts.
    The production path requires recovery's positive completion status for every episode.
    """
    import av  # Check video dependencies before beginning conversion.
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw, output = Path(raw).expanduser().resolve(), Path(output).expanduser().resolve()
    if not records or output.exists() or output == raw or output in raw.parents or raw in output.parents:
        raise ValueError("A nonempty verified batch and a new output directory outside RAW are required")
    if len({e["episode"] for e in records}) != len(records):
        raise ValueError("Original demonstrations must be unique")
    fps = int(records[0]["fps"])
    if fps < 1 or any(r["fps"] != fps for r in records):
        raise ValueError("All episodes require one common positive integer sampling rate")
    expected = "interface_excerpt" if interface_test else "complete_grasp_release"
    if any(r.get("quality") != expected for r in records):
        raise ValueError("Episode completion/QA marker does not match the intended export")
    if any(r.get("action_layout") != "delta_base_rotvec_jaw" for r in records):
        raise ValueError("Unsupported action layout")
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks, episodes, mapping, actions = [], [], [], []
    shapes = {}
    total = 0
    with tempfile.TemporaryDirectory(prefix=".ar5-native-", dir=output.parent) as td:
        work = Path(td)/"dataset"
        for ix, ep in enumerate(records):
            source, frames, segments = source_info(ep, raw)
            rows = ep["rows"]
            if len(rows) < 16:
                raise ValueError(f"Need a whole observed training horizon: {source.name}")
            nums = [row["frame"] for row in rows]
            if nums != list(range(nums[0], nums[0]+len(nums))) or nums[0] < 0 or nums[-1] >= len(frames):
                raise ValueError(f"Invalid source-frame selection: {source.name}")
            obs = [row["observation_time_ns"] for row in rows]
            if any(frames[n]["frame"] != n or max(frames[n]["camera_host_ns"].values()) != t for n,t in zip(nums,obs)):
                raise ValueError(f"Cannot establish row/image correspondence: {source.name}")
            if any(not (.5e9/fps < b - a < 1.5e9/fps) for a,b in zip(obs, obs[1:])):
                raise ValueError(f"Missing or reversed picture interval: {source.name}")
            if not interface_test:
                final_frame_times = [max(frames[k+1]["camera_host_ns"].values()) for k in nums]
                if [row.get("end_observation_time_ns") for row in rows] != final_frame_times:
                    raise ValueError(f"Action interval does not end on its next actual observation: {source.name}")
            times = np.asarray([(t-obs[0])/1e9 for t in obs], dtype=np.float64)
            actions_ep = np.asarray([r["action"] for r in rows], dtype=np.float32)
            n = len(rows)
            if actions_ep.shape != (n,7) or not np.isfinite(actions_ep).all():
                raise ValueError(f"Invalid incremental Cartesian+gripper targets: {source.name}")
            jaw = actions_ep[:,6]
            if not ((jaw >= 0).all() and (jaw <= 1).all() and
                    np.max(abs(jaw*255-(jaw*255).round())) < .0001):
                raise ValueError(f"Invalid sent gripper target: {source.name}")
            grouping = defaultdict(list)
            for nsrc in nums:
                f = frames[nsrc]
                grouping[f["segment"]].append(f["video_frame"])
            if list(grouping) != sorted(grouping) or any(v != sorted(set(v)) for v in grouping.values()):
                raise ValueError("Video segment/frame order invalid")
            hashes = {}
            for role in ROLES:
                parts = []
                for segment, ids in grouping.items():
                    file_name = segments[segment]["files"][role]
                    src = (source/file_name).resolve()
                    if source not in src.parents or not src.is_file():
                        raise ValueError(f"Missing original video {src}")
                    digest = sha(src)
                    trusted = ep.get("source_video_sha256", {}).get(file_name)
                    if trusted is not None and digest != trusted:
                        raise ValueError(f"Source video checksum mismatch: {src}")
                    hashes[file_name] = digest
                    parts.append((src,ids))
                dest = work / VPATH.format(episode_chunk=ix//1000, video_key="observation.images."+role, episode_index=ix)
                shape = encode(parts,dest,fps,times)
                if shapes.setdefault(role,shape) != shape:
                    raise ValueError("Camera resolution differs among episodes")
            task = ep["task"]
            if not isinstance(task,str) or not task.strip():
                raise ValueError("Missing task text")
            if task not in tasks:
                tasks.append(task)
            task_idx = tasks.index(task)
            data = {}
            actions.append(actions_ep)
            data["action"] = pa.FixedSizeListArray.from_arrays(pa.array(actions_ep.ravel()),7)
            data["timestamp"] = pa.array(times)
            for key, vals in {"index":range(total,total+n), "frame_index":range(n), "episode_index":[ix]*n,
                              "task_index":[task_idx]*n, ANN:[task_idx]*n,
                              "source_frame_index":nums,"source_observation_time_ns":obs}.items():
                data[key] = pa.array(vals, type=pa.int64())
            if not interface_test:
                data["source_interval_end_ns"] = pa.array(final_frame_times, type=pa.int64())
                data["source_changed_commands"] = pa.array([row["changed_commands"] for row in rows], type=pa.int64())
            dest = work/DPATH.format(episode_chunk=ix//1000, episode_index=ix)
            dest.parent.mkdir(parents=True,exist_ok=True)
            tab = pa.table(data)
            pq.write_table(tab,dest)
            if not pq.read_table(dest).equals(tab):
                raise ValueError(f"Parquet verification failed: {source.name}")
            total += n
            episodes.append({"episode_index":ix,"tasks":[task],"length":n,"source_episode_id":ep["episode"]})
            mapping.append({"trajectory_sha256":ep.get("trajectory_sha256"), "frames_sha256":ep.get("frames_sha256"),
                            "source_audit":ep.get("audit",{}), "camera_host_ns":[frames[n]["camera_host_ns"] for n in nums], "episode_index":ix,"source":ep["episode"],"source_frames":nums,
                            "sha256":hashes,"first_observation_time_ns":obs[0],"rows":n,"quality":expected})
            print(f"[{ix+1}/{len(records)}] {ep['episode']}  {n} rows",flush=True)
        feat = {k:{"dtype":"int64","shape":[1],"names":None} for k in (
            "index","frame_index","episode_index","task_index",ANN,"source_frame_index","source_observation_time_ns")}
        if not interface_test:
            for key in ("source_interval_end_ns","source_changed_commands"):
                feat[key] = {"dtype":"int64","shape":[1],"names":None}
        feat["timestamp"]={"dtype":"float64","shape":[1],"names":None}
        feat["action"]={"dtype":"float32","shape":[7],"names":
            ["dx_base_m","dy_base_m","dz_base_m","rotvec_base_x_rad","rotvec_base_y_rad",
             "rotvec_base_z_rad","gripper_open_fraction"]}
        spec={"state":{}, "video":{}, "annotation":{"human.action.task_description":{"original_key":ANN}}}
        def field(a, b, absolute):
            return {"original_key":"action","start":a,"end":b,"absolute":absolute,"dtype":"float32"}
        spec["action"]={"left_flange_delta_xyz":field(0,3,False),"left_flange_delta_rotvec":field(3,6,False),
                        "left_gripper":field(6,7,True)}
        metrics={"action":stats(np.concatenate(actions))}
        for role in ROLES:
            key="observation.images."+role
            feat[key]={"dtype":"video","shape":shapes[role],"names":["height","width","channel"],"video_info":{
                "video.fps":float(fps),"video.codec":"h264","video.pix_fmt":"yuv420p","video.is_depth_map":False,"has_audio":False}}
            spec["video"][role]={"original_key":key}
        info={"codebase_version":"v2.0","robot_type":"AR5-left","total_episodes":len(episodes),"total_frames":total,
              "total_tasks":len(tasks),"total_videos":3*len(episodes),"total_chunks":math.ceil(len(episodes)/1000),
              "chunks_size":1000,"fps":fps,"splits":{"train":f"0:{len(episodes)}"},"data_path":DPATH,"video_path":VPATH,
              "features":feat}
        for fn,val in (("info",info),("stats",metrics),("modality",spec)):
            dump(work/f"meta/{fn}.json",val)
        dump(work/"meta/episodes.jsonl",episodes,True)
        dump(work/"meta/tasks.jsonl",[{"task_index":i,"task":v} for i,v in enumerate(tasks)],True)
        dump(work/"provenance/episodes.jsonl",mapping,True)
        receipt={"status":"interface_excerpt_only" if interface_test else "complete",
                 "episodes":len(episodes),"frames":total,"decoded_videos":3*len(episodes),"fps":fps,
                 "state_included":False, "action_layout":"delta_base_rotvec_jaw","gripper_target":"successful CAN setpoint / 255, 0 closed, 1 open"}
        dump(work/"provenance/export_receipt.json",receipt)
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    return receipt
