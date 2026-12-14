"""Recover image-interval changes in the AR5's acknowledged target stream.

This is the workstation batch recorded on Dec 3. The arm outputs are changes
in successful commands, not measured arm displacements. A fresh startMove
establishes its own absolute anchor and never contributes a motion delta.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

NATIVE_LAYOUT = 'delta_base_rotvec_jaw'
FPS = 15
EXPECTED_TIMELINE = 'd3dfde0d85395fe7878b103ead7f17d4f8458240bd51abddf49da87b5e6671dc'


def insist(ok, why):
    if not ok:
        raise ValueError(why)


def to_ns(seconds):
    return round(seconds * 1_000_000_000)


def matrix(row, key):
    p = np.array(row[key], dtype=np.float64)
    insist(p.shape == (4, 4) and np.isfinite(p).all() and
           np.allclose(p[-1], [0, 0, 0, 1], atol=2e-6, rtol=0), f"Invalid {key}")
    r = p[:3, :3]
    insist(np.linalg.norm(r.T @ r - np.eye(3)) < 1e-5 and abs(np.linalg.det(r)-1) < 1e-5,
           "Target orientation is not a proper rotation")
    return p


def each_delta(events, first_image_ns):
    """Use confirmed target timestamps, not the unobservable servo execution time."""
    previous = None
    stream = 0
    poses, output = [], []
    for line, row in enumerate(events, 1):
        typ, stamp = row['event'], to_ns(row['t'])
        if typ == 'arm_stop':
            insist(row['idle'] and not row['rt_owned'], 'Unconfirmed arm stop')
            previous = None
        elif typ == 'follow_started':
            stream += 1
            insist(previous is None, 'New anchor without confirmed release')
            previous = matrix(row, 'submitted_base_flange')
            poses.append((stamp, previous))
        elif typ == 'follow_updated':
            current = matrix(row, 'submitted_base_flange')
            if previous is None:
                # If capture started during teleoperation, an earlier confirmed
                # absolute target can initialize reconstruction before frame 0.
                insist(not poses and stamp <= first_image_ns, 'Changed target with unknown stream anchor')
                poses.append((stamp, current))
                previous = current
                continue
            # Spatial/base frame. Retrieving a single timestamped motion target
            # later composes R_delta @ R_previous, p_previous + d_xyz.
            output.append((stamp, current[:3, 3] - previous[:3, 3],
                           current[:3, :3] @ previous[:3, :3].T, line, stream))
            poses.append((stamp, current))
            previous = current
        elif typ == 'clutch_stop':
            insist(row['reason'] == 'left_grip_released', 'Unexpected clutch stop')
        elif typ in {'servo_exception', 'cartesian_singularity', 'rt_release_unconfirmed',
                     'pico_unavailable', 'session_error', 'workspace_boundary', 'fault',
                     'cleanup_failed', 'wrist_stalled', 'wrist_drop_warning'}:
            raise ValueError('Unsafe or unverified event in candidate: ' + typ)
    return poses, output


def crosscheck_ticks(events, poses):
    """Independent comparison with the separate 10-Hz/sparsified target batches.

    send_host_s is sampled immediately before the SDK call. The change record
    is emitted on the same thread after return. Permit either the last already
    confirmed target or an exact matching confirmation in the following 10 ms
    (half a servo tick), never match arbitrary future poses.
    """
    stamps = [p[0] for p in poses]
    seen = set()
    for row in events:
        for tick in row.get('servo_samples', []):
            if 'sent_base_3x4' not in tick:
                continue
            sent = to_ns(tick['send_host_s'])
            if sent < stamps[0] or sent in seen:
                continue
            seen.add(sent)
            j = bisect_right(stamps, sent)
            k = bisect_right(stamps, sent + 10_000_000)
            truth = np.asarray(tick['sent_base_3x4'])
            candidates = poses[max(0, j-1):k]
            insist(any(np.allclose(p[:3], truth, atol=7e-7, rtol=0) for _, p in candidates),
                   'Changed-target stream disagrees with separate successful servo sample')
    insist(seen, 'No separate servo evidence for the command stream')
    return len(seen)


def jaw_commands(events):
    jaw = []
    previous = None
    for row in events:
        event = row['event']
        if event == 'wrist_tx':
            raw = row['target_raw']
            insist(row['ec']['ec'] == 0 and row['frame_id'] == 1 and
                   len(row['data']) == 8 and row['data'][1] == raw and
                   isinstance(raw, int) and 0 <= raw <= 255, 'Unverified gripper TX')
        elif event in ('follow_input','targets'):
            raw = row['wrist_sent_raw']
            insist(isinstance(raw, int) and 0 <= raw <= 255, 'Unknown initial jaw command')
            if previous is not None:
                insist(previous == raw, 'Conflicting successful jaw target')
        else:
            continue
        if raw != previous:
            jaw.append((to_ns(row['t']), raw, event))
            previous = raw
    insist([r[1] for r in jaw] == [255, 0, 255], 'Incomplete or ambiguous grasp/release cycle')
    insist([r[2] for r in jaw[1:]] == ['wrist_tx', 'wrist_tx'], 'Jaw switch is not a successful send')
    return jaw


def one(raw, ep):
    d = raw / ep['episode']
    fpath = raw / ep['source_trajectory_jsonl']
    buf = fpath.read_bytes()
    event = list(map(json.loads, buf.splitlines()))
    fb = (d/'frames.jsonl').read_bytes()
    frames = list(map(json.loads, fb.splitlines()))
    summary = json.loads((d/'summary.json').read_bytes())
    meta = json.loads((d/'metadata.json').read_bytes())
    counts = Counter(row['event'] for row in event)
    source = [s for s in summary['trajectory']['sources'] if s['file'] == str(fpath.relative_to(d))]
    insist(len(source) == 1 and counts == source[0]['events'] and not summary['error'] and
           summary['phase'] == 'saved' and summary['queue_drops'] == 0, 'Raw log copy is incomplete')
    insist(meta['episode'] == ep['episode'] and len(frames) == summary['frames_per_camera']
           and all(i == r['frame'] for i,r in enumerate(frames)), 'Image index mismatch')
    insist(all(r['t'] <= s['t'] for r,s in zip(event,event[1:])), 'Nonmonotonic command log')
    insist(all(r['mode'] == 'cartesianPosition' for r in event if r['event']=='servo_start_call')
           and counts['servo_start_call'] == counts['follow_started'] == counts['follow_input'],
           'Unconfirmed cartesian stream ownership')
    stamps = [max(r['camera_host_ns'].values()) for r in frames]
    insist(all(0.5e9/FPS < b-a < 1.5e9/FPS for a,b in zip(stamps, stamps[1:])),
           'Discontinuous camera groups')
    poses, updates = each_delta(event, stamps[0])
    verified_ticks = crosscheck_ticks(event, poses)
    jaw = jaw_commands(event)
    # A row predicts confirmed changes in (t_i, t_{i+1}]. Only ignore idle
    # lead-in before the first known jaw state, and the final image for which
    # no next observation exists. Keep the image immediately before the first
    # known jaw assertion; actions are labels, not observations at that image.
    first = max(0, bisect_left(stamps, jaw[0][0])-1)
    # No approach or retraction motion can have occurred in omitted rows.
    insist(not any(stamps[0] < u[0] <= stamps[first] for u in updates) and jaw[-1][0] < stamps[-1], 'Incomplete task span')
    times = [u[0] for u in updates]
    jtimes = [j[0] for j in jaw]
    rows = []
    moving = 0
    for i in range(first, len(stamps)-1):
        lo, hi = stamps[i], stamps[i+1]
        j = bisect_right(jtimes, hi)-1
        insist(j>=0, 'Jaw target unknown')
        a, b = bisect_right(times,lo), bisect_right(times,hi)
        if a == b:
            delta = [0.0] * 6
        else:
            xyz = np.zeros(3); rot = np.eye(3)
            insist(updates[a][4] == updates[b-1][4], 'One camera interval spans two moving control streams')
            for _, pos, orient, _, _ in updates[a:b]:
                xyz += pos
                rot = orient @ rot
            delta = [*xyz.tolist(), *Rotation.from_matrix(rot).as_rotvec().tolist()]
            moving += 1
        rows.append(dict(frame=i, observation_time_ns=lo, action=delta+[jaw[j][1]/255.0],
                         end_observation_time_ns=hi, changed_commands=b-a))
    jseq = [r['action'][-1] for r in rows]
    insist([a for i,a in enumerate(jseq) if i==0 or a!=jseq[i-1]]==[1.,0.,1.],
           'Sampled trajectory has missing jaw transitions')
    source_hashes = {fn:sg['sha256'][k] for sg in ep['source_video_segments'] for k,fn in sg['file'].items()}
    sourcehash = hashlib.sha256(buf).hexdigest()
    return {'episode':ep['episode'],'batch_no':ep['batch_no'],'task':ep['task'],'rows':rows,
            'quality':'complete_grasp_release','fps':FPS,'action_layout':NATIVE_LAYOUT,
            'source_video_sha256':source_hashes,'trajectory_sha256':sourcehash,
            'frames_sha256':hashlib.sha256(fb).hexdigest(),
            'audit':{'submitted_changes':len(updates),'independent_ticks_compared':verified_ticks,
                     'start_anchors':counts['follow_started'],'preimage_midburst_seed':len(poses)-len(updates)-counts['follow_started'],'rows_with_arm_changes':moving,
                     'initial_jaw_source':jaw[0][2],'close_tx_ns':jaw[1][0],'open_tx_ns':jaw[2][0],
                     'idle_prefix_frames_omitted':first,'observations':len(rows),
                     'last_logged_change_minus_last_image_ns':times[-1]-stamps[-1],
                     'trajectory_sha256':sourcehash}}


def recover(raw, timeline):
    raw=Path(raw); timeline=Path(timeline)
    insist(hashlib.sha256(timeline.read_bytes()).hexdigest()==EXPECTED_TIMELINE, 'Unexpected batch timeline')
    with ZipFile(timeline) as z:
        review=json.loads(z.read('manifest.json'))
    return [one(raw,ep) for ep in review['episodes']]


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path); p.add_argument('timeline',type=Path); p.add_argument('output',type=Path)
    args=p.parse_args()
    data=recover(args.raw,args.timeline)
    with args.output.open('wb') as f, gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding='utf8') as out:
            json.dump(data,out,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print(len(data),sum(len(r['rows']) for r in data),sum(r['audit']['submitted_changes'] for r in data),sum(r['audit']['independent_ticks_compared'] for r in data))
