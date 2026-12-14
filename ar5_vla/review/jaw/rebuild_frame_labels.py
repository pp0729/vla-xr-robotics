from pathlib import Path
import argparse, json, csv, io, hashlib, zipfile, sys
from collections import Counter
from bisect import bisect_right

def readj(p):
    return json.loads(p.read_bytes())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True,help='Corrected left VD QC results zip')
    parser.add_argument('--qc-program',type=Path,required=True)
    parser.add_argument('--events',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with zipfile.ZipFile(args.audit) as archive:
        audit=json.loads(archive.read('audit.json'))
        hashes={row.split('  ',1)[1]:row.split('  ',1)[0] for row in archive.read('batch_files.sha256').decode().splitlines()}
    if hashlib.sha256(args.qc_program.read_bytes()).hexdigest()!=audit['field_qc_context']['review_program_sha256']:
        raise ValueError('QC program SHA-256 mismatch')
    sys.path.insert(0,str(args.qc_program.resolve()))
    from qc_camera import _read_images
    book=readj(args.events); truth={e['episode']:e for e in audit['episodes']}
    if [e['episode'] for e in book['episodes']]!=audit['selection']: raise ValueError('episode roster mismatch')
    table=io.StringIO(newline=''); events_table=io.StringIO(newline='')
    phases=csv.writer(table); events=csv.writer(events_table)
    phases.writerow(['batch_no','episode','segment','source_frame','source_video_frame','observation_latest_camera_ns','next_frame','next_observation_latest_camera_ns','included','exclude_reason','intent_event_in_next_interval','intent_initial_raw_if_event','intent_event_ns','sent_handoff_in_next_interval','sent_target_raw_if_event','sent_return_ns'])
    events.writerow(['batch_no','episode','direction','intent_raw','actual_sent_raw','from_raw','node_id','intent_seconds','parked_seconds','sent_return_seconds','first_reply_seconds','resume_seconds','before_intent_frame','all_views_after_intent_frame','before_sent_frame','all_views_after_sent_frame','first_reply_opening_raw','arrived_in_first_reply','parked_left_base_x_m','parked_left_base_y_m','parked_left_base_z_m','telemetry_file','intent_line','parked_line','sent_line','rx_line','resume_line'])
    tally=Counter()
    def slot(ev,t0,t1):
        return [o for o in ev if t0<o[0]<=t1]
    for ep in book['episodes']:
        name=ep['episode']; num=ep['batch_no']; folder=args.raw/name
        for rel in [ep['frames_file'],ep['local_trajectory_file']]:
            if hashlib.sha256((args.raw/rel).read_bytes()).hexdigest()!=hashes[rel]:
                raise ValueError('hash mismatch '+rel)
        rows=[json.loads(l) for l in (args.raw/ep['local_trajectory_file']).open()]
        ims,err=_read_images(folder,truth[name]['capture'])
        assert not err and len(ims)==ep['image_groups']
        intents=[]; sends=[]
        for a in ep['actions']:
            m=a['milestones']
            for k,d in m.items():
                line=rows[d['episode_log_line']-1]
                assert line['event']==d['event'] and abs(round(line['t']*1e9)-d['host_ns'])<=1
            direction=a['transition']
            ints=a['initial_operator_intent_raw']; target=a['target_raw']
            intent_row=rows[m['intent']['episode_log_line']-1]; tx_row=rows[m['tx']['episode_log_line']-1]
            assert intent_row['target_raw']==ints and tx_row['data'][1]==tx_row['target_raw']==target
            assert (ints>intent_row['from_raw'])==(direction=='OPEN') and (target>intent_row['from_raw'])==(direction=='OPEN')
            intents.append((m['intent']['host_ns'],direction,ints))
            sends.append((m['tx']['host_ns'],direction,target))
            xyz=[a['parked_measured_base_flange_m'][i][3] for i in range(3)]
            events.writerow([num,name,direction,ints,target,a['previous_target_raw'],a['node_id'],
                             *[m[k]['seconds_since_capture_started'] for k in ['intent','parked','tx','rx','resumed']],
                             *[m[k][kk]['packet_frame'] for k in ['intent','tx'] for kk in ['pre','fully_post']],
                             a['reply_measured_raw'],a['reply_arrived'],*xyz,ep['local_trajectory_file'],
                             *[m[k]['episode_log_line'] for k in ['intent','parked','tx','rx','resumed']]])
        for i,im in enumerate(ims):
            n=ims[i+1] if i+1<len(ims) else None
            prefix=[num,name,im['segment'],im['frame'],im['video_frame'],im['t'],n['frame'] if n else None,n['t'] if n else None]
            if not n or n['break_before']:
                why='camera_boundary' if n else 'episode_end'
                phases.writerow(prefix+[0,why]+[None]*6);tally[why]+=1;continue
            row=prefix+[1,None]
            for key,stream in [('intent',intents),('sent',sends)]:
                e=slot(stream,im['t'],n['t'])
                assert len(e)<=1
                if e: t,d,raw=e[0];row+=[d,raw,t];tally[key+'_'+d]+=1
                else: row+=['NO_NEW_HANDOFF',None,None];tally[key+'_NO_NEW_HANDOFF']+=1
            phases.writerow(row);tally['included']+=1
    assert tally['included']==11500 and tally['episode_end']==30 and tally['camera_boundary']==50
    assert all(tally[f'{s}_{d}']==30 for s in ('sent','intent') for d in ('CLOSE','OPEN'))
    with zipfile.ZipFile(args.out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('jaw_events.csv',events_table.getvalue().encode('utf-8-sig'))
        z.writestr('jaw_frames.csv',table.getvalue().encode('utf-8-sig'))
        z.write(args.events,'handoff_evidence.json')
        z.writestr('counts.json',json.dumps(tally,indent=2))
        z.write(__file__,'rebuild_frame_labels.py')
    print(tally)
if __name__=='__main__':main()
