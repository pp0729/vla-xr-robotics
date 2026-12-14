"""Rebuild one time-ordered source trajectory per operator-confirmed success."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROLES = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def csv_rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def freeze(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def ints(row, name):
    return int(row[name]) if row[name] else None


def phase_marks(actions):
    marks = []
    for a in actions:
        m = a['milestones']
        for key, stage in [('intent','STOP_REQUESTED'),('parked','PARKED_CONFIRMED'),
                           ('restart_call','RESTARTING'),('resumed','OUTSIDE_HANDOFF')]:
            marks.append((m[key]['host_ns'], stage))
    if marks != sorted(marks):
        raise ValueError('Invalid handoff chronology')
    return marks


def categorize(ts, marks, times):
    i = bisect_right(times, ts)-1
    return marks[i][1] if i>=0 else 'OUTSIDE_HANDOFF'


def build(args, output):
    with ZipFile(args.selected) as z:
        selection = z.read('selection.csv')
        jav = csv_rows(z.read('jaw_frames.csv'))
        with ZipFile(io.BytesIO(z.read('AR5_left_motion_segments.zip'))) as m:
            arm = {(d['episode'],d['frame']):d for line in m.read('rows.jsonl').splitlines() if (d:=json.loads(line))}
            run_list = json.loads(m.read('runs.json'))
    all_selections = csv_rows(selection)
    selected = [r for r in all_selections if r['review_status']=='success' and r['operator_success']=='true']
    runs = {r['run_id']:r for r in run_list}
    jaw = {(r['episode'],int(r['source_frame'])):r for r in jav}
    with ZipFile(args.verified) as z:
        evidence = json.loads(z.read('jaw/handoff_evidence.json'))
        handoffs = {d['episode']:d for d in evidence['episodes']}
    with ZipFile(args.qc) as z:
        hashes={f.split('  ',1)[1]:f.split('  ',1)[0] for f in z.read('batch_files.sha256').decode().splitlines()}
        a=json.loads(z.read('audit.json'))
        assert [r['episode'] for r in all_selections]==a['selection']
    overall=Counter(); cases=[]
    with ZipFile(output,'w',compression=ZIP_DEFLATED) as z:
        z.writestr('operator_review.csv', selection)
        for r in selected:
            episode=r['episode']; n=int(r['batch_no'])
            folder=args.raw / episode; h=handoffs[episode]; actions=h['actions']
            files={}
            for rel in [f'{episode}/frames.jsonl',f'{episode}/summary.json',f'{episode}/metadata.json',h['local_trajectory_file']]:
                file=args.raw / rel
                content=file.read_bytes()
                assert sha256(content).hexdigest()==hashes[rel],rel
                files[file.name]=content
            log=[json.loads(l) for l in files['session.jsonl'].splitlines()]
            for act in actions:
                for k, obj in act['milestones'].items():
                    row=log[obj['episode_log_line']-1]
                    assert row['event']==obj['event'] and abs(round(row['t']*1e9)-obj['host_ns'])<=1
            segs={s['index']:s for s in json.loads(files['summary.json'])['segments']}
            frames=list(map(json.loads,files['frames.jsonl'].splitlines()))
            marks=phase_marks(actions); mark_t=[t for t,_ in marks]
            lines=[]; counts=Counter(); previous=None
            for frame,f in enumerate(frames):
                ts=max(f['camera_host_ns'].values()); key=(episode,frame); j=jaw[key]; m=arm.get(key)
                seg=segs[f['segment']]
                assert frame==f['frame']==int(j['source_frame'])
                assert ts==int(j['observation_latest_camera_ns'])
                assert previous is None or previous<ts
                previous=ts
                valid=j['included']=='1'; arm_valid=m is not None
                start16=False
                if m is not None:
                    assert m['anchor_ns']==ts and m['camera_host_ns']==f['camera_host_ns']
                    assert max(m['rt_ns'],m['q_ns'],m['prior_send_ns'])<=ts<m['send_ns']
                    run=runs[m['run_id']]
                    start16=frame<=run['last_frame']-15
                phase=categorize(ts, marks, mark_t)
                obj={'episode':episode,'frame':frame,'segment':f['segment'],'video_frame':f['video_frame'],
                     'camera_times_ns':f['camera_host_ns'],'observation_time_ns':ts,
                     'handoff_phase_at_observation':phase,
                     'arm_target_valid':arm_valid,'arm_feedback_valid':arm_valid,'arm_16_step_start_valid':start16,
                     'motion_evidence':m,'jaw_event_label_valid':valid,'jaw_mask_reason':j['exclude_reason'] or None,
                     'next_observation_time_ns':ints(j,'next_observation_latest_camera_ns'),
                     'accepted_next':j['intent_event_in_next_interval'] or None,
                     'accepted_raw':ints(j,'intent_initial_raw_if_event'),'accepted_event_ns':ints(j,'intent_event_ns'),
                     'sent_next':j['sent_handoff_in_next_interval'] or None,
                     'sent_raw':ints(j,'sent_target_raw_if_event'),'sent_return_ns':ints(j,'sent_return_ns')}
                for label, k in [('accepted_next','accepted_event_ns'),('sent_next','sent_return_ns')]:
                    if obj[label] in ('CLOSE','OPEN'):
                        assert valid and ts<obj[k]<=obj['next_observation_time_ns']
                if not valid: assert not obj['accepted_next'] and not obj['sent_next']
                counts.update({'frames':1,'arm_frames':int(arm_valid),'arm_windows':int(start16),
                               'jaw_valid_frames':int(valid),phase:1})
                if obj['sent_next'] in ('CLOSE','OPEN'): counts['sent_switches']+=1
                if obj['accepted_next'] in ('CLOSE','OPEN'): counts['accepted_switches']+=1
                lines.append(freeze(obj))
            assert counts['sent_switches']==counts['accepted_switches']==2
            entries=[{'index':s['index'],'file':s['files'],'sha256':{role: hashes[episode+'/'+s['files'][role]] for role in ROLES}} for s in segs.values()]
            fn=f'episodes/{episode}.jsonl'
            z.writestr(fn,'\n'.join(lines)+'\n')
            cases.append({'batch_no':n,'episode':episode,'task':r['operator_task_language'],'visual_outcome':'success',
                          'timeline':fn,'counts':dict(counts),'source_video_segments':entries,'source_trajectory_jsonl':h['local_trajectory_file'],
                          'capture_start_ns':h['capture_start_host_ns'],'capture_boot_id':h['boot_id'],
                          'handoffs':actions})
            overall.update(counts)
        assert (len(cases),overall['frames'],overall['arm_frames'],overall['arm_windows'],overall['jaw_valid_frames'],overall['sent_switches'],overall['accepted_switches'])==(28,10753,3429,2859,10675,56,56)
        assert (overall['STOP_REQUESTED'],overall['PARKED_CONFIRMED'],overall['RESTARTING'],overall['OUTSIDE_HANDOFF'])==(115,628,43,9967)
        assert sum(x['counts']['arm_windows']>0 for x in cases)==12
        z.writestr('manifest.json',freeze({'schema':'ar5-source-demonstration-timelines/1','totals':dict(overall),'episodes':cases,
            'inputs_sha256':{name:sha256(x.read_bytes()).hexdigest() for name,x in [('qc_zip',args.qc),('verified_zip',args.verified),('selected_zip',args.selected)]}})+'\n')
        z.writestr('README.md',README)
        z.write(__file__,'build.py')


README="""# 左臂：一次原始抓放，一条时间轴

28 条人工复核成功的示教，每条保留从开始到结束的所有已存三图组。第 12、30 条失败，保留在原始复核表中。文件夹 episodes/ 有 28 个 JSONL 文件，每行一组三路画面，帧号从 0 开始。可直接用“原始目录／manifest.json 中分段对应的文件名”和 video_frame 定位该画面。原三路视频留在工位，包内存放视频定位、数据和校验值。

**适用范围。** 这是有缺测标记的离线数据时间轴，便于写统一训练读取器。既有 38 段运动集仍可直接用于运动分支。当前包未生成标准 LeRobot 训练目录，也未修改任何遥操程序。自定义读取器要尊重每个输出的标签有效标记；在单个 GR00T 动作块里跨越缺少手臂目标的时刻时，必须按时间步和输出字段屏蔽相应误差，不能只忽略整个样本或用零当作实测目标。训练与验证按原始示教或会话分组。

**运动。** 复用了已冻结的 12 条、38 段、3,429 组有实测状态和实际后继法兰目标的记录，共 2,859 个连续 16 步起点。motion_evidence 含左七关节实测弧度、基座法兰实测和绝对下发目标（3×4，平移单位米），以及图像之前的反馈时刻、之后的实际发送时刻、原始 JSONL 来源。缺失处 arm_target_valid 和 arm_feedback_valid 为 false，motion_evidence 为 null。此标记只表示本包的已选运动训练子集；未收录的时刻也可能有稀疏测量。停车也不自动产生新的法兰目标。arm_16_step_start_valid 仅标记不会越过原控制段边界的运动窗口起点。

**停臂交接。** handoff_phase_at_observation 使用当前三路全部到达的最后一个时间戳查询控制软件已写出的标志。意图确认到驻停确认是 STOP_REQUESTED（115 组），驻停确认到发起重启是 PARKED_CONFIRMED（628 组），重启到确认恢复是 RESTARTING（43 组）；另外 9,967 组是 OUTSIDE_HANDOFF，仅说明不在这 56 次交接阶段。以上描述软件阶段。“驻停”只在该程序已确认停臂后成立；驻停姿态和关节角只在交接记录内保存为该时刻的快照，不能向前或向后复制成每帧独立测量。多相机并非硬件同时曝光。manifest.json 中 handoffs 是包含后续结果的离线复核信息，勿将未来标志或未来帧用作输入。

**夹爪。** accepted_next 表示从本组最晚相机时间之后到下一组最晚时间（含）之间接受的开合意图；sent_next 表示此间实际完成发送调用的开合切换。训练模仿人的决策选前者，建模实际命令选后者，时间戳和数值分别保留。NO_NEW_HANDOFF 表示没有新的开合交接，不保证物体已夹紧、爪子静止或到位。初始化／重复发送未作为新的操作意图。对应 10,675 个可评估的图像间隔，其中 28 次闭、28 次开；末帧和被原质检认定不连续的相机间隔均留空。帧上未来事件字段只作标签。所有时间使用工位同一单调时钟，单位 ns。原始任务指令与人工判定可在 operator_review.csv 核对。

重建：python3 build.py --raw 原始目录 --selected AR5_LeftArm_12_LeRobot.zip --verified AR5_LeftArm_20261203_verified.zip --qc AR5_LeftVD_QC_results.zip --out 新ZIP路径
"""

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['raw','selected','verified','qc','out']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new output path')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        dest=Path(tmp)/'timelines.zip';build(a,dest)
        with ZipFile(dest) as z:
            assert z.testzip() is None
        if a.out.exists():p.error('Output appeared during build')
        dest.rename(a.out)
