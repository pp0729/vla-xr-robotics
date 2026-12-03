"""Exercise JSONL rotation, hard cap, and finite streaming replay without SDK/GUI."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

from ar5_operator.records import InputRecorder, replay_input


class FakeController:
    def __init__(self):
        self.config={'source_archive_sha256':'fixture'}
        self.scene=SimpleNamespace(metadata={'scene_sha256':'fixture'},
                                   flange_names={'left':'left_grasp_tcp','right':'right_grasp_tcp'},
                                   data=SimpleNamespace(time=0.0))
        self.fault=None

    def cycle(self,sample,now_ns):
        self.scene.data.time+=0.01
        return {'reason':'updated','modes':{'left':'following','right':'ungripped'},
                'actual_contact':None,'limits':{'left':None,'right':None},
                'max_actual_joint_speed_rad_s':0.0,
                'max_joint_tracking_error_rad':0.0}

    def reset(self):
        self.scene.data.time=0.0


def main():
    with tempfile.TemporaryDirectory(prefix='ar5_records_bounds_') as folder:
        root=Path(folder)
        path=root/'capture.jsonl'
        writer=InputRecorder(root,FakeController(),path,
                             segment_bytes=4096,session_bytes=16384)
        for i in range(100):
            writer.write({'type':'cycle','monotonic_ns':i*10_000_000,
                          'sample':{'timestamp_ns':i+1},'payload':'测'*200})
        assert writer.stop_reason=='session_byte_limit',writer.stop_reason
        assert writer.file is None
        parts=sorted(root.glob('capture*.jsonl'))
        assert len(parts)>=2
        lengths=[part.stat().st_size for part in parts]
        assert max(lengths)<=4096,lengths
        assert sum(lengths)<=16384,lengths
        for part in parts:
            with part.open(encoding='utf-8') as source:
                rows=[json.loads(line) for line in source]
            assert rows and rows[0]['type']=='metadata'
        replay=root/'small_replay.jsonl'
        with replay.open('x',encoding='utf-8') as out:
            for i in range(100):
                out.write(json.dumps({'type':'cycle','monotonic_ns':i*10_000_000,
                                      'sample':{'timestamp_ns':i+1}})+'\n')
        by_count=replay_input(FakeController(),replay,max_cycles=5,
                              max_input_seconds=10.)
        by_time=replay_input(FakeController(),replay,max_cycles=100,
                             max_input_seconds=.03)
        assert by_count['cycles']==5 and by_count['truncated_reason']=='max_cycles'
        assert by_time['cycles']==4 and by_time['truncated_reason']=='max_input_seconds'
        print(json.dumps({'pass':True,'segments':len(parts),'segment_bytes':lengths,
                          'session_bytes':sum(lengths),'count_replay_cycles':5,
                          'time_replay_cycles':4}))


if __name__=='__main__':
    main()
