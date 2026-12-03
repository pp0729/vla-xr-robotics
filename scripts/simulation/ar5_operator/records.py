"""Best-effort local input/output capture and deterministic headless input replay."""
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np


def safe_emit(label,value):
    try:
        print(label+' '+json.dumps(value,ensure_ascii=False,allow_nan=True,
              default=lambda x:x.tolist() if isinstance(x,np.ndarray) else
              x.item() if isinstance(x,np.generic) else repr(x)),flush=True)
    except (OSError,TypeError,ValueError):
        pass


def read_sdk(client,threshold,*,sides=("left","right")):
    """Official SDK getters; two timestamps expose the non-atomic read window."""
    before=int(client.get_timestamp_ns())
    sample={'timestamp_ns':None,'left':{'grip':None,'trigger':None,'pose':None},
            'right':{'grip':None,'trigger':None,'pose':None}}
    for side in sides:
        sample[side]['grip']=float(client.get_key_value_by_name(side+'_grip'))
        sample[side]['trigger']=float(client.get_key_value_by_name(side+'_trigger'))
    for side in sides:
        if sample[side]['grip']>threshold:
            sample[side]['pose']=client.get_pose_by_name(side+'_controller')
    after=int(client.get_timestamp_ns())
    sample['timestamp_ns']=after
    return sample,{'before_ns':before,'after_ns':after,'window_ns':after-before,'atomic':False}


def cycle_record(controller,sample,now_ns,read_window,info,sdk_error=None,
                 control_sample=None):
    """Keep the raw SDK sample even when a calibration gate holds the arms.

    control_sample, when present, is the explicitly neutral sample actually
    passed into DualOperator.  Replay must use it for that particular cycle.
    """
    scene=controller.scene
    record={'type':'cycle','monotonic_ns':int(now_ns),'sample':sample,
            'sdk_read':read_window,'sdk_error':sdk_error,'control':info,
            'request_pose_world':{side:controller.arm[side].requested_pose for side in ('left','right')},
            'raw_request_pose_world':{side:controller.arm[side].raw_requested_pose for side in ('left','right')},
            'constrained_pose_world':{side:controller.arm[side].constrained_pose for side in ('left','right')},
            'safety_control_pose_world':{side:controller.arm[side].control_pose for side in ('left','right')},
            'accepted_goal_q_rad':{side:controller.arm[side].goal_q for side in ('left','right')},
            'predicted_stop_anchor_q_rad':{side:controller.predicted_brake_targets[side]
                                            for side in ('left','right')},
            'limit_components':{side:controller.arm[side].component_limits for side in ('left','right')},
            'clutch_modes':{side:{'position_incremental':controller.arm[side].position_incremental_clutch,
                                  'orientation_incremental':controller.arm[side].rotation_incremental_clutch}
                            for side in ('left','right')},
            'limit_reasons':{side:controller.arm[side].limit_reason for side in ('left','right')},
            'ik':{side:controller.arm[side].ik_info for side in ('left','right')},
            'request_ik':{side:controller.arm[side].request_ik_info for side in ('left','right')},
            'ctrl_rad':scene.data.ctrl.tolist(),'qpos_rad':scene.arm_qpos().tolist(),
            'qvel_rad_s':scene.arm_qvel().tolist(),
            'fault':controller.fault,'fault_kind':getattr(controller,'fault_kind',None),
            'fault_event':info.get('fault_event'),'contact_event':info.get('actual_contact')}
    # Duplicated outside the general control diagnostic for direct, streaming
    # comparison of the assist phase against the original SDK hand sample.
    if controller.has_gripper:
        record['grasp_assist']=info.get('grasp_assist')
    if control_sample is not None:
        record['control_sample']=control_sample
    if controller.has_gripper:
        record['actual_tcp_world']={side:scene.flange(side) for side in ('left','right')}
        record['grasp_contact_state']={side:scene.grasp_contact_state(side)
                                       for side in ('left','right')}
        record['qpos_full_mixed']=scene.data.qpos.tolist()
        record['gripper']={}
        for side in ('left','right'):
            # Geometry/overlay diagnostics must never terminate physical
            # control or the raw input recorder.
            try:
                net_opening=scene.gripper_net_opening_m(side)
                net_error=None
            except Exception as exc:
                net_opening=None
                net_error=type(exc).__name__+': '+str(exc)
            try:
                pad_center_distance=scene.gripper_pad_center_distance_m(side)
                pad_error=None
            except Exception as exc:
                pad_center_distance=None
                pad_error=type(exc).__name__+': '+str(exc)
            try:
                takeover=controller.gripper_takeover_info(side)
                takeover_error=None
            except Exception as exc:
                takeover=None
                takeover_error=type(exc).__name__+': '+str(exc)
            record['gripper'][side]={
                'trigger':sample.get(side,{}).get('trigger'),
                'takeover':takeover,'takeover_error':takeover_error,
                'accepted_target_rad':controller.gripper_goal[side],
                'ctrl_rad':scene.gripper_ctrl(side),'actual_rad':scene.gripper_actual(side),
                'actual_velocity_rad_s':scene.gripper_velocity(side),
                'actuator_force_nm':scene.gripper_actuator_force(side),
                'actuator_force_limit_nm':float(scene.model.actuator_forcerange[scene.gripper_actuator_ids[side],1]),
                'contact_control':controller.gripper_control_status[side],
                'net_opening_m':net_opening,'net_opening_error':net_error,
                'pad_center_distance_m':pad_center_distance,
                'pad_center_distance_error':pad_error}
        record['bottle_pose_qpos']=scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist()
        if hasattr(scene,'plate_pose'):
            record['plate_pose_xyz_wxyz']=scene.plate_pose().tolist()
        record['qvel_full_mixed']=scene.data.qvel.tolist()
        record['contacts']=scene.last_contacts
        # Real grasp diagnostics should distinguish bottle sliding/tilting
        # relative to a moving TCP.  Only store this when either hand is
        # engaged or a finger-bottle contact is present; keep the recorder's
        # existing segment/session byte caps.  Diagnostic failure is inert.
        if (any(isinstance((sample.get(side) or {}).get('grip'),(int,float)) and
                (sample.get(side) or {})['grip']>controller.config['grip_threshold']
                for side in ('left','right')) or
                any(item.get('category')=='finger_bottle' for item in scene.last_contacts)):
            try:
                bottle=scene.data.body('sealed_500ml_bottle')
                bottle_xyz=np.asarray(bottle.xpos,float)
                bottle_rot=np.asarray(bottle.xmat,float).reshape(3,3)
                record['bottle_in_tcp']={}
                for side in ('left','right'):
                    tcp=np.asarray(record['actual_tcp_world'][side],float)
                    local_rot=tcp[:3,:3].T@bottle_rot
                    record['bottle_in_tcp'][side]={
                        'origin_xyz_m':(tcp[:3,:3].T@(bottle_xyz-tcp[:3,3])).tolist(),
                        'bottle_axis_z_in_tcp':local_rot[:,2].tolist(),
                        'rotation_tcp_bottle':local_rot.tolist()}
            except Exception as exc:
                record['bottle_in_tcp_error']=type(exc).__name__+': '+str(exc)
    else:
        record['actual_flange_world']={side:scene.flange(side) for side in ('left','right')}
    return record


class InputRecorder:
    SEGMENT_BYTES=64*1024*1024
    SESSION_BYTES=512*1024*1024

    def __init__(self,root,controller,output=None,segment_bytes=None,session_bytes=None,
                 synthetic_input=False):
        folder=root/'logs/ar5_operator'
        self.path=Path(output) if output is not None else folder/(
            'ar5_pico_'+datetime.now().strftime('%Y%m%d_%H%M%S')+f'_{os.getpid()}.jsonl')
        self.file=None
        self.segment_bytes=int(segment_bytes or self.SEGMENT_BYTES)
        self.session_bytes=int(session_bytes or self.SESSION_BYTES)
        if self.segment_bytes<4096 or self.session_bytes<self.segment_bytes:
            raise ValueError('Invalid recorder byte limits')
        self.segment_index=0
        self.segment_written=0
        self.session_written=0
        self.stop_reason=None
        mapping=getattr(controller.scene,'mapping',None)
        self.metadata={'type':'metadata','schema':6,'input_source':'sequential XRoboToolkit SDK getters',
                       'timestamp_note':'SDK stamp is shared, not a per-hand freshness guarantee or Unix time',
                       'pose_units':'metres assumed by this runtime, [x,y,z,qx,qy,qz,qw]; native SDK coordinate convention unverified',
                       'grip_trigger_units':'normalized [0,1]; shared SDK timestamp',
                       'joint_units':'arm/gripper rad, arm rad/s; free bottle qvel has m/s and rad/s',
                       'pad_distance_note':'distance between central finger pad centres, not surface clearance',
                       'net_opening_note':'signed closest surface gap between central finger pad collision geoms, metres',
                       'gripper_takeover_note':'absolute trigger 0=open, 1=closed after position match; held target while waiting',
                       'gripper_control_note':'operator target, bounded actuator ctrl, measured q/v and measured actuator force are distinct; contact force vectors are in MuJoCo contact frame',
                       'gripper_model_basis':(controller.scene.metadata.get('gripper_model_basis')
                                              if controller.has_gripper else None),
                       'grasp_assist_note':('disabled; trigger drives the matched manual gripper, '
                                            'and no automatic pickup pose overrides the hand'),
                       'local_time':'monotonic nanoseconds',
                       'mapping':mapping.snapshot() if mapping is not None else None,
                       'mapping_profile_sha256':mapping.profile_sha256 if mapping is not None else None,
                       'calibration_id':mapping.calibration_path if mapping is not None else None,
                       'pose_frame_identity':{
                           'sample.left/right.pose':'raw SDK tracking pose, xyzw; no camera calibration',
                           'raw_request_pose_world':{side:controller.scene.flange_names[side]
                                                     for side in ('left','right')},
                           'constrained_pose_world':{side:controller.scene.flange_names[side]
                                                      for side in ('left','right')},
                           'actual_tcp_world':{side:controller.scene.flange_names[side]
                                                for side in ('left','right')},
                           'all_tcp_pose_arrays':'world_from_tcp 4x4, metres and rotation matrix'},
                       'sample_semantics':('sample is the original SDK read; control_sample exists only '
                                           'when calibration/direction gate substitutes neutral grip'),
                       'segment_limit_bytes':self.segment_bytes,
                       'session_limit_bytes':self.session_bytes,
                       'scene_sha256':controller.scene.metadata.get('scene_xml_sha256',
                           controller.scene.metadata.get('scene_sha256')),
                       'vendor_archive_sha256':controller.config['source_archive_sha256'],
                       'config':controller.config}
        if synthetic_input:
            # Used only by finite no-PICO capture tests; never label as live SDK.
            self.metadata['input_source']='synthetic_no_pico'
            self.metadata['synthetic_input']=True
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.file=self.path.open('x',encoding='utf-8',buffering=1)
            self.write(self.metadata)
        except (OSError,TypeError,ValueError) as exc:
            self.close()
            safe_emit('AR5_RECORD_ERROR',{'path':str(self.path),'reason':str(exc)})

    def _segment_path(self,index):
        return self.path if index==0 else self.path.with_name(
            self.path.stem+f'.part{index:03d}'+self.path.suffix)

    def set_mapping(self,mapping):
        """New segment headers carry the currently effective mapping."""
        self.metadata['mapping']=mapping.snapshot()
        self.metadata['mapping_profile_sha256']=mapping.profile_sha256
        self.metadata['calibration_id']=mapping.calibration_path

    def _stop_at_limit(self):
        self.stop_reason='session_byte_limit'
        event={'type':'recording_limit','reason':self.stop_reason,
               'session_bytes':self.session_written,'max_bytes':self.session_bytes}
        line=(json.dumps(event,ensure_ascii=False)+'\n').encode('utf-8')
        if (self.file is not None and self.session_written+len(line)<=self.session_bytes and
                self.segment_written+len(line)<=self.segment_bytes):
            self.file.write(line.decode('utf-8'))
            self.session_written+=len(line)
            self.segment_written+=len(line)
        self.close()
        safe_emit('AR5_RECORD_LIMIT',{'path':str(self.path),
                  'bytes':self.session_written,'max_bytes':self.session_bytes,
                  'segments':self.segment_index+1,
                  'control_continues':True})

    def _rollover(self):
        self.close()
        self.segment_index+=1
        segment=self._segment_path(self.segment_index)
        self.file=segment.open('x',encoding='utf-8',buffering=1)
        self.segment_written=0
        header=dict(self.metadata,segment_index=self.segment_index,
                    continuation_of=str(self.path))
        self.write(header)
        if self.file is not None:
            safe_emit('AR5_RECORD_SEGMENT',{'path':str(segment),
                      'segment_index':self.segment_index})

    def write(self,value):
        if self.file is None:
            return
        try:
            line=json.dumps(value,ensure_ascii=False,allow_nan=True,
                            default=lambda x:x.tolist() if isinstance(x,np.ndarray) else
                            x.item() if isinstance(x,np.generic) else repr(x))+'\n'
            size=len(line.encode('utf-8'))
            if size>self.segment_bytes:
                self.stop_reason='single_record_exceeds_segment_limit'
                self.close()
                safe_emit('AR5_RECORD_LIMIT',{'path':str(self.path),
                          'reason':self.stop_reason,'record_bytes':size,
                          'segment_limit_bytes':self.segment_bytes,
                          'control_continues':True})
                return
            if self.session_written+size>self.session_bytes:
                self._stop_at_limit()
                return
            if self.segment_written+size>self.segment_bytes:
                # A fresh segment must contain its own metadata and the
                # triggering record. Reserve both before creating the file;
                # otherwise a session cap can leave an empty .partNNN file.
                header=dict(self.metadata,segment_index=self.segment_index+1,
                            continuation_of=str(self.path))
                header_size=len((json.dumps(header,ensure_ascii=False,allow_nan=True,
                    default=lambda x:x.tolist() if isinstance(x,np.ndarray) else
                    x.item() if isinstance(x,np.generic) else repr(x))+'\n').encode('utf-8'))
                if header_size+size>self.segment_bytes:
                    self.stop_reason='record_cannot_fit_with_segment_header'
                    self.close()
                    safe_emit('AR5_RECORD_LIMIT',{'path':str(self.path),
                              'reason':self.stop_reason,'header_bytes':header_size,
                              'record_bytes':size,'segment_limit_bytes':self.segment_bytes,
                              'control_continues':True})
                    return
                if self.session_written+header_size+size>self.session_bytes:
                    self._stop_at_limit()
                    return
                self._rollover()
                if self.file is None:
                    return
                # The new segment header also consumes the session budget.
                if self.session_written+size>self.session_bytes:
                    self._stop_at_limit()
                    return
            self.file.write(line)
            self.segment_written+=size
            self.session_written+=size
        except (OSError,TypeError,ValueError) as exc:
            self.close()
            safe_emit('AR5_RECORD_ERROR',{'path':str(self.path),'reason':str(exc)})

    def close(self):
        if self.file is not None:
            try:self.file.close()
            except OSError:pass
            self.file=None


def replay_input(controller,path,output=None,diagnostic=False,
                 max_cycles=60_000,max_input_seconds=600.0):
    """Use saved real or synthetic raw samples through the same control cycle."""
    reason=Counter()
    modes={side:Counter() for side in ('left','right')}
    count=0
    first_ns=last_ns=None
    contact_cycles=0
    fault_cycles=0
    limit_cycles=0
    max_speed=0.0
    max_tracking=0.0
    first_fault=None
    first_limit=None
    truncated_reason=None
    max_duration_ns=round(max_input_seconds*1e9)
    with Path(path).open(encoding='utf-8') as source:
        for line in source:
            if count>=max_cycles:
                truncated_reason='max_cycles'
                break
            item=json.loads(line)
            if item.get('type')=='metadata' and item.get('mapping') is not None:
                baseline=getattr(controller.scene,'mapping_baseline',None)
                if baseline is None:
                    raise ValueError('recorded mapping requires a baseline profile')
                from .mapping import from_snapshot
                controller.scene.mapping=from_snapshot(baseline,item['mapping'])
                continue
            if item.get('type')=='mapping_calibration':
                baseline=getattr(controller.scene,'mapping_baseline',None)
                if baseline is None:
                    raise ValueError('calibration event requires a baseline mapping')
                from .mapping import from_snapshot
                controller.scene.mapping=from_snapshot(baseline,item['mapping'])
                continue
            if item.get('type')=='reset':
                controller.reset()
                continue
            if item.get('type')!='cycle':
                continue
            now_ns=int(item['monotonic_ns'])
            if first_ns is not None and now_ns-first_ns>max_duration_ns:
                truncated_reason='max_input_seconds'
                break
            first_ns=now_ns if first_ns is None else first_ns
            last_ns=now_ns
            # Only logs explicitly marked by the live PICO path replay its
            # conditioning. Historical logs and target/policy replay stay unchanged.
            version=item.get('control',{}).get('pico_conditioning_version',0)
            if version not in (0,1):
                raise ValueError('unsupported recorded PICO conditioning version')
            info=controller.cycle(item.get('control_sample',item['sample']),now_ns,
                                  pico_live=bool(version))
            count+=1
            label=info['reason']
            if label.startswith('SDK timestamp stalled for '):
                label='SDK timestamp stalled'
            reason[label]+=1
            for side in ('left','right'):
                modes[side][info['modes'][side]]+=1
            contact_cycles+=bool(info['actual_contact'])
            fault_cycles+=controller.fault is not None
            limited=any(mode=='limited' for mode in info['modes'].values())
            limit_cycles+=limited
            max_speed=max(max_speed,info['max_actual_joint_speed_rad_s'])
            max_tracking=max(max_tracking,info['max_joint_tracking_error_rad'])
            if first_fault is None and controller.fault:
                first_fault={'cycle':count,'time_s':(now_ns-first_ns)*1e-9,'reason':controller.fault}
            if first_limit is None and limited:
                first_limit={'cycle':count,'time_s':(now_ns-first_ns)*1e-9,
                             'limits':info['limits']}
            if diagnostic and count%100==0:
                safe_emit('AR5_REPLAY_STATE',{'elapsed_s':(now_ns-first_ns)*1e-9,
                          'modes':info['modes'],'reason':info['reason']})
    result={'source':str(path),'source_kind':'saved raw SDK samples; previous outputs are not reused',
            'cycles':count,'input_duration_s':(last_ns-first_ns)*1e-9 if count else 0,
            'simulated_time_s':float(controller.scene.data.time),'reasons':dict(reason),
            'modes':{side:dict(counter) for side,counter in modes.items()},
            'physical_contact_cycles':contact_cycles,'fault_cycles':fault_cycles,
            'limited_cycles':limit_cycles,'max_actual_speed_rad_s':max_speed,
            'max_joint_tracking_error_rad':max_tracking,
            'first_fault':first_fault,'first_limit':first_limit}
    result.update({'truncated_reason':truncated_reason,
                   'replay_max_cycles':max_cycles,
                   'replay_max_input_seconds':max_input_seconds})
    if output is not None:
        Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    safe_emit('AR5_REPLAY',result)
    return result
