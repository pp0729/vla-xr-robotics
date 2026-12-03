"""One B scene/renderer shared by reset preview and the existing model runner."""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import signal
from threading import Event,Lock
import time
import numpy as np

from .bottle_placement import BottlePlacement
from .camera_capture import CameraCapture
from .controller import DualOperator
from .model_closed_loop_sync import (_RenderedFrame,_reset_startup,
    run_model_closed_loop_sync,model_request_budget)
from .model_closed_loop import _Pacer
from .model_page_media import verify_checkpoint,transcode_replay,send_video
from .model_page_ui import HTML
from .pick_model import PickScene
from .policy_executor import PolicyExecutor
from .shadow_inference import ModelInferenceBridge
from .task_text import DEFAULT_TASK_DESCRIPTION


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


class PreparationEvents:
    def __init__(self):self.rows=[]
    def write(self,row):
        if len(self.rows)>=64:raise RuntimeError('bounded reset event buffer exhausted')
        self.rows.append(row)


class ModelPage:
    def __init__(self,root,config_path,scene_path,port,session_max_s,enabled_arms='left',inference_tcp_crosshair=False):
        self.root=Path(root)
        self.inference_tcp_crosshair=bool(inference_tcp_crosshair)
        self.run_root=self.root/'logs/ar5_model_closed_loop'
        self.run_root.mkdir(parents=True,exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.session=self.root/'logs/ar5_model_pages'/('session_'+stamp)
        self.session.mkdir(parents=True,exist_ok=False)
        self.lock=Lock();self.stop=Event();self.start_pending=False
        self.state={'phase':'loading','message':'加载B场景','error':None,'offsets':[0.,0.,0.,0.],
            'preparation_id':0,'checkpoint':None,'progress':None,'latest_result':None}
        self.enabled_sides=('left','right') if enabled_arms=='both' else ('left',)
        self.state['enabled_arms']=enabled_arms
        self.state['inference_tcp_crosshair']=self.inference_tcp_crosshair
        self.history=[]
        for folder in sorted(self.run_root.glob('run_*'),reverse=True)[:1000]:
            if (folder/'page_result.json').is_file():self.history.append({'run':folder.name})
            if len(self.history)>=50:break
        self.scene=PickScene(self.root,json.loads(Path(config_path).read_text()),Path(scene_path))
        self.controller=DualOperator(self.scene)
        self.scene.bottle_placement=BottlePlacement(self.scene)
        self.latch=_RenderedFrame()
        self.camera=CameraCapture(self.scene.model,self.session/'preview',
            preview_port=port,metadata={'input_source':'model_page_idle_preview'},
            max_episodes=100,episode_max_s=180,episode_max_bytes=128*1024*1024,
            session_max_bytes=1024*1024*1024,on_frame=self.latch.on_frame,web_page=self)
        self.deadline=time.monotonic()+session_max_s
        self.hold=None;self.prepared=None;self.checkpoint=None
        self.expected_checkpoint=None;self.click_ns=None

    def update(self,**changes):
        with self.lock:self.state.update(changes)

    def physical_state(self):
        scene=self.scene
        return {'sim_time_s':float(scene.data.time),'full_qpos':scene.data.qpos.tolist(),
            'full_qvel':scene.data.qvel.tolist(),'full_ctrl':scene.data.ctrl.tolist(),
            'bottle_pose_xyz_wxyz':scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
            'plate_pose_xyz_wxyz':scene.plate_pose().tolist()}

    def refresh_actual(self):
        state=self.physical_state()
        self.update(sim_time_s=state['sim_time_s'],actual_bottle_pose=state['bottle_pose_xyz_wxyz'],
                    actual_plate_pose=state['plate_pose_xyz_wxyz'])

    def require_placement_allowed(self):
        with self.lock:
            if self.state['phase'] not in ('ready','finished','error') or self.start_pending:
                raise ValueError('请等待本轮推理及保存完成后再改摆位')

    def request_start(self,enabled_arms=None):
        camera=self.camera.status()
        with self.lock:
            if self.state['phase']!='ready' or self.start_pending:
                raise ValueError('请先应用并复位，并等待实际预览就绪')
            if self.deadline-time.monotonic()<180:
                raise ValueError('本页面会话剩余不足180秒；请重启页面后再开始')
            if camera['bottle_position_request']['pending'] or camera['recording_phase'] not in ('idle','stopped'):
                raise ValueError('摆位或记录器尚未就绪')
            mode=enabled_arms or self.state['enabled_arms']
            if mode not in ('left','both'):raise ValueError('未知执行侧')
            self.enabled_sides=('left','right') if mode=='both' else ('left',)
            self.state['enabled_arms']=mode
            self.start_pending=True;self.click_ns=time.monotonic_ns()
            self.state['phase']='running';self.state['message']='已接受开始请求，冻结当前观测并核对checkpoint'
        return {'accepted':True}

    def status(self):
        camera=self.camera.status()
        with self.lock:value=deepcopy(self.state)
        alive=camera['worker_alive'] and camera['worker_heartbeat_age_s'] is not None and camera['worker_heartbeat_age_s']<=3
        value.update(camera_alive=alive,preview_ready=(alive and camera['latest_frame']>=0
            and camera['latest_sim_time_s'] is not None),runs=deepcopy(self.history),
            can_start=time.monotonic()+180<=self.deadline)
        return value

    def handle_get(self,handler,path):
        if path=='/':
            body=HTML.encode();kind='text/html; charset=utf-8'
        elif path=='/model-status.json':
            body=json.dumps(self.status(),ensure_ascii=False,allow_nan=False).encode();kind='application/json; charset=utf-8'
        elif path.startswith('/runs/'):
            parts=path.split('/')
            if len(parts) not in (4,5) or not parts[2].startswith('run_') or Path(parts[2]).name!=parts[2]:
                handler.send_error(404);return True
            if len(parts)==4 and parts[3]=='page_result.json':
                target=self.run_root/parts[2]/'page_result.json'
                if not target.is_file():handler.send_error(404);return True
                body=target.read_bytes();kind='application/json; charset=utf-8'
            elif len(parts)==5 and parts[3]=='replay' and parts[4] in (
                    'cam_high.mp4','cam_left_wrist.mp4','cam_right_wrist.mp4'):
                target=self.run_root/parts[2]/'replay'/parts[4]
                if not target.is_file():handler.send_error(404);return True
                send_video(handler,target);return True
            else:handler.send_error(404);return True
        else:return False
        handler.send_response(200);handler.send_header('Content-Type',kind)
        handler.send_header('Cache-Control','no-store');handler.send_header('Content-Length',str(len(body)))
        handler.end_headers()
        try:handler.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
        return True

    def prepare(self,offsets):
        self.update(phase='preparing',message='复位并稳定保持；尚未请求模型',error=None,progress=None)
        events=PreparationEvents()
        with self.camera.model_read_lock:
            self.prepared=_reset_startup(self.controller,events,
                time.monotonic_ns()+10_000_000_000,[None],offsets[:2],offsets[2:])
            self.camera.on_sim_reset()
            with self.latch.condition:self.latch.latest=None
            placement=self.scene.bottle_placement
            self.camera.bind_bottle_placement(placement.snapshot(),placement.snapshot(plate=True))
        self.hold=PolicyExecutor(self.controller,enabled_sides=('left',),action_valid_s=.12,
                                enforce_operator_reference_bounds=False)
        self.hold.begin(time.monotonic_ns());self.hold.stop()
        with self.lock:
            prep_id=self.state['preparation_id']+1
        write_json(self.session/f'preparation_{prep_id:03d}.json',{'offsets_cm':list(offsets),
            'startup':self.prepared,'events':events.rows})
        self.camera.finish_bottle_position_request(True,'已应用并复位')
        self.refresh_actual()
        self.update(phase='ready',message='先查看实时画面，再点击开始推理',
                    offsets=list(offsets),preparation_id=prep_id)

    def run_once(self):
        click_ns=self.click_ns
        info=verify_checkpoint()
        if self.expected_checkpoint is not None and info['path']!=self.expected_checkpoint:
            raise RuntimeError('服务checkpoint已改变；本会话不混用不同权重')
        self.checkpoint=info;self.update(checkpoint=info)
        prepared=deepcopy(self.prepared)
        prepared['kind']='reset_preview_actual_state_takeover_not_recorded_replay'
        prepared['physical_state_at_start_click']=self.physical_state()
        prepared['start_clicked_monotonic_ns']=click_ns
        prepared['preview_hold_cycles']=round(self.scene.data.time/.01)-prepared['cycles']
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        run=self.run_root/('run_'+stamp)
        bridge=ModelInferenceBridge(self.scene,self.root,DEFAULT_TASK_DESCRIPTION,
            run/'inference',max_requests=model_request_budget(16),max_runtime_s=150)
        offsets=tuple(self.state['offsets'])
        summary=run_model_closed_loop_sync(self.controller,bridge,run,
            startup_mode='reset',execution_horizon=16,enabled_sides=self.enabled_sides,
            inference_tcp_crosshair=self.inference_tcp_crosshair,bottle_offset_cm=offsets[:2],plate_offset_cm=offsets[2:],
            prepared_startup=prepared,shared_camera=self.camera,shared_render_latch=self.latch,
            on_progress=lambda value:self.update(progress=value,message='模型同步闭环，100Hz控制／500Hz物理'),
            stop_event=self.stop,wall_started_ns=click_ns,run_context={'checkpoint':info,
                'page_session':str(self.session),'preparation_id':self.state['preparation_id']})
        self.update(phase='saving',message='模型已停止；串行封装三路浏览器回放')
        videos={};metadata={};evidence=[];media_error=None
        try:
            if not summary['video_finalized']:raise RuntimeError('本轮未完成原始视频封装')
            videos,metadata,evidence=transcode_replay(self.root,run,summary,click_ns+180_000_000_000)
        except Exception as exc:media_error=f'{type(exc).__name__}: {exc}'
        verified_after=None
        try:verified_after=verify_checkpoint()
        except Exception as exc:media_error=(media_error or '')+' checkpoint复核失败：'+str(exc)
        keys=('video.cam_left_wrist','video.cam_right_wrist','video.cam_high')
        proof=summary.get('first_observation') or {}
        input_ok=len(evidence)==2 and all(all(e.get('observation_shapes',{}).get(k)==[1,480,640,3]
            for k in keys) and e.get('camera_jpeg_sha256')==proof.get('camera_jpeg_sha256')
            and e.get('state18_rad')==proof.get('state18_rad') for e in evidence)
        result={'run':run.name,'summary_path':str(run/'summary.json'),'videos':videos,
            'checkpoint':info,'checkpoint_after':verified_after,
            'same_checkpoint_before_after':bool(verified_after and info['path']==verified_after['path']
                                                 and info['pid']==verified_after['pid']),
            'inference_tcp_crosshair':self.inference_tcp_crosshair,
            'stop_reason':summary['stop_reason'],'prediction_requests':summary['prediction_requests'],
            'model_control_sim_duration_s':summary['model_control_sim_duration_s'],
            'stages':(summary.get('task_evidence') or {}).get('stages',{}),
            'task_complete':bool((summary.get('task_evidence') or {}).get('complete')),
            'first_bottle_pose':metadata.get('bottle_placement',{}).get('first_frame_actual_pose_xyz_wxyz'),
            'first_plate_pose':metadata.get('plate_placement',{}).get('first_frame_actual_pose_xyz_wxyz'),
            'offsets_cm':list(offsets),'first_request_three_rgb_verified':input_ok,
            'first_request_evidence':evidence,'preview_takeover_state':prepared['physical_state_at_start_click'],
            'execution_horizon':16,'enabled_sides':list(self.enabled_sides),'startup_mode':'reset','media_error':media_error}
        write_json(run/'page_result.json',result)
        self.history.insert(0,{'run':run.name});self.history=self.history[:50]
        self.refresh_actual()
        self.update(phase='finished',message='本轮已结束；应用并复位可再跑一轮',
                    latest_result=result,error=media_error,progress=None)

    def serve(self):
        def shutdown(*_args):self.stop.set()
        previous={s:signal.signal(s,shutdown) for s in (signal.SIGINT,signal.SIGTERM)}
        self.camera.start()
        try:
            info=verify_checkpoint();self.expected_checkpoint=info['path'];self.update(checkpoint=info)
            self.prepare((0.,0.,0.,0.))
            pacer=_Pacer();idle_ticks=0
            print('AR5_MODEL_PAGE http://127.0.0.1:'+str(self.camera.preview_port)+'/',flush=True)
            while not self.stop.is_set() and time.monotonic()<self.deadline:
                offsets=self.camera.take_bottle_position_request()
                if offsets is not None:
                    try:
                        if len(offsets)==2:offsets=(*offsets,*self.state['offsets'][2:])
                        self.prepare(offsets);pacer=_Pacer()
                    except Exception as exc:
                        self.camera.finish_bottle_position_request(False,str(exc))
                        self.update(phase='error',message='摆位未应用',error=str(exc))
                with self.lock:
                    pending=self.start_pending;self.start_pending=False
                    phase=self.state['phase']
                if pending:
                    try:self.run_once()
                    except Exception as exc:self.update(phase='error',message='本轮启动或保存错误',error=str(exc))
                    pacer=_Pacer();continue
                if phase=='ready':
                    before=float(self.scene.data.time);tick=pacer.next()
                    self.hold.tick(tick)
                    if self.controller.fault:
                        self.update(phase='error',error=self.controller.fault,message='请应用并复位')
                    self.camera.offer(self.scene.data,cycle_index=round(self.scene.data.time/.01),
                        sim_time_before_s=before,control_started_ns=tick)
                    idle_ticks+=1
                    if idle_ticks%10==0:self.refresh_actual()
                else:time.sleep(.02)
        finally:
            self.stop.set();self.camera.close(timeout_s=15)
            for sig,handler in previous.items():signal.signal(sig,handler)
            write_json(self.session/'session_end.json',{'last_state':self.state,'runs':self.history})
        return 0


def run_page(root,config_path,scene_path,*,port=8770,session_max_s=600,enabled_arms='left',inference_tcp_crosshair=False):
    return ModelPage(root,config_path,scene_path,port,session_max_s,enabled_arms,inference_tcp_crosshair).serve()
