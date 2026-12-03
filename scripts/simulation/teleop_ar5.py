"""Independent PICO -> dual V2 AR5 MuJoCo teleoperation; no arguments starts teleop."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
from threading import Event
import time

import mujoco

from ar5_operator.controller import DualOperator
from ar5_operator.calibration import DirectionCalibrator,save_calibration
from ar5_operator.frames import pose_error
from ar5_operator.mapping import load_active,load_baseline
from ar5_operator.model import V2Scene
from ar5_operator.pick_model import PickScene
from ar5_operator.records import InputRecorder,cycle_record,read_sdk,replay_input,safe_emit
from ar5_operator.target_replay import replay_targets
from ar5_operator.policy_replay import replay_policy_goals
from ar5_operator.visuals import OperatorVisuals,viewer_texts
from ar5_operator.task_text import DEFAULT_TASK_DESCRIPTION


def ensure_scene(root,scene_path):
    if scene_path.is_file():
        return
    sys.path.insert(0,str(root/'scripts/misc'))
    if scene_path.parent.name=='operator_pick_omni':
        from build_ar5_pick_scene import build
        resources = json.loads((root/'configs/ar5_local_resources.json').read_text(encoding='utf-8'))
        description_dir = Path(resources['robot_description_dir'])
        if not description_dir.is_absolute():
            raise ValueError('robot_description_dir must be an absolute path')
        build(root,description_dir,
              scene_path.parent,root/'configs/ar5_pick.json')
        safe_emit('AR5_PICK_SCENE_CREATED',{'path':str(scene_path)})
        return
    dual=root/'third_party/rokae_ar5_v2/derived/dual_shoulder'
    if not dual.exists():
        from build_ar5_dual_scene import build as build_dual
        layout=json.loads((root/'configs/rokae_ar5_shoulder.json').read_text())
        build_dual(root,dual,layout)
        safe_emit('AR5_DUAL_CREATED',{'path':str(dual)})
    from build_ar5_operator_scene import build
    metadata=build(root,scene_path.parent)
    safe_emit('AR5_SCENE_CREATED',{'path':str(scene_path),'table':metadata['table']})


def viewer_setup(viewer):
    viewer.cam.lookat[:]=[.34,0,.47]
    viewer.cam.distance=1.6
    viewer.cam.azimuth=125
    viewer.cam.elevation=-18
    viewer.opt.geomgroup[0]=0
    viewer.opt.geomgroup[1]=1
    viewer.opt.label=mujoco.mjtLabel.mjLABEL_NONE


def wait_viewer_threads(before,timeout_s=5.0):
    """Let MuJoCo's passive GUI thread finish before GLFW interpreter teardown."""
    deadline=time.monotonic()+timeout_s
    threads=[thread for thread in threading.enumerate()
             if thread not in before and thread is not threading.current_thread()]
    for thread in threads:
        thread.join(max(0.0,deadline-time.monotonic()))
    pending=[thread.name for thread in threads if thread.is_alive()]
    if pending:
        safe_emit('AR5_VIEWER_SHUTDOWN_PENDING',{'threads':pending})


def preview(controller,max_seconds=None,tcp_crosshair=True):
    from mujoco import viewer as mj_viewer
    visuals=OperatorVisuals(controller.scene,tcp_crosshair=tcp_crosshair)
    camera_capture=None
    if controller.scene.metadata.get('camera_rigs'):
        from ar5_operator.camera_capture import CameraCapture
        camera_capture=CameraCapture(
            controller.scene.model,Path(__file__).resolve().parents[2]/'logs/ar5_camera_episodes',
            metadata={'task_description':'static camera preview; no PICO and no video recording',
                      'camera_rigs':controller.scene.metadata['camera_rigs']},
            on_event=safe_emit)
    deadline_ns=(time.monotonic_ns()+int(max_seconds*1e9)
                 if max_seconds is not None else None)
    max_frames=(max(1,int(max_seconds*35)) if max_seconds is not None else None)
    frames=0
    viewer_threads_before=set(threading.enumerate())
    toggle_crosshair=Event()
    last_crosshair_key_ns=0
    def preview_key(key):
        nonlocal last_crosshair_key_ns
        if key in (ord('X'),ord('x')):
            now=time.monotonic_ns()
            if now-last_crosshair_key_ns>=750_000_000:toggle_crosshair.set()
            last_crosshair_key_ns=now
    with mj_viewer.launch_passive(controller.scene.model,controller.scene.data,key_callback=preview_key) as viewer:
        with viewer.lock():
            viewer_setup(viewer)
            if camera_capture is not None:
                camera_capture.start()
                camera_capture.offer(controller.scene.data,
                                     state={'preview_static':True},
                                     action={'source':'none; static preview'})
        if camera_capture is not None:
            safe_emit('AR5_CAMERA_STATIC_PREVIEW',
                      {'url':'http://127.0.0.1:8765/',
                       'camera_names':['cam_left_wrist','cam_right_wrist','cam_high']})
        last_visual_error_ns=0
        try:
            while viewer.is_running() and (deadline_ns is None or time.monotonic_ns()<deadline_ns) and (max_frames is None or frames<max_frames):
                try:
                    with viewer.lock():
                        if toggle_crosshair.is_set():
                            toggle_crosshair.clear();visuals.tcp_crosshair=not visuals.tcp_crosshair
                        metrics=visuals.update(viewer,controller)
                    viewer.set_texts(viewer_texts(controller,
                        {'sdk_timestamp_status':'preview','new_sdk_sample':False,'physics_time_s':0},
                        metrics,{'left':0.0,'right':0.0},0.0))
                except Exception as exc:
                    now_ns=time.monotonic_ns()
                    if now_ns-last_visual_error_ns>=1_000_000_000:
                        safe_emit('AR5_VISUAL_ERROR',{'reason':type(exc).__name__+': '+str(exc)})
                        last_visual_error_ns=now_ns
                viewer.sync()
                frames+=1
                time.sleep(1/30)
        except KeyboardInterrupt:
            pass
        finally:
            if camera_capture is not None:
                camera_capture.close()
        safe_emit('AR5_PREVIEW_LOOP_END',{'frames':frames})
    wait_viewer_threads(viewer_threads_before)
    safe_emit('AR5_PREVIEW_CLOSED',{'frames':frames})


def neutral_calibration_sample(sample):
    """Hold the robot while retaining the actual SDK sample in the log.

    The explicit hold marker also neutralizes a previously cached grip when
    two sequential SDK polls share a timestamp.
    """
    return {'timestamp_ns':sample.get('timestamp_ns'),'_force_input_hold':True,
            'left':{'grip':0.0,'trigger':0.0,'pose':None},
            'right':{'grip':0.0,'trigger':0.0,'pose':None}}


def mapping_banner(controller,calibrator,direction_gate,calibration_pending=False):
    mapping=getattr(controller.scene,'mapping',None)
    if mapping is None:
        return 'MAPPING: preserved arm-only fixed-axis mode.'
    status=('USER-VALIDATED' if mapping.verified else 'NOT DIRECTION-VALIDATED')
    lines=[f'MAPPING {status}: yaw={mapping.yaw_rad:+.3f} rad; '
           f'translation={mapping.translation_gain:.3f} m/m; '
           f'rotation={mapping.rotation_gain:.3f} rad/rad']
    if calibration_pending:
        lines.append('STABILIZING: keep both grips released while both arms settle; '
                     'direction sampling starts after 0.5 s below 0.02 rad/s.')
    elif direction_gate and (calibrator is None or not calibrator.active):
        lines.append('ROBOT HELD: press C to check forward/right/up; '
                     'calibration grip never commands an arm.')
    else:
        lines.append('C: explicit direction recalibration (both grips released).')
    if calibrator is not None and calibrator.active:
        lines.extend(calibrator.display_lines())
    return '\n'.join(lines)


def camera_status_text(status):
    """Viewer/terminal wording from the recorder worker's actual status."""
    phase=status.get('recording_phase')
    age=status.get('worker_heartbeat_age_s')
    if phase!='error' and (not status.get('worker_alive') or age is None or age>3.0):
        return 'RGB CONNECTION LOST / STATE UNKNOWN'
    if phase=='recording':
        return ('RGB RECORDING {:.1f}s {} frames {}'.format(
            status.get('episode_elapsed_s') or 0.0,
            status.get('episode_frames_written') or 0,
            status.get('episode_name') or 'episode pending'))
    if phase=='saving':
        return 'RGB SAVING '+str(status.get('episode_name') or 'episode')
    if phase=='stopped':
        return 'RGB STOPPED '+str(status.get('last_episode_name') or 'no episode')
    if phase=='error':
        return 'RGB ERROR '+str(status.get('last_error') or 'recorder error')
    return 'RGB NOT RECORDING'


def reset_capture_for_next_episode(controller,camera_capture,writer,root,
                                   first_raw_path,reset_number,*,synthetic_input=False,
                                   bottle_offset_cm=None,plate_offset_cm=None):
    """Reset one B capture in place and open a fresh, uniquely named 100 Hz log.

    The caller owns the MuJoCo viewer lock. A failed log open leaves the live
    physical state and existing raw recorder untouched.
    """
    if not camera_capture.reset_allowed():
        raise RuntimeError('请先停止录制')
    placement=getattr(controller.scene,'bottle_placement',None)
    offsets=(*(bottle_offset_cm if bottle_offset_cm is not None else placement.offset_cm),
             *(plate_offset_cm if plate_offset_cm is not None else placement.plate_offset_cm)) if placement else None
    candidate=placement.validate(*offsets) if placement else None
    previous=placement.current_candidate() if placement else None
    base=Path(first_raw_path)
    suffix=base.suffix or '.jsonl'
    next_path=base.with_name(
        f'{base.stem}.reset{reset_number:03d}_{time.monotonic_ns()}{suffix}')
    next_writer=InputRecorder(root,controller,next_path,synthetic_input=synthetic_input)
    if next_writer.file is None:
        raise RuntimeError('下一条100Hz日志无法创建；场景未复位')
    with camera_capture.model_read_lock:
        try:
            camera_capture.bind_raw_log(next_writer.path)
            if placement:
                placement.commit(candidate)
            controller.reset(require_release=True)
            camera_capture.on_sim_reset()
            if placement:
                camera_capture.bind_bottle_placement(placement.snapshot(),placement.snapshot(plate=True))
        except Exception:
            if placement:
                placement.commit(previous)
            try:
                camera_capture.bind_raw_log(writer.path)
            except Exception:
                pass
            next_writer.close()
            raise
    stamp=time.monotonic_ns()
    writer.write({'type':'reset','monotonic_ns':stamp,
                  'next_raw_100hz_log':str(next_writer.path.resolve())})
    writer.close()
    next_writer.write({'type':'capture_segment_start','monotonic_ns':stamp,
                       'reset_number':reset_number,
                       'bottle_placement':placement.snapshot() if placement else None,
                       'plate_placement':placement.snapshot(plate=True) if placement else None,
                       'previous_raw_100hz_log':str(writer.path.resolve())})
    return next_writer


def run(controller,root,record_path=None,diagnostic=False,
        task_description=DEFAULT_TASK_DESCRIPTION,
        shadow_requests=None,tcp_crosshair=True):
    from mujoco import viewer as mj_viewer
    from xrobotoolkit_teleop.common.xr_client import XrClient
    client=XrClient()
    writer=InputRecorder(root,controller,record_path)
    visuals=OperatorVisuals(controller.scene,tcp_crosshair=tcp_crosshair)
    safe_emit('AR5_RECORD',{'path':str(writer.path),'enabled':writer.file is not None})
    shadow_bridge=None
    if shadow_requests is not None:
        from ar5_operator.shadow_inference import ShadowInferenceBridge
        shadow_output=(root/'logs/ar5_shadow_inference'/
            ('shadow_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')))
        shadow_bridge=ShadowInferenceBridge(
            controller.scene,root,task_description,shadow_output,
            max_requests=shadow_requests)
        safe_emit('AR5_SHADOW_CONFIG',{'output_dir':str(shadow_output),
                  'model_endpoint':'127.0.0.1:15555',
                  'execution_enabled':False,'warmup_requests':1,
                  'measured_requests':shadow_requests,
                  'camera_sampling_period_s':0.05,
                  'minimum_model_request_period_s':0.25,
                  'policy_action_valid_s':0.12})
    camera_capture=None
    export_manager=None
    if controller.scene.metadata.get('camera_rigs'):
        # The physical model and control path stay exactly the same. This
        # renderer has its own MjData and never steps the live simulation.
        from ar5_operator.camera_capture import CameraCapture
        from ar5_operator.episode_export import EpisodeExportManager
        export_manager=EpisodeExportManager(root,root/'logs/ar5_camera_episodes')
        def camera_event(label,value):
            safe_emit(label,value)
            if label in ('AR5_CAMERA_RECORD_START','AR5_CAMERA_RECORD_END',
                         'AR5_CAMERA_ERROR','AR5_CAMERA_RECORD_LIMIT'):
                # The event is emitted after the worker commits its state.
                try:
                    print('=== '+camera_status_text(camera_capture.status())+' ===',flush=True)
                except (OSError,TypeError,ValueError):
                    pass
        camera_capture=CameraCapture(
            controller.scene.model,root/'logs/ar5_camera_episodes',
            metadata={'task_description':task_description,
                      'input_source':'xrobotoolkit_sdk_live',
                      'capture_contract_version':'ar5_b_rgb_state_ctrl_v2_cycle_trace',
                      'source_scene':str(controller.scene.scene_path.resolve()),
                      'scene_sha256':controller.scene.metadata['scene_sha256'],
                      'config_sha256':controller.scene.metadata['config_sha256'],
                      'camera_rigs':controller.scene.metadata['camera_rigs'],
                      'joint_layout':[
                          {'name':mujoco.mj_id2name(controller.scene.model,
                                                    mujoco.mjtObj.mjOBJ_JOINT,i),
                           'qpos_address':int(controller.scene.model.jnt_qposadr[i]),
                           'qvel_address':int(controller.scene.model.jnt_dofadr[i]),
                           'mujoco_joint_type':int(controller.scene.model.jnt_type[i])}
                          for i in range(controller.scene.model.njnt)],
                      'actuator_ctrl_order':[
                          mujoco.mj_id2name(controller.scene.model,
                                            mujoco.mjtObj.mjOBJ_ACTUATOR,i)
                          for i in range(controller.scene.model.nu)],
                      'actuator_ctrl_units':'position setpoints in rad for arm/gripper hinges',
                      'operator_mapping_at_run_start':(controller.scene.mapping.snapshot()
                                                   if controller.scene.mapping is not None else None)},
            on_event=camera_event,
            raw_log_path=writer.path,
            export_manager=export_manager,
            on_frame=(shadow_bridge.offer_rendered if shadow_bridge is not None else None))
        if controller.scene.scene_path.parent.name=='operator_pick_omni_camera_b':
            from ar5_operator.bottle_placement import BottlePlacement
            controller.scene.bottle_placement=BottlePlacement(controller.scene)
            placement=controller.scene.bottle_placement.snapshot()
            camera_capture.bind_bottle_placement(placement,controller.scene.bottle_placement.snapshot(plate=True))
            writer.write({'type':'bottle_placement','monotonic_ns':time.monotonic_ns(),
                          'bottle_placement':placement,
                          'plate_placement':controller.scene.bottle_placement.snapshot(plate=True)})
    @contextmanager
    def camera_session():
        try:
            if shadow_bridge is not None:
                shadow_bridge.start()
            if camera_capture is not None:
                camera_capture.start()
            yield
        finally:
            # Contexts exit in reverse order, before the passive viewer and
            # its shared MjModel are torn down.
            if camera_capture is not None and not camera_capture.close():
                safe_emit('AR5_CAMERA_SHUTDOWN_PENDING',
                          {'reason':'renderer did not exit within 15 s'})
            if export_manager is not None and not export_manager.close(timeout_s=600):
                safe_emit('AR5_EXPORT_SHUTDOWN_PENDING',
                          {'reason':'export worker did not finish within 600 s'})
            if shadow_bridge is not None:
                safe_emit('AR5_SHADOW_END',shadow_bridge.close())
    reset_requested=Event()
    collision_view_requested=Event()
    crosshair_requested=Event()
    last_x_callback_ns=0
    calibration_requested=Event()
    camera_toggle_requested=Event()
    last_v_callback_ns=0
    mapping=getattr(controller.scene,'mapping',None)
    calibrator=(DirectionCalibrator(controller.scene.mapping_baseline,
                                   controller.config['grip_threshold'])
                if controller.has_gripper and mapping is not None else None)
    direction_gate=calibrator is not None and not mapping.verified
    calibration_pending=False
    calibration_stationary_since_ns=None
    calibration_last_new_sdk_ns=None
    if direction_gate:
        safe_emit('AR5_MAPPING_REQUIRED',{'reason':'operator directions unverified',
                  'instruction':'press C; three right-hand grip movements are sampled while arms hold'})
    def on_key(key):
        nonlocal last_v_callback_ns,last_x_callback_ns
        if key in (ord('R'),ord('r')):
            reset_requested.set()
        elif key in (ord('D'),ord('d')):
            collision_view_requested.set()
        elif key in (ord('C'),ord('c')):
            calibration_requested.set()
        elif key in (ord('X'),ord('x')):
            now_ns=time.monotonic_ns()
            if now_ns-last_x_callback_ns>=750_000_000:crosshair_requested.set()
            last_x_callback_ns=now_ns
        elif key in (ord('V'),ord('v')):
            now_ns=time.monotonic_ns()
            # The passive viewer supplies key codes without a release event.
            # Require a quiet interval so OS key repeats cannot toggle again.
            if now_ns-last_v_callback_ns>=750_000_000:
                camera_toggle_requested.set()
            last_v_callback_ns=now_ns
    deadline_ns=time.monotonic_ns()+int(controller.scene.control_dt*1e9)
    render_ns=int(controller.config['render_period_s']*1e9)
    last_render_ns=0
    last_text_ns=0
    last_status_ns=0
    last_pending_report_ns=0
    last_record_error_ns=0
    last_status_requests={'left':None,'right':None}
    overruns=0
    max_late_ns=0
    collision_debug=False
    camera_cycle_index=0
    reset_number=0
    first_raw_path=writer.path
    reset_notice=''
    reset_notice_until_ns=0
    viewer_threads_before=set(threading.enumerate())
    try:
        with mj_viewer.launch_passive(controller.scene.model,controller.scene.data,key_callback=on_key) as viewer, camera_session():
            with viewer.lock():
                viewer_setup(viewer)
            if camera_capture is not None:
                safe_emit('AR5_CAMERA_START',
                          {'camera_names':['cam_left_wrist','cam_right_wrist','cam_high'],
                           'preview_url':camera_capture.status()['preview_url'],
                           'record_toggle':'V','episode_folder':'logs/ar5_camera_episodes',
                           'resolution':[640,480],'nominal_fps':20,
                           'task_description':task_description})
            while viewer.is_running():
                requested_offset=(camera_capture.take_bottle_position_request()
                                  if camera_capture is not None else None)
                if requested_offset is not None:
                    reset_requested.set()
                if camera_toggle_requested.is_set():
                    camera_toggle_requested.clear()
                    if camera_capture is not None and not camera_capture.toggle_recording():
                        safe_emit('AR5_CAMERA_RECORD_UNAVAILABLE',camera_capture.status())
                if crosshair_requested.is_set():
                    crosshair_requested.clear();visuals.tcp_crosshair=not visuals.tcp_crosshair
                if collision_view_requested.is_set():
                    collision_view_requested.clear()
                    collision_debug=not collision_debug
                    visuals.collision_debug=collision_debug
                    with viewer.lock():
                        viewer.opt.geomgroup[0]=int(collision_debug)
                        viewer.opt.geomgroup[1]=int(not collision_debug)
                        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=int(collision_debug)
                        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=int(collision_debug)
                    safe_emit('AR5_COLLISION_VIEW',{'enabled':collision_debug,
                              'meaning':'collision proxies and actual contact points/normals; visualization only'})
                if reset_requested.is_set():
                    reset_requested.clear()
                    if camera_capture is not None and not camera_capture.reset_allowed():
                        reset_notice='请先停止录制'
                        reset_notice_until_ns=time.monotonic_ns()+3_000_000_000
                        safe_emit('AR5_RESET_REJECTED',{'reason':reset_notice})
                        if requested_offset is not None:
                            camera_capture.finish_bottle_position_request(False,reset_notice)
                        print('=== '+reset_notice+' ===',flush=True)
                    else:
                        try:
                            with viewer.lock():
                                if camera_capture is not None:
                                    next_number=reset_number+1
                                    writer=reset_capture_for_next_episode(
                                        controller,camera_capture,writer,root,
                                        first_raw_path,next_number,
                                        bottle_offset_cm=requested_offset[:2] if requested_offset is not None else None,
                                        plate_offset_cm=requested_offset[2:] if requested_offset is not None and len(requested_offset)==4 else None)
                                    reset_number=next_number
                                    camera_cycle_index=0
                                else:
                                    controller.reset(require_release=True)
                                    writer.write({'type':'reset','monotonic_ns':time.monotonic_ns()})
                            calibration_pending=False
                            calibration_stationary_since_ns=None
                            calibration_last_new_sdk_ns=None
                            last_status_requests={'left':None,'right':None}
                            if calibrator is not None:
                                if calibrator.active:
                                    calibrator.cancel()
                                direction_gate=not controller.scene.mapping.verified
                            reset_notice='已复位，松开握持后重新接管；可录下一条'
                            if requested_offset is not None:
                                camera_capture.finish_bottle_position_request(True,
                                    '已应用并复位；松开握持后重新接管')
                            reset_notice_until_ns=time.monotonic_ns()+3_000_000_000
                            safe_emit('AR5_RESET',{'modes':controller.modes(),
                                      'raw_log':str(writer.path),
                                      'instruction':'release both grips, then regrip from actual TCP'})
                            print('=== '+reset_notice+' ===',flush=True)
                        except (OSError,ValueError,RuntimeError) as exc:
                            reset_notice='复位未完成：'+str(exc)
                            if requested_offset is not None:
                                camera_capture.finish_bottle_position_request(False,reset_notice)
                            reset_notice_until_ns=time.monotonic_ns()+3_000_000_000
                            safe_emit('AR5_RESET_ERROR',{'reason':reset_notice})
                sample={'timestamp_ns':None,'left':{'grip':None,'trigger':None,'pose':None},
                        'right':{'grip':None,'trigger':None,'pose':None}}
                read_window=None
                sdk_error=None
                try:
                    sample,read_window=read_sdk(client,controller.config['grip_threshold'])
                except Exception as exc:
                    sdk_error=type(exc).__name__+': '+str(exc)
                now_ns=time.monotonic_ns()
                if calibration_requested.is_set():
                    calibration_requested.clear()
                    if calibrator is None:
                        safe_emit('AR5_CALIBRATION_REJECTED',{'reason':'no pick-scene mapping'})
                    elif calibrator.active or calibration_pending:
                        calibrator.cancel()
                        calibration_pending=False
                        calibration_stationary_since_ns=None
                        calibration_last_new_sdk_ns=None
                        direction_gate=not controller.scene.mapping.verified
                    elif (sdk_error is None and controller.fault is None and
                          all(isinstance(sample[side]['grip'],(int,float)) and
                              sample[side]['grip']<=controller.config['grip_threshold']
                              for side in ('left','right'))):
                        calibration_pending=True
                        calibration_stationary_since_ns=None
                        calibration_last_new_sdk_ns=None
                        direction_gate=True
                        safe_emit('AR5_CALIBRATION_STABILIZING',
                                  {'arm_speed_limit_rad_s':0.02,'stationary_time_s':0.5,
                                   'instruction':'keep both grips released until sampling starts'})
                    else:
                        safe_emit('AR5_CALIBRATION_REJECTED',
                                  {'reason':'release both grips and clear faults before C'})
                if calibrator is not None and calibrator.active:
                    headset=None
                    if sdk_error is None:
                        try:
                            headset=client.get_pose_by_name('headset')
                        except Exception as exc:
                            calibrator.reason='Headset pose unavailable: '+type(exc).__name__
                    calibrator.feed(sample,headset,now_ns)
                if calibrator is not None:
                    for event in calibrator.take_events():
                        event['monotonic_ns']=now_ns
                        writer.write(event)
                        safe_emit('AR5_CALIBRATION_EVENT',event)
                    if calibrator.active and calibrator.result is not None and all(
                            isinstance(sample[side]['grip'],(int,float)) and
                            sample[side]['grip']<=controller.config['grip_threshold']
                            for side in ('left','right')):
                        try:
                            calibrated,record=save_calibration(root,
                                controller.scene.mapping_baseline,calibrator.result)
                            controller.scene.mapping=calibrated
                            writer.write({'type':'mapping_calibration','monotonic_ns':now_ns,
                                          'mapping':calibrated.snapshot(),
                                          'calibration':calibrator.result,
                                          'durable_record':str(record)})
                            writer.set_mapping(calibrated)
                            calibrator.active=False
                            direction_gate=False
                            safe_emit('AR5_MAPPING_APPLIED',{'path':str(record),
                                      'mapping':calibrated.snapshot(),
                                      'instruction':'release both grips, then regrip from actual TCP'})
                        except (OSError,ValueError,TypeError) as exc:
                            calibrator.reason='Calibration save failed: '+str(exc)
                            direction_gate=True
                            safe_emit('AR5_CALIBRATION_SAVE_ERROR',
                                      {'reason':type(exc).__name__+': '+str(exc)})
                held_by_mapping=(direction_gate or calibration_pending or
                                 (calibrator is not None and calibrator.active))
                control_sample=neutral_calibration_sample(sample) if held_by_mapping else sample
                with viewer.lock():
                    sim_time_before_s=float(controller.scene.data.time)
                    info=controller.cycle(control_sample,now_ns,pico_live=True)
                    if camera_capture is not None:
                        camera_cycle_index+=1
                        scene=controller.scene
                        def camera_state():
                            return {'actual_tcp_world':{
                                        side:scene.flange(side) for side in ('left','right')},
                                    'bottle_pose_qpos':scene.data.qpos[
                                        scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
                                    'gripper_actual_rad':{
                                        side:scene.gripper_actual(side) for side in ('left','right')},
                                    'gripper_velocity_rad_s':{
                                        side:scene.gripper_velocity(side) for side in ('left','right')}}
                        def camera_action():
                            return {'raw_sdk_sample':sample,
                                    'control_sample':control_sample if held_by_mapping else None,
                                    'operator_mapping':(scene.mapping.snapshot()
                                                        if scene.mapping is not None else None),
                                    'accepted_arm_goal_q_rad':{
                                        side:(controller.arm[side].goal_q.tolist()
                                              if controller.arm[side].goal_q is not None else None)
                                        for side in ('left','right')},
                                    'gripper_operator_target_rad':controller.gripper_goal.copy()}
                        snapshot_start_ns=time.monotonic_ns()
                        try:
                            info['camera_snapshot_queued']=camera_capture.offer(
                                scene.data,state=camera_state,action=camera_action,
                                cycle_index=camera_cycle_index,
                                control_started_ns=now_ns,
                                sim_time_before_s=sim_time_before_s,
                                fault_active=controller.fault is not None)
                        except Exception as exc:
                            info['camera_snapshot_error']=type(exc).__name__+': '+str(exc)
                        info['camera_snapshot_ms']=(time.monotonic_ns()-snapshot_start_ns)*1e-6
                if calibration_pending:
                    if info['new_sdk_sample'] and info['sdk_timestamp_status']=='fresh':
                        calibration_last_new_sdk_ns=now_ns
                    if controller.fault is not None:
                        calibration_pending=False
                        calibration_stationary_since_ns=None
                        calibration_last_new_sdk_ns=None
                        direction_gate=not controller.scene.mapping.verified
                        safe_emit('AR5_CALIBRATION_REJECTED',
                                  {'reason':'arm fault during settling; R reset required'})
                if calibration_pending:
                    released=all(isinstance(sample[side]['grip'],(int,float)) and
                                 sample[side]['grip']<=controller.config['grip_threshold']
                                 for side in ('left','right'))
                    recent_sdk=(calibration_last_new_sdk_ns is not None and
                                info['sdk_timestamp_status']=='fresh' and
                                now_ns-calibration_last_new_sdk_ns<=int(
                                    controller.config['sdk_stall_limit_s']*1e9))
                    stationary=(controller.fault is None and released and recent_sdk and
                                info['max_actual_joint_speed_rad_s']<=0.02)
                    if stationary:
                        if calibration_stationary_since_ns is None:
                            calibration_stationary_since_ns=now_ns
                        elif now_ns-calibration_stationary_since_ns>=500_000_000:
                            calibrator.start()
                            calibration_pending=False
                            calibration_stationary_since_ns=None
                            calibration_last_new_sdk_ns=None
                            safe_emit('AR5_CALIBRATION_READY',
                                      {'instruction':'right grip: move forward 4-20 cm'})
                    else:
                        calibration_stationary_since_ns=None
                info['input_gated']=('direction_calibration' if calibrator is not None and
                                     calibrator.active else 'calibration_stabilizing' if calibration_pending
                                     else 'direction_unverified' if direction_gate
                                     else None)
                info['mapping_verified']=bool(getattr(controller.scene.mapping,'verified',False)) if mapping is not None else None
                control_ms=(time.monotonic_ns()-now_ns)*1e-6
                info['control_cycle_ms']=control_ms
                try:
                    writer.write(cycle_record(controller,sample,now_ns,read_window,info,sdk_error,
                               control_sample=control_sample if held_by_mapping else None))
                except Exception as exc:
                    if now_ns-last_record_error_ns>=1_000_000_000:
                        safe_emit('AR5_RECORD_DIAGNOSTIC_ERROR',
                                  {'reason':type(exc).__name__+': '+str(exc)})
                        last_record_error_ns=now_ns
                info['recording_active']=writer.file is not None
                info['recording_bytes']=writer.session_written
                info['recording_stop_reason']=writer.stop_reason
                if info['actual_contact']:
                    safe_emit('AR5_CONTACT_EVENT',controller.fault_snapshot)
                elif info.get('fault_event'):
                    safe_emit('AR5_FAULT_EVENT',controller.fault_snapshot)
                if info.get('contact_pending') and now_ns-last_pending_report_ns>=1_000_000_000:
                    safe_emit('AR5_CONTACT_PENDING',info['contact_pending'])
                    last_pending_report_ns=now_ns
                if now_ns-last_render_ns>=render_ns:
                    try:
                        with viewer.lock():
                            metrics=visuals.update(viewer,controller)
                        if now_ns-last_text_ns>=200_000_000:
                            info['collision_diagnostic_view']=collision_debug
                            boxes=viewer_texts(controller,info,metrics,
                                               {side:sample[side]['grip'] for side in ('left','right')},
                                               control_ms)
                            top=list(boxes[0])
                            top[2]=mapping_banner(controller,calibrator,direction_gate,
                                                  calibration_pending)+'\n'+top[2]
                            if reset_notice and now_ns<reset_notice_until_ns:
                                top[2]=reset_notice+'\n'+top[2]
                            if camera_capture is not None:
                                camera_state_view=camera_capture.status()
                                top[2]+=('\n'+camera_status_text(camera_state_view)+
                                         '\nRGB cam_left_wrist / cam_right_wrist / cam_high; '
                                         'V start/stop episode; R reset for next after stop; '+
                                         str(camera_state_view['preview_url']))
                            if shadow_bridge is not None:
                                top[2]+='\nSHADOW inference: execution disabled; model actions only logged'
                            boxes[0]=tuple(top)
                            viewer.set_texts(boxes)
                            last_text_ns=now_ns
                    except Exception as exc:
                        if now_ns-last_text_ns>=1_000_000_000:
                            safe_emit('AR5_VISUAL_ERROR',{'reason':type(exc).__name__+': '+str(exc)})
                            last_text_ns=now_ns
                    viewer.sync()
                    last_render_ns=now_ns
                if now_ns-last_status_ns>=1_000_000_000:
                    state={'modes':info['modes'],'reason':info['reason'],
                           'mapping_verified':info['mapping_verified'],
                           'input_gated':info['input_gated'],
                           'calibration_status':(calibrator.display_lines() if calibrator is not None and
                                                 calibrator.active else None),
                           'limits':info['limits'],'grips':{side:sample[side]['grip']
                           for side in ('left','right')},
                           'triggers':{side:sample[side]['trigger'] for side in ('left','right')},
                           'grasp_assist':info.get('grasp_assist'),
                           'fault_kind':getattr(controller,'fault_kind',None),
                           'contact_pending':info.get('contact_pending'),
                           'actuation_brake_candidate':info.get('actuation_brake_candidate'),
                           'actuation_brake_candidate_safe':info.get('actuation_brake_candidate_safe'),
                           'predicted_candidate_count':info.get('predicted_candidate_count'),
                           'emergency_gripper_excess_over_normal_step_rad':
                               info.get('emergency_gripper_excess_over_normal_step_rad'),
                           'sdk_timestamp_status':info['sdk_timestamp_status'],
                           'sdk_read':read_window,'sdk_error':sdk_error,
                           'ctrl_delta_rad':info['ctrl_delta_rad'],
                           'actual_joint_speed_rad_s':info['max_actual_joint_speed_rad_s'],
                           'tracking_error_rad':info['max_joint_tracking_error_rad'],
                           'gravity_compensation_max_rad':info.get('gravity_compensation_max_rad'),
                           'recording_active':info['recording_active'],
                           'recording_bytes':info['recording_bytes'],
                           'recording_stop_reason':info['recording_stop_reason'],
                           'control_cycle_ms':control_ms,
                           'overruns_last_second':overruns,
                           'max_late_ms_last_second':max_late_ns*1e-6}
                    if controller.has_gripper:
                        try:
                            state['gripper_takeover']={
                                side:controller.gripper_takeover_info(side)
                                for side in ('left','right')}
                        except Exception as exc:
                            state['gripper_takeover_error']=type(exc).__name__+': '+str(exc)
                    if camera_capture is not None:
                        state['camera_capture']=camera_capture.status()
                    if shadow_bridge is not None:
                        state['shadow_inference']=shadow_bridge.status()
                    if diagnostic:
                        try:
                            details={}
                            for side in ('left','right'):
                                arm=controller.arm[side]
                                request=arm.raw_requested_pose
                                prior=last_status_requests[side]
                                details[side]={
                                    'request_change_since_last_status_m_rad':
                                        pose_error(prior,request) if prior is not None and request is not None else None,
                                    'raw_request_vs_feasible_m_rad':
                                        pose_error(request,arm.constrained_pose) if request is not None and arm.constrained_pose is not None else None,
                                    'feasible_vs_actual_m_rad':
                                        pose_error(arm.constrained_pose,controller.scene.flange(side)) if arm.constrained_pose is not None else None,
                                    'request_ik':arm.request_ik_info,
                                    'accepted_ik':arm.ik_info,'limit':arm.limit_reason,
                                    'limit_components':arm.component_limits,
                                    'clutch_modes':{'position_incremental':arm.position_incremental_clutch,
                                                    'orientation_incremental':arm.rotation_incremental_clutch},
                                    'accepted_goal_q_rad':arm.goal_q.tolist() if arm.goal_q is not None else None}
                                last_status_requests[side]=request.copy() if request is not None else None
                            state['diagnostic']=details
                        except Exception as exc:
                            state['diagnostic_error']=type(exc).__name__+': '+str(exc)
                    safe_emit('AR5_STATE',state)
                    overruns=0
                    max_late_ns=0
                    last_status_ns=now_ns
                complete_ns=time.monotonic_ns()
                if complete_ns>deadline_ns:
                    late=complete_ns-deadline_ns
                    overruns+=1
                    max_late_ns=max(max_late_ns,late)
                    # Re-anchor rather than consuming stale inputs in a burst.
                    deadline_ns=complete_ns+int(controller.scene.control_dt*1e9)
                else:
                    time.sleep((deadline_ns-complete_ns)*1e-9)
                    deadline_ns+=int(controller.scene.control_dt*1e9)
    finally:
        writer.close()
        client.close()
        wait_viewer_threads(viewer_threads_before)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument('--left-hardware', type=Path, nargs='?', metavar='SITE_PROFILE',
                        const=Path(__file__).resolve().parents[2] / 'configs/ar5_left_bottle_site.json',
                        help='operator-enabled real left AR5 and wrist, formal B PICO only')
    hardware.add_argument('--right-hardware', type=Path, nargs='?', metavar='SITE_PROFILE',
                          const=Path(__file__).resolve().parents[2] / 'configs/ar5_right_bottle_site.json',
                          help='follow the right PICO controller on the calibrated right AR5')
    parser.add_argument('--no-translation-speed-cap', action='store_true',
                        help='follow mapped hand translation with the smooth hardware follower')
    parser.add_argument('--mode',choices=['teleop','preview','replay','target-replay',
                                          'policy-target-replay'],default='teleop')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--mapping-config',type=Path,
                        help='independent operator mapping profile; default configs/ar5_mapping.json')
    parser.add_argument('--active-mapping',type=Path,
                        help='last validated direction mapping; default ignored logs/ar5_operator/active_mapping.json')
    parser.add_argument('--record-path',type=Path)
    parser.add_argument('--task-description',default=DEFAULT_TASK_DESCRIPTION,
                        help='episode metadata; does not affect control')
    parser.add_argument('--replay-input',type=Path)
    parser.add_argument('--replay-report',type=Path)
    parser.add_argument('--target-replay-episode',type=Path,
                        help='camera episode whose observation cycles define the replay span')
    parser.add_argument('--target-replay-rate',type=int,choices=[100,20],default=100,
                        help='pre-compensation goal updates per second; physics/control stay 100/500 Hz')
    parser.add_argument('--replay-max-cycles',type=int,default=60_000,
                        help='hard upper bound for headless replay (default: 60000)')
    parser.add_argument('--replay-max-input-seconds',type=float,default=600.0,
                        help='hard input-time bound for headless replay (default: 600 s)')
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--no-tcp-crosshair',action='store_true',
                        help='start with viewer-only left TCP crosshair hidden; X toggles it')
    parser.add_argument('--shadow-inference',action='store_true',
                        help='B scene: request model actions in a separate worker; never execute them')
    parser.add_argument('--shadow-requests',type=int,default=20,
                        help='bounded measured model requests after one disabled warmup (default 20)')
    parser.add_argument('--preview-seconds',type=float,
                        help='optional bounded GUI preview for development checks')
    parser.add_argument('--arm-only',action='store_true',help='hardware: follow the arm with wrist CAN disabled; simulation: use the AR5-only scene')
    args=parser.parse_args()
    if args.no_translation_speed_cap and args.left_hardware is None:
        parser.error('--no-translation-speed-cap requires --left-hardware；右臂速度使用右工位设置')
    if args.replay_max_cycles<=0 or args.replay_max_input_seconds<=0:
        parser.error('replay limits must be positive')
    if args.preview_seconds is not None and (not 0<args.preview_seconds<=60):
        parser.error('--preview-seconds must be in (0, 60]')
    if not 1<=args.shadow_requests<=100:
        parser.error('--shadow-requests must be in [1,100]')
    if args.shadow_inference and (args.mode!='teleop' or args.arm_only):
        parser.error('--shadow-inference requires the B teleop mode with grippers')
    if args.mode in ('target-replay','policy-target-replay'):
        if args.arm_only or not all((args.scene,args.config,args.replay_input,
                                      args.target_replay_episode,args.replay_report)):
            parser.error('target replay requires --scene, --config, --replay-input, '
                         '--target-replay-episode and --replay-report; --arm-only is invalid')
    root=args.root.resolve()
    if args.left_hardware is not None or args.right_hardware is not None:
        side = "right" if args.right_hardware is not None else "left"
        if (args.mode != 'teleop' or args.shadow_inference or args.replay_input
                or args.target_replay_episode or args.preview_seconds or args.record_path):
            parser.error(f'--{side}-hardware only supports live {side} PICO teleop')
        from ar5_operator.left_live import run_left_hardware
        from ar5_operator.left_live_site import resolve_site_profile
        path = (args.right_hardware if side == "right" else args.left_hardware).resolve()
        # Load exactly the calibrated B assets used by the accepted left preview.
        from preview_ar5_left import ROOT, load_scene
        if root != ROOT:
            parser.error(f'--{side}-hardware requires the local formal B repository')
        for option, expected in ((args.config, 'configs/ar5_pick_camera_b.json'),
                (args.scene, 'third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b/scene.xml'),
                (args.mapping_config, 'configs/ar5_mapping_camera_b.json'),
                (args.active_mapping, 'logs/ar5_operator/active_mapping_camera_b.json')):
            if option is not None and option.resolve() != (root / expected).resolve():
                parser.error(f'--{side}-hardware requires formal B scene, config and active mapping')
        try:
            if side == "right":
                from ar5_operator.right_hardware import load_right_profile
                site = load_right_profile(path, root)
            else:
                site = resolve_site_profile(path)
                if site.get("pico_direction_check", {}).get("hand") == "right":
                    parser.error("右手柄标定文件不能用于左臂入口")
        except (OSError, TypeError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        controller = DualOperator(load_scene())
        wrist_options = {"arm_only": True} if args.arm_only else {}
        if side == "right":
            from ar5_operator.right_hardware import right_arm_lock
            from ar5_operator.left_live import run_hardware
            with right_arm_lock():
                run_hardware(controller, root, site, path, hand_translation=True, side="right", **wrist_options)
        elif args.no_translation_speed_cap or site.get("translation_mode") == "hand":
            run_left_hardware(controller, root, site, path, hand_translation=True, **wrist_options)
        else:
            run_left_hardware(controller, root, site, path, **wrist_options)
        return
    config=json.loads((args.config or root/'configs'/('ar5_operator.json' if args.arm_only else 'ar5_pick.json')).read_text())
    scene_path=args.scene or root/'third_party/rokae_ar5_v2/derived'/(
        'operator_scene_shoulder' if args.arm_only else 'operator_pick_omni')/'scene.xml'
    if args.shadow_inference:
        if scene_path.parent.name!='operator_pick_omni_camera_b' or not scene_path.is_file():
            parser.error('--shadow-inference requires an existing B camera scene XML')
    else:
        ensure_scene(root,scene_path)
    scene=V2Scene(root,config,scene_path) if args.arm_only else PickScene(root,config,scene_path)
    if not args.arm_only:
        baseline=load_baseline(args.mapping_config or root/'configs/ar5_mapping.json',scene)
        scene.mapping_baseline=baseline
        # Historical replay and preview never inherit a later live yaw.  A
        # replay's own metadata/calibration events override this baseline.
        scene.mapping=baseline
        if args.mode=='teleop':
            try:
                scene.mapping=load_active(baseline,args.active_mapping or
                                          root/'logs/ar5_operator/active_mapping.json')
            except (OSError,ValueError,KeyError,TypeError) as exc:
                # A stale calibration never silently changes the model or
                # permits unvalidated arm following.  Recheck directions in
                # this same GUI session with C.
                safe_emit('AR5_MAPPING_STALE',{'reason':type(exc).__name__+': '+str(exc),
                          'action':'baseline loaded; physical following gated until C calibration'})
    else:
        scene.mapping_baseline=None
        scene.mapping=None
    controller=DualOperator(scene)
    safe_emit('AR5_START',{'mode':args.mode,'model':'V2 5_08L + 5_08R from local archive',
              'scene_path':str(scene_path.resolve()),
              'scene_sha256':scene.metadata.get('scene_sha256'),
              'config_path':str((args.config or root/'configs'/('ar5_operator.json' if args.arm_only else 'ar5_pick.json')).resolve()),
              'camera_names':(scene.metadata['camera_rigs']['camera_order']
                              if scene.metadata.get('camera_rigs') else []),
              'temporary_layout':True,
              'scale_m_endpoint_per_m_hand':(scene.mapping.translation_gain if scene.mapping is not None
                                             else config['translation_scale']),
              'world_axes':'+X front, +Y left, +Z up',
              'mounts':scene.metadata.get('mounts',{'base_y_m':config.get('temporary_base_y_m'),
                                                    'base_z_m':config.get('temporary_base_z_m')}),
              'visual_legend':'cyan raw request; magenta accepted IK; yellow ctrl FK; white actual; RGB frame axes; side skeleton debug only',
              'rotation':('world relative; left multiplied; angle gain '
                          f'{scene.mapping.rotation_gain if scene.mapping is not None else 1.0}; '
                          'SDK quaternion xyzw'),
              'mapping':'fixed R_HEADSET_TO_WORLD plus explicit horizontal yaw; left/right controllers map to same-side arms',
              'mapping_profile':(scene.mapping.snapshot() if scene.mapping is not None else None),
              'mapping_calibration_entry':'C key while both grips released; robot holds during direction samples',
              'work_joint_speed_rad_s':config['working_joint_velocity_rad_s'],
              'work_joint_acceleration_rad_s2':config['working_joint_acceleration_rad_s2'],
              'workspace_radius_m':config['workspace_radius_m'],
              'workspace_rotation_rad':config['workspace_rotation_rad'],
              'workspace_forward_x_max_m':config['workspace_forward_x_max_m'],
              'simulation_action_policy':config.get('simulation_action_policy','legacy'),
              'vendor_joint_speed_rad_s':scene.velocity_vendor.tolist() if controller.vendor_sim else None,
              'workspace_reference':'vendor joint bounds only' if controller.vendor_sim else 'fixed initial-flange world pose; separate position/orientation limits',
              'control_dt_s':scene.control_dt,'physics_dt_s':scene.physics_dt,
              'physics_steps_per_cycle':scene.steps,
              'table_top_z_m':scene.metadata.get('table',{}).get('top_z_m',scene.metadata.get('table_top_z_m')),
              'end_effector_refs':scene.flange_names,
              'gripper':('grip controls takeover; trigger directly maps 0=open(-1rad), 1=close(0rad); release holds last target; no match or grasp gate' if controller.vendor_sim else
                         'grip controls arm takeover; after trigger position match, 0=open and 1=close; release keeps current gripper target; no automatic pickup'
                         if controller.has_gripper else 'none (preserved arm-only scene)'),
              'grasp_assist':'disabled; manual TCP and trigger control' if controller.has_gripper else None,
              'gripper_match_tolerance_rad':(controller.gripper_match_tolerance_rad()
                                             if controller.has_gripper else None),
              'gripper_sim_force_limit_nm':config.get('gripper_force_limit_nm'),
              'gripper_sim_body_hold_torque_nm':config.get('gripper_body_hold_torque_nm'),
              'gripper_model_basis':(scene.metadata.get('gripper_model_basis')
                                     if controller.has_gripper else None),
              'gripper_sim_kp_kv':[config.get('gripper_servo_kp'),config.get('gripper_servo_kv')],
              'arm_sim_kp_kv':[config.get('sim_servo_kp'),config.get('sim_servo_kv')],
              'arm_gravity_feedforward':config.get('sim_gravity_feedforward',False),
              'gripper_mount_rpy_rad':scene.metadata.get('gripper_mount_rpy_rad'),
              'gripper_local_reach_axis':'+Z, initial world +X' if controller.has_gripper else None,
              'tcp_in_gripper_base_m':scene.metadata.get('tcp_in_gripper_base_m'),
              'initial_arm_qpos_rad':config['initial_joint_positions_rad'],
              'finger_pad_friction':config.get('contact_pad_friction'),
              'contact_solver':scene.metadata.get('mujoco_contact_solver'),
              'bottle_start_xyz_m':config.get('bottle_start_xyz_m'),
              'plate_center_xyz_m':config.get('plate_center_xyz_m'),
              'marker_names':{side:[m['name'] for m in scene.metadata.get('markers',{}).get(side,[])]
                              for side in ('left','right')}})
    if args.mode=='preview':
        preview(controller,args.preview_seconds,not args.no_tcp_crosshair)
    elif args.mode=='replay':
        if args.replay_input is None:
            parser.error('--mode replay requires --replay-input')
        replay_input(controller,args.replay_input,args.replay_report,args.diagnostic,
                     max_cycles=args.replay_max_cycles,
                     max_input_seconds=args.replay_max_input_seconds)
    elif args.mode=='target-replay':
        replay_targets(controller,args.replay_input,args.target_replay_episode,
                       args.target_replay_rate,args.replay_report,
                       max_cycles=args.replay_max_cycles,
                       max_input_seconds=args.replay_max_input_seconds)
    elif args.mode=='policy-target-replay':
        replay_policy_goals(controller,args.replay_input,args.target_replay_episode,
                            args.target_replay_rate,args.replay_report,
                            max_cycles=args.replay_max_cycles,
                            max_input_seconds=args.replay_max_input_seconds)
    else:
        run(controller,root,args.record_path,args.diagnostic,args.task_description,
            args.shadow_requests if args.shadow_inference else None,not args.no_tcp_crosshair)


if __name__=='__main__':
    main()
