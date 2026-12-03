"""Synchronous B-scene model trial built on the existing AR5 controller.

One rendered observation produces one server request. MuJoCo is not stepped
while waiting for that request. A finite 16x16 raw result supplies up to the
configured number of initial 14+2 absolute-radian rows, each for exactly five
100 Hz control ticks.
Recorded-goal replay or current-scene reset/settling is separate from model time.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from threading import Condition
import json
import hashlib
import math
import signal
import statistics
import time

import numpy as np

from .camera_capture import CameraCapture
from .model_closed_loop import _BoundedEvents, _Pacer
from .policy_executor import PolicyAction, PolicyExecutor
from .target_replay import TaskEvidence, _bottom_clearance


CONTROL_DT_S = 0.01
CONTROL_DT_NS = 10_000_000
PHYSICS_STEPS = 5
ACTION_STEPS = 16
DEFAULT_EXECUTION_HORIZON = 4
TICKS_PER_ROW = 5
MAX_MODEL_SIM_S = 30.0
MAX_WALL_S = 180.0
INTERNAL_WALL_S = 150.0
RESULT_WAIT_S = 15.0


class _TrialStop(Exception):
    pass


def _validate_execution_horizon(value):
    if type(value) is not int or not 1 <= value <= ACTION_STEPS:
        raise ValueError('execution_horizon must be an integer in 1..16')
    return value


def model_request_budget(execution_horizon):
    """Bound requests for 30 s; one unused slot keeps the last result deliverable."""
    _validate_execution_horizon(execution_horizon)
    total_rows = round(MAX_MODEL_SIM_S / (TICKS_PER_ROW * CONTROL_DT_S))
    return (total_rows + execution_horizon - 1) // execution_horizon + 1


def _rows_for_remaining(execution_horizon, remaining_model_s):
    _validate_execution_horizon(execution_horizon)
    if not math.isfinite(remaining_model_s):
        raise ValueError('remaining_model_s must be finite')
    return min(execution_horizon, max(0, math.floor(
        (remaining_model_s + 1e-8) / (TICKS_PER_ROW * CONTROL_DT_S))))


class _RenderedFrame:
    """One latest immutable snapshot from CameraCapture's existing renderer."""

    def __init__(self):
        self.condition = Condition()
        self.latest = None

    def on_frame(self, shot, images):
        with self.condition:
            self.latest = (shot, images)
            self.condition.notify_all()

    def wait_exact(self, sim_time_s, deadline_ns, camera, interrupted):
        while True:
            if interrupted[0] is not None:
                raise _TrialStop(f'signal_{interrupted[0]}')
            now_ns = time.monotonic_ns()
            if now_ns >= deadline_ns:
                raise _TrialStop(f'render_timeout_at_sim_{sim_time_s:.3f}s')
            with self.condition:
                item = self.latest
                if item is not None:
                    shot = item[0]
                    if shot.generation != camera.generation:
                        item = None
                    elif abs(float(shot.sim_time_s) - sim_time_s) <= 1e-7:
                        return item
                    elif float(shot.sim_time_s) > sim_time_s + 1e-7:
                        raise _TrialStop('rendered_frame_ahead_of_current_physics')
                self.condition.wait(min(0.02, (deadline_ns - now_ns) * 1e-9))
            camera_error = camera.status().get('last_error')
            if camera_error and not str(camera_error).startswith('preview unavailable:'):
                raise _TrialStop('camera_render_error: ' + str(camera_error))


def _await_response(bridge, expected_index, deadline_ns, interrupted):
    """Wait on the existing serial inference child without stepping physics."""
    while True:
        if interrupted[0] is not None:
            raise _TrialStop(f'signal_{interrupted[0]}')
        if time.monotonic_ns() >= deadline_ns:
            raise _TrialStop(f'model_response_timeout_request_{expected_index}')
        item = bridge.poll_result()
        if item is not None:
            if item.get('request_index') != expected_index:
                raise _TrialStop('inference_result_sequence_mismatch')
            if item.get('status') in ('request_error', 'invalid_observation'):
                raise _TrialStop('model_request_failed: ' + str(item.get('error') or item['status']))
            return item
        child_rc = bridge.child_returncode
        if child_rc is not None:
            raise _TrialStop(f'inference_worker_exited_{child_rc}')
        time.sleep(0.002)


def _publish_snapshot(bridge, shot, images, expected_publications,
                      deadline_ns, interrupted):
    """Retry only an IPC send drop of this same frozen observation.

    The bridge uses IMMEDIATE/DONTWAIT, so its first send can race the worker's
    IPC bind. A dropped frame is removed from the one-slot mailbox. Since a
    synchronous trial does not advance physics while waiting, explicitly
    reoffer that exact snapshot until one publication is confirmed.
    """
    initial = bridge.status()
    if initial['ipc_published'] != expected_publications - 1:
        raise _TrialStop('unexpected_prior_observation_publication_count')
    drops_seen = initial['ipc_send_drops']
    if not bridge.offer_rendered(shot, images):
        raise _TrialStop('current_observation_not_queued')
    last_offer_ns = time.monotonic_ns()
    retry_needed = False
    while True:
        if interrupted[0] is not None:
            raise _TrialStop(f'signal_{interrupted[0]}')
        now_ns = time.monotonic_ns()
        if now_ns >= deadline_ns:
            raise _TrialStop('observation_ipc_publication_timeout')
        status = bridge.status()
        published = status['ipc_published']
        if published == expected_publications:
            return
        if published > expected_publications:
            raise _TrialStop('duplicate_observation_publication')
        if status['child_returncode'] is not None:
            raise _TrialStop(f'inference_worker_exited_{status["child_returncode"]}')
        if status['ipc_send_drops'] > drops_seen:
            drops_seen = status['ipc_send_drops']
            retry_needed = True
        if retry_needed and now_ns - last_offer_ns >= 50_000_000:
            if not bridge.offer_rendered(shot, images):
                raise _TrialStop('dropped_observation_retry_not_queued')
            last_offer_ns = now_ns
            retry_needed = False
        time.sleep(0.01)


def _finite_raw_actions(item):
    """Reject only malformed/nonfinite model output; preserve every raw value."""
    try:
        values = np.asarray(item.get('action_values_rad'), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise _TrialStop('model_action_nonnumeric_or_missing') from exc
    if values.shape != (16, 16):
        raise _TrialStop(f'model_action_wrong_shape_{values.shape}')
    if not np.isfinite(values).all():
        raise _TrialStop('model_action_nan_or_inf')
    return values


def _contact_brief(scene):
    return [{key: contact.get(key) for key in
             ('category', 'geoms', 'bodies', 'distance_m', 'normal_force_N',
              'tangent_force_norm_N', 'position_world_m', 'force_contact_frame_6d')
             if key in contact}
            for contact in sorted(scene.last_contacts, key=lambda c: not any(
                n.startswith('bottle_') for n in c['geoms']))[:24]]


def _reset_startup(controller, events, deadline_ns, interrupted,
                   bottle_offset_cm=(0.,0.),plate_offset_cm=(0.,0.)):
    """Hold the freshly loaded B defaults with the existing physical controller.

    No recording, SDK buttons, task trajectory or model action is used. Require
    0.5 s of low measured speed, after at least 1 s of physical settling, with
    a hard 3 s simulation bound. These checks describe startup rest only.
    """
    scene = controller.scene
    from .bottle_placement import BottlePlacement
    placement = getattr(scene,'bottle_placement',None) or BottlePlacement(scene)
    placement.commit(placement.validate(*bottle_offset_cm,*plate_offset_cm))
    controller.reset(require_release=False)
    def state():
        return {'full_qpos': scene.data.qpos.tolist(),
                'full_qvel': scene.data.qvel.tolist(),
                'full_ctrl': scene.data.ctrl.tolist(),
                'bottle_pose_xyz_wxyz': scene.data.qpos[
                    scene.bottle_qpos_id:scene.bottle_qpos_id+7].tolist(),
                'plate_pose_xyz_wxyz': scene.plate_pose().tolist()}
    initial = state()
    events.write({'type': 'phase', 'phase': 'reset_settling_start',
                  'execution_enabled': False, 'initial_state': initial,
                  'scene_sha256': scene.metadata['scene_sha256'],
                  'config_sha256': scene.metadata['config_sha256']})
    hold = PolicyExecutor(controller, enabled_sides=('left',), action_valid_s=.12,
                          enforce_operator_reference_bounds=False)
    hold.begin(time.monotonic_ns())
    hold.stop()
    pacer = _Pacer()
    bottle_dof = int(scene.model.joint('bottle_free').dofadr[0])
    stable_cycles = 0
    thresholds = {'max_arm_speed_rad_s': .01,
                  'max_bottle_linear_speed_m_s': .002,
                  'max_bottle_angular_speed_rad_s': .02,
                  'required_stable_cycles': 50,
                  'minimum_cycles': 100, 'maximum_cycles': 300}
    for cycle in range(1, thresholds['maximum_cycles']+1):
        if interrupted[0] is not None:
            raise _TrialStop(f'signal_{interrupted[0]}')
        if time.monotonic_ns() >= deadline_ns:
            raise _TrialStop('wall_deadline_during_reset_settling')
        before_s = float(scene.data.time)
        hold.tick(pacer.next())
        if abs(float(scene.data.time)-before_s-CONTROL_DT_S) > 1e-7:
            raise _TrialStop('reset_settling_did_not_advance_five_physics_steps')
        if controller.fault is not None:
            raise _TrialStop('reset_settling_physical_fault: '+str(controller.fault))
        if not (np.isfinite(scene.data.qpos).all() and np.isfinite(scene.data.qvel).all()):
            raise _TrialStop('reset_settling_nonfinite_physical_state')
        measured = {'arm_speed_rad_s': float(np.max(np.abs(scene.arm_qvel()))),
                    'bottle_linear_speed_m_s': float(np.linalg.norm(
                        scene.data.qvel[bottle_dof:bottle_dof+3])),
                    'bottle_angular_speed_rad_s': float(np.linalg.norm(
                        scene.data.qvel[bottle_dof+3:bottle_dof+6]))}
        quiet = all(measured[name] <= thresholds['max_'+name] for name in measured)
        stable_cycles = stable_cycles+1 if quiet else 0
        if cycle % 10 == 0:
            events.write({'type': 'startup_settling', 'cycle': cycle,
                          'sim_time_s': float(scene.data.time),
                          'stable_cycles': stable_cycles, **measured})
        if cycle >= thresholds['minimum_cycles'] and stable_cycles >= thresholds['required_stable_cycles']:
            result = {'kind': 'current_B_reset_and_settle_not_model_control',
                      'recorded_startup_used': False, 'cycles': cycle,
                      'bottle_placement':placement.snapshot(),
                      'plate_placement':placement.snapshot(plate=True),
                      'sim_time_after_s': float(scene.data.time),
                      'initial_state_before_reset_settling': initial,
                      'physical_state_after_settling': state(),
                      'settling_thresholds': thresholds,
                      'stable_cycles': stable_cycles, 'final_measured_speeds': measured}
            events.write({'type': 'phase', 'phase': 'reset_settling_complete',
                          'execution_enabled': False, **result})
            return result
    raise _TrialStop('reset_scene_not_settled_within_3s: '+str(measured))


def run_model_closed_loop_sync(controller, bridge, output_dir: Path, *,
                               raw_path: Path | None = None, episode_path: Path | None = None,
                               wall_started_ns: int | None = None,
                               max_model_sim_s: float = MAX_MODEL_SIM_S,
                               max_wall_s: float = MAX_WALL_S,
                               execution_horizon: int = DEFAULT_EXECUTION_HORIZON,
                               enabled_sides=('left',),inference_tcp_crosshair=False,
                               startup_mode: str = 'replay',
                               bottle_offset_cm=(0.,0.),plate_offset_cm=(0.,0.),
                               prepared_startup=None, shared_camera=None,
                               shared_render_latch=None, on_progress=None,
                               stop_event=None, run_context=None) -> dict:
    """Run one bounded synchronous remote-model trial in B MuJoCo only."""
    _validate_execution_horizon(execution_horizon)
    if startup_mode not in ('replay', 'reset'):
        raise ValueError('startup_mode must be replay or reset')
    if startup_mode == 'replay' and (raw_path is None or episode_path is None):
        raise ValueError('recorded startup requires raw_path and episode_path')
    if (not math.isfinite(max_model_sim_s) or
            not 0 < max_model_sim_s <= MAX_MODEL_SIM_S or
            not math.isfinite(max_wall_s) or not 20 < max_wall_s <= MAX_WALL_S):
        raise ValueError('trial bounds must be <=30 model sim seconds and <=180 wall seconds')
    scene = controller.scene
    if (not math.isclose(scene.control_dt, CONTROL_DT_S, abs_tol=1e-10) or
            not math.isclose(scene.physics_dt, .002, abs_tol=1e-10) or
            scene.steps != PHYSICS_STEPS):
        raise ValueError('B scene must use 100 Hz control and 500 Hz physics')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    events = _BoundedEvents(output_dir / 'events.jsonl')
    wall_started_ns = time.monotonic_ns() if wall_started_ns is None else wall_started_ns
    internal_deadline_ns = wall_started_ns + int(min(INTERNAL_WALL_S, max_wall_s - 25) * 1e9)
    if internal_deadline_ns <= time.monotonic_ns():
        raise TimeoutError('wall budget consumed before trial')
    interrupted = [None]
    previous_handlers = {}
    def _signal_stop(signum, _frame):
        interrupted[0] = signum
        if stop_event is not None:
            stop_event.set()
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, _signal_stop)

    camera = shared_camera
    owns_camera = shared_camera is None
    camera_started = bridge_started = False
    video_result = bridge_result = None
    startup = warmup = None
    model_start_sim_s = None
    initial_model_state = None
    first_observation = None
    policy = None
    stop_reason = None
    requests = 0
    submitted_rows = 0
    ticks = 0
    control_ms = []
    policy_reasons = Counter()
    task = TaskEvidence(scene)
    pacer = _Pacer()
    left_tcp_start = None
    right_q_start = None
    max_left_tcp_displacement_m = 0.0
    max_right_joint_displacement_rad = 0.0
    last_prediction_status = None
    render_latch = shared_render_latch or _RenderedFrame()
    from .crosshair import LeftCrosshair
    marker = LeftCrosshair(scene.model)
    marker_events = []
    def inference_images(shot, raw_images, request_index):
        if abs(float(scene.data.time)-float(shot.sim_time_s))>1e-7:
            raise _TrialStop('crosshair_projection_state_time_mismatch')
        prepared, detail = marker.inference_images(scene.data, raw_images,
                                                    enabled=inference_tcp_crosshair)
        detail.update(request_index=request_index,sim_time_s=float(shot.sim_time_s))
        marker_events.append(detail)
        events.write({'type':'inference_tcp_crosshair',**detail})
        return prepared

    try:
        if prepared_startup is not None:
            if startup_mode!='reset' or shared_camera is None or shared_render_latch is None:
                raise ValueError('prepared page state requires reset and the shared renderer')
            startup = prepared_startup
            preview_state = startup['physical_state_at_start_click']
            if (float(scene.data.time)!=preview_state['sim_time_s'] or
                    not np.array_equal(scene.data.qpos,preview_state['full_qpos']) or
                    not np.array_equal(scene.data.qvel,preview_state['full_qvel']) or
                    not np.array_equal(scene.data.ctrl,preview_state['full_ctrl']) or
                    not np.array_equal(scene.plate_pose(),preview_state['plate_pose_xyz_wxyz'])):
                raise ValueError('preview state changed before model takeover')
            events.write({'type':'phase','phase':'prepared_preview_takeover',
                          'execution_enabled':False,**startup})
        elif startup_mode == 'replay':
            from .model_closed_loop import _strict_preroll
            _preroll_executor, startup = _strict_preroll(
                controller, raw_path, episode_path, events, internal_deadline_ns)
        else:
            startup = _reset_startup(controller, events, internal_deadline_ns, interrupted,
                                     bottle_offset_cm,plate_offset_cm)
        camera_metadata = {'task_description': bridge.task_description,
                      'input_source': 'model_sync_B_no_PICO',
                      'scene_sha256': scene.metadata['scene_sha256'],
                      'config_sha256': scene.metadata['config_sha256'],
                      'camera_rigs': scene.metadata['camera_rigs'],
                      'startup_mode': startup_mode,
                      'startup_phase': startup['kind'],
                      'startup_cycles': startup['cycles'],
                      'run_context':run_context,
                      **({'bottle_placement':startup['bottle_placement'],
                          'plate_placement':startup['plate_placement']}
                         if startup_mode=='reset' else {}),
                      'action_semantics': (
                          f'first up to {execution_horizon} raw finite 14+2 absolute-radian '
                          'rows per request; existing PolicyExecutor computes final ctrl')}
        if owns_camera:
            camera = CameraCapture(
            scene.model, output_dir / 'video', metadata=camera_metadata,
            preview_port=8768, episode_max_s=max_wall_s,
            episode_max_bytes=128 * 1024 * 1024,
            session_max_bytes=128 * 1024 * 1024, max_episodes=1,
            on_frame=render_latch.on_frame)
        else:
            camera.configure_episode(output_dir/'video',camera_metadata)
        bridge.start()
        bridge_started = True
        if owns_camera:
            camera.start()
        camera_started = True
        if not camera.toggle_recording():
            raise _TrialStop('camera_record_start_rejected')
        record_deadline = min(internal_deadline_ns, time.monotonic_ns() + 2_000_000_000)
        while camera.status().get('recording_path') is None:
            if interrupted[0] is not None:
                raise _TrialStop(f'signal_{interrupted[0]}')
            if time.monotonic_ns() >= record_deadline:
                raise _TrialStop('camera_record_start_timeout')
            time.sleep(.01)
        sim_now = float(scene.data.time)
        offer_deadline = min(internal_deadline_ns,time.monotonic_ns()+3_000_000_000)
        while True:
            with camera.lock:
                camera.next_due_sim_s = None
            if camera.offer(scene.data, cycle_index=round(sim_now / scene.control_dt)):
                break
            if time.monotonic_ns()>=offer_deadline:
                raise _TrialStop('initial_observation_not_queued_for_render')
            time.sleep(.01)
        shot, images = render_latch.wait_exact(
            sim_now, min(internal_deadline_ns, time.monotonic_ns() + 10_000_000_000),
            camera, interrupted)
        raw_initial_images = images
        images = inference_images(shot, images, 0)
        from PIL import Image
        from io import BytesIO
        rgb_arrays={'video.'+name:np.asarray(Image.open(BytesIO(images[name])).convert('RGB'))
                    for name in ('cam_left_wrist','cam_right_wrist','cam_high')}
        qpos=np.frombuffer(shot.qpos_bytes,dtype=np.float64)
        first_observation={'sim_time_s':shot.sim_time_s,'cycle_index':shot.cycle_index,
            'state18_rad':[float(qpos[i]) for i in bridge.state_indices],
            'observation_shapes':{k:[1,*value.shape] for k,value in rgb_arrays.items()},
            'rgb_sha256':{k:hashlib.sha256(value.tobytes()).hexdigest() for k,value in rgb_arrays.items()}}
        first_observation['camera_jpeg_sha256']={'video.'+name:hashlib.sha256(value).hexdigest()
                                                for name,value in images.items()}
        events.write({'type':'first_observation',**first_observation})
        warmup_deadline = min(
            internal_deadline_ns, time.monotonic_ns() + int(RESULT_WAIT_S * 1e9))
        _publish_snapshot(bridge, shot, images, 1, warmup_deadline, interrupted)
        events.write({'type': 'phase', 'phase': 'warmup_wait_physics_paused',
                      'sim_time_s': sim_now, 'execution_enabled': False})
        item = _await_response(bridge, 0, warmup_deadline, interrupted)
        if item.get('warmup') is not True or item.get('execution_enabled') is not False:
            raise _TrialStop('warmup_response_not_execution_disabled')
        warmup = {'request_index': 0, 'status': item.get('status'),
                  'observation_sim_time_s': item.get('sim_time_s'),
                  'sim_time_after_s': float(scene.data.time),
                  'response_monotonic_ns': item.get('return_monotonic_ns')}
        if abs(float(scene.data.time) - sim_now) > 1e-9:
            raise _TrialStop('simulation_advanced_during_warmup')
        events.write({'type': 'phase', 'phase': 'warmup_complete', **warmup})
        bridge.activate_after_warmup()
        model_start_sim_s = float(scene.data.time)
        initial_model_state = {'full_qpos': scene.data.qpos.tolist(),
                               'full_qvel': scene.data.qvel.tolist(),
                               'full_ctrl': scene.data.ctrl.tolist(),
                               'plate_pose_xyz_wxyz': scene.plate_pose().tolist()}
        left_tcp_start = scene.flange('left')[:3, 3].copy()
        right_q_start = scene.arm_qpos()[7:].copy()
        events.write({'type': 'phase', 'phase': 'model_control_start',
                      'sim_time_s': model_start_sim_s,
                      'wall_monotonic_ns': time.monotonic_ns(),
                      'left_enabled': 'left' in enabled_sides, 'right_enabled': 'right' in enabled_sides,
                      'initial_state': initial_model_state,
                      'operator_reference_bounds_enforced': False,
                      'physical_limits_and_protection_enabled': True,
                      'action_valid_s': .12,
                      'execution_horizon': execution_horizon})

        # The warmup frame is still the current physical state. Send it once
        # more after activation to obtain the first executable prediction.
        images = raw_initial_images
        expected_request_index = 1
        while float(scene.data.time) - model_start_sim_s < max_model_sim_s - 1e-8:
            if interrupted[0] is not None:
                raise _TrialStop(f'signal_{interrupted[0]}')
            if time.monotonic_ns() >= internal_deadline_ns:
                raise _TrialStop('internal_wall_deadline_150s_reserving_cleanup')
            request_sim_time_s = float(scene.data.time)
            request_started_ns = time.monotonic_ns()
            request_deadline = min(
                internal_deadline_ns, request_started_ns + int(RESULT_WAIT_S * 1e9))
            prepared_images = inference_images(shot, images, expected_request_index)
            _publish_snapshot(bridge, shot, prepared_images, expected_request_index + 1,
                              request_deadline, interrupted)
            response = _await_response(
                bridge, expected_request_index, request_deadline, interrupted)
            if response.get('warmup') is not False or response.get('execution_enabled') is not True:
                raise _TrialStop('model_response_not_execution_enabled')
            if abs(float(scene.data.time) - request_sim_time_s) > 1e-9:
                raise _TrialStop('simulation_advanced_during_model_request')
            if abs(float(response.get('sim_time_s')) - request_sim_time_s) > 1e-7:
                raise _TrialStop('model_response_observation_time_mismatch')
            raw_actions = _finite_raw_actions(response)
            last_prediction_status = response.get('status')
            events.write({'type': 'prediction', 'request_index': expected_request_index,
                          'sim_time_s': request_sim_time_s,
                          'snapshot_monotonic_ns': response.get('snapshot_monotonic_ns'),
                          'request_started_monotonic_ns': request_started_ns,
                          'returned_monotonic_ns': response.get('return_monotonic_ns'),
                          'raw_status': last_prediction_status,
                          'raw_prediction_rad': raw_actions.tolist(),
                          'raw_output_shape': response.get('output_shapes'),
                          'work_range_diagnostic_only': response.get('violations')})
            requests += 1
            expected_request_index += 1
            if policy is None:
                policy = PolicyExecutor(controller, enabled_sides=enabled_sides,
                                        action_valid_s=.12,
                                        enforce_operator_reference_bounds=False)
            remaining_model_s = max_model_sim_s - (
                float(scene.data.time) - model_start_sim_s)
            rows_to_execute = _rows_for_remaining(
                execution_horizon, remaining_model_s)
            if rows_to_execute <= 0:
                raise _TrialStop('no_model_time_budget_for_next_action_row')
            # A network wait pauses simulation. Restart the host control
            # cadence once per returned block, then keep 10 ms spacing across
            # all ticks in the selected action rows.
            pacer.next_ns = time.monotonic_ns() + CONTROL_DT_NS
            for row_index in range(rows_to_execute):
                row = raw_actions[row_index]
                submit_ns = time.monotonic_ns()
                if policy.status['left'] not in ('takeover', 'following'):
                    policy.begin(submit_ns)
                action = PolicyAction(row[:14].copy(), row[14:16].copy())
                if not policy.submit(action, submit_ns):
                    raise _TrialStop('policy_submit_rejected: ' +
                                     str(policy.last_reject_reason))
                submitted_rows += 1
                events.write({'type': 'action_submit',
                              'request_index': expected_request_index - 1,
                              'action_step': row_index,
                              'sim_time_s': float(scene.data.time),
                              'wall_monotonic_ns': submit_ns,
                              'raw_and_submitted_goal_rad': row.tolist(),
                              'operator_reference_bounds_enforced': False})
                for tick_in_row in range(TICKS_PER_ROW):
                    if interrupted[0] is not None:
                        raise _TrialStop(f'signal_{interrupted[0]}')
                    if time.monotonic_ns() >= internal_deadline_ns:
                        raise _TrialStop('internal_wall_deadline_150s_reserving_cleanup')
                    tick_ns = pacer.next()
                    before_s = float(scene.data.time)
                    tick_started_ns = time.monotonic_ns()
                    info = policy.tick(tick_ns)
                    elapsed_ms = (time.monotonic_ns() - tick_started_ns) * 1e-6
                    control_ms.append(elapsed_ms)
                    ticks += 1
                    policy_reasons[info.get('reason', 'unknown')] += 1
                    if abs(float(scene.data.time) - before_s - CONTROL_DT_S) > 1e-7:
                        raise _TrialStop('control_tick_did_not_advance_five_physics_steps')
                    camera.offer(scene.data,
                                 cycle_index=round(float(scene.data.time) / scene.control_dt),
                                 control_started_ns=tick_ns,
                                 sim_time_before_s=before_s,
                                 fault_active=controller.fault is not None,
                                 state={'policy_status': policy.status.copy()},
                                 action={'request_index': expected_request_index - 1,
                                         'action_step': row_index,
                                         'submitted_target_rad': row.tolist()})
                    left_tcp = scene.flange('left')[:3, 3].copy()
                    max_left_tcp_displacement_m = max(
                        max_left_tcp_displacement_m,
                        float(np.linalg.norm(left_tcp - left_tcp_start)))
                    max_right_joint_displacement_rad = max(
                        max_right_joint_displacement_rad,
                        float(np.max(np.abs(scene.arm_qpos()[7:] - right_q_start))))
                    bottle_xy = scene.data.qpos[
                        scene.bottle_qpos_id:scene.bottle_qpos_id + 2].copy()
                    bottom = _bottom_clearance(scene, scene.data)
                    task.add(float(scene.data.time), bottle_xy, bottom,
                             scene.last_contacts, policy.finger_hold)
                    events.write({'type': 'control_cycle', 'phase': 'model_control',
                                  'request_index': expected_request_index - 1,
                                  'action_step': row_index,
                                  'tick_in_step': tick_in_row,
                                  'takeover_hold_cycle': bool(
                                      not controller.vendor_sim and requests == 1 and row_index == 0 and tick_in_row == 0),
                                  'sim_time_before_s': before_s,
                                  'sim_time_after_s': float(scene.data.time),
                                  'monotonic_ns': tick_ns,
                                  'policy_status': policy.status.copy(),
                                  'policy_reason': info.get('reason'),
                                  'policy_reject_reason': policy.last_reject_reason,
                                  'arm_goal_rad': [float(v) for s in ('left','right') for v in controller.arm[s].goal_q],
                                  'arm_qvel_rad_s': scene.arm_qvel().tolist(),
                                  'gripper_ctrl_rad': [scene.gripper_ctrl(s) for s in ('left','right')],
                                  'gripper_velocity_rad_s': [scene.gripper_velocity(s) for s in ('left','right')],
                                  'gripper_wide_rad': [float(scene.data.qpos[scene.gripper_wide_qpos_ids[s]]) for s in ('left','right')],
                                  'gripper_actuator_force_nm': [scene.gripper_actuator_force(s) for s in ('left','right')],
                                  'arm_qpos_rad': scene.arm_qpos().tolist(),
                                  'arm_ctrl_rad': scene.arm_ctrl().tolist(),
                                  'gripper_goal_rad': [float(policy.finger_hold[s])
                                                       for s in ('left', 'right')],
                                  'gripper_actual_rad': [float(scene.gripper_actual(s))
                                                         for s in ('left', 'right')],
                                  'left_tcp_xyz_m': left_tcp.tolist(),
                                  'left_tcp_rotation': scene.flange('left')[:3,:3].tolist(),
                                  'left_pad_bounds_in_tcp_m': marker.points(scene.data)['pad_bounds_in_tcp_m'],
                                  'bottle_in_left_tcp_m': (scene.flange('left')[:3,:3].T @
                                      (scene.data.qpos[scene.bottle_qpos_id:scene.bottle_qpos_id+3]-left_tcp)).tolist(),
                                  'right_tcp_xyz_m': scene.flange('right')[:3, 3].tolist(),
                                  'bottle_qpos': scene.data.qpos[
                                      scene.bottle_qpos_id:scene.bottle_qpos_id + 7].tolist(),
                                  'bottle_bottom_clearance_m': bottom,
                                  'contacts': _contact_brief(scene),
                                  'control_ms': elapsed_ms})
                    if controller.fault is not None:
                        raise _TrialStop('physical_fault: ' + str(controller.fault))
                    if policy.status['left'] in ('invalid', 'expired', 'fault'):
                        raise _TrialStop('policy_' + policy.status['left'] + ': ' +
                                         str(policy.last_reject_reason))
                if on_progress is not None:
                    on_progress({'prediction_requests':requests,'submitted_rows':submitted_rows,
                        'model_sim_s':float(scene.data.time)-model_start_sim_s})
            # At the end of the selected rows, the three-camera frame must
            # describe the exact new physical state. Do not request on a
            # stale previous frame if this frame was dropped by rendering.
            current_sim_s = float(scene.data.time)
            shot, images = render_latch.wait_exact(
                current_sim_s,
                min(internal_deadline_ns, time.monotonic_ns() + 3_000_000_000),
                camera, interrupted)
        stop_reason = 'maximum_30s_model_control_simulation_time'
    except _TrialStop as exc:
        stop_reason = str(exc)
    except Exception as exc:
        stop_reason = f'error_{type(exc).__name__}: {exc}'
    finally:
        if policy is not None and controller.fault is None:
            policy.stop()
        try:
            events.write({'type': 'phase', 'phase': 'model_control_stop',
                          'reason': stop_reason, 'sim_time_s': float(scene.data.time),
                          'wall_monotonic_ns': time.monotonic_ns()})
        except Exception:
            pass
        if camera_started:
            try:
                video_result = {'closed': bool(camera.close(timeout_s=15) if owns_camera
                                               else camera.stop_recording(timeout_s=15)),
                                'shared_renderer_kept_alive':not owns_camera,
                                **camera.status()}
            except Exception as exc:
                video_result = {'closed': False,
                                'error': f'{type(exc).__name__}: {exc}'}
        if bridge_started:
            try:
                bridge_result = bridge.close(timeout_s=8)
            except Exception as exc:
                bridge_result = {'error': f'{type(exc).__name__}: {exc}'}
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
        events.close()
    if video_result is not None and not video_result.get('closed'):
        stop_reason = str(stop_reason) + ';camera_shutdown_incomplete'
    result = {
        'kind': 'bounded_B_synchronous_model_closed_loop',
        'model_control_only_in_mujoco': True,
        'pico_input_used': False,
        'run_context':run_context,
        'scene_path': str(scene.scene_path),
        'scene_sha256': scene.metadata['scene_sha256'],
        'config_sha256': scene.metadata['config_sha256'],
        'startup_mode': startup_mode, 'startup': startup, 'warmup': warmup,
        'reset_offsets_cm':({'bottle':list(bottle_offset_cm),'plate':list(plate_offset_cm)}
                            if startup_mode=='reset' else None),
        'initial_model_state': initial_model_state,
        'first_observation':first_observation,
        'model_start_sim_time_s': model_start_sim_s,
        'model_end_sim_time_s': float(scene.data.time),
        'model_control_sim_duration_s': (
            float(scene.data.time) - model_start_sim_s
            if model_start_sim_s is not None else 0.0),
        'total_sim_duration_s': float(scene.data.time),
        'total_wall_duration_s': (time.monotonic_ns() - wall_started_ns) * 1e-9,
        'max_model_sim_s': max_model_sim_s, 'max_wall_s': max_wall_s,
        'execution_horizon': execution_horizon,
        'enabled_sides': list(enabled_sides),
        'inference_tcp_crosshair': {'enabled':bool(inference_tcp_crosshair),
            'camera':'cam_left_wrist','site':'left_grasp_tcp','requests':marker_events,
            'recording_rgb_modified':False,'seed_control':'not supported by existing server API'},
        'model_request_budget': bridge.requests,
        'stop_reason': stop_reason,
        'prediction_requests': requests,
        'submitted_rows': submitted_rows,
        'model_control_cycles': ticks,
        'last_prediction_status': last_prediction_status,
        'left_tcp_max_displacement_m': max_left_tcp_displacement_m,
        'right_arm_max_joint_displacement_rad': max_right_joint_displacement_rad,
        'task_evidence': task.result() if model_start_sim_s is not None else None,
        'control_cycle_ms': {
            'max': max(control_ms) if control_ms else None,
            'median': statistics.median(control_ms) if control_ms else None,
            'p95': float(np.percentile(control_ms, 95)) if control_ms else None},
        'policy_reasons': dict(policy_reasons),
        'scheduler_timing': {'late_control_ticks_ge_10ms': pacer.overruns,
                             'max_tick_start_late_ms': pacer.max_control_late_ms},
        'camera': video_result, 'inference': bridge_result,
        'video_finalized': bool(video_result and video_result.get('closed') and
                                video_result.get('last_episode_path')),
        'events_path': str(output_dir / 'events.jsonl'),
        'fixed_view_video': (
            str(Path(video_result['last_episode_path']) / 'cam_high.avi')
            if video_result and video_result.get('last_episode_path') else None),
    }
    (output_dir / 'summary.json').write_text(json.dumps(
        result, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8')
    return result
