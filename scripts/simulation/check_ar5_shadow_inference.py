#!/usr/bin/env python3
"""Bounded, headless B-scene shadow inference with policy execution disabled.

Run from the XRoboToolkit repository with run_ar5_test_bounded.sh.  The main
thread owns 100 Hz control and 500 Hz MuJoCo stepping. CameraCapture owns one
offscreen renderer. ShadowInferenceBridge owns one request worker and receives
only immutable, rendered snapshots. No predicted action reaches submit().
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/simulation'))

from ar5_operator.camera_capture import CameraCapture
from ar5_operator.controller import DualOperator
from ar5_operator.pick_model import PickScene
from ar5_operator.policy_executor import PolicyExecutor
from ar5_operator.shadow_inference import ShadowInferenceBridge
from ar5_operator.task_text import DEFAULT_TASK_DESCRIPTION


TASK = DEFAULT_TASK_DESCRIPTION
MAX_REQUESTS = 20
MAX_SECONDS = 300.0
MAX_CYCLES = 30_000
DT_NS = 10_000_000


def _status(bridge):
    value = bridge.status()
    if not isinstance(value, dict):
        raise RuntimeError('shadow bridge status must be a dictionary')
    return value


def run(output_dir: Path, *, max_seconds: float = MAX_SECONDS) -> dict:
    if not math.isfinite(max_seconds) or not 1.0 <= max_seconds <= MAX_SECONDS:
        raise ValueError('max_seconds must be finite and within [1,300]')
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f'shadow output directory already exists: {output_dir}')
    config_path = ROOT / 'configs/ar5_pick_camera_b.json'
    scene_path = (ROOT / 'third_party/rokae_ar5_v2/derived'
                  / 'operator_pick_omni_camera_b/scene.xml')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    scene = PickScene(ROOT, config, scene_path)
    if (not math.isclose(scene.control_dt, .01, abs_tol=1e-10) or
            not math.isclose(scene.physics_dt, .002, abs_tol=1e-10) or
            scene.steps != 5):
        raise ValueError('B scene is not 100 Hz control / 500 Hz physics')
    controller = DualOperator(scene)
    controller.reset(require_release=False)
    executor = PolicyExecutor(controller, enabled_sides=('left',),
                              action_valid_s=.12)
    bridge = ShadowInferenceBridge(scene, ROOT, TASK, output_dir,
                                   max_requests=MAX_REQUESTS)
    capture = CameraCapture(scene.model, output_dir / 'camera',
                            metadata={'task_description': TASK,
                                      'input_source': 'shadow_b_scene_no_execution',
                                      'scene_sha256': scene.metadata['scene_sha256'],
                                      'config_sha256': scene.metadata['config_sha256'],
                                      'camera_rigs': scene.metadata['camera_rigs']},
                            preview_port=8766,
                            on_frame=bridge.offer_rendered)
    started_bridge = False
    started_capture = False
    control_cycles = 0
    control_overruns = 0
    maximum_control_ms = 0.0
    maximum_late_ms = 0.0
    first_error = None
    last_bridge_status = {}
    camera_closed = None
    bridge_closed = None
    epoch_ns = None
    next_due_ns = None
    max_cycles = min(MAX_CYCLES, math.ceil(max_seconds / scene.control_dt))
    try:
        started_bridge = True
        bridge.start()
        started_capture = True
        capture.start()
        epoch_ns = time.monotonic_ns()
        executor.begin(epoch_ns)
        next_due_ns = epoch_ns + DT_NS
        for cycle in range(1, max_cycles + 1):
            if time.monotonic_ns() - epoch_ns >= max_seconds * 1e9:
                break
            remaining_ns = next_due_ns - time.monotonic_ns()
            if remaining_ns > 0:
                time.sleep(remaining_ns * 1e-9)
            now_ns = time.monotonic_ns()
            maximum_late_ms = max(maximum_late_ms,
                                  max(0.0, (now_ns - next_due_ns) * 1e-6))
            before_s = float(scene.data.time)
            info = executor.tick(now_ns)  # No submit() or policy action is used.
            if controller.fault is not None:
                raise RuntimeError('B-scene physical fault: ' + str(controller.fault))
            if executor.action is not None or executor.status['right'] != 'hold_disabled':
                raise RuntimeError('shadow run unexpectedly enabled policy actions')
            if abs(float(scene.data.time) - before_s - scene.control_dt) > 1e-7:
                raise RuntimeError('one control cycle did not advance five physics steps')
            capture.offer(scene.data, cycle_index=cycle,
                          control_started_ns=now_ns,
                          sim_time_before_s=before_s,
                          fault_active=False)
            control_cycles += 1
            control_ms = (time.monotonic_ns() - now_ns) * 1e-6
            maximum_control_ms = max(maximum_control_ms, control_ms)
            if control_ms > scene.control_dt * 1000:
                control_overruns += 1
            if cycle % 10 == 0:
                camera_status = capture.status()
                if (camera_status.get('last_error') and not str(
                        camera_status['last_error']).startswith('preview unavailable:')):
                    raise RuntimeError('camera renderer: ' + camera_status['last_error'])
                last_bridge_status = _status(bridge)
                if last_bridge_status.get('last_error'):
                    raise RuntimeError('shadow bridge: ' + str(last_bridge_status['last_error']))
                if last_bridge_status.get('child_returncode') is not None:
                    break
                if int(last_bridge_status.get('completed_requests_total') or 0) >= MAX_REQUESTS + 1:
                    break
            # Never consume a backlog after a late cycle. The next cycle
            # still integrates exactly five physics steps.
            finished_ns = time.monotonic_ns()
            next_due_ns += DT_NS
            if finished_ns > next_due_ns:
                next_due_ns = finished_ns + DT_NS
    except Exception as exc:
        first_error = f'{type(exc).__name__}: {exc}'
    finally:
        # Stop the producer callback before the bridge to avoid offers into a
        # closed request worker. Both close methods own only their own threads.
        if started_capture:
            try:
                camera_closed = bool(capture.close())
            except Exception as exc:
                first_error = first_error or f'camera close: {type(exc).__name__}: {exc}'
                camera_closed = False
        if started_bridge:
            try:
                bridge_closed = bridge.close()
            except Exception as exc:
                first_error = first_error or f'bridge close: {type(exc).__name__}: {exc}'
        camera_status = capture.status()
        last_bridge_status = _status(bridge)
    summary = {'kind': 'bounded_b_scene_shadow_inference',
               'scene_path': str(scene_path), 'config_path': str(config_path),
               'scene_sha256': scene.metadata['scene_sha256'],
               'config_sha256': scene.metadata['config_sha256'],
               'policy_actions_submitted': 0,
               'policy_execution_enabled': False,
               'control_period_s': scene.control_dt,
               'physics_period_s': scene.physics_dt,
               'physics_steps_per_control': scene.steps,
               'control_cycles': control_cycles,
               'max_control_cycles': max_cycles,
               'control_overruns': control_overruns,
               'max_control_ms': maximum_control_ms,
               'max_scheduler_late_ms': maximum_late_ms,
               'camera': camera_status,
               'shadow': last_bridge_status,
               'camera_worker_closed': camera_closed,
               'bridge_close_result': bridge_closed,
               'error': first_error}
    completed = int(last_bridge_status.get('completed_requests_total') or 0)
    failures = int(last_bridge_status.get('failed_requests') or 0)
    summary['request_target_total'] = MAX_REQUESTS + 1
    summary['request_target_reached'] = completed >= MAX_REQUESTS + 1
    summary['outputs_all_valid'] = failures == 0
    worker_summary_path = output_dir / 'summary.json'
    if worker_summary_path.is_file():
        if worker_summary_path.stat().st_size > 1024 * 1024:
            first_error = first_error or 'shadow worker summary exceeds 1 MiB'
        else:
            try:
                summary['worker_summary'] = json.loads(
                    worker_summary_path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                first_error = first_error or f'worker summary: {type(exc).__name__}: {exc}'
    else:
        summary['worker_summary'] = None
    if first_error is None and not summary['request_target_reached']:
        first_error = f'only {completed} of {MAX_REQUESTS + 1} bounded requests completed'
    if first_error is None and failures:
        first_error = f'{failures} shadow requests failed or returned invalid actions'
    child_returncode = last_bridge_status.get('child_returncode')
    if first_error is None and child_returncode not in (None, 0):
        first_error = f'shadow worker exited with code {child_returncode}'
    summary['error'] = first_error
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'smoke_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8')
    if first_error or not camera_closed:
        raise RuntimeError(first_error or 'camera worker did not exit')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    result = run(args.output_dir, max_seconds=args.max_seconds)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
