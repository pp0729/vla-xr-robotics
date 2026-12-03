#!/usr/bin/env python3
"""One bounded, headless synchronous B-scene model-control trial; no PICO or training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import time
from ar5_operator.task_text import DEFAULT_TASK_DESCRIPTION


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b/scene.xml'
CONFIG = ROOT / 'configs/ar5_pick_camera_b.json'
RAW = ROOT / 'logs/ar5_operator/ar5_pico_20261109_143834_293759.jsonl'
EPISODE = ROOT / 'logs/ar5_camera_episodes/ar5_rgb_20261109T063840_224079Z_293759_00'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='new, never-overwritten output directory under ignored logs')
    parser.add_argument('--web',action='store_true',help='interactive reset/preview/model-run page')
    parser.add_argument('--port',type=int,default=8770,help='local-only model page port (default 8770)')
    parser.add_argument('--session-max-seconds',type=int,default=600,
                        help='bounded web session runtime, 60..7200 seconds')
    parser.add_argument('--execution-horizon', type=int, default=4,
                        help='execute the first N of 16 predicted time steps (1..16; default: 4)')
    parser.add_argument('--startup-mode', choices=('replay', 'reset'), default='replay',
                        help='replay: recorded 371-cycle startup (default); reset: current B defaults and bounded settling, no recorded input')
    parser.add_argument('--bottle-offset-cm',type=float,nargs=2,default=(0.,0.),metavar=('X','Y'),
                        help='reset only: bottle world X/Y offset from B default, centimetres')
    parser.add_argument('--plate-offset-cm',type=float,nargs=2,default=(0.,0.),metavar=('X','Y'),
                        help='reset only: plate world X/Y offset from B default, centimetres')
    parser.add_argument('--enabled-arms',choices=('left','both'),default='left',
                        help='left: original checkpoint comparison, right held; both: consume both arm/finger outputs')
    parser.add_argument('--inference-tcp-crosshair',action='store_true',
                        help='EXPERIMENT: project actual left TCP into GR00T left RGB only; default OFF')
    args = parser.parse_args()
    if not 1 <= args.execution_horizon <= 16:
        parser.error('--execution-horizon must be 1..16')
    if not all(math.isfinite(v) for v in (*args.bottle_offset_cm,*args.plate_offset_cm)):
        parser.error('bottle/plate offsets must be finite centimetres')
    if args.startup_mode != 'reset' and any(v != 0 for v in (*args.bottle_offset_cm,*args.plate_offset_cm)):
        parser.error('bottle/plate offsets require --startup-mode reset')
    if args.web:
        if args.startup_mode!='reset' or args.execution_horizon!=16:
            parser.error('the B model page requires --startup-mode reset --execution-horizon 16')
        if not 1024<=args.port<=65535 or not 60<=args.session_max_seconds<=7200:
            parser.error('invalid web port or session bound')
        from ar5_operator.model_closed_loop_page import run_page
        return run_page(ROOT,CONFIG,SCENE,port=args.port,
                        session_max_s=args.session_max_seconds,enabled_arms=args.enabled_arms,
                        inference_tcp_crosshair=args.inference_tcp_crosshair)
    wall_started_ns = time.monotonic_ns()
    output = (args.output_dir or ROOT / 'logs/ar5_model_closed_loop' /
              ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))).resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    required_files = [SCENE, CONFIG]
    if args.startup_mode == 'replay':
        required_files += [RAW, EPISODE / 'metadata.json', EPISODE / 'frames.jsonl']
    for required in required_files:
        if not required.is_file():
            parser.error(f'required B-scene or recorded-startup file is missing: {required}')
    try:
        with socket.create_connection(('127.0.0.1', 15555), timeout=1.0):
            pass
    except OSError as exc:
        parser.error('existing local model tunnel 127.0.0.1:15555 is unavailable: '
                     f'{type(exc).__name__}: {exc}')

    from ar5_operator.controller import DualOperator
    from ar5_operator.model_closed_loop_sync import (
        model_request_budget, run_model_closed_loop_sync)
    from ar5_operator.pick_model import PickScene
    from ar5_operator.shadow_inference import ModelInferenceBridge

    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    scene = PickScene(ROOT, config, SCENE)
    controller = DualOperator(scene)
    bridge = ModelInferenceBridge(
        scene, ROOT, DEFAULT_TASK_DESCRIPTION,
        output / 'inference',
        max_requests=model_request_budget(args.execution_horizon),
        max_runtime_s=150)
    report = run_model_closed_loop_sync(
        controller, bridge, output,
        raw_path=RAW if args.startup_mode == 'replay' else None,
        episode_path=EPISODE if args.startup_mode == 'replay' else None,
        wall_started_ns=wall_started_ns, max_model_sim_s=30.0, max_wall_s=180.0,
        execution_horizon=args.execution_horizon, startup_mode=args.startup_mode,
        enabled_sides=('left','right') if args.enabled_arms=='both' else ('left',),
        inference_tcp_crosshair=args.inference_tcp_crosshair,
        bottle_offset_cm=args.bottle_offset_cm,plate_offset_cm=args.plate_offset_cm)
    print(json.dumps({
        'output_dir': str(output), 'stop_reason': report['stop_reason'],
        'execution_horizon': report['execution_horizon'],
        'startup_mode': report['startup_mode'],
        'model_control_sim_duration_s': report['model_control_sim_duration_s'],
        'submitted_rows': report['submitted_rows'],
        'prediction_requests': report['prediction_requests'],
        'task_complete': bool((report.get('task_evidence') or {}).get('complete')),
        'fixed_view_video': report['fixed_view_video'],
    }, ensure_ascii=False, allow_nan=False))
    return 0 if (report.get('task_evidence') or {}).get('complete') else 2


if __name__ == '__main__':
    raise SystemExit(main())
