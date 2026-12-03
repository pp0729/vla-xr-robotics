"""Explicit three-direction operator check; no robot command is produced here.

The first labelled move estimates only horizontal yaw.  The independent
right/up moves validate it.  A saved calibration is a user-direction check,
not a camera, tool, or physical robot calibration.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


STAGES = ('forward', 'right', 'up')
EXPECTED = {'forward': np.array([1.0, 0.0, 0.0]),
            'right': np.array([0.0, -1.0, 0.0]),
            'up': np.array([0.0, 0.0, 1.0])}
MIN_DISPLACEMENT_M = 0.04
MAX_DISPLACEMENT_M = 0.20
MAX_DIRECTION_ERROR_RAD = math.radians(25.0)
MAX_HEAD_ROTATION_RAD = math.radians(15.0)
MAX_STAGE_SECONDS = 30.0
MAX_STAGE_SAMPLES = 3000
SDK_STALL_SECONDS = 0.25


def _pose(raw, name):
    value = np.asarray(raw, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError(f'{name} pose must have seven finite values')
    q = value[3:]
    norm = float(np.linalg.norm(q))
    if not 0.99 <= norm <= 1.01:
        raise ValueError(f'{name} quaternion norm outside [0.99, 1.01]')
    return value


def _head_turn(first, last):
    a, b = _pose(first, 'headset')[3:], _pose(last, 'headset')[3:]
    cosine = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return 2.0 * math.acos(float(np.clip(cosine, -1.0, 1.0)))


class DirectionCalibrator:
    """Right-hand grip delimits each labelled motion; release ends a stage."""

    def __init__(self, baseline, grip_threshold):
        self.baseline = baseline
        self.grip_threshold = float(grip_threshold)
        self.active = False
        self.stage_index = 0
        self.capturing = False
        self.start_pose = None
        self.last_pose = None
        self.start_head = None
        self.last_head = None
        self.max_head_departure_rad = 0.0
        self.start_stamp = None
        self.last_pose_stamp = None
        self.last_stamp = None
        self.stamp_changed_ns = None
        self.started_ns = None
        self.samples = 0
        self.moves = []
        self.result = None
        self.reason = 'Press C with both grips released to calibrate directions.'
        self.events = []

    def start(self):
        self.__init__(self.baseline, self.grip_threshold)
        self.active = True
        self.reason = ('ARM HELD. Right grip: move hand FORWARD 4–20 cm, '
                       'release at the endpoint. Do not turn your head/body.')
        self.events.append({'type': 'calibration_started', 'stage': 'forward'})

    def cancel(self):
        self.active = False
        self.capturing = False
        self.result = None
        self.reason = 'Calibration cancelled; previous mapping unchanged.'
        self.events.append({'type': 'calibration_cancelled'})

    @property
    def stage(self):
        return STAGES[min(self.stage_index, len(STAGES) - 1)]

    def _reject(self, reason, restart_all=False):
        stage = self.stage
        text = 'RETAKE ' + ('forward/right/up: ' if restart_all else stage + ': ') + reason
        if not self.capturing and self.reason == text:
            return
        self.events.append({'type': 'calibration_rejected', 'stage': stage,
                            'reason': reason, 'retry_from': 'forward' if restart_all else stage})
        self.reason = text
        if restart_all:
            self.moves.clear()
            self.stage_index = 0
        self.capturing = False
        self.start_pose = self.last_pose = None
        self.start_head = self.last_head = None
        self.max_head_departure_rad = 0.0
        self.start_stamp = None
        self.last_pose_stamp = None
        self.samples = 0

    def _capture(self, hand, head, stamp, now_ns):
        self.capturing = True
        self.start_pose = hand.copy()
        self.last_pose = hand.copy()
        self.start_head = head.copy()
        self.last_head = head.copy()
        self.max_head_departure_rad = 0.0
        self.start_stamp = stamp
        self.last_pose_stamp = stamp
        self.started_ns = now_ns
        self.samples = 1
        self.reason = f'{self.stage.upper()}: move 4–20 cm and release right grip at the endpoint.'
        self.events.append({'type': 'calibration_capture_started', 'stage': self.stage,
                            'sdk_timestamp_ns': stamp,
                            'hand_pose_sdk_xyzw': hand.tolist(),
                            'head_pose_sdk_xyzw': head.tolist()})

    def _finish(self):
        if self.samples < 2 or self.start_pose is None or self.last_pose is None:
            self._reject('not enough fresh controller samples')
            return
        raw_delta = self.last_pose[:3] - self.start_pose[:3]
        distance = float(np.linalg.norm(raw_delta))
        head_turn = _head_turn(self.start_head, self.last_head)
        if distance < MIN_DISPLACEMENT_M or distance > MAX_DISPLACEMENT_M:
            self._reject(f'move {distance:.3f} m; required 0.04–0.20 m')
            return
        if self.max_head_departure_rad > MAX_HEAD_ROTATION_RAD:
            self._reject(f'head rotated {math.degrees(self.max_head_departure_rad):.1f}°; '
                         'keep heading steady')
            return
        fixed_delta = self.baseline.fixed @ raw_delta
        if self.stage == 'forward' and np.linalg.norm(fixed_delta[:2]) < 0.8 * distance:
            self._reject('forward move had too much vertical motion')
            return
        move = {'stage': self.stage,
                'sdk_timestamp_start_ns': self.start_stamp,
                'sdk_timestamp_end_ns': self.last_pose_stamp,
                'hand_start_sdk_xyzw': self.start_pose.tolist(),
                'hand_end_sdk_xyzw': self.last_pose.tolist(),
                'head_start_sdk_xyzw': self.start_head.tolist(),
                'head_end_sdk_xyzw': self.last_head.tolist(),
                'raw_sdk_delta_m': raw_delta.tolist(),
                'fixed_station_delta_m': fixed_delta.tolist(),
                'distance_m': distance,
                'head_rotation_rad': head_turn,
                'head_max_departure_rad': self.max_head_departure_rad,
                'fresh_samples': self.samples}
        self.moves.append(move)
        self.events.append({'type': 'calibration_stage_accepted', **move})
        self.stage_index += 1
        self.capturing = False
        self.start_pose = self.last_pose = None
        self.start_head = self.last_head = None
        self.max_head_departure_rad = 0.0
        self.start_stamp = None
        self.last_pose_stamp = None
        self.samples = 0
        if self.stage_index < len(STAGES):
            self.reason = (f'{STAGES[self.stage_index].upper()}: right grip, move 4–20 cm '
                           'in the labelled direction; release at endpoint.')
        else:
            self._validate()

    def _validate(self):
        front = np.asarray(self.moves[0]['fixed_station_delta_m'], dtype=float)
        yaw = -math.atan2(float(front[1]), float(front[0]))
        candidate = self.baseline.with_calibration(yaw, 'pending')
        errors = {}
        for move in self.moves:
            vector = candidate.station_from_sdk @ np.asarray(move['raw_sdk_delta_m'], dtype=float)
            target = EXPECTED[move['stage']]
            cosine = float(np.dot(vector, target) / np.linalg.norm(vector))
            angle = math.acos(float(np.clip(cosine, -1.0, 1.0)))
            move['corrected_station_delta_m'] = vector.tolist()
            move['direction_error_rad'] = angle
            errors[move['stage']] = angle
        # Right/up did not participate in fitting.  Their errors validate
        # both the yaw and the fixed horizontal/vertical axis conventions.
        bad = [name for name in STAGES if errors[name] > MAX_DIRECTION_ERROR_RAD]
        if bad:
            self._reject('independent ' + '/'.join(bad) + ' move disagrees with '
                         f'forward yaw; errors={{{", ".join(f"{k}: {math.degrees(v):.1f}°" for k,v in errors.items())}}}',
                         restart_all=True)
            return
        self.result = {'horizontal_correction_yaw_rad': yaw,
                       'validation_direction_error_rad': errors,
                       'moves': self.moves.copy(),
                       'note': ('Only a fixed horizontal correction was fitted. '
                                'Headset rotation during each gesture was checked; '
                                'this is not a physical tool or robot calibration.'),
                       'limits': {'move_m': [MIN_DISPLACEMENT_M, MAX_DISPLACEMENT_M],
                                  'direction_error_rad': MAX_DIRECTION_ERROR_RAD,
                                  'head_rotation_rad': MAX_HEAD_ROTATION_RAD}}
        self.reason = (f'VALIDATED yaw={math.degrees(yaw):+.1f}°; right/up errors '
                       f'{math.degrees(errors["right"]):.1f}°/'
                       f'{math.degrees(errors["up"]):.1f}°. Release both grips to save.')
        self.events.append({'type': 'calibration_validated', 'result': self.result})

    def feed(self, sample, head_pose, now_ns):
        """Consume one SDK poll. Only new shared stamps can update a stage."""
        if not self.active or self.result is not None:
            return
        if not isinstance(sample, dict):
            self._reject('SDK sample unavailable')
            return
        stamp = sample.get('timestamp_ns')
        if not isinstance(stamp, int) or stamp <= 0:
            self._reject('SDK timestamp missing')
            return
        if self.last_stamp is not None and stamp < self.last_stamp:
            self._reject('SDK timestamp regressed')
            return
        if stamp == self.last_stamp:
            if (self.capturing and self.stamp_changed_ns is not None and
                    now_ns - self.stamp_changed_ns > int(SDK_STALL_SECONDS * 1e9)):
                self._reject('SDK timestamp stalled')
            return
        self.last_stamp = stamp
        self.stamp_changed_ns = now_ns
        right = sample.get('right') or {}
        left = sample.get('left') or {}
        if not isinstance(left,dict) or not isinstance(right,dict):
            self._reject('controller sample structure invalid')
            return
        if (not isinstance(left.get('grip'),(int,float)) or
                not math.isfinite(left['grip']) or
                not 0 <= left['grip'] <= 1 or left['grip'] > self.grip_threshold):
            self._reject('left grip must remain released during right-hand calibration')
            return
        grip = right.get('grip')
        if not isinstance(grip,(int,float)) or not math.isfinite(grip) or not 0 <= grip <= 1:
            self._reject('right grip unavailable')
            return
        pressed = grip > self.grip_threshold
        if not pressed:
            if self.capturing:
                self._finish()
            return
        try:
            hand = _pose(right.get('pose'), 'right controller')
            head = _pose(head_pose, 'headset')
        except (ValueError, TypeError) as exc:
            self._reject(str(exc))
            return
        if not self.capturing:
            self._capture(hand, head, stamp, now_ns)
            return
        self.max_head_departure_rad=max(self.max_head_departure_rad,
                                        _head_turn(self.start_head,head))
        if self.max_head_departure_rad > MAX_HEAD_ROTATION_RAD:
            self._reject(f'head rotated {math.degrees(self.max_head_departure_rad):.1f}°; '
                         'keep heading steady')
            return
        self.last_pose = hand.copy()
        self.last_head = head.copy()
        self.last_pose_stamp = stamp
        self.samples += 1
        if (now_ns - self.started_ns > int(MAX_STAGE_SECONDS * 1e9) or
                self.samples > MAX_STAGE_SAMPLES):
            self._reject('stage timed out or exceeded sample cap')

    def take_events(self):
        events = self.events
        self.events = []
        return events

    def display_lines(self):
        if not self.active:
            return ['DIRECTION: ' + self.reason]
        label = self.stage.upper() if self.result is None else 'COMPLETE'
        lines = [f'CALIBRATION {label} (ARM HELD; right grip marks each move)', self.reason]
        if self.capturing and self.start_pose is not None:
            raw = self.last_pose[:3] - self.start_pose[:3]
            mapped = self.baseline.station_from_sdk @ raw
            lines.append(f'raw SDK Δxyz={raw.round(3).tolist()} m; mapped Δxyz='
                         f'{mapped.round(3).tolist()} m; samples={self.samples}')
        elif self.moves:
            move = self.moves[-1]
            lines.append(f'{move["stage"]}: raw {move["raw_sdk_delta_m"]}; '
                         f'mapped {move.get("corrected_station_delta_m",move["fixed_station_delta_m"])} m')
        return lines


def save_calibration(root, baseline, result):
    """Write a unique evidence file, then atomically replace only the active pointer."""
    folder = Path(root) / 'logs/ar5_operator'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    record_path = folder / f'mapping_calibration_{stamp}_{os.getpid()}.json'
    mapping = baseline.with_calibration(result['horizontal_correction_yaw_rad'], record_path)
    payload = {'schema': 1, 'saved_at': datetime.now().astimezone().isoformat(),
               'mapping': mapping.snapshot(), 'calibration': result}
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with record_path.open('x', encoding='utf-8') as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())
    active_path = folder / 'active_mapping.json'
    fd, temporary = tempfile.mkstemp(prefix='.active_mapping_', suffix='.tmp', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, active_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return mapping, record_path
