#!/usr/bin/env python3
"""Decode one AR5 B sample and a bounded batch with the locked N1.5 loader.

This imports the real ``LeRobotSingleDataset`` from ``--gr00t-root``. It does
not import a model, construct the N1.5 Eagle processor, train, or load MuJoCo.
The AR5 DataConfig supplies the same modality keys and 16-step action horizon
that the N1.5 training interface will use. The batch has at most two samples
and uses zero worker processes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def _shape_dtype(value):
    if hasattr(value, 'shape'):
        return {'shape': list(value.shape), 'dtype': str(value.dtype)}
    if isinstance(value, (list, tuple)):
        if not value:
            return {'shape': [0], 'dtype': 'unknown'}
        first = _shape_dtype(value[0])
        if all(_shape_dtype(item) == first for item in value[1:]):
            return {'shape': [len(value), *first['shape']], 'dtype': first['dtype']}
        return {'shape': [len(value)], 'dtype': 'mixed sequence'}
    if isinstance(value, str):
        return {'shape': [], 'dtype': 'str'}
    return {'shape': [], 'dtype': type(value).__name__}


def _check_numeric(name, value, expected_shape):
    import numpy as np

    array = np.asarray(value)
    if list(array.shape) != expected_shape:
        raise ValueError(f'{name}: got shape {list(array.shape)}, expected {expected_shape}')
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f'{name}: nonnumeric or nonfinite values')
    return array


def _language_text(value):
    """Flatten the N1.5 raw loader's time-first language list."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        texts = []
        for item in value:
            texts.extend(_language_text(item))
        return texts
    raise ValueError(f'unexpected language type: {type(value).__name__}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--gr00t-root', type=Path, required=True)
    parser.add_argument('--video-backend',
                        choices=('torchcodec', 'decord', 'torchvision_av', 'opencv'),
                        default='decord')
    args = parser.parse_args()
    root = args.gr00t_root.resolve(strict=True)
    dataset_path = args.dataset.resolve(strict=True)
    if not (root / 'gr00t/data/dataset.py').is_file():
        parser.error('GR00T root does not contain gr00t/data/dataset.py')
    provenance_path = dataset_path / 'provenance.json'
    if not provenance_path.is_file():
        parser.error('dataset lacks AR5 B provenance.json')
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    if not str(provenance.get('schema', '')).startswith('ar5_b_n1p5_lerobot_v'):
        parser.error('not the AR5 B conversion contract')
    sys.path.insert(0, str(root))
    from ar5_b_data_config import AR5BDataConfig, AR5BGoalDataConfig
    from gr00t.data.dataset import LeRobotSingleDataset
    import gr00t.data.dataset as loader_module
    import numpy as np
    from torch.utils.data import DataLoader

    goal_dataset = provenance.get('schema') == 'ar5_b_n1p5_lerobot_v2_precomp_target'
    data_config = AR5BGoalDataConfig() if goal_dataset else AR5BDataConfig()
    keys = {
        'video': data_config.video_keys,
        'state': data_config.state_keys,
        'action': data_config.action_keys,
        'language': data_config.language_keys,
    }
    config = data_config.modality_config()
    horizon = len(data_config.action_indices)
    if horizon != 16 or data_config.observation_indices != [0]:
        raise ValueError('AR5 B requires one observation and a 16-step action horizon')
    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=config,
        embodiment_tag='new_embodiment',
        video_backend=args.video_backend,
    )
    length = len(dataset)
    if length != provenance['export_frames'] or length < 2:
        raise ValueError('GR00T loader length differs from conversion provenance')
    sample = dataset.get_step_data(0, 0)
    video_ranges = {}
    for key in keys['video']:
        rgb = _check_numeric(key, sample[key], [1, 480, 640, 3])
        if rgb.dtype != np.uint8:
            raise ValueError(f'{key}: decoded video is {rgb.dtype}, expected uint8')
        video_ranges[key] = [int(rgb.min()), int(rgb.max())]
    for modality, widths, steps in (
        ('state', (7, 7, 2, 2), 1),
        ('action', (7, 7, 1, 1), horizon),
    ):
        for key, width in zip(keys[modality], widths):
            _check_numeric(key, sample[key], [steps, width])
    language_key = keys['language'][0]
    texts = _language_text(sample[language_key])
    if len(texts) != 1 or not texts[0].strip():
        raise ValueError('missing decoded task description')

    batch_size = min(2, length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    for key in keys['video']:
        _check_numeric('batch.' + key, batch[key], [batch_size, 1, 480, 640, 3])
    for modality, widths, steps in (
        ('state', (7, 7, 2, 2), 1),
        ('action', (7, 7, 1, 1), horizon),
    ):
        for key, width in zip(keys[modality], widths):
            _check_numeric('batch.' + key, batch[key], [batch_size, steps, width])
    batch_texts = _language_text(batch[language_key])
    if len(batch_texts) != batch_size or not all(text.strip() for text in batch_texts):
        raise ValueError('missing task description in batch')

    last = dataset.get_step_data(0, length - 1)
    for key, width in zip(keys['action'], (7, 7, 1, 1)):
        tail = _check_numeric('tail.' + key, last[key], [horizon, width])
        if not np.array_equal(tail, np.broadcast_to(tail[0], tail.shape)):
            raise ValueError(f'{key}: expected absolute last-action padding at episode end')
    revision = subprocess.run(
        ['git', '-C', str(root), 'rev-parse', 'HEAD'],
        check=True, capture_output=True, text=True, timeout=5,
    ).stdout.strip()
    print(json.dumps({
        'loader_source': str(Path(loader_module.__file__).resolve()),
        'gr00t_commit': revision,
        'dataset': str(dataset_path), 'episode_length': length,
        'data_config_class': type(data_config).__name__,
        'action_semantics': provenance.get('action_semantics'),
        'source_kind': provenance['source_kind'],
        'video_backend': args.video_backend,
        'action_horizon': horizon,
        'complete_action_windows': max(0, length - horizon + 1),
        'tail_action_padding': 'repeat final absolute action; last sample has 15 padded steps',
        'first_sample': {key: _shape_dtype(value) for key, value in sample.items()},
        'batch': {key: _shape_dtype(value) for key, value in batch.items()},
        'last_sample': {key: _shape_dtype(value) for key, value in last.items()},
        'decoded_video_pixel_ranges': video_ranges,
        'task_text': texts[0],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
