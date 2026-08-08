#!/usr/bin/env python3
"""Combine aligned progress artifacts with fixed ensemble weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', nargs=2,
                        metavar=('WEIGHT', 'ARTIFACT'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    weights = np.asarray([float(item[0]) for item in args.input])
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f'ensemble weights sum to {weights.sum()}, not 1')
    artifacts = [json.loads(Path(item[1]).read_text()) for item in args.input]
    episode_maps = [{int(ep['episode_index']): ep for ep in artifact['episodes']}
                    for artifact in artifacts]
    episode_ids = sorted(episode_maps[0])
    if any(sorted(mapping) != episode_ids for mapping in episode_maps[1:]):
        raise ValueError('input artifacts contain different episodes')
    episodes = []
    for episode_id in episode_ids:
        rows = [mapping[episode_id] for mapping in episode_maps]
        truth = np.asarray(rows[0]['gt_progress'], dtype=np.float32)
        if any(not np.array_equal(np.asarray(row['gt_progress'], dtype=np.float32),
                                  truth) for row in rows[1:]):
            raise ValueError(f'episode {episode_id}: ground truth differs')
        predicted = sum(weight * np.asarray(row['predicted_progress'])
                        for weight, row in zip(weights, rows))
        episodes.append({'episode_index': episode_id,
                         'predicted_progress': predicted.tolist(),
                         'gt_progress': truth.tolist()})
    output = {'schema_version': 1,
              'provenance': {'method': 'weighted_progress_ensemble',
                             'inputs': [{'weight': float(weight), 'path': path}
                                        for weight, (_, path) in
                                        zip(weights, args.input)],
                             'uses_joints': False},
              'episodes': episodes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
