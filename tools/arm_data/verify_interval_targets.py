"""Cross-check ARMDataset interval targets against raw parquet progress.

`ARMDataset` derives tri-state interval labels from consecutive progress
deltas inside the causal window. This script recomputes the expected labels
straight from the parquet ``progress`` column for a spread of sample indices --
including rows inside the regressive episodes, which are the only source of -1
supervision -- and compares them with what ``__getitem__`` emits after the full
transform chain, video decode included.

Run it from a FluxVLA checkout, whose package must be importable::

    cd /path/to/FluxVLA
    python /path/to/tools/arm_data/verify_interval_targets.py \
        --config configs/arm/arm_clip_kuka_assemble.py \
        --regressive-episodes 14 31
"""
import argparse
import glob
import json
import sys

import numpy as np
import pandas as pd
from mmengine.config import Config

from fluxvla.engines import build_dataset_from_cfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        default='configs/arm/arm_clip_kuka_assemble.py',
        help='ARM training config to build the train dataset from.')
    parser.add_argument(
        '--regressive-episodes',
        type=int,
        nargs='*',
        default=[14, 31],
        help='Train episodes holding annotator-drawn decreasing segments.')
    parser.add_argument(
        '--probes-per-episode',
        type=int,
        default=40,
        help='Rows sampled uniformly along each probed episode.')
    parser.add_argument(
        '--rows',
        type=int,
        nargs='*',
        default=[],
        help='Extra parquet row indices to probe explicitly.')
    return parser.parse_args()


def load_progress(root):
    """Concatenate the parquet progress column in dataset row order."""
    frames = [
        pd.read_parquet(path, columns=['episode_index', 'progress'])
        for path in sorted(glob.glob(f'{root}/data/**/*.parquet',
                                     recursive=True))
    ]
    return pd.concat(frames, ignore_index=True)


def expected_labels(progress, rows, eps):
    """Recompute tri-state labels from raw progress deltas."""
    sequence = progress[np.asarray(rows)]
    delta = sequence[1:] - sequence[:-1]
    labels = np.zeros_like(delta, dtype=np.int64)
    labels[delta > eps] = 1
    labels[delta < -eps] = -1
    return sequence, delta, labels


def collect_probe_indices(dataset, episode_ids, args):
    """Pick sample indices spanning the regressive episodes plus extras."""
    sample_indices = np.asarray(dataset.sample_indices)
    probes = []
    for row in args.rows:
        hit = np.nonzero(sample_indices == row)[0]
        if hit.size:
            probes.append(int(hit[0]))
    for episode in args.regressive_episodes:
        episode_rows = np.nonzero(episode_ids == episode)[0]
        if not episode_rows.size:
            continue
        span = np.linspace(episode_rows[0], episode_rows[-1],
                           args.probes_per_episode).astype(int)
        for row in span:
            hit = np.nonzero(sample_indices == row)[0]
            if hit.size:
                probes.append(int(hit[0]))
    return sorted(set(probes)), sample_indices


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    dataset = build_dataset_from_cfg(cfg.train_dataloader.dataset)

    raw = load_progress(cfg.data_root_path)
    progress = raw['progress'].to_numpy().astype(np.float64)
    episode_ids = raw['episode_index'].to_numpy()
    eps = cfg.interval_eps

    probes, sample_indices = collect_probe_indices(dataset, episode_ids, args)
    label_counts = {-1: 0, 0: 0, 1: 0}
    mismatches = []
    examples = []

    for sample_index in probes:
        row = int(sample_indices[sample_index])
        episode = int(episode_ids[row])
        dataset_idx = dataset._get_dataset_index(row)
        start, end = dataset.episode_ranges[(dataset_idx, episode)]
        window = dataset._compute_causal_indices(row, start, end)
        sequence, delta, expected = expected_labels(progress, window, eps)

        sample = dataset[sample_index]
        got = np.asarray(sample['interval_targets']).reshape(-1).astype(int)
        matched = bool(np.array_equal(got, expected))
        for label in expected.tolist():
            label_counts[int(label)] += 1
        if not matched:
            mismatches.append(
                dict(
                    sample_index=sample_index,
                    row=row,
                    episode=episode,
                    expected=expected.tolist(),
                    got=got.tolist()))
        if len(examples) < 4 or not matched:
            examples.append(
                dict(
                    sample_index=sample_index,
                    row=row,
                    episode=episode,
                    causal_rows=[int(i) for i in window],
                    progress_window=[round(float(p), 6) for p in sequence],
                    deltas=[round(float(d), 6) for d in delta],
                    expected=expected.tolist(),
                    got=got.tolist(),
                    dataset_progress=round(float(sample['progress']), 6),
                    images_shape=list(np.asarray(sample['images']).shape),
                    states_shape=list(np.asarray(sample['states']).shape),
                    match=matched))

    report = dict(
        interval_eps=eps,
        n_probed_samples=len(probes),
        n_mismatches=len(mismatches),
        mismatches=mismatches[:5],
        label_counts={str(k): v for k, v in label_counts.items()},
        examples=examples)
    print(json.dumps(report, indent=2))

    # All three label states must appear, otherwise the check proved nothing
    # about the regressive branch.
    passed = (not mismatches and label_counts[-1] > 0 and label_counts[1] > 0)
    print('VERDICT:', 'PASS' if passed else 'FAIL')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
