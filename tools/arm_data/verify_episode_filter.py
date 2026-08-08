"""Verify that an ARM config's episode allowlist really holds out episodes.

Enumerates *every* index the sampler can reach in both the train dataset and
the inference dataset of an ARM config, resolves each one through
``ARMDataset.sample_indices``, and collects the episode of the resolved parquet
row. It then replays the causal-window construction for each reachable row and
checks that no frame of a withheld episode is ever read.

A silently ignored allowlist would contaminate the held-out evaluation without
any visible error, so this runs the real dataset objects rather than trusting
the config.

Run it from a FluxVLA checkout, whose package must be importable::

    cd /path/to/FluxVLA
    python /path/to/tools/arm_data/verify_episode_filter.py \
        --config configs/arm/arm_clip_kuka_assemble.py \
        --split /path/to/splits/kuka_assemble_split.json
"""
import argparse
import json
import sys

import numpy as np
from mmengine.config import Config

from fluxvla.engines import build_dataset_from_cfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        default='configs/arm/arm_clip_kuka_assemble.py',
        help='ARM training config with train_dataloader and inference_dataset.'
    )
    parser.add_argument(
        '--split',
        required=True,
        help='Split JSON with flat `train`, `val` and `test` episode lists.')
    return parser.parse_args()


def reachable_episodes(dataset, episode_ids):
    """Resolve every public index and return its parquet row and episode."""
    resolved = np.array(
        [dataset._resolve_index(i) for i in range(len(dataset))])
    return resolved, episode_ids[resolved]


def check_causal_windows(dataset, resolved, sample_episodes, episode_ids,
                         allowed):
    """Replay the causal window of every reachable row.

    Uses the same machinery ``ARMDataset.__getitem__`` uses, so a window that
    crossed an episode boundary would show up here exactly as it would during
    training.
    """
    violations = []
    touched = set()
    for position, row in enumerate(resolved):
        row = int(row)
        episode = int(sample_episodes[position])
        dataset_idx = dataset._get_dataset_index(row)
        start, end = dataset.episode_ranges[(dataset_idx, episode)]
        window = np.asarray(
            dataset._compute_causal_indices(row, start, end)).reshape(-1)
        window_episodes = episode_ids[window]
        touched.update(int(e) for e in np.unique(window_episodes))
        if not np.all(window_episodes == episode):
            violations.append(
                dict(
                    row=row,
                    episode=episode,
                    window=window.tolist(),
                    window_episodes=window_episodes.tolist()))
    return violations, sorted(touched), sorted(touched - set(allowed))


def describe(dataset, expected):
    """Build the report entry for one dataset."""
    episode_ids = np.asarray(dataset.dataset['episode_index'])
    resolved, sample_episodes = reachable_episodes(dataset, episode_ids)
    seen = sorted({int(episode) for episode in sample_episodes})
    violations, touched, leaked = check_causal_windows(dataset, resolved,
                                                       sample_episodes,
                                                       episode_ids, expected)
    return dict(
        length=len(dataset),
        full_length=len(episode_ids),
        n_episodes_in_parquet=len({int(e) for e in episode_ids}),
        n_episodes_seen=len(seen),
        episodes_seen=seen,
        episodes_expected=expected,
        matches_split=seen == expected,
        leaked_episodes=sorted(set(seen) - set(expected)),
        missing_episodes=sorted(set(expected) - set(seen)),
        episodes_touched_by_causal_windows=touched,
        episodes_leaked_by_causal_windows=leaked,
        n_causal_violations=len(violations),
        causal_window_violations=violations[:5],
        resolved_is_identity=bool(
            np.array_equal(resolved, np.arange(len(dataset)))),
    )


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    with open(args.split) as handle:
        split = json.load(handle)

    report = {}
    for name, dataset_cfg, split_key in (
        ('train', cfg.train_dataloader.dataset, 'train'),
        ('inference', cfg.inference_dataset, 'val'),
    ):
        dataset = build_dataset_from_cfg(dataset_cfg)
        report[name] = describe(dataset, sorted(split[split_key]))

    train_episodes = set(report['train']['episodes_seen'])
    val_episodes = set(report['inference']['episodes_seen'])
    report['train_val_overlap'] = sorted(train_episodes & val_episodes)
    report['test_episodes_leaked'] = sorted(
        set(split['test']) & (train_episodes | val_episodes))

    print(json.dumps(report, indent=2))
    passed = (report['train']['matches_split']
              and report['inference']['matches_split']
              and not report['train_val_overlap']
              and not report['test_episodes_leaked']
              and not report['train']['episodes_leaked_by_causal_windows']
              and not report['inference']['episodes_leaked_by_causal_windows']
              and report['train']['n_causal_violations'] == 0
              and report['inference']['n_causal_violations'] == 0)
    print('VERDICT:', 'PASS' if passed else 'FAIL')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
