#!/usr/bin/env python3
"""Diagnose progress recoverability with train-only visual k-NN retrieval.

This is deliberately a non-parametric diagnostic: held-out frames are matched
only against the configured training episodes.  It answers whether the frozen
front/side representation contains enough cross-episode phase information
before another ARM head is trained on top of it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pyarrow.dataset as pads
import torch


def odd_edge_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Apply the deployed centered moving mean with edge padding."""
    if window <= 1:
        return values.astype(np.float32, copy=True)
    window = min(int(window), len(values))
    if window % 2 == 0:
        window -= 1
    half = window // 2
    kernel = np.full(window, 1.0 / window, dtype=np.float32)
    return np.convolve(np.pad(values, (half, half), mode='edge'), kernel,
                       mode='valid').astype(np.float32)


def load_rows(dataset_root: Path) -> Dict[str, np.ndarray]:
    """Load and order the label metadata corresponding to cached feature rows."""
    table = pads.dataset(dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index', 'frame_index', 'progress'])
    rows = {
        name: np.asarray(table[name].combine_chunks())
        for name in table.column_names
    }
    order = np.argsort(rows['index'])
    rows = {name: values[order] for name, values in rows.items()}
    expected = np.arange(len(order), dtype=rows['index'].dtype)
    if not np.array_equal(rows['index'], expected):
        raise ValueError('dataset index is not a dense feature-row index')
    return rows


def feature_views(features: np.ndarray,
                  preserve_patches: bool = False) -> Dict[str, np.ndarray]:
    """Return useful two-camera combinations without using labels."""
    if features.ndim == 2:
        return {'concat': features}
    if features.ndim == 4 and features.shape[1] == 2:
        # CLIP patch-token caches are [frame, camera, patch, hidden].  Pooling
        # patches retains the unprojected 768-D signal while keeping the exact
        # same retrieval computation tractable.
        if preserve_patches:
            features = features.reshape(len(features), 2, -1)
        else:
            features = features.mean(axis=2)
    if features.ndim != 3 or features.shape[1] != 2:
        raise ValueError(f'expected [N,2,D] features, got {features.shape}')
    return {
        'concat': features.reshape(len(features), -1),
        'front': features[:, 0],
        'side': features[:, 1],
        'mean': features.mean(axis=1),
    }


def parse_csv(text: str, cast) -> List:
    return [cast(item) for item in text.split(',') if item.strip()]


def make_artifact(episode_ids: Iterable[int], episode: np.ndarray,
                  frame: np.ndarray, progress: np.ndarray,
                  predicted: np.ndarray, smoothing: int,
                  provenance: Dict) -> Dict:
    records = []
    for episode_id in episode_ids:
        mask = episode == episode_id
        order = np.argsort(frame[mask])
        truth = progress[mask][order].astype(np.float32)
        estimate = odd_edge_mean(predicted[mask][order], smoothing)
        records.append({
            'episode_index': int(episode_id),
            'predicted_progress': estimate.tolist(),
            'gt_progress': truth.tolist(),
        })
    return {'schema_version': 1, 'provenance': provenance, 'episodes': records}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--feature-path', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--split', default='val')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--views', default='concat,front,side,mean')
    parser.add_argument('--ks', default='1,4,16,64')
    parser.add_argument('--time-weights', default='0,0.25,1,4')
    parser.add_argument('--smoothings', default='1,21')
    parser.add_argument(
        '--history-offsets', default='0',
        help='Comma-separated causal frame offsets concatenated for matching.')
    parser.add_argument('--chunk-size', type=int, default=256)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--exclude-same-episode', action='store_true',
        help='Mask neighbors from the query episode (required for train audit).')
    parser.add_argument(
        '--preserve-patches', action='store_true',
        help='Flatten projected patch grids instead of averaging patches.')
    args = parser.parse_args()

    split = json.loads(args.split_file.read_text(encoding='utf-8'))
    train_episodes = np.asarray(split['train'], dtype=np.int64)
    query_episodes = np.asarray(split[args.split], dtype=np.int64)
    rows = load_rows(args.dataset_root)
    features = np.load(args.feature_path, mmap_mode='r')
    if len(features) != len(rows['index']):
        raise ValueError(f'{len(features)} features for {len(rows["index"])} rows')

    episode = rows['episode_index'].astype(np.int64)
    frame = rows['frame_index'].astype(np.int64)
    progress = rows['progress'].astype(np.float32)
    train_mask = np.isin(episode, train_episodes)
    query_mask = np.isin(episode, query_episodes)
    train_episode = torch.from_numpy(episode[train_mask])
    query_episode = torch.from_numpy(episode[query_mask])
    train_time = torch.from_numpy(frame[train_mask].astype(np.float32) / 299.0)
    query_time = torch.from_numpy(frame[query_mask].astype(np.float32) / 299.0)
    train_progress = torch.from_numpy(progress[train_mask]).to(args.device)
    ks = parse_csv(args.ks, int)
    time_weights = parse_csv(args.time_weights, float)
    smoothings = parse_csv(args.smoothings, int)
    history_offsets = parse_csv(args.history_offsets, int)
    if not history_offsets or min(history_offsets) < 0:
        raise ValueError('history offsets must be non-negative')
    max_k = max(ks)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected_views = parse_csv(args.views, str)
    all_views = feature_views(features, args.preserve_patches)
    for view_name in selected_views:
        values = all_views[view_name]
        if history_offsets != [0]:
            row_index = np.arange(len(values))
            history_index = [
                row_index - np.minimum(frame, offset)
                for offset in history_offsets
            ]
            if any(not np.array_equal(episode[index], episode)
                   for index in history_index):
                raise ValueError('a temporal feature index crossed an episode')
            values = np.concatenate([values[index]
                                     for index in history_index], axis=-1)
        train_values = torch.from_numpy(
            np.asarray(values[train_mask], dtype=np.float32)).to(args.device)
        query_values = torch.from_numpy(
            np.asarray(values[query_mask], dtype=np.float32)).to(args.device)
        train_values = torch.nn.functional.normalize(train_values, dim=1)
        query_values = torch.nn.functional.normalize(query_values, dim=1)
        predictions = {
            (time_weight, k): np.empty(int(query_mask.sum()), dtype=np.float32)
            for time_weight in time_weights for k in ks
        }

        for start in range(0, len(query_values), args.chunk_size):
            stop = min(start + args.chunk_size, len(query_values))
            similarity = query_values[start:stop] @ train_values.T
            if args.exclude_same_episode:
                same_episode = (query_episode[start:stop, None] ==
                                train_episode[None, :]).to(args.device)
                similarity.masked_fill_(same_episode, -torch.inf)
            time_distance = (query_time[start:stop, None] -
                             train_time[None, :]).abs().to(args.device)
            for time_weight in time_weights:
                score = similarity - time_weight * time_distance
                neighbor_score, neighbor_index = score.topk(max_k, dim=1)
                neighbor_progress = train_progress[neighbor_index]
                # Positive softmax weights keep the estimate continuous while
                # allowing visually close neighbors to dominate each k set.
                for k in ks:
                    weight = torch.softmax(neighbor_score[:, :k] / 0.05, dim=1)
                    estimate = (weight * neighbor_progress[:, :k]).sum(dim=1)
                    predictions[(time_weight, k)][start:stop] = (
                        estimate.cpu().numpy())

        for (time_weight, k), estimate in predictions.items():
            for smoothing in smoothings:
                stem = (f'{args.split}_{view_name}_k{k}_time{time_weight:g}'
                        f'_smooth{smoothing}')
                artifact = make_artifact(
                    query_episodes, episode[query_mask], frame[query_mask],
                    progress[query_mask], estimate, smoothing, {
                        'method': 'train_only_visual_knn',
                        'feature_path': str(args.feature_path),
                        'split_file': str(args.split_file),
                        'train_episodes': train_episodes.tolist(),
                        'query_split': args.split,
                        'view': view_name,
                        'k': k,
                        'time_distance_weight': time_weight,
                        'softmax_temperature': 0.05,
                        'smoothing_window': smoothing,
                        'history_offsets': history_offsets,
                        'exclude_same_episode': args.exclude_same_episode,
                        'uses_joints': False,
                    })
                (args.output_dir / f'{stem}.json').write_text(
                    json.dumps(artifact) + '\n', encoding='utf-8')
        del train_values, query_values
        torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
