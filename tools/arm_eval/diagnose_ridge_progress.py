#!/usr/bin/env python3
"""Fit a low-capacity train-only ridge progress baseline on CLIP features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch


def csv_values(text: str, cast):
    return [cast(value) for value in text.split(',') if value.strip()]


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float32)
    half = window // 2
    return np.convolve(np.pad(values, (half, half), mode='edge'),
                       np.ones(window) / window, mode='valid').astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--feature-path', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--split', default='val')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--views', default='side,concat')
    parser.add_argument('--alphas', default='0.01,0.1,1,10,100,1000')
    parser.add_argument('--smoothings', default='21,31,39,51')
    parser.add_argument('--clock-degree', type=int, default=3)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    table = pads.dataset(args.dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index', 'frame_index', 'progress'])
    rows = {name: np.asarray(table[name].combine_chunks())
            for name in table.column_names}
    order = np.argsort(rows['index'])
    rows = {name: values[order] for name, values in rows.items()}
    split = json.loads(args.split_file.read_text())
    episode = rows['episode_index'].astype(np.int64)
    frame = rows['frame_index'].astype(np.int64)
    target = rows['progress'].astype(np.float32)
    train_mask = np.isin(episode, split['train'])
    query_episodes = np.asarray(split[args.split], dtype=np.int64)
    query_mask = np.isin(episode, query_episodes)

    features = np.load(args.feature_path, mmap_mode='r')
    if features.ndim == 4:
        features = features.mean(axis=2)
    views = {
        'side': features[:, 1],
        'front': features[:, 0],
        'mean': features.mean(axis=1),
        'concat': features.reshape(len(features), -1),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    alphas = csv_values(args.alphas, float)
    smoothings = csv_values(args.smoothings, int)
    device = torch.device(args.device)

    for view_name in csv_values(args.views, str):
        visual = np.asarray(views[view_name], dtype=np.float32)
        train_visual = visual[train_mask]
        mean = train_visual.mean(axis=0)
        std = train_visual.std(axis=0)
        std[std < 1e-5] = 1.0

        def design(mask):
            z = (visual[mask] - mean) / std
            clock = frame[mask].astype(np.float32) / 299.0
            columns = [z]
            if args.clock_degree:
                columns.extend(clock[:, None] ** degree
                               for degree in range(1, args.clock_degree + 1))
            columns.append(np.ones((len(z), 1), dtype=np.float32))
            return torch.from_numpy(np.concatenate(columns, axis=1)).to(device)

        x_train = design(train_mask)
        x_query = design(query_mask)
        y_train = torch.from_numpy(target[train_mask]).to(device)
        xtx = x_train.T @ x_train
        xty = x_train.T @ y_train
        penalty = torch.eye(xtx.shape[0], device=device)
        penalty[-1, -1] = 0.0
        for alpha in alphas:
            weights = torch.linalg.solve(xtx + alpha * penalty, xty)
            predicted = (x_query @ weights).clamp(0, 1).cpu().numpy()
            for window in smoothings:
                records = []
                for episode_id in query_episodes:
                    mask = episode[query_mask] == episode_id
                    ep_order = np.argsort(frame[query_mask][mask])
                    records.append({
                        'episode_index': int(episode_id),
                        'predicted_progress': smooth(
                            predicted[mask][ep_order], window).tolist(),
                        'gt_progress': target[query_mask][mask][ep_order].tolist(),
                    })
                artifact = {
                    'schema_version': 1,
                    'provenance': {
                        'method': 'ridge_progress',
                        'view': view_name,
                        'alpha': alpha,
                        'clock_degree': args.clock_degree,
                        'smoothing_window': window,
                        'uses_joints': False,
                    },
                    'episodes': records,
                }
                name = (f'{args.split}_{view_name}_alpha{alpha:g}'
                        f'_clock{args.clock_degree}_smooth{window}.json')
                (args.output_dir / name).write_text(json.dumps(artifact) + '\n')
        del x_train, x_query, xtx, xty
        torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
