#!/usr/bin/env python3
"""Estimate progress from train-only visual progress-state prototypes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch
from torch.nn import functional as F


def smooth(x, w):
    if w <= 1:
        return x
    h = w // 2
    return np.convolve(np.pad(x, (h, h), mode='edge'), np.ones(w) / w,
                       mode='valid').astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--feature-path', type=Path, required=True)
    p.add_argument('--split-file', type=Path, required=True)
    p.add_argument('--split', default='val')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--views', default='front,side,concat,mean')
    p.add_argument('--bins', default='21,51,101')
    p.add_argument('--temperatures', default='0.01,0.03,0.1')
    p.add_argument('--smoothings', default='21,31,39')
    p.add_argument('--preserve-patches', action='store_true')
    p.add_argument('--exclude-same-episode', action='store_true')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    split = json.loads(args.split_file.read_text())
    table = pads.dataset(args.dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index', 'frame_index', 'progress'])
    rows = {n: np.asarray(table[n].combine_chunks()) for n in table.column_names}
    order = np.argsort(rows['index'])
    ep, frame = rows['episode_index'][order], rows['frame_index'][order]
    y = rows['progress'][order].astype(np.float32)
    raw = np.load(args.feature_path, mmap_mode='r')
    if raw.ndim == 4:
        raw = raw.reshape(len(raw), 2, -1) if args.preserve_patches else raw.mean(2)
    views = {'front': raw[:, 0], 'side': raw[:, 1], 'mean': raw.mean(1),
             'concat': raw.reshape(len(raw), -1)}
    train_mask = np.isin(ep, split['train'])
    query_eps = split[args.split]
    query_mask = np.isin(ep, query_eps)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = {}

    for view_name in args.views.split(','):
        feature = F.normalize(torch.from_numpy(np.asarray(
            views[view_name], dtype=np.float32)), dim=1).to(device)
        for bins in map(int, args.bins.split(',')):
            anchors = torch.linspace(0, 1, bins, device=device)
            width = .55 / (bins - 1)
            for query_ep in query_eps if args.exclude_same_episode else [None]:
                bank = train_mask.copy()
                qmask = query_mask.copy()
                if query_ep is not None:
                    bank &= ep != query_ep
                    qmask &= ep == query_ep
                bank_y = torch.from_numpy(y[bank]).to(device)
                membership = (bank_y[:, None] - anchors[None, :]).abs() <= width
                sums = membership.float().T @ feature[bank]
                counts = membership.sum(0).clamp_min(1).float()[:, None]
                prototypes = F.normalize(sums / counts, dim=1)
                similarity = feature[qmask] @ prototypes.T
                for temperature in map(float, args.temperatures.split(',')):
                    estimate = (torch.softmax(similarity / temperature, dim=1) @
                                anchors).cpu().numpy()
                    key = (view_name, bins, temperature)
                    predictions.setdefault(key, np.empty(query_mask.sum(), np.float32))
                    positions = np.flatnonzero(qmask[query_mask])
                    predictions[key][positions] = estimate
            if not args.exclude_same_episode:
                # The single bank pass populated all temperatures above.
                pass
        del feature
        torch.cuda.empty_cache()

    for (view_name, bins, temperature), estimate in predictions.items():
        for window in map(int, args.smoothings.split(',')):
            records = []
            for episode_id in query_eps:
                mask = ep[query_mask] == episode_id
                order = np.argsort(frame[query_mask][mask])
                records.append({'episode_index': int(episode_id),
                    'predicted_progress': smooth(estimate[mask][order], window).tolist(),
                    'gt_progress': y[query_mask][mask][order].tolist()})
            out = {'schema_version': 1, 'provenance': {'method': 'visual_progress_prototypes',
                'view': view_name, 'bins': bins, 'temperature': temperature,
                'smoothing_window': window, 'uses_joints': False}, 'episodes': records}
            name = f'{args.split}_{view_name}_bins{bins}_temp{temperature:g}_smooth{window}.json'
            (args.output_dir / name).write_text(json.dumps(out) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
