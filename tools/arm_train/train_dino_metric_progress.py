#!/usr/bin/env python3
"""Learn an episode-invariant progress metric over cached DINO features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch
from torch import nn
from torch.nn import functional as F


class ProgressMetric(nn.Module):
    def __init__(self, inputs: int, width: int, embedding: int,
                 dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, embedding))
        self.head = nn.Linear(embedding, 1)

    def forward(self, inputs):
        embedding = F.normalize(self.encoder(inputs), dim=-1)
        progress = torch.sigmoid(self.head(embedding).squeeze(-1))
        return embedding, progress


def smooth(values, window):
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
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--view', choices=['front', 'side', 'concat', 'mean'],
                        default='concat')
    parser.add_argument('--preserve-patches', action='store_true')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--embedding', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--metric-weight', type=float, default=1.0)
    parser.add_argument('--metric-temperature', type=float, default=0.15)
    parser.add_argument('--smoothings', default='1,11,21,31,39')
    parser.add_argument('--seed', type=int, default=20260807)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    table = pads.dataset(args.dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index', 'frame_index', 'progress'])
    rows = {name: np.asarray(table[name].combine_chunks())
            for name in table.column_names}
    order = np.argsort(rows['index'])
    episode = rows['episode_index'][order].astype(np.int64)
    frame = rows['frame_index'][order].astype(np.int64)
    target = rows['progress'][order].astype(np.float32)
    split = json.loads(args.split_file.read_text())
    train_mask = np.isin(episode, split['train'])
    raw = np.load(args.feature_path, mmap_mode='r')
    if raw.ndim == 4:
        raw = (raw.reshape(len(raw), 2, -1) if args.preserve_patches
               else raw.mean(axis=2))
    views = {'front': raw[:, 0], 'side': raw[:, 1],
             'mean': raw.mean(axis=1), 'concat': raw.reshape(len(raw), -1)}
    features = np.asarray(views[args.view], dtype=np.float32)
    features = F.normalize(torch.from_numpy(features), dim=1).to(device)
    targets = torch.from_numpy(target).to(device)
    train_indices = torch.from_numpy(np.flatnonzero(train_mask)).to(device)

    model = ProgressMetric(features.shape[1], args.width, args.embedding,
                           args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=args.lr * .05)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    smoothings = [int(value) for value in args.smoothings.split(',')]

    for step in range(1, args.steps + 1):
        model.train()
        chosen = train_indices[torch.randint(
            len(train_indices), (args.batch_size,), device=device)]
        embedding, predicted = model(features[chosen])
        batch_target = targets[chosen]
        regression = F.smooth_l1_loss(predicted, batch_target, beta=.03)
        difference = (batch_target[:, None] - batch_target[None, :]).abs()
        target_similarity = torch.exp(-difference / args.metric_temperature)
        similarity = (embedding @ embedding.T + 1.0) / 2.0
        metric = F.mse_loss(similarity, target_similarity)
        loss = regression + args.metric_weight * metric
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % args.eval_every != 0 and step != args.steps:
            continue
        model.eval()
        with torch.inference_mode():
            chunks = [model(features[start:start + 2048])[1]
                      for start in range(0, len(features), 2048)]
            prediction = torch.cat(chunks).cpu().numpy()
        val_mask = np.isin(episode, split['val'])
        val_mae = np.abs(prediction[val_mask] - target[val_mask]).mean()
        print(f'step={step} loss={loss.item():.6f} '
              f'val_mae={val_mae:.6f}', flush=True)
        provenance = {'method': 'dino_cross_episode_metric', 'step': step,
                      'view': args.view, 'preserve_patches': args.preserve_patches,
                      'uses_joints': False}
        for split_name in ('train', 'val', 'test'):
            episode_ids = split[split_name]
            records = []
            for episode_id in episode_ids:
                mask = episode == episode_id
                ep_order = np.argsort(frame[mask])
                records.append((episode_id, mask, ep_order))
            for window in smoothings:
                value = {'schema_version': 1,
                         'provenance': dict(provenance,
                                            smoothing_window=window),
                         'episodes': [{
                             'episode_index': int(episode_id),
                             'predicted_progress': smooth(
                                 prediction[mask][ep_order], window).tolist(),
                             'gt_progress': target[mask][ep_order].tolist(),
                         } for episode_id, mask, ep_order in records]}
                path = args.output_dir / (
                    f'step{step}_{split_name}_smooth{window}.json')
                path.write_text(json.dumps(value) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
