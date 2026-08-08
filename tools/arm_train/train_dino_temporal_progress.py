#!/usr/bin/env python3
"""Train a compact whole-video progress model on cached DINOv2 features."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch
from torch import nn
from torch.nn import functional as F


class ResidualTemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation,
                              dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(F.gelu(self.norm(inputs)))
        return inputs + self.dropout(hidden)


class TemporalProgressModel(nn.Module):
    def __init__(self, feature_width: int, width: int, layers: int,
                 dropout: float) -> None:
        super().__init__()
        # Current visual state, first difference, and three clock powers.
        self.input = nn.Linear(feature_width * 2 + 3, width)
        self.blocks = nn.ModuleList([
            ResidualTemporalBlock(width, 2 ** (index % 6), dropout)
            for index in range(layers)
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features, dim=-1)
        delta = torch.diff(features, dim=1, prepend=features[:, :1])
        steps = torch.linspace(0, 1, features.shape[1], device=features.device)
        clock = torch.stack([steps, steps.square(), steps**3], dim=-1)
        clock = clock.unsqueeze(0).expand(features.shape[0], -1, -1)
        hidden = self.input(torch.cat([features, delta, clock], dim=-1))
        hidden = hidden.transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.norm(hidden.transpose(1, 2))
        return torch.sigmoid(self.output(hidden).squeeze(-1))


def moving_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float32)
    half = window // 2
    return np.convolve(np.pad(values, (half, half), mode='edge'),
                       np.ones(window) / window, mode='valid').astype(np.float32)


def artifact(episode_ids, truth, prediction, smoothing, provenance):
    return {
        'schema_version': 1,
        'provenance': dict(provenance, smoothing_window=smoothing,
                           uses_joints=False),
        'episodes': [{
            'episode_index': int(episode_id),
            'predicted_progress': moving_mean(prediction[index],
                                               smoothing).tolist(),
            'gt_progress': truth[index].tolist(),
        } for index, episode_id in enumerate(episode_ids)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--feature-path', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--derivative-weight', type=float, default=10.0)
    parser.add_argument('--negative-weight', type=float, default=8.0)
    parser.add_argument('--smoothings', default='1,11,21,31,39')
    parser.add_argument('--seed', type=int, default=20260807)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    split = json.loads(args.split_file.read_text())
    table = pads.dataset(args.dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index', 'frame_index', 'progress'])
    rows = {name: np.asarray(table[name].combine_chunks())
            for name in table.column_names}
    order = np.argsort(rows['index'])
    episode = rows['episode_index'][order].astype(np.int64)
    frame = rows['frame_index'][order].astype(np.int64)
    progress = rows['progress'][order].astype(np.float32)
    raw = np.load(args.feature_path, mmap_mode='r')
    features = np.asarray(raw, dtype=np.float32).reshape(len(raw), -1)
    episode_ids = np.unique(episode)
    if not all(np.sum(episode == value) == 300 for value in episode_ids):
        raise ValueError('this experiment requires fixed 300-frame episodes')
    x = np.stack([features[episode == value][np.argsort(frame[episode == value])]
                  for value in episode_ids])
    y = np.stack([progress[episode == value][np.argsort(frame[episode == value])]
                  for value in episode_ids])
    lookup = {value: index for index, value in enumerate(episode_ids)}
    train_index = np.asarray([lookup[value] for value in split['train']])
    val_index = np.asarray([lookup[value] for value in split['val']])
    test_index = np.asarray([lookup[value] for value in split['test']])
    x_tensor = torch.from_numpy(x).to(device)
    y_tensor = torch.from_numpy(y).to(device)

    model = TemporalProgressModel(x.shape[-1], args.width, args.layers,
                                  args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr * 0.05)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    smoothings = [int(value) for value in args.smoothings.split(',')]
    best_val = float('inf')

    for step in range(1, args.steps + 1):
        model.train()
        chosen = np.random.choice(train_index, args.batch_size, replace=True)
        target = y_tensor[chosen]
        predicted = model(x_tensor[chosen])
        absolute = F.smooth_l1_loss(predicted, target, beta=0.02)
        pred_delta = torch.diff(predicted, dim=1)
        true_delta = torch.diff(target, dim=1)
        weight = 1.0 + args.negative_weight * (true_delta < -1e-4)
        derivative = (weight * F.smooth_l1_loss(
            pred_delta, true_delta, beta=0.005, reduction='none')).mean()
        loss = absolute + args.derivative_weight * derivative
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every != 0 and step != args.steps:
            continue
        model.eval()
        with torch.inference_mode():
            prediction = model(x_tensor).cpu().numpy()
        val_mae = float(np.abs(prediction[val_index] - y[val_index]).mean())
        print(f'step={step} loss={loss.item():.6f} val_mae={val_mae:.6f}',
              flush=True)
        provenance = {
            'method': 'dino_temporal_progress', 'step': step,
            'width': args.width, 'layers': args.layers,
            'dropout': args.dropout, 'seed': args.seed,
        }
        for name, indices in [('train', train_index), ('val', val_index),
                              ('test', test_index)]:
            for smoothing in smoothings:
                value = artifact(episode_ids[indices], y[indices],
                                 prediction[indices], smoothing, provenance)
                path = args.output_dir / (
                    f'step{step}_{name}_smooth{smoothing}.json')
                path.write_text(json.dumps(value) + '\n')
        if val_mae < best_val:
            best_val = val_mae
            torch.save({'model': model.state_dict(), 'args': vars(args),
                        'step': step, 'val_mae': val_mae},
                       args.output_dir / 'best.pt')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
