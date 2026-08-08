#!/usr/bin/env python3
"""Fit a train-only PCA and compress cached spatial patch descriptors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--dimensions', type=int, default=64)
    parser.add_argument('--sample-patches', type=int, default=100000)
    parser.add_argument('--chunk-frames', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=20260807)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    table = pads.dataset(args.dataset_root / 'data', format='parquet').to_table(
        columns=['index', 'episode_index'])
    index = np.asarray(table['index'].combine_chunks())
    episode = np.asarray(table['episode_index'].combine_chunks())
    order = np.argsort(index)
    episode = episode[order]
    split = json.loads(args.split_file.read_text())
    train_frames = np.flatnonzero(np.isin(episode, split['train']))
    spatial = np.load(args.input, mmap_mode='r')
    if spatial.ndim != 4:
        raise ValueError(f'expected [N,camera,patch,width], got {spatial.shape}')

    rng = np.random.default_rng(args.seed)
    flat_train = (train_frames[:, None] * (spatial.shape[1] * spatial.shape[2]) +
                  np.arange(spatial.shape[1] * spatial.shape[2])[None, :]).reshape(-1)
    chosen = rng.choice(flat_train, min(args.sample_patches, len(flat_train)),
                        replace=False)
    sample = np.asarray(spatial.reshape(-1, spatial.shape[-1])[chosen],
                        dtype=np.float32)
    device = torch.device(args.device)
    sample_tensor = torch.from_numpy(sample).to(device)
    mean = sample_tensor.mean(dim=0)
    _, _, components = torch.pca_lowrank(sample_tensor - mean,
                                         q=args.dimensions, niter=4)
    del sample_tensor

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        args.output, mode='w+', dtype=np.float16,
        shape=(*spatial.shape[:-1], args.dimensions))
    for start in range(0, len(spatial), args.chunk_frames):
        stop = min(start + args.chunk_frames, len(spatial))
        values = torch.from_numpy(np.asarray(spatial[start:stop],
                                             dtype=np.float32)).to(device)
        projected = (values - mean) @ components
        output[start:stop] = projected.cpu().numpy().astype(np.float16)
        print(f'{stop}/{len(spatial)}', flush=True)
    output.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
