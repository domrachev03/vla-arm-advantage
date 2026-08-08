#!/usr/bin/env python3
"""Precompute frozen CLIP image features for a LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
from numpy.lib.format import open_memmap
from torchcodec.decoders import VideoDecoder
from transformers import CLIPModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--fluxvla-root', type=Path, required=True)
    parser.add_argument('--clip-path', type=Path, required=True)
    parser.add_argument('--video-keys', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--feature-kind', choices=('global', 'spatial'), default='global',
        help='Store projected global embeddings or a 4x4 grid of frozen '
             'CLIP vision patch tokens.')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def load_parquet_rows(paths: List[Path], columns: List[str]) -> List[Dict]:
    rows: List[Dict] = []
    for path in sorted(paths):
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    sys.path.insert(0, str(args.fluxvla_root))
    from fluxvla.datasets.utils.video_decode import build_lerobot_video_path
    from fluxvla.models.backbones.llms.clip_utils import clip_feature_tensor
    from fluxvla.transforms.transform_images import NormalizeImages, ResizeImages

    root = args.dataset_root.resolve()
    with (root / 'meta' / 'info.json').open(encoding='utf-8') as stream:
        info = json.load(stream)
    frame_rows = load_parquet_rows(
        list((root / 'data').glob('chunk-*/*.parquet')),
        ['episode_index', 'frame_index', 'timestamp'],
    )
    episode_rows = load_parquet_rows(
        list((root / 'meta' / 'episodes').glob('chunk-*/*.parquet')),
        None,
    )
    episodes = {int(row['episode_index']): row for row in episode_rows}
    by_episode: Dict[int, List[tuple[int, int, float]]] = {}
    for global_index, row in enumerate(frame_rows):
        by_episode.setdefault(int(row['episode_index']), []).append(
            (global_index, int(row['frame_index']), float(row['timestamp'])))

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(str(args.clip_path)).to(device).eval()
    model.requires_grad_(False)
    projection_dim = int(model.config.projection_dim)
    vision_dim = int(model.config.vision_config.hidden_size)
    resize = ResizeImages(height=224, width=224,
                          preserve_leading_dims=True)
    normalize = NormalizeImages(
        means=[0.48145466, 0.4578275, 0.40821073],
        stds=[0.26862954, 0.26130258, 0.27577711],
        preserve_leading_dims=True,
        scale_to_unit_interval=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    feature_shape = ((len(frame_rows), len(args.video_keys), projection_dim)
                     if args.feature_kind == 'global' else
                     (len(frame_rows), len(args.video_keys), 16, vision_dim))
    output = open_memmap(
        args.output,
        mode='w+',
        dtype=np.float16,
        shape=feature_shape,
    )

    for episode_index in sorted(by_episode):
        row_pairs = by_episode[episode_index]
        global_indices = np.asarray([pair[0] for pair in row_pairs])
        frame_indices = [pair[1] for pair in row_pairs]
        timestamps = [pair[2] for pair in row_pairs]
        for camera_index, video_key in enumerate(args.video_keys):
            video_path = build_lerobot_video_path(
                root, info, episodes[episode_index], episode_index, video_key)
            decoder = VideoDecoder(
                str(video_path), device='cpu', seek_mode='approximate')
            offset = float(episodes[episode_index].get(
                f'videos/{video_key}/from_timestamp', 0.0))
            average_fps = float(decoder.metadata.average_fps)
            video_frame_indices = [
                round((offset + timestamp) * average_fps)
                for timestamp in timestamps
            ]
            for start in range(0, len(frame_indices), args.batch_size):
                stop = min(start + args.batch_size, len(frame_indices))
                frames = decoder.get_frames_at(
                    indices=video_frame_indices[start:stop]).data.numpy()
                transformed = resize({'images': frames})
                transformed = normalize(transformed)['images']
                pixels = torch.from_numpy(transformed).to(
                    device=device, non_blocking=True)
                with torch.inference_mode(), torch.autocast(
                        'cuda', dtype=torch.bfloat16,
                        enabled=device.type == 'cuda'):
                    if args.feature_kind == 'global':
                        features = clip_feature_tensor(
                            model.get_image_features(
                                pixel_values=pixels.float()))
                    else:
                        hidden = model.vision_model(
                            pixel_values=pixels.float()).last_hidden_state
                        patch_grid = hidden[:, 1:].transpose(1, 2).reshape(
                            hidden.shape[0], vision_dim, 7, 7)
                        features = torch.nn.functional.adaptive_avg_pool2d(
                            patch_grid, (4, 4)).flatten(2).transpose(1, 2)
                output[global_indices[start:stop], camera_index] = (
                    features.float().cpu().numpy().astype(np.float16))
        output.flush()
        print(f'episode {episode_index}: {len(frame_indices)} frames',
              flush=True)

    if not np.isfinite(output).all():
        raise ValueError('precomputed features contain NaN or infinity')
    metadata = {
        'schema_version': 1,
        'dataset_root': str(root),
        'frames': len(frame_rows),
        'video_keys': args.video_keys,
        'feature_kind': args.feature_kind,
        'feature_shape': list(feature_shape[1:]),
        'dtype': 'float16',
        'clip_path': str(args.clip_path.resolve()),
        'output_sha256': sha256_file(args.output),
    }
    sidecar = args.output.with_suffix(args.output.suffix + '.json')
    sidecar.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {args.output} and {sidecar}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
