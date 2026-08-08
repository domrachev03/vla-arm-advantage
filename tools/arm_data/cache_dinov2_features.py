#!/usr/bin/env python3
"""Cache DINOv2 CLS features from LeRobot camera videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prepare_frame(frame: np.ndarray) -> np.ndarray:
    """Match the DINOv2 256-short-side, 224-center-crop preprocessing."""
    height, width = frame.shape[:2]
    scale = 256.0 / min(height, width)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)),
                         interpolation=cv2.INTER_CUBIC)
    top = (resized.shape[0] - 224) // 2
    left = (resized.shape[1] - 224) // 2
    crop = resized[top:top + 224, left:left + 224]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spatial-output', type=Path)
    parser.add_argument('--model', default='facebook/dinov2-base')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--expected-frames', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    hidden = int(model.config.hidden_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        args.output, mode='w+', dtype=np.float16,
        shape=(args.expected_frames, len(args.videos), hidden))
    spatial_output = None
    if args.spatial_output is not None:
        args.spatial_output.parent.mkdir(parents=True, exist_ok=True)
        spatial_output = np.lib.format.open_memmap(
            args.spatial_output, mode='w+', dtype=np.float16,
            shape=(args.expected_frames, len(args.videos), 16, hidden))
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    for camera, video in enumerate(args.videos):
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f'cannot open {video}')
        decoded = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if decoded != args.expected_frames:
            raise ValueError(f'{video}: expected {args.expected_frames} frames, '
                             f'video reports {decoded}')
        index = 0
        while index < args.expected_frames:
            frames = []
            for _ in range(min(args.batch_size, args.expected_frames - index)):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'{video}: decode stopped at frame {index}')
                frames.append(prepare_frame(frame))
            pixels = torch.from_numpy(np.stack(frames)).to(device)
            pixels = pixels.permute(0, 3, 1, 2).float().div_(255.0)
            pixels = (pixels - mean) / std
            with torch.inference_mode(), torch.autocast(
                    device_type='cuda', dtype=torch.float16):
                tokens = model(pixel_values=pixels).last_hidden_state
                cls = tokens[:, 0]
            stop = index + len(frames)
            output[index:stop, camera] = cls.float().cpu().numpy().astype(
                np.float16)
            if spatial_output is not None:
                patches = tokens[:, 1:].reshape(-1, 16, 16, hidden)
                patches = patches.permute(0, 3, 1, 2)
                patches = F.adaptive_avg_pool2d(patches, (4, 4))
                patches = patches.permute(0, 2, 3, 1).reshape(
                    -1, 16, hidden)
                spatial_output[index:stop, camera] = (
                    patches.float().cpu().numpy().astype(np.float16))
            index = stop
            if index % 1024 < args.batch_size or index == args.expected_frames:
                print(f'camera {camera + 1}/{len(args.videos)}: '
                      f'{index}/{args.expected_frames}', flush=True)
        capture.release()
        output.flush()
        if spatial_output is not None:
            spatial_output.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
