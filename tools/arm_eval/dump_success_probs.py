#!/usr/bin/env python3
"""Dump the ARM success head's per-frame probability for one split.

``evaluate_arm.py`` scores the success head at a single operating threshold and
reports the result. Calibrating that threshold with it costs one full inference
pass per candidate value, which is why the sweep so far carries only a handful
of hand-picked points. This tool runs the model once, writes every window's
success probability next to its ground-truth label, and lets the threshold be
swept afterwards at no GPU cost.

The predictions come from the same call the harness makes -
``progress_reconstruction.run_strided_episode_inference`` via
``evaluate_arm.run_episode`` - and the labels from ``gt_success_targets``, so a
threshold chosen here reproduces exactly under
``evaluate_arm.py --success-threshold``. That equivalence is worth checking once
per model rather than assuming: see ``--verify-threshold``.

Output is a JSON document:

    {
      "provenance": {...},
      "episodes": [
        {"episode_index": 3, "frames": 868, "marked_completion": false,
         "local_index": [...], "cls_prob": [...], "gt": [...]}
      ],
      "sweep": [{"threshold": 0.05, "f1": ..., "precision": ..., ...}]
    }

The sweep block is computed here so the common case needs no post-processing,
and it carries the same ``excluding_unmarked_completion_episodes`` split the
harness reports, because on this dataset the two numbers differ by a lot.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_arm as ea  # noqa: E402


def sweep_thresholds(episodes: Sequence[Mapping[str, Any]],
                     thresholds: Sequence[float],
                     unmarked: Sequence[int]) -> List[Dict[str, Any]]:
    """Score every threshold on the pooled frames, with and without unmarked."""
    unmarked_set = {int(index) for index in unmarked}
    probs = np.concatenate([np.asarray(e['cls_prob'], dtype=np.float64)
                            for e in episodes])
    truth = np.concatenate([np.asarray(e['gt'], dtype=np.int64)
                            for e in episodes])
    keep = np.concatenate([
        np.full(len(e['gt']), int(e['episode_index']) not in unmarked_set,
                dtype=bool) for e in episodes])

    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        predicted = (probs >= threshold).astype(np.int64)
        row = ea.binary_report(truth, predicted)
        row['threshold'] = ea._round(float(threshold))
        row['excluding_unmarked_completion_episodes'] = {
            'episodes_excluded': sorted(unmarked_set & {
                int(e['episode_index']) for e in episodes}),
            **ea.binary_report(truth[keep], predicted[keep]),
        }
        row['per_episode'] = {}
        offset = 0
        for episode in episodes:
            size = len(episode['gt'])
            chunk = slice(offset, offset + size)
            row['per_episode'][str(episode['episode_index'])] = (
                ea.binary_report(truth[chunk], predicted[chunk])['confusion'])
            offset += size
        rows.append(row)
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ckpt-path', type=Path, required=True)
    parser.add_argument('--split-file', type=Path,
                        default=ea.DEFAULT_SPLIT_FILE)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--dataset-root', type=Path,
                        default=ea.DEFAULT_DATASET_ROOT)
    parser.add_argument('--fluxvla-root', type=Path,
                        default=ea.DEFAULT_FLUXVLA_ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dataset-idx', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1,
                        help='Window stride; 1 scores every frame, which is '
                             'what the bar is defined over.')
    parser.add_argument('--success-eps', type=float, default=None,
                        help='Override the ground-truth criterion '
                             'progress >= 1 - eps. Defaults to the model '
                             "config's value; changing it changes the metric, "
                             'not the model.')
    parser.add_argument('--thresholds', type=str,
                        default='0.02,0.05,0.10,0.15,0.20,0.25,0.30,0.35,'
                                '0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,'
                                '0.80,0.85,0.90,0.95,0.98')
    parser.add_argument('--verify-threshold', type=float, default=None,
                        help='Also print the pooled confusion at this '
                             'threshold, for comparison against an '
                             'evaluate_arm.py report at the same value.')
    parser.add_argument('--no-progress-bar', action='store_true')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = datetime.now(timezone.utc)

    split_document = ea._read_json(args.split_file)
    episode_indices, _ = ea.resolve_split_selection(
        split_document, args.split, args.split_file)
    unmarked = [int(i) for i in split_document.get('totals', {}).get(
        'without_marked_completion_episodes', [])]

    all_progress = ea.load_progress(args.dataset_root)
    reconstruction = ea.load_progress_reconstruction(args.fluxvla_root)
    cfg, dataset, collator, model, load_info = ea.build_model_and_dataset(
        config_path=args.config, ckpt_path=args.ckpt_path, device=args.device,
        fluxvla_root=args.fluxvla_root)

    success_eps = args.success_eps
    if success_eps is None:
        success_eps = float(getattr(model, 'success_eps',
                                    ea.DEFAULT_SUCCESS_EPS))

    episodes: List[Dict[str, Any]] = []
    for index in episode_indices:
        episode = all_progress[index]
        ep_start, ep_end = ea.episode_bounds(dataset, args.dataset_idx, index)
        record = ea.run_episode(
            reconstruction_module=reconstruction, model=model,
            dataset=dataset, collator=collator, episode=episode,
            ep_start=ep_start, ep_end=ep_end, stride=args.stride,
            recon_stride=args.stride, device=args.device,
            success_threshold=0.5, show_progress=not args.no_progress_bar)
        local = [int(item['local_index']) for item in record.keyframes]
        episodes.append({
            'episode_index': index,
            'frames': int(episode.length),
            'marked_completion': index not in unmarked,
            'local_index': local,
            'cls_prob': [float(item['cls_prob']) for item in record.keyframes],
            'gt': ea.gt_success_targets(record.progress, local,
                                        success_eps).tolist(),
        })

    thresholds = [float(t) for t in args.thresholds.split(',') if t.strip()]
    document = {
        'schema_version': 1,
        'provenance': {
            'tool': 'tools/arm_eval/dump_success_probs.py',
            'config_path': str(args.config),
            'checkpoint_path': str(args.ckpt_path),
            'checkpoint': ea._file_digest(args.ckpt_path),
            'split_file': str(args.split_file),
            'split': args.split,
            'episodes': episode_indices,
            'stride': args.stride,
            'success_eps': success_eps,
            'gt_criterion': f'progress >= 1 - {success_eps}',
            'unmarked_completion_episodes': unmarked,
            'checkpoint_load': load_info,
            'timestamp': started.isoformat(),
            'command': ' '.join(sys.argv),
        },
        'episodes': episodes,
        'sweep': sweep_thresholds(episodes, thresholds, unmarked),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + '\n')

    print(f'{"thr":>6} {"F1":>9} {"P":>9} {"R":>9} {"FP":>5} {"FN":>5} '
          f'{"F1_excl":>9}')
    for row in document['sweep']:
        excl = row['excluding_unmarked_completion_episodes']
        print(f'{row["threshold"]:>6} {row["f1"]:9.6f} {row["precision"]:9.6f} '
              f'{row["recall"]:9.6f} {row["confusion"]["false_positive"]:5d} '
              f'{row["confusion"]["false_negative"]:5d} {excl["f1"]:9.6f}')
    if args.verify_threshold is not None:
        row = sweep_thresholds(episodes, [args.verify_threshold], unmarked)[0]
        print(f'verify @ {args.verify_threshold}: {row["confusion"]} '
              f'f1={row["f1"]}')
    print(f'written to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
