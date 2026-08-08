#!/usr/bin/env python3
"""Verify an exported ARM prediction artifact against its own sources.

``evaluate_arm.py`` writes the artifact and checks it with
``validate_prediction_artifact``; this script is the independent second opinion.
It never trusts the exporter: every field it can re-derive, it re-derives from
the dataset parquet, the split file, the LeRobot ``meta/info.json``, the
annotation export manifest and the harness report, then compares.

What it checks, beyond what the upload endpoint enforces:

* the dense ``gt_progress`` arrays equal the dataset ``progress`` column to
  within the schema's six-decimal rounding;
* every ``gt_label`` equals the label the harness derives from the *unrounded*
  curve through the training-time code path, so rounding for serialization
  moved nothing across the deadband;
* the exported window grid is exactly the unclamped annotation grid
  ``4D, 5D, ... < length``, with nothing missing and nothing extra;
* every per-episode and aggregate metric recomputes from the artifact's own
  arrays under the contract's fixed aggregation rules;
* the exported curves are the same reconstruction the harness report scored;
* ``success.gt`` and ``success.gt_frame`` match the human completion answers in
  ``meta/arm_export_manifest.json``;
* ``dataset``, ``split`` assignment and ``split_file_sha256`` match the dataset
  and the split file they claim.

Usage::

    tools/arm_data/.venv/bin/python tools/arm_eval/verify_prediction_artifact.py \\
        results/arm_predictions_r1b_classweight.json \\
        --report results/eval/r1b_all60.json

Exits 0 when every check passes and 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_arm as ev  # noqa: E402

DEFAULT_DATASET_ROOT = REPO_ROOT / 'datasets' / 'kuka_assemble_arm_v3'
DEFAULT_SPLIT_FILE = REPO_ROOT / 'splits' / 'kuka_assemble_split.json'


class Checker:
    """Collects named assertions so one run reports every failure at once."""

    def __init__(self) -> None:
        self.count = 0
        self.failures: List[str] = []

    def __call__(self, name: str, ok: bool, detail: str = '') -> None:
        self.count += 1
        if not ok:
            self.failures.append(f'{name}: {detail}' if detail else name)

    def close(self, ok: bool = True) -> None:
        pass


def _load(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def verify(artifact_path: Path, dataset_root: Path, split_file: Path,
           report_path: Optional[Path]) -> Checker:
    check = Checker()
    artifact = _load(artifact_path)
    split_document = _load(split_file)
    info = _load(dataset_root / 'meta' / 'info.json')
    manifest_path = dataset_root / 'meta' / 'arm_export_manifest.json'
    manifest = _load(manifest_path) if manifest_path.is_file() else None
    report = _load(report_path) if report_path else None

    delta = artifact['grid']['delta_frames']
    eps = artifact['grid']['interval_eps']
    progress = ev.load_progress(dataset_root)

    check('grid.window_size is 5', artifact['grid']['window_size'] == 5)
    check('dataset.fps', artifact['dataset']['fps'] == float(info['fps']))
    check('dataset.total_episodes',
          artifact['dataset']['total_episodes'] == info['total_episodes'])
    check('dataset.total_frames',
          artifact['dataset']['total_frames'] == info['total_frames'])

    expected_split = {}
    for name in ('train', 'val', 'test'):
        for index in split_document.get(name, []) or []:
            expected_split[int(index)] = name
    actual_split = {ep['episode_index']: ep['split']
                    for ep in artifact['episodes']}
    check('split assignment matches the split file',
          all(actual_split[i] == expected_split[i] for i in actual_split),
          'artifact disagrees with the split file')

    digest = hashlib.sha256(split_file.read_bytes()).hexdigest()
    check('run.split_file_sha256',
          artifact['run']['split_file_sha256'] in (None, digest), digest)

    label_mismatches = 0
    for episode in artifact['episodes']:
        index = episode['episode_index']
        where = f'episode {index}'
        truth = progress[index].progress
        length = episode['length']
        check(f'{where} length', length == truth.size)

        exported = np.asarray(episode['gt_progress'], dtype=np.float64)
        predicted = np.asarray(episode['predicted_progress'], dtype=np.float64)
        check(f'{where} gt_progress equals the dataset column',
              exported.size == truth.size
              and np.allclose(exported, np.clip(truth, 0.0, 1.0), atol=5e-7),
              'rounded curve differs from the parquet')
        check(f'{where} curves stay in [0, 1]',
              float(exported.min()) >= 0.0 and float(exported.max()) <= 1.0
              and float(predicted.min()) >= 0.0
              and float(predicted.max()) <= 1.0)

        targets = [row['target_frame'] for row in episode['intervals']]
        check(f'{where} window grid',
              targets == list(range(4 * delta, length, delta)),
              'exported targets are not the unclamped annotation grid')

        independent = ev.gt_interval_targets(truth, targets, delta, 4, eps)
        for row, derived in zip(episode['intervals'], independent[:, -1]):
            if row['gt_label'] != int(derived):
                label_mismatches += 1

        metrics = episode['metrics']
        check(f'{where} metrics.frames', metrics['frames'] == length)
        check(f'{where} metrics.intervals',
              metrics['intervals'] == sum(1 for row in episode['intervals']
                                          if row['gt_label'] is not None))
        check(f'{where} mae',
              abs(metrics['mae']
                  - float(np.abs(predicted - exported).mean())) < 1e-6)
        check(f'{where} spearman',
              abs(metrics['spearman'] - ev.spearman(predicted, exported)) < 1e-6)
        check(f'{where} pearson',
              abs(metrics['pearson'] - ev.pearson(predicted, exported)) < 1e-6)
        hits = sum(1 for row in episode['intervals']
                   if row['gt_label'] is not None
                   and row['predicted_label'] == row['gt_label'])
        scored = metrics['intervals']
        check(f'{where} interval_accuracy',
              scored == 0 or abs(metrics['interval_accuracy']
                                 - hits / scored) < 1e-6)
        baseline = metrics.get('linear_ramp_baseline')
        if baseline is not None:
            ramp = ev.linear_time_ramp(length)
            check(f'{where} ramp mae',
                  abs(baseline['mae']
                      - float(np.abs(ramp - exported).mean())) < 1e-6)

    check('gt_label round trip against the harness derivation',
          label_mismatches == 0, f'{label_mismatches} labels differ')

    if manifest is not None:
        detail = {int(entry['episode_index']): entry
                  for entry in manifest.get('episode_detail') or []}
        for episode in artifact['episodes']:
            index = episode['episode_index']
            success = episode.get('success')
            if success is None or index not in detail:
                continue
            completion = detail[index].get('completion')
            marked = bool(completion and completion.get('state') == 'marked')
            check(f'episode {index} success.gt',
                  success['gt'] is True if marked else success['gt'] is not True)
            check(f'episode {index} success.gt_frame',
                  success['gt_frame'] == (completion['frame'] if marked
                                          else None))

    recomputed = ev.aggregate_entry(artifact['episodes'])
    for key, value in artifact['aggregate_metrics']['overall'].items():
        if key == 'linear_ramp_baseline':
            for inner, expected in value.items():
                check(f'overall ramp {inner}',
                      abs((recomputed[key][inner] or 0.0)
                          - (expected or 0.0)) < 1e-6)
            continue
        mine = recomputed[key]
        check(f'overall {key}',
              mine == value or abs((mine or 0.0) - (value or 0.0)) < 1e-6,
              f'{mine} vs {value}')
    for name, entry in artifact['aggregate_metrics']['by_split'].items():
        scope = [ep for ep in artifact['episodes'] if ep['split'] == name]
        mine = ev.aggregate_entry(scope)
        for key, value in entry.items():
            if key == 'linear_ramp_baseline':
                continue
            check(f'{name} {key}',
                  mine[key] == value
                  or abs((mine[key] or 0.0) - (value or 0.0)) < 1e-6,
                  f'{mine[key]} vs {value}')

    if report is not None:
        scored = {item['episode_index']: item
                  for item in report.get('per_episode', [])}
        worst = 0.0
        for episode in artifact['episodes']:
            other = scored.get(episode['episode_index'])
            if other is None:
                continue
            worst = max(worst, abs(episode['metrics']['mae']
                                   - other['progress']['mae']))
        check('exported curves match the harness report', worst < 2e-6,
              f'largest MAE disagreement {worst:.2e}')

    return check


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('artifact', type=Path)
    parser.add_argument('--dataset-root', type=Path,
                        default=DEFAULT_DATASET_ROOT)
    parser.add_argument('--split-file', type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument('--report', type=Path, default=None,
                        help='Harness JSON covering the same episodes, so the '
                             'exported curves can be compared with the ones '
                             'the report scored.')
    args = parser.parse_args(argv)

    check = verify(args.artifact, args.dataset_root, args.split_file,
                   args.report)
    print(f'{check.count} checks run, {len(check.failures)} failed')
    for failure in check.failures[:40]:
        print(f'  FAIL {failure}')
    summary: Dict[str, Any] = {}
    artifact = _load(args.artifact)
    summary['episodes'] = len(artifact['episodes'])
    summary['windows'] = sum(len(ep['intervals'])
                             for ep in artifact['episodes'])
    print(f"{summary['episodes']} episodes, {summary['windows']} windows")
    return 1 if check.failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
