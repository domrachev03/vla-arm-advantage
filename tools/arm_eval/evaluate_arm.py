#!/usr/bin/env python3
"""Evaluate an ARM reward-model checkpoint against the amended success bar.

The harness takes a checkpoint, an mmengine config, a split file and a split
name, runs strided per-episode inference, and writes a single JSON report.

What it measures
----------------

* **Interval head** — 3-class accuracy, macro-F1, macro recall (balanced
  accuracy) and per-class precision/recall/F1 with raw support counts over
  ``{-1, 0, +1}``, plus the raw-count confusion matrix. The same block is
  emitted a second time restricted to the episodes that actually contain a
  regression, because the ``-1`` class is roughly 0.3% of frame-steps and lives
  in 4 of 60 episodes, so the pooled numbers say almost nothing about it.
* **Success head** — precision/recall/F1 at an explicit operating threshold
  against the ground-truth criterion ``progress >= 1 - success_eps``. Reported
  both over all episodes and excluding the episodes that reach progress 1.0
  without an annotator-marked completion, whose success labels are weaker.
* **Reconstructed progress** — the dense curve produced by FluxVLA's shared
  reconstruction (``tools/arm_awbc/progress_reconstruction.py``), scored per
  episode with Spearman, Pearson and MAE against the annotated progress, and
  aggregated with a frame-weighted MAE.

Baselines
---------

Both trivial predictors are computed on the same split that is being evaluated,
so every model number carries its margin:

* **always-predict-+1** for the interval head, which already scores about 0.86
  overall accuracy on this dataset;
* **the linear time ramp** ``frame_index / (length - 1)`` for the progress
  curve, which already reaches Spearman 0.994+ on every split. The MAE
  pass/fail is a strict comparison against this baseline computed on the split
  under evaluation, never against a hard-coded constant.

Strides
-------

``--stride`` selects the windows the interval and success heads are scored on
and defaults to 1, every window, which is the set the training objective and
the T1.2 label statistics are defined over. Coarser strides thin the ``-1``
class fast: on val, stride 1 leaves 312 regressive intervals and stride 30
leaves 12, so the harness warns below
:data:`MIN_REGRESSIVE_SUPPORT`. ``--recon-stride`` is the keyframe spacing the
progress reconstruction consumes and defaults to 30, one keyframe per second,
matching the ARM inference and AW-BC precompute scripts. When it is a multiple
of ``--stride`` the reconstruction keyframes are subsampled from the metric
pass rather than inferred a second time.

Ground-truth derivation
-----------------------

Interval targets are derived exactly as the training-time dataset derives them.
See :func:`causal_window_indices` and :func:`interval_labels` for the mirrored
FluxVLA sources; success targets mirror
``ARMRewardModel._build_success_targets``.

The four hyperparameters that define every label -- ``frame_gap``,
``n_obs_steps``, ``interval_eps``, ``success_eps`` -- are read off the
constructed dataset and model rather than re-parsed from the config, so the
ground truth cannot drift from what the checkpoint was trained against. Only
``--baselines-only``, which builds neither object, falls back to the config.

Episode selection is likewise single-sourced. The dataset is built unfiltered
and verified by :func:`assert_unfiltered_dataset`, because inference addresses
rows by global parquet index; which episodes are scored comes from
``--split-file``/``--split`` alone.

Model loading and inference reuse ``scripts/infer_arm_progress.py`` and
``tools/arm_awbc/progress_reconstruction.py`` from the FluxVLA checkout rather
than reimplementing them.

Usage::

    python tools/arm_eval/evaluate_arm.py \
        --config FluxVLA/configs/arm/arm_clip_kuka_assemble.py \
        --ckpt-path work_dirs/arm_kuka_assemble/checkpoint.pt \
        --split-file splits/kuka_assemble_split.json \
        --split val \
        --output analysis/arm_eval_val.json

``--baselines-only`` drops the checkpoint and config requirement and emits the
ground-truth label statistics and both baselines alone, which is the cheapest
way to sanity-check the split wiring before a checkpoint exists.

The process exits 0 when every condition of the bar passes and 1 when any of
them fails, so a run can gate a promotion without parsing the JSON.

Environment
-----------

The model path needs the FluxVLA training environment (mmengine, transformers,
a CLIP checkpoint). ``--baselines-only`` and the unit tests need only numpy,
pyarrow, torch and tqdm, so they run in ``tools/arm_data/.venv``::

    tools/arm_data/.venv/bin/python tools/arm_eval/evaluate_arm.py \
        --baselines-only --split val
    tools/arm_data/.venv/bin/python -m unittest discover \
        -s tools/arm_eval/tests
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (Any, Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# FluxVLA is a shared framework checkout that sits beside this experiment
# directory, not inside it.
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_FLUXVLA_ROOT = WORKSPACE_ROOT / 'FluxVLA'
DEFAULT_DATASET_ROOT = REPO_ROOT / 'datasets' / 'kuka_assemble_arm_v3'
DEFAULT_SPLIT_FILE = REPO_ROOT / 'splits' / 'kuka_assemble_split.json'

SCHEMA_VERSION = 1
LABELS: Tuple[int, int, int] = (-1, 0, 1)
LABEL_NAMES = {-1: 'regressive', 0: 'stagnant', 1: 'progressive'}

# Fallbacks for --baselines-only, where no dataset and no model exist to read
# the real values off. Whenever a checkpoint is evaluated these are unused: the
# four label-defining hyperparameters are taken from the constructed dataset and
# model themselves, see _resolve_hyperparameters. DEFAULT_INTERVAL_EPS is the
# T1.2 analysis cell (frame_gap 30, interval_eps 1e-2) rather than ARMDataset's
# own 1e-3 default, which is why it must never reach a model run.
DEFAULT_N_OBS_STEPS = 4
DEFAULT_FRAME_GAP = 30
DEFAULT_INTERVAL_EPS = 1e-2
DEFAULT_SUCCESS_EPS = 1e-3
DEFAULT_SUCCESS_THRESHOLD = 0.5
#: Dataset-config keys that narrow the sampled rows. The harness addresses rows
#: by global parquet index, so it strips them and then verifies the result.
EPISODE_FILTER_KEYS: Tuple[str, ...] = ('episode_indices',
                                        'train_episode_fraction',
                                        'repeat_to_full_length')
# Interval and success metrics default to every window, which is the set the
# training objective and the T1.2 label statistics are defined over, and the
# only setting under which the -1 support is large enough to read. Progress
# reconstruction defaults to a 1 s keyframe cadence.
DEFAULT_STRIDE = 1
DEFAULT_RECON_STRIDE = 30
#: Below this many regressive intervals, -1 recall is a coin flip driven by a
#: handful of labels and is reported with a warning.
MIN_REGRESSIVE_SUPPORT = 50

# The amended success bar. Every entry is checked on the evaluated split and
# reported individually in summary.checks.
BAR = {
    'interval_accuracy': 0.75,
    'interval_macro_f1': 0.55,
    'interval_regressive_recall': 0.0,  # strictly greater than
    'success_f1': 0.90,
    'progress_spearman': 0.85,  # sanity floor only
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    """Round for JSON output, mapping non-finite values to ``None``."""
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _float_stats(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """min/max/mean/median/std over the defined entries of ``values``."""
    defined = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not defined:
        return {'n': len(values), 'n_defined': 0, 'min': None, 'max': None,
                'mean': None, 'median': None, 'std': None}
    return {
        'n': len(values),
        'n_defined': len(defined),
        'min': _round(min(defined)),
        'max': _round(max(defined)),
        'mean': _round(statistics.fmean(defined)),
        'median': _round(statistics.median(defined)),
        'std': _round(statistics.pstdev(defined)) if len(defined) > 1 else 0.0,
    }


def _git_sha(path: Path) -> Dict[str, Any]:
    """Return the HEAD SHA and dirty flag of the repository containing ``path``."""
    def _run(args: List[str]) -> Optional[str]:
        try:
            out = subprocess.run(args, cwd=str(path), capture_output=True,
                                 text=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    sha = _run(['git', 'rev-parse', 'HEAD'])
    if sha is None:
        return {'sha': None, 'dirty': None}
    status = _run(['git', 'status', '--porcelain'])
    return {'sha': sha, 'dirty': bool(status) if status is not None else None}


def _file_digest(path: Optional[Path]) -> Dict[str, Any]:
    """Size and SHA-256 of a file, so a report names one exact checkpoint."""
    if path is None:
        return {'sha256': None, 'bytes': None}
    path = Path(path)
    if not path.is_file():
        return {'sha256': None, 'bytes': None}
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}


# --------------------------------------------------------------------------- #
# Ground truth: progress, causal windows, interval labels
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EpisodeProgress:
    """The dense annotated ``progress`` column of one episode."""

    index: int
    progress: np.ndarray

    @property
    def length(self) -> int:
        return int(self.progress.size)


def load_progress(root: Path) -> Dict[int, EpisodeProgress]:
    """Read the dense per-frame ``progress`` column for every episode.

    Reads the parquet directly rather than through ``ARMDataset`` so that the
    ground truth, the baselines and the unit test do not depend on video
    decoding or on a CLIP checkpoint being present.
    """
    import pyarrow.parquet as pq

    data_files = sorted((root / 'data').rglob('*.parquet'))
    if not data_files:
        raise FileNotFoundError(f'no data parquet under {root}')
    table = pq.read_table(data_files,
                          columns=['episode_index', 'frame_index', 'progress'])
    episode_index = np.asarray(table.column('episode_index'), dtype=np.int64)
    frame_index = np.asarray(table.column('frame_index'), dtype=np.int64)
    progress = np.asarray(table.column('progress'), dtype=np.float64)
    if not np.isfinite(progress).all():
        raise ValueError('progress column contains non-finite values')

    episodes: Dict[int, EpisodeProgress] = {}
    for index in np.unique(episode_index):
        mask = episode_index == index
        frames = frame_index[mask]
        expected = np.arange(frames.size, dtype=np.int64)
        if not np.array_equal(frames, expected):
            raise ValueError(f'episode {int(index)} rows are not stored in '
                             'frame order 0..length-1')
        episodes[int(index)] = EpisodeProgress(index=int(index),
                                               progress=progress[mask])
    return episodes


def causal_window_indices(length: int, frame_gap: int,
                          n_obs_steps: int) -> np.ndarray:
    """Build the causal window of every frame of one episode.

    Mirrors ``FluxVLA/fluxvla/datasets/arm_dataset.py`` lines 88-96
    (``ARMDataset._compute_causal_indices``): for ``step`` running from
    ``n_obs_steps`` down to ``0`` the window entry is
    ``clamp(frame_idx - step * frame_gap, ep_start, ep_end - 1)``. FluxVLA works
    in global parquet row indices; because an episode occupies a contiguous row
    range that is identical to working in episode-local indices clamped to
    ``[0, length - 1]``.

    Returns an array of shape ``(length, n_obs_steps + 1)``.
    """
    if length < 1:
        raise ValueError('length must be >= 1')
    steps = np.arange(n_obs_steps, -1, -1, dtype=np.int64)
    raw = (np.arange(length, dtype=np.int64)[:, None]
           - steps[None, :] * int(frame_gap))
    return np.clip(raw, 0, length - 1)


def interval_labels(deltas: np.ndarray, interval_eps: float) -> np.ndarray:
    """Map progress deltas to tri-state labels.

    Mirrors ``FluxVLA/fluxvla/datasets/arm_dataset.py`` lines 98-105
    (``ARMDataset._compute_interval_targets_from_progress``): strictly
    ``delta > eps -> +1``, strictly ``delta < -eps -> -1``, otherwise ``0``.
    """
    labels = np.zeros_like(deltas, dtype=np.int64)
    labels[deltas > interval_eps] = 1
    labels[deltas < -interval_eps] = -1
    return labels


def gt_interval_targets(progress: np.ndarray, local_indices: Sequence[int],
                        frame_gap: int, n_obs_steps: int,
                        interval_eps: float) -> np.ndarray:
    """Ground-truth interval targets for the given episode-local frame indices.

    This is the composition of :func:`causal_window_indices` and
    :func:`interval_labels`, i.e. exactly what ``ARMDataset.__getitem__``
    (lines 120-167) hands the interval head as ``interval_targets``.

    Returns an array of shape ``(len(local_indices), n_obs_steps)``.
    """
    windows = causal_window_indices(int(progress.size), frame_gap, n_obs_steps)
    selected = windows[np.asarray(local_indices, dtype=np.int64)]
    values = np.asarray(progress, dtype=np.float64)[selected]
    return interval_labels(values[:, 1:] - values[:, :-1], interval_eps)


def gt_success_targets(progress: np.ndarray, local_indices: Sequence[int],
                       success_eps: float) -> np.ndarray:
    """Binary success targets at the given frames.

    Mirrors ``ARMRewardModel._build_success_targets``
    (``FluxVLA/fluxvla/models/vlas/arm_reward_model.py`` lines 199-201):
    ``progress >= 1 - success_eps`` at the current frame of the window, which
    ``ARMDataset.__getitem__`` line 164 sets to ``progress_seq[n_obs_steps]``,
    the unclamped current frame.
    """
    values = np.asarray(progress, dtype=np.float64)[
        np.asarray(local_indices, dtype=np.int64)]
    return (values >= (1.0 - success_eps)).astype(np.int64)


def episode_contains_regression(progress: np.ndarray,
                                epsilon: float = 0.0) -> bool:
    """Whether the annotated progress of an episode ever decreases."""
    if progress.size < 2:
        return False
    return bool((np.diff(np.asarray(progress, dtype=np.float64))
                 < -abs(epsilon)).any())


def linear_time_ramp(length: int) -> np.ndarray:
    """``frame_index / (length - 1)``, the trivial progress predictor."""
    if length < 1:
        raise ValueError('length must be >= 1')
    if length == 1:
        return np.zeros(1, dtype=np.float64)
    return np.arange(length, dtype=np.float64) / (length - 1)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray,
                     labels: Sequence[int] = LABELS) -> np.ndarray:
    """Raw-count confusion matrix, rows = true label, columns = predicted."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.size != y_pred.size:
        raise ValueError(f'size mismatch: {y_true.size} vs {y_pred.size}')
    index = {int(label): position for position, label in enumerate(labels)}
    unknown = ({int(v) for v in np.unique(y_true)}
               | {int(v) for v in np.unique(y_pred)}) - set(index)
    if unknown:
        raise ValueError(f'labels outside {tuple(labels)}: {sorted(unknown)}')
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    if y_true.size:
        rows = np.array([index[int(v)] for v in y_true], dtype=np.int64)
        cols = np.array([index[int(v)] for v in y_pred], dtype=np.int64)
        np.add.at(matrix, (rows, cols), 1)
    return matrix


def interval_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Full 3-class report for the interval head.

    ``macro_f1`` averages over all three labels, scoring an absent or never
    predicted class as 0. That is the conservative reading of the bar and the
    one that makes an always-+1 predictor fail. ``macro_f1_supported`` averages
    only over the classes that actually occur in ``y_true``, and is reported
    alongside so a reader can tell the two apart.
    """
    matrix = confusion_counts(y_true, y_pred)
    total = int(matrix.sum())
    correct = int(np.trace(matrix))

    per_class: Dict[str, Any] = {}
    f1_scores: List[float] = []
    recalls: List[float] = []
    supported_f1: List[float] = []
    for position, label in enumerate(LABELS):
        true_positive = int(matrix[position, position])
        support = int(matrix[position].sum())
        predicted = int(matrix[:, position].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        denominator = precision + recall
        f1 = 2 * precision * recall / denominator if denominator else 0.0
        per_class[str(label)] = {
            'name': LABEL_NAMES[label],
            'precision': _round(precision),
            'recall': _round(recall),
            'f1': _round(f1),
            'support': support,
            'predicted': predicted,
            'true_positive': true_positive,
        }
        f1_scores.append(f1)
        recalls.append(recall)
        if support:
            supported_f1.append(f1)

    return {
        'intervals': total,
        'accuracy': _round(correct / total if total else 0.0),
        'macro_f1': _round(statistics.fmean(f1_scores)),
        'macro_f1_supported': (_round(statistics.fmean(supported_f1))
                               if supported_f1 else None),
        'macro_recall': _round(statistics.fmean(recalls)),
        'per_class': per_class,
        'confusion_matrix': {
            'labels': list(LABELS),
            'rows': 'true',
            'columns': 'predicted',
            'counts': matrix.tolist(),
        },
    }


def binary_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Precision/recall/F1 for a binary head, positive class = 1."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.size != y_pred.size:
        raise ValueError(f'size mismatch: {y_true.size} vs {y_pred.size}')
    true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
    true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
    predicted = true_positive + false_positive
    support = true_positive + false_negative
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / support if support else 0.0
    denominator = precision + recall
    f1 = 2 * precision * recall / denominator if denominator else 0.0
    total = y_true.size
    return {
        'samples': int(total),
        'precision': _round(precision),
        'recall': _round(recall),
        'f1': _round(f1),
        'accuracy': _round((true_positive + true_negative) / total
                           if total else 0.0),
        'support_positive': support,
        'support_negative': false_positive + true_negative,
        'confusion': {
            'true_positive': true_positive,
            'false_positive': false_positive,
            'false_negative': false_negative,
            'true_negative': true_negative,
        },
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties resolved to their average, as Spearman requires."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    ordered = values[order]
    start = 0
    for stop in range(1, ordered.size + 1):
        if stop == ordered.size or ordered[stop] != ordered[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop
    return ranks


def pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Pearson correlation, ``None`` when either input is constant."""
    a = np.asarray(a, dtype=np.float64) - np.mean(a)
    b = np.asarray(b, dtype=np.float64) - np.mean(b)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return None
    return float(a @ b / denominator)


def spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Spearman rank correlation, ``None`` when either input is constant."""
    return pearson(average_ranks(a), average_ranks(b))


def curve_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
    """Spearman, Pearson, MAE and max absolute error of one progress curve."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f'shape mismatch: {pred.shape} vs {gt.shape}')
    residual = np.abs(pred - gt)
    return {
        'frames': int(gt.size),
        'spearman': _round(spearman(pred, gt)),
        'pearson': _round(pearson(pred, gt)),
        'mae': _round(float(residual.mean())),
        'max_abs_error': _round(float(residual.max())),
    }


def aggregate_curve(per_episode: Sequence[Mapping[str, Any]],
                    residuals: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Aggregate per-episode curve metrics.

    ``frame_weighted_mae`` is the mean absolute error over every frame of the
    split, computed from the concatenated residuals rather than from rounded
    per-episode means, and it is the quantity the amended bar compares against
    the linear ramp.
    """
    pooled = (np.concatenate([np.asarray(r, dtype=np.float64)
                              for r in residuals])
              if residuals else np.zeros(0, dtype=np.float64))
    return {
        'episodes': len(per_episode),
        'frames': int(pooled.size),
        'spearman': _float_stats([item['spearman'] for item in per_episode]),
        'pearson': _float_stats([item['pearson'] for item in per_episode]),
        'mae': _float_stats([item['mae'] for item in per_episode]),
        'max_abs_error':
        _float_stats([item['max_abs_error'] for item in per_episode]),
        'frame_weighted_mae': (_round(float(pooled.mean()))
                               if pooled.size else None),
    }


# --------------------------------------------------------------------------- #
# Per-episode inference records
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeRecord:
    """Everything the report needs about one episode.

    ``keyframes`` holds the records returned by
    ``tools/arm_awbc/progress_reconstruction.run_strided_episode_inference``
    for the metric stride; ``recon_keyframes`` holds the records the progress
    reconstruction consumes, which are the same objects unless a separate
    reconstruction stride was requested.
    """

    index: int
    progress: np.ndarray
    keyframes: List[Dict[str, Any]] = field(default_factory=list)
    recon_keyframes: Optional[List[Dict[str, Any]]] = None
    reconstructed: Optional[np.ndarray] = None

    @property
    def length(self) -> int:
        return int(self.progress.size)


def apply_success_threshold(keyframes: Iterable[Mapping[str, Any]],
                            threshold: float) -> List[Dict[str, Any]]:
    """Re-derive ``cls_prediction`` from ``cls_prob`` at the given threshold.

    ``run_strided_episode_inference`` hard-codes 0.5 (line 157 of
    ``progress_reconstruction.py``). Rewriting the field here makes the
    operating threshold explicit and propagates it into
    ``build_cumulative_progress``, which anchors the curve on the first
    ``cls_prediction == 1`` keyframe.
    """
    updated: List[Dict[str, Any]] = []
    for record in keyframes:
        item = dict(record)
        item['cls_prediction'] = int(float(item['cls_prob']) >= threshold)
        updated.append(item)
    return updated


# --------------------------------------------------------------------------- #
# Report assembly (pure: no model, no dataset)
# --------------------------------------------------------------------------- #
def _stack_interval_arrays(
    records: Sequence[EpisodeRecord],
    frame_gap: int,
    n_obs_steps: int,
    interval_eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten ground-truth and predicted interval labels across episodes.

    Returns ``(y_true, y_pred, y_true_last, y_pred_last)``. The ``_last``
    arrays keep only the final interval of each causal window, which is the one
    the progress reconstruction consumes as the step delta.
    """
    true_all: List[np.ndarray] = []
    pred_all: List[np.ndarray] = []
    true_last: List[np.ndarray] = []
    pred_last: List[np.ndarray] = []
    for record in records:
        if not record.keyframes:
            continue
        local = [int(item['local_index']) for item in record.keyframes]
        targets = gt_interval_targets(record.progress, local, frame_gap,
                                      n_obs_steps, interval_eps)
        predictions = np.asarray(
            [item['interval_predictions'] for item in record.keyframes],
            dtype=np.int64)
        if predictions.shape != targets.shape:
            raise ValueError(
                f'episode {record.index}: interval prediction shape '
                f'{predictions.shape} does not match target shape '
                f'{targets.shape}; check n_obs_steps in the config')
        true_all.append(targets.ravel())
        pred_all.append(predictions.ravel())
        true_last.append(targets[:, -1])
        pred_last.append(predictions[:, -1])

    def _cat(chunks: List[np.ndarray]) -> np.ndarray:
        return (np.concatenate(chunks) if chunks
                else np.zeros(0, dtype=np.int64))

    return _cat(true_all), _cat(pred_all), _cat(true_last), _cat(pred_last)


def _interval_block(records: Sequence[EpisodeRecord], frame_gap: int,
                    n_obs_steps: int, interval_eps: float) -> Dict[str, Any]:
    y_true, y_pred, last_true, last_pred = _stack_interval_arrays(
        records, frame_gap, n_obs_steps, interval_eps)
    block = interval_report(y_true, y_pred)
    block['windows'] = sum(len(r.keyframes) for r in records)
    block['episodes'] = len(records)
    # The reconstruction consumes only the last interval of the window, so its
    # accuracy is tracked separately from the pooled training-time objective.
    block['last_interval_only'] = interval_report(last_true, last_pred)
    return block


def _always_progressive_interval_block(
    records: Sequence[EpisodeRecord],
    frame_gap: int,
    n_obs_steps: int,
    interval_eps: float,
) -> Dict[str, Any]:
    y_true, _, last_true, _ = _stack_interval_arrays(records, frame_gap,
                                                     n_obs_steps, interval_eps)
    block = interval_report(y_true, np.ones_like(y_true))
    block['windows'] = sum(len(r.keyframes) for r in records)
    block['episodes'] = len(records)
    block['last_interval_only'] = interval_report(last_true,
                                                  np.ones_like(last_true))
    return block


def gt_label_stats(records: Sequence[EpisodeRecord], frame_gap: int,
                   n_obs_steps: int, interval_eps: float, success_eps: float,
                   stride: int) -> Dict[str, Any]:
    """Ground-truth interval and success label counts, no model involved.

    Windows are taken every ``stride`` frames plus the last frame of each
    episode, which is the same keyframe set the model path evaluates, so the
    counts here are directly comparable to the supports in the model report.
    """
    interval_chunks: List[np.ndarray] = []
    success_chunks: List[np.ndarray] = []
    windows = 0
    for record in records:
        local = list(range(0, record.length, max(1, stride)))
        if record.length and (record.length - 1) not in local:
            local.append(record.length - 1)
        windows += len(local)
        interval_chunks.append(
            gt_interval_targets(record.progress, local, frame_gap,
                                n_obs_steps, interval_eps))
        success_chunks.append(
            gt_success_targets(record.progress, local, success_eps))
    if not interval_chunks:
        return {'windows': 0, 'intervals': 0, 'counts': {}, 'fractions': {}}
    labels = np.concatenate([chunk.ravel() for chunk in interval_chunks])
    last = np.concatenate([chunk[:, -1] for chunk in interval_chunks])
    success = np.concatenate(success_chunks)
    total = int(labels.size)
    return {
        'stride': int(max(1, stride)),
        'windows': windows,
        'intervals': total,
        'success_positive': int(success.sum()),
        'success_negative': int(success.size - success.sum()),
        'counts': {str(label): int((labels == label).sum())
                   for label in LABELS},
        'fractions': {str(label): _round(float((labels == label).mean()))
                      for label in LABELS},
        'last_interval_counts': {str(label): int((last == label).sum())
                                 for label in LABELS},
        'episodes_with_regressive_label': sorted(
            record.index for record, chunk in zip(records, interval_chunks)
            if bool((chunk == -1).any())),
    }


def _success_block(records: Sequence[EpisodeRecord], success_eps: float,
                   threshold: float) -> Dict[str, Any]:
    true_chunks: List[np.ndarray] = []
    pred_chunks: List[np.ndarray] = []
    for record in records:
        if not record.keyframes:
            continue
        local = [int(item['local_index']) for item in record.keyframes]
        true_chunks.append(gt_success_targets(record.progress, local,
                                              success_eps))
        pred_chunks.append(np.asarray(
            [int(item['cls_prediction']) for item in record.keyframes],
            dtype=np.int64))
    y_true = (np.concatenate(true_chunks) if true_chunks
              else np.zeros(0, dtype=np.int64))
    y_pred = (np.concatenate(pred_chunks) if pred_chunks
              else np.zeros(0, dtype=np.int64))
    block = binary_report(y_true, y_pred)
    block['threshold'] = _round(threshold)
    block['success_eps'] = success_eps
    block['gt_criterion'] = f'progress >= 1 - {success_eps}'
    block['episodes'] = len(records)
    return block


def _progress_block(
    records: Sequence[EpisodeRecord],
    curve_of: Callable[[EpisodeRecord], Optional[np.ndarray]],
) -> Dict[str, Any]:
    per_episode: List[Dict[str, Any]] = []
    residuals: List[np.ndarray] = []
    for record in records:
        curve = curve_of(record)
        if curve is None:
            continue
        metrics = curve_metrics(curve, record.progress)
        metrics['episode_index'] = record.index
        per_episode.append(metrics)
        residuals.append(np.abs(np.asarray(curve, dtype=np.float64)
                                - record.progress))
    aggregate = aggregate_curve(per_episode, residuals)
    aggregate['per_episode'] = per_episode
    return aggregate


def _check(name: str, value: Optional[float], threshold: Optional[float],
           comparison: str, baseline: Optional[float] = None) -> Dict[str, Any]:
    """One pass/fail entry of the bar."""
    if value is None or threshold is None:
        passed = False
    elif comparison == '>=':
        passed = value >= threshold
    elif comparison == '>':
        passed = value > threshold
    elif comparison == '<':
        passed = value < threshold
    else:
        raise ValueError(f'unsupported comparison {comparison!r}')
    entry: Dict[str, Any] = {
        'metric': name,
        'value': _round(value),
        'comparison': comparison,
        'threshold': _round(threshold),
        'passed': bool(passed),
    }
    if baseline is not None:
        entry['baseline'] = _round(baseline)
        entry['margin'] = _round(threshold - value
                                 if comparison == '<' else value - threshold)
    return entry


def build_report(
    records: Sequence[EpisodeRecord],
    *,
    provenance: Mapping[str, Any],
    frame_gap: int,
    n_obs_steps: int,
    interval_eps: float,
    success_eps: float,
    success_threshold: float,
    unmarked_completion_episodes: Sequence[int] = (),
    model_evaluated: bool = True,
    stride: int = 1,
) -> Dict[str, Any]:
    """Assemble the evaluation JSON from per-episode records.

    Pure with respect to FluxVLA: every input is a numpy array or a plain dict,
    so the unit test can drive the whole report without a checkpoint.
    """
    records = list(records)
    regressive = [r for r in records
                  if episode_contains_regression(r.progress)]
    unmarked = set(int(i) for i in unmarked_completion_episodes)
    marked = [r for r in records if r.index not in unmarked]

    ramp_curves = {r.index: linear_time_ramp(r.length) for r in records}

    baselines: Dict[str, Any] = {
        'linear_time_ramp': {
            'definition': 'progress_hat(t) = frame_index / (length - 1)',
            **_progress_block(records, lambda r: ramp_curves[r.index]),
        },
    }
    if model_evaluated:
        baselines['always_progressive'] = {
            'definition': 'interval_hat = +1 for every interval',
            **_always_progressive_interval_block(records, frame_gap,
                                                 n_obs_steps, interval_eps),
        }

    report: Dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'provenance': dict(provenance),
        'bar': dict(BAR),
        'baselines': baselines,
    }

    ramp_mae = baselines['linear_time_ramp']['frame_weighted_mae']

    if not model_evaluated:
        report['summary'] = {
            'model_evaluated': False,
            'note': ('baselines-only run: no checkpoint was loaded, so no '
                     'model metric and no pass/fail is reported'),
            'ground_truth_labels':
            gt_label_stats(records, frame_gap, n_obs_steps, interval_eps,
                           success_eps, stride),
        }
        report['per_episode'] = [
            {
                'episode_index': r.index,
                'length': r.length,
                'contains_regression': episode_contains_regression(r.progress),
                'marked_completion': r.index not in unmarked,
                'linear_time_ramp':
                curve_metrics(ramp_curves[r.index], r.progress),
            } for r in records
        ]
        return report

    interval = _interval_block(records, frame_gap, n_obs_steps, interval_eps)
    success = _success_block(records, success_eps, success_threshold)
    success['excluding_unmarked_completion_episodes'] = {
        'episodes_excluded': sorted(unmarked & {r.index for r in records}),
        **_success_block(marked, success_eps, success_threshold),
    }
    progress = _progress_block(records, lambda r: r.reconstructed)

    checks = {
        'interval_accuracy': _check('interval accuracy', interval['accuracy'],
                                    BAR['interval_accuracy'], '>='),
        'interval_macro_f1': _check('interval macro-F1', interval['macro_f1'],
                                    BAR['interval_macro_f1'], '>='),
        'interval_regressive_recall':
        _check('interval -1 recall', interval['per_class']['-1']['recall'],
               BAR['interval_regressive_recall'], '>'),
        'success_f1': _check('success-head F1', success['f1'],
                             BAR['success_f1'], '>='),
        'progress_spearman':
        _check('reconstructed progress Spearman (mean over episodes)',
               progress['spearman']['mean'], BAR['progress_spearman'], '>='),
        'progress_mae_beats_linear_ramp':
        _check('reconstructed progress frame-weighted MAE',
               progress['frame_weighted_mae'], ramp_mae, '<',
               baseline=ramp_mae),
    }
    checks['interval_regressive_recall']['support'] = (
        interval['per_class']['-1']['support'])
    checks['progress_mae_beats_linear_ramp']['note'] = (
        'strict improvement over the linear time ramp computed on this same '
        'split, not against a fixed constant')

    warnings: List[str] = []
    regressive_support = interval['per_class']['-1']['support']
    if regressive_support < MIN_REGRESSIVE_SUPPORT:
        warnings.append(
            f'only {regressive_support} regressive intervals in this split at '
            f'stride {stride}; -1 recall is driven by a handful of labels. '
            'Use --stride 1 to score every window.')
    if not regressive:
        warnings.append('no episode in this split contains a regression, so '
                        'the -1 class is unmeasurable here')
    if progress['spearman']['n_defined'] < progress['episodes']:
        warnings.append(
            f"reconstructed progress is constant on "
            f"{progress['episodes'] - progress['spearman']['n_defined']} "
            'episode(s), where rank correlation is undefined')

    report['summary'] = {
        'model_evaluated': True,
        'interval': interval,
        'success': success,
        'progress': {k: v for k, v in progress.items() if k != 'per_episode'},
        'checks': checks,
        'passed': all(entry['passed'] for entry in checks.values()),
        'warnings': warnings,
    }

    regressive_indices = sorted(r.index for r in regressive)
    report['regressive_subset'] = {
        'definition': ('episodes whose annotated progress strictly decreases '
                       'at least once'),
        'episodes': regressive_indices,
        'episode_count': len(regressive_indices),
        'interval': (_interval_block(regressive, frame_gap, n_obs_steps,
                                     interval_eps) if regressive else None),
        'always_progressive_baseline_interval':
        (_always_progressive_interval_block(regressive, frame_gap,
                                            n_obs_steps, interval_eps)
         if regressive else None),
        'progress': (_progress_block(regressive, lambda r: r.reconstructed)
                     if regressive else None),
        'linear_time_ramp_progress':
        (_progress_block(regressive, lambda r: ramp_curves[r.index])
         if regressive else None),
    }

    per_episode: List[Dict[str, Any]] = []
    for record in records:
        entry: Dict[str, Any] = {
            'episode_index': record.index,
            'length': record.length,
            'keyframes': len(record.keyframes),
            'contains_regression': episode_contains_regression(record.progress),
            'marked_completion': record.index not in unmarked,
            'interval': _interval_block([record], frame_gap, n_obs_steps,
                                        interval_eps),
            'always_progressive_baseline_interval':
            _always_progressive_interval_block([record], frame_gap,
                                               n_obs_steps, interval_eps),
            'success': _success_block([record], success_eps,
                                      success_threshold),
            'linear_time_ramp':
            curve_metrics(ramp_curves[record.index], record.progress),
        }
        entry['progress'] = (
            curve_metrics(record.reconstructed, record.progress)
            if record.reconstructed is not None else None)
        if entry['progress'] is not None:
            entry['mae_beats_linear_ramp'] = bool(
                entry['progress']['mae'] < entry['linear_time_ramp']['mae'])
        per_episode.append(entry)
    report['per_episode'] = per_episode
    return report


# --------------------------------------------------------------------------- #
# Prediction artifact export
# --------------------------------------------------------------------------- #
# The upload contract is annotation/docs/model_predictions.md, frozen at
# schema_version 1, and annotation/app/prediction_artifact.py is its executable
# form. Everything below writes against that document; nothing here may be
# extended without a schema_version bump agreed on both sides.
#
# Two invariants the server enforces on upload shape this code:
#
# * ``window_frames == [t - 4D, t - 3D, t - 2D, t - D, t]`` with
#   ``window_frames[0] >= 0`` and ``t`` a multiple of ``D``. The exported
#   windows are therefore the unclamped subset of the training grid, targets
#   ``4D, 5D, ...``, and never the clamped windows ARMDataset emits for frames
#   below ``4D``.
# * ``gt_label == deadband(gt_progress[t] - gt_progress[t - D])`` evaluated on
#   the artifact's own arrays. The arrays are rounded to six decimals before
#   serialization, so the labels are derived from the rounded values rather
#   than from the float64 curve; deriving them from the unrounded curve would
#   let a difference within 5e-7 of the deadband edge round across it and fail
#   the server's integrity check.
ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_KIND = 'arm_prediction_run'
ARTIFACT_TOOL = 'tools/arm_eval/evaluate_arm.py:export_prediction_artifact'
ARTIFACT_WINDOW_SIZE = 5
ARTIFACT_DIGITS = 6
DEFAULT_NO_COMPLETION_CEILING = 0.95
ARTIFACT_SPLITS: Tuple[str, ...] = ('train', 'val', 'test')


def artifact_deadband(difference: float, interval_eps: float) -> int:
    """Mirror of ``app.prediction_artifact.deadband``."""
    if difference > interval_eps:
        return 1
    if difference < -interval_eps:
        return -1
    return 0


def artifact_progress(values: Sequence[float]) -> List[float]:
    """Clip a curve into ``[0, 1]`` and round it to the schema's precision."""
    array = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return [round(float(value), ARTIFACT_DIGITS) for value in array]


def load_completion_answers(root: Path) -> Dict[int, Dict[str, Any]]:
    """Human completion answers, read from ``meta/arm_export_manifest.json``.

    The manifest is the annotation application's own export record, so it is
    the authoritative source for ``episodes[].success.gt`` and ``gt_frame``:
    ``marked`` is a human completion, an explicit non-completion is ``false``,
    and an episode nobody answered is ``null`` rather than ``false``.
    """
    manifest_path = Path(root) / 'meta' / 'arm_export_manifest.json'
    if not manifest_path.is_file():
        return {}
    manifest = _read_json(manifest_path)
    answers: Dict[int, Dict[str, Any]] = {}
    for entry in manifest.get('episode_detail') or []:
        index = int(entry['episode_index'])
        completion = entry.get('completion')
        state = (completion or {}).get('state')
        if state == 'marked':
            answers[index] = {'gt': True,
                              'gt_frame': int(completion['frame'])}
        elif state in ('never', 'no_completion', 'not_completed'):
            answers[index] = {'gt': False, 'gt_frame': None}
        else:
            answers[index] = {'gt': None, 'gt_frame': None}
    return answers


def artifact_intervals(record: EpisodeRecord, gt_values: Sequence[float],
                       frame_gap: int,
                       interval_eps: float) -> List[Dict[str, Any]]:
    """The unclamped annotation-grid windows of one episode.

    ``predicted_label`` is the interval head's own output for the window's
    final adjacent pair, which is the value the progress reconstruction
    consumes; it is deliberately not re-derived from ``predicted_progress``.
    """
    predictions = {int(item['local_index']): item['interval_predictions']
                   for item in record.keyframes}
    rows: List[Dict[str, Any]] = []
    for target in range(4 * frame_gap, record.length, frame_gap):
        window = predictions.get(target)
        if window is None:
            raise ValueError(
                f'episode {record.index}: no inference keyframe at frame '
                f'{target}; the export needs every multiple of frame_gap '
                f'{frame_gap}, so --stride must divide it')
        rows.append({
            'target_frame': target,
            'window_frames': [target - step * frame_gap
                              for step in (4, 3, 2, 1, 0)],
            'predicted_label': int(window[-1]),
            'gt_label': artifact_deadband(
                float(gt_values[target]) - float(gt_values[target - frame_gap]),
                interval_eps),
        })
    return rows


def _artifact_curve_metrics(pred: Sequence[float],
                            gt: Sequence[float]) -> Dict[str, Any]:
    predicted = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(gt, dtype=np.float64)
    return {
        'spearman': _round(spearman(predicted, truth)),
        'pearson': _round(pearson(predicted, truth)),
        'mae': _round(float(np.abs(predicted - truth).mean())),
    }


def _artifact_interval_accuracy(labels: Sequence[Tuple[int, Optional[int]]]
                                ) -> Tuple[Optional[float], int]:
    scored = [(pred, truth) for pred, truth in labels if truth is not None]
    if not scored:
        return None, 0
    hits = sum(1 for pred, truth in scored if pred == truth)
    return _round(hits / len(scored)), len(scored)


def episode_artifact(record: EpisodeRecord, split: str, *, frame_gap: int,
                     interval_eps: float, success_threshold: float,
                     completion: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One ``episodes[]`` entry, metrics included."""
    if record.reconstructed is None:
        raise ValueError(f'episode {record.index} has no reconstructed curve')
    gt_values = artifact_progress(record.progress)
    predicted_values = artifact_progress(record.reconstructed)
    length = record.length

    intervals = artifact_intervals(record, gt_values, frame_gap, interval_eps)
    accuracy, labelled = _artifact_interval_accuracy(
        [(row['predicted_label'], row['gt_label']) for row in intervals])

    ramp = linear_time_ramp(length)
    ramp_labels = [
        (artifact_deadband(float(ramp[row['target_frame']])
                           - float(ramp[row['target_frame'] - frame_gap]),
                           interval_eps), row['gt_label'])
        for row in intervals
    ]
    ramp_accuracy, _ = _artifact_interval_accuracy(ramp_labels)

    metrics: Dict[str, Any] = {
        'frames': length,
        'intervals': labelled,
        **_artifact_curve_metrics(predicted_values, gt_values),
        'interval_accuracy': accuracy,
        'linear_ramp_baseline': {
            **_artifact_curve_metrics(ramp, gt_values),
            'interval_accuracy': ramp_accuracy,
        },
    }

    success: Optional[Dict[str, Any]] = None
    keyframes = record.recon_keyframes or record.keyframes
    if keyframes:
        # The reconstruction anchors the curve on the first keyframe whose
        # success probability clears the threshold, so the episode-level answer
        # exported here is exactly the condition that anchored the exported
        # curve: did the head ever declare completion over the keyframes the
        # reconstruction consumed.
        probability = max(float(item['cls_prob']) for item in keyframes)
        answer = completion or {'gt': None, 'gt_frame': None}
        success = {
            'predicted_probability': round(min(max(probability, 0.0), 1.0),
                                           ARTIFACT_DIGITS),
            'predicted': bool(probability >= success_threshold),
            'gt': answer.get('gt'),
            'gt_frame': answer.get('gt_frame'),
        }

    return {
        'episode_index': record.index,
        'split': split,
        'length': length,
        'predicted_progress': predicted_values,
        'gt_progress': gt_values,
        'intervals': intervals,
        'success': success,
        'metrics': metrics,
    }


def _weighted_mean(values: Sequence[Optional[float]],
                   weights: Sequence[float]) -> Optional[float]:
    pairs = [(value, weight) for value, weight in zip(values, weights)
             if value is not None and weight > 0]
    if not pairs:
        return None
    total = sum(weight for _, weight in pairs)
    return _round(sum(value * weight for value, weight in pairs) / total)


def _plain_mean(values: Sequence[Optional[float]]) -> Optional[float]:
    defined = [value for value in values if value is not None]
    if not defined:
        return None
    return _round(statistics.fmean(defined))


def _success_f1(blocks: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Micro F1 over the episodes of a scope that carry a completion answer."""
    tp = fp = fn = 0
    for block in blocks:
        success = block.get('success')
        if not success or success.get('gt') is None:
            continue
        predicted = bool(success['predicted'])
        truth = bool(success['gt'])
        if predicted and truth:
            tp += 1
        elif predicted:
            fp += 1
        elif truth:
            fn += 1
    if tp == 0 and fp == 0 and fn == 0:
        return None
    denominator = 2 * tp + fp + fn
    return _round(2 * tp / denominator) if denominator else None


def aggregate_entry(blocks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """One ``aggregate_metrics`` entry over a scope of episode blocks.

    The two averaging modes are the ones the contract fixes: correlations are
    macro-averaged over episodes with nulls skipped, MAE is frame-weighted and
    interval accuracy window-weighted, so error and accuracy stay readable as
    per-frame and per-window rates.
    """
    metrics = [block['metrics'] for block in blocks]
    frames = [float(item['frames']) for item in metrics]
    windows = [float(item['intervals']) for item in metrics]
    baselines = [item['linear_ramp_baseline'] for item in metrics]
    return {
        'episodes': len(blocks),
        'frames': int(sum(item['frames'] for item in metrics)),
        'intervals': int(sum(item['intervals'] for item in metrics)),
        'scored_episodes': sum(1 for item in metrics
                               if item['spearman'] is not None),
        'spearman': _plain_mean([item['spearman'] for item in metrics]),
        'pearson': _plain_mean([item['pearson'] for item in metrics]),
        'mae': _weighted_mean([item['mae'] for item in metrics], frames) or 0.0,
        'interval_accuracy': _weighted_mean(
            [item['interval_accuracy'] for item in metrics], windows),
        'success_f1': _success_f1(blocks),
        'linear_ramp_baseline': {
            'spearman': _plain_mean([item['spearman'] for item in baselines]),
            'pearson': _plain_mean([item['pearson'] for item in baselines]),
            'mae': _weighted_mean([item['mae'] for item in baselines],
                                  frames) or 0.0,
            'interval_accuracy': _weighted_mean(
                [item['interval_accuracy'] for item in baselines], windows),
        },
    }


def export_prediction_artifact(
    records: Sequence[EpisodeRecord],
    split_of: Mapping[int, str],
    *,
    frame_gap: int,
    n_obs_steps: int,
    interval_eps: float,
    success_threshold: float,
    completions: Mapping[int, Mapping[str, Any]],
    run: Mapping[str, Any],
    dataset: Mapping[str, Any],
    gt_progress_source: str,
    no_completion_ceiling: float = DEFAULT_NO_COMPLETION_CEILING,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one schema_version 1 prediction artifact document."""
    if n_obs_steps + 1 != ARTIFACT_WINDOW_SIZE:
        raise ValueError(
            f'the schema fixes window_size at {ARTIFACT_WINDOW_SIZE}, so '
            f'n_obs_steps must be {ARTIFACT_WINDOW_SIZE - 1}, not {n_obs_steps}')
    episodes = []
    for record in sorted(records, key=lambda item: item.index):
        split = split_of.get(record.index)
        if split not in ARTIFACT_SPLITS:
            raise ValueError(f'episode {record.index} has no split assignment')
        episodes.append(episode_artifact(
            record, split, frame_gap=frame_gap, interval_eps=interval_eps,
            success_threshold=success_threshold,
            completion=completions.get(record.index)))

    by_split = {
        split: aggregate_entry([b for b in episodes if b['split'] == split])
        for split in ARTIFACT_SPLITS
        if any(b['split'] == split for b in episodes)
    }
    stamp = generated_at or datetime.now(timezone.utc).isoformat(
        timespec='seconds')
    return {
        'schema_version': ARTIFACT_SCHEMA_VERSION,
        'artifact_kind': ARTIFACT_KIND,
        'generated_at': stamp,
        'tool': ARTIFACT_TOOL,
        'run': dict(run),
        'dataset': dict(dataset),
        'grid': {
            'delta_frames': int(frame_gap),
            'window_size': ARTIFACT_WINDOW_SIZE,
            'interval_eps': float(interval_eps),
            'no_completion_ceiling': float(no_completion_ceiling),
            'gt_progress_source': gt_progress_source,
        },
        'episodes': episodes,
        'aggregate_metrics': {
            'overall': aggregate_entry(episodes),
            'by_split': by_split,
        },
    }


def validate_prediction_artifact(document: Mapping[str, Any]) -> List[str]:
    """Re-check the invariants the upload endpoint enforces.

    A local mirror of ``app.prediction_artifact``'s structural checks, so an
    export that would be refused with a 422 fails here instead of on upload.
    It is a safety net rather than the contract: the contract is the pydantic
    model, and the export is also validated against that module directly
    whenever it is importable.
    """
    problems: List[str] = []
    if document.get('schema_version') != ARTIFACT_SCHEMA_VERSION:
        problems.append('schema_version must be 1')
    if document.get('artifact_kind') != ARTIFACT_KIND:
        problems.append(f'artifact_kind must be {ARTIFACT_KIND!r}')
    grid = document['grid']
    delta = int(grid['delta_frames'])
    eps = float(grid['interval_eps'])
    if grid['window_size'] != ARTIFACT_WINDOW_SIZE:
        problems.append('grid.window_size must be 5')

    indices = [episode['episode_index'] for episode in document['episodes']]
    if indices != sorted(set(indices)):
        problems.append('episodes must be sorted by unique episode_index')

    for episode in document['episodes']:
        where = f"episode {episode['episode_index']}"
        length = episode['length']
        for field_name in ('predicted_progress', 'gt_progress'):
            values = episode[field_name]
            if len(values) != length:
                problems.append(
                    f'{where}: {field_name} has {len(values)} values, '
                    f'length is {length}')
            if any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in values):
                problems.append(f'{where}: {field_name} leaves [0, 1]')
        targets = [row['target_frame'] for row in episode['intervals']]
        if targets != sorted(set(targets)):
            problems.append(f'{where}: intervals are not sorted and unique')
        labelled = 0
        for row in episode['intervals']:
            target = row['target_frame']
            expected = [target - step * delta for step in (4, 3, 2, 1, 0)]
            if row['window_frames'] != expected:
                problems.append(
                    f'{where} window {target}: window_frames must be {expected}')
            if expected[0] < 0:
                problems.append(f'{where} window {target}: starts before frame 0')
            if target >= length:
                problems.append(f'{where} window {target}: outside the episode')
            if target % delta:
                problems.append(f'{where} window {target}: off the {delta}-frame grid')
            if row['predicted_label'] not in (-1, 0, 1):
                problems.append(f'{where} window {target}: bad predicted_label')
            if row['gt_label'] is None:
                continue
            labelled += 1
            difference = (episode['gt_progress'][target]
                          - episode['gt_progress'][target - delta])
            derived = artifact_deadband(difference, eps)
            if row['gt_label'] != derived:
                problems.append(
                    f'{where} window {target}: gt_label {row["gt_label"]} '
                    f'disagrees with deadband({difference:+.6f}) = {derived}')
        metrics = episode['metrics']
        if metrics['frames'] != length:
            problems.append(f'{where}: metrics.frames disagrees with length')
        if metrics['intervals'] != labelled:
            problems.append(
                f'{where}: metrics.intervals is {metrics["intervals"]} but '
                f'{labelled} windows carry a gt_label')
        success = episode.get('success')
        if success and success.get('gt_frame') is not None:
            if success.get('gt') is not True:
                problems.append(f'{where}: gt_frame needs gt true')
            if not 0 <= success['gt_frame'] < length:
                problems.append(f'{where}: gt_frame outside the episode')

    splits = {episode['split'] for episode in document['episodes']}
    if set(document['aggregate_metrics']['by_split']) != splits:
        problems.append('aggregate_metrics.by_split does not match the splits '
                        'present in episodes')
    return problems


# --------------------------------------------------------------------------- #
# FluxVLA glue
# --------------------------------------------------------------------------- #
def load_progress_reconstruction(fluxvla_root: Path):
    """Import FluxVLA's shared progress reconstruction module.

    Prefers the same import ``scripts/infer_arm_progress.py`` uses (lines
    49-54: put the FluxVLA root on ``sys.path``, then import
    ``tools.arm_awbc.progress_reconstruction``). That package's ``__init__``
    pulls in the whole ``fluxvla`` package, which is unavailable in the
    lightweight tooling environment, so a file-path fallback loads the same
    module directly. Both routes return the identical module source.
    """
    root = Path(fluxvla_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from tools.arm_awbc.progress_reconstruction import (  # noqa: F401
            build_cumulative_progress, run_strided_episode_inference)
        import tools.arm_awbc.progress_reconstruction as module
        return module
    except ImportError:
        pass

    path = root / 'tools' / 'arm_awbc' / 'progress_reconstruction.py'
    if not path.is_file():
        raise FileNotFoundError(f'progress reconstruction not found at {path}')
    spec = importlib.util.spec_from_file_location(
        'arm_eval._progress_reconstruction', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_infer_arm_progress(fluxvla_root: Path):
    """Import ``scripts/infer_arm_progress.py`` for its runtime registration."""
    root = Path(fluxvla_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    path = root / 'scripts' / 'infer_arm_progress.py'
    if not path.is_file():
        raise FileNotFoundError(f'inference script not found at {path}')
    spec = importlib.util.spec_from_file_location(
        'arm_eval._infer_arm_progress', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def strip_episode_filters(dataset_cfg: Any) -> List[str]:
    """Drop every row-narrowing key from a dataset config, in place.

    Returns the keys that were removed, for the provenance block. A config that
    expresses its train/val split through ``episode_indices`` is doing the right
    thing for training and exactly the wrong thing here, so the harness removes
    the key rather than inheriting it; see :func:`assert_unfiltered_dataset`.
    """
    removed = [key for key in EPISODE_FILTER_KEYS if key in dataset_cfg]
    for key in removed:
        dataset_cfg.pop(key)
    return removed


def assert_unfiltered_dataset(dataset: Any) -> None:
    """Fail unless dataset index ``i`` resolves to concatenated parquet row ``i``.

    ``run_strided_episode_inference`` indexes the dataset with **global** row
    indices taken from ``dataset.episode_ranges``, which ``SARMDataset`` builds
    over the whole concatenated parquet and which no sampling filter ever
    rewrites. Any filter -- an ``episode_indices`` allowlist, a
    ``train_episode_fraction`` below 1.0 -- replaces
    ``ParquetDataset.sample_indices``, after which ``_resolve_index`` maps every
    global row to ``sample_indices[row % len(sample_indices)]``, a different
    frame. Nothing downstream raises: the report comes out fully populated,
    plausible, and computed on the wrong frames. The per-episode length guard in
    :func:`run_episode` does not catch it either, since ``episode_ranges`` still
    agrees with the parquet.

    ``repeat_to_full_length`` makes the length check alone insufficient, so the
    identity of ``sample_indices`` is what gets verified.
    """
    sample_indices = getattr(dataset, 'sample_indices', None)
    full_length = getattr(dataset, 'full_length', None)
    if sample_indices is None or full_length is None:
        raise ValueError(
            'the evaluation dataset exposes no sample_indices/full_length, so '
            'global-row addressing cannot be verified; refusing to evaluate')
    full_length = int(full_length)
    sample_indices = np.asarray(sample_indices)
    if (sample_indices.shape != (full_length, )
            or not np.array_equal(sample_indices, np.arange(full_length))):
        raise ValueError(
            f'the evaluation dataset is filtered: sample_indices has '
            f'{sample_indices.size} entries over a {full_length}-row parquet '
            f'and is not the identity. The harness addresses rows by global '
            f'parquet index, taken from dataset.episode_ranges, which a filter '
            f'does not rewrite, so every frame would be read from the wrong '
            f'row. Remove episode_indices / train_episode_fraction from the '
            f'evaluation dataset config and select episodes with --split-file '
            f'and --split instead.')
    if int(len(dataset)) != full_length:
        raise ValueError(
            f'the evaluation dataset reports len() == {len(dataset)} over a '
            f'{full_length}-row parquet; global-row addressing requires the '
            f'unfiltered dataset')


def build_model_and_dataset(config_path: Path, ckpt_path: Path, device: str,
                            fluxvla_root: Path,
                            cfg_options: Optional[Mapping[str, Any]] = None):
    """Build the ARM dataset, collator and model exactly as inference does.

    Registration goes through ``infer_arm_progress._register_arm_runtime_modules``
    and the checkpoint load mirrors ``infer_arm_progress.main`` lines 791-806,
    which is the only part of that path not exposed as a function.

    The dataset is built **unfiltered** and then verified by
    :func:`assert_unfiltered_dataset`. Which episodes are evaluated is decided
    by ``--split-file``/``--split`` and enforced by the global row ranges the
    harness passes to the reconstruction, never by narrowing the dataset: a
    narrowed dataset would silently remap every global row index.
    """
    import torch
    from mmengine import Config

    infer = load_infer_arm_progress(fluxvla_root)
    builders = infer._register_arm_runtime_modules()

    cfg = Config.fromfile(str(config_path))
    if cfg_options:
        cfg.merge_from_dict(dict(cfg_options))

    dataset_cfg = cfg.get('inference_dataset', cfg.train_dataloader.dataset)
    dataset_cfg = dataset_cfg.copy()
    dataset_cfg['training'] = False
    removed_filters = strip_episode_filters(dataset_cfg)
    dataset = builders['build_dataset_from_cfg'](dataset_cfg)
    assert_unfiltered_dataset(dataset)

    collator = builders['build_collator_from_cfg'](cfg.runner.collator.copy())
    model = builders['build_vla_from_cfg'](cfg.model)
    checkpoint = torch.load(str(ckpt_path), map_location='cpu')
    state_dict = (checkpoint['model'] if isinstance(checkpoint, dict)
                  and 'model' in checkpoint else checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model.to(torch.device(device)).eval()
    load_info = {
        'missing_keys': len(missing),
        'unexpected_keys': len(unexpected),
        'missing_keys_sample': [str(k) for k in list(missing)[:10]],
        'unexpected_keys_sample': [str(k) for k in list(unexpected)[:10]],
        'removed_dataset_filters': removed_filters,
    }
    return cfg, dataset, collator, model, load_info


def episode_bounds(dataset: Any, dataset_idx: int,
                   episode_idx: int) -> Tuple[int, int]:
    """Global row range of one episode, as ``infer_arm_progress`` resolves it."""
    episode_ranges = getattr(dataset, 'episode_ranges', None)
    if not episode_ranges:
        raise ValueError('dataset has no episode_ranges')
    key = (dataset_idx, episode_idx)
    if key not in episode_ranges:
        available = sorted({ep for (_, ep) in episode_ranges})
        raise ValueError(f'episode {episode_idx} not found for '
                         f'dataset_idx={dataset_idx}; available: {available}')
    return episode_ranges[key]


def run_episode(
    reconstruction_module: Any,
    model: Any,
    dataset: Any,
    collator: Any,
    episode: EpisodeProgress,
    ep_start: int,
    ep_end: int,
    stride: int,
    recon_stride: int,
    device: str,
    success_threshold: float,
    reconstruction_mode: str = 'direct',
    delta_smoothing_window: int = 21,
    direct_smoothing_window: int = 1,
    show_progress: bool = True,
) -> EpisodeRecord:
    """Run strided inference on one episode and reconstruct its progress curve."""
    length = ep_end - ep_start
    if length != episode.length:
        raise ValueError(
            f'episode {episode.index}: dataset reports {length} frames but the '
            f'parquet progress column has {episode.length}')

    keyframes = reconstruction_module.run_strided_episode_inference(
        model=model, dataset=dataset, collator=collator, ep_start=ep_start,
        ep_end=ep_end, inference_stride=stride, device=device,
        show_progress=show_progress,
        progress_desc=f'episode {episode.index} (stride {stride})')
    keyframes = apply_success_threshold(keyframes, success_threshold)
    for item in keyframes:
        item['local_index'] = int(item['frame_index']) - ep_start

    if recon_stride == stride:
        recon_keyframes = keyframes
    elif recon_stride % stride == 0:
        # The reconstruction keyframes are then a subset of the ones already
        # computed: ``run_strided_episode_inference`` takes
        # ``range(ep_start, ep_end, s)`` plus the final frame, and every
        # multiple of ``recon_stride`` is a multiple of ``stride``. Subsampling
        # gives bit-identical predictions for half the compute.
        wanted = set(range(ep_start, ep_end, recon_stride))
        wanted.add(ep_end - 1)
        recon_keyframes = [item for item in keyframes
                           if int(item['frame_index']) in wanted]
    else:
        recon_keyframes = reconstruction_module.run_strided_episode_inference(
            model=model, dataset=dataset, collator=collator, ep_start=ep_start,
            ep_end=ep_end, inference_stride=recon_stride, device=device,
            show_progress=show_progress,
            progress_desc=f'episode {episode.index} (recon stride '
                          f'{recon_stride})')
        recon_keyframes = apply_success_threshold(recon_keyframes,
                                                  success_threshold)
        for item in recon_keyframes:
            item['local_index'] = int(item['frame_index']) - ep_start

    reconstructed = reconstruction_module.build_cumulative_progress(
        recon_keyframes, length, mode=reconstruction_mode,
        delta_smoothing_window=delta_smoothing_window,
        direct_smoothing_window=direct_smoothing_window)
    return EpisodeRecord(
        index=episode.index,
        progress=episode.progress,
        keyframes=keyframes,
        recon_keyframes=recon_keyframes,
        reconstructed=np.asarray(reconstructed, dtype=np.float64),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    """The CLI, separated from parsing so the help text can be asserted on."""
    parser = argparse.ArgumentParser(
        description='Evaluate an ARM checkpoint against the amended bar.')
    parser.add_argument('--config', type=Path, default=None,
                        help='mmengine ARM config (required unless '
                             '--baselines-only).')
    parser.add_argument('--ckpt-path', type=Path, default=None,
                        help='Checkpoint to evaluate (required unless '
                             '--baselines-only).')
    parser.add_argument('--split-file', type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument('--split', type=str, default='val',
                        help="Split name inside the split file, or 'all' for "
                             'the union of train, val and test in ascending '
                             'episode order.')
    parser.add_argument('--dataset-root', type=Path,
                        default=DEFAULT_DATASET_ROOT,
                        help='LeRobot dataset root, used for ground truth.')
    parser.add_argument('--fluxvla-root', type=Path,
                        default=DEFAULT_FLUXVLA_ROOT)
    parser.add_argument('--output', type=Path, default=None,
                        help='Destination JSON. Defaults to stdout only.')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dataset-idx', type=int, default=0)
    parser.add_argument('--stride', type=int, default=DEFAULT_STRIDE,
                        help='Score the interval and success heads on every '
                             'Nth window of an episode (default 1: every '
                             'window, which is what the training objective and '
                             'the label statistics are defined over).')
    parser.add_argument('--recon-stride', type=int,
                        default=DEFAULT_RECON_STRIDE,
                        help='Keyframe stride for progress reconstruction. '
                             'When it is a multiple of --stride the keyframes '
                             'are subsampled from the metric pass rather than '
                             'inferred a second time.')
    parser.add_argument('--reconstruction-mode',
                        choices=('direct', 'delta_drift'), default='direct',
                        help='Use direct scalar progress or integrate signed '
                             'delta magnitudes with endpoint drift correction.')
    parser.add_argument('--delta-smoothing-window', type=int, default=21,
                        help='Odd moving-average width for delta_drift '
                             'derivatives (default 21 frames).')
    parser.add_argument('--direct-smoothing-window', type=int, default=1,
                        help='Odd moving-average width for direct progress '
                             'keyframes (default 1: disabled).')
    parser.add_argument('--frame-gap', type=int, default=None,
                        help='frame_gap used to derive ground-truth interval '
                             'labels. Set it only under --baselines-only; a '
                             'model run reads it off the constructed dataset '
                             'and rejects a disagreeing value.')
    parser.add_argument('--n-obs-steps', type=int, default=None,
                        help='n_obs_steps, same rule as --frame-gap.')
    parser.add_argument('--interval-eps', type=float, default=None,
                        help='interval_eps deadband, same rule as '
                             '--frame-gap.')
    parser.add_argument('--success-eps', type=float, default=None,
                        help='success_eps, read off the constructed model on a '
                             'model run, same rule as --frame-gap.')
    parser.add_argument('--success-threshold', type=float,
                        default=DEFAULT_SUCCESS_THRESHOLD,
                        help='Operating threshold on the success-head '
                             'probability.')
    parser.add_argument('--max-episodes', type=int, default=None,
                        help='Evaluate only the first N episodes of the split.')
    parser.add_argument('--baselines-only', action='store_true',
                        help='Skip the model: emit ground-truth statistics and '
                             'both baselines only.')
    parser.add_argument('--cfg-options', type=str, default=None,
                        help='A single JSON object merged into the config, '
                             'e.g. \'{"inference_dataset": {"frame_gap": 15}}\'. '
                             "This is NOT mmengine's key=value DictAction form: "
                             'space-separated a.b=c pairs are rejected.')
    parser.add_argument('--no-progress-bar', action='store_true')

    artifact = parser.add_argument_group(
        'prediction artifact',
        'Export a schema_version 1 upload artifact alongside the report, as '
        'specified by annotation/docs/model_predictions.md.')
    artifact.add_argument('--export-artifact', type=Path, default=None,
                          help='Destination JSON for the prediction artifact.')
    artifact.add_argument('--run-name', type=str, default=None,
                          help='run.name; required with --export-artifact.')
    artifact.add_argument('--config-id', type=str, default=None,
                          help='run.config_id; defaults to the config stem.')
    artifact.add_argument('--training-command', type=str, default=None,
                          help='run.training_command, the exact command line '
                               'that produced the checkpoint.')
    artifact.add_argument('--training-seed', type=int, default=None,
                          help='run.seed.')
    artifact.add_argument('--checkpoint-created-at', type=str, default=None,
                          help='run.created_at; defaults to the checkpoint '
                               "file's modification time in UTC.")
    artifact.add_argument('--training-git-sha', type=str, default=None,
                          help='run.git_sha; defaults to the FluxVLA HEAD, '
                               'which is the repository that trained the '
                               'checkpoint.')
    artifact.add_argument('--training-git-dirty', action='store_true',
                          help='Force run.git_dirty true. Set it when the tree '
                               'that trained the checkpoint carried '
                               'uncommitted changes and the harness cannot see '
                               'that for itself, for example when the training '
                               'host holds a copy of the repository rather '
                               'than a checkout.')
    artifact.add_argument('--artifact-notes', type=str, default=None,
                          help='run.notes.')
    artifact.add_argument('--dataset-repo-id', type=str, default=None,
                          help='dataset.repo_id, the first member of the '
                               '(repo_id, revision, subpath) binding triple.')
    artifact.add_argument('--dataset-revision', type=str, default='main',
                          help="dataset.revision; 'main' when unpinned.")
    artifact.add_argument('--dataset-subpath', type=str, default='',
                          help='dataset.subpath; empty when none.')
    artifact.add_argument('--dataset-source-url', type=str, default=None,
                          help='dataset.source_url; informational only.')
    artifact.add_argument('--dataset-id', type=int, default=None,
                          help='dataset.dataset_id hint; checked by the server '
                               'against the resolved row when present.')
    artifact.add_argument('--gt-progress-source', type=str, default=None,
                          help='grid.gt_progress_source; defaults to the '
                               'dataset root plus its export manifest.')
    artifact.add_argument('--no-completion-ceiling', type=float,
                          default=DEFAULT_NO_COMPLETION_CEILING,
                          help='grid.no_completion_ceiling.')
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.baselines_only:
        if args.config is None or args.ckpt_path is None:
            parser.error('--config and --ckpt-path are required unless '
                         '--baselines-only is set')
    if args.stride <= 0:
        parser.error('--stride must be positive')
    if args.export_artifact is not None:
        if args.baselines_only:
            parser.error('--export-artifact needs a model run; it carries '
                         'predicted curves and interval labels')
        if not args.run_name:
            parser.error('--export-artifact requires --run-name')
        if not args.dataset_repo_id:
            parser.error('--export-artifact requires --dataset-repo-id, which '
                         'binds the artifact to a registered dataset')
        if not args.training_command:
            parser.error('--export-artifact requires --training-command')
    if args.recon_stride is not None and args.recon_stride <= 0:
        parser.error('--recon-stride must be positive')
    if args.cfg_options is not None:
        # Validated here rather than at merge time so that mmengine's habitual
        # `--cfg-options a.b=c d=e` form fails immediately with an explanation
        # instead of a bare JSONDecodeError after the checkpoint has loaded.
        try:
            parsed = json.loads(args.cfg_options)
        except json.JSONDecodeError as error:
            parser.error(
                f'--cfg-options must be a single JSON object, e.g. '
                f'\'{{"inference_dataset": {{"frame_gap": 15}}}}\'. It is not '
                f"mmengine's key=value DictAction form. Could not parse "
                f'{args.cfg_options!r}: {error}')
        else:
            if not isinstance(parsed, dict):
                parser.error(
                    f'--cfg-options must be a JSON *object*, not '
                    f'{type(parsed).__name__}')
    return args


#: The four hyperparameters that define every ground-truth label, and the live
#: object each one is read off when a model is evaluated. Re-parsing the config
#: for them is a second, independent source of truth: it misses values a config
#: leaves at the constructor default and values nested under a dataset wrapper,
#: and either miss derives ground truth the model was not trained against.
LIVE_HYPERPARAMETERS: Dict[str, str] = {
    'frame_gap': 'dataset',
    'n_obs_steps': 'dataset',
    'interval_eps': 'dataset',
    'success_eps': 'model',
}
#: Hyperparameters both the dataset and the model carry, which must agree.
CROSS_CHECKED_HYPERPARAMETERS: Tuple[str, ...] = ('frame_gap', 'n_obs_steps')

_HYPERPARAMETER_CASTS: Dict[str, Callable[[Any], Any]] = {
    'frame_gap': int,
    'n_obs_steps': int,
    'interval_eps': float,
    'success_eps': float,
}
_HYPERPARAMETER_CLI_FLAGS: Dict[str, str] = {
    'frame_gap': '--frame-gap',
    'n_obs_steps': '--n-obs-steps',
    'interval_eps': '--interval-eps',
    'success_eps': '--success-eps',
}
#: Tolerance for comparing a CLI override against the live float value.
HYPERPARAMETER_TOLERANCE = 1e-12


def _resolve_hyperparameters(args: argparse.Namespace, cfg: Any,
                             dataset: Any = None,
                             model: Any = None) -> Dict[str, Any]:
    """Resolve the four label-defining hyperparameters from one source of truth.

    When a model is evaluated the values are read off the constructed ``dataset``
    and ``model`` themselves, which is what actually produced the training labels
    and the predictions, and a CLI override that disagrees is an error rather
    than a silent divergence. Only ``--baselines-only``, which builds neither
    object, falls back to the config and then to the module defaults.
    """
    live_objects = {'dataset': dataset, 'model': model}
    if any(value is not None for value in live_objects.values()):
        missing = sorted(name for name, source in LIVE_HYPERPARAMETERS.items()
                         if live_objects[source] is None
                         or not hasattr(live_objects[source], name))
        if missing:
            raise ValueError(
                f'cannot read {missing} off the constructed dataset/model; the '
                f'harness refuses to fall back to the config for the values '
                f'that define every ground-truth label')
        return _hyperparameters_from_live_objects(args, live_objects)

    dataset_cfg: Mapping[str, Any] = {}
    model_cfg: Mapping[str, Any] = {}
    if cfg is not None:
        dataset_cfg = cfg.get('inference_dataset',
                              cfg.get('train_dataloader', {}).get(
                                  'dataset', {})) or {}
        model_cfg = cfg.get('model', {}) or {}
    sources = {'dataset': dataset_cfg, 'model': model_cfg}

    def pick(name: str, override: Optional[Any], default: Any) -> Any:
        if override is not None:
            return override
        source = sources[LIVE_HYPERPARAMETERS[name]]
        if name in source:
            return source[name]
        return default

    defaults = {
        'frame_gap': DEFAULT_FRAME_GAP,
        'n_obs_steps': DEFAULT_N_OBS_STEPS,
        'interval_eps': DEFAULT_INTERVAL_EPS,
        'success_eps': DEFAULT_SUCCESS_EPS,
    }
    resolved = {
        name: _HYPERPARAMETER_CASTS[name](
            pick(name, getattr(args, name), defaults[name]))
        for name in LIVE_HYPERPARAMETERS
    }
    resolved['hyperparameter_source'] = 'config'
    return resolved


def _hyperparameters_from_live_objects(
        args: argparse.Namespace,
        live_objects: Mapping[str, Any]) -> Dict[str, Any]:
    """Read the hyperparameters off the built objects and check CLI agreement."""
    resolved: Dict[str, Any] = {}
    for name, source in LIVE_HYPERPARAMETERS.items():
        cast = _HYPERPARAMETER_CASTS[name]
        value = cast(getattr(live_objects[source], name))
        override = getattr(args, name)
        if override is not None and abs(cast(override) - value) > (
                HYPERPARAMETER_TOLERANCE):
            raise ValueError(
                f'{_HYPERPARAMETER_CLI_FLAGS[name]} is {cast(override)} but '
                f'the constructed {source} was built with {name}={value}. '
                f'Deriving ground truth with a value the model was not trained '
                f'on reports a divergence as fact, so the run is refused; drop '
                f'the override, or change the config the checkpoint was '
                f'trained with.')
        resolved[name] = value

    for name in CROSS_CHECKED_HYPERPARAMETERS:
        model = live_objects['model']
        if model is None or not hasattr(model, name):
            continue
        model_value = _HYPERPARAMETER_CASTS[name](getattr(model, name))
        if model_value != resolved[name]:
            raise ValueError(
                f'dataset and model disagree on {name}: dataset '
                f'{resolved[name]} vs model {model_value}. The causal windows '
                f'the labels are derived over would not be the windows the '
                f'model scores.')

    resolved['hyperparameter_source'] = 'dataset+model'
    return resolved


def resolve_split_selection(document: Mapping[str, Any], split: str,
                            split_file: Any = None
                            ) -> Tuple[List[int], Dict[int, str]]:
    """Episodes to evaluate and the split each one belongs to.

    ``all`` is the union of train, val and test in ascending episode order,
    which is what the prediction artifact covers; every other value selects one
    named split. The per-episode assignment travels with the episode because
    the artifact carries no top-level split roster.
    """
    if split == 'all':
        assignment: Dict[int, str] = {}
        for name in ARTIFACT_SPLITS:
            for index in document.get(name, []) or []:
                index = int(index)
                if index in assignment:
                    raise SystemExit(
                        f'episode {index} appears in both '
                        f'{assignment[index]!r} and {name!r} in {split_file}')
                assignment[index] = name
        if not assignment:
            raise SystemExit(f'{split_file} carries no train/val/test lists')
        return sorted(assignment), assignment
    if split not in document:
        raise SystemExit(f'split {split!r} not found in {split_file}; '
                         f"available: {sorted(document)} and 'all'")
    indices = [int(index) for index in document[split]]
    return indices, {index: split for index in indices}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = datetime.now(timezone.utc)

    split_document = _read_json(args.split_file)
    episode_indices, split_of = resolve_split_selection(split_document,
                                                        args.split,
                                                        args.split_file)
    if args.max_episodes is not None:
        episode_indices = episode_indices[:args.max_episodes]
    unmarked = [int(i) for i in split_document.get('totals', {}).get(
        'without_marked_completion_episodes', [])]

    all_progress = load_progress(args.dataset_root)
    missing = [i for i in episode_indices if i not in all_progress]
    if missing:
        raise SystemExit(f'episodes {missing} are not in {args.dataset_root}')
    episodes = [all_progress[i] for i in episode_indices]

    cfg = None
    load_info: Dict[str, Any] = {}
    records: List[EpisodeRecord]

    if args.baselines_only:
        records = [EpisodeRecord(index=e.index, progress=e.progress)
                   for e in episodes]
        hyperparameters = _resolve_hyperparameters(args, None)
    else:
        cfg_options = json.loads(args.cfg_options) if args.cfg_options else None
        reconstruction = load_progress_reconstruction(args.fluxvla_root)
        cfg, dataset, collator, model, load_info = build_model_and_dataset(
            config_path=args.config, ckpt_path=args.ckpt_path,
            device=args.device, fluxvla_root=args.fluxvla_root,
            cfg_options=cfg_options)
        hyperparameters = _resolve_hyperparameters(args, cfg, dataset=dataset,
                                                   model=model)
        recon_stride = args.recon_stride
        records = []
        for episode in episodes:
            ep_start, ep_end = episode_bounds(dataset, args.dataset_idx,
                                              episode.index)
            records.append(run_episode(
                reconstruction_module=reconstruction, model=model,
                dataset=dataset, collator=collator, episode=episode,
                ep_start=ep_start, ep_end=ep_end, stride=args.stride,
                recon_stride=recon_stride, device=args.device,
                success_threshold=args.success_threshold,
                reconstruction_mode=args.reconstruction_mode,
                delta_smoothing_window=args.delta_smoothing_window,
                direct_smoothing_window=args.direct_smoothing_window,
                show_progress=not args.no_progress_bar))

    provenance = {
        'checkpoint_path': (str(Path(args.ckpt_path).resolve())
                            if args.ckpt_path else None),
        'checkpoint': _file_digest(args.ckpt_path),
        'config_path': (str(Path(args.config).resolve())
                        if args.config else None),
        'split_file': str(Path(args.split_file).resolve()),
        'split': args.split,
        'dataset_root': str(Path(args.dataset_root).resolve()),
        'episodes': episode_indices,
        'episode_count': len(episode_indices),
        'frames': int(sum(e.length for e in episodes)),
        'stride': args.stride,
        'recon_stride': args.recon_stride,
        'direct_smoothing_window': args.direct_smoothing_window,
        'device': args.device if not args.baselines_only else None,
        'success_threshold': _round(args.success_threshold),
        **hyperparameters,
        'git': {
            'repo': _git_sha(REPO_ROOT),
            'fluxvla': _git_sha(Path(args.fluxvla_root)),
        },
        'timestamp': started.isoformat(),
        'command': ' '.join([sys.argv[0]] + list(argv or sys.argv[1:])),
        'python': sys.version.split()[0],
        'checkpoint_load': load_info or None,
        'tool': 'tools/arm_eval/evaluate_arm.py',
    }

    report = build_report(
        records,
        provenance=provenance,
        frame_gap=hyperparameters['frame_gap'],
        n_obs_steps=hyperparameters['n_obs_steps'],
        interval_eps=hyperparameters['interval_eps'],
        success_eps=hyperparameters['success_eps'],
        success_threshold=args.success_threshold,
        unmarked_completion_episodes=unmarked,
        model_evaluated=not args.baselines_only,
        stride=args.stride,
    )
    report['provenance']['duration_seconds'] = _round(
        (datetime.now(timezone.utc) - started).total_seconds(), 3)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write('\n')

    if args.export_artifact is not None:
        write_prediction_artifact(args, records, split_of, hyperparameters,
                                  provenance)

    _print_console_summary(report, args.output)
    if not report.get('summary', {}).get('model_evaluated', False):
        return 0
    return 0 if report['summary']['passed'] else 1


def write_prediction_artifact(args: argparse.Namespace,
                              records: Sequence[EpisodeRecord],
                              split_of: Mapping[int, str],
                              hyperparameters: Mapping[str, Any],
                              provenance: Mapping[str, Any]) -> Dict[str, Any]:
    """Build, self-check and write the upload artifact."""
    checkpoint = Path(args.ckpt_path)
    created_at = args.checkpoint_created_at
    if created_at is None:
        created_at = datetime.fromtimestamp(
            checkpoint.stat().st_mtime, tz=timezone.utc).isoformat(
                timespec='seconds')
    fluxvla_git = provenance['git']['fluxvla']
    git_sha = args.training_git_sha or fluxvla_git.get('sha')
    if not git_sha:
        raise SystemExit('run.git_sha is required and the FluxVLA HEAD could '
                         'not be read; pass --training-git-sha')

    dataset_root = Path(args.dataset_root).resolve()
    info = _read_json(dataset_root / 'meta' / 'info.json')
    run_block = {
        'name': args.run_name,
        'checkpoint_path': str(checkpoint.resolve()),
        'checkpoint_sha256': provenance['checkpoint']['sha256'],
        'config_id': args.config_id or f'arm/{Path(args.config).stem}',
        'config_path': str(Path(args.config).resolve()),
        'git_sha': git_sha,
        'git_dirty': bool(args.training_git_dirty or fluxvla_git.get('dirty')),
        'training_command': args.training_command,
        'seed': args.training_seed,
        'created_at': created_at,
        'split_file': str(Path(args.split_file).resolve()),
        'split_file_sha256': _file_digest(Path(args.split_file))['sha256'],
        'notes': args.artifact_notes,
    }
    dataset_block = {
        'repo_id': args.dataset_repo_id,
        'revision': args.dataset_revision,
        'subpath': args.dataset_subpath,
        'source_url': args.dataset_source_url,
        'dataset_id': args.dataset_id,
        'fps': float(info['fps']),
        'total_episodes': int(info['total_episodes']),
        'total_frames': int(info['total_frames']),
    }
    document = export_prediction_artifact(
        records, split_of,
        frame_gap=hyperparameters['frame_gap'],
        n_obs_steps=hyperparameters['n_obs_steps'],
        interval_eps=hyperparameters['interval_eps'],
        success_threshold=args.success_threshold,
        completions=load_completion_answers(dataset_root),
        run=run_block,
        dataset=dataset_block,
        gt_progress_source=(
            args.gt_progress_source
            or f'{dataset_root.name}/data/*.parquet progress column, exported '
               'by annotation.app.exporter per meta/arm_export_manifest.json'),
        no_completion_ceiling=args.no_completion_ceiling,
    )

    problems = validate_prediction_artifact(document)
    if problems:
        for problem in problems[:20]:
            print(f'artifact invariant violated: {problem}', file=sys.stderr)
        raise SystemExit(f'{len(problems)} artifact invariant violations; '
                         'nothing written')

    destination = Path(args.export_artifact)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', encoding='utf-8') as handle:
        json.dump(document, handle, allow_nan=False, separators=(',', ':'))
        handle.write('\n')
    print(f'prediction artifact written to {destination} '
          f'({destination.stat().st_size} bytes, '
          f'{len(document["episodes"])} episodes)')
    return document


def _print_console_summary(report: Mapping[str, Any],
                           output: Optional[Path]) -> None:
    provenance = report['provenance']
    summary = report['summary']
    ramp = report['baselines']['linear_time_ramp']
    print(f"split {provenance.get('split')}: "
          f"{provenance.get('episode_count')} episodes / "
          f"{provenance.get('frames')} frames, stride "
          f"{provenance.get('stride')}, frame_gap "
          f"{provenance.get('frame_gap')}, interval_eps "
          f"{provenance.get('interval_eps')}")
    print(f"linear time ramp: frame-weighted MAE "
          f"{ramp['frame_weighted_mae']}, Spearman mean "
          f"{ramp['spearman']['mean']}")

    if not summary.get('model_evaluated', False):
        stats = summary['ground_truth_labels']
        print(f"baselines-only run: no model metrics computed. Ground-truth "
              f"interval labels over {stats['windows']} windows at stride "
              f"{stats['stride']}: {stats['counts']} "
              f"(fractions {stats['fractions']}), regressive labels in "
              f"episodes {stats['episodes_with_regressive_label']}")
    else:
        interval = summary['interval']
        print(f"interval: accuracy {interval['accuracy']}, macro-F1 "
              f"{interval['macro_f1']}, macro recall "
              f"{interval['macro_recall']}")
        for label in ('-1', '0', '1'):
            entry = interval['per_class'][label]
            print(f"  class {label:>2} ({entry['name']:<11}): P "
                  f"{entry['precision']} R {entry['recall']} F1 {entry['f1']} "
                  f"support {entry['support']}")
        always = report['baselines']['always_progressive']
        print(f"  always-+1 baseline: accuracy {always['accuracy']}, macro-F1 "
              f"{always['macro_f1']}")
        success = summary['success']
        print(f"success @ {success['threshold']}: P {success['precision']} R "
              f"{success['recall']} F1 {success['f1']} "
              f"(positives {success['support_positive']})")
        progress = summary['progress']
        print(f"progress: Spearman mean {progress['spearman']['mean']}, "
              f"Pearson mean {progress['pearson']['mean']}, frame-weighted MAE "
              f"{progress['frame_weighted_mae']}")
        print('checks:')
        for key, entry in summary['checks'].items():
            mark = 'PASS' if entry['passed'] else 'FAIL'
            print(f"  [{mark}] {key}: {entry['value']} {entry['comparison']} "
                  f"{entry['threshold']}")
        print(f"overall: {'PASS' if summary['passed'] else 'FAIL'}")

    if output is not None:
        print(f'report written to {output}')


if __name__ == '__main__':
    raise SystemExit(main())
