#!/usr/bin/env python3
"""Characterize the ARM interval labels induced by frame_gap / interval_eps.

The ARM interval head is trained on the sign of consecutive ``progress`` deltas
inside a causal window, with a deadband of ``interval_eps``. This tool replays
exactly the window construction and labelling rule of
``FluxVLA/fluxvla/datasets/arm_dataset.py`` over the train episodes, sweeps
``frame_gap`` against ``interval_eps``, and reports the induced class balance.

It also reports the linear-time-ramp baseline (Spearman and MAE against the
annotated progress), which is the reference a trained ARM has to beat.

Mirrored FluxVLA behaviour:

* ``ARMDataset._compute_causal_indices`` (lines 88-96): the window is
  ``[t - k*gap, ..., t]`` for ``k = n_obs_steps..0``, every index clamped into
  ``[episode_start, episode_end - 1]``. Near the episode start this repeats the
  first frame, which yields intervals whose delta is identically zero.
* ``ARMDataset._compute_interval_targets_from_progress`` (lines 98-105):
  ``delta > eps -> +1``, ``delta < -eps -> -1``, otherwise ``0``, using strict
  comparisons on the ``n_obs_steps`` consecutive deltas of the window.
* ``ParquetDataset.__len__`` / ``SARMDataset.episode_ranges``: every parquet row
  is one sample, so an episode of length ``L`` contributes ``L`` windows.

Usage::

    tools/arm_data/.venv/bin/python tools/arm_data/analyze_intervals.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Dict, Iterable, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / 'datasets' / 'kuka_assemble_arm_v3'
DEFAULT_SPLIT_FILE = REPO_ROOT / 'splits' / 'kuka_assemble_split.json'
DEFAULT_JSON_OUTPUT = REPO_ROOT / 'analysis' / 'interval_label_stats.json'
DEFAULT_MD_OUTPUT = REPO_ROOT / 'analysis' / 'interval_label_stats.md'

DEFAULT_N_OBS_STEPS = 4
DEFAULT_FRAME_GAPS = (15, 30, 45, 60)
DEFAULT_INTERVAL_EPS = (1e-4, 1e-3, 5e-3, 1e-2)

LABELS = (-1, 0, 1)
LABEL_NAMES = {-1: 'regressive', 0: 'neutral', 1: 'progressive'}

# Selection constraints for the recommended cell. See ``recommend``.
DEFAULT_MIN_UNCLAMPED_WINDOW_FRACTION = 0.85
DEFAULT_MIN_INTERVAL_SECONDS = 1.0


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EpisodeProgress:
    index: int
    progress: np.ndarray

    @property
    def length(self) -> int:
        return int(self.progress.size)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def load_progress(root: Path) -> Dict[int, EpisodeProgress]:
    """Read the dense per-frame ``progress`` column for every episode."""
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


def load_fps(root: Path) -> float:
    info = _read_json(root / 'meta' / 'info.json')
    return float(info['fps'])


def load_split(path: Path) -> Dict[str, List[int]]:
    document = _read_json(path)
    return {name: [int(i) for i in document[name]]
            for name in ('train', 'val', 'test')}


# --------------------------------------------------------------------------- #
# FluxVLA window construction and labelling
# --------------------------------------------------------------------------- #
def causal_window_indices(length: int, frame_gap: int,
                          n_obs_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build the causal windows of every frame of one episode.

    Mirrors ``ARMDataset._compute_causal_indices``. FluxVLA works in global
    parquet row indices clamped to ``[episode_start, episode_end - 1]``; because
    an episode occupies a contiguous row range, that is identical to working in
    episode-local indices clamped to ``[0, length - 1]``.

    Returns the clamped indices and the unclamped (possibly negative) ones, both
    of shape ``(length, n_obs_steps + 1)``; the second is what identifies the
    windows that FluxVLA pads by repeating the first frame.
    """
    steps = np.arange(n_obs_steps, -1, -1, dtype=np.int64)
    raw = np.arange(length, dtype=np.int64)[:, None] - steps[None, :] * frame_gap
    return np.clip(raw, 0, length - 1), raw


def interval_labels(deltas: np.ndarray, interval_eps: float) -> np.ndarray:
    """Map progress deltas to tri-state labels.

    Mirrors ``ARMDataset._compute_interval_targets_from_progress``.
    """
    labels = np.zeros_like(deltas, dtype=np.int64)
    labels[deltas > interval_eps] = 1
    labels[deltas < -interval_eps] = -1
    return labels


@dataclass(frozen=True)
class WindowGeometry:
    """Progress deltas and clamping structure for one ``frame_gap``.

    ``deltas`` has shape ``(windows, n_obs_steps)``; ``padded`` marks the
    intervals whose two endpoints resolve to the same row after clamping, so
    their delta is zero by construction rather than by observation;
    ``clamped_window`` marks the windows that use at least one clamped frame.
    """
    deltas: np.ndarray
    padded: np.ndarray
    clamped_window: np.ndarray
    windows_per_episode: List[int]
    unclamped_windows_per_episode: List[int]


def build_geometry(episodes: Sequence[EpisodeProgress], frame_gap: int,
                   n_obs_steps: int) -> WindowGeometry:
    """Assemble the causal-window deltas of every episode for one ``frame_gap``."""
    deltas: List[np.ndarray] = []
    padded: List[np.ndarray] = []
    clamped: List[np.ndarray] = []
    windows: List[int] = []
    unclamped: List[int] = []

    for episode in episodes:
        length = episode.length
        indices, raw = causal_window_indices(length, frame_gap, n_obs_steps)
        values = episode.progress[indices]
        deltas.append(values[:, 1:] - values[:, :-1])
        padded.append(indices[:, :-1] == indices[:, 1:])
        clamped.append((raw < 0).any(axis=1))
        windows.append(length)
        unclamped.append(int(max(0, length - n_obs_steps * frame_gap)))

    return WindowGeometry(
        deltas=np.concatenate(deltas),
        padded=np.concatenate(padded),
        clamped_window=np.concatenate(clamped),
        windows_per_episode=windows,
        unclamped_windows_per_episode=unclamped,
    )


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _class_summary(labels: np.ndarray) -> Dict[str, Any]:
    total = int(labels.size)
    counts = {str(label): int((labels == label).sum()) for label in LABELS}
    fractions = {key: _round(value / total) if total else 0.0
                 for key, value in counts.items()}
    majority = max(fractions, key=lambda key: fractions[key]) if total else None
    return {
        'intervals': total,
        'counts': counts,
        'fractions': fractions,
        'majority_class': int(majority) if majority is not None else None,
        'majority_fraction': fractions[majority] if majority is not None else None,
    }


def _int_stats(values: Sequence[int]) -> Dict[str, Any]:
    if not values:
        return {'min': None, 'max': None, 'mean': None, 'median': None,
                'total': 0}
    return {
        'min': int(min(values)),
        'max': int(max(values)),
        'mean': _round(statistics.fmean(values), 1),
        'median': _round(statistics.median(values), 1),
        'total': int(sum(values)),
    }


def sweep_cell(geometry: WindowGeometry, frame_gap: int, interval_eps: float,
               fps: float) -> Dict[str, Any]:
    """Label statistics for one ``(frame_gap, interval_eps)`` cell."""
    labels = interval_labels(geometry.deltas, interval_eps)
    unclamped = ~geometry.clamped_window

    zero_labels = labels == 0
    zero_total = int(zero_labels.sum())
    padded_zero = int((zero_labels & geometry.padded).sum())

    cell: Dict[str, Any] = {
        'frame_gap': frame_gap,
        'interval_eps': interval_eps,
        'interval_seconds': _round(frame_gap / fps, 3),
        'all_windows': _class_summary(labels),
        'unclamped_windows': _class_summary(labels[unclamped]),
        # The progress reconstruction in FluxVLA consumes only the last interval
        # of the window, so its balance is tracked separately.
        'last_interval': _class_summary(labels[:, -1]),
        'windows': {
            'total': int(labels.shape[0]),
            'per_episode': _int_stats(geometry.windows_per_episode),
            'unclamped_total': int(unclamped.sum()),
            'unclamped_per_episode':
            _int_stats(geometry.unclamped_windows_per_episode),
            'unclamped_fraction': _round(float(unclamped.mean())),
        },
        'windows_with_non_progressive_label': {
            'all_windows': _round(float((labels != 1).any(axis=1).mean())),
            'unclamped_windows':
            _round(float((labels[unclamped] != 1).any(axis=1).mean()))
            if unclamped.any() else None,
        },
        # Share of the neutral labels whose two endpoints are the same row, i.e.
        # start-of-episode padding rather than an observed stall.
        'neutral_from_start_padding': _round(padded_zero / zero_total)
        if zero_total else None,
    }
    return cell


def split_label_balance(episodes: Sequence[EpisodeProgress], frame_gap: int,
                        interval_eps: float, n_obs_steps: int,
                        fps: float) -> Dict[str, Any]:
    """The recommended cell's label counts for one split.

    The sweep runs over train only; this is what tells the reader whether the
    held-out splits carry enough ``-1`` labels for three-class interval accuracy
    to mean anything on them.
    """
    cell = sweep_cell(build_geometry(episodes, frame_gap, n_obs_steps),
                      frame_gap, interval_eps, fps)
    return {
        'episodes': len(episodes),
        'frames': sum(episode.length for episode in episodes),
        'windows': cell['windows']['total'],
        'all_windows': cell['all_windows'],
        'last_interval': cell['last_interval'],
    }


def run_sweep(episodes: Sequence[EpisodeProgress], frame_gaps: Sequence[int],
              interval_eps_values: Sequence[float], n_obs_steps: int,
              fps: float) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    for frame_gap in frame_gaps:
        geometry = build_geometry(episodes, frame_gap, n_obs_steps)
        for interval_eps in interval_eps_values:
            cells.append(sweep_cell(geometry, frame_gap, interval_eps, fps))
    return cells


# --------------------------------------------------------------------------- #
# Linear time ramp baseline
# --------------------------------------------------------------------------- #
def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties resolved to their average, as Spearman requires."""
    order = np.argsort(values, kind='stable')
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


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ranks_a = average_ranks(a)
    ranks_b = average_ranks(b)
    ranks_a = ranks_a - ranks_a.mean()
    ranks_b = ranks_b - ranks_b.mean()
    denominator = float(np.linalg.norm(ranks_a) * np.linalg.norm(ranks_b))
    if denominator == 0.0:
        return float('nan')
    return float(ranks_a @ ranks_b / denominator)


def linear_time_ramp(length: int) -> np.ndarray:
    """``frame_index / (length - 1)``, the trivial progress predictor."""
    if length == 1:
        return np.zeros(1, dtype=np.float64)
    return np.arange(length, dtype=np.float64) / (length - 1)


def _float_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {'min': None, 'max': None, 'mean': None, 'median': None,
                'std': None}
    return {
        'min': _round(min(values)),
        'max': _round(max(values)),
        'mean': _round(statistics.fmean(values)),
        'median': _round(statistics.median(values)),
        'std': _round(statistics.pstdev(values)) if len(values) > 1 else 0.0,
    }


def ramp_baseline(episodes: Sequence[EpisodeProgress]) -> Dict[str, Any]:
    """Spearman and MAE of the linear time ramp against annotated progress."""
    per_episode = []
    for episode in episodes:
        ramp = linear_time_ramp(episode.length)
        residual = np.abs(episode.progress - ramp)
        per_episode.append({
            'episode_index': episode.index,
            'length': episode.length,
            'spearman': _round(spearman(episode.progress, ramp)),
            'mae': _round(float(residual.mean())),
            'max_abs_error': _round(float(residual.max())),
        })

    frames = sum(item['length'] for item in per_episode)
    pooled_mae = (sum(item['mae'] * item['length'] for item in per_episode)
                  / frames) if frames else None
    return {
        'episodes': len(per_episode),
        'frames': frames,
        'spearman': _float_stats([item['spearman'] for item in per_episode]),
        'mae': _float_stats([item['mae'] for item in per_episode]),
        'max_abs_error':
        _float_stats([item['max_abs_error'] for item in per_episode]),
        'frame_weighted_mae': (_round(pooled_mae)
                               if pooled_mae is not None else None),
        'per_episode': per_episode,
    }


# --------------------------------------------------------------------------- #
# Shape of the annotated progress curve
# --------------------------------------------------------------------------- #
FLAT_TOLERANCE = 1e-9


def _run_lengths(mask: np.ndarray) -> List[int]:
    """Lengths of the consecutive ``True`` runs of a boolean array."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return (edges[1::2] - edges[::2]).tolist()


def progress_structure(episodes: Sequence[EpisodeProgress]) -> Dict[str, Any]:
    """Plateau and slope statistics of the annotated curve.

    The curve is piecewise linear between annotation keypoints, so the neutral
    and regressive interval labels can only come from its flat and decreasing
    segments. Their extent bounds what any ``(frame_gap, interval_eps)`` choice
    can surface.
    """
    plateau_runs: List[int] = []
    flat_frames = 0
    total_deltas = 0
    positive_slopes: List[np.ndarray] = []
    decreasing_episodes: List[Dict[str, Any]] = []

    for episode in episodes:
        deltas = np.diff(episode.progress)
        flat = np.abs(deltas) <= FLAT_TOLERANCE
        plateau_runs.extend(_run_lengths(flat))
        flat_frames += int(flat.sum())
        total_deltas += int(deltas.size)
        positive_slopes.append(deltas[deltas > FLAT_TOLERANCE])
        decreasing = deltas < -FLAT_TOLERANCE
        if decreasing.any():
            decreasing_episodes.append({
                'episode_index': episode.index,
                'decreasing_frames': int(decreasing.sum()),
                'total_decrease': _round(float(deltas[decreasing].sum()), 6),
            })

    slopes = np.concatenate(positive_slopes) if positive_slopes else np.empty(0)
    return {
        'plateau_runs': {
            'count': len(plateau_runs),
            **_int_stats(plateau_runs),
            'frame_fraction': _round(flat_frames / total_deltas)
            if total_deltas else None,
        },
        'per_frame_slope_while_advancing': {
            'median': _round(float(np.median(slopes)), 6) if slopes.size else None,
            'mean': _round(float(slopes.mean()), 6) if slopes.size else None,
        },
        'episodes_with_decreasing_progress': decreasing_episodes,
    }


# --------------------------------------------------------------------------- #
# Recommendation
# --------------------------------------------------------------------------- #
def recommend(cells: Sequence[Mapping[str, Any]],
              min_unclamped_window_fraction: float,
              min_interval_seconds: float) -> Dict[str, Any]:
    """Pick a starting ``(frame_gap, interval_eps)`` under explicit constraints.

    The bead target -- majority class below ~0.85 -- is only met by the widest
    gaps, and there only because start-of-episode padding inflates the neutral
    class (see ``neutral_from_start_padding``). The selection therefore keeps
    two hard constraints and then optimizes the balance that actually matters:

    1. at least ``min_unclamped_window_fraction`` of the windows must lie fully
       inside their episode, so most samples carry real history rather than a
       repeated first frame;
    2. one interval must span at least ``min_interval_seconds``, below which the
       visual difference between "moving" and "stalled" is too small to be read
       off frame features;
    3. among the survivors, minimize the majority fraction of the last interval,
       which is the label progress reconstruction consumes at inference; ties
       break on the all-window majority fraction and then on the smaller gap.
    """
    survivors = [
        cell for cell in cells
        if cell['windows']['unclamped_fraction'] >= min_unclamped_window_fraction
        and cell['interval_seconds'] >= min_interval_seconds
    ]
    pool = survivors or list(cells)
    best = min(pool,
               key=lambda cell: (cell['last_interval']['majority_fraction'],
                                 cell['all_windows']['majority_fraction'],
                                 cell['frame_gap']))
    return {
        'frame_gap': best['frame_gap'],
        'interval_eps': best['interval_eps'],
        'constraints': {
            'min_unclamped_window_fraction': min_unclamped_window_fraction,
            'min_interval_seconds': min_interval_seconds,
            'objective': 'minimize last-interval majority fraction',
        },
        'candidates_passing_constraints': [
            {'frame_gap': cell['frame_gap'], 'interval_eps': cell['interval_eps']}
            for cell in survivors
        ],
        'constraints_satisfiable': bool(survivors),
        'selected_cell': {
            'all_windows_majority_fraction':
            best['all_windows']['majority_fraction'],
            'unclamped_windows_majority_fraction':
            best['unclamped_windows']['majority_fraction'],
            'last_interval_majority_fraction':
            best['last_interval']['majority_fraction'],
            'unclamped_window_fraction': best['windows']['unclamped_fraction'],
            'neutral_from_start_padding': best['neutral_from_start_padding'],
        },
    }


# --------------------------------------------------------------------------- #
# Document assembly
# --------------------------------------------------------------------------- #
def _relative_to_repo(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def build_document(dataset_root: Path, split_file: Path,
                   split_name: str, split: Mapping[str, Sequence[int]],
                   all_episodes: Mapping[int, EpisodeProgress],
                   fps: float, n_obs_steps: int, frame_gaps: Sequence[int],
                   interval_eps_values: Sequence[float],
                   min_unclamped_window_fraction: float,
                   min_interval_seconds: float) -> Dict[str, Any]:
    episodes = [all_episodes[index] for index in split[split_name]]
    cells = run_sweep(episodes, frame_gaps, interval_eps_values, n_obs_steps,
                      fps)

    document: Dict[str, Any] = {
        'generated_by': 'tools/arm_data/analyze_intervals.py',
        'dataset_root': _relative_to_repo(dataset_root),
        'split_file': _relative_to_repo(split_file),
        'split': split_name,
        'fps': fps,
        'window': {
            'n_obs_steps': n_obs_steps,
            'frames_per_window': n_obs_steps + 1,
            'intervals_per_window': n_obs_steps,
            'construction': 'causal [t - k*frame_gap, ..., t], clamped into the '
                           'episode (FluxVLA ARMDataset._compute_causal_indices)',
            'labelling': 'delta > eps -> +1, delta < -eps -> -1, else 0 '
                         '(FluxVLA ARMDataset.'
                         '_compute_interval_targets_from_progress)',
            'sampling': 'one window per parquet row',
            'label_names': {str(label): name
                            for label, name in LABEL_NAMES.items()},
        },
        'episodes': {
            'count': len(episodes),
            'frames': sum(episode.length for episode in episodes),
            'indices': [episode.index for episode in episodes],
        },
        'progress_structure': progress_structure(episodes),
        'decreasing_progress_episodes_by_split': {
            name: [item['episode_index'] for item in progress_structure(
                [all_episodes[index] for index in indices]
            )['episodes_with_decreasing_progress']]
            for name, indices in split.items()
        },
        'sweep': cells,
        'baseline_linear_time_ramp': {
            name: ramp_baseline([all_episodes[index] for index in indices])
            for name, indices in split.items()
        },
        'recommendation': recommend(cells, min_unclamped_window_fraction,
                                    min_interval_seconds),
    }
    recommendation = document['recommendation']
    document['recommended_cell_by_split'] = {
        name: split_label_balance([all_episodes[index] for index in indices],
                                  recommendation['frame_gap'],
                                  recommendation['interval_eps'], n_obs_steps,
                                  fps)
        for name, indices in split.items()
    }
    return document


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def _fmt_sci(value: float, digits: int = 0) -> str:
    """Scientific notation without the zero-padded exponent: ``1e-2``."""
    mantissa, exponent = f'{value:.{digits}e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def _fmt_eps(value: float) -> str:
    return _fmt_sci(value)


def _sweep_table(cells: Sequence[Mapping[str, Any]]) -> List[str]:
    header = ('| frame_gap | interval_eps | -1 | 0 | +1 | f(-1) | f(0) | f(+1) '
              '| majority | windows w/ non-+1 |')
    rows = [header, '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: '
            '| ---: | ---: |']
    for cell in cells:
        counts = cell['all_windows']['counts']
        fractions = cell['all_windows']['fractions']
        rows.append(
            f"| {cell['frame_gap']} | {_fmt_eps(cell['interval_eps'])} "
            f"| {counts['-1']} | {counts['0']} | {counts['1']} "
            f"| {fractions['-1']:.4f} | {fractions['0']:.4f} "
            f"| {fractions['1']:.4f} "
            f"| {cell['all_windows']['majority_fraction']:.3f} "
            f"| {cell['windows_with_non_progressive_label']['all_windows']:.3f} |")
    return rows


def _genuine_table(cells: Sequence[Mapping[str, Any]]) -> List[str]:
    rows = ['| frame_gap | interval_eps | majority (all) | majority (unclamped) '
            '| majority (last interval) | unclamped windows/ep | neutral from '
            'padding |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cell in cells:
        padding = cell['neutral_from_start_padding']
        rows.append(
            f"| {cell['frame_gap']} | {_fmt_eps(cell['interval_eps'])} "
            f"| {cell['all_windows']['majority_fraction']:.3f} "
            f"| {cell['unclamped_windows']['majority_fraction']:.3f} "
            f"| {cell['last_interval']['majority_fraction']:.3f} "
            f"| {cell['windows']['unclamped_per_episode']['mean']:.0f} "
            f"| {padding:.3f} |")
    return rows


def _join_numbers(values: Iterable[int]) -> str:
    """``'15'`` / ``'15 and 30'`` / ``'15, 30 and 45'``, or ``'none'``."""
    items = [str(value) for value in values]
    if not items:
        return 'none'
    if len(items) == 1:
        return items[0]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _paragraphs(*blocks: str) -> List[str]:
    """Interleave blank lines between markdown blocks."""
    lines: List[str] = []
    for block in blocks:
        lines.append(block)
        lines.append('')
    return lines


class _SweepView:
    """Convenience accessors over the sweep cells for the report prose."""

    def __init__(self, cells: Sequence[Mapping[str, Any]]) -> None:
        self.cells = list(cells)
        self.gaps = sorted({cell['frame_gap'] for cell in cells})
        self.eps_values = sorted({cell['interval_eps'] for cell in cells})

    def by_gap(self, frame_gap: int) -> List[Mapping[str, Any]]:
        return [cell for cell in self.cells if cell['frame_gap'] == frame_gap]

    def cell(self, frame_gap: int, interval_eps: float) -> Mapping[str, Any]:
        for candidate in self.cells:
            if (candidate['frame_gap'] == frame_gap
                    and candidate['interval_eps'] == interval_eps):
                return candidate
        raise KeyError((frame_gap, interval_eps))

    def best_last_interval(self, frame_gap: int) -> float:
        return min(cell['last_interval']['majority_fraction']
                   for cell in self.by_gap(frame_gap))

    def span(self, path: Sequence[str]) -> Tuple[float, float]:
        values = []
        for cell in self.cells:
            node: Any = cell
            for key in path:
                node = node[key]
            values.append(node)
        return min(values), max(values)


def _header_section(document: Mapping[str, Any]) -> List[str]:
    window = document['window']
    episodes = document['episodes']
    return _paragraphs(
        '# ARM interval label statistics',
        f"Dataset `{document['dataset_root']}`, split `{document['split']}` from "
        f"`{document['split_file']}`: {episodes['count']} episodes, "
        f"{episodes['frames']} frames at {document['fps']:g} fps.",
        f"Each sample is a causal window of {window['frames_per_window']} frames "
        f"(`n_obs_steps = {window['n_obs_steps']}`) yielding "
        f"{window['intervals_per_window']} interval labels. Window construction "
        'and labelling replicate `FluxVLA/fluxvla/datasets/arm_dataset.py` '
        '(`_compute_causal_indices`, '
        '`_compute_interval_targets_from_progress`), and every parquet row is '
        'one sample, so an episode of length `L` contributes `L` windows and '
        f"`{window['intervals_per_window']}L` labels.",
    )


def _sweep_section(view: _SweepView) -> List[str]:
    reference = view.cells[0]['windows']['per_episode']
    lines = _paragraphs('## Sweep')
    lines += _sweep_table(view.cells)
    lines.append('')
    lines += _paragraphs(
        'Windows per episode are identical in every cell — one per frame: '
        f"{reference['min']}–{reference['max']} (mean {reference['mean']:.0f}, "
        f"{reference['total']} in total). What `frame_gap` changes is how many "
        'of them fit entirely inside their episode. The rest are padded by '
        'clamping to the first frame, which produces intervals whose delta is '
        'zero by construction rather than by observation.',
        '## Where the neutral labels come from',
    )
    lines += _genuine_table(view.cells)
    lines.append('')
    lines += _paragraphs(
        '`majority (unclamped)` restricts to windows with '
        '`t >= n_obs_steps * frame_gap`, which use no padded frame. '
        '`majority (last interval)` covers the single interval that FluxVLA '
        'progress reconstruction consumes at inference (`docs/arm.md`: "take the '
        'last interval prediction in the causal window as the step delta"). '
        '`neutral from padding` is the share of the 0 labels whose delta is zero '
        'only because both of its endpoints clamped to the same row.',
    )
    return lines


def _baseline_section(document: Mapping[str, Any]) -> List[str]:
    lines = _paragraphs(
        '## Linear time ramp baseline',
        'The trivial predictor `progress_hat(t) = frame_index / (length - 1)`, '
        'scored against the annotated progress. This is the reference a trained '
        'ARM has to beat.',
    )
    lines += [
        '| split | episodes | Spearman mean | Spearman median | Spearman min '
        '| MAE mean | MAE max | frame-weighted MAE |',
        '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, stats in document['baseline_linear_time_ramp'].items():
        lines.append(
            f"| {name} | {stats['episodes']} "
            f"| {stats['spearman']['mean']:.4f} "
            f"| {stats['spearman']['median']:.4f} "
            f"| {stats['spearman']['min']:.4f} "
            f"| {stats['mae']['mean']:.4f} | {stats['mae']['max']:.4f} "
            f"| {stats['frame_weighted_mae']:.4f} |")
    train = document['baseline_linear_time_ramp']['train']
    mae_by_split = '; '.join(
        f"{name} {stats['frame_weighted_mae']:.4f}"
        for name, stats in document['baseline_linear_time_ramp'].items())
    lines.append('')
    lines += _paragraphs(
        f"Spearman saturates: the ramp scores {train['spearman']['mean']:.4f} "
        'on train because curve-mode progress is almost monotone in time, so '
        'rank correlation cannot separate a good progress model from the clock. '
        f"The discriminating numbers are MAE — {mae_by_split} "
        f"— and the worst-episode Spearman, {train['spearman']['min']:.4f}, which "
        'comes from the episodes where the annotator drew a stall or a '
        'regression; those are exactly the episodes a learned reward is supposed '
        'to get right.')
    return lines


def _recommendation_section(document: Mapping[str, Any],
                            view: _SweepView) -> List[str]:
    window = document['window']
    plateaus = document['progress_structure']['plateau_runs']
    slope = document['progress_structure']['per_frame_slope_while_advancing']
    recommendation = document['recommendation']
    constraints = recommendation['constraints']
    selected = recommendation['selected_cell']
    chosen = view.cell(recommendation['frame_gap'],
                       recommendation['interval_eps'])
    widest, narrowest = view.gaps[-1], view.gaps[0]
    coarse_eps, fine_eps = view.eps_values[-1], view.eps_values[0]
    median_slope = slope['median']
    eps_frames = coarse_eps / median_slope if median_slope else float('nan')
    positive_span = view.span(('all_windows', 'fractions', '1'))
    negative_span = view.span(('all_windows', 'fractions', '-1'))
    widest_padding = max(cell['neutral_from_start_padding']
                         for cell in view.by_gap(widest))
    widest_unclamped = min(cell['unclamped_windows']['majority_fraction']
                           for cell in view.by_gap(widest))
    padding_rejected = _join_numbers(
        gap for gap in view.gaps
        if view.by_gap(gap)[0]['windows']['unclamped_fraction']
        < constraints['min_unclamped_window_fraction'])
    duration_rejected = _join_numbers(
        gap for gap in view.gaps
        if view.by_gap(gap)[0]['interval_seconds']
        < constraints['min_interval_seconds'])
    decreasing = document['decreasing_progress_episodes_by_split']
    by_split = document['recommended_cell_by_split']
    held_out_without_negatives = [name for name in ('val', 'test')
                                  if not decreasing.get(name)]
    train_baseline = document['baseline_linear_time_ramp']['train']

    lines = _paragraphs(
        '## Recommendation',
        f"**`frame_gap = {recommendation['frame_gap']}`, `interval_eps = "
        f"{_fmt_eps(recommendation['interval_eps'])}`** — "
        f"{chosen['interval_seconds']:g} s per interval and "
        f"{chosen['interval_seconds'] * window['intervals_per_window']:g} s of "
        'causal context.',
        'Reasoning:',
    )
    lines += _paragraphs(
        '1. **A majority below 0.85 is not reachable on real labels.** '
        f"Progressive labels take {positive_span[0]:.3f}–{positive_span[1]:.3f} "
        'of all intervals across the sweep. The cells that do dip under 0.85 are '
        f"the widest gaps, and they get there by padding: at `frame_gap = "
        f"{widest}`, {widest_padding:.0%} of the neutral labels are "
        'start-of-episode padding, and on windows that lie fully inside their '
        f"episode the majority climbs back to {widest_unclamped:.3f}. Widening "
        'the gap to hit the target would train the interval head on repeated '
        'first frames, not on observed stalls.',

        '2. **Genuine balance improves as the gap shrinks.** On the last '
        'interval the majority fraction is '
        + ', '.join(f"{view.best_last_interval(gap):.3f} at gap {gap}"
                    for gap in view.gaps)
        + f". Annotated stalls run for a median of {plateaus['median']:.0f} "
          f"frames ({plateaus['count']} plateaus covering "
          f"{plateaus['frame_fraction']:.1%} of frames), so a "
          f"{narrowest}- or {view.gaps[1]}-frame interval can sit inside one "
          f"whereas a {widest}-frame interval almost never can. That is the "
          'whole reason the neutral class shrinks as the gap grows.',

        f"3. **Only `interval_eps = {_fmt_eps(coarse_eps)}` does anything.** "
        f"Progress advances by a median of {_fmt_sci(median_slope, 1)} per frame "
        f"while it advances, so {_fmt_eps(fine_eps)} and "
        f"{_fmt_eps(view.eps_values[1])} sit below one frame of nominal motion "
        'and are indistinguishable in the tables. '
        f"{_fmt_eps(coarse_eps)} corresponds to about {eps_frames:.0f} frames of "
        'nominal motion, so it is the only value that converts a partially '
        'stalled interval into a neutral label — which is what a deadband is '
        'for.',

        f"4. **The two constraints.** At least "
        f"{constraints['min_unclamped_window_fraction']:.0%} of windows must be "
        f"unpadded, which eliminates gap {padding_rejected}; and one interval "
        f"must span at least {constraints['min_interval_seconds']:g} s, below "
        'which the difference between slow motion and a stall is too small to '
        f"read from frame features, which eliminates gap {duration_rejected}. "
        f"{len(recommendation['candidates_passing_constraints'])} of "
        f"{len(view.cells)} cells satisfy both, and the objective "
        f"({constraints['objective']}) picks among them.",

        '5. **What the choice costs.** The selected cell holds '
        f"{selected['all_windows_majority_fraction']:.3f} majority over all "
        f"intervals, {selected['last_interval_majority_fraction']:.3f} on the "
        'last interval, and '
        f"{chosen['windows']['unclamped_per_episode']['mean']:.0f} unpadded "
        f"windows per episode ({chosen['windows']['unclamped_fraction']:.1%} of "
        'all windows).',
    )
    lines += _paragraphs(
        'The interval head will still see a skewed target, so class weighting or '
        'a focal term on the interval cross-entropy is expected. If it collapses '
        f"to constant +1, move to `frame_gap = {narrowest}` (last-interval "
        f"majority {view.best_last_interval(narrowest):.3f}, the best in the "
        'sweep) rather than widening the gap.',

        'Regressive labels are rare in every cell '
        f"({negative_span[0]:.4f}–{negative_span[1]:.4f}) and come from the "
        f"episodes with decreasing annotated progress: "
        f"train {decreasing.get('train') or 'none'}, "
        f"val {decreasing.get('val') or 'none'}, "
        f"test {decreasing.get('test') or 'none'}."
        + (f" Because {' and '.join(held_out_without_negatives)} contain none, "
           '-1 recall cannot be measured on held-out data with this split.'
           if held_out_without_negatives else
           ' At the recommended cell the held-out splits carry '
           + ' and '.join(
               f"{by_split[name]['all_windows']['counts']['-1']} -1 labels in "
               f"{name} ({by_split[name]['all_windows']['fractions']['-1']:.4f} "
               'of its intervals)'
               for name in ('val', 'test'))
           + ', so three-class interval accuracy is measurable on held-out '
             'episodes — but at that rate a single held-out episode drives the '
             '-1 recall, so report it with its support alongside.'),

        'The bar to beat: the linear time ramp already reaches Spearman '
        f"{train_baseline['spearman']['mean']:.4f} on train "
        f"(worst episode {train_baseline['spearman']['min']:.4f}) at a "
        f"frame-weighted MAE of {train_baseline['frame_weighted_mae']:.4f}. A "
        'reconstructed ARM progress curve that does not clear this is not adding '
        'anything the clock does not already provide.',

        f"**Start from `frame_gap = {recommendation['frame_gap']}`, "
        f"`interval_eps = {_fmt_eps(recommendation['interval_eps'])}`.**",
    )
    return lines


def render_markdown(document: Mapping[str, Any]) -> str:
    view = _SweepView(document['sweep'])
    lines = _header_section(document)
    lines += _sweep_section(view)
    lines += _baseline_section(document)
    lines += _recommendation_section(document, view)
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset-root', type=Path,
                        default=DEFAULT_DATASET_ROOT,
                        help='root holding meta/, data/ and videos/')
    parser.add_argument('--split-file', type=Path, default=DEFAULT_SPLIT_FILE,
                        help='split JSON written by make_split.py')
    parser.add_argument('--split', default='train',
                        choices=('train', 'val', 'test'),
                        help='split the sweep runs over')
    parser.add_argument('--output-json', type=Path, default=DEFAULT_JSON_OUTPUT,
                        help='statistics JSON to write')
    parser.add_argument('--output-md', type=Path, default=DEFAULT_MD_OUTPUT,
                        help='markdown summary to write')
    parser.add_argument('--n-obs-steps', type=int, default=DEFAULT_N_OBS_STEPS,
                        help='history frames before the current frame')
    parser.add_argument('--frame-gaps', type=int, nargs='+',
                        default=list(DEFAULT_FRAME_GAPS),
                        help='frame_gap values to sweep')
    parser.add_argument('--interval-eps', type=float, nargs='+',
                        default=list(DEFAULT_INTERVAL_EPS),
                        help='interval_eps values to sweep')
    parser.add_argument('--min-unclamped-window-fraction', type=float,
                        default=DEFAULT_MIN_UNCLAMPED_WINDOW_FRACTION,
                        help='minimum share of windows that must be unpadded')
    parser.add_argument('--min-interval-seconds', type=float,
                        default=DEFAULT_MIN_INTERVAL_SECONDS,
                        help='minimum duration one interval must span')
    return parser.parse_args(argv)


def write_json(document: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(document, handle, indent=2)
        handle.write('\n')


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        handle.write(text)


def print_summary(document: Mapping[str, Any]) -> None:
    recommendation = document['recommendation']
    print(f"split {document['split']}: {document['episodes']['count']} episodes · "
          f"{document['episodes']['frames']} frames")
    print()
    print(f"{'gap':>5} {'eps':>8} {'f(-1)':>8} {'f(0)':>8} {'f(+1)':>8} "
          f"{'major':>7} {'last':>7} {'unpad':>7}")
    for cell in document['sweep']:
        fractions = cell['all_windows']['fractions']
        print(f"{cell['frame_gap']:>5} {cell['interval_eps']:>8.0e} "
              f"{fractions['-1']:>8.4f} {fractions['0']:>8.4f} "
              f"{fractions['1']:>8.4f} "
              f"{cell['all_windows']['majority_fraction']:>7.3f} "
              f"{cell['last_interval']['majority_fraction']:>7.3f} "
              f"{cell['windows']['unclamped_fraction']:>7.3f}")
    print()
    for name, stats in document['baseline_linear_time_ramp'].items():
        print(f"linear ramp {name:<5} spearman {stats['spearman']['mean']:.4f} "
              f"(median {stats['spearman']['median']:.4f}, "
              f"min {stats['spearman']['min']:.4f}) · "
              f"MAE {stats['frame_weighted_mae']:.4f}")
    print()
    print(f"recommended: frame_gap={recommendation['frame_gap']} "
          f"interval_eps={_fmt_eps(recommendation['interval_eps'])}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.dataset_root.resolve()

    episodes = load_progress(root)
    split = load_split(args.split_file)
    missing = sorted(set(sum(split.values(), [])) - set(episodes))
    if missing:
        raise ValueError(f'split references episodes absent from the dataset: '
                         f'{missing}')

    document = build_document(
        dataset_root=root,
        split_file=args.split_file,
        split_name=args.split,
        split=split,
        all_episodes=episodes,
        fps=load_fps(root),
        n_obs_steps=args.n_obs_steps,
        frame_gaps=args.frame_gaps,
        interval_eps_values=args.interval_eps,
        min_unclamped_window_fraction=args.min_unclamped_window_fraction,
        min_interval_seconds=args.min_interval_seconds,
    )

    write_json(document, args.output_json)
    write_text(render_markdown(document), args.output_md)
    print_summary(document)
    print(f'stats: {args.output_json}')
    print(f'report: {args.output_md}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
