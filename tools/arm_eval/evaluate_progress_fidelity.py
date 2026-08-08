#!/usr/bin/env python3
"""Apply strict progress-curve and degradation-event checks to ARM artifacts."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


STRICT_BAR = {
    'frame_weighted_mae': 0.06,
    'episode_median_mae': 0.05,
    'episode_p90_mae': 0.10,
    'worst_episode_mae': 0.18,
    'frame_p90_absolute_error': 0.15,
    'episode_p10_spearman': 0.85,
    'ramp_win_fraction': 0.80,
    'regression_event_recall': 0.75,
    'regression_event_precision': 0.25,
    'regression_episode_coverage': 0.75,
}


@dataclass(frozen=True)
class Event:
    """One contiguous span of negative progress derivatives."""

    start: int
    end: int
    drop: float


def regression_events(curve: Sequence[float], eps: float = 1e-5,
                      min_drop: float = 0.02) -> List[Event]:
    """Group adjacent negative frame derivatives into regression events."""
    values = np.asarray(curve, dtype=np.float64)
    negative = np.flatnonzero(np.diff(values) < -eps) + 1
    if not len(negative):
        return []
    groups: List[List[int]] = [[int(negative[0])]]
    for frame in negative[1:]:
        frame = int(frame)
        if frame == groups[-1][-1] + 1:
            groups[-1].append(frame)
        else:
            groups.append([frame])
    events = [
        Event(start=group[0], end=group[-1],
              drop=float(values[group[0] - 1] - values[group[-1]]))
        for group in groups
    ]
    return [event for event in events if event.drop >= min_drop]


def match_events(gt: Sequence[Event], predicted: Sequence[Event],
                 tolerance: int) -> List[Tuple[int, int]]:
    """Greedily match predicted and GT events within a frame tolerance."""
    candidates: List[Tuple[int, int, int]] = []
    for gt_index, truth in enumerate(gt):
        for pred_index, estimate in enumerate(predicted):
            gap = max(truth.start - estimate.end,
                      estimate.start - truth.end, 0)
            if gap <= tolerance:
                candidates.append((gap, gt_index, pred_index))
    matches: List[Tuple[int, int]] = []
    used_gt, used_pred = set(), set()
    for _, gt_index, pred_index in sorted(candidates):
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index))
    return matches


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    x, y = np.asarray(left, dtype=np.float64), np.asarray(right,
                                                                 dtype=np.float64)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float('nan')
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def linear_ramp(length: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, length, dtype=np.float64)


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _check(value: float, threshold: float, comparison: str) -> Dict[str, Any]:
    passed = value <= threshold if comparison == '<=' else value >= threshold
    return {
        'value': round(value, 6),
        'threshold': threshold,
        'comparison': comparison,
        'passed': bool(passed),
    }


def load_episodes(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    seen = set()
    for path in paths:
        artifact = json.loads(path.read_text(encoding='utf-8'))
        for episode in artifact['episodes']:
            index = int(episode['episode_index'])
            if index in seen:
                raise ValueError(f'duplicate episode {index} across artifacts')
            seen.add(index)
            episodes.append(episode)
    return sorted(episodes, key=lambda item: int(item['episode_index']))


def evaluate(episodes: Sequence[Dict[str, Any]], event_tolerance: int = 30,
             derivative_eps: float = 1e-5,
             min_event_drop: float = 0.02) -> Dict[str, Any]:
    """Evaluate strict curve fidelity and temporally aligned regressions."""
    if not episodes:
        raise ValueError('at least one episode is required')
    details: List[Dict[str, Any]] = []
    all_errors: List[np.ndarray] = []
    total_gt = total_pred = total_matches = covered = regressive_count = 0

    for episode in episodes:
        predicted = np.asarray(episode['predicted_progress'], dtype=np.float64)
        truth = np.asarray(episode['gt_progress'], dtype=np.float64)
        if predicted.shape != truth.shape or predicted.ndim != 1:
            raise ValueError(f"episode {episode['episode_index']}: curve shape mismatch")
        errors = np.abs(predicted - truth)
        all_errors.append(errors)
        mae = float(errors.mean())
        ramp_mae = float(np.abs(linear_ramp(len(truth)) - truth).mean())
        gt_events = regression_events(truth, derivative_eps, min_event_drop)
        predicted_events = regression_events(
            predicted, derivative_eps, min_event_drop)
        matches = match_events(gt_events, predicted_events, event_tolerance)
        total_gt += len(gt_events)
        total_pred += len(predicted_events)
        total_matches += len(matches)
        if gt_events:
            regressive_count += 1
            covered += int(bool(matches))
        details.append({
            'episode_index': int(episode['episode_index']),
            'mae': round(mae, 6),
            'max_absolute_error': round(float(errors.max()), 6),
            'spearman': round(spearman(predicted, truth), 6),
            'ramp_mae': round(ramp_mae, 6),
            'beats_ramp': bool(mae < ramp_mae),
            'gt_regression_events': [event.__dict__ for event in gt_events],
            'predicted_regression_events': [event.__dict__
                                            for event in predicted_events],
            'matched_events': [
                {'gt': gt_index, 'predicted': pred_index}
                for gt_index, pred_index in matches
            ],
        })

    maes = [row['mae'] for row in details]
    correlations = [row['spearman'] for row in details
                    if math.isfinite(row['spearman'])]
    errors = np.concatenate(all_errors)
    metrics = {
        'episodes': len(details),
        'frames': int(errors.size),
        'frame_weighted_mae': round(float(errors.mean()), 6),
        'episode_median_mae': round(percentile(maes, 50), 6),
        'episode_p90_mae': round(percentile(maes, 90), 6),
        'worst_episode_mae': round(max(maes), 6),
        'frame_p90_absolute_error': round(percentile(errors, 90), 6),
        'episode_p10_spearman': round(percentile(correlations, 10), 6),
        'ramp_win_fraction': round(sum(row['beats_ramp'] for row in details)
                                   / len(details), 6),
        'regression_events_gt': total_gt,
        'regression_events_predicted': total_pred,
        'regression_events_matched': total_matches,
        'regression_event_recall': round(total_matches / total_gt, 6)
        if total_gt else 1.0,
        'regression_event_precision': round(total_matches / total_pred, 6)
        if total_pred else 0.0,
        'regression_episodes': regressive_count,
        'regression_episodes_covered': covered,
        'regression_episode_coverage': round(covered / regressive_count, 6)
        if regressive_count else 1.0,
    }
    lower_is_better = {
        'frame_weighted_mae', 'episode_median_mae', 'episode_p90_mae',
        'worst_episode_mae', 'frame_p90_absolute_error'
    }
    checks = {
        name: _check(metrics[name], threshold,
                     '<=' if name in lower_is_better else '>=')
        for name, threshold in STRICT_BAR.items()
    }
    return {
        'schema_version': 1,
        'bar': STRICT_BAR,
        'metrics': metrics,
        'checks': checks,
        'passed': all(row['passed'] for row in checks.values()),
        'per_episode': details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--event-tolerance', type=int, default=30)
    parser.add_argument('--derivative-eps', type=float, default=1e-5)
    parser.add_argument('--min-event-drop', type=float, default=0.02)
    args = parser.parse_args()
    report = evaluate(load_episodes(args.artifacts), args.event_tolerance,
                      args.derivative_eps, args.min_event_drop)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n',
                           encoding='utf-8')
    for name, check in report['checks'].items():
        status = 'PASS' if check['passed'] else 'FAIL'
        print(f"[{status}] {name}: {check['value']} "
              f"{check['comparison']} {check['threshold']}")
    print('overall:', 'PASS' if report['passed'] else 'FAIL')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
