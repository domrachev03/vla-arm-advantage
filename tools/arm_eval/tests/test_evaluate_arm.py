#!/usr/bin/env python3
"""Unit tests for tools/arm_eval/evaluate_arm.py.

Every expected value here is hand-computed in the docstring of the test that
asserts it, so a change in the metric code that silently moves a number fails
loudly rather than being rationalised after the fact.

Run::

    tools/arm_data/.venv/bin/python -m pytest tools/arm_eval/tests -q
    tools/arm_data/.venv/bin/python -m unittest discover -s tools/arm_eval/tests
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
# FluxVLA is a shared framework checkout beside this experiment directory.
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / 'tools' / 'arm_eval'))

import evaluate_arm as ev  # noqa: E402


# --------------------------------------------------------------------------- #
# Ground-truth derivation, mirrored from FluxVLA
# --------------------------------------------------------------------------- #
class TestGroundTruthDerivation(unittest.TestCase):

    def test_causal_window_indices_clamp_at_episode_start(self):
        """length 5, frame_gap 1, n_obs_steps 2 gives windows [t-2, t-1, t].

        Clamped into [0, 4] the rows are
        [0,0,0], [0,0,1], [0,1,2], [1,2,3], [2,3,4].
        """
        windows = ev.causal_window_indices(5, frame_gap=1, n_obs_steps=2)
        expected = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 3],
                             [2, 3, 4]], dtype=np.int64)
        np.testing.assert_array_equal(windows, expected)

    def test_causal_window_indices_clamp_at_episode_end(self):
        """A window never reaches past the last frame.

        length 3, frame_gap 2, n_obs_steps 1 gives [t-2, t] clamped into [0, 2]:
        [0,0], [0,1], [0,2].
        """
        windows = ev.causal_window_indices(3, frame_gap=2, n_obs_steps=1)
        expected = np.array([[0, 0], [0, 1], [0, 2]], dtype=np.int64)
        np.testing.assert_array_equal(windows, expected)

    def test_interval_labels_use_strict_comparisons(self):
        """A delta exactly equal to the deadband is stagnant, not progressive.

        eps = 0.1 and deltas [0.1, -0.1, 0.100001, -0.100001, 0.0] give
        [0, 0, +1, -1, 0].
        """
        deltas = np.array([0.1, -0.1, 0.100001, -0.100001, 0.0])
        labels = ev.interval_labels(deltas, 0.1)
        np.testing.assert_array_equal(labels, np.array([0, 0, 1, -1, 0]))

    def test_gt_interval_targets_hand_computed(self):
        """progress [0, 0, 0.5, 0.5, 1.0], frame_gap 1, n_obs 2, eps 0.1.

        Window values and their two deltas:
          t=0 [0.0,0.0,0.0] -> deltas 0.0, 0.0   -> labels  0,  0
          t=1 [0.0,0.0,0.0] -> deltas 0.0, 0.0   -> labels  0,  0
          t=2 [0.0,0.0,0.5] -> deltas 0.0, 0.5   -> labels  0, +1
          t=3 [0.0,0.5,0.5] -> deltas 0.5, 0.0   -> labels +1,  0
          t=4 [0.5,0.5,1.0] -> deltas 0.0, 0.5   -> labels  0, +1
        """
        progress = np.array([0.0, 0.0, 0.5, 0.5, 1.0])
        targets = ev.gt_interval_targets(progress, range(5), frame_gap=1,
                                         n_obs_steps=2, interval_eps=0.1)
        expected = np.array([[0, 0], [0, 0], [0, 1], [1, 0], [0, 1]],
                            dtype=np.int64)
        np.testing.assert_array_equal(targets, expected)

    def test_gt_interval_targets_regression(self):
        """progress [0.0, 0.5, 0.2, 0.6], frame_gap 1, n_obs 1, eps 0.1.

        Deltas 0.0, +0.5, -0.3, +0.4 give labels 0, +1, -1, +1.
        """
        progress = np.array([0.0, 0.5, 0.2, 0.6])
        targets = ev.gt_interval_targets(progress, range(4), frame_gap=1,
                                         n_obs_steps=1, interval_eps=0.1)
        np.testing.assert_array_equal(targets.ravel(),
                                      np.array([0, 1, -1, 1]))

    def test_gt_success_targets(self):
        """success_eps 1e-3 puts the boundary at 0.999.

        progress [0.0, 0.5, 0.9995, 1.0] -> [0, 0, 1, 1].
        """
        progress = np.array([0.0, 0.5, 0.9995, 1.0])
        targets = ev.gt_success_targets(progress, range(4), success_eps=1e-3)
        np.testing.assert_array_equal(targets, np.array([0, 0, 1, 1]))

    def test_episode_contains_regression(self):
        self.assertFalse(ev.episode_contains_regression(
            np.array([0.0, 0.5, 0.5, 1.0])))
        self.assertTrue(ev.episode_contains_regression(
            np.array([0.0, 0.5, 0.4, 1.0])))

    def test_linear_time_ramp(self):
        """length 5 gives [0, 0.25, 0.5, 0.75, 1.0]."""
        np.testing.assert_allclose(ev.linear_time_ramp(5),
                                   [0.0, 0.25, 0.5, 0.75, 1.0])


# --------------------------------------------------------------------------- #
# Interval-head metrics
# --------------------------------------------------------------------------- #
class TestIntervalReport(unittest.TestCase):

    #: 2 regressive, 3 stagnant, 5 progressive.
    Y_TRUE = np.array([-1, -1, 0, 0, 0, 1, 1, 1, 1, 1])

    def test_perfect_predictor(self):
        """A perfect predictor scores 1.0 on every metric.

        Confusion matrix is diagonal: [[2,0,0],[0,3,0],[0,0,5]].
        """
        report = ev.interval_report(self.Y_TRUE, self.Y_TRUE)
        self.assertEqual(report['intervals'], 10)
        self.assertEqual(report['accuracy'], 1.0)
        self.assertEqual(report['macro_f1'], 1.0)
        self.assertEqual(report['macro_recall'], 1.0)
        for label, support in (('-1', 2), ('0', 3), ('1', 5)):
            entry = report['per_class'][label]
            self.assertEqual(entry['precision'], 1.0)
            self.assertEqual(entry['recall'], 1.0)
            self.assertEqual(entry['f1'], 1.0)
            self.assertEqual(entry['support'], support)
        self.assertEqual(report['confusion_matrix']['counts'],
                         [[2, 0, 0], [0, 3, 0], [0, 0, 5]])
        self.assertEqual(report['confusion_matrix']['labels'], [-1, 0, 1])

    def test_always_progressive_predictor(self):
        """Always +1 on the same labels.

        Confusion matrix [[0,0,2],[0,0,3],[0,0,5]], so accuracy = 5/10 = 0.5.
        Class -1 and 0 are never predicted: precision, recall and F1 are 0.
        Class +1: precision 5/10 = 0.5, recall 5/5 = 1.0,
        F1 = 2*0.5*1.0/1.5 = 0.666667.
        macro-F1 = (0 + 0 + 0.666667)/3 = 0.222222, macro recall = 0.333333.
        """
        y_pred = np.ones_like(self.Y_TRUE)
        report = ev.interval_report(self.Y_TRUE, y_pred)
        self.assertEqual(report['accuracy'], 0.5)
        self.assertAlmostEqual(report['macro_f1'], 0.222222, places=6)
        self.assertAlmostEqual(report['macro_recall'], 0.333333, places=6)
        self.assertEqual(report['per_class']['-1']['recall'], 0.0)
        self.assertEqual(report['per_class']['-1']['predicted'], 0)
        self.assertEqual(report['per_class']['-1']['support'], 2)
        self.assertEqual(report['per_class']['1']['precision'], 0.5)
        self.assertEqual(report['per_class']['1']['recall'], 1.0)
        self.assertAlmostEqual(report['per_class']['1']['f1'], 0.666667,
                               places=6)
        self.assertEqual(report['confusion_matrix']['counts'],
                         [[0, 0, 2], [0, 0, 3], [0, 0, 5]])
        # The point of the amended bar: macro-F1 is far below it.
        self.assertLess(report['macro_f1'], ev.BAR['interval_macro_f1'])

    def test_always_progressive_at_the_real_class_balance(self):
        """At this dataset's balance, always-+1 passes accuracy and fails macro-F1.

        86 progressive, 13 stagnant, 1 regressive out of 100 intervals, close to
        the measured balance at frame_gap 30 / interval_eps 1e-2. Always-+1
        gives accuracy 0.86, which clears the 0.75 bar, while class +1 F1 is
        2*0.86*1.0/1.86 = 0.924731 and macro-F1 is 0.924731/3 = 0.308244, which
        fails the 0.55 bar. -1 recall is 0, which fails the > 0 condition.
        """
        y_true = np.concatenate([np.ones(86, dtype=np.int64),
                                 np.zeros(13, dtype=np.int64),
                                 -np.ones(1, dtype=np.int64)])
        report = ev.interval_report(y_true, np.ones_like(y_true))
        self.assertEqual(report['accuracy'], 0.86)
        self.assertAlmostEqual(report['per_class']['1']['f1'], 0.924731,
                               places=6)
        self.assertAlmostEqual(report['macro_f1'], 0.308244, places=6)
        self.assertEqual(report['per_class']['-1']['recall'], 0.0)
        self.assertGreaterEqual(report['accuracy'], ev.BAR['interval_accuracy'])
        self.assertLess(report['macro_f1'], ev.BAR['interval_macro_f1'])

    def test_known_confusion_matrix(self):
        """Hand-built confusion matrix and every derived number.

        Counts (rows true, columns predicted, labels -1/0/+1):
            [[ 2, 1,  1],
             [ 1, 5,  2],
             [ 0, 3, 15]]
        30 intervals, 2+5+15 = 22 correct, accuracy = 22/30 = 0.733333.
        Predicted totals: 3, 9, 18.
        class -1: P = 2/3 = 0.666667, R = 2/4 = 0.5,   F1 = 4/7   = 0.571429
        class  0: P = 5/9 = 0.555556, R = 5/8 = 0.625, F1 = 10/17 = 0.588235
        class +1: P = 15/18 = 0.833333, R = 15/18 = 0.833333, F1 = 0.833333
        macro-F1 = (4/7 + 10/17 + 5/6)/3 = 0.664332
        macro recall = (0.5 + 0.625 + 0.833333)/3 = 0.652778
        """
        counts = {(-1, -1): 2, (-1, 0): 1, (-1, 1): 1,
                  (0, -1): 1, (0, 0): 5, (0, 1): 2,
                  (1, -1): 0, (1, 0): 3, (1, 1): 15}
        y_true: List[int] = []
        y_pred: List[int] = []
        for (true_label, pred_label), count in counts.items():
            y_true.extend([true_label] * count)
            y_pred.extend([pred_label] * count)

        report = ev.interval_report(np.array(y_true), np.array(y_pred))
        self.assertEqual(report['intervals'], 30)
        self.assertEqual(report['confusion_matrix']['counts'],
                         [[2, 1, 1], [1, 5, 2], [0, 3, 15]])
        self.assertAlmostEqual(report['accuracy'], 0.733333, places=6)
        self.assertAlmostEqual(report['per_class']['-1']['precision'],
                               0.666667, places=6)
        self.assertEqual(report['per_class']['-1']['recall'], 0.5)
        self.assertAlmostEqual(report['per_class']['-1']['f1'], 0.571429,
                               places=6)
        self.assertEqual(report['per_class']['-1']['support'], 4)
        self.assertAlmostEqual(report['per_class']['0']['precision'], 0.555556,
                               places=6)
        self.assertEqual(report['per_class']['0']['recall'], 0.625)
        self.assertAlmostEqual(report['per_class']['0']['f1'], 0.588235,
                               places=6)
        self.assertAlmostEqual(report['per_class']['1']['f1'], 0.833333,
                               places=6)
        self.assertAlmostEqual(report['macro_f1'], 0.664332, places=6)
        self.assertAlmostEqual(report['macro_recall'], 0.652778, places=6)
        # Support counts must sum back to the raw confusion-matrix rows.
        self.assertEqual(
            sum(report['per_class'][k]['support'] for k in ('-1', '0', '1')),
            30)

    def test_missing_class_is_scored_zero_in_macro_f1(self):
        """A class absent from y_true still contributes 0 to macro-F1.

        y_true is all +1 and y_pred is all +1, so class +1 is perfect but -1 and
        0 have no support: macro-F1 = (0 + 0 + 1)/3 = 0.333333, while
        macro_f1_supported, which averages only over classes with support,
        is 1.0.
        """
        y_true = np.ones(5, dtype=np.int64)
        report = ev.interval_report(y_true, y_true)
        self.assertAlmostEqual(report['macro_f1'], 0.333333, places=6)
        self.assertEqual(report['macro_f1_supported'], 1.0)

    def test_rejects_labels_outside_the_tri_state_alphabet(self):
        with self.assertRaises(ValueError):
            ev.interval_report(np.array([0, 1]), np.array([0, 2]))


# --------------------------------------------------------------------------- #
# Success-head and curve metrics
# --------------------------------------------------------------------------- #
class TestBinaryReport(unittest.TestCase):

    def test_known_counts(self):
        """y_true [1,1,1,0,0,0,0] against y_pred [1,1,0,1,0,0,0].

        tp = 2, fp = 1, fn = 1, tn = 3.
        precision = 2/3 = 0.666667, recall = 2/3 = 0.666667,
        F1 = 0.666667, accuracy = 5/7 = 0.714286.
        """
        report = ev.binary_report(np.array([1, 1, 1, 0, 0, 0, 0]),
                                  np.array([1, 1, 0, 1, 0, 0, 0]))
        self.assertAlmostEqual(report['precision'], 0.666667, places=6)
        self.assertAlmostEqual(report['recall'], 0.666667, places=6)
        self.assertAlmostEqual(report['f1'], 0.666667, places=6)
        self.assertAlmostEqual(report['accuracy'], 0.714286, places=6)
        self.assertEqual(report['support_positive'], 3)
        self.assertEqual(report['support_negative'], 4)
        self.assertEqual(report['confusion'],
                         {'true_positive': 2, 'false_positive': 1,
                          'false_negative': 1, 'true_negative': 3})

    def test_perfect_predictor(self):
        y_true = np.array([1, 1, 0, 0])
        report = ev.binary_report(y_true, y_true)
        self.assertEqual(report['f1'], 1.0)


class TestCurveMetrics(unittest.TestCase):

    def test_identical_curves(self):
        gt = np.array([0.0, 0.3, 0.7, 1.0])
        metrics = ev.curve_metrics(gt, gt)
        self.assertEqual(metrics['mae'], 0.0)
        self.assertEqual(metrics['max_abs_error'], 0.0)
        self.assertEqual(metrics['spearman'], 1.0)
        self.assertEqual(metrics['pearson'], 1.0)

    def test_known_mae_and_rank_correlation(self):
        """gt [0, 0.5, 1.0] against pred [0.1, 0.5, 0.8].

        Residuals 0.1, 0.0, 0.2 give MAE = 0.1 and max abs error = 0.2. The
        prediction preserves the ordering, so Spearman is exactly 1.0.
        """
        metrics = ev.curve_metrics(np.array([0.1, 0.5, 0.8]),
                                   np.array([0.0, 0.5, 1.0]))
        self.assertAlmostEqual(metrics['mae'], 0.1, places=9)
        self.assertAlmostEqual(metrics['max_abs_error'], 0.2, places=9)
        self.assertEqual(metrics['spearman'], 1.0)

    def test_affine_prediction_has_pearson_one(self):
        gt = np.array([0.0, 0.2, 0.6, 1.0])
        metrics = ev.curve_metrics(2.0 * gt + 1.0, gt)
        self.assertEqual(metrics['pearson'], 1.0)

    def test_reversed_prediction_has_spearman_minus_one(self):
        gt = np.array([0.0, 0.25, 0.5, 1.0])
        metrics = ev.curve_metrics(gt[::-1], gt)
        self.assertEqual(metrics['spearman'], -1.0)

    def test_constant_prediction_yields_undefined_correlation(self):
        gt = np.array([0.0, 0.5, 1.0])
        metrics = ev.curve_metrics(np.zeros(3), gt)
        self.assertIsNone(metrics['spearman'])
        self.assertIsNone(metrics['pearson'])
        self.assertAlmostEqual(metrics['mae'], 0.5, places=9)

    def test_spearman_handles_ties(self):
        """A plateau in the prediction must not break the rank correlation.

        pred [0, 0.5, 0.5, 1.0] against gt [0, 0.4, 0.6, 1.0]: the tied middle
        pair takes the average rank 1.5, and the correlation stays defined and
        positive.
        """
        metrics = ev.curve_metrics(np.array([0.0, 0.5, 0.5, 1.0]),
                                   np.array([0.0, 0.4, 0.6, 1.0]))
        self.assertIsNotNone(metrics['spearman'])
        self.assertGreater(metrics['spearman'], 0.9)

    def test_aggregate_frame_weighted_mae_is_frame_weighted(self):
        """Two episodes of unequal length pool by frame, not by episode.

        Episode A: 4 frames with absolute error 0.0 everywhere, MAE 0.0.
        Episode B: 1 frame with absolute error 0.5, MAE 0.5.
        The mean of the per-episode MAEs is 0.25, but the frame-weighted MAE is
        (4*0.0 + 1*0.5)/5 = 0.1.
        """
        per_episode = [{'spearman': 1.0, 'pearson': 1.0, 'mae': 0.0,
                        'max_abs_error': 0.0},
                       {'spearman': None, 'pearson': None, 'mae': 0.5,
                        'max_abs_error': 0.5}]
        residuals = [np.zeros(4), np.array([0.5])]
        aggregate = ev.aggregate_curve(per_episode, residuals)
        self.assertEqual(aggregate['mae']['mean'], 0.25)
        self.assertAlmostEqual(aggregate['frame_weighted_mae'], 0.1, places=9)
        self.assertEqual(aggregate['frames'], 5)
        self.assertEqual(aggregate['spearman']['n_defined'], 1)


# --------------------------------------------------------------------------- #
# Synthetic end-to-end report
# --------------------------------------------------------------------------- #
FRAME_GAP = 2
N_OBS_STEPS = 2
INTERVAL_EPS = 0.05
SUCCESS_EPS = 1e-3


def synthetic_episodes() -> List[ev.EpisodeProgress]:
    """Three short episodes, one of which regresses.

    Episode 0 stalls in the middle, episode 1 rises smoothly but non-linearly,
    episode 2 regresses before recovering. Every episode reaches 1.0, so each
    has at least one success-positive frame.
    """
    return [
        ev.EpisodeProgress(0, np.array([0.0, 0.2, 0.4, 0.4, 0.4, 0.4, 0.6, 0.8,
                                        1.0, 1.0])),
        ev.EpisodeProgress(1, np.array([0.0, 0.05, 0.15, 0.35, 0.6, 0.8, 0.9,
                                        0.95, 1.0, 1.0])),
        ev.EpisodeProgress(2, np.array([0.0, 0.3, 0.6, 0.3, 0.1, 0.4, 0.7, 0.9,
                                        1.0, 1.0])),
    ]


def _keyframes(episode: ev.EpisodeProgress, oracle: bool) -> List[Dict[str, Any]]:
    """Keyframe records at stride 1 for a perfect or an always-+1 predictor."""
    local = list(range(episode.length))
    targets = ev.gt_interval_targets(episode.progress, local, FRAME_GAP,
                                     N_OBS_STEPS, INTERVAL_EPS)
    success = ev.gt_success_targets(episode.progress, local, SUCCESS_EPS)
    records = []
    for position, index in enumerate(local):
        if oracle:
            predictions = targets[position].tolist()
            probability = 1.0 if success[position] else 0.0
        else:
            predictions = [1] * N_OBS_STEPS
            probability = 1.0
        records.append({
            'frame_index': index,
            'local_index': index,
            'interval_predictions': predictions,
            'cls_prob': probability,
            'cls_prediction': int(probability >= 0.5),
        })
    return records


def _build(oracle: bool) -> Dict[str, Any]:
    episodes = synthetic_episodes()
    records = []
    for episode in episodes:
        reconstructed = (episode.progress.copy() if oracle
                         else ev.linear_time_ramp(episode.length))
        records.append(ev.EpisodeRecord(
            index=episode.index,
            progress=episode.progress,
            keyframes=_keyframes(episode, oracle),
            reconstructed=reconstructed,
        ))
    return ev.build_report(
        records,
        provenance={'checkpoint_path': '/synthetic/ckpt.pt',
                    'config_path': '/synthetic/config.py',
                    'split_file': '/synthetic/split.json',
                    'split': 'synthetic', 'stride': 1,
                    'git': {'repo': {'sha': 'deadbeef', 'dirty': False}},
                    'timestamp': '2026-08-04T00:00:00+00:00'},
        frame_gap=FRAME_GAP, n_obs_steps=N_OBS_STEPS,
        interval_eps=INTERVAL_EPS, success_eps=SUCCESS_EPS,
        success_threshold=0.5,
        unmarked_completion_episodes=[1],
    )


class TestSyntheticReport(unittest.TestCase):

    def test_perfect_predictor_passes_every_check(self):
        report = _build(oracle=True)
        summary = report['summary']
        self.assertEqual(summary['interval']['accuracy'], 1.0)
        self.assertEqual(summary['interval']['macro_f1'], 1.0)
        self.assertEqual(summary['interval']['per_class']['-1']['recall'], 1.0)
        self.assertGreater(summary['interval']['per_class']['-1']['support'], 0)
        self.assertEqual(summary['success']['f1'], 1.0)
        self.assertEqual(summary['progress']['frame_weighted_mae'], 0.0)
        self.assertEqual(summary['progress']['spearman']['mean'], 1.0)
        for name, entry in summary['checks'].items():
            self.assertTrue(entry['passed'], f'{name} should pass: {entry}')
        self.assertTrue(summary['passed'])

    def test_perfect_predictor_beats_the_ramp_strictly(self):
        """MAE 0 against a ramp whose MAE is positive on these curves."""
        report = _build(oracle=True)
        ramp_mae = report['baselines']['linear_time_ramp']['frame_weighted_mae']
        self.assertGreater(ramp_mae, 0.0)
        check = report['summary']['checks']['progress_mae_beats_linear_ramp']
        self.assertEqual(check['comparison'], '<')
        self.assertEqual(check['baseline'], ramp_mae)
        self.assertTrue(check['passed'])

    def test_always_progressive_predictor_fails_the_bar(self):
        """Always +1 plus a ramp curve fails macro-F1, -1 recall and MAE.

        The ramp curve is exactly the linear-ramp baseline, so the MAE check,
        which requires a strict improvement, must fail on equality.
        """
        report = _build(oracle=False)
        summary = report['summary']
        self.assertLess(summary['interval']['macro_f1'],
                        ev.BAR['interval_macro_f1'])
        self.assertEqual(summary['interval']['per_class']['-1']['recall'], 0.0)
        self.assertGreater(summary['interval']['per_class']['-1']['support'], 0)
        self.assertFalse(summary['checks']['interval_macro_f1']['passed'])
        self.assertFalse(
            summary['checks']['interval_regressive_recall']['passed'])
        self.assertFalse(
            summary['checks']['progress_mae_beats_linear_ramp']['passed'])
        self.assertEqual(
            summary['progress']['frame_weighted_mae'],
            report['baselines']['linear_time_ramp']['frame_weighted_mae'])
        self.assertFalse(summary['passed'])

    def test_always_progressive_predictor_matches_its_own_baseline(self):
        """The always-+1 baseline block reproduces the always-+1 model block."""
        report = _build(oracle=False)
        model = report['summary']['interval']
        baseline = report['baselines']['always_progressive']
        self.assertEqual(model['accuracy'], baseline['accuracy'])
        self.assertEqual(model['macro_f1'], baseline['macro_f1'])
        self.assertEqual(model['confusion_matrix']['counts'],
                         baseline['confusion_matrix']['counts'])

    def test_confusion_matrix_is_raw_counts(self):
        report = _build(oracle=False)
        matrix = np.array(
            report['summary']['interval']['confusion_matrix']['counts'])
        self.assertEqual(matrix.dtype.kind, 'i')
        expected = sum(entry['keyframes']
                       for entry in report['per_episode']) * N_OBS_STEPS
        self.assertEqual(int(matrix.sum()), expected)
        self.assertEqual(int(matrix.sum()),
                         report['summary']['interval']['intervals'])

    def test_regressive_subset_is_reported_separately(self):
        report = _build(oracle=True)
        subset = report['regressive_subset']
        self.assertEqual(subset['episodes'], [2])
        self.assertEqual(subset['episode_count'], 1)
        self.assertGreater(subset['interval']['per_class']['-1']['support'], 0)
        # All -1 support of the split lives in the regressive episodes.
        self.assertEqual(
            subset['interval']['per_class']['-1']['support'],
            report['summary']['interval']['per_class']['-1']['support'])
        self.assertIsNotNone(subset['linear_time_ramp_progress'])
        self.assertIsNotNone(subset['always_progressive_baseline_interval'])

    def test_success_metrics_reported_with_and_without_unmarked_episodes(self):
        report = _build(oracle=True)
        success = report['summary']['success']
        excluded = success['excluding_unmarked_completion_episodes']
        self.assertEqual(excluded['episodes_excluded'], [1])
        self.assertEqual(success['episodes'], 3)
        self.assertEqual(excluded['episodes'], 2)
        self.assertLess(excluded['samples'], success['samples'])
        self.assertEqual(success['threshold'], 0.5)
        self.assertEqual(success['gt_criterion'], f'progress >= 1 - {SUCCESS_EPS}')

    def test_per_episode_block_covers_every_episode(self):
        report = _build(oracle=True)
        indices = [entry['episode_index'] for entry in report['per_episode']]
        self.assertEqual(indices, [0, 1, 2])
        for entry in report['per_episode']:
            for key in ('length', 'keyframes', 'contains_regression',
                        'marked_completion', 'interval', 'success', 'progress',
                        'linear_time_ramp', 'mae_beats_linear_ramp'):
                self.assertIn(key, entry)
            self.assertIn('confusion_matrix', entry['interval'])
        flags = {entry['episode_index']: entry['contains_regression']
                 for entry in report['per_episode']}
        self.assertEqual(flags, {0: False, 1: False, 2: True})
        marked = {entry['episode_index']: entry['marked_completion']
                  for entry in report['per_episode']}
        self.assertEqual(marked, {0: True, 1: False, 2: True})

    def test_provenance_block_is_present_and_serialisable(self):
        report = _build(oracle=True)
        provenance = report['provenance']
        for key in ('checkpoint_path', 'config_path', 'split_file', 'split',
                    'stride', 'git', 'timestamp'):
            self.assertIn(key, provenance)
        # allow_nan=False catches any NaN that leaked past _round.
        json.dumps(report, allow_nan=False)

    def test_last_interval_only_block_is_reported(self):
        """The reconstruction consumes the last interval, so it is scored alone."""
        report = _build(oracle=True)
        last = report['summary']['interval']['last_interval_only']
        self.assertEqual(last['accuracy'], 1.0)
        self.assertEqual(
            last['intervals'],
            report['summary']['interval']['intervals'] // N_OBS_STEPS)


# --------------------------------------------------------------------------- #
# The FluxVLA inference and reconstruction path
# --------------------------------------------------------------------------- #
class _StubDataset:
    """Minimal stand-in for ARMDataset: one contiguous episode of rows."""

    def __init__(self, length: int):
        self.episode_ranges = {(0, 0): (0, length)}
        self.length = length

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {'row': int(index)}


def _stub_collator(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Carry the row index through the batch inside ``states``."""
    import torch
    rows = torch.tensor([[float(sample['row'])] for sample in samples],
                        dtype=torch.float32)
    return {
        'images': torch.zeros(len(samples), 1, 3, 2, 2),
        'text_input_ids': torch.zeros(len(samples), 4, dtype=torch.long),
        'text_attention_mask': torch.ones(len(samples), 4, dtype=torch.long),
        'states': rows,
        'lengths': torch.full((len(samples),), N_OBS_STEPS + 1,
                              dtype=torch.long),
    }


class _OracleModel:
    """Stub ARM model returning the ground-truth interval and success labels."""

    def __init__(self, episode: ev.EpisodeProgress):
        self.episode = episode
        self.frame_gap = FRAME_GAP

    def eval(self):
        return self

    def predict_advantage(self, images, text_input_ids, text_attention_mask,
                          states, lengths=None, return_interval_probs=False,
                          return_progress=False):
        import torch
        del images, text_input_ids, text_attention_mask, lengths
        row = int(states[0, 0].item())
        targets = ev.gt_interval_targets(self.episode.progress, [row],
                                         FRAME_GAP, N_OBS_STEPS, INTERVAL_EPS)
        success = ev.gt_success_targets(self.episode.progress, [row],
                                        SUCCESS_EPS)
        interval_pred = torch.tensor(targets, dtype=torch.long)
        success_prob = torch.tensor([float(success[0])], dtype=torch.float32)
        if return_progress:
            progress = torch.tensor(
                [float(self.episode.progress[row])], dtype=torch.float32)
            previous = max(0, row - FRAME_GAP)
            delta = float(self.episode.progress[row]
                          - self.episode.progress[previous])
            deltas = torch.full((1, N_OBS_STEPS), delta, dtype=torch.float32)
            probs = torch.zeros(1, N_OBS_STEPS, 3)
            return success_prob, interval_pred, probs, progress, deltas
        if return_interval_probs:
            probs = torch.zeros(1, N_OBS_STEPS, 3)
            return success_prob, interval_pred, probs
        return success_prob, interval_pred


class TestFluxVLAInferencePath(unittest.TestCase):
    """Drive the real FluxVLA reconstruction module with a stub model.

    This exercises ``run_episode``, ``run_strided_episode_inference`` and
    ``build_cumulative_progress`` end to end without a checkpoint, so the glue
    between the harness and FluxVLA is covered even though a trained checkpoint
    is not yet available.
    """

    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('torch is unavailable')
        self.module = ev.load_progress_reconstruction(WORKSPACE_ROOT / 'FluxVLA')

    def test_module_exposes_the_shared_reconstruction(self):
        self.assertTrue(hasattr(self.module, 'build_cumulative_progress'))
        self.assertTrue(hasattr(self.module, 'run_strided_episode_inference'))

    def test_direct_reconstruction_smooths_keyframes_before_interpolation(self):
        keyframes = [
            {'frame_index': index, 'progress_prediction': value}
            for index, value in enumerate([0.0, 0.0, 1.0, 0.0, 0.0])
        ]

        curve = self.module.build_cumulative_progress(
            keyframes,
            episode_length=5,
            direct_smoothing_window=3,
        )

        np.testing.assert_allclose(
            curve,
            np.asarray([0.0, 1 / 3, 1 / 3, 1 / 3, 0.0]),
            atol=1e-6,
        )

    def test_run_episode_with_an_oracle_model(self):
        episode = synthetic_episodes()[2]  # the regressive one
        dataset = _StubDataset(episode.length)
        record = ev.run_episode(
            reconstruction_module=self.module,
            model=_OracleModel(episode),
            dataset=dataset,
            collator=_stub_collator,
            episode=episode,
            ep_start=0,
            ep_end=episode.length,
            stride=1,
            recon_stride=1,
            device='cpu',
            success_threshold=0.5,
            show_progress=False,
        )
        self.assertEqual(len(record.keyframes), episode.length)
        self.assertEqual(record.reconstructed.shape, (episode.length,))
        self.assertTrue(np.all(record.reconstructed >= 0.0))
        self.assertTrue(np.all(record.reconstructed <= 1.0))
        self.assertEqual([item['local_index'] for item in record.keyframes],
                         list(range(episode.length)))

        report = ev.build_report(
            [record], provenance={'split': 'stub', 'stride': 1},
            frame_gap=FRAME_GAP, n_obs_steps=N_OBS_STEPS,
            interval_eps=INTERVAL_EPS, success_eps=SUCCESS_EPS,
            success_threshold=0.5)
        interval = report['summary']['interval']
        self.assertEqual(interval['accuracy'], 1.0)
        self.assertEqual(interval['macro_f1'], 1.0)
        self.assertGreater(interval['per_class']['-1']['support'], 0)
        self.assertEqual(report['summary']['success']['f1'], 1.0)

    def test_success_threshold_is_applied_to_the_keyframes(self):
        """A threshold above every probability turns off every done prediction."""
        episode = synthetic_episodes()[0]
        record = ev.run_episode(
            reconstruction_module=self.module,
            model=_OracleModel(episode),
            dataset=_StubDataset(episode.length),
            collator=_stub_collator,
            episode=episode,
            ep_start=0,
            ep_end=episode.length,
            stride=1,
            recon_stride=1,
            device='cpu',
            success_threshold=1.5,
            show_progress=False,
        )
        self.assertTrue(all(item['cls_prediction'] == 0
                            for item in record.keyframes))

    def test_recon_keyframes_are_subsampled_when_the_stride_divides(self):
        """A reconstruction stride that is a multiple of the metric stride
        reuses the metric pass instead of running inference twice.

        Episode length 10 at stride 1 and reconstruction stride 3 gives
        reconstruction keyframes 0, 3, 6, 9, where 9 is both a multiple of 3 and
        the mandatory final frame.
        """
        episode = synthetic_episodes()[0]
        record = ev.run_episode(
            reconstruction_module=self.module,
            model=_OracleModel(episode),
            dataset=_StubDataset(episode.length),
            collator=_stub_collator,
            episode=episode,
            ep_start=0,
            ep_end=episode.length,
            stride=1,
            recon_stride=3,
            device='cpu',
            success_threshold=0.5,
            show_progress=False,
        )
        self.assertEqual([item['frame_index'] for item in record.recon_keyframes],
                         [0, 3, 6, 9])
        # Same objects, so the predictions cannot drift between the two views.
        for item in record.recon_keyframes:
            self.assertIn(item, record.keyframes)

    def test_thin_regressive_support_raises_a_warning(self):
        """A coarse stride leaves too few -1 labels to read, and says so."""
        episode = synthetic_episodes()[2]
        record = ev.run_episode(
            reconstruction_module=self.module,
            model=_OracleModel(episode),
            dataset=_StubDataset(episode.length),
            collator=_stub_collator,
            episode=episode,
            ep_start=0,
            ep_end=episode.length,
            stride=1,
            recon_stride=1,
            device='cpu',
            success_threshold=0.5,
            show_progress=False,
        )
        report = ev.build_report(
            [record], provenance={'split': 'stub', 'stride': 1},
            frame_gap=FRAME_GAP, n_obs_steps=N_OBS_STEPS,
            interval_eps=INTERVAL_EPS, success_eps=SUCCESS_EPS,
            success_threshold=0.5, stride=1)
        warnings = report['summary']['warnings']
        self.assertTrue(any('regressive intervals' in w for w in warnings),
                        warnings)

    def test_length_mismatch_is_rejected(self):
        episode = synthetic_episodes()[0]
        with self.assertRaises(ValueError):
            ev.run_episode(
                reconstruction_module=self.module,
                model=_OracleModel(episode),
                dataset=_StubDataset(episode.length),
                collator=_stub_collator,
                episode=episode,
                ep_start=0,
                ep_end=episode.length - 1,
                stride=1,
                recon_stride=1,
                device='cpu',
                success_threshold=0.5,
                show_progress=False,
            )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
class TestCli(unittest.TestCase):

    def setUp(self):
        # argparse writes its usage banner to stderr before raising SystemExit.
        self._stderr = sys.stderr
        sys.stderr = io.StringIO()

    def tearDown(self):
        sys.stderr = self._stderr

    def test_checkpoint_and_config_required_unless_baselines_only(self):
        with self.assertRaises(SystemExit):
            ev.parse_args(['--split', 'val'])

    def test_baselines_only_needs_no_checkpoint(self):
        args = ev.parse_args(['--baselines-only', '--split', 'val'])
        self.assertTrue(args.baselines_only)
        self.assertIsNone(args.ckpt_path)

    def test_stride_must_be_positive(self):
        with self.assertRaises(SystemExit):
            ev.parse_args(['--baselines-only', '--stride', '0'])

    def test_default_strides(self):
        """Every window for the heads, one keyframe per second for the curve."""
        args = ev.parse_args(['--baselines-only'])
        self.assertEqual(args.stride, 1)
        self.assertEqual(args.recon_stride, 30)

    def test_cfg_options_accepts_a_json_object(self):
        args = ev.parse_args(['--baselines-only', '--cfg-options',
                              '{"inference_dataset": {"frame_gap": 15}}'])
        self.assertEqual(json.loads(args.cfg_options),
                         {'inference_dataset': {'frame_gap': 15}})

    def test_cfg_options_rejects_the_mmengine_dictaction_form(self):
        """`a.b=c` is what mmengine takes; this CLI takes JSON, and says so."""
        with self.assertRaises(SystemExit):
            ev.parse_args(['--baselines-only', '--cfg-options',
                           'inference_dataset.frame_gap=15'])
        self.assertIn('JSON object', sys.stderr.getvalue())

    def test_cfg_options_rejects_a_non_object_json_value(self):
        with self.assertRaises(SystemExit):
            ev.parse_args(['--baselines-only', '--cfg-options', '[1, 2]'])
        self.assertIn('JSON *object*', sys.stderr.getvalue())

    def test_cfg_options_help_documents_the_json_form(self):
        """The help must not leave the mmengine form looking plausible."""
        parser_help = ev.build_arg_parser().format_help()
        self.assertIn('JSON object', parser_help)
        self.assertIn('DictAction', parser_help)


class TestProvenanceHelpers(unittest.TestCase):

    def test_file_digest_of_a_known_payload(self):
        """SHA-256 of the three bytes ``arm``, hand-verified against sha256sum."""
        import tempfile
        with tempfile.NamedTemporaryFile('wb', suffix='.pt') as handle:
            handle.write(b'arm')
            handle.flush()
            digest = ev._file_digest(Path(handle.name))
        self.assertEqual(
            digest['sha256'],
            'ddf7ff5ebd9d66ce161466c1c0262430fa04de32b0e420ee3f489e2e2112e386')
        self.assertEqual(digest['bytes'], 3)

    def test_file_digest_of_a_missing_file(self):
        digest = ev._file_digest(Path('/nonexistent/checkpoint.pt'))
        self.assertIsNone(digest['sha256'])
        self.assertIsNone(digest['bytes'])


# --------------------------------------------------------------------------- #
# Global-row addressing: the dataset must never be filtered
# --------------------------------------------------------------------------- #
class _SamplingDataset:
    """Stand-in for ParquetDataset's index bookkeeping.

    ``sample_indices``/``full_length``/``__len__`` and :meth:`resolve_index`
    reproduce ``ParquetDataset`` (parquet_dataset.py lines 160-165 and 253-255)
    so a test can show what a filtered dataset actually does to a global row
    index rather than asserting only that a guard fires.
    """

    def __init__(self, full_length: int,
                 sample_indices: Any = None,
                 repeat_to_full_length: bool = False):
        self.full_length = int(full_length)
        self.sample_indices = (np.arange(self.full_length, dtype=np.int64)
                               if sample_indices is None else
                               np.asarray(sample_indices, dtype=np.int64))
        self.effective_length = (self.full_length if repeat_to_full_length else
                                 len(self.sample_indices))

    def __len__(self) -> int:
        return self.effective_length

    def resolve_index(self, index: int) -> int:
        return int(self.sample_indices[index % len(self.sample_indices)])


class TestUnfilteredDatasetGuard(unittest.TestCase):
    """``run_strided_episode_inference`` indexes with GLOBAL parquet rows.

    Those rows come from ``dataset.episode_ranges``, which SARMDataset builds
    over the unfiltered concatenated dataset and which no sampling filter
    rewrites. If the dataset is filtered, every global row silently resolves to
    a different frame and the whole report is computed on the wrong data.
    """

    # Two episodes of 5 and 4 rows, concatenated: episode 0 is rows 0..4 and
    # episode 1 is rows 5..8.
    EPISODE_0 = (0, 5)
    EPISODE_1 = (5, 9)

    def test_identity_sample_indices_pass(self):
        ev.assert_unfiltered_dataset(_SamplingDataset(9))

    def test_episode_allowlist_is_rejected(self):
        """An allowlist keeping episode 1 leaves sample_indices [5, 6, 7, 8]."""
        dataset = _SamplingDataset(9, sample_indices=[5, 6, 7, 8])
        with self.assertRaises(ValueError) as ctx:
            ev.assert_unfiltered_dataset(dataset)
        self.assertIn('filtered', str(ctx.exception))

    def test_every_evaluated_row_would_resolve_elsewhere(self):
        """Why the guard exists, stated as the mapping it prevents.

        With sample_indices [5, 6, 7, 8], the episode-1 rows the harness would
        ask for resolve as ``sample_indices[row % 4]``::

            5 -> sample_indices[1] = 6
            6 -> sample_indices[2] = 7
            7 -> sample_indices[3] = 8
            8 -> sample_indices[0] = 5

        Every one of the four frames is wrong, and nothing raises.
        """
        dataset = _SamplingDataset(9, sample_indices=[5, 6, 7, 8])
        resolved = [dataset.resolve_index(row)
                    for row in range(*self.EPISODE_1)]
        self.assertEqual(resolved, [6, 7, 8, 5])
        self.assertEqual(
            sum(1 for row, got in zip(range(*self.EPISODE_1), resolved)
                if got != row), 4)

    def test_train_allowlist_with_val_under_evaluation_is_rejected(self):
        """The realistic case: the config holds the TRAIN allowlist."""
        dataset = _SamplingDataset(9, sample_indices=[0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            ev.assert_unfiltered_dataset(dataset)
        # Episode 1's rows land inside episode 0 entirely.
        self.assertEqual([dataset.resolve_index(row)
                          for row in range(*self.EPISODE_1)], [0, 1, 2, 3])

    def test_repeat_to_full_length_is_still_rejected(self):
        """``len(dataset)`` alone cannot detect the filter, so identity is checked."""
        dataset = _SamplingDataset(9, sample_indices=[5, 6, 7, 8],
                                   repeat_to_full_length=True)
        self.assertEqual(len(dataset), dataset.full_length)
        with self.assertRaises(ValueError):
            ev.assert_unfiltered_dataset(dataset)

    def test_permuted_sample_indices_are_rejected(self):
        """Same length, same set, different order is still the wrong frame."""
        dataset = _SamplingDataset(4, sample_indices=[0, 2, 1, 3])
        with self.assertRaises(ValueError):
            ev.assert_unfiltered_dataset(dataset)

    def test_dataset_without_index_bookkeeping_is_rejected(self):
        with self.assertRaises(ValueError):
            ev.assert_unfiltered_dataset(object())

    def test_effective_length_mismatch_is_rejected(self):
        dataset = _SamplingDataset(9)
        dataset.effective_length = 4
        with self.assertRaises(ValueError):
            ev.assert_unfiltered_dataset(dataset)


class TestEpisodeFilterStripping(unittest.TestCase):

    def test_row_narrowing_keys_are_removed(self):
        cfg = {
            'type': 'ARMDataset',
            'episode_indices': [0, 1, 2],
            'train_episode_fraction': 0.8,
            'repeat_to_full_length': True,
            'frame_gap': 30,
        }
        removed = ev.strip_episode_filters(cfg)
        self.assertEqual(sorted(removed), ['episode_indices',
                                           'repeat_to_full_length',
                                           'train_episode_fraction'])
        self.assertEqual(cfg, {'type': 'ARMDataset', 'frame_gap': 30})

    def test_clean_config_is_untouched(self):
        cfg = {'type': 'ARMDataset', 'frame_gap': 30}
        self.assertEqual(ev.strip_episode_filters(cfg), [])
        self.assertEqual(cfg, {'type': 'ARMDataset', 'frame_gap': 30})

    def test_episode_indices_is_the_real_arm_dataset_parameter(self):
        """ARMDataset takes ``episode_indices``; ``episodes`` is not a kwarg.

        A passthrough written against ``episodes`` can never fire, which is how
        the hazard stayed invisible.
        """
        source = (WORKSPACE_ROOT / 'FluxVLA' / 'fluxvla' / 'datasets' /
                  'arm_dataset.py')
        if not source.is_file():
            self.skipTest('FluxVLA checkout is unavailable')
        signature = source.read_text(encoding='utf-8').split(
            'def __init__(', 1)[1].split(') -> None:', 1)[0]
        self.assertIn('episode_indices', signature)
        self.assertNotIn('episodes:', signature)
        self.assertIn('episode_indices', ev.EPISODE_FILTER_KEYS)

    def test_no_episode_passthrough_survives_on_the_builder(self):
        import inspect
        parameters = inspect.signature(
            ev.build_model_and_dataset).parameters
        self.assertNotIn('episodes', parameters)
        self.assertNotIn('episode_indices', parameters)


# --------------------------------------------------------------------------- #
# One source of truth for the label-defining hyperparameters
# --------------------------------------------------------------------------- #
class _LiveDataset:
    def __init__(self, frame_gap=30, n_obs_steps=4, interval_eps=1e-3):
        self.frame_gap = frame_gap
        self.n_obs_steps = n_obs_steps
        self.interval_eps = interval_eps


class _LiveModel:
    def __init__(self, success_eps=1e-3, frame_gap=30, n_obs_steps=4):
        self.success_eps = success_eps
        self.frame_gap = frame_gap
        self.n_obs_steps = n_obs_steps


class TestHyperparameterResolution(unittest.TestCase):
    """The four values that define every label come from the built objects."""

    def _args(self, *extra: str):
        return ev.parse_args(['--baselines-only', *extra])

    def test_live_objects_win_over_the_config(self):
        cfg = {'inference_dataset': {'frame_gap': 15, 'n_obs_steps': 2,
                                     'interval_eps': 1e-2},
               'model': {'success_eps': 5e-2}}
        resolved = ev._resolve_hyperparameters(
            self._args(), cfg, dataset=_LiveDataset(frame_gap=30,
                                                    n_obs_steps=4,
                                                    interval_eps=1e-3),
            model=_LiveModel(success_eps=1e-3))
        self.assertEqual(resolved['frame_gap'], 30)
        self.assertEqual(resolved['n_obs_steps'], 4)
        self.assertEqual(resolved['interval_eps'], 1e-3)
        self.assertEqual(resolved['success_eps'], 1e-3)
        self.assertEqual(resolved['hyperparameter_source'], 'dataset+model')

    def test_config_omitting_interval_eps_no_longer_falls_back(self):
        """The reported divergence: ARMDataset defaults to 1e-3, not 1e-2.

        A config that omits ``interval_eps`` relies on the dataset default, and
        the old config-parse path derived ground truth with a 10x wider
        deadband than the model was trained on.
        """
        self.assertEqual(ev.DEFAULT_INTERVAL_EPS, 1e-2)
        resolved = ev._resolve_hyperparameters(
            self._args(), {'inference_dataset': {'type': 'ARMDataset'}},
            dataset=_LiveDataset(interval_eps=1e-3), model=_LiveModel())
        self.assertEqual(resolved['interval_eps'], 1e-3)

    def test_dataset_nested_under_a_wrapper_is_still_read_correctly(self):
        """A wrapped dataset config hides every key from the config lookup."""
        cfg = {'train_dataloader': {'dataset': {
            'type': 'WrapperDataset',
            'dataset': {'type': 'ARMDataset', 'frame_gap': 45,
                        'interval_eps': 5e-3}}}}
        resolved = ev._resolve_hyperparameters(
            self._args(), cfg,
            dataset=_LiveDataset(frame_gap=45, interval_eps=5e-3),
            model=_LiveModel(frame_gap=45))
        self.assertEqual(resolved['frame_gap'], 45)
        self.assertEqual(resolved['interval_eps'], 5e-3)

    def test_disagreeing_cli_override_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            ev._resolve_hyperparameters(
                self._args('--interval-eps', '0.01'), None,
                dataset=_LiveDataset(interval_eps=1e-3), model=_LiveModel())
        self.assertIn('interval-eps', str(ctx.exception))

    def test_agreeing_cli_override_is_accepted(self):
        resolved = ev._resolve_hyperparameters(
            self._args('--frame-gap', '30'), None,
            dataset=_LiveDataset(frame_gap=30), model=_LiveModel())
        self.assertEqual(resolved['frame_gap'], 30)

    def test_dataset_and_model_must_agree_on_the_window(self):
        with self.assertRaises(ValueError) as ctx:
            ev._resolve_hyperparameters(
                self._args(), None, dataset=_LiveDataset(frame_gap=30),
                model=_LiveModel(frame_gap=15))
        self.assertIn('frame_gap', str(ctx.exception))

    def test_missing_live_attribute_is_refused_not_defaulted(self):
        dataset = _LiveDataset()
        del dataset.interval_eps
        with self.assertRaises(ValueError) as ctx:
            ev._resolve_hyperparameters(self._args(), None, dataset=dataset,
                                        model=_LiveModel())
        self.assertIn('interval_eps', str(ctx.exception))

    def test_half_built_pair_is_refused(self):
        """A dataset without a model cannot supply ``success_eps``."""
        with self.assertRaises(ValueError):
            ev._resolve_hyperparameters(self._args(), None,
                                        dataset=_LiveDataset(), model=None)

    def test_baselines_only_falls_back_to_the_config(self):
        cfg = {'inference_dataset': {'frame_gap': 15, 'interval_eps': 2e-2},
               'model': {'success_eps': 5e-3}}
        resolved = ev._resolve_hyperparameters(self._args(), cfg)
        self.assertEqual(resolved['frame_gap'], 15)
        self.assertEqual(resolved['interval_eps'], 2e-2)
        self.assertEqual(resolved['success_eps'], 5e-3)
        self.assertEqual(resolved['n_obs_steps'], ev.DEFAULT_N_OBS_STEPS)
        self.assertEqual(resolved['hyperparameter_source'], 'config')

    def test_baselines_only_without_a_config_uses_the_documented_cell(self):
        resolved = ev._resolve_hyperparameters(self._args(), None)
        self.assertEqual(resolved['frame_gap'], ev.DEFAULT_FRAME_GAP)
        self.assertEqual(resolved['n_obs_steps'], ev.DEFAULT_N_OBS_STEPS)
        self.assertEqual(resolved['interval_eps'], ev.DEFAULT_INTERVAL_EPS)
        self.assertEqual(resolved['success_eps'], ev.DEFAULT_SUCCESS_EPS)
        self.assertEqual(resolved['hyperparameter_source'], 'config')

    def test_baselines_only_cli_override_still_applies(self):
        resolved = ev._resolve_hyperparameters(
            self._args('--interval-eps', '0.05'), None)
        self.assertEqual(resolved['interval_eps'], 0.05)

    def test_source_is_recorded_in_provenance(self):
        """``hyperparameter_source`` is splatted into the provenance block."""
        self.assertIn('hyperparameter_source',
                      ev._resolve_hyperparameters(self._args(), None))


# --------------------------------------------------------------------------- #
# Prediction artifact export
# --------------------------------------------------------------------------- #
def _artifact_record(index: int, length: int, frame_gap: int,
                     interval_prediction: int = 1,
                     cls_prob: float = 0.9) -> "ev.EpisodeRecord":
    """A record whose progress is the time ramp and whose head is constant."""
    progress = np.linspace(0.0, 1.0, length, dtype=np.float64)
    keyframes = [
        {
            'frame_index': frame,
            'local_index': frame,
            'interval_predictions': [1, 1, 1, interval_prediction],
            'cls_prob': cls_prob,
            'cls_prediction': int(cls_prob >= 0.5),
        }
        for frame in range(length)
    ]
    return ev.EpisodeRecord(index=index, progress=progress,
                            keyframes=keyframes, recon_keyframes=keyframes,
                            reconstructed=progress.copy())


class TestArtifactWindowGrid(unittest.TestCase):

    def test_targets_start_at_four_delta_and_step_by_delta(self):
        """length 130, delta 30 gives exactly one window, at frame 120.

        The first unclamped target is 4 * 30 = 120 and the next, 150, is past
        the last frame 129.
        """
        record = _artifact_record(0, length=130, frame_gap=30)
        gt = ev.artifact_progress(record.progress)
        rows = ev.artifact_intervals(record, gt, frame_gap=30,
                                     interval_eps=1e-2)
        self.assertEqual([row['target_frame'] for row in rows], [120])
        self.assertEqual(rows[0]['window_frames'], [0, 30, 60, 90, 120])

    def test_clamped_windows_are_never_exported(self):
        """No exported window may start before frame 0."""
        record = _artifact_record(0, length=400, frame_gap=30)
        gt = ev.artifact_progress(record.progress)
        rows = ev.artifact_intervals(record, gt, frame_gap=30,
                                     interval_eps=1e-2)
        self.assertTrue(all(row['window_frames'][0] >= 0 for row in rows))
        self.assertTrue(all(row['target_frame'] % 30 == 0 for row in rows))

    def test_a_missing_keyframe_is_an_error_not_a_gap(self):
        record = _artifact_record(0, length=200, frame_gap=30)
        record.keyframes = [item for item in record.keyframes
                            if item['local_index'] != 150]
        gt = ev.artifact_progress(record.progress)
        with self.assertRaises(ValueError):
            ev.artifact_intervals(record, gt, frame_gap=30, interval_eps=1e-2)

    def test_predicted_label_is_the_last_interval_of_the_window(self):
        record = _artifact_record(0, length=200, frame_gap=30,
                                  interval_prediction=-1)
        gt = ev.artifact_progress(record.progress)
        rows = ev.artifact_intervals(record, gt, frame_gap=30,
                                     interval_eps=1e-2)
        self.assertTrue(all(row['predicted_label'] == -1 for row in rows))


class TestArtifactDeadbandRoundTrip(unittest.TestCase):

    def test_labels_are_derived_from_the_serialized_values(self):
        """The label must match the deadband of the rounded arrays.

        A difference of 0.0100004 rounds, at six decimals, to a difference of
        0.01 exactly, which the strict deadband calls 0 rather than +1. The
        export must agree with the values it actually writes, because that is
        what the server re-derives.
        """
        length = 121
        progress = np.zeros(length, dtype=np.float64)
        progress[120] = 0.0100004
        record = ev.EpisodeRecord(
            index=0, progress=progress,
            keyframes=[{'frame_index': f, 'local_index': f,
                        'interval_predictions': [0, 0, 0, 0],
                        'cls_prob': 0.1, 'cls_prediction': 0}
                       for f in range(length)],
            reconstructed=progress.copy())
        gt = ev.artifact_progress(record.progress)
        self.assertEqual(gt[120], 0.01)
        rows = ev.artifact_intervals(record, gt, frame_gap=30,
                                     interval_eps=1e-2)
        self.assertEqual(rows[0]['gt_label'], 0)
        # The unrounded curve would have crossed the deadband.
        self.assertEqual(ev.artifact_deadband(0.0100004, 1e-2), 1)


class TestArtifactDocument(unittest.TestCase):

    def _document(self) -> Dict[str, Any]:
        records = [
            _artifact_record(0, length=400, frame_gap=30),
            _artifact_record(1, length=300, frame_gap=30, cls_prob=0.2),
        ]
        return ev.export_prediction_artifact(
            records, {0: 'train', 1: 'val'}, frame_gap=30, n_obs_steps=4,
            interval_eps=1e-2, success_threshold=0.5,
            completions={0: {'gt': True, 'gt_frame': 399},
                         1: {'gt': None, 'gt_frame': None}},
            run={'name': 'unit'}, dataset={'repo_id': 'a/b'},
            gt_progress_source='unit test',
            generated_at='2026-08-05T00:00:00+00:00')

    def test_document_passes_its_own_invariant_check(self):
        self.assertEqual(ev.validate_prediction_artifact(self._document()), [])

    def test_top_level_keys_are_exactly_the_nine_the_schema_allows(self):
        self.assertEqual(sorted(self._document()), sorted([
            'schema_version', 'artifact_kind', 'generated_at', 'tool', 'run',
            'dataset', 'grid', 'episodes', 'aggregate_metrics']))

    def test_by_split_covers_exactly_the_splits_present(self):
        document = self._document()
        self.assertEqual(sorted(document['aggregate_metrics']['by_split']),
                         ['train', 'val'])

    def test_metrics_counts_match_the_arrays(self):
        for episode in self._document()['episodes']:
            self.assertEqual(episode['metrics']['frames'], episode['length'])
            self.assertEqual(len(episode['predicted_progress']),
                             episode['length'])
            labelled = sum(1 for row in episode['intervals']
                           if row['gt_label'] is not None)
            self.assertEqual(episode['metrics']['intervals'], labelled)

    def test_success_threshold_decides_the_episode_answer(self):
        episodes = {e['episode_index']: e for e in self._document()['episodes']}
        self.assertTrue(episodes[0]['success']['predicted'])
        self.assertFalse(episodes[1]['success']['predicted'])
        self.assertIsNone(episodes[1]['success']['gt'])

    def test_a_wrong_window_size_is_refused(self):
        with self.assertRaises(ValueError):
            ev.export_prediction_artifact(
                [_artifact_record(0, 400, 30)], {0: 'train'}, frame_gap=30,
                n_obs_steps=3, interval_eps=1e-2, success_threshold=0.5,
                completions={}, run={}, dataset={},
                gt_progress_source='unit test')

    def test_an_episode_without_a_split_is_refused(self):
        with self.assertRaises(ValueError):
            ev.export_prediction_artifact(
                [_artifact_record(0, 400, 30)], {}, frame_gap=30,
                n_obs_steps=4, interval_eps=1e-2, success_threshold=0.5,
                completions={}, run={}, dataset={},
                gt_progress_source='unit test')

    def test_the_validator_catches_a_tampered_label(self):
        document = self._document()
        row = document['episodes'][0]['intervals'][0]
        row['gt_label'] = -1 if row['gt_label'] != -1 else 0
        problems = ev.validate_prediction_artifact(document)
        self.assertTrue(any('disagrees with deadband' in p for p in problems))

    def test_the_validator_catches_a_tampered_window(self):
        document = self._document()
        document['episodes'][0]['intervals'][0]['window_frames'][0] += 1
        problems = ev.validate_prediction_artifact(document)
        self.assertTrue(any('window_frames must be' in p for p in problems))


class TestArtifactAggregation(unittest.TestCase):

    def test_mae_is_frame_weighted_and_correlations_are_macro(self):
        """Two episodes, MAE 0.2 over 10 frames and 0.4 over 30.

        Frame-weighted MAE is (0.2 * 10 + 0.4 * 30) / 40 = 0.35, while the
        macro-averaged Spearman is the plain mean (1.0 + 0.5) / 2 = 0.75.
        """
        blocks = [
            {'split': 'train', 'success': None,
             'metrics': {'frames': 10, 'intervals': 2, 'spearman': 1.0,
                         'pearson': 1.0, 'mae': 0.2, 'interval_accuracy': 1.0,
                         'linear_ramp_baseline': {
                             'spearman': 0.5, 'pearson': 0.5, 'mae': 0.5,
                             'interval_accuracy': 0.5}}},
            {'split': 'train', 'success': None,
             'metrics': {'frames': 30, 'intervals': 6, 'spearman': 0.5,
                         'pearson': 0.5, 'mae': 0.4, 'interval_accuracy': 0.5,
                         'linear_ramp_baseline': {
                             'spearman': 0.5, 'pearson': 0.5, 'mae': 0.5,
                             'interval_accuracy': 0.5}}},
        ]
        entry = ev.aggregate_entry(blocks)
        self.assertAlmostEqual(entry['mae'], 0.35)
        self.assertAlmostEqual(entry['spearman'], 0.75)
        # Window-weighted: (1.0 * 2 + 0.5 * 6) / 8 = 0.625.
        self.assertAlmostEqual(entry['interval_accuracy'], 0.625)
        self.assertEqual(entry['frames'], 40)
        self.assertEqual(entry['intervals'], 8)
        self.assertEqual(entry['scored_episodes'], 2)

    def test_success_f1_is_micro_over_answered_episodes(self):
        """Two true positives, one false positive, one false negative.

        F1 = 2 * 2 / (2 * 2 + 1 + 1) = 0.666667, and the unanswered episode is
        skipped entirely rather than counted as a negative.
        """
        def block(predicted, truth):
            return {'split': 'val',
                    'success': {'predicted': predicted, 'gt': truth},
                    'metrics': {'frames': 1, 'intervals': 0, 'spearman': None,
                                'pearson': None, 'mae': 0.0,
                                'interval_accuracy': None,
                                'linear_ramp_baseline': {
                                    'spearman': None, 'pearson': None,
                                    'mae': 0.0, 'interval_accuracy': None}}}
        blocks = [block(True, True), block(True, True), block(True, False),
                  block(False, True), block(True, None)]
        self.assertAlmostEqual(ev.aggregate_entry(blocks)['success_f1'],
                               0.666667)

    def test_success_f1_is_null_without_any_answered_episode(self):
        blocks = [{'split': 'test', 'success': None,
                   'metrics': {'frames': 1, 'intervals': 0, 'spearman': None,
                               'pearson': None, 'mae': 0.0,
                               'interval_accuracy': None,
                               'linear_ramp_baseline': {
                                   'spearman': None, 'pearson': None,
                                   'mae': 0.0, 'interval_accuracy': None}}}]
        self.assertIsNone(ev.aggregate_entry(blocks)['success_f1'])


class TestSplitSelection(unittest.TestCase):

    DOCUMENT = {'train': [1, 4], 'val': [2], 'test': [0, 3]}

    def test_all_is_the_union_in_ascending_order(self):
        indices, assignment = ev.resolve_split_selection(self.DOCUMENT, 'all')
        self.assertEqual(indices, [0, 1, 2, 3, 4])
        self.assertEqual(assignment, {0: 'test', 1: 'train', 2: 'val',
                                      3: 'test', 4: 'train'})

    def test_a_named_split_assigns_that_name_to_every_episode(self):
        indices, assignment = ev.resolve_split_selection(self.DOCUMENT, 'val')
        self.assertEqual(indices, [2])
        self.assertEqual(assignment, {2: 'val'})

    def test_an_episode_in_two_splits_is_refused(self):
        with self.assertRaises(SystemExit):
            ev.resolve_split_selection({'train': [1], 'val': [1]}, 'all')

    def test_an_unknown_split_is_refused(self):
        with self.assertRaises(SystemExit):
            ev.resolve_split_selection(self.DOCUMENT, 'holdout')


if __name__ == '__main__':
    unittest.main()
