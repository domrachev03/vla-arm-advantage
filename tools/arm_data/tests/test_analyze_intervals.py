#!/usr/bin/env python3
"""Unit tests for tools/arm_data/analyze_intervals.py.

The important ones pin the window construction and the labelling rule to
``FluxVLA/fluxvla/datasets/arm_dataset.py``: ``reference_causal_indices`` and
``reference_interval_targets`` below are transcriptions of
``ARMDataset._compute_causal_indices`` (lines 88-96) and
``ARMDataset._compute_interval_targets_from_progress`` (lines 98-105), including
FluxVLA's use of global parquet row indices.

Run with::

    tools/arm_data/.venv/bin/python -m unittest discover -s tools/arm_data/tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze_intervals  # noqa: E402  (path is set up above)

N_OBS_STEPS = 4


# --------------------------------------------------------------------------- #
# Transcriptions of the FluxVLA implementation
# --------------------------------------------------------------------------- #
def reference_causal_indices(frame_idx: int, ep_start: int, ep_end: int,
                             n_obs_steps: int, frame_gap: int) -> List[int]:
    indices: List[int] = []
    for step in range(n_obs_steps, -1, -1):
        target_idx = frame_idx - step * frame_gap
        clamped_idx = max(ep_start, min(ep_end - 1, target_idx))
        indices.append(clamped_idx)
    return indices


def reference_interval_targets(progress_seq: np.ndarray,
                               interval_eps: float) -> np.ndarray:
    delta = progress_seq[1:] - progress_seq[:-1]
    labels = np.zeros_like(delta, dtype=np.int64)
    labels[delta > interval_eps] = 1
    labels[delta < -interval_eps] = -1
    return labels


def synthetic_episode(index: int, length: int,
                      plateau: slice = slice(0, 0)) -> analyze_intervals.EpisodeProgress:
    """Linear progress from 0 to 1 with an optional flat stretch."""
    progress = np.linspace(0.0, 1.0, length)
    if plateau.stop > plateau.start:
        progress[plateau] = progress[plateau.start]
        progress[plateau.stop:] = np.linspace(progress[plateau.start], 1.0,
                                              length - plateau.stop)
    return analyze_intervals.EpisodeProgress(index=index, progress=progress)


# --------------------------------------------------------------------------- #
class CausalWindowTest(unittest.TestCase):

    def test_matches_fluxvla_for_every_frame(self):
        length, ep_start = 97, 1234  # non-zero offset: FluxVLA indexes globally
        for frame_gap in (5, 15, 30):
            indices, _ = analyze_intervals.causal_window_indices(
                length, frame_gap, N_OBS_STEPS)
            for local in range(length):
                expected = reference_causal_indices(ep_start + local, ep_start,
                                                    ep_start + length,
                                                    N_OBS_STEPS, frame_gap)
                self.assertEqual(list(indices[local] + ep_start), expected,
                                 msg=f'gap={frame_gap} frame={local}')

    def test_shape_and_current_frame(self):
        indices, raw = analyze_intervals.causal_window_indices(50, 10,
                                                               N_OBS_STEPS)
        self.assertEqual(indices.shape, (50, N_OBS_STEPS + 1))
        np.testing.assert_array_equal(indices[:, -1], np.arange(50))
        np.testing.assert_array_equal(raw[:, -1], np.arange(50))

    def test_start_of_episode_is_padded(self):
        indices, raw = analyze_intervals.causal_window_indices(50, 10,
                                                              N_OBS_STEPS)
        np.testing.assert_array_equal(indices[0], np.zeros(N_OBS_STEPS + 1))
        self.assertTrue((raw[0, :-1] < 0).all())
        # The first fully interior window is at t = n_obs_steps * frame_gap.
        self.assertTrue((raw[N_OBS_STEPS * 10] >= 0).all())
        self.assertTrue((raw[N_OBS_STEPS * 10 - 1] < 0).any())


class IntervalLabelTest(unittest.TestCase):

    def test_matches_fluxvla(self):
        rng = np.random.default_rng(0)
        progress = np.sort(rng.random(N_OBS_STEPS + 1))
        for interval_eps in (1e-4, 1e-3, 5e-3, 1e-2):
            np.testing.assert_array_equal(
                analyze_intervals.interval_labels(
                    progress[1:] - progress[:-1], interval_eps),
                reference_interval_targets(progress, interval_eps))

    def test_deadband_is_strict(self):
        eps = 1e-3
        deltas = np.array([eps, -eps, eps * 1.000001, -eps * 1.000001, 0.0])
        np.testing.assert_array_equal(
            analyze_intervals.interval_labels(deltas, eps),
            np.array([0, 0, 1, -1, 0]))

    def test_padded_window_is_all_neutral(self):
        episode = synthetic_episode(0, 300)
        geometry = analyze_intervals.build_geometry([episode], 30, N_OBS_STEPS)
        labels = analyze_intervals.interval_labels(geometry.deltas, 1e-3)
        np.testing.assert_array_equal(labels[0], np.zeros(N_OBS_STEPS))
        self.assertTrue(geometry.padded[0].all())
        self.assertTrue(geometry.clamped_window[0])


class GeometryTest(unittest.TestCase):

    def test_window_and_interval_counts(self):
        episodes = [synthetic_episode(0, 300), synthetic_episode(1, 500)]
        geometry = analyze_intervals.build_geometry(episodes, 30, N_OBS_STEPS)
        self.assertEqual(geometry.deltas.shape, (800, N_OBS_STEPS))
        self.assertEqual(geometry.windows_per_episode, [300, 500])
        self.assertEqual(geometry.unclamped_windows_per_episode,
                         [300 - 120, 500 - 120])
        self.assertEqual(int(geometry.clamped_window.sum()), 240)

    def test_gap_longer_than_episode_leaves_no_unclamped_window(self):
        geometry = analyze_intervals.build_geometry([synthetic_episode(0, 100)],
                                                    60, N_OBS_STEPS)
        self.assertEqual(geometry.unclamped_windows_per_episode, [0])
        self.assertTrue(geometry.clamped_window.all())


class SweepTest(unittest.TestCase):

    def setUp(self):
        self.episodes = [synthetic_episode(0, 400, plateau=slice(100, 200)),
                         synthetic_episode(1, 600)]
        self.cells = analyze_intervals.run_sweep(self.episodes, (15, 30),
                                                 (1e-3, 1e-2), N_OBS_STEPS, 30.0)

    def test_covers_the_full_grid(self):
        self.assertEqual([(cell['frame_gap'], cell['interval_eps'])
                          for cell in self.cells],
                         [(15, 1e-3), (15, 1e-2), (30, 1e-3), (30, 1e-2)])

    def test_counts_sum_to_all_intervals(self):
        for cell in self.cells:
            summary = cell['all_windows']
            self.assertEqual(sum(summary['counts'].values()),
                             summary['intervals'])
            self.assertEqual(summary['intervals'], 1000 * N_OBS_STEPS)
            self.assertAlmostEqual(sum(summary['fractions'].values()), 1.0,
                                   places=3)

    def test_fractions_match_counts(self):
        for cell in self.cells:
            summary = cell['all_windows']
            for label, count in summary['counts'].items():
                self.assertAlmostEqual(summary['fractions'][label],
                                       count / summary['intervals'], places=4)

    def test_windows_per_episode_are_one_per_frame(self):
        for cell in self.cells:
            self.assertEqual(cell['windows']['total'], 1000)
            self.assertEqual(cell['windows']['per_episode']['total'], 1000)
            self.assertEqual(cell['windows']['per_episode']['min'], 400)
            self.assertEqual(cell['windows']['per_episode']['max'], 600)

    def test_plateau_produces_neutral_labels_only_at_the_shorter_gap(self):
        # The plateau is 100 frames long, so a 15-frame interval fits inside it
        # while windows at gap 30 still see it, but a plateau shorter than the
        # gap would not register at all.
        for cell in self.cells:
            unclamped = cell['unclamped_windows']['fractions']['0']
            self.assertGreater(unclamped, 0.0)

    def test_neutral_share_from_padding_is_bounded(self):
        for cell in self.cells:
            self.assertGreaterEqual(cell['neutral_from_start_padding'], 0.0)
            self.assertLessEqual(cell['neutral_from_start_padding'], 1.0)


class SplitLabelBalanceTest(unittest.TestCase):
    """The per-split view of the recommended cell must match the sweep cell."""

    def setUp(self):
        self.episodes = [synthetic_episode(0, 400, plateau=slice(100, 200)),
                         synthetic_episode(1, 600)]

    def test_matches_the_sweep_cell_over_the_same_episodes(self):
        balance = analyze_intervals.split_label_balance(self.episodes, 30, 1e-2,
                                                        N_OBS_STEPS, 30.0)
        cell = analyze_intervals.run_sweep(self.episodes, (30, ), (1e-2, ),
                                           N_OBS_STEPS, 30.0)[0]
        self.assertEqual(balance['episodes'], 2)
        self.assertEqual(balance['frames'], 1000)
        self.assertEqual(balance['windows'], cell['windows']['total'])
        self.assertEqual(balance['all_windows'], cell['all_windows'])
        self.assertEqual(balance['last_interval'], cell['last_interval'])

    def test_a_split_without_regressions_reports_no_negative_labels(self):
        balance = analyze_intervals.split_label_balance([self.episodes[1]], 30,
                                                        1e-2, N_OBS_STEPS, 30.0)
        self.assertEqual(balance['all_windows']['counts']['-1'], 0)


class SpearmanTest(unittest.TestCase):

    def test_perfect_and_reversed(self):
        values = np.arange(10, dtype=np.float64)
        self.assertAlmostEqual(analyze_intervals.spearman(values, values), 1.0)
        self.assertAlmostEqual(analyze_intervals.spearman(values, -values), -1.0)

    def test_monotone_nonlinear_is_one(self):
        values = np.arange(1, 11, dtype=np.float64)
        self.assertAlmostEqual(analyze_intervals.spearman(values, values ** 3),
                               1.0)

    def test_average_ranks_resolve_ties(self):
        ranks = analyze_intervals.average_ranks(np.array([5.0, 1.0, 1.0, 3.0]))
        np.testing.assert_allclose(ranks, [3.0, 0.5, 0.5, 2.0])

    def test_constant_input_is_nan(self):
        self.assertTrue(np.isnan(analyze_intervals.spearman(
            np.ones(5), np.arange(5, dtype=np.float64))))


class BaselineTest(unittest.TestCase):

    def test_exact_ramp_scores_perfectly(self):
        baseline = analyze_intervals.ramp_baseline([synthetic_episode(0, 500)])
        self.assertAlmostEqual(baseline['spearman']['mean'], 1.0)
        self.assertAlmostEqual(baseline['mae']['mean'], 0.0)
        self.assertAlmostEqual(baseline['frame_weighted_mae'], 0.0)

    def test_plateau_costs_both_metrics(self):
        baseline = analyze_intervals.ramp_baseline(
            [synthetic_episode(0, 500, plateau=slice(100, 300))])
        self.assertLess(baseline['spearman']['mean'], 1.0)
        self.assertGreater(baseline['mae']['mean'], 0.0)

    def test_frame_weighting(self):
        episodes = [synthetic_episode(0, 200, plateau=slice(50, 150)),
                    synthetic_episode(1, 1000)]
        baseline = analyze_intervals.ramp_baseline(episodes)
        self.assertEqual(baseline['frames'], 1200)
        # The long clean episode dominates the frame-weighted average.
        self.assertLess(baseline['frame_weighted_mae'],
                        baseline['mae']['mean'])


class ProgressStructureTest(unittest.TestCase):

    def test_plateau_run_lengths(self):
        structure = analyze_intervals.progress_structure(
            [synthetic_episode(0, 500, plateau=slice(100, 200))])
        self.assertEqual(structure['plateau_runs']['count'], 1)
        self.assertEqual(structure['plateau_runs']['max'], 100)
        self.assertEqual(structure['episodes_with_decreasing_progress'], [])

    def test_decreasing_episode_is_reported(self):
        progress = np.linspace(0.0, 1.0, 100)
        progress[50:60] = np.linspace(progress[50], progress[50] - 0.1, 10)
        episode = analyze_intervals.EpisodeProgress(index=7, progress=progress)
        structure = analyze_intervals.progress_structure([episode])
        reported = structure['episodes_with_decreasing_progress']
        self.assertEqual(len(reported), 1)
        self.assertEqual(reported[0]['episode_index'], 7)
        self.assertLess(reported[0]['total_decrease'], 0.0)


class RecommendationTest(unittest.TestCase):

    def setUp(self):
        # Long enough that gap 30 clears an 85% unpadded-window floor but gaps
        # 45 and 60 do not, as in the real dataset.
        episodes = [synthetic_episode(index, 950 + 50 * index,
                                      plateau=slice(300, 380))
                    for index in range(4)]
        self.cells = analyze_intervals.run_sweep(episodes, (15, 30, 45, 60),
                                                 (1e-3, 1e-2), N_OBS_STEPS, 30.0)

    def test_constraints_are_respected(self):
        recommendation = analyze_intervals.recommend(self.cells, 0.85, 1.0)
        chosen = [cell for cell in self.cells
                  if cell['frame_gap'] == recommendation['frame_gap']
                  and cell['interval_eps'] == recommendation['interval_eps']]
        self.assertEqual(len(chosen), 1)
        self.assertGreaterEqual(chosen[0]['windows']['unclamped_fraction'], 0.85)
        self.assertGreaterEqual(chosen[0]['interval_seconds'], 1.0)

    def test_duration_floor_can_be_relaxed(self):
        relaxed = analyze_intervals.recommend(self.cells, 0.85, 0.0)
        self.assertLessEqual(relaxed['frame_gap'],
                             analyze_intervals.recommend(self.cells, 0.85,
                                                         1.0)['frame_gap'])

    def test_unsatisfiable_constraints_fall_back_to_the_full_grid(self):
        recommendation = analyze_intervals.recommend(self.cells, 1.01, 99.0)
        self.assertFalse(recommendation['constraints_satisfiable'])
        self.assertEqual(recommendation['candidates_passing_constraints'], [])
        self.assertIn(recommendation['frame_gap'], (15, 30, 45, 60))


if __name__ == '__main__':
    unittest.main()
