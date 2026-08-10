#!/usr/bin/env python3
"""Unit tests for tools/arm_data/make_split.py.

Run with::

    tools/arm_data/.venv/bin/python -m unittest discover -s tools/arm_data/tests
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_split  # noqa: E402  (path is set up above)

TOOL_PATH = Path(make_split.__file__).resolve()
UNMARKED_COUNT = 6
TOTAL_EPISODES = 60
# Same count and length ordering as the real dataset: four regressive episodes,
# three of them in the long tertile and one in the median tertile.
REGRESSIVE = (14, 16, 31, 47)


def synthetic_episodes(total: int = TOTAL_EPISODES,
                       unmarked: int = UNMARKED_COUNT,
                       regressive: Sequence[int] = REGRESSIVE) -> list:
    """Episodes with a wide, non-monotonic length spread over the index order."""
    lengths = [700 + (index * 137) % 830 for index in range(total)]
    return [
        make_split.Episode(index=index,
                           length=lengths[index],
                           marked_completion=index >= unmarked,
                           decreasing_frames=(20 if index in regressive else 0),
                           total_decrease=(0.1 if index in regressive else 0.0))
        for index in range(total)
    ]


class MakeSplitTest(unittest.TestCase):

    def setUp(self) -> None:
        self.episodes = synthetic_episodes()

    def test_sizes_follow_default_40_10_10_partition(self) -> None:
        split = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        self.assertEqual(len(split['train']), 40)
        self.assertEqual(len(split['val']), 10)
        self.assertEqual(len(split['test']), 10)

    def test_splits_are_disjoint_and_cover_every_episode(self) -> None:
        split = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        train, val, test = (set(split[name]) for name in make_split.SPLIT_NAMES)

        self.assertEqual(train & val, set())
        self.assertEqual(train & test, set())
        self.assertEqual(val & test, set())
        self.assertEqual(len(train) + len(val) + len(test), TOTAL_EPISODES)
        self.assertEqual(train | val | test,
                         {episode.index for episode in self.episodes})

    def test_reproducible_across_two_invocations(self) -> None:
        first = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        second = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        self.assertEqual(first, second)

    def test_reproducible_when_episode_order_is_shuffled(self) -> None:
        reference = make_split.make_split(self.episodes,
                                          seed=make_split.DEFAULT_SEED)
        reordered = make_split.make_split(list(reversed(self.episodes)),
                                          seed=make_split.DEFAULT_SEED)
        self.assertEqual(reference, reordered)

    def test_different_seed_gives_a_different_split(self) -> None:
        first = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        second = make_split.make_split(self.episodes,
                                       seed=make_split.DEFAULT_SEED + 1)
        self.assertNotEqual(first['val'], second['val'])

    def test_val_and_test_span_every_length_tertile(self) -> None:
        split = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        tertiles = make_split.assign_tertiles(self.episodes)
        for name in make_split.HELD_OUT_SPLITS:
            covered = {tertiles[index] for index in split[name]}
            self.assertEqual(covered, set(make_split.TERTILE_NAMES),
                             f'{name} does not span all tertiles')

    def test_val_and_test_each_hold_an_unmarked_episode(self) -> None:
        split = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        unmarked = {episode.index for episode in self.episodes
                    if not episode.marked_completion}
        for name in make_split.HELD_OUT_SPLITS:
            self.assertTrue(unmarked & set(split[name]),
                            f'{name} has no episode without a marked completion')

    def test_val_and_test_each_hold_a_regressive_episode(self) -> None:
        split = make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED)
        regressive = {episode.index for episode in self.episodes
                      if episode.regressive}
        for name in make_split.HELD_OUT_SPLITS:
            self.assertTrue(
                regressive & set(split[name]),
                f'{name} has no regressive episode, so -1 interval recall '
                'cannot be measured on it')

    def test_regressive_stratification_holds_for_many_seeds(self) -> None:
        regressive = {episode.index for episode in self.episodes
                      if episode.regressive}
        for seed in range(make_split.DEFAULT_SEED, make_split.DEFAULT_SEED + 25):
            split = make_split.make_split(self.episodes, seed=seed)
            for name in make_split.HELD_OUT_SPLITS:
                self.assertTrue(regressive & set(split[name]),
                                f'seed {seed}: {name} has no regressive episode')

    def test_no_unmarked_episodes_is_tolerated(self) -> None:
        episodes = synthetic_episodes(unmarked=0)
        split = make_split.make_split(episodes, seed=make_split.DEFAULT_SEED)
        self.assertEqual([len(split[name]) for name in make_split.SPLIT_NAMES],
                         [40, 10, 10])

    def test_no_regressive_episodes_is_tolerated(self) -> None:
        episodes = synthetic_episodes(regressive=())
        split = make_split.make_split(episodes, seed=make_split.DEFAULT_SEED)
        self.assertEqual([len(split[name]) for name in make_split.SPLIT_NAMES],
                         [40, 10, 10])

    def test_single_regressive_episode_is_tolerated(self) -> None:
        """One regressive episode cannot reach both held-out splits."""
        episodes = synthetic_episodes(regressive=(14, ))
        split = make_split.make_split(episodes, seed=make_split.DEFAULT_SEED)
        holders = [name for name in make_split.HELD_OUT_SPLITS
                   if 14 in split[name]]
        self.assertEqual(len(holders), 1)

    def test_oversized_held_out_request_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_split.make_split(self.episodes[:10], val_size=6, test_size=6)


class VerifySplitTest(unittest.TestCase):

    def setUp(self) -> None:
        self.episodes = synthetic_episodes()
        self.split = make_split.make_split(self.episodes,
                                           seed=make_split.DEFAULT_SEED)

    def test_accepts_the_generated_split(self) -> None:
        make_split.verify_split(self.episodes, self.split)

    def test_rejects_overlapping_splits(self) -> None:
        broken = dict(self.split)
        broken['val'] = list(self.split['val']) + [self.split['train'][0]]
        with self.assertRaises(ValueError):
            make_split.verify_split(self.episodes, broken)

    def test_rejects_a_held_out_split_without_a_regressive_episode(self) -> None:
        regressive = {episode.index for episode in self.episodes
                      if episode.regressive}
        val = [index for index in self.split['val'] if index not in regressive]
        moved = sorted(set(self.split['val']) - set(val))
        broken = {
            'train': sorted(self.split['train'] + moved),
            'val': val,
            'test': list(self.split['test']),
        }
        with self.assertRaises(ValueError):
            make_split.verify_split(self.episodes, broken)


class DocumentTest(unittest.TestCase):

    def setUp(self) -> None:
        self.episodes = synthetic_episodes()
        self.split = make_split.make_split(self.episodes,
                                           seed=make_split.DEFAULT_SEED)
        self.document = make_split.build_document(
            self.episodes,
            self.split,
            seed=make_split.DEFAULT_SEED,
            dataset_root=make_split.DEFAULT_DATASET_ROOT)

    def test_records_seed_and_split_lists(self) -> None:
        self.assertEqual(self.document['seed'], make_split.DEFAULT_SEED)
        for name in make_split.SPLIT_NAMES:
            self.assertEqual(self.document[name], self.split[name])

    def test_statistics_match_the_episode_table(self) -> None:
        by_index = {episode.index: episode for episode in self.episodes}
        for name in make_split.SPLIT_NAMES:
            stats = self.document['statistics'][name]
            lengths = [by_index[index].length for index in self.split[name]]
            self.assertEqual(stats['episodes'], len(lengths))
            self.assertEqual(stats['frames'], sum(lengths))
            self.assertEqual(stats['length']['min'], min(lengths))
            self.assertEqual(stats['length']['max'], max(lengths))
        self.assertEqual(
            sum(self.document['statistics'][name]['frames']
                for name in make_split.SPLIT_NAMES),
            self.document['totals']['frames'])

    def test_statistics_record_regressive_and_unmarked_membership(self) -> None:
        by_index = {episode.index: episode for episode in self.episodes}
        for name in make_split.SPLIT_NAMES:
            stats = self.document['statistics'][name]
            self.assertEqual(
                stats['regressive_episodes'],
                sorted(index for index in self.split[name]
                       if by_index[index].regressive))
            self.assertEqual(stats['regressive'],
                             len(stats['regressive_episodes']))
            self.assertEqual(
                stats['without_marked_completion_episodes'],
                sorted(index for index in self.split[name]
                       if not by_index[index].marked_completion))
            self.assertEqual(stats['without_marked_completion'],
                             len(stats['without_marked_completion_episodes']))

        self.assertEqual(
            sorted(index for name in make_split.SPLIT_NAMES
                   for index in
                   self.document['statistics'][name]['regressive_episodes']),
            self.document['totals']['regressive_episodes'])

    def test_regressive_detail_names_the_owning_split(self) -> None:
        for entry in self.document['regressive_episode_detail']:
            self.assertIn(entry['episode_index'],
                          self.split[entry['split']])
            self.assertGreater(entry['decreasing_frames'], 0)

    def test_document_is_byte_stable(self) -> None:
        again = make_split.build_document(
            self.episodes,
            make_split.make_split(self.episodes, seed=make_split.DEFAULT_SEED),
            seed=make_split.DEFAULT_SEED,
            dataset_root=make_split.DEFAULT_DATASET_ROOT)
        self.assertEqual(json.dumps(self.document, indent=2),
                         json.dumps(again, indent=2))


class LoadRegressionsTest(unittest.TestCase):
    """``load_regressions`` must group by episode and order by frame index."""

    @staticmethod
    def _write_dataset(root: Path, curves: dict) -> None:
        episode_index, frame_index, progress = [], [], []
        for index, curve in curves.items():
            episode_index += [index] * len(curve)
            frame_index += list(range(len(curve)))
            progress += list(curve)
        # Shuffle deterministically so row order cannot be relied upon.
        order = sorted(range(len(progress)), key=lambda i: (i * 7) % len(progress))
        table = pa.table({
            'episode_index': [episode_index[i] for i in order],
            'frame_index': [frame_index[i] for i in order],
            'progress': pa.array([progress[i] for i in order], pa.float32()),
        })
        (root / 'data' / 'chunk-000').mkdir(parents=True)
        pq.write_table(table, root / 'data' / 'chunk-000' / 'file-000.parquet')

    def test_finds_decreasing_episodes_only(self) -> None:
        curves = {
            0: [0.0, 0.25, 0.5, 0.75, 1.0],
            1: [0.0, 0.5, 0.4, 0.6, 1.0],
            2: [0.0, 0.3, 0.3, 0.3, 1.0],
            3: [0.0, 0.4, 0.3, 0.2, 1.0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_dataset(root, curves)
            regressions = make_split.load_regressions(root)

        self.assertEqual(sorted(regressions), [1, 3])
        self.assertEqual(regressions[1].decreasing_frames, 1)
        self.assertAlmostEqual(regressions[1].total_decrease, 0.1, places=5)
        self.assertEqual(regressions[3].decreasing_frames, 2)
        self.assertAlmostEqual(regressions[3].total_decrease, 0.2, places=5)

    def test_float_noise_is_not_a_regression(self) -> None:
        curves = {0: [0.0, 0.5, 0.5 - 1e-12, 1.0]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_dataset(root, curves)
            self.assertEqual(make_split.load_regressions(root), {})


@unittest.skipUnless((make_split.DEFAULT_DATASET_ROOT / 'meta').is_dir(),
                     'unpacked human demonstration dataset is not available')
class RealDatasetTest(unittest.TestCase):

    def test_cli_writes_identical_json_on_two_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = []
            for name in ('first.json', 'second.json'):
                path = Path(tmp) / name
                subprocess.run(
                    [sys.executable, str(TOOL_PATH), '--output', str(path)],
                    check=True,
                    capture_output=True)
                outputs.append(path.read_bytes())
            self.assertEqual(outputs[0], outputs[1])

            document = json.loads(outputs[0])
            self.assertEqual(
                [len(document[name]) for name in make_split.SPLIT_NAMES],
                [80, 10, 10])
            self.assertEqual(document['seed'], make_split.DEFAULT_SEED)

    def test_regressive_episodes_match_the_committed_split_metadata(self) -> None:
        episodes = make_split.load_episodes(make_split.DEFAULT_DATASET_ROOT)
        with make_split.DEFAULT_OUTPUT.open('r', encoding='utf-8') as handle:
            document = json.load(handle)
        self.assertEqual(
            [episode.index for episode in episodes if episode.regressive],
            document['totals']['regressive_episodes'])

    def test_held_out_splits_hold_a_regressive_episode(self) -> None:
        if not make_split.DEFAULT_OUTPUT.exists():
            self.skipTest(f'{make_split.DEFAULT_OUTPUT} has not been generated')
        with make_split.DEFAULT_OUTPUT.open('r', encoding='utf-8') as handle:
            document = json.load(handle)
        for name in make_split.HELD_OUT_SPLITS:
            self.assertTrue(
                set(document['totals']['regressive_episodes']) &
                set(document[name]),
                f'{name} holds no regressive episode')
            self.assertEqual(
                document['statistics'][name]['regressive_episodes'],
                sorted(set(document['totals']['regressive_episodes']) &
                       set(document[name])))

    def test_committed_split_matches_a_fresh_run(self) -> None:
        if not make_split.DEFAULT_OUTPUT.exists():
            self.skipTest(f'{make_split.DEFAULT_OUTPUT} has not been generated')
        episodes = make_split.load_episodes(make_split.DEFAULT_DATASET_ROOT)
        document = make_split.build_document(
            episodes,
            make_split.make_split(episodes, seed=make_split.DEFAULT_SEED),
            seed=make_split.DEFAULT_SEED,
            dataset_root=make_split.DEFAULT_DATASET_ROOT)
        with make_split.DEFAULT_OUTPUT.open('r', encoding='utf-8') as handle:
            self.assertEqual(json.load(handle), document)


if __name__ == '__main__':
    unittest.main()
