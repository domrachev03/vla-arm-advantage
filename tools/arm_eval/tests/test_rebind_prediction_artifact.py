#!/usr/bin/env python3
"""Unit tests for tools/arm_eval/rebind_prediction_artifact.py.

Run::

    tools/arm_data/.venv/bin/python -m pytest tools/arm_eval/tests -q
    tools/arm_data/.venv/bin/python tools/arm_eval/tests/test_rebind_prediction_artifact.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / 'tools' / 'arm_eval'))

import evaluate_arm as ev  # noqa: E402
import rebind_prediction_artifact as rb  # noqa: E402


def _record(index: int, length: int) -> 'ev.EpisodeRecord':
    progress = np.linspace(0.0, 1.0, length, dtype=np.float64)
    keyframes = [
        {
            'frame_index': frame,
            'local_index': frame,
            'interval_predictions': [1, 1, 1, 1],
            'cls_prob': 0.9,
            'cls_prediction': 1,
        }
        for frame in range(length)
    ]
    return ev.EpisodeRecord(index=index, progress=progress, keyframes=keyframes,
                            recon_keyframes=keyframes,
                            reconstructed=progress.copy())


def _document() -> Dict[str, Any]:
    return ev.export_prediction_artifact(
        [_record(0, 400), _record(1, 300)], {0: 'train', 1: 'val'},
        frame_gap=30, n_obs_steps=4, interval_eps=1e-2, success_threshold=0.5,
        completions={0: {'gt': True, 'gt_frame': 399},
                     1: {'gt': None, 'gt_frame': None}},
        run={'name': 'unit'},
        dataset={'repo_id': 'placeholder/repo', 'revision': 'main', 'subpath': '',
                 'source_url': 'about:blank', 'dataset_id': None, 'fps': 30.0,
                 'total_episodes': 2, 'total_frames': 700},
        gt_progress_source='unit test',
        generated_at='2026-08-04T00:00:00+00:00')


def _dataset_root(fps: float = 30.0, episodes: int = 2,
                  frames: int = 700) -> Path:
    root = Path(tempfile.mkdtemp())
    (root / 'meta').mkdir()
    (root / 'meta' / 'info.json').write_text(json.dumps(
        {'fps': fps, 'total_episodes': episodes, 'total_frames': frames}),
        encoding='utf-8')
    return root


class TestRebind(unittest.TestCase):

    def setUp(self) -> None:
        self.source = _document()
        self.root = _dataset_root()

    def _rebound(self, **overrides: Any) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            'repo_id': 'org/registered', 'revision': 'main', 'subpath': '',
            'source_url': 'https://example.invalid/registered',
            'dataset_id': 3, 'generated_at': '2026-08-05T00:00:00+00:00',
        }
        kwargs.update(overrides)
        return rb.rebind(self.source, self.root, **kwargs)

    def test_only_the_binding_fields_and_the_stamp_change(self):
        """Everything the model produced must survive a rebind untouched."""
        before = copy.deepcopy(self.source)
        rebound = self._rebound()
        for key in ('schema_version', 'artifact_kind', 'tool', 'run', 'grid',
                    'episodes', 'aggregate_metrics'):
            self.assertEqual(rebound[key], before[key], key)
        self.assertEqual(rebound['generated_at'], '2026-08-05T00:00:00+00:00')
        changed = {key for key in rebound['dataset']
                   if rebound['dataset'][key] != before['dataset'][key]}
        self.assertEqual(changed, {'repo_id', 'source_url', 'dataset_id'})

    def test_the_source_document_is_not_mutated(self):
        before = copy.deepcopy(self.source)
        self._rebound()
        self.assertEqual(self.source, before)

    def test_the_binding_triple_and_id_are_taken_from_the_arguments(self):
        rebound = self._rebound(repo_id='org/other', revision='v2',
                                subpath='nested/dir', dataset_id=11)
        self.assertEqual(
            (rebound['dataset']['repo_id'], rebound['dataset']['revision'],
             rebound['dataset']['subpath'], rebound['dataset']['dataset_id']),
            ('org/other', 'v2', 'nested/dir', 11))

    def test_totals_and_fps_come_from_the_dataset_not_the_source_artifact(self):
        """A binding that names a different dataset must not keep old totals."""
        self.root = _dataset_root(fps=60.0, episodes=7, frames=1234)
        rebound = self._rebound()
        self.assertEqual(rebound['dataset']['fps'], 60.0)
        self.assertEqual(rebound['dataset']['total_episodes'], 7)
        self.assertEqual(rebound['dataset']['total_frames'], 1234)

    def test_source_url_defaults_to_the_source_artifact_value(self):
        rebound = self._rebound(source_url=None)
        self.assertEqual(rebound['dataset']['source_url'], 'about:blank')

    def test_the_result_still_passes_the_exporter_invariant_check(self):
        self.assertEqual(ev.validate_prediction_artifact(self._rebound()), [])

    def test_key_order_is_the_contract_order(self):
        self.assertEqual(list(self._rebound()), list(rb.TOP_LEVEL_ORDER))

    def test_a_foreign_schema_version_is_refused(self):
        self.source['schema_version'] = 2
        with self.assertRaises(SystemExit):
            self._rebound()

    def test_a_foreign_artifact_kind_is_refused(self):
        self.source['artifact_kind'] = 'something-else'
        with self.assertRaises(SystemExit):
            self._rebound()

    def test_an_unexpected_top_level_key_is_refused(self):
        self.source['extra'] = 1
        with self.assertRaises(SystemExit):
            self._rebound()

    def test_a_dataset_block_with_unexpected_keys_is_refused(self):
        self.source['dataset']['note'] = 'not in the contract'
        with self.assertRaises(SystemExit):
            self._rebound()


if __name__ == '__main__':
    unittest.main()
