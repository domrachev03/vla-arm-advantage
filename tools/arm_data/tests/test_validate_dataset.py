#!/usr/bin/env python3
"""Unit tests for tools/arm_data/validate_dataset.py.

These pin the two conditions this export is known to carry — decreasing
progress inside four episodes and six episodes that reach 1.0 without an
annotator-marked completion — as informational rather than fatal, while keeping
the underlying integrity assertions (frame table vs manifest) at error severity.

Run with::

    tools/arm_data/.venv/bin/python -m unittest discover -s tools/arm_data/tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import validate_dataset  # noqa: E402  (path is set up above)


def stub_dataset(manifest: Mapping[str, Any] | None) -> validate_dataset.Dataset:
    """A Dataset carrying only the manifest, which is all these checks read."""
    return validate_dataset.Dataset(root=Path('/nonexistent'),
                                    info={},
                                    manifest=manifest,
                                    episodes=None,
                                    frames=None,
                                    camera_keys=(),
                                    data_files=())


def manifest_for(curves: Mapping[int, Sequence[float]],
                 marked: Sequence[int]) -> Dict[str, Any]:
    return {
        'totals': {
            'marked_completions': len(marked)
        },
        'episode_detail': [{
            'episode_index': index,
            'frames': len(curve),
            'max_progress': max(curve),
            'completion': {
                'state': 'marked'
            } if index in marked else None,
        } for index, curve in sorted(curves.items())],
    }


def flatten(curves: Mapping[int, Sequence[float]]):
    """Concatenated progress plus the per-episode row slices."""
    progress: list = []
    slices: Dict[int, tuple] = {}
    for index, curve in sorted(curves.items()):
        slices[index] = (len(progress), len(progress) + len(curve))
        progress += list(curve)
    return np.asarray(progress, dtype=np.float64), slices


CURVES = {
    0: [0.0, 0.25, 0.5, 0.75, 1.0],
    1: [0.0, 0.5, 0.4, 0.6, 1.0],
    2: [0.0, 0.3, 0.6, 0.9, 1.0],
}


class ProgressRegressionTest(unittest.TestCase):

    def setUp(self) -> None:
        self.progress, self.slices = flatten(CURVES)

    def test_informational_severity_reports_without_failing(self) -> None:
        result = validate_dataset.check_progress_regressions(
            self.slices, self.progress, 'info')
        self.assertTrue(result.passed)
        self.assertEqual(result.severity, 'info')
        self.assertEqual(result.details['regressive_episodes'], [1])
        self.assertEqual(result.details['per_episode'][0]['decreasing_steps'], 1)
        self.assertAlmostEqual(
            result.details['per_episode'][0]['total_decrease'], 0.1)

    def test_strict_severity_fails_on_the_same_data(self) -> None:
        result = validate_dataset.check_progress_regressions(
            self.slices, self.progress, 'error')
        self.assertFalse(result.passed)
        self.assertEqual(result.severity, 'error')
        self.assertEqual(result.details['regressive_episodes'], [1])

    def test_monotone_data_reports_no_regressive_episode(self) -> None:
        progress, slices = flatten({0: CURVES[0], 2: CURVES[2]})
        for severity in ('info', 'error'):
            result = validate_dataset.check_progress_regressions(
                slices, progress, severity)
            self.assertTrue(result.passed)
            self.assertEqual(result.details['regressive_episodes'], [])


class CompletionTest(unittest.TestCase):

    def setUp(self) -> None:
        self.progress, self.slices = flatten(CURVES)
        self.dataset = stub_dataset(manifest_for(CURVES, marked=[0, 2]))
        self.state = validate_dataset.completion_state(
            self.dataset, self.slices, self.progress,
            validate_dataset.MAX_PROGRESS_TOLERANCE)

    def test_frame_table_agreeing_with_the_manifest_passes(self) -> None:
        result = validate_dataset.check_progress_completions(
            self.dataset, self.state)
        self.assertTrue(result.passed)
        self.assertEqual(result.details['episodes_reaching_completion'],
                         [0, 1, 2])

    def test_manifest_max_progress_disagreement_fails(self) -> None:
        manifest = manifest_for(CURVES, marked=[0, 2])
        manifest['episode_detail'][1]['max_progress'] = 0.5
        dataset = stub_dataset(manifest)
        state = validate_dataset.completion_state(
            dataset, self.slices, self.progress,
            validate_dataset.MAX_PROGRESS_TOLERANCE)
        result = validate_dataset.check_progress_completions(dataset, state)
        self.assertFalse(result.passed)
        self.assertEqual(result.severity, 'error')
        self.assertEqual(
            [entry['episode_index']
             for entry in result.details['max_progress_mismatches']], [1])

    def test_unmarked_completion_is_informational_and_enumerated(self) -> None:
        result = validate_dataset.check_completion_marking(
            self.dataset, self.state)
        self.assertTrue(result.passed)
        self.assertEqual(result.severity, 'info')
        self.assertEqual(
            result.details['reaching_completion_without_marked_completion'],
            [1])
        self.assertEqual(result.details['manifest_marked_completions'], [0, 2])

    def test_a_missing_manifest_fails(self) -> None:
        dataset = stub_dataset(None)
        state = validate_dataset.completion_state(
            dataset, self.slices, self.progress,
            validate_dataset.MAX_PROGRESS_TOLERANCE)
        self.assertFalse(
            validate_dataset.check_progress_completions(dataset, state).passed)


class ReportSeverityTest(unittest.TestCase):

    @staticmethod
    def _report(*results):
        return validate_dataset.build_report(stub_dataset(None), results)

    def test_informational_checks_do_not_fail_the_run(self) -> None:
        report = self._report(
            validate_dataset.CheckResult(name='info_only',
                                         passed=True,
                                         severity='info',
                                         summary=''),
            validate_dataset.CheckResult(name='warned',
                                         passed=False,
                                         severity='warning',
                                         summary=''))
        self.assertTrue(report['passed'])
        self.assertEqual(report['failed_checks'], [])
        self.assertEqual(report['warning_checks'], ['warned'])
        self.assertEqual(report['informational_checks'], ['info_only'])

    def test_an_error_level_failure_fails_the_run(self) -> None:
        report = self._report(
            validate_dataset.CheckResult(name='broken',
                                         passed=False,
                                         summary=''))
        self.assertFalse(report['passed'])
        self.assertEqual(report['failed_checks'], ['broken'])


class DecodeBackendTest(unittest.TestCase):

    def test_fluxvla_order_is_torchcodec_then_torchvision(self) -> None:
        self.assertEqual(validate_dataset.FLUXVLA_DECODE_BACKENDS,
                         ('torchcodec', 'torchvision_pyav'))
        probed = [name for name, _ in validate_dataset.DECODE_BACKENDS]
        self.assertEqual(probed[:2],
                         list(validate_dataset.FLUXVLA_DECODE_BACKENDS))

    def test_the_fallback_probe_goes_through_torchvision(self) -> None:
        """The fallback must exercise torchvision.io, not PyAV directly.

        FluxVLA's fallback is decode_video_frames_torchvision(backend='pyav'),
        whose video API is deprecated and removed in torchvision 0.24; a raw
        av.open() probe would pass on versions where FluxVLA's own path fails.
        """
        calls = []

        class FakeReader:

            def __init__(self, path, stream):
                calls.append(('VideoReader', path, stream))
                self.container = type('C', (), {'close': lambda self: None})()

            def seek(self, timestamp, keyframes_only=False):
                calls.append(('seek', timestamp, keyframes_only))

            def __iter__(self):
                return iter([{
                    'data': np.zeros((3, 224, 224), dtype=np.uint8),
                    'pts': 10.0,
                }])

        fake = type(
            'FakeTorchvision', (), {
                '__version__': '0.23.0',
                'set_video_backend': staticmethod(
                    lambda backend: calls.append(('backend', backend))),
                'io': type('io', (), {'VideoReader': FakeReader}),
            })
        sys.modules['torchvision'] = fake
        try:
            result = validate_dataset._decode_with_torchvision_pyav(
                Path('clip.mp4'), 10.0)
        finally:
            del sys.modules['torchvision']

        self.assertEqual(calls[0], ('backend', 'pyav'))
        self.assertEqual(calls[1], ('VideoReader', 'clip.mp4', 'video'))
        self.assertEqual(calls[2], ('seek', 10.0, True))
        self.assertEqual(result['frame_shape'], [3, 224, 224])
        self.assertEqual(result['frame_pts_s'], 10.0)


if __name__ == '__main__':
    unittest.main()
