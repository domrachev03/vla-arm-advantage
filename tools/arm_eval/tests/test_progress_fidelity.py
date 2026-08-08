import importlib.util
import sys
import unittest
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / 'evaluate_progress_fidelity.py'
SPEC = importlib.util.spec_from_file_location('evaluate_progress_fidelity', PATH)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


class TestProgressFidelity(unittest.TestCase):

    def test_groups_contiguous_regression_frames(self):
        events = module.regression_events([0.0, 0.2, 0.15, 0.1, 0.3])
        self.assertEqual([(event.start, event.end) for event in events],
                         [(2, 3)])
        self.assertAlmostEqual(events[0].drop, 0.1)

    def test_event_matching_is_one_to_one(self):
        gt = [module.Event(10, 15, 0.1), module.Event(40, 45, 0.1)]
        predicted = [module.Event(8, 9, 0.1), module.Event(42, 44, 0.1)]
        self.assertEqual(module.match_events(gt, predicted, tolerance=2),
                         [(1, 1), (0, 0)])

    def test_strict_report_catches_missing_regression(self):
        episode = {
            'episode_index': 3,
            'gt_progress': [0.0, 0.4, 0.2, 0.6, 1.0],
            'predicted_progress': [0.0, 0.25, 0.5, 0.75, 1.0],
        }
        report = module.evaluate([episode], event_tolerance=0)
        self.assertEqual(report['metrics']['regression_events_gt'], 1)
        self.assertEqual(report['metrics']['regression_events_matched'], 0)
        self.assertFalse(report['checks']['regression_event_recall']['passed'])


if __name__ == '__main__':
    unittest.main()
