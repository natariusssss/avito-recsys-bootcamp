import sys
import subprocess
from pathlib import Path
import tempfile
import unittest

import numpy as np

from candidates import EVENT, catalog_targets, popular_candidates
from i2i_kernels import historical_requests
from rank import FEATURES, metrics, read_fold, ROW

ROOT = Path(__file__).resolve().parents[1]
HOUR = 3_600_000_000


class CandidateGenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            catalog = [
                (10, 1, 11, 100), (20, 1, 11, 100), (30, 1, 12, 100),
                (40, 2, 11, 100), (50, 1, 11, 200), (60, 1, 13, 100),
            ]
            np.asarray(catalog, dtype='<i4').tofile(work / 'catalog.bin')
            events = [
                (1, 10, 0, 1, -3 * HOUR, 11, 100),
                (1, 20, 0, 1, -2 * HOUR, 11, 100),
                (2, 20, 1, 1, -2 * HOUR, 11, 100),
                (2, 30, 2, 1, -HOUR, 12, 100),
                (2, 60, 2, 1, HOUR, 13, 100),
                (3, 70, 0, 1, -HOUR, 11, 100),
            ]
            event_dtype = np.dtype('i4,i4,i4,i4,i8,i4,i4').newbyteorder('<')
            np.asarray(events, dtype=event_dtype).tofile(work / 'history.bin')
            requests = [(9, 10, -HOUR), (9, 20, -HOUR), (2, 10, -HOUR), (9, 70, -HOUR)]
            np.asarray(requests, dtype='<i4,i4,i8').tofile(work / 'requests.bin')
            subprocess.run([sys.executable, str(ROOT / 'candidates.py'), 'test', '--work', str(work)],
                           check=True)
            rows, counts, _ = read_fold(work, 'test')
            cls.rows = rows.copy()
            del rows
            np.testing.assert_array_equal(counts, [0, 0, 0, 0])

    def items(self, query):
        return set(self.rows['item'][self.rows['query'] == query])

    def feature(self, query, item, name):
        row = self.rows[(self.rows['query'] == query) & (self.rows['item'] == item)]
        return row['features'][0, FEATURES.index(name)]

    def test_strict_constraints_and_cutoff(self):
        self.assertEqual(self.items(2), {20, 60})
        self.assertEqual(self.feature(2, 20, 'user_favorites'), 1)
        self.assertEqual(self.feature(2, 60, 'decayed_item_contacts'), 0)

    def test_transition_has_direction(self):
        self.assertGreater(self.feature(0, 20, 'anchor_forward_transition'), 0)
        self.assertEqual(self.feature(1, 10, 'anchor_forward_transition'), 0)
        self.assertGreater(self.feature(1, 10, 'anchor_covisit'), 0)

    def test_removed_anchor_uses_known_metadata(self):
        self.assertEqual(self.items(3), {10, 20, 30, 60})


class PopularityBaselineTest(unittest.TestCase):
    def test_skip_excluded_items_and_fill_top_100_in_popularity_order(self):
        group = np.arange(150, dtype=np.int32)
        contacted = np.array([0, 0, 2, 4], dtype=np.int32)
        expected = [item for item in group if item not in (0, 1, 2, 4)][:100]
        np.testing.assert_array_equal(popular_candidates(group, 1, contacted), expected)


class TemporalLabelTest(unittest.TestCase):
    def test_only_first_eligible_contacts_in_next_day_are_positive(self):
        events = np.array([
            (1, 0, 0, 1, -3 * HOUR, 1, 1),
            (1, 1, 2, 1, -2 * HOUR, 1, 1),
            (1, 1, 2, 1, HOUR, 1, 1),
            (1, 2, 2, 1, 2 * HOUR, 1, 1),
            (1, 3, 2, 1, 24 * HOUR, 1, 1),
        ], dtype=EVENT)
        result = historical_requests(
            events, np.array([0, 5], np.int32), np.array([2], np.int32),
            np.zeros(4, np.int32), np.ones((4, 3), np.int32), 0,
        )
        self.assertEqual(list(result[1]), [0])
        self.assertEqual(list(result[3]), [2])
        self.assertEqual(list(result[4]), [0, 1])


    def test_full_catalog_can_label_an_item_with_no_prior_events(self):
        events = np.array([
            (1, 0, 0, 1, -3 * HOUR, 1, 1),
            (1, 1, 2, 1, -2 * HOUR, 1, 1),
            (1, 1, 2, 1, HOUR, 1, 1),
            (1, 2, 2, 1, 2 * HOUR, 1, 1),
            (1, 2, 2, 1, 3 * HOUR, 1, 1),
            (1, 3, 2, 1, 4 * HOUR, 1, 1),
            (1, 4, 2, 1, 24 * HOUR, 1, 1),
        ], dtype=EVENT)
        labels, offsets = catalog_targets(
            events, np.array([0, len(events)]), np.array([2]), 0,
            np.array([0]), np.array([0]), np.zeros(5, np.int32),
            np.array([0, 0, 0, -1, 0]),
        )
        np.testing.assert_array_equal(labels, [2])
        np.testing.assert_array_equal(offsets, [0, 1])


class RankingMetricsTest(unittest.TestCase):
    def test_macro_metrics_include_queries_with_zero_hits(self):
        rows = np.zeros(2, dtype=ROW)
        rows['label'] = [0, 1]
        totals = np.array([1, 1], dtype=np.uint32)
        result = metrics(rows, totals)
        self.assertAlmostEqual(result['recall_at_100'], 0.5)
        self.assertAlmostEqual(result['ndcg_at_10'], 0.5 / np.log2(3))


if __name__ == '__main__':
    unittest.main()
