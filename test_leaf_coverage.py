import unittest

import numpy as np

from leaf_coverage import visible_coverage


class LeafCoverageTests(unittest.TestCase):
    def test_overlap_counts_once_but_preserves_instances(self):
        masks = iter([[[1, 1, 0], [0, 0, 0]], [[0, 1, 1], [0, 0, 0]]])
        count, union = visible_coverage(masks, (2, 3, 3))
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(union, [[1, 1, 1], [0, 0, 0]])

    def test_no_predictions(self):
        count, union = visible_coverage([], (4, 9))
        self.assertEqual(count, 0)
        self.assertEqual(union.shape, (4, 9))
        self.assertFalse(union.any())

    def test_threshold_and_duplicate(self):
        mask = np.array([[0.5, 0.51, 1.0]])
        count, union = visible_coverage([mask, mask], mask.shape)
        self.assertEqual(count, 2)
        self.assertEqual(union.sum(), 2)

    def test_reject_padded_or_broadcastable_mask(self):
        with self.assertRaises(ValueError):
            visible_coverage([np.ones((1, 4))], (4, 4))
