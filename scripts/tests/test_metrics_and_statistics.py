"""Check the segmentation metrics and the paired statistics on small known cases.

Runs in seconds without data or GPU:
    python -m unittest scripts.tests.test_metrics_and_statistics
"""

import itertools
import unittest

import numpy as np

from src.analysis.statistical_tests import (
    cluster_bootstrap,
    holm_adjust,
    paired_permutation,
)
from src.metrics.segmentation_metrics import (
    dice_score,
    evaluate_segmentation,
    volume_similarity,
)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros((12, 12, 12), dtype=np.int64)
        self.target[2:8, 2:8, 2:8] = 1
        self.prediction = np.zeros_like(self.target)
        self.prediction[3:9, 2:8, 2:8] = 1  # the same cube, shifted by one voxel

    def test_dice_and_volume_similarity(self):
        # 5 of 6 slices overlap: Dice = 2 * 180 / 432; both volumes are 216 voxels.
        self.assertAlmostEqual(dice_score(self.prediction, self.target, 1), 5 / 6)
        self.assertEqual(volume_similarity(self.prediction, self.target, 1), 1.0)
        self.assertTrue(np.isnan(dice_score(self.prediction, self.target, 2)))

    def test_surface_distances(self):
        metrics = evaluate_segmentation(
            self.prediction, self.target, [1, 2], (2.0, 1.0, 1.0)
        )
        # A one-voxel shift along an axis of spacing 2 mm moves the two end faces by 2 mm.
        self.assertAlmostEqual(metrics[1]["hd95"], 2.0)
        self.assertGreater(metrics[1]["assd"], 0)
        self.assertLess(metrics[1]["assd"], 2.0)
        self.assertTrue(np.isnan(metrics[2]["hd95"]))
        missing = evaluate_segmentation(
            np.zeros_like(self.target), self.target, [1], (1, 1, 1)
        )
        self.assertEqual(missing[1]["hd95"], np.inf)
        self.assertEqual(missing[1]["vs"], 0)


class StatisticsTests(unittest.TestCase):
    def test_sign_flip_test_matches_brute_force(self):
        groups = [[0.02], [0.01, 0.015], [-0.005], [0.03], [0.004, -0.001]]
        sums = np.array([sum(g) for g in groups])
        observed = abs(sums.sum())
        flips = [
            abs(np.dot(signs, sums))
            for signs in itertools.product((1, -1), repeat=len(sums))
        ]
        expected = np.mean([value >= observed - 1e-12 for value in flips])
        self.assertAlmostEqual(paired_permutation(groups), expected)

    def test_holm_adjustment(self):
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(holm_adjust([0.5, 0.9]), [1.0, 1.0])

    def test_cluster_bootstrap_is_seeded_and_covers_the_mean(self):
        groups = [[0.1], [0.2, 0.3], [0.05], [0.15]]
        first = cluster_bootstrap(groups, np.random.default_rng(2026), resamples=2000)
        second = cluster_bootstrap(groups, np.random.default_rng(2026), resamples=2000)
        self.assertEqual(first, second)
        self.assertLess(first[0], 0.16)
        self.assertGreater(first[1], 0.16)


if __name__ == "__main__":
    unittest.main()
