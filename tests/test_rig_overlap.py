"""Depth B to depth A validation on small, organized XYZ captures."""

from dataclasses import replace
import json
import unittest

from pdse.types.frames import Image
from pdse.utils.geometry.rig_overlap import evaluate_overlap

try:
    import numpy as np
    import scipy.spatial
except ImportError:
    np = None


def image(rows, padding=0):
    values = np.asarray(rows, dtype="<i2")
    height, width, _ = values.shape
    stride = 6 * width + padding
    data = b"".join(row.tobytes() + b"\x01" * padding for row in values)
    return Image(data, width, height, stride, "XYZ16", 100)


@unittest.skipUnless(np is not None, "NumPy and SciPy are required")
class RigOverlapTests(unittest.TestCase):
    def setUp(self):
        self.xyz = image([[[0, 0, 1100], [10, 0, 1100]], [[0, -10, 1100], [10, -10, 1100]]])

    def test_rotation_translation_invalid_depth_and_padded_rows(self):
        b = image([[[-50, 30, 1000], [-50, 20, 1000], [5, 2, 0]],
                   [[-60, 30, 1000], [-60, 20, 1000], [1, 2, -100]]], padding=7)
        rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = evaluate_overlap(self.xyz, b, rotation, [30, 50, 100])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["points_a"], result["points_b"])
        self.assertEqual(result["points_b"][2], [0, -10, 1100])
        self.assertEqual(result["directional"]["b_to_a"]["count"], 4)
        self.assertEqual(result["median_mm"], 0)
        self.assertEqual(result["p95_mm"], 0)
        self.assertEqual(result["inlier_ratio"], 1)

    def test_disjoint_surfaces_remain_disjoint_at_the_given_transform(self):
        result = evaluate_overlap(self.xyz, self.xyz, np.eye(3), [0, 0, 300])
        self.assertEqual(result["threshold_mm"], 20)
        self.assertEqual(result["median_mm"], 300)
        self.assertEqual(result["p95_mm"], 300)
        self.assertEqual(result["inlier_ratio"], 0)
        self.assertEqual(result["points_b"][0][2], 1400)

    def test_unequal_coverage_counts_unmatched_regions_and_balances_both_views(self):
        extra = image([[[0, 0, 1120], [10, 0, 1120], [0, -10, 1120], [10, -10, 1120]],
                       [[0, 0, 1190], [10, 0, 1190], [0, -10, 1190], [10, -10, 1190]]])
        normal = evaluate_overlap(self.xyz, extra, np.eye(3), [0, 0, 0])
        reverse = evaluate_overlap(extra, self.xyz, np.eye(3), [0, 0, 0])
        self.assertEqual(normal["directional"]["a_to_b"]["inlier_ratio"], 1)
        self.assertEqual(normal["directional"]["b_to_a"]["inlier_ratio"], 0.5)
        for result in (normal, reverse):
            self.assertEqual(result["median_mm"], 20)
            self.assertEqual(result["p95_mm"], 90)
            self.assertEqual(result["inlier_ratio"], 0.75)
        lower = evaluate_overlap(extra, self.xyz, np.eye(3), [0, 0, 0], threshold_mm=19.9)
        self.assertEqual(lower["inlier_ratio"], 0)

    def test_preview_is_bounded_and_has_no_effect_on_metrics(self):
        y, x = np.mgrid[:256, :256]
        scene = image(np.stack((x, y, x * 0 + 1200), axis=2))
        result = evaluate_overlap(scene, scene, np.eye(3), [0, 0, 0])
        self.assertEqual(result["directional"]["a_to_b"]["count"], 65536)
        self.assertEqual(len(result["points_a"]), 50000)
        self.assertEqual(result["points_a"], result["points_b"])

    def test_reject_invalid_images_and_degenerate_clouds(self):
        for bad in (replace(self.xyz, stride_bytes=10), replace(self.xyz, format="DEPTH16"),
                    replace(self.xyz, data=self.xyz.data[:-1]), replace(self.xyz, width=-1),
                    image([[[0, 0, 0]]]), image([[[0, 0, 700], [0, 1, 700], [0, 2, 700]]])):
            with self.assertRaisesRegex(ValueError, "Camera B"):
                evaluate_overlap(self.xyz, bad, np.eye(3), [0, 0, 0])

    def test_reject_invalid_calibrations_and_thresholds(self):
        for rotation in (np.eye(4), np.eye(3) * 1.1, np.diag([-1, 1, 1]), np.diag([1, np.nan, 1])):
            with self.assertRaisesRegex(ValueError, "rotation"):
                evaluate_overlap(self.xyz, self.xyz, rotation, [0, 0, 0])
        for translation in ([0, 0], [0, np.inf, 0]):
            with self.assertRaisesRegex(ValueError, "translation"):
                evaluate_overlap(self.xyz, self.xyz, np.eye(3), translation)
        for threshold in (0, -1, True, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "threshold"):
                evaluate_overlap(self.xyz, self.xyz, np.eye(3), [0, 0, 0], threshold)
