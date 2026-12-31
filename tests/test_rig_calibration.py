"""Exercise board detection and stereo extrinsics on synthetic synchronized JPEGs."""

import json
import unittest

from pdse.utils.geometry.rig_calibration import ChArUcoCalibrator, board_png


try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None


def transform(rotvec, translation):
    result = np.eye(4)
    result[:3, :3] = cv.Rodrigues(np.asarray(rotvec, dtype=float))[0]
    result[:3, 3] = translation
    return result


def geometry(extrinsics):
    return {"width": 1280, "height": 720, "distortion": [0] * 8,
            "matrix": [[920, 0, 640], [0, 925, 360], [0, 0, 1]],
            "depth_to_color": {"rotation": extrinsics[:3, :3].tolist(),
                               "translation_mm": extrinsics[:3, 3].tolist()}}


def render(board, pose, camera):
    # The mat spans [0, 245] x [0, 175] mm. Its boundary lies half a pixel outside the raster.
    target = np.array([[0, 0, 0], [245, 0, 0], [245, 175, 0], [0, 175, 0]], dtype=float)
    xy, _ = cv.projectPoints(target, pose[:3, :3], pose[:3, 3], np.asarray(camera["matrix"], dtype=float), None)
    edges = np.array([[0, 0], [1400, 0], [1400, 1000], [0, 1000]], dtype=np.float32) - 0.5
    homography = cv.getPerspectiveTransform(edges, xy.astype(np.float32))
    image = cv.warpPerspective(board, homography, (camera["width"], camera["height"]), borderValue=255)
    return cv.imencode(".jpg", image)[1].tobytes()


def synthetic_sequence():
    board = cv.imdecode(np.frombuffer(board_png(), dtype=np.uint8), cv.IMREAD_GRAYSCALE)
    a = transform([0.03, 0.01, 0], [20, 1, 2])
    b = transform([0.01, -0.02, 0], [22, 1, 3])
    lens_a, lens_b = geometry(a), geometry(b)
    b_to_a = transform([0, -0.2, 0.02], [220, 10, 30])
    views = []
    for i in range(10):
        pose = transform([0.03 * (i - 3), 0.05 * (i - 4), 0.025 * (i - 5)],
                         [-270 + 30 * i, -120 + 65 * (i % 3), 850 + i * 35])
        views.append((render(board, a @ pose, lens_a),
                          render(board, b @ np.linalg.inv(b_to_a) @ pose, lens_b)))
    return lens_a, lens_b, b_to_a, views


@unittest.skipUnless(hasattr(getattr(cv, "aruco", None), "CharucoDetector"), "OpenCV 4.10 required")
class StereoGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.b_to_a, cls.views = synthetic_sequence()

    def test_depth_b_to_depth_a_with_different_factory_offsets(self):
        strategy = ChArUcoCalibrator()
        for index, pair in enumerate(self.views, 1):
            strategy.add_pair(index, *pair)
        result = strategy.solve(self.a, self.b)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["used_indices"], list(range(1, 11)))
        self.assertEqual(result["rejected"], [])
        self.assertEqual(result["board"]["square_mm"], 35)
        self.assertLess(result["rms_px"], 0.6)
        np.testing.assert_allclose(result["rotation"], self.b_to_a[:3, :3], atol=0.005)
        np.testing.assert_allclose(result["translation_mm"], self.b_to_a[:3, 3], atol=4)
        self.assertAlmostEqual(result["baseline_mm"], np.linalg.norm(self.b_to_a[:3, 3]), delta=4)

    def test_reject_incomplete_repeated_and_mismatched_views_then_refit(self):
        strategy = ChArUcoCalibrator()
        for index, pair in enumerate(self.views[:8], 1):
            strategy.add_pair(index, *pair)
        strategy.add_pair(9, self.views[-1][0], self.views[2][1])
        strategy.add_pair(10, *self.views[0])
        strategy.add_pair(11, b"bad jpeg", self.views[0][1])
        strategy.add_pair(12, self.views[0][0], self.views[0][0])
        result = strategy.solve(self.a, self.b)
        self.assertEqual(result["used_indices"], list(range(1, 9)))
        self.assertEqual([(row["index"], row["reason"]) for row in result["rejected"]],
                         [(9, "high_reprojection_error"), (10, "duplicate_board_pose"),
                          (11, "invalid_color_image"), (12, "identical_color_images")])
        self.assertLess(result["rms_px"], 0.6)

    def test_reject_repeated_poses_and_duplicate_index(self):
        strategy = ChArUcoCalibrator()
        for index in range(1, 7):
            strategy.add_pair(index, *self.views[0])
        with self.assertRaisesRegex(ValueError, "duplicate_board_pose"):
            strategy.solve(self.a, self.b)
        with self.assertRaisesRegex(ValueError, "unique"):
            strategy.add_pair(1, *self.views[1])

    def test_small_factory_scale_is_reported_without_scaling_depth_clouds(self):
        strategy = ChArUcoCalibrator()
        for index, pair in enumerate(self.views, 1):
            strategy.add_pair(index, *pair)
        # A real Femto Bolt recording has a smallest singular value of about 0.99463.
        factory = self.a["depth_to_color"]
        scaled = np.asarray(factory["rotation"]) @ np.diag([0.99463, 1, 1])
        a = dict(self.a, depth_to_color=dict(factory, rotation=scaled.tolist()))
        result = strategy.solve(a, self.b)
        self.assertAlmostEqual(result["factory_rotation_correction"]["a"], 0.00537)
        rotation = np.asarray(result["rotation"])
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(result["translation_mm"], self.b_to_a[:3, 3], atol=4)
        invalid = dict(factory, rotation=(scaled * 0.9).tolist())
        with self.assertRaisesRegex(ValueError, "rotation"):
            strategy.solve(dict(self.a, depth_to_color=invalid), self.b)

    def test_invalid_scale_resolution_and_geometry(self):
        for pitch in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                ChArUcoCalibrator(pitch)
        strategy = ChArUcoCalibrator()
        strategy.add_pair(1, *self.views[0])
        with self.assertRaisesRegex(ValueError, "resolution"):
            strategy.solve(dict(self.a, width=1920), dict(self.b, width=1920))
        with self.assertRaisesRegex(ValueError, "geometry"):
            strategy.solve(self.a, dict(self.b, distortion=[float("nan")] * 8))
        bad = dict(self.a["depth_to_color"], rotation=np.diag([1, 1, -1]).tolist())
        with self.assertRaisesRegex(ValueError, "geometry"):
            strategy.solve(dict(self.a, depth_to_color=bad), self.b)
