"""Analytic surfaces, invariance, missing-data and evidence-rejection contracts."""

import math
import threading
import unittest

from pdse.analysis.back_contours import extract_back_contours
from pdse.analysis.spinal_surface import spinal_surface_candidates, trace_spinal_surface_line
from pdse.utils.geometry.contours import mesh_contours
from pdse.utils.geometry.surface import build_back_surface, camera_point
from pdse.utils.geometry.transforms import dot, in_frame, normal_aligned_frame


def curved_cloud(groove=True, yaw=0, tilt=0, missing=lambda u, v: False):
    normal = [0, -math.cos(tilt), -math.sin(tilt)]
    rotation = normal_aligned_frame(normal)
    lateral = [math.cos(yaw) * rotation["x"][i] + math.sin(yaw) * rotation["z"][i] for i in range(3)]
    depth = [-math.sin(yaw) * rotation["x"][i] + math.cos(yaw) * rotation["z"][i] for i in range(3)]
    origin = [-600 * normal[i] + 2200 * rotation["z"][i] for i in range(3)]
    def point(s, h, d=0):
        return [origin[i] + s * lateral[i] + (h - 900) * normal[i] + d * depth[i] for i in range(3)]
    points, pixels = [], []
    for v in range(101):
        h = 900 + v * 5
        center = 30 + 10 * math.sin((h - 900) / 500 * math.pi)
        for u in range(61):
            if missing(u, v):
                continue
            s = -150 + u * 5
            d = -0.0012 * s ** 2 + (18 * math.exp(-0.5 * ((s - center) / 20) ** 2) if groove else 0)
            points.append(point(s, h, d))
            pixels.append([u, v])
    joints = {"HIP_LEFT": point(-70, 900), "HIP_RIGHT": point(70, 900), "PELVIS": point(0, 900),
              "SPINE_NAVEL": point(0, 1050), "SPINE_CHEST": point(0, 1250), "NECK": point(0, 1400)}
    return {"points_camera_mm": points, "points_mm": [in_frame(p, rotation) for p in points],
            "pixels": pixels, "back_indices": list(range(len(points))), "transform": rotation,
            "floor_calibration": {"result": {"plane": {"n": normal, "d": 1500, "p": [-1500 * x for x in normal]}}},
            "roi": {"joints_mm": {key: in_frame(p, rotation) for key, p in joints.items()},
                    "lateral_axis_camera": lateral, "depth_axis_camera": depth}}


class SurfaceTests(unittest.TestCase):
    def estimate(self, cloud):
        surface, sections, depths, preview = extract_back_contours(cloud)
        candidates = spinal_surface_candidates(sections)
        reference = trace_spinal_surface_line(sections, candidates)
        return surface, sections, depths, preview, reference

    def test_sections_are_horizontal_depth_contours_are_constant_and_raw_points_are_preserved(self):
        cloud = curved_cloud()
        surface, sections, depths, preview, reference = self.estimate(cloud)
        self.assertEqual(surface["points_camera_mm"], cloud["points_camera_mm"])
        self.assertGreater(preview["quality"]["valid_sections"], 40)
        self.assertTrue(preview["height_lines"])
        self.assertTrue(preview["depth_lines"])
        for group in sections["sections"]:
            for line in group["lines_shd_mm"]:
                for point in line: self.assertAlmostEqual(point[1], group["value_mm"])
        for group in depths["contours"]:
            for line in group["lines_shd_mm"]:
                for point in line: self.assertAlmostEqual(point[2], group["value_mm"])
        self.assertTrue(reference["accepted"], reference["rejection_reasons"])

    def test_depth_moves_the_estimate_away_from_the_bone_prior_and_onto_the_measured_surface(self):
        _, sections, _, _, reference = self.estimate(curved_cloud())
        self.assertTrue(reference["accepted"], reference["rejection_reasons"])
        for segment in reference["segments"]:
            for sample in segment:
                s, h, d = sample["point_shd_mm"]
                expected = 30 + 10 * math.sin((h - 900) / 500 * math.pi)
                self.assertLess(abs(s - expected), 7)
                self.assertGreater(s, 20)  # All skeletal priors are at s=0.
                self.assertEqual(sample["point_camera_mm"], camera_point(sections["frame"], s, h, d))
                self.assertFalse(sample["interpolated"])

    def test_floor_tilt_and_global_torso_yaw_do_not_change_local_shape_or_apply_rotation_twice(self):
        _, _, _, _, original = self.estimate(curved_cloud())
        _, sections, _, _, changed = self.estimate(curved_cloud(yaw=0.4, tilt=0.3))
        self.assertTrue(changed["accepted"], changed["rejection_reasons"])
        a = [p["point_shd_mm"] for line in original["segments"] for p in line]
        b = [p["point_shd_mm"] for line in changed["segments"] for p in line]
        # Floating-point boundary levels may differ; compare interior heights.
        by_height = {round(p[1]): p for p in a}
        for s, h, d in b:
            if round(h) in by_height:
                self.assertLess(abs(s - by_height[round(h)][0]), 0.1)
        for group in changed["segments"]:
            for sample in group:
                self.assertAlmostEqual(dot(sample["point_camera_mm"], sections["frame"]["up_axis_camera"]) + 1500,
                                       sample["point_shd_mm"][1])

    def test_large_missing_band_is_not_meshed_or_bridged_by_a_reference_line(self):
        cloud = curved_cloud(missing=lambda u, v: 42 <= v <= 55)
        surface, _, _, _, reference = self.estimate(cloud)
        for face in surface["triangles"]:
            rows = [surface["pixels"][i][1] for i in face]
            self.assertLessEqual(max(rows) - min(rows), 1)
        self.assertTrue(reference["accepted"], reference["rejection_reasons"])
        self.assertEqual(len(reference["segments"]), 2)
        for segment in reference["segments"]:
            hs = [p["point_shd_mm"][1] for p in segment]
            self.assertFalse(min(hs) < 1110 and max(hs) > 1175)

    def test_smooth_back_without_a_groove_rejects_instead_of_returning_a_centre_line(self):
        _, _, _, _, reference = self.estimate(curved_cloud(groove=False))
        self.assertFalse(reference["accepted"])
        self.assertEqual(reference["segments"], [])
        self.assertTrue(reference["rejection_reasons"])
        self.assertFalse(any(row["candidates"] for row in reference["candidate_rows"]))

    def test_scalar_vertex_ties_and_constant_faces_do_not_make_duplicate_lines(self):
        vertices = [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 2]]
        result = mesh_contours(vertices, [[0, 1, 3], [0, 3, 2]], 2, [0, 1, 2])
        lines = result[1]["lines_shd_mm"]
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0]), 3)
        self.assertEqual(mesh_contours([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 1, 2]], 2, [1])[0]["lines_shd_mm"], [])

    def test_cancellation_is_checked_during_mesh_and_contour_computation(self):
        def cancel(): raise InterruptedError("cancelled")
        with self.assertRaises(InterruptedError): build_back_surface(curved_cloud(), check_cancel=cancel)
        with self.assertRaises(InterruptedError): extract_back_contours(curved_cloud(), check_cancel=cancel)


if __name__ == "__main__":
    unittest.main()
