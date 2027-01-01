"""Single-frame SKEL posture geometry without model weights, CUDA or camera access."""

from copy import deepcopy
import json
import math
import unittest

from pdse.analysis.posture import analyze_posture
from pdse.analysis.posture_metrics import BilateralLine
from pdse.pipeline.keypoints_to_skeleton import prepare_skeleton
from pdse.types.skeleton import LEGACY_SCHEMA
from pdse.utils.constants import error
from pdse.utils.constants.analysis_configs import SHOULDERS
from pdse.utils.geometry.floor_reference import matching_floor
from pdse.utils.processing.skel_surface_losses import floor_plane
from pdse.utils.storage.skeleton import read_skeleton_result, write_skeleton_result
from test_back_analysis import FLOOR
from test_skeleton import sample_files, sample_fit


class PostureTests(unittest.TestCase):
    def setUp(self):
        source, output, _ = sample_files(self)
        _, _, provenance = prepare_skeleton(source)
        provenance["floor_calibration"] = deepcopy(FLOOR)
        self.manifest = write_skeleton_result(output, sample_fit(), provenance)
        self.result = read_skeleton_result(output)
        self.skeleton = self.result["skeleton"]
        self.points = self.skeleton["joint_positions_mm"]
        self.names = self.skeleton["joint_names"]
        self.names[self.names.index("joint_0")] = "head"

    def point(self, name, xyz):
        self.points[self.names.index(name)] = xyz

    def metrics(self):
        report = analyze_posture(self.result)
        json.dumps(report, allow_nan=False)
        return report["metrics"]

    def test_bilateral_geometry_uses_fitted_centres_and_retains_provenance(self):
        self.point("humerus_l", [225, -530, 1900])
        self.result["optimization"]["warnings"] = ["pose_iteration_limit"]
        before = deepcopy(self.result)
        report = analyze_posture(self.result)
        self.assertEqual(self.result, before)
        self.assertEqual(report["source"]["frame_id"], 91)
        self.assertEqual(report["source"]["body_id"], 7)
        self.assertEqual(report["floor_calibration_id"], "reference")
        self.assertEqual(report["fit_warnings"], ["pose_iteration_limit"])
        shoulders = report["metrics"]["shoulders"]["values"]
        self.assertEqual(shoulders["left_minus_right_mm"], 10)
        self.assertAlmostEqual(shoulders["tilt_deg"], math.degrees(math.atan2(10, 440)))
        hips = report["metrics"]["hips"]["values"]
        self.assertEqual(hips["left_minus_right_mm"], -20)
        self.assertAlmostEqual(hips["tilt_deg"], math.degrees(math.atan2(-20, 200)))

    def test_camera_pitch_and_body_heading_do_not_change_signed_measurements(self):
        # Subject faces the camera. Anatomical left is +X, forward is -Z.
        self.point("humerus_l", [275, -480, 1900])
        self.point("humerus_r", [-165, -520, 1900])
        before = self.metrics()
        trunk = before["trunk"]["values"]
        self.assertAlmostEqual(trunk["left_lean_deg"], math.degrees(math.atan2(50, 500)))
        self.assertAlmostEqual(trunk["forward_lean_deg"], math.degrees(math.atan2(100, 500)))

        def rotate(point):
            x, y, z = point
            return [-x, 0.8 * y + 0.6 * z, 0.6 * y - 0.8 * z]

        self.points[:] = [rotate(p) for p in self.points]
        plane = self.result["floor_calibration"]["result"]["plane"]
        plane["n"], plane["p"] = rotate(plane["n"]), rotate(plane["p"])
        self.names.reverse()
        self.points.reverse()
        after = self.metrics()
        for key in ("shoulders", "hips", "trunk"):
            for field, expected in before[key]["values"].items():
                self.assertAlmostEqual(after[key]["values"][field], expected)

    def add_head_constraint(self):
        self.point("head", [5, -650, 1875])
        self.result["mapping"]["active"].append(
            {"source_name": "HEAD", "target_name": "head", "validity": True, "confidence": 2, "weight": 1.25})
        self.result["quality"]["joint_residuals"].append({
            "source_name": "HEAD", "target_name": "head",
            "head_alignment": {"landmarks": ["NOSE", "EAR_LEFT", "EAR_RIGHT"],
                               "target_mm": [5, -650, 1875], "offset_mm": [0, 10, 0], "raw_error_after_mm": 10},
        })

    def test_head_needs_a_constrained_and_aligned_centre(self):
        self.assertEqual(self.metrics()["head"]["reason"], error.UNCONSTRAINED_JOINT)
        self.add_head_constraint()
        head = self.metrics()["head"]
        self.assertEqual(head["values"], {"forward_offset_mm": 25})
        self.assertIsNone(head["reason"])
        del self.result["quality"]["joint_residuals"][-1]["head_alignment"]
        self.assertEqual(self.metrics()["head"]["reason"], error.MISSING_HEAD_ALIGNMENT)

    def test_missing_or_invalid_floor_never_uses_camera_vertical(self):
        self.add_head_constraint()
        floor = self.result.pop("floor_calibration")
        for row in self.metrics().values():
            self.assertEqual(row["reason"], error.MISSING_FLOOR)
            self.assertIsNone(row["values"])
        self.result["floor_calibration"] = floor
        for field, value in (("n", [0, 0, 0]), ("n", [0, 1, 0]), ("d", math.nan), ("p_unit", "m")):
            with self.subTest(field=field, value=value):
                self.result["floor_calibration"] = deepcopy(floor)
                self.result["floor_calibration"]["result"]["plane"][field] = value
                self.assertTrue(all(m["reason"] == error.INVALID_FLOOR for m in self.metrics().values()))
        self.result["floor_calibration"] = floor
        floor["result"]["status"] = "rejected"
        self.assertEqual(self.metrics()["trunk"]["reason"], error.INVALID_FLOOR)

    def test_surface_and_posture_share_the_normalized_embedded_floor(self):
        floor = self.result["floor_calibration"]
        plane = floor["result"]["plane"]
        plane.update(n=[0, -1.0005, 0], d=1500 * 1.0005)
        self.assertEqual(analyze_posture(self.result)["up_depth_camera"], [0, -1, 0])
        normal, offset = floor_plane(floor)
        self.assertEqual(normal, (0, 1, 0))
        self.assertAlmostEqual(offset, 1.5)
        for obj, key, value in ((floor, "id", ""), (floor["result"], "schema_version", "other"),
                                (plane, "normal_direction", "down"), (plane, "d", plane["d"] + 0.005)):
            with self.subTest(key=key):
                original = obj.get(key)
                obj[key] = value
                self.assertIsNone(floor_plane(floor))
                self.assertEqual(self.metrics()["trunk"]["reason"], error.INVALID_FLOOR)
                if original is None:
                    del obj[key]
                else:
                    obj[key] = original

    def test_dual_floor_belongs_to_the_master_and_linked_extrinsics(self):
        floor = self.result["floor_calibration"]
        floor["id"] = "f" * 32
        rig = {"reference_camera": "a", "calibration_id": floor["id"], "session_id": "e" * 32,
               "media_kind": "photo"}
        self.result["input"].update(camera_mode="dual", rig=rig, pair_index=1)
        self.assertEqual(analyze_posture(self.result)["floor_calibration_id"], floor["id"])
        for change in ({"reference_camera": "b"}, {"calibration_id": "c" * 32}):
            self.result["input"]["rig"] = dict(rig, **change)
            self.assertEqual(self.metrics()["trunk"]["reason"], error.INVALID_FLOOR)

        # Raw keypoints additionally carry the extrinsics and A's separate lens identifier.
        calibration = {"id": floor["id"], "serial_a": "test-camera", "calibration_a": "a" * 64,
                       "level": {"status": "floor", "plane": deepcopy(floor["result"]["plane"])}}
        raw = {"camera_mode": "dual", "rig": rig, "calibration": {"id": "a" * 64},
               "rig_calibration": calibration}
        self.assertIs(matching_floor(floor, raw), floor)
        for change in ({"serial_a": "other"}, {"calibration_a": "b" * 64}, {"level": {"status": "gravity"}}):
            raw["rig_calibration"] = dict(calibration, **change)
            self.assertIsNone(matching_floor(floor, raw))

    def test_bad_shoulder_evidence_does_not_drop_hip_results(self):
        self.point("humerus_l", [math.nan, 0, 0])
        self.assertEqual(self.metrics()["shoulders"]["reason"], error.INVALID_JOINT)
        self.point("humerus_l", [-215, -510, 1900])
        self.assertEqual(self.metrics()["trunk"]["reason"], error.DEGENERATE_GEOMETRY)
        self.assertEqual(self.metrics()["shoulders"]["reason"], error.DEGENERATE_GEOMETRY)
        self.names[self.names.index("humerus_l")] = "other"
        metrics = self.metrics()
        self.assertEqual(metrics["shoulders"]["reason"], error.MISSING_JOINT)
        self.assertEqual(metrics["hips"]["status"], "available")

    def test_active_mapping_must_match_reliable_observations(self):
        row = next(r for r in self.result["mapping"]["active"] if r["target_name"] == "femur_l")
        for field, value in (("weight", 0), ("confidence", 1), ("confidence", 4),
                             ("source_name", "HIP_RIGHT"), ("validity", False)):
            with self.subTest(field=field, value=value):
                original, row[field] = row[field], value
                self.assertEqual(self.metrics()["hips"]["reason"], error.UNCONSTRAINED_JOINT)
                row[field] = original
        obs = self.result["observation"]
        obs["joint_validity"][obs["joint_names"].index("HIP_LEFT")] = False
        self.assertEqual(self.metrics()["hips"]["reason"], error.UNCONSTRAINED_JOINT)
        self.assertEqual(self.metrics()["shoulders"]["status"], "available")

    def test_strategy_selection_and_key_collisions(self):
        strategy = BilateralLine("custom_line", SHOULDERS)
        result = analyze_posture(self.manifest, strategies=[strategy])
        self.assertEqual(list(result["metrics"]), ["custom_line"])
        self.assertEqual(result["metrics"]["custom_line"]["values"], self.metrics()["shoulders"]["values"])
        for invalid in ([], [strategy, strategy]):
            with self.assertRaises(ValueError):
                analyze_posture(self.result, strategies=invalid)

    def test_custom_strategy_without_a_floor_can_still_measure(self):
        class ShoulderWidth:
            key = "width"
            joints = SHOULDERS

            def measure(self, frame):
                left, right = (frame.joints[name] for name in self.joints)
                return {"width_mm": math.dist(left, right)}

        self.result.pop("floor_calibration")
        strategies = (ShoulderWidth(), BilateralLine("tilt", SHOULDERS))
        rows = analyze_posture(self.result, strategies=strategies)["metrics"]
        self.assertEqual(rows["tilt"]["reason"], error.MISSING_FLOOR)
        self.assertAlmostEqual(rows["width"]["values"]["width_mm"], math.hypot(440, 40))

    def test_legacy_without_head_diagnostics_and_invalid_input_contracts(self):
        self.result["schema_version"] = LEGACY_SCHEMA
        self.result["optimization"] = {"termination_reason": "iteration_limit", "warnings": []}
        self.assertEqual(self.metrics()["trunk"]["status"], "available")
        for key, value in (("status", "failed"), ("schema_version", "pdse.keypoints.v1"),
                           ("coordinates", {**self.result["coordinates"], "floor_applied": True})):
            with self.assertRaisesRegex(ValueError, error.INVALID_SKELETON):
                analyze_posture({**self.result, key: value})
        self.names[-1] = self.names[0]
        with self.assertRaisesRegex(ValueError, error.INVALID_SKELETON):
            self.metrics()
