"""Single-frame skeleton contracts without a camera, model weights or PyTorch."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pdse.cli.main import main as cli_main
from pdse.inference.keypoints.rgbd.k4abt import BONE_LIST, JOINT_NAMES
from pdse.inference.skeleton.skel import SKELModel
from pdse.pipeline.keypoints_to_skeleton import _residuals, prepare_skeleton, select_observation
from pdse.pipeline.skeleton_fitting import fit_skeleton
from pdse.runtime.skeleton import main
from pdse.types.config import SKELConfig
from pdse.types.skeleton import SkeletonFit, SkeletonFitError, TriangleMesh
from pdse.utils.geometry.transforms import (
    CAMERA_TO_SOLVER, bone_orientation_to_camera, camera_mm_to_skel_m, cross, dot, skel_m_to_camera_mm,
)
from pdse.utils.processing.k4abt_skel import build_constraints, validate_constraints
from pdse.utils.processing.skel_pose_parameters import active_pose_indices
from pdse.utils.storage.skeleton import read_keypoints, read_skeleton_result, write_obj, write_skeleton_result


def photo():
    positions = {"PELVIS": [0, 0, 2000]}
    for side, sign in (("LEFT", 1), ("RIGHT", -1)):
        positions.update({
            "HIP_" + side: [100 * sign, 10 * sign, 2000],
            "KNEE_" + side: [110 * sign, 430, 1980],
            "ANKLE_" + side: [115 * sign, 850, 1990],
            "SHOULDER_" + side: [220 * sign, -500 + 20 * sign, 1900],
            "ELBOW_" + side: [300 * sign, -200, 1920],
            "WRIST_" + side: [350 * sign, 50, 1880],
        })
    body = {
        "body_id": 7, "joint_positions": [positions.get(name, [0, -100, 2000]) for name in JOINT_NAMES],
        "joint_confidences": [2] * 32, "joint_validity": [True] * 32,
        "joint_orientations": [[1, 0, 0, 0] for _ in JOINT_NAMES],
    }
    return {
        "schema_version": "pdse.keypoints.v1", "skeleton_definition": "k4abt-32-v1.1",
        "source_file": "photo", "input_type": "rgbd_photo",
        "coordinates": {"frame": "depth_camera", "unit": "mm", "x": "right", "y": "down",
                        "z": "forward", "scale": "metric", "orientation_order": "wxyz"},
        "joint_names": list(JOINT_NAMES), "bone_list": [list(edge) for edge in BONE_LIST],
        "frames": [{"frame_id": 91, "timestamp_usec": 123456, "status": "detected",
                    "num_bodies": 1, "bodies": [body]}],
    }


def sample_files(test):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    root = Path(directory.name)
    source = root / "input keypoints.json"
    source.write_text(json.dumps(photo()) + "\n")
    return source, root / "new result", SKELConfig(root / "weights", "female", "3.0.2")


def sample_fit():
    triangle = TriangleMesh(((0, 0, 2000), (20, 0, 2000), (0, 20, 2000)), ((0, 1, 2),))
    observation = select_observation(photo())
    constraints, _ = build_constraints(observation)
    joint_names = ("pelvis", *(c.target_name for c in constraints), *(f"joint_{i}" for i in range(11)))
    positions = [(0, 0, 2000)] * 24
    for i, constraint in enumerate(constraints, 1):
        x, y, z = observation.positions_mm[observation.joint_names.index(constraint.source_name)]
        positions[i] = (x + 5, y, z)
    return SkeletonFit(
        model={"name": "SKEL", "gender": "female", "version": "1.1.1", "device": "cuda", "weights_sha256": "a" * 64},
        betas=(0.0,) * 10, poses=(0.0,) * 46, trans_m=(0.0, 0.0, -2.0),
        joint_names=joint_names, parents=(-1,) + (0,) * 23,
        joint_positions_mm=tuple(positions), joint_orientations=(CAMERA_TO_SOLVER,) * 24,
        skeleton_mesh=triangle, skin_mesh=triangle,
        quality={**_residuals(joint_names, observation, constraints, positions, positions), "angular_residuals": []},
        shape={"source": "template", "reason": "insufficient_segments", "segments": [],
               "iterations": 0, "initial_loss": 0, "final_loss": 0},
        optimization={"termination_reason": "iteration_limit", "warnings": [],
                      "pose_names": [f"pose_{i}" for i in range(46)], "initial_poses": [0.0] * 46,
                      "active_pose_indices": (0, 1, 2), "frozen_pose_indices": tuple(range(3, 46)),
                      "frozen_reasons": {str(i): "missing_observation" for i in range(3, 46)},
                      "stages": [{"name": "root", "iterations": 2, "initial_loss": 1, "final_loss": 0.5,
                                  "termination_reason": "iteration_limit"}]},
    )


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.data = photo()
        self.frame = self.data["frames"][0]
        self.body = self.frame["bodies"][0]

    def assert_rejected(self, code, **selection):
        with self.assertRaises(SkeletonFitError) as error:
            select_observation(self.data, **selection)
        self.assertEqual(error.exception.code, code)

    def test_photo_preserves_capture_id_time_and_optional_orientation(self):
        obs = select_observation(self.data)
        self.assertEqual((obs.frame_id, obs.timestamp_usec, obs.body_id), (91, 123456, 7))
        self.assertEqual(obs.orientations_wxyz[0], (1, 0, 0, 0))
        del self.body["joint_orientations"]
        self.assertIsNone(select_observation(self.data).orientations_wxyz)
        self.assert_rejected("frame_not_found", frame_id=0)
        self.assert_rejected("body_not_found", body_id=0)

    def test_recording_requires_real_id_and_rejects_duplicates(self):
        self.data["input_type"] = "rgbd_recording"
        self.assert_rejected("frame_selection_required")
        second = dict(self.frame, frame_id=107, timestamp_usec=654321)
        self.data["frames"].append(second)
        self.assertEqual(select_observation(self.data, frame_id=107).timestamp_usec, 654321)
        self.assert_rejected("frame_not_found", frame_id=1)
        second["frame_id"] = 91
        self.assert_rejected("invalid_input", frame_id=91)

    def test_multiple_people_require_explicit_selection_before_joint_checks(self):
        self.frame.update(status="partial", num_bodies=2)
        second = dict(self.body, body_id=10)
        self.frame["bodies"].append(second)
        del self.body["joint_validity"]
        self.assert_rejected("body_selection_required")
        self.assert_rejected("missing_joint_quality", body_id=7)
        self.assertEqual(select_observation(self.data, body_id=10).body_id, 10)
        second["body_id"] = 7
        self.assert_rejected("invalid_input", body_id=7)

    def test_unobserved_frames_report_the_original_cause(self):
        for status in ("missing_depth", "no_body"):
            self.frame.update(status=status, num_bodies=0, bodies=[])
            self.assert_rejected(status)

    def test_incomplete_quality_is_not_inferred_from_positions(self):
        for key in ("joint_validity", "joint_confidences"):
            values = self.body.pop(key)
            self.assert_rejected("missing_joint_quality")
            self.body[key] = values

    def test_invalid_header_and_body_fields(self):
        for record, key, invalid in (
            (self.data, "schema_version", "other"), (self.data, "joint_names", ["PELVIS"] * 32),
            (self.data["coordinates"], "unit", "m"), (self.data["coordinates"], "y", "up"),
            (self.data["coordinates"], "orientation_order", "xyzw"),
            (self.frame, "num_bodies", 0), (self.frame, "timestamp_usec", -1),
            (self.body, "body_id", True), (self.body, "joint_validity", [1] * 32),
            (self.body, "joint_confidences", [4] * 32), (self.body, "joint_positions", [[0, 0, 0]] * 31),
            (self.body, "joint_positions", [[0, None, 1]] * 32),
            (self.body, "joint_positions", [[0, math.inf, 1]] * 32),
            (self.body, "joint_orientations", [[0, 0, 1]] * 32),
        ):
            with self.subTest(field=key):
                original, record[key] = record[key], invalid
                self.assert_rejected("invalid_input")
                record[key] = original


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.data = photo()
        self.body = self.data["frames"][0]["bodies"][0]

    def test_reordered_arrays_preserve_sides_positions_and_weights(self):
        expected, _ = build_constraints(select_observation(self.data))
        self.data["joint_names"].reverse()
        for key in ("joint_positions", "joint_validity", "joint_confidences", "joint_orientations"):
            self.body[key].reverse()
        constraints, mapping = build_constraints(select_observation(self.data))
        self.assertEqual(constraints, expected)
        self.assertEqual((len(mapping["active"]), len(mapping["excluded"])), (12, 20))
        by_name = {c.source_name: (c.target_name, c.weight) for c in constraints}
        for side, suffix in (("LEFT", "l"), ("RIGHT", "r")):
            for joint, bone, weight in (("HIP", "femur", 1), ("KNEE", "tibia", 1), ("ANKLE", "talus", 0.8),
                                        ("SHOULDER", "humerus", 0.8), ("ELBOW", "ulna", 1), ("WRIST", "hand", 0.8)):
                self.assertEqual(by_name[joint + "_" + side], (bone + "_" + suffix, weight))
        self.assertNotIn("PELVIS", by_name)

    def test_full_observation_activates_only_supported_pose_parameters(self):
        constraints, _ = build_constraints(select_observation(self.data))
        self.assertEqual(active_pose_indices(constraints),
                         (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 17, 18, 22, 26, 27, 29, 30, 31, 32, 36, 37, 39, 40, 41, 42))

    def test_partial_body_masks_unreliable_and_unsupported_distal_joints(self):
        self.data["frames"][0]["status"] = "partial"
        self.body["joint_confidences"][JOINT_NAMES.index("KNEE_LEFT")] = 1
        self.body["joint_validity"][JOINT_NAMES.index("WRIST_RIGHT")] = False
        self.body["joint_confidences"][JOINT_NAMES.index("ANKLE_RIGHT")] = 0
        constraints, mapping = build_constraints(select_observation(self.data))
        reasons = {row["source_name"]: row["reason"] for row in mapping["excluded"]}
        self.assertEqual(reasons["KNEE_LEFT"], "low_confidence")
        self.assertEqual(reasons["ANKLE_LEFT"], "missing_proximal")
        self.assertEqual(reasons["WRIST_RIGHT"], "invalid_joint")
        self.assertEqual(reasons["ANKLE_RIGHT"], "no_confidence")
        self.assertEqual(len(constraints), 8)
        validate_constraints(constraints)
        active = active_pose_indices(constraints)
        self.assertEqual(active, (0, 1, 2, 3, 4, 17, 18, 22, 26, 27, 29, 31, 36, 37, 39, 40, 41, 42))
        with self.assertRaises(SkeletonFitError) as error:
            validate_constraints(tuple(c for c in constraints if c.source_name != "WRIST_LEFT"))
        self.assertEqual(error.exception.code, "insufficient_constraints")
        self.assertEqual(error.exception.details["active_count"], 7)

    def test_coverage_checks_even_with_eight_or_more_constraints(self):
        for missing in (("HIP_LEFT",), ("SHOULDER_RIGHT",), ("KNEE_LEFT", "KNEE_RIGHT"),
                        ("ELBOW_LEFT", "ELBOW_RIGHT")):
            with self.subTest(missing=missing):
                self.body["joint_validity"] = [name not in missing for name in JOINT_NAMES]
                constraints, _ = build_constraints(select_observation(self.data))
                self.assertGreaterEqual(len(constraints), 8)
                with self.assertRaises(SkeletonFitError) as error:
                    validate_constraints(constraints)
                self.assertTrue(error.exception.details["missing"])

    def test_rejects_left_right_conflict_and_degenerate_shoulders(self):
        positions = self.body["joint_positions"]
        left, right = JOINT_NAMES.index("SHOULDER_LEFT"), JOINT_NAMES.index("SHOULDER_RIGHT")
        positions[left], positions[right] = positions[right], positions[left]
        with self.assertRaisesRegex(SkeletonFitError, "disagree"):
            validate_constraints(build_constraints(select_observation(self.data))[0])
        positions[left] = positions[right]
        with self.assertRaisesRegex(SkeletonFitError, "Degenerate"):
            validate_constraints(build_constraints(select_observation(self.data))[0])


class CoordinateTests(unittest.TestCase):
    def test_point_conversion_preserves_handedness_scale_and_origin(self):
        x, y, z = CAMERA_TO_SOLVER
        self.assertEqual(dot(cross(x, y), z), 1)
        self.assertEqual(camera_mm_to_skel_m((100, 200, 1800)), (0.1, -0.2, -1.8))
        for point in ((0, 0, 0), (-175.025, 620.5, 2150.1)):
            self.assertLess(math.dist(point, skel_m_to_camera_mm(camera_mm_to_skel_m(point))), 1e-9)

    def test_orientation_changes_world_basis_only(self):
        rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
        self.assertEqual(bone_orientation_to_camera(rotation), ((0, -1, 0), (-1, 0, 0), (0, 0, -1)))

    def test_floor_reference_is_retained_without_rotating_or_leveling_observations(self):
        source, _, _ = sample_files(self)
        data = photo()
        data["floor_calibration"] = {"id": "floor", "result": {"plane": {"n": [0, -0.8, -0.6]}}}
        source.write_text(json.dumps(data))
        _, constraints, provenance = prepare_skeleton(source)
        self.assertEqual(provenance["floor_calibration"], data["floor_calibration"])
        self.assertFalse(provenance["coordinates"]["floor_applied"])
        positions = {c.source_name: c.target_m for c in constraints}
        self.assertEqual(positions["SHOULDER_LEFT"], (0.22, 0.48, -1.9))
        self.assertEqual(positions["SHOULDER_RIGHT"], (-0.22, 0.52, -1.9))


class SkeletonPipelineTests(unittest.TestCase):
    def setUp(self):
        self.source, self.output, self.config = sample_files(self)
        self.original = self.source.read_bytes()

    def test_config_requires_known_template_and_version(self):
        with self.assertRaises(ValueError):
            replace(self.config, gender="neutral")
        with self.assertRaises(ValueError):
            replace(self.config, version="3")

    def test_missing_model_reports_expected_filename_without_writing(self):
        for version, filename in (("1.1.1", "skel_female.pkl"), ("3.0.2", "skel_female_v3.0.2.pkl")):
            with self.subTest(version=version), self.assertRaises(SkeletonFitError) as error:
                fit_skeleton(self.source, self.output, replace(self.config, version=version))
            self.assertEqual(error.exception.code, "model_unavailable")
            self.assertIn(filename, str(error.exception))
            self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), self.original)

    @patch("pdse.pipeline.keypoints_to_skeleton.fit_observation")
    def test_mock_fit_publishes_selected_input_and_two_meshes(self, fit):
        fit.return_value = sample_fit()
        fit_skeleton(self.source, self.output, self.config, frame_id=91, body_id=7)
        fit.assert_called_once()
        config, observation, constraints = fit.call_args.args
        self.assertEqual(config, self.config)
        self.assertEqual((observation.body_id, len(constraints)), (7, 12))
        self.assertEqual(self.source.read_bytes(), self.original)
        result = json.loads((self.output / "result.json").read_text())
        self.assertEqual(result["fit_strategy"], "keypoints")
        self.assertEqual(result["input"]["keypoints_sha256"], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(result["input"]["timestamp_usec"], 123456)
        self.assertEqual(result["schema_version"], "pdse.skeleton.v2")
        self.assertEqual(result["mapping"]["version"], "k4abt32-skel24.v3")
        self.assertEqual(result["shape"]["source"], "template")
        self.assertEqual(result["quality"]["shoulders"], {"width_error_mm": 0, "midpoint_error_mm": 5})
        self.assertEqual(result["parameters"]["betas"], [0] * 10)
        self.assertTrue(result["parameters"]["betas_fixed"])
        self.assertEqual(len(result["skeleton"]["joint_positions_mm"]), 24)
        original = json.loads(self.original)
        for key in ("joint_names", "bone_list", "coordinates"):
            self.assertEqual(result["observation"][key], original[key])
        for key, values in original["frames"][0]["bodies"][0].items():
            if key.startswith("joint_"):
                self.assertEqual(result["observation"][key], values)
        self.assertEqual(result["meshes"], {"skeleton": "skeleton.obj", "skin": "skin.obj"})
        for name in result["meshes"].values():
            self.assertTrue((self.output / name).is_file())

    @patch("pdse.pipeline.keypoints_to_skeleton.fit_observation", return_value=sample_fit())
    def test_dual_keypoints_use_the_primary_fused_body_and_keep_camera_a_provenance(self, fit):
        _, expected, _ = prepare_skeleton(self.source)
        for kind in ("photo", "video"):
            with self.subTest(kind=kind):
                data = photo()
                frame = data["frames"][0]
                fused = frame["bodies"][0]
                raw = dict(fused, joint_positions=[[0, 0, 0]] * 32, joint_confidences=[0] * 32)
                frame.update(pair_index=2, views={
                    "a": {"frame_id": 91, "timestamp_usec": 123456, "bodies": [raw]},
                    "b": {"frame_id": 110, "timestamp_usec": 123616, "bodies": [dict(raw, body_id=90)]},
                })
                data.update(camera_mode="dual", source_file="offline-session",
                            rig={"session_id": "1" * 32, "calibration_id": "2" * 32,
                                 "reference_camera": "a", "media_kind": kind},
                            processing={"stage": "rig_fusion", "fusion_strategy": "kinematic"})
                if kind == "video":
                    data["input_type"] = "rgbd_recording"
                    data["frames"].insert(0, dict(frame, frame_id=90, pair_index=1, bodies=[raw]))
                self.source.write_text(json.dumps(data))
                output = self.output.with_name(kind)
                fit_skeleton(self.source, output, self.config, frame_id=91, body_id=7, fit_strategy="keypoints")
                _, observation, constraints = fit.call_args.args
                self.assertEqual(constraints, expected)
                self.assertEqual(observation.pair_index, 2)
                saved = read_skeleton_result(output)
                self.assertEqual(saved["fit_strategy"], "keypoints")
                self.assertEqual(saved["input"]["rig"], data["rig"])
                self.assertEqual(saved["input"]["processing"], data["processing"])
                self.assertEqual(saved["input"]["pair_index"], 2)
                self.assertEqual(saved["input"]["frame_id"], 91)
                self.assertFalse(saved["coordinates"]["floor_applied"])
                for key in ("joint_positions", "joint_confidences", "joint_validity", "joint_orientations"):
                    self.assertEqual(saved["observation"][key], fused[key])

    def test_invalid_master_and_unavailable_strategies_stop_before_model_loading(self):
        with patch.object(SKELModel, "load_model") as load:
            for strategy in ("depth_point_cloud", "unknown"):
                with self.assertRaisesRegex(SkeletonFitError, "strategy"):
                    fit_skeleton(self.source, self.output, self.config, fit_strategy=strategy)
            data = photo()
            data.update(camera_mode="dual", rig={"session_id": "1" * 32, "calibration_id": "2" * 32,
                                                "reference_camera": "a", "media_kind": "photo"})
            for camera, pair, master in (("b", 1, 91), ("a", 0, 91), ("a", 1, 90)):
                data["rig"]["reference_camera"] = camera
                data["frames"][0].update(pair_index=pair, views={"a": {"frame_id": master, "timestamp_usec": 123456}})
                self.source.write_text(json.dumps(data))
                with self.assertRaisesRegex(SkeletonFitError, "camera A"):
                    fit_skeleton(self.source, self.output, self.config)
            load.assert_not_called()
        self.assertFalse(self.output.exists())

    @patch("pdse.pipeline.keypoints_to_skeleton.fit_observation")
    def test_failed_fit_does_not_publish_or_replace_an_existing_result(self, fit):
        fit.side_effect = SkeletonFitError("numerical_failure", "Non-finite loss")
        with self.assertRaises(SkeletonFitError) as error:
            fit_skeleton(self.source, self.output, self.config)
        self.assertEqual(error.exception.code, "numerical_failure")
        self.assertFalse(self.output.exists())
        with self.assertRaises(FileExistsError):
            fit_skeleton(self.source, self.source, self.config)
        self.assertEqual(self.source.read_bytes(), self.original)
        fit.assert_called_once()

    def test_error_metrics_use_the_same_mask_and_exclude_pelvis(self):
        observation, constraints, _ = prepare_skeleton(self.source)
        joint_names = ("pelvis",) + tuple(c.target_name for c in constraints)
        targets = [observation.positions_mm[observation.joint_names.index(c.source_name)] for c in constraints]
        before = [(0, 0, 1000)] + [(x + 3, y + 4, z) for x, y, z in targets]
        after = [(0, 0, 1900)] + targets
        quality = _residuals(joint_names, observation, constraints, before, after)
        self.assertEqual(quality["constraint_count"], 12)
        self.assertAlmostEqual(quality["before"]["weighted_rmse_mm"], 5.0)
        self.assertEqual(quality["after"]["rmse_mm"], 0)
        self.assertEqual(quality["pelvis_diagnostic"]["error_after_mm"], 100)
        self.assertEqual(quality["joint_residuals"][0]["residual_xyz_mm"], (0, 0, 0))
        masked = replace(observation, validity=(False,) + observation.validity[1:])
        self.assertNotIn("pelvis_diagnostic", _residuals(joint_names, masked, constraints, before, after))


class SkeletonStorageTests(unittest.TestCase):
    def setUp(self):
        self.source, self.output, _ = sample_files(self)
        _, _, self.provenance = prepare_skeleton(self.source)

    def test_malformed_input_and_nonfinite_metadata(self):
        for text in ("{", "[]", '{"field":NaN}', '{"field":1e400}'):
            self.source.write_text(text)
            with self.assertRaises(SkeletonFitError) as error:
                read_keypoints(self.source)
            self.assertEqual(error.exception.code, "invalid_input")

    def test_obj_uses_camera_mm_and_one_based_faces_without_overwrite(self):
        path = self.source.with_suffix(".obj")
        mesh = sample_fit().skin_mesh
        write_obj(path, mesh)
        lines = path.read_text().splitlines()
        self.assertIn("depth_camera mm", lines[0])
        self.assertEqual(lines[1:], ["v 0 0 2000", "v 20 0 2000", "v 0 20 2000", "f 1 2 3"])
        with self.assertRaises(FileExistsError):
            write_obj(path, mesh)
        self.assertEqual(path.read_text().splitlines(), lines)

    def test_invalid_shape_and_partial_writes_leave_no_result(self):
        fit = sample_fit()
        invalid_face = replace(fit.skin_mesh, faces=((0, 1, 3),))
        invalid_vertex = replace(fit.skin_mesh, vertices_mm=((math.nan, 0, 0),))
        for invalid in (replace(fit, betas=(1.0,) + (0.0,) * 9), replace(fit, poses=(0,) * 45),
                        replace(fit, shape={**fit.shape, "reason": None}),
                        replace(fit, skin_mesh=invalid_face), replace(fit, skin_mesh=invalid_vertex),
                        replace(fit, quality={"rmse_mm": math.inf})):
            with self.assertRaises(ValueError):
                write_skeleton_result(self.output, invalid, self.provenance)
            self.assertFalse(self.output.exists())

    def test_legacy_read_accepts_only_fixed_zero_betas_without_v2_fields(self):
        write_skeleton_result(self.output, sample_fit(), self.provenance)
        path = self.output / "result.json"
        data = json.loads(path.read_text())
        data["schema_version"] = "pdse.skeleton.v1"
        data["mapping"]["version"] = "k4abt32-skel24.v1"
        del data["shape"], data["quality"]["shoulders"], data["quality"]["angular_residuals"]
        data["optimization"] = {"termination_reason": "iteration_limit", "warnings": []}
        path.write_text(json.dumps(data))
        self.assertEqual(read_skeleton_result(self.output), data)
        for key, value in (("betas_fixed", False), ("betas", [0.01] + [0] * 9), ("betas", [0] * 9)):
            with self.subTest(key=key):
                original, data["parameters"][key] = data["parameters"][key], value
                path.write_text(json.dumps(data))
                with self.assertRaises(SkeletonFitError):
                    read_skeleton_result(self.output)
                data["parameters"][key] = original

    def test_v2_preserves_estimated_shape_and_checks_every_diagnostic_group(self):
        fit = sample_fit()
        angle = {"name": "head", "kind": "orientation", "weight": 0.25,
                 "error_before_deg": 32, "error_after_deg": 4}
        segment = {"name": "thigh_l", "observed_mm": 410, "template_mm": 400, "estimated_mm": 409, "weight": 1}
        fit = replace(fit, betas=(-2, 2) + (0,) * 8,
                      shape={"source": "estimated", "reason": None, "segments": [segment],
                             "iterations": 5, "initial_loss": 6.2, "final_loss": 4.1},
                      quality={**fit.quality, "angular_residuals": [angle],
                               "shoulders": {"width_error_mm": -3, "midpoint_error_mm": 5}})
        write_skeleton_result(self.output, fit, self.provenance)
        data = read_skeleton_result(self.output)
        self.assertEqual(data["shape"], fit.shape)
        self.assertEqual(data["parameters"]["betas"], list(fit.betas))
        self.assertTrue(data["parameters"]["betas_fixed"])
        self.assertEqual(data["quality"]["angular_residuals"], [angle])
        self.assertEqual(data["quality"]["shoulders"]["width_error_mm"], -3)

        opt, quality, shape = data["optimization"], data["quality"], data["shape"]
        for record, field, value in (
            (data, "schema_version", "pdse.skeleton.v3"), (data["mapping"], "version", "k4abt32-skel24.v1"),
            (data["parameters"], "betas_fixed", False), (data["parameters"], "betas", [2.01] + [0] * 9),
            (shape, "source", "other"), (shape, "reason", "unexpected"), (shape, "segments", []),
            (shape, "iterations", True), (shape, "final_loss", 7), (shape["segments"][0], "weight", 0),
            (shape["segments"][0], "observed_mm", -1), (quality["shoulders"], "midpoint_error_mm", -1),
            (quality["angular_residuals"][0], "error_before_deg", 181),
            (quality["angular_residuals"][0], "kind", "position"),
            (opt, "active_pose_indices", [0, 1, 3]), (opt, "initial_poses", [0] * 45),
            (opt, "frozen_reasons", {}), (opt, "pose_names", ["x"] * 46),
            (opt, "stages", []), (opt["stages"][0], "iterations", -1),
        ):
            with self.subTest(field=field):
                original, record[field] = record[field], value
                (self.output / "result.json").write_text(json.dumps(data))
                with self.assertRaises(SkeletonFitError):
                    read_skeleton_result(self.output)
                record[field] = original

    def test_mapping_versions_keep_distinct_shape_bounds(self):
        write_skeleton_result(self.output, sample_fit(), self.provenance)
        path = self.output / "result.json"
        data = json.loads(path.read_text())
        data["shape"].update(source="estimated", reason=None, segments=[
            {"name": "spine_to_head", "observed_mm": 600, "template_mm": 620, "estimated_mm": 605, "weight": 1},
        ])
        for version, beta, valid in (("v2", -2, True), ("v2", 2.1, False), ("v3", 3, True), ("v3", -3.01, False)):
            with self.subTest(mapping=version, beta=beta):
                data["mapping"]["version"] = "k4abt32-skel24." + version
                data["parameters"]["betas"][0] = beta
                path.write_text(json.dumps(data))
                if valid:
                    self.assertEqual(read_skeleton_result(self.output), data)
                else:
                    with self.assertRaises(SkeletonFitError):
                        read_skeleton_result(self.output)

    def test_existing_result_is_untouched(self):
        write_skeleton_result(self.output, sample_fit(), self.provenance)
        original = {p.name: p.read_bytes() for p in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            write_skeleton_result(self.output, sample_fit(), {"input": "changed"})
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir()}, original)


class SkeletonRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.source, self.output, self.config = sample_files(self)

    def test_invalid_constraints_stop_cli_before_model_load_or_output(self):
        data = photo()
        data["frames"][0]["bodies"][0]["joint_confidences"] = [0] * 32
        self.source.write_text(json.dumps(data))
        stderr = io.StringIO()
        with patch.object(SKELModel, "load_model") as load, redirect_stderr(stderr):
            code = cli_main(["skeleton", str(self.source), "--gender", "female", "--version", "1.1.1",
                             "--output", str(self.output)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(stderr.getvalue())["code"], "insufficient_constraints")
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    @patch("pdse.pipeline.keypoints_to_skeleton.fit_observation")
    def test_public_skeleton_command_fits_validated_observation(self, fit):
        fit.return_value = sample_fit()
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = cli_main(["skeleton", str(self.source), "--frame-id", "91", "--body-id", "7",
                             "--gender", "female", "--version", "1.1.1", "--fit-strategy", "keypoints",
                             "--output", str(self.output)])
        self.assertEqual(code, 0)
        _, observation, constraints = fit.call_args.args
        self.assertEqual((observation.frame_id, observation.body_id, len(constraints)), (91, 7, 12))
        info = json.loads(stdout.getvalue())
        self.assertEqual(info["fit_strategy"], "keypoints")
        self.assertEqual(info["status"], "completed")
        self.assertEqual(Path(info["result"]), self.output / "result.json")
        self.assertTrue((self.output / "result.json").is_file())

    @patch("pdse.runtime.skeleton.fit_skeleton")
    def test_versioned_default_directory_and_explicit_override(self, fit):
        fit.return_value = {"status": "completed", "quality": {}, "optimization": {}}
        arguments = ["skeleton", str(self.source), "--gender", "female", "--version", "1.1.1",
                     "--output", str(self.output)]
        default_dir = Path(__file__).resolve().parents[1] / "models" / "skel" / "v1.1.1"
        override = self.source.parent / "templates"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli_main(arguments), 0)
            self.assertEqual(fit.call_args.args[2], SKELConfig(default_dir, "female", "1.1.1"))
            self.assertEqual(cli_main(arguments + ["--model-dir", str(override)]), 0)
            self.assertEqual(fit.call_args.args[2].model_dir, override)

    def test_missing_model_is_a_structured_failure(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main([str(self.source), "--model-dir", str(self.config.model_dir), "--gender", "female",
                         "--version", "3.0.2", "--output", str(self.output)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(stderr.getvalue())["code"], "model_unavailable")
        self.assertFalse(self.output.exists())

    def test_incomplete_fit_is_a_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main([str(self.source)])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
