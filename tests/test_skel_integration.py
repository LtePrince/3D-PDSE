"""Opt-in checks for the CUDA container with user-provided SKEL weights."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pdse.inference.keypoints.rgbd.k4abt import BONE_LIST, JOINT_NAMES
from pdse.pipeline.skeleton_fitting import fit_skeleton
from pdse.types.config import SKELConfig
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.constants import fitting_configs
from pdse.utils.geometry.transforms import skel_m_to_camera_mm
from pdse.utils.processing.k4abt_skel import POSITION_PAIRS


@unittest.skipUnless(
    all(os.environ.get(key) for key in ("PDSE_TEST_SKEL_DIR", "PDSE_TEST_SKEL_GENDER", "PDSE_TEST_SKEL_VERSION")),
    "Set PDSE_TEST_SKEL_DIR, PDSE_TEST_SKEL_GENDER and PDSE_TEST_SKEL_VERSION in the CUDA container",
)
class SKELIntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.assertTrue(torch.cuda.is_available(), "SKEL integration requires CUDA")
        self.config = SKELConfig(
            model_dir=Path(os.environ["PDSE_TEST_SKEL_DIR"]),
            gender=os.environ["PDSE_TEST_SKEL_GENDER"],
            version=os.environ["PDSE_TEST_SKEL_VERSION"],
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _synthetic_keypoints(self, yaw):
        import torch
        from skel.kin_skel import skel_joints_name
        from skel.skel_model import SKEL

        model = SKEL(
            gender=self.config.gender, model_path=str(self.config.model_dir),
            version=self.config.loader_version,
        ).to("cuda")
        with torch.no_grad():
            pose = torch.zeros(1, 46, device="cuda")
            pose[0, 2] = yaw
            pose[0, 29], pose[0, 39] = math.pi / 2, -math.pi / 2
            pose[0, 32] = 0.12  # A small asymmetric elbow bend.
            betas = torch.zeros(1, 10, device="cuda")
            trans = torch.tensor([[0.12, 0.08, -2.3]], device="cuda")
            joints = model(pose, betas, trans, skelmesh=False).joints[0].tolist()
        points = dict(zip(skel_joints_name, map(skel_m_to_camera_mm, joints)))
        observed = {source: points[target] for source, target, _ in POSITION_PAIRS}
        observed["PELVIS"] = points["pelvis"]
        # The dense SDK arrays need finite coordinates even for explicitly invalid entries.
        body = {
            "body_id": 7,
            "joint_positions": [observed.get(name, points["pelvis"]) for name in JOINT_NAMES],
            "joint_confidences": [3 if name in observed else 0 for name in JOINT_NAMES],
            "joint_validity": [name in observed for name in JOINT_NAMES],
        }
        data = {
            "schema_version": "pdse.keypoints.v1", "skeleton_definition": "k4abt-32-v1.1",
            "source_file": "synthetic", "input_type": "rgbd_photo",
            "joint_names": JOINT_NAMES, "bone_list": BONE_LIST,
            "coordinates": {"frame": "depth_camera", "unit": "mm", "scale": "metric",
                            "x": "right", "y": "down", "z": "forward"},
            "frames": [{"frame_id": 12, "timestamp_usec": 34000, "status": "partial",
                        "num_bodies": 1, "bodies": [body]}],
        }
        source = self.root / "keypoints.json"
        source.write_text(json.dumps(data, allow_nan=False))
        return source

    def _fit_and_check(self, source, output, frame_id=None, body_id=None, strategy="keypoints"):
        from skel.kin_skel import skel_joints_name
        from skel.skel_model import SKEL

        original = source.read_bytes()
        forward = SKEL.forward
        meshes = {}
        fitted_shapes = set()

        def checked_forward(model, poses, betas, trans, *args, **kwargs):
            self.assertTrue(poses.is_cuda and betas.is_cuda and trans.is_cuda)
            self.assertFalse(betas.requires_grad)
            fitted_shapes.update(tuple(row) for row in betas.tolist())
            result = forward(model, poses, betas, trans, *args, **kwargs)
            if kwargs.get("skelmesh", True):
                for name, vertices, faces in (("skin", result.skin_verts, model.skin_f),
                                              ("skeleton", result.skel_verts, model.skel_f)):
                    meshes[name] = (len(vertices[0]), len(faces), skel_m_to_camera_mm(vertices[0, 0].tolist()))
            return result

        with patch.object(SKEL, "forward", checked_forward):
            fit_skeleton(source, output, self.config, frame_id=frame_id, body_id=body_id, fit_strategy=strategy)
        self.assertEqual(source.read_bytes(), original)
        result = json.loads((output / "result.json").read_text())
        self.assertEqual(result["schema_version"], "pdse.skeleton.v2")
        self.assertEqual(result["fit_strategy"], strategy)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["model"]["device"], "cuda")
        self.assertEqual(result["model"]["version"], self.config.version)
        self.assertEqual(result["model"]["gender"], self.config.gender)
        params = result["parameters"]
        self.assertEqual(fitted_shapes, {tuple(params["betas"])})
        self.assertTrue(params["betas_fixed"])
        self.assertEqual(len(params["betas"]), 10)
        limit = 3 if any(row["name"] == "spine_to_head" for row in result["shape"]["segments"]) else 2
        self.assertTrue(all(abs(value) <= limit for value in params["betas"]))
        self.assertIn(result["shape"]["source"], ("estimated", "template"))
        self.assertEqual(len(params["poses_rad"]), 46)
        self.assertEqual(len(params["trans_m"]), 3)
        optimization = result["optimization"]
        root, torso, limbs, pose, *surface_stages = optimization["stages"]
        self.assertEqual((torso["name"], limbs["name"]), ("torso", "limbs"))
        self.assertEqual(sorted(optimization["active_pose_indices"] + optimization["frozen_pose_indices"]),
                         list(range(46)))
        self.assertEqual(len(optimization["pose_names"]), 46)
        self.assertIn("angular_residuals", result["quality"])
        self.assertIn("shoulders", result["quality"])
        self.assertEqual((root["name"], root["constraint_count"], root["active_pose_indices"]), ("root", 4, [0, 1, 2]))
        self.assertEqual((pose["name"], pose["constraint_count"]), ("pose", result["quality"]["constraint_count"]))
        for index in optimization["frozen_pose_indices"]:
            self.assertEqual(params["poses_rad"][index], optimization["initial_poses"][index])
        skeleton = result["skeleton"]
        self.assertEqual(skeleton["joint_names"], list(skel_joints_name))
        for key in ("parents", "joint_positions_mm", "joint_orientations"):
            self.assertEqual(len(skeleton[key]), 24)
        quality = result["quality"]
        self.assertGreaterEqual(quality["constraint_count"], 8)
        for stage in ("before", "after"):
            for metric in ("mean_mm", "rmse_mm", "max_mm", "weighted_rmse_mm"):
                value = quality[stage][metric]
                self.assertTrue(math.isfinite(value) and value >= 0)
        if strategy == "local_point_cloud":
            self.assertTrue(surface_stages)
            self.assertTrue(all(s["name"] == "local_surface" for s in surface_stages))
            surface = quality["surface"]
            self.assertLessEqual(surface["after_rmse_mm"], surface["before_rmse_mm"])
            self.assertEqual(surface["accepted"], surface["after_rmse_mm"] < surface["before_rmse_mm"])
            self.assertLessEqual(quality["after"]["weighted_rmse_mm"],
                                 surface["keypoint_rmse_mm"] + fitting_configs.MAX_JOINT_REGRESSION_MM + 0.001)
        else:
            self.assertFalse(surface_stages)
            self.assertNotIn("surface", quality)
            self.assertLessEqual(quality["after"]["weighted_rmse_mm"], quality["before"]["weighted_rmse_mm"] + 1e-4)
        for name in ("skeleton", "skin"):
            self.assertEqual(result["meshes"][name], name + ".obj")
            vertex_count, face_count, first = meshes[name]
            vertices = faces = 0
            with (output / result["meshes"][name]).open() as stream:
                for line in stream:
                    if line.startswith("v "):
                        if vertices == 0:
                            self.assertLess(math.dist(first, map(float, line.split()[1:])), 0.01)
                        vertices += 1
                    elif line.startswith("f "):
                        faces += 1
            self.assertEqual((vertices, faces), (vertex_count, face_count))

        data = json.loads(original)
        frame = next(f for f in data["frames"] if frame_id is None or f["frame_id"] == frame_id)
        body = next(b for b in frame["bodies"] if body_id is None or b["body_id"] == body_id)
        self.assertEqual(result["input"]["frame_id"], frame["frame_id"])
        self.assertEqual(result["input"]["timestamp_usec"], frame["timestamp_usec"])
        self.assertEqual(result["input"]["body_id"], body["body_id"])
        measured = dict(zip(data["joint_names"], body["joint_positions"]))
        fitted = dict(zip(skeleton["joint_names"], skeleton["joint_positions_mm"]))
        for joint, bone in (("HIP", "femur"), ("SHOULDER", "humerus")):
            left, right = measured[joint + "_LEFT"], measured[joint + "_RIGHT"]
            a, b = fitted[bone + "_l"], fitted[bone + "_r"]
            self.assertGreater(sum((left[i] - right[i]) * (a[i] - b[i]) for i in range(3)), 0)
        return measured, fitted, quality

    def test_recovers_observable_joints_from_both_directions(self):
        for name, yaw in (("front", 0.1), ("back", 0.1 - math.pi)):
            with self.subTest(direction=name):
                source = self._synthetic_keypoints(yaw)
                measured, fitted, quality = self._fit_and_check(source, self.root / name)
                errors = [math.dist(measured[src], fitted[dst]) for src, dst, _ in POSITION_PAIRS]
                rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
                self.assertEqual(quality["constraint_count"], len(errors))
                self.assertAlmostEqual(quality["after"]["rmse_mm"], rmse, delta=0.01)
                self.assertLessEqual(rmse, 5.0)

    def test_nonfinite_model_output_is_rejected_without_publication(self):
        from skel.skel_model import SKEL

        source = self._synthetic_keypoints(0.0)
        original = source.read_bytes()
        output = self.root / "failed"
        forward = SKEL.forward

        def nonfinite_forward(*args, **kwargs):
            result = forward(*args, **kwargs)
            result.joints = result.joints * float("nan")
            return result

        with patch.object(SKEL, "forward", nonfinite_forward), self.assertRaises(SkeletonFitError) as error:
            fit_skeleton(source, output, self.config)
        self.assertEqual(error.exception.code, "numerical_failure")
        self.assertFalse(output.exists())
        self.assertEqual(source.read_bytes(), original)

    @unittest.skipUnless(os.environ.get("PDSE_TEST_SKEL_INPUT"), "Set PDSE_TEST_SKEL_INPUT to a PDSE result")
    def test_femto_bolt_keypoints(self):
        frame_id = os.environ.get("PDSE_TEST_SKEL_FRAME_ID")
        body_id = os.environ.get("PDSE_TEST_SKEL_BODY_ID")
        self._fit_and_check(
            Path(os.environ["PDSE_TEST_SKEL_INPUT"]), self.root / "fitted",
            frame_id=int(frame_id) if frame_id else None, body_id=int(body_id) if body_id else None,
            strategy=os.environ.get("PDSE_TEST_SKEL_STRATEGY", "keypoints"),
        )


if __name__ == "__main__":
    unittest.main()
