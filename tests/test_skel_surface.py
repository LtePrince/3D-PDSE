"""Local registration contracts without SKEL weights, GPU or camera hardware."""

import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pdse.inputs.human_point_cloud import CloudView
from pdse.pipeline.skel_surface_optimization import refine_surface
from pdse.pipeline.skeleton_fitting import fit_skeleton
from pdse.types.skeleton import JointConstraint, SkeletonFitError
from pdse.utils.constants import fitting_configs as cfg
from pdse.utils.geometry.correspondence import Correspondences
from pdse.utils.processing.skel_surface_losses import SurfaceLoss
from pdse.utils.storage.skeleton import read_skeleton_result
from test_skeleton import sample_files, sample_fit


class StrategyTests(unittest.TestCase):
    def test_only_local_strategy_needs_original_depth_and_masks(self):
        source, output, config = sample_files(self)
        with patch("pdse.pipeline.keypoints_to_skeleton.fit_observation", return_value=sample_fit()) as solve:
            with self.assertRaises(SkeletonFitError) as raised:
                fit_skeleton(source, output, config, fit_strategy="local_point_cloud")
            self.assertEqual(raised.exception.code, "invalid_point_cloud")
            solve.assert_not_called()
            self.assertFalse(output.exists())
            result = fit_skeleton(source, output, config)
            self.assertNotIn("surface", result["quality"])
            self.assertNotIn("refine", solve.call_args.kwargs)

    def test_one_publication_preserves_shape_and_validates_contributing_cameras(self):
        source, output, config = sample_files(self)
        fit = sample_fit()
        errors = dict(before_rmse_mm=23.0, after_rmse_mm=18.0)
        fit.quality["surface"] = dict(**errors, views=["a"], accepted=True, correspondence_count=50,
                                      keypoint_rmse_mm=5.0, regions=[dict(**errors, name="Trunk", count=50)])
        with patch("pdse.inputs.human_point_cloud.load_human_clouds", return_value={"a": object()}) as load, \
                patch("pdse.pipeline.keypoints_to_skeleton.fit_observation", return_value=fit) as solve:
            fit_skeleton(source, output, config, fit_strategy="local_point_cloud", resource_root=source.parent)
            self.assertEqual(load.call_args.kwargs["root"], source.parent)
            self.assertIs(solve.call_args.kwargs["refine"].func, refine_surface)
            solve.assert_called_once()
            data = read_skeleton_result(output)
            self.assertTrue(data["parameters"]["betas_fixed"])
            self.assertEqual(data["fit_strategy"], "local_point_cloud")
            self.assertEqual(data["quality"]["surface"], fit.quality["surface"])
            fit.quality["surface"]["views"].append("b")
            invalid = output.parent / "invalid"
            with self.assertRaises(SkeletonFitError):
                fit_skeleton(source, invalid, config, fit_strategy="local_point_cloud")
            self.assertFalse(invalid.exists())


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "numpy", "scipy")),
                     "Requires PyTorch, NumPy and SciPy")
class LocalRegistrationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch

        # Camera-facing 20 cm square. Only pose 17 can move this patch
        # independently of the observed joint at the origin.
        x, y = np.meshgrid(np.arange(-5, 6) * 0.02, np.arange(-5, 6) * 0.02)
        vertices = torch.tensor(np.stack([x, y, -np.ones_like(x)], axis=-1).reshape(-1, 3), dtype=torch.float32)
        faces = [triangle for i in range(110) if i % 11 != 10
                 for triangle in ((i, i + 1, i + 11), (i + 1, i + 12, i + 11))]
        self.betas = torch.linspace(-1, 1, 10)
        self.pose, self.trans = torch.zeros(46), torch.zeros(3)
        self.calls = []

        def forward(pose, betas, trans):
            self.assertFalse(betas.requires_grad)
            self.calls.append(betas.tolist())
            skin = vertices + trans + pose[17] * pose.new_tensor([0, 0, 0.1])
            return SimpleNamespace(skin_verts=skin[None], joints=trans.reshape(1, 1, 3))

        self.model = SimpleNamespace(forward=forward, skin_faces=torch.tensor(faces), joint_names=("pelvis",),
                                     skin_regions=lambda: np.zeros(len(vertices), dtype=int))
        self.optimization = {"stages": [], "warnings": [],
                             "frozen_reasons": {str(i): "missing" for i in range(3, 46)}}
        x, y = np.meshgrid(np.arange(-120, 121, 4), np.arange(-120, 121, 4))
        points = np.stack((x, y, np.full_like(x, 990)), axis=-1).astype(np.float32)
        self.cloud = CloudView(points, np.zeros(3, dtype=np.float32), 1, 1, 1)

    def solve(self):
        return refine_surface(self.model, self.betas, self.pose, self.trans,
                              (JointConstraint("PELVIS", "pelvis", (0, 0, 0), 1.0),),
                              SimpleNamespace(rows=[]), self.optimization, clouds={"a": self.cloud},
                              floor=None, uncertain=())

    def test_only_supported_parameters_change_using_fixed_correspondence_score(self):
        initial = self.betas.tolist()
        pose, trans, stats = self.solve()
        self.assertTrue(stats["accepted"])
        self.assertAlmostEqual(stats["before_rmse_mm"], 10, delta=0.01)
        self.assertLess(stats["after_rmse_mm"], stats["before_rmse_mm"])
        self.assertEqual(stats["correspondence_count"], 121)
        self.assertGreater(len(self.calls), 2)
        self.assertTrue(all(shape == initial for shape in self.calls))
        self.assertGreater(pose[17].item(), 0)
        self.assertLessEqual(pose[17].item(), cfg.ROTATION_LIMIT_RAD)
        self.assertEqual(self.optimization["active_pose_indices"], [0, 1, 2, 17, 18, 19, 20, 21, 22])
        self.assertLessEqual(trans.norm().item() * 1000, cfg.MAX_JOINT_REGRESSION_MM)
        self.assertTrue(all(pose[i] == 0 for i in self.optimization["frozen_pose_indices"]))

    def test_joint_guard_shortens_a_step_before_giving_up(self):
        with patch.object(cfg, "MAX_JOINT_REGRESSION_MM", 0.6):
            _, trans, stats = self.solve()
        self.assertTrue(stats["accepted"])
        self.assertGreater(trans.norm().item(), 0)
        self.assertLessEqual(trans.norm().item() * 1000, 0.6)
        self.assertLess(self.optimization["stages"][0]["step_fraction"], 1)

    def test_joint_guard_reverts_when_no_step_is_safe(self):
        with patch.object(cfg, "MAX_JOINT_REGRESSION_MM", 0):
            pose, trans, stats = self.solve()
        self.assertIs(pose, self.pose)
        self.assertIs(trans, self.trans)
        self.assertFalse(stats["accepted"])
        self.assertEqual(stats["after_rmse_mm"], stats["before_rmse_mm"])
        self.assertIn("keypoint_fit_retained", self.optimization["warnings"])
        self.assertIn("17", self.optimization["frozen_reasons"])
        self.assertTrue(all(s["step_fraction"] == 0 for s in self.optimization["stages"]))

    def test_no_overlap_is_an_explicit_error(self):
        self.cloud.xyz_mm[:, :, 2] = 800
        with self.assertRaises(SkeletonFitError) as raised:
            self.solve()
        self.assertEqual(raised.exception.code, "insufficient_surface")

    def test_floor_contact_requires_measured_support_but_both_feet_resist_penetration(self):
        import numpy as np

        right, left = [i for i, row in enumerate(cfg.REGIONS) if row[0].endswith(" foot")]
        n = cfg.MIN_CONTACT_POINTS
        labels = np.array([right] * n + [left])
        xyz = np.tile([0, -0.99, -1], (n, 1))
        match = Correspondences(np.arange(n), xyz, np.tile([0, 0, 1], (n, 1)), labels[:n], np.full(n, "a"))
        plane = ((0, 1, 0), 1.0)
        contact = SurfaceLoss(match, labels, plane, self.pose, ())
        skin = self.pose.new_tensor([[0, -0.95, -1]] * (n + 1))
        self.assertGreater(contact(skin).item(), 0)
        xyz[0, 1] = -0.8
        floating = SurfaceLoss(match, labels, plane, self.pose, ())
        self.assertEqual(floating(skin).item(), 0)
        skin[-1, 1] = -1.01
        self.assertGreater(floating(skin).item(), 0)
