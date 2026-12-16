"""CPU tests for single-frame shape estimation without model weights or a camera."""

from dataclasses import replace
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

from pdse.pipeline.skel_shape_optimization import estimate_shape
from pdse.types.skeleton import JointConstraint
from pdse.utils.processing.k4abt_skel import POSITION_PAIRS


class _Model:
    """An affine skeleton with scale in beta 0 and independent hip width in beta 9."""

    device = "cpu"
    joint_names = tuple(name for _, name, _ in POSITION_PAIRS) + tuple(f"unused_{i}" for i in range(11))

    def __init__(self):
        import torch

        self.rest = torch.zeros((11, 24, 3))
        for i, name in enumerate(self.joint_names[:12]):
            bone, side = name.split("_")
            sign = 1 if side == "l" else -1
            x, y = {"femur": (0.09, 0), "tibia": (0.09, -0.41), "talus": (0.09, -0.79),
                    "humerus": (0.16, 0.5), "ulna": (0.44, 0.5), "hand": (0.69, 0.5)}[bone]
            self.rest[:, i] = torch.tensor([sign * x, y, 0])
            if bone in ("femur", "tibia", "talus"):
                self.rest[10, i, 0] += sign * 0.012
        self.rest[:, self.joint_names.index("head"), 1] = 0.64
        self.rest[1] *= 1.06

    def rest_joints_by_shape(self):
        return self.rest

    def observations(self, scale=1.0, width=0.0):
        points = self.rest[0] * scale + width * (self.rest[10] - self.rest[0])
        return tuple(JointConstraint(source, target, tuple(points[i].tolist()), weight)
                     for i, (source, target, weight) in enumerate(POSITION_PAIRS))


@unittest.skipUnless(all(find_spec(module) for module in ("torch", "numpy", "scipy")),
                     "The SKEL numerical dependencies are optional")
class ShapeEstimationTests(unittest.TestCase):
    def setUp(self):
        self.model = _Model()

    def test_shape_is_bounded_detached_and_uses_all_ten_coefficients(self):
        import torch

        self.model.rest.requires_grad_()
        constraints = self.model.observations(scale=1.06, width=-1.0)
        betas, info = estimate_shape(self.model, constraints)
        self.assertEqual(betas.shape, (10,))
        self.assertEqual(betas.dtype, torch.float32)
        self.assertEqual(betas.device.type, self.model.device)
        self.assertFalse(betas.requires_grad)
        self.assertGreater(betas[0].item(), 0.7)
        self.assertLess(betas[9].item(), -0.5)
        self.assertEqual(betas[1:9].tolist(), [0] * 8)
        self.assertEqual(info["source"], "estimated")
        self.assertIsNone(info["reason"])
        self.assertGreater(info["iterations"], 0)
        self.assertLess(info["final_loss"], info["initial_loss"])
        rows = {row["name"]: row for row in info["segments"]}
        self.assertEqual(len(rows), 11)
        self.assertLess(rows["shoulder_width"]["weight"], rows["hip_width"]["weight"])
        self.assertLess(rows["torso"]["weight"], rows["thigh_l"]["weight"])
        self.assertAlmostEqual(rows["hip_width"]["observed_mm"], 166.8, places=3)
        self.assertAlmostEqual(rows["hip_width"]["template_mm"], 180, places=3)
        self.assertLess(rows["hip_width"]["estimated_mm"], 180)
        json.dumps(info, allow_nan=False)

    def test_rigid_motion_and_joint_order_do_not_change_lengths(self):
        constraints = self.model.observations(scale=0.94)
        moved = tuple(replace(c, target_m=(y + 0.4, -x - 0.7, z - 2.0))
                      for c in reversed(constraints) for x, y, z in (c.target_m,))
        base, _ = estimate_shape(self.model, constraints)
        rotated, _ = estimate_shape(self.model, moved)
        self.assertLess(base[0], 0)
        self.assertTrue(rotated.allclose(base, atol=1e-6))

    def test_large_but_consistent_scale_cannot_exceed_either_bound(self):
        for scale, bound in ((0.8, -2), (1.2, 2)):
            with self.subTest(scale=scale):
                betas, info = estimate_shape(self.model, self.model.observations(scale=scale))
                self.assertEqual(info["source"], "estimated")
                self.assertEqual(betas[0], bound)
                self.assertTrue((betas.abs() <= 2).all())

    def test_reliable_spine_path_uses_virtual_sdk_origin_and_wider_shape_range(self):
        from types import SimpleNamespace

        alignment = SimpleNamespace(offsets=[(0, 0.02, 0)] * 11)
        constraints = self.model.observations(scale=1.18)
        betas, info = estimate_shape(self.model, constraints, spine_length_m=0.735, head_alignment=alignment)
        self.assertGreater(betas[0], 2)
        self.assertLessEqual(betas[0], 3)
        row = next(s for s in info["segments"] if s["name"] == "spine_to_head")
        self.assertAlmostEqual(row["template_mm"], 620, places=3)
        self.assertAlmostEqual(row["observed_mm"], 735)
        for length in (None, 0.01, 1.5):
            betas, info = estimate_shape(self.model, constraints, spine_length_m=length)
            self.assertLessEqual(betas.abs().max(), 2)
            self.assertNotIn("spine_to_head", {s["name"] for s in info["segments"]})

    def test_mismatched_sides_are_downweighted_and_gross_outliers_are_removed(self):
        observations = self.model.observations()
        changes = {"talus_r": (-0.09, -0.89, 0), "hand_l": (3.0, 0.5, 0)}
        corrupted = tuple(replace(c, target_m=changes.get(c.target_name, c.target_m)) for c in observations)
        betas, info = estimate_shape(self.model, corrupted)
        rows = {row["name"]: row for row in info["segments"]}
        self.assertNotIn("forearm_l", rows)
        self.assertIn("forearm_r", rows)
        self.assertLess(rows["shin_r"]["weight"], 0.1)
        self.assertLess(rows["shin_l"]["weight"], 0.1)
        self.assertLess(betas.abs().max(), 0.05)

    def test_sparse_observations_fall_back_to_template(self):
        constraints = tuple(c for c in self.model.observations(scale=1.1)
                            if c.target_name.startswith(("femur", "tibia", "humerus")))
        betas, info = estimate_shape(self.model, constraints)
        self.assertEqual(betas.tolist(), [0] * 10)
        self.assertEqual(info["source"], "template")
        self.assertEqual(info["reason"], "insufficient_segments")
        self.assertEqual(info["segments"], [])

    def test_nonfinite_basis_and_failed_solver_cannot_publish_invalid_shape(self):
        constraints = self.model.observations()
        with patch("scipy.optimize.minimize", side_effect=RuntimeError("solver error")):
            with self.assertLogs("pdse.pipeline.skel_shape_optimization", "WARNING"):
                betas, info = estimate_shape(self.model, constraints)
        self.assertEqual(betas.tolist(), [0] * 10)
        self.assertEqual(info["reason"], "shape_estimation_failed")
        self.model.rest[1, 1, 0] = float("nan")
        betas, info = estimate_shape(self.model, constraints)
        self.assertEqual(betas.tolist(), [0] * 10)
        self.assertEqual(info["reason"], "invalid_shape_basis")
        json.dumps(info, allow_nan=False)
