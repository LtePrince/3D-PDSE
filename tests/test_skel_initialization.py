"""CPU tests for SKEL initialization without model weights or a camera."""

from dataclasses import replace
from importlib.util import find_spec
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pdse.pipeline.skel_pose_initialization import initial_parameters
from pdse.types.skeleton import JointConstraint, SkeletonFitError
from pdse.utils.processing.k4abt_skel import POSITION_PAIRS


class PlanarModel:
    """Independent two-link limbs with an offset pelvis and a yawing root."""

    joint_names = ("pelvis", *(target for _, target, _ in POSITION_PAIRS))

    def __init__(self):
        import torch

        self.pelvis_basis = torch.eye(3)

    def forward(self, pose, betas, trans):
        return self.forward_batch(pose[None], betas[None], trans[None])

    def forward_batch(self, poses, betas, translations):
        import torch

        joints, roots = [], []
        for q, t in zip(poses, translations):
            c, s = math.cos(q[2]), math.sin(q[2])
            root = q.new_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            points = {"pelvis": q.new_tensor([0, 0, 0])}
            points["head"] = q.new_tensor([0.05 * q[23], 0.53, 0.05 * q[24]])
            for side, sign, hip, arm in (("r", -1, 3, 29), ("l", 1, 10, 39)):
                def leg(angle):
                    return q.new_tensor([0, -0.4 * math.cos(angle), 0.4 * math.sin(angle)])

                def reach(angle):
                    return sign * q.new_tensor([0.3 * math.cos(angle), 0.3 * math.sin(angle), 0])

                points["femur_" + side] = q.new_tensor([sign * 0.1, -0.1, 0])
                points["tibia_" + side] = points["femur_" + side] + leg(q[hip])
                points["talus_" + side] = points["tibia_" + side] + leg(q[hip] - q[hip + 3])
                points["humerus_" + side] = q.new_tensor([sign * 0.2, 0.4, 0])
                points["ulna_" + side] = points["humerus_" + side] + reach(q[arm])
                points["hand_" + side] = points["ulna_" + side] + reach(q[arm] + q[arm + 3])
            roots.append(root)
            joints.append(torch.stack([points[name] for name in self.joint_names]) @ root.T + t)
        return SimpleNamespace(joints=torch.stack(joints), joints_ori=torch.stack(roots)[:, None])


@unittest.skipUnless(find_spec("torch"), "SKEL initialization requires PyTorch")
class InitializationTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.model = PlanarModel()
        self.betas = torch.zeros(10)
        self.pose = torch.zeros(46)
        self.pose[2] = math.pi - 0.1
        self.pose[3], self.pose[6] = 0.5, 0.7
        self.pose[10], self.pose[13] = -0.25, 0.25
        self.pose[29], self.pose[32] = 0.35, 0.6
        self.pose[39], self.pose[42] = -1.2, 0.45
        self.trans = torch.tensor([0.1, 0.15, -2.0])
        self.constraints = self.observe()

    def observe(self):
        output = self.model.forward(self.pose, self.betas, self.trans)
        return tuple(JointConstraint(source, target, tuple(point.tolist()), weight)
                     for (source, target, weight), point in zip(POSITION_PAIRS, output.joints[0, 1:]))

    def test_asymmetric_limbs_and_hip_anchor_with_offset_pelvis(self):
        import torch

        q, t = initial_parameters(self.model, self.betas, self.constraints)
        self.assertTrue(torch.allclose(t, self.trans, atol=1e-5))
        self.assertTrue(torch.allclose(q, self.pose, atol=0.005), q)

    def test_position_only_head_seed_moves_towards_target_without_twist(self):
        self.pose[23], self.pose[24] = 0.4, -0.2
        q, _ = initial_parameters(self.model, self.betas, self.observe())
        self.assertGreater(q[23], 0.0)
        self.assertLess(q[24], 0.0)
        self.assertEqual(q[25], 0.0)

    def test_missing_and_degenerate_segments_do_not_activate_unobserved_angles(self):
        import torch

        partial = [c for c in self.constraints if c.target_name not in ("hand_r", "talus_l")]
        elbow = next(c.target_m for c in partial if c.target_name == "ulna_l")
        partial = tuple(replace(c, target_m=elbow) if c.target_name == "hand_l" else c for c in partial)
        q, _ = initial_parameters(self.model, self.betas, partial)
        self.assertTrue(torch.isfinite(q).all())
        self.assertEqual(q[[30, 32, 12, 13, 40, 42]].tolist(), [0.0] * 6)
        self.assertAlmostEqual(q[29].item(), self.pose[29].item(), places=3)
        self.assertAlmostEqual(q[10].item(), self.pose[10].item(), places=3)

    def test_numerical_failure_of_optional_ik_keeps_per_arm_baseline(self):
        self.pose[29], self.pose[39] = math.pi / 2, 0.0
        self.pose[32], self.pose[42] = 0.0, 0.0
        with self.assertLogs("pdse.pipeline.skel_pose_initialization", level="WARNING"):
            with patch("pdse.pipeline.skel_pose_initialization._limb_ik",
                       side_effect=SkeletonFitError("numerical_failure", "invalid probe")):
                q, _ = initial_parameters(self.model, self.betas, self.observe())
        self.assertAlmostEqual(q[29].item(), math.pi / 2)
        self.assertEqual(q[39].item(), 0.0)

    def test_each_limb_keeps_its_best_iteration(self):
        import torch

        first, last = self.pose.clone(), self.pose.clone()
        first[3] = first[39] = 0.0
        last[10] = last[29] = 0.0
        candidates = [(q, self.model.forward(q, self.betas, self.trans).joints[0]) for q in (first, last)]
        with patch("pdse.pipeline.skel_pose_initialization._limb_ik", return_value=candidates):
            q, _ = initial_parameters(self.model, self.betas, self.constraints)
        self.assertTrue(torch.allclose(q, self.pose, atol=1e-5))

    def test_degenerate_torso_is_rejected(self):
        collapsed = tuple(replace(c, target_m=(0, 0, 0)) for c in self.constraints)
        with self.assertRaises(SkeletonFitError) as error:
            initial_parameters(self.model, self.betas, collapsed)
        self.assertEqual(error.exception.code, "insufficient_constraints")


if __name__ == "__main__":
    unittest.main()
