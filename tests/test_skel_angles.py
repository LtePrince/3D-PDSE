"""K4ABT angular evidence, shape-specific neutral frames and pose support."""

from importlib.util import find_spec
import math
from types import SimpleNamespace
import unittest

from pdse.pipeline.keypoints_to_skeleton import _residuals, select_observation
from pdse.types.skeleton import AngularConstraint, JointConstraint
from pdse.utils.geometry.skel_landmarks import AngularTargets, estimate_head_alignment
from pdse.utils.geometry.transforms import quaternion_axes, skel_m_to_camera_mm
from pdse.utils.processing.k4abt_skel import (build_angular_constraints, build_constraints, face_landmarks,
                                             spine_length_m, validate_constraints)
from pdse.utils.processing.skel_pose_parameters import LIMITS, active_pose_indices, pose_support
from test_skeleton import photo


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.data = photo()
        self.body = self.data["frames"][0]["bodies"][0]
        self.index = self.data["joint_names"].index
        # Facing the sensor. Camera Y points down, Z away from the sensor.
        for name, y in (("SPINE_NAVEL", -150), ("SPINE_CHEST", -320), ("NECK", -510), ("HEAD", -600)):
            self.point(name, (0, y, 2000))
        self.point("NOSE", (0, -610, 1900))
        for name in ("PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "HEAD"):
            self.orientation(name, (0.5, -0.5, 0.5, -0.5))
        for side, sign in (("LEFT", 1), ("RIGHT", -1)):
            self.point("CLAVICLE_" + side, (30 * sign, -500, 1990))
            self.point("EAR_" + side, (70 * sign, -600, 2000))
            self.point("HAND_" + side, (350 * sign, 145, 1880))
            self.point("THUMB_" + side, (350 * sign, 125, 1830))
            self.point("FOOT_" + side, (115 * sign, 895, 1840))
        h = 0.5 ** 0.5
        self.orientation("FOOT_LEFT", (h, 0, h, 0))
        self.orientation("FOOT_RIGHT", (0, h, 0, h))

    def point(self, name, value):
        self.body["joint_positions"][self.index(name)] = value

    def orientation(self, name, value):
        self.body["joint_orientations"][self.index(name)] = value

    def resolve(self):
        obs = select_observation(self.data)
        positions, _ = build_constraints(obs)
        rows = build_angular_constraints(obs, positions)
        return rows, active_pose_indices(positions, rows), pose_support(positions, rows)

    def test_all_46_angles_supported_with_geometry_and_consistent_frames(self):
        rows, active, frozen = self.resolve()
        self.assertEqual(active, tuple(range(46)))
        self.assertEqual(frozen, {})
        self.assertEqual(set(LIMITS), set(range(3, 46)))
        self.assertTrue(all(lo <= 0 < hi for lo, hi in LIMITS.values()))
        self.assertEqual(len(rows), len({r.name for r in rows}))
        self.assertEqual({r.kind for r in rows}, {"landmark", "direction", "orientation"})
        for r in rows:
            if r.kind == "orientation":
                for i, axis in enumerate(r.target):
                    self.assertAlmostEqual(axis[i], 1, msg=r.name)

    def test_head_is_an_additional_position_and_spine_follows_the_bent_path(self):
        self.point("SPINE_CHEST", (0, -320, 2050))
        obs = select_observation(self.data)
        positions, mapping = build_constraints(obs)
        self.assertEqual((len(positions), len(mapping["excluded"])), (13, 19))
        self.assertEqual(positions[-1], JointConstraint("HEAD", "head", (0, 0.6, -2), 1.25))
        self.assertAlmostEqual(spine_length_m(obs), 0.24 + math.hypot(0.17, 0.05) + math.hypot(0.19, 0.05))
        active = active_pose_indices(positions)
        self.assertTrue({23, 24}.issubset(active))
        self.assertNotIn(25, active)
        with self.assertRaisesRegex(ValueError, "eight reliable limb"):
            validate_constraints(tuple(c for c in positions if c.source_name in
                                       ("HEAD", "HIP_LEFT", "HIP_RIGHT", "KNEE_LEFT", "ELBOW_LEFT",
                                        "SHOULDER_LEFT", "SHOULDER_RIGHT", "ANKLE_LEFT")))

    def test_missing_spine_and_implausible_head_do_not_force_a_pose(self):
        self.body["joint_confidences"][self.index("SPINE_CHEST")] = 1
        self.body["joint_confidences"][self.index("EAR_LEFT")] = 1
        obs = select_observation(self.data)
        self.assertIsNone(spine_length_m(obs))
        self.assertNotIn("EAR_RIGHT", face_landmarks(obs))
        for head in ((0, -510, 2000), (800, -600, 1800)):
            self.point("HEAD", head)
            positions, mapping = build_constraints(select_observation(self.data))
            self.assertEqual(len(positions), 12)
            row = next(r for r in mapping["excluded"] if r["source_name"] == "HEAD")
            self.assertEqual(row["reason"], "inconsistent_head_geometry")
            rows, active, _ = self.resolve()
            self.assertFalse(any(r.bone == "head" for r in rows))
            self.assertFalse(set(active).intersection((23, 24, 25)))

    def test_bad_quaternions_and_missing_face_fall_back_to_directions(self):
        self.orientation("SPINE_NAVEL", (0, 0, 0, 0))
        self.orientation("FOOT_LEFT", (1, 0, 0, 0))  # inconsistent with the observed ray
        self.body["joint_confidences"][self.index("NOSE")] = 1
        self.body["joint_validity"][self.index("THUMB_RIGHT")] = False
        rows, active, frozen = self.resolve()
        self.assertIn(23, active)
        self.assertIn(24, active)
        self.assertIn(14, active)
        self.assertEqual(frozen, {25: "missing_face_direction", 33: "missing_palm_plane",
                                  16: "missing_foot_rotation"})
        self.assertIn(("SPINE_NAVEL", "direction"), [(r.name, r.kind) for r in rows])

    def test_missing_rotations_and_proximal_gaps(self):
        del self.body["joint_orientations"]
        self.body["joint_confidences"][self.index("ELBOW_LEFT")] = 0
        self.body["joint_confidences"][self.index("KNEE_RIGHT")] = 1
        rows, active, frozen = self.resolve()
        self.assertIn(25, active)  # Face geometry can still determine yaw.
        self.assertFalse(any(r.kind == "orientation" for r in rows))
        self.assertTrue(set(range(36, 46)).issubset(frozen))
        self.assertTrue(set(range(3, 10)).issubset(frozen))
        self.assertIn(19, frozen)

    def test_quaternion_sign_and_normalization(self):
        q = (0.5, -0.5, 0.5, -0.5)
        self.assertEqual(quaternion_axes(q), quaternion_axes(tuple(-0.99 * v for v in q)))
        self.assertIsNone(quaternion_axes((0, 0, 0, 0)))
        self.assertIsNone(quaternion_axes((2, 0, 0, 0)))


@unittest.skipUnless(find_spec("torch"), "Angular targets require PyTorch")
class AngularErrorTests(unittest.TestCase):
    def test_head_offset_rotates_with_face_and_depends_on_selected_shape(self):
        import torch

        # A 90 degree head turn. The selected shape moves the face 6 mm forward.
        axes = ((0., 0., -1.), (0., 1., 0.), (1., 0., 0.))
        rest = torch.tensor([[0., 0.05, 0.14], [0.07, 0.06, 0.01], [-0.07, 0.06, 0.01]],
                            dtype=torch.float64).repeat(11, 1, 1)
        rest[1, :, 2] += 0.003
        model = SimpleNamespace(rest_face_offsets_by_shape=lambda names: rest)
        head = JointConstraint("HEAD", "head", (0., 0.6, -2.), 1.25)
        face = (rest[0] @ rest.new_tensor(axes)) + rest.new_tensor([0.016, 0.62, -2.])
        points = dict(zip(("NOSE", "EAR_LEFT", "EAR_RIGHT"), face.tolist()))
        frame = AngularConstraint("HEAD", "orientation", "head", axes, 1.6)
        betas = torch.zeros(10)
        betas[0] = 2
        for frames in ((frame,), ()):
            alignment = estimate_head_alignment(model, (head,), frames, points)
            target, = alignment.apply((head,), betas)
            self.assertLess(math.dist(target.target_m, (0.010, 0.62, -2.)), 1e-7)
            self.assertEqual(target.landmarks, tuple(points))
            self.assertEqual(head.target_m, (0., 0.6, -2.))
        self.assertIsNone(estimate_head_alignment(model, (head,), (frame,), {}))
        points["NOSE"][0] += 0.25
        self.assertIsNone(estimate_head_alignment(model, (head,), (frame,), points))

    def test_corrected_error_does_not_overwrite_raw_head(self):
        data = photo()
        body = data["frames"][0]["bodies"][0]
        for name, y in (("NECK", -520), ("HEAD", -600)):
            body["joint_positions"][data["joint_names"].index(name)] = [0, y, 2000]
        obs = select_observation(data)
        positions, _ = build_constraints(obs)
        corrected = JointConstraint("HEAD", "head", (0.003, 0.604, -2.), 1.25, ("NOSE", "EAR_LEFT", "EAR_RIGHT"))
        constraints = (*positions[:-1], corrected)
        names = ("pelvis", *(c.target_name for c in constraints))
        after = [(0, 0, 2000)] + [skel_m_to_camera_mm(c.target_m) for c in constraints]
        before = after[:-1] + [(0, -600, 2000)]
        row = _residuals(names, obs, constraints, before, after)["joint_residuals"][-1]
        self.assertEqual(row["observed_mm"], (0, -600, 2000))
        self.assertEqual(row["error_before_mm"], 5)
        self.assertEqual(row["error_after_mm"], 0)
        self.assertEqual(row["head_alignment"]["raw_error_after_mm"], 5)
        self.assertEqual(row["head_alignment"]["offset_mm"], (3, -4, 0))

    def test_offsets_cancel_and_quarter_turn_is_90_degrees(self):
        import torch

        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rest = SimpleNamespace(joints_ori=rotation[None, None], joints=torch.zeros(1, 1, 3))
        axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        rows = (AngularConstraint("HEAD", "orientation", "head", axes, 1),
                AngularConstraint("NECK", "direction", "head", (axes[1],), 1, axes[1]))
        targets = AngularTargets(("head",), rest, rows)
        rotated = SimpleNamespace(joints_ori=rest.joints_ori @ rotation, joints=rest.joints)
        for output, expected in ((rest, 0), (rotated, math.pi / 2)):
            output.joints_ori.requires_grad_()
            angles = targets.angles(output)
            self.assertTrue(torch.allclose(angles, torch.full_like(angles, expected)))
            angles.square().sum().backward()
            self.assertTrue(output.joints_ori.grad.isfinite().all())
        self.assertEqual(targets.differences(rest).abs().max(), 0)
        self.assertEqual(len(targets.residuals(rest, rotated)), 2)
