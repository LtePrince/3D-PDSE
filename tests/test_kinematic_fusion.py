"""Paired limb selection and temporal boundaries using synthetic K4ABT observations."""

from dataclasses import replace
from itertools import product
import json
import math
import unittest

from pdse.pipeline.fusion.kinematic import _solve_path
from pdse.pipeline.rig_fusion import fuse_pair, fuse_sequence
from pdse.types.frames import RGBDFrame
from pdse.types.keypoints import Body, Joint
from test_rig_fusion import HIGH, IDENTITY, LOW, MEDIUM, NONE, UNIT, ZERO, change, result, scipy


ARM = (13, 14, 15, 16, 17)  # Right elbow through thumb.
LEG = (23, 24, 25)  # Right knee through foot.


def person(identifier, *, leg=1, arm=1, offset=0):
    """Two plausible positions on either side of each pivot, with identical bone lengths."""
    points = (
        (0, 0, 0), (0, -150, 0), (0, -300, 0), (0, -500, 0),
        (40, -450, 0), (200, -440, 0), (480, -440, 0), (710, -440, 0),
        (810, -440, 0), (910, -440, 0), (780, -420, 0), (-40, -450, 0),
        (-200, -440, 0), (-460, -440, arm * 100), (-610, -440, arm * 300),
        (-670, -440, arm * 380), (-730, -440, arm * 460), (-680, -420, arm * 340),
        (95, 0, 0), (95, 400, 0), (95, 800, 0), (95, 880, -150),
        (-95, 0, 0), (-95, 370, leg * 150), (-95, 740, leg * 300), (-95, 820, leg * 300 - 150),
        (0, -580, 0), (0, -580, -100), (30, -590, -80), (70, -580, 0),
        (-30, -590, -80), (-70, -580, 0),
    )
    orientation = (0.8, 0, 0.6, 0) if identifier == 7 else UNIT
    return Body(identifier, tuple(Joint((x + offset, y, 2000 + z), orientation, MEDIUM) for x, y, z in points))


def pair(index, a, b, *, time_us=None):
    def observation(subject, offset):
        item = result() if subject is None else result(subject)
        timestamp = (index * 66667 if time_us is None else time_us) + offset
        return replace(item, frame=RGBDFrame(index, timestamp),
                       body_index_map=replace(item.body_index_map, timestamp_usec=timestamp))

    return observation(a, 0), observation(b, 160)


def length(body, i, j):
    return math.dist(body.joints[i].position_mm, body.joints[j].position_mm)


def relative(body, index, anchor):
    return tuple(x - y for x, y in zip(body.joints[index].position_mm, body.joints[anchor].position_mm))


@unittest.skipUnless(scipy is not None, "The rig dependencies are required")
class KinematicFusionTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = person(1), person(7)
        self.jump = person(1, leg=-1)

    def assert_chain(self, answer, inputs, indices, expected=None):
        fused, info = answer
        sources = info["bodies"][0]["joint_sources"]
        source = sources[indices[0]]
        self.assertIn(source, ("a", "b"))
        if expected:
            self.assertEqual(source, expected)
        raw = inputs["ab".index(source)].bodies[0]
        output = fused.bodies[0]
        anchor = 12 if indices == ARM else 22
        for index in indices:
            self.assertEqual(sources[index], source)
            self.assertAlmostEqual(math.dist(relative(output, index, anchor), relative(raw, index, anchor)), 0)
            quaternions = (output.joints[index].orientation_wxyz, raw.joints[index].orientation_wxyz)
            self.assertAlmostEqual(abs(sum(x * y for x, y in zip(*quaternions))), 1)
        self.assertIs(fused.body_index_map, inputs[0].body_index_map)
        self.assertEqual(fused.bodies[0].body_id, inputs[0].bodies[0].body_id)
        json.dumps([fused.to_dict(), info], allow_nan=False)

    def test_conflicting_views_cannot_stretch_the_ankle_wrist_or_fingers(self):
        shifted = person(7, offset=40)
        for weak, edge, chain in ((25, (24, 25), LEG), (15, (14, 15), ARM), (16, (15, 16), ARM)):
            with self.subTest(weak=weak):
                inputs = pair(1, change(person(1, leg=-1, arm=-1), weak, confidence=LOW), shifted)
                old, _ = fuse_pair(*inputs, IDENTITY, ZERO, strategy="confidence")
                self.assertGreater(length(old.bodies[0], *edge), 400)
                answer = fuse_pair(*inputs, IDENTITY, ZERO, strategy="kinematic")
                self.assert_chain(answer, inputs, chain)
                self.assertAlmostEqual(length(answer[0].bodies[0], *edge), length(self.b, *edge))

    def test_temporal_selection_prefers_the_continuous_right_leg(self):
        frames = [pair(i, self.jump if i == 3 else self.a, self.b) for i in range(7)]
        answers = list(fuse_sequence(iter(frames), IDENTITY, ZERO, strategy="kinematic", temporal=True))
        self.assertEqual(len(answers), len(frames))
        self.assert_chain(answers[3], frames[3], LEG, "b")
        for i, (fused, _) in enumerate(answers):
            self.assertIs(fused.frame, frames[i][0].frame)
            self.assertEqual(fused.bodies[0].joints[24].position_mm, self.b.joints[24].position_mm)

    def test_nearby_fingertips_cannot_blend_into_a_zero_length_segment(self):
        x, y, z = self.a.joints[15].position_mm
        a = change(self.a, 16, position_mm=(x + 45, y, z))
        b = change(self.b, 16, position_mm=(x - 45, y, z))
        fused, info = fuse_pair(*pair(1, a, b), IDENTITY, ZERO)
        self.assertNotEqual(info["bodies"][0]["chain_sources"]["right_arm"], "both")
        self.assertAlmostEqual(length(fused.bodies[0], 15, 16), 45)

    def test_equally_plausible_conflicting_legs_stay_uncertain_even_in_video(self):
        for count in (1, 2, 5):
            frames = [pair(i, self.jump, self.b) for i in range(count)]
            for fused, info in fuse_sequence(frames, IDENTITY, ZERO):
                self.assertEqual(info["bodies"][0]["uncertain_chains"], ["right_leg"])
                self.assertEqual(fused.bodies[0].joints[22].confidence, MEDIUM)
                self.assertTrue(all(fused.bodies[0].joints[i].confidence == LOW for i in LEG))

    def test_missing_fingertip_coordinates_cannot_discredit_the_rest_of_the_arm(self):
        a = change(self.a, 16, confidence=NONE)
        b = change(self.b, 16, confidence=NONE, position_mm=(0, 0, 0))
        fused, info = fuse_pair(*pair(0, a, b), IDENTITY, ZERO)
        self.assertNotIn("right_arm", info["bodies"][0]["uncertain_chains"])
        self.assertNotIn(16, info["bodies"][0]["rejected_joints"])
        self.assertEqual(fused.bodies[0].joints[14].confidence, MEDIUM)
        self.assertEqual(fused.bodies[0].joints[16].confidence, NONE)

    def test_consistently_higher_sdk_confidence_breaks_a_static_tie(self):
        b = self.b
        for index in (22, *LEG):
            b = change(b, index, confidence=HIGH)
        inputs = pair(1, self.jump, b)
        answer = fuse_pair(*inputs, IDENTITY, ZERO)
        self.assert_chain(answer, inputs, LEG, "b")
        self.assertEqual(answer[0].bodies[0].joints[24].confidence, HIGH)

    def test_reordering_people_keeps_tracks_and_output_order_separate(self):
        frames = []
        for i in range(3):
            a, b = pair(i, self.jump if i == 1 else self.a, self.b)
            other_a, other_b = person(8, offset=900), person(3, offset=900)
            left = (other_a, *a.bodies) if i == 1 else (*a.bodies, other_a)
            right = (*b.bodies, other_b) if i == 1 else (other_b, *b.bodies)
            frames.append((replace(a, bodies=left), replace(b, bodies=right)))
        fused, info = list(fuse_sequence(frames, IDENTITY, ZERO))[1]
        self.assertEqual([body.body_id for body in fused.bodies], [8, 1])
        self.assertEqual([row["body_id_b"] for row in info["bodies"]], [3, 7])
        self.assertEqual(info["bodies"][1]["chain_sources"]["right_leg"], "b")
        self.assertEqual(fused.bodies[1].joints[24].position_mm, self.b.joints[24].position_mm)

    def test_optimal_path_and_per_source_costs_match_exhaustive_search(self):
        import numpy as np

        rng = np.random.default_rng(42)
        for n in (2, 3, 5):
            costs = rng.random((n, 3))
            costs[1, 2] = np.inf  # Disallowed blend.
            transition = rng.random((n - 1, 3, 3))
            acceleration = rng.random((n - 2, 3, 3, 3))
            path, best = _solve_path(costs, transition, acceleration)
            expected = np.full_like(costs, np.inf)
            candidates = []
            for p in product(range(3), repeat=n):
                score = sum(costs[i, j] for i, j in enumerate(p))
                score += sum(transition[i, p[i], p[i + 1]] for i in range(n - 1))
                score += sum(acceleration[i, p[i], p[i + 1], p[i + 2]] for i in range(n - 2))
                candidates.append((score, p))
                for i, j in enumerate(p):
                    expected[i, j] = min(expected[i, j], score)
            self.assertEqual(tuple(path), min(candidates)[1])
            np.testing.assert_allclose(best, expected)

    def test_photo_sequences_equal_independent_static_fits(self):
        frames = [pair(1, self.a, self.b), pair(2, self.jump, self.b), pair(3, self.a, self.b)]
        answers = list(fuse_sequence(frames, IDENTITY, ZERO, strategy="kinematic", temporal=False))
        self.assertEqual(len(answers), len(frames))
        for inputs, (fused, info) in zip(frames, answers):
            static, report = fuse_pair(*inputs, IDENTITY, ZERO, strategy="kinematic")
            self.assertEqual(fused.bodies, static.bodies)
            self.assertEqual(info["bodies"][0]["joint_sources"], report["bodies"][0]["joint_sources"])

    def test_agreeing_views_handle_antipodal_and_unavailable_orientations(self):
        b = change(self.b, 14, orientation_wxyz=(-1, 0, 0, 0))
        b = change(b, 15, orientation_wxyz=(0, 0, 0, 0))
        fused, _ = fuse_pair(*pair(0, self.a, b), IDENTITY, ZERO, strategy="kinematic")
        for index in (14, 15):
            joint = fused.bodies[0].joints[index]
            self.assertEqual(joint.position_mm, self.a.joints[index].position_mm)
            self.assertAlmostEqual(abs(joint.orientation_wxyz[0]), 1)
            self.assertAlmostEqual(math.hypot(*joint.orientation_wxyz), 1)

    def test_identity_change_missing_or_unmatched_view_and_long_gap_end_the_history(self):
        before = [pair(i, self.a, self.b) for i in range(3)]
        conflict = pair(4, self.jump, self.b)
        a, b = pair(3, self.a, self.b)
        secondary = result(self.b, person(8, offset=10))
        ambiguous = replace(secondary, frame=b.frame,
                            body_index_map=replace(secondary.body_index_map, timestamp_usec=b.frame.timestamp_usec))
        for reason, after in (
                ("new A", [pair(3, replace(self.jump, body_id=9), self.b)]),
                ("new B", [pair(3, self.jump, replace(self.b, body_id=9))]),
                ("time gap", [pair(3, self.jump, self.b, time_us=800000)]),
                ("clock reset", [pair(3, self.jump, self.b, time_us=10000)]),
                ("missing A", [pair(3, None, self.b), conflict]),
                ("missing B", [pair(3, self.a, None), conflict]),
                ("ambiguous", [(a, ambiguous), conflict]),
                ("unmatched", [pair(3, self.a, person(7, offset=700)), conflict])):
            with self.subTest(reason=reason):
                answers = list(fuse_sequence(before + after, IDENTITY, ZERO, strategy="kinematic"))
                if len(after) == 2:
                    self.assertEqual(answers[-2][1]["matched_count"], 0)
                    self.assertEqual(answers[-2][0].bodies, after[0][0].bodies)
                expected, _ = fuse_pair(*after[-1], IDENTITY, ZERO, strategy="kinematic")
                self.assertEqual(answers[-1][0].bodies, expected.bodies)

    def test_weak_chain_does_not_gain_confidence_from_its_history(self):
        weak = self.a
        for index in LEG:
            weak = change(weak, index, confidence=NONE if index == 25 else LOW)
        frames = [pair(1, self.a, self.b), pair(2, weak, replace(weak, body_id=7)), pair(3, self.a, self.b)]
        fused, report = list(fuse_sequence(frames, IDENTITY, ZERO, strategy="kinematic"))[1]
        self.assertEqual(report["matched_count"], 1)
        self.assertTrue(all(fused.bodies[0].joints[i].confidence <= LOW for i in LEG))
        self.assertFalse(fused.bodies[0].joints[25].valid)
        self.assertEqual(report["bodies"][0]["joint_sources"][25], "none")
        self.assertEqual(fused.status, "partial")
