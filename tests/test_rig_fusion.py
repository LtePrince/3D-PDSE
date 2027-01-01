"""Synchronized markerless fusion without a tracker, GPU or camera."""

from dataclasses import replace
import json
import math
import unittest

from pdse.inference.keypoints.rgbd.k4abt import JOINT_NAMES
from pdse.pipeline.rig_fusion import fuse_pair
from pdse.types.frames import Image, RGBDFrame
from pdse.types.keypoints import Body, Joint, JointConfidence
from pdse.types.results import KeypointResult

try:
    import scipy.spatial.transform
except ImportError:
    scipy = None


IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
ZERO = (0, 0, 0)
UNIT = (1, 0, 0, 0)
NONE, LOW, MEDIUM, HIGH = JointConfidence


def body(identifier, x, confidence=MEDIUM, orientation=UNIT):
    return Body(identifier, tuple(Joint((x + i, 10 * i, 1800), orientation, confidence)
                                  for i in range(len(JOINT_NAMES))))


def change(person, index, **changes):
    joints = list(person.joints)
    joints[index] = replace(joints[index], **changes)
    return replace(person, joints=tuple(joints))


def result(*people):
    mask = Image(bytes(range(len(people))) + b"\xff", len(people) + 1, 1, len(people) + 1, "CUSTOM8", 1234)
    status = "partial" if any(not j.valid for b in people for j in b.joints) else "detected"
    return KeypointResult(RGBDFrame(42, 1234), people, status if people else "no_body", 2.0, mask)


@unittest.skipUnless(scipy is not None, "The rig dependencies are required")
class RigFusionTests(unittest.TestCase):
    def test_matching_preserves_master_frame_mask_and_body_order_even_when_ids_are_swapped(self):
        a = result(body(8, -250), body(4, 250))
        b = result(body(8, 245), body(4, -240), body(10, 850))
        fused, info = fuse_pair(a, b, IDENTITY, ZERO)
        self.assertIs(fused.frame, a.frame)
        self.assertIs(fused.body_index_map, a.body_index_map)
        self.assertEqual(fused.processing_ms, 4)
        self.assertEqual([p.body_id for p in fused.bodies], [8, 4])
        self.assertEqual([p.joints[0].position_mm[0] for p in fused.bodies], [-245, 247.5])
        self.assertEqual([p["body_id_b"] for p in info["bodies"]], [4, 8])
        self.assertEqual((info["matched_count"], info["b_unmatched_ids"]), (2, [10]))
        self.assertEqual(info["bodies"][0]["median_mm"], 10)
        json.dumps([fused.to_dict(), info], allow_nan=False)

    def test_rotation_and_translation_before_matching_and_left_composition_of_quaternions(self):
        # Rz(90) Rx(90) has WXYZ = (.5,.5,.5,.5). Translation changes only positions.
        s = math.sqrt(0.5)
        b = body(7, 50, orientation=(s, s, 0, 0))
        a = Body(1, tuple(Joint((300 - y, x - 50, z + 500), (-0.5,) * 4, MEDIUM)
                          for x, y, z in (j.position_mm for j in b.joints)))
        a = change(a, 7, confidence=NONE)
        fused, info = fuse_pair(result(a), result(b), ((0, -1, 0), (1, 0, 0), (0, 0, 1)), (300, -50, 500))
        self.assertEqual(fused.status, "detected")
        self.assertEqual(info["bodies"][0]["joint_sources"][7], "b")
        self.assertAlmostEqual(info["bodies"][0]["median_mm"], 0)
        for i in (0, 7):
            joint = fused.bodies[0].joints[i]
            self.assertAlmostEqual(math.dist(joint.position_mm, a.joints[i].position_mm), 0)
            self.assertAlmostEqual(math.hypot(*joint.orientation_wxyz), 1)
            self.assertAlmostEqual(abs(sum(joint.orientation_wxyz)), 2)

    def test_agreement_confidence_fill_disagreement_and_no_confidence(self):
        a, b = body(1, 0), body(2, 30, HIGH)
        a, b = change(a, 7, confidence=LOW), change(b, 8, confidence=LOW)
        a, b = change(a, 9, confidence=NONE), change(b, 9, confidence=NONE)
        b = change(b, 5, position_mm=(800, 30, 2000))
        fused, info = fuse_pair(result(a), result(b), IDENTITY, ZERO, strategy="confidence")
        report = info["bodies"][0]
        self.assertEqual(report["anchor_count"], 8)
        self.assertEqual(report["median_mm"], 30)
        self.assertEqual(report["rejected_joints"], [5])
        self.assertEqual(report["joint_sources"][5:10], ["a", "both", "b", "a", "none"])
        self.assertEqual(fused.status, "partial")
        joints = fused.bodies[0].joints
        self.assertEqual((joints[0].position_mm, joints[0].confidence), ((20, 0, 1800), HIGH))
        self.assertEqual(joints[5], a.joints[5])
        self.assertEqual(joints[7], b.joints[7])
        self.assertEqual(joints[8], a.joints[8])
        self.assertFalse(joints[9].valid)

    def test_invalid_or_incompatible_quaternions_do_not_corrupt_positions(self):
        bad = (0,) * 4
        a, b = body(1, 0), body(2, 20)
        a = change(a, 0, orientation_wxyz=bad)
        b = change(b, 1, orientation_wxyz=bad)
        b = change(b, 2, orientation_wxyz=(0, 1, 0, 0))
        b = change(b, 3, orientation_wxyz=(math.sqrt(0.75), 0, 0.5, 0))
        fused, _ = fuse_pair(result(a), result(b), IDENTITY, ZERO)
        for joint in fused.bodies[0].joints[:3]:
            self.assertEqual(joint.orientation_wxyz, UNIT)
        joint = fused.bodies[0].joints[3]
        self.assertAlmostEqual(joint.orientation_wxyz[2], math.sin(math.pi / 12))
        self.assertEqual(joint.position_mm, (13, 30, 1800))

    def test_no_match_when_either_view_is_ambiguous(self):
        one, two = result(body(2, 0)), result(body(2, 10), body(3, -30))
        for a, b in ((one, two), (two, one)):
            fused, info = fuse_pair(a, b, IDENTITY, ZERO)
            self.assertEqual(fused.bodies, a.bodies)
            self.assertEqual(info["matched_count"], 0)
            self.assertTrue(all(row["status"] == "ambiguous" for row in info["bodies"]))
            self.assertTrue(all(row["body_id_b"] is None for row in info["bodies"]))

    def test_secondary_cannot_be_used_twice(self):
        a = result(body(1, 0), body(2, 120))
        fused, info = fuse_pair(a, result(body(2, 5)), IDENTITY, ZERO)
        self.assertEqual(info["matched_count"], 1)
        self.assertEqual([r["status"] for r in info["bodies"]], ["matched", "ambiguous"])
        self.assertEqual(fused.bodies[1], a.bodies[1])

    def test_empty_distant_and_underconstrained_secondary_preserve_a(self):
        a = result(body(9, 0))
        weak = change(change(body(9, 0, LOW), 0, confidence=HIGH), 1, confidence=MEDIUM)
        for b, count, distance in ((result(), 0, None), (result(body(9, 800)), 8, 800), (result(weak), 2, None)):
            fused, info = fuse_pair(a, b, IDENTITY, ZERO)
            self.assertEqual(fused.bodies, a.bodies)
            report = info["bodies"][0]
            self.assertEqual((report["status"], report["anchor_count"], report["median_mm"]),
                             ("unmatched", count, distance))
            self.assertEqual(info["matched_count"], 0)
            json.dumps(info, allow_nan=False)

    def test_no_ghost_from_b_when_a_has_no_body_or_no_depth(self):
        for a in (result(), replace(result(), status="missing_depth", body_index_map=None)):
            fused, info = fuse_pair(a, result(body(1, 0)), IDENTITY, ZERO)
            self.assertEqual((fused.status, fused.bodies), (a.status, ()))
            self.assertEqual(info["b_unmatched_ids"], [1])

    def test_reject_invalid_calibration_and_body_layout(self):
        a = result(body(1, 0))
        for rotation, translation in ((IDENTITY, (0, math.inf, 0)), (IDENTITY[:2], ZERO),
                                      (((-1, 0, 0), (0, 1, 0), (0, 0, 1)), ZERO)):
            with self.assertRaises(ValueError):
                fuse_pair(a, a, rotation, translation)
        for b in (result(body(1, 0), body(1, 250)), result(Body(1, ())), result(body(1, 0, confidence=2.0))):
            with self.assertRaises(ValueError):
                fuse_pair(a, b, IDENTITY, ZERO)
