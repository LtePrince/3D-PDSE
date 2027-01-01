"""Per-joint confidence weighting, also used for the shared torso anchors."""

import math
from typing import Sequence

from pdse.pipeline.fusion.base import Match
from pdse.types.keypoints import Joint
from pdse.utils.constants.fusion_configs import CONFIDENCE_WEIGHTS, MAX_JOINT_MM
from pdse.utils.geometry.transforms import dot


def blend_orientation(a, b, wa, wb):
    length = math.hypot(*a)
    if not 0.9 <= length <= 1.1:
        return b
    a = tuple(value / length for value in a)
    if not any(b):
        return a
    # q and -q encode the same rotation. Avoid interpolating incompatible axes.
    similarity = dot(a, b)
    if abs(similarity) < math.cos(math.pi / 4):
        return b if wb > wa else a
    signed = wb if similarity >= 0 else -wb
    q = tuple(wa * x + signed * y for x, y in zip(a, b))
    norm = math.hypot(*q)
    return tuple(value / norm for value in q)


def combine_joint(match: Match, index: int) -> None:
    left, right = match.a.joints[index], match.b.joints[index]
    wa, wb = CONFIDENCE_WEIGHTS[left.confidence], CONFIDENCE_WEIGHTS[right.confidence]
    if not wb:
        return
    if not wa:
        match.set_joint(index, right, "b")
    elif math.dist(left.position_mm, right.position_mm) > MAX_JOINT_MM:
        match.report["rejected_joints"].append(index)
    else:
        position = tuple((wa * x + wb * y) / (wa + wb) for x, y in zip(left.position_mm, right.position_mm))
        orientation = blend_orientation(left.orientation_wxyz, right.orientation_wxyz, wa, wb)
        match.set_joint(index, Joint(position, orientation, max(left.confidence, right.confidence)), "both")


class ConfidenceFusion:
    step = "confidence_weighted_fusion"
    temporal_step = None

    def apply(self, track: Sequence[Match]) -> None:
        for match in track:
            for index in range(len(match.joints)):
                combine_joint(match, index)
