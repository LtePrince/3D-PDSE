"""Model results, including the SDK's ordinal confidence, not a probability."""

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Tuple


class JointConfidence(IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass(frozen=True)
class Joint:
    position_mm: Tuple[float, float, float]
    orientation_wxyz: Tuple[float, float, float, float]
    confidence: JointConfidence

    def __post_init__(self) -> None:
        if len(self.position_mm) != 3 or len(self.orientation_wxyz) != 4:
            raise ValueError("A joint requires XYZ position and WXYZ quaternion")
        try:
            finite = all(math.isfinite(x) for x in self.position_mm + self.orientation_wxyz)
        except (TypeError, ValueError) as error:
            raise ValueError("Joint coordinates must be numeric") from error
        if not finite:
            raise ValueError("Joint coordinates must be finite")

    @property
    def valid(self) -> bool:
        return self.confidence != JointConfidence.NONE


@dataclass(frozen=True)
class Body:
    body_id: int
    joints: Tuple[Joint, ...]

    def to_dict(self) -> dict:
        return {
            "body_id": self.body_id,
            "joint_positions": [joint.position_mm for joint in self.joints],
            "joint_orientations": [joint.orientation_wxyz for joint in self.joints],
            "joint_confidences": [int(joint.confidence) for joint in self.joints],
            "joint_validity": [joint.valid for joint in self.joints],
        }
