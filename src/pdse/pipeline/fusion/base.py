"""Contract for one continuous sequence of matched SDK bodies."""

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence

from pdse.types.keypoints import Body, Joint


@dataclass
class Match:
    """Both inputs are immutable and expressed in A. Only the output and diagnostics change."""

    timestamp_usec: int
    a: Body
    b: Body
    report: dict
    joints: List[Joint] = field(init=False)

    def __post_init__(self):
        self.joints = list(self.a.joints)

    def set_joint(self, index: int, joint: Joint, source: str) -> None:
        self.joints[index] = joint
        self.report["joint_sources"][index] = source if joint.valid else "none"


class BodyFusion(Protocol):
    step: str
    temporal_step: Optional[str]

    def apply(self, track: Sequence[Match]) -> None:
        """Populate the output joints and source reports of one person. Photos have length one."""
        ...
