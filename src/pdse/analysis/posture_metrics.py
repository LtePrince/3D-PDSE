"""Interchangeable standing posture measurements in depth-camera millimetres."""

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Protocol, Tuple

from pdse.types.skeleton import Point3
from pdse.utils.constants import error
from pdse.utils.constants.analysis_configs import HEAD, HIPS, LENGTH_EPSILON_MM, SHOULDERS
from pdse.utils.geometry.transforms import cross, dot, unit


class MetricUnavailable(ValueError):
    """A single measurement lacks sufficient evidence or valid geometry."""


def _difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


@dataclass(frozen=True)
class PostureFrame:
    joints: Mapping[str, Point3]
    floor_normal: Optional[Point3]
    head_aligned: bool
    floor_error: Optional[str] = None

    @property
    def up(self) -> Point3:
        """Only strategies using the vertical reference require a valid floor."""
        if self.floor_normal is None:
            raise MetricUnavailable(self.floor_error or error.MISSING_FLOOR)
        return self.floor_normal

    def midpoint(self, pair):
        left, right = (self.joints[name] for name in pair)
        return tuple((a + b) / 2 for a, b in zip(left, right))

    def bilateral(self, pair):
        """Separate the signed height difference from the horizontal baseline."""
        left, right = (self.joints[name] for name in pair)
        delta = _difference(left, right)
        height = dot(delta, self.up)
        horizontal = _difference(delta, (height * v for v in self.up))
        if math.hypot(*horizontal) <= LENGTH_EPSILON_MM:
            raise MetricUnavailable(error.DEGENERATE_GEOMETRY)
        return height, horizontal

    def trunk_axes(self):
        # Use hip heading only. Levelling the full hip line would erase its tilt.
        _, hips = self.bilateral(HIPS)
        _, shoulders = self.bilateral(SHOULDERS)
        trunk = _difference(self.midpoint(SHOULDERS), self.midpoint(HIPS))
        if dot(hips, shoulders) <= 0 or dot(trunk, self.up) <= LENGTH_EPSILON_MM:
            raise MetricUnavailable(error.DEGENERATE_GEOMETRY)
        left = unit(hips)
        return trunk, left, cross(left, self.up)


class PostureStrategy(Protocol):
    """A strategy declares its SKEL inputs and returns signed values with unit suffixes."""

    @property
    def key(self) -> str:
        ...

    @property
    def joints(self) -> Tuple[str, ...]:
        ...

    def measure(self, frame: PostureFrame) -> Dict[str, float]:
        ...


@dataclass(frozen=True)
class BilateralLine:
    """Elevation of the line from right to left relative to the horizontal plane."""

    key: str
    joints: Tuple[str, str]

    def measure(self, frame: PostureFrame) -> Dict[str, float]:
        height, horizontal = frame.bilateral(self.joints)
        return {"left_minus_right_mm": height,
                "tilt_deg": math.degrees(math.atan2(height, math.hypot(*horizontal)))}


class TrunkLean:
    """Hip midpoint to shoulder midpoint, projected into the subject's two vertical planes."""

    key = "trunk"
    joints = HIPS + SHOULDERS

    def measure(self, frame: PostureFrame) -> Dict[str, float]:
        trunk, left, forward = frame.trunk_axes()
        height = dot(trunk, frame.up)
        return {"left_lean_deg": math.degrees(math.atan2(dot(trunk, left), height)),
                "forward_lean_deg": math.degrees(math.atan2(dot(trunk, forward), height))}


class HeadOffset:
    """Forward displacement of the fitted head centre relative to the shoulder midpoint."""

    key = "head"
    joints = HIPS + SHOULDERS + (HEAD,)

    def measure(self, frame: PostureFrame) -> Dict[str, float]:
        if not frame.head_aligned:
            raise MetricUnavailable(error.MISSING_HEAD_ALIGNMENT)
        _, _, forward = frame.trunk_axes()
        delta = _difference(frame.joints[HEAD], frame.midpoint(SHOULDERS))
        return {"forward_offset_mm": dot(delta, forward)}


DEFAULT_STRATEGIES = (
    BilateralLine("shoulders", SHOULDERS),
    BilateralLine("hips", HIPS),
    TrunkLean(),
    HeadOffset(),
)
