"""Shared data for a single fit. Keep RGBD and mesh buffers out of the saved provenance."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Tuple

from pdse.types.config import SKELConfig
from pdse.types.skeleton import JointConstraint, SkeletonFit, SkeletonObservation


@dataclass(frozen=True)
class FittingInputs:
    config: SKELConfig
    keypoints_path: Path
    resource_root: Optional[Path]
    data: dict
    observation: SkeletonObservation
    constraints: Tuple[JointConstraint, ...]


class SkeletonFittingStrategy(Protocol):
    def fit(self, inputs: FittingInputs) -> SkeletonFit:
        ...
