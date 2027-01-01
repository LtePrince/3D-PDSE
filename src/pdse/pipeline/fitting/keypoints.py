"""Direct fit from the original or fused SDK observation."""

from pdse.pipeline import keypoints_to_skeleton
from pdse.pipeline.fitting.base import FittingInputs
from pdse.types.skeleton import SkeletonFit


class KeypointFitting:
    def fit(self, inputs: FittingInputs) -> SkeletonFit:
        return keypoints_to_skeleton.fit_observation(inputs.config, inputs.observation, inputs.constraints)
