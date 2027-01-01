"""Select one SKEL fitting strategy and publish exactly one final result."""

from pathlib import Path
from typing import Dict, Optional

from pdse.pipeline.fitting.base import FittingInputs, SkeletonFittingStrategy
from pdse.pipeline.fitting.keypoints import KeypointFitting
from pdse.pipeline.fitting.local_point_cloud import LocalPointCloudFitting
from pdse.pipeline.keypoints_to_skeleton import prepare_observation
from pdse.types.config import DEFAULT_SKEL_FIT_STRATEGY, SKELConfig, SKELFitStrategy
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.storage.skeleton import read_keypoints, write_skeleton_result


_STRATEGIES: Dict[str, SkeletonFittingStrategy] = {
    "keypoints": KeypointFitting(),
    "local_point_cloud": LocalPointCloudFitting(),
}


def fit_skeleton(keypoints_path: Path, output_dir: Path, config: SKELConfig, *,
                 frame_id: Optional[int] = None, body_id: Optional[int] = None,
                 fit_strategy: SKELFitStrategy = DEFAULT_SKEL_FIT_STRATEGY,
                 resource_root: Optional[Path] = None) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("Skeleton output already exists: {}".format(output_dir))
    if fit_strategy not in _STRATEGIES:
        raise SkeletonFitError("invalid_input", "Unsupported SKEL fit strategy: " + str(fit_strategy))
    data, digest = read_keypoints(keypoints_path)
    observation, constraints, provenance = prepare_observation(
        data, digest, keypoints_path, frame_id, body_id, fit_strategy)
    inputs = FittingInputs(config, Path(keypoints_path), resource_root, data, observation, constraints)
    result = _STRATEGIES[fit_strategy].fit(inputs)
    return write_skeleton_result(output_dir, result, provenance)
