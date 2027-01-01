"""Refine the direct fit in memory before evaluating either export mesh."""

from functools import partial

from pdse.pipeline import keypoints_to_skeleton
from pdse.pipeline.fitting.base import FittingInputs
from pdse.pipeline.skel_surface_optimization import refine_surface
from pdse.types.skeleton import SkeletonFit
from pdse.utils.geometry.floor_reference import matching_floor


class LocalPointCloudFitting:
    def fit(self, inputs: FittingInputs) -> SkeletonFit:
        from pdse.inputs.human_point_cloud import load_human_clouds

        obs = inputs.observation
        clouds = load_human_clouds(inputs.keypoints_path, inputs.data, obs, root=inputs.resource_root)
        frame = next(row for row in inputs.data["frames"] if row["frame_id"] == obs.frame_id)
        matches = frame.get("association", {}).get("bodies", [])
        match = next((row for row in matches if row.get("body_id_a") == obs.body_id), {})
        floor = matching_floor(inputs.data.get("floor_calibration"), inputs.data)
        refinement = partial(refine_surface, clouds=clouds, floor=floor,
                             uncertain=match.get("uncertain_chains", ()))
        return keypoints_to_skeleton.fit_observation(inputs.config, obs, inputs.constraints, refine=refinement)
