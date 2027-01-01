"""Load just the selected person's measured surface, independently of SKEL weights."""

from pdse.inputs.human_point_cloud import load_human_clouds
from pdse.pipeline.keypoints_to_skeleton import select_observation
from pdse.utils.geometry.point_cloud import preview_points
from pdse.utils.storage.skeleton import read_keypoints


def preview_clouds(library, path, digest, frame_id, body_id):
    source = library.validate_path(library.root / path)
    data, digest = read_keypoints(source, digest)
    observation = select_observation(data, frame_id=frame_id, body_id=body_id)
    clouds = load_human_clouds(source, data, observation, root=library.root)
    return {
        "frame_id": frame_id, "body_id": body_id, "timestamp_usec": observation.timestamp_usec,
        "keypoints_sha256": digest,
        "views": {side: {"frame_id": view.frame_id, "body_id": view.body_id,
                         "timestamp_usec": view.timestamp_usec, "points_mm": preview_points(view)}
                  for side, view in clouds.items()},
    }
