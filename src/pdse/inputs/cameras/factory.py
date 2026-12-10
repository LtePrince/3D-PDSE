"""One explicit camera dispatch; add other drivers only when implemented."""

from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.femto_bolt import FemtoBoltCamera


def create_camera(config: CameraConfig) -> FemtoBoltCamera:
    if config.driver != "femto_bolt":
        raise ValueError("Unsupported camera driver: {}".format(config.driver))
    return FemtoBoltCamera(config)
