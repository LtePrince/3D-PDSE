"""Explicit capture settings for the implemented Femto Bolt input."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CameraConfig:
    driver: str = "femto_bolt"
    device_index: int = 0
    serial_number: Optional[str] = None
    mode: str = "rgbd"
    color_resolution: str = "720p"
    depth_mode: str = "NFOV_UNBINNED"
    fps: int = 15
    timeout_ms: int = 5000

    def __post_init__(self) -> None:
        if self.driver != "femto_bolt":
            raise ValueError("Only the femto_bolt camera driver is implemented")
        if self.device_index < 0 or self.timeout_ms <= 0:
            raise ValueError("Device index must be nonnegative and timeout must be positive")
        if self.mode not in ("rgb", "rgbd"):
            raise ValueError("Camera mode must be rgb or rgbd")
        if self.color_resolution not in ("720p", "1080p"):
            raise ValueError("This minimal camera input supports 720p and 1080p color")
        if self.depth_mode not in ("NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED"):
            raise ValueError("Unsupported Femto Bolt depth mode")
        if self.fps not in (5, 15, 30):
            raise ValueError("Frame rate must be 5, 15 or 30")
        if self.mode == "rgbd" and self.depth_mode == "WFOV_UNBINNED" and self.fps == 30:
            raise ValueError("WFOV_UNBINNED supports only 5 or 15 FPS")
