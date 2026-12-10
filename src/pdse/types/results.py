"""Frame-level results with explicit detection and missing-input states."""

from dataclasses import dataclass
from typing import Optional, Tuple

from pdse.types.frames import Image, RGBDFrame
from pdse.types.keypoints import Body


@dataclass(frozen=True)
class KeypointResult:
    frame: RGBDFrame
    bodies: Tuple[Body, ...]
    status: str
    processing_ms: float
    body_index_map: Optional[Image] = None

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame.frame_id,
            "timestamp_usec": self.frame.timestamp_usec,
            "status": self.status,
            "num_bodies": len(self.bodies),
            "bodies": [body.to_dict() for body in self.bodies],
            "images": self.frame.image_metadata(),
            "processing_ms": self.processing_ms,
        }
