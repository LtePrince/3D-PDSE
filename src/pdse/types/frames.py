"""Owned image bytes and capture timestamps shared by files and cameras."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Image:
    data: bytes = field(repr=False)
    width: int
    height: int
    stride_bytes: int
    format: str
    timestamp_usec: int

    def metadata(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "stride_bytes": self.stride_bytes,
            "format": self.format,
            "timestamp_usec": self.timestamp_usec,
        }


@dataclass(frozen=True)
class RGBDFrame:
    frame_id: int
    timestamp_usec: int
    color: Optional[Image] = None
    depth: Optional[Image] = None
    infrared: Optional[Image] = None

    def image_metadata(self) -> dict:
        return {
            name: image.metadata() if image is not None else None
            for name, image in (
                ("color", self.color), ("depth", self.depth), ("infrared", self.infrared)
            )
        }
