"""Portable calibration metadata; no native SDK handles cross this boundary."""

from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class Calibration:
    raw_json: str
    depth_mode: str
    color_resolution: str
    format: str = "k4a-json"

    @property
    def identifier(self) -> str:
        payload = json.dumps(
            [self.format, self.raw_json, self.depth_mode, self.color_resolution],
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "id": self.identifier,
            "format": self.format,
            "depth_mode": self.depth_mode,
            "color_resolution": self.color_resolution,
            "raw_calibration": json.loads(self.raw_json),
        }
