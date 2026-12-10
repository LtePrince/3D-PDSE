"""K4ABT tracker lifecycle and depth and infrared capture submission."""

import json

from pdse.types.calibration import Calibration
from pdse.types.config import K4ABTConfig
from pdse.types.frames import RGBDFrame
from pdse.utils.adapters.k4a._native import NativeLibrary


class BodyTracker:
    def __init__(self, calibration: Calibration, config: K4ABTConfig) -> None:
        self._native = NativeLibrary()
        self._native.bind_masks()
        self._handle = None
        options = {
            "device": config.device, "model_path": str(config.model_path.resolve()),
            "gpu_device_id": config.gpu_device_id, "timeout_ms": config.timeout_ms,
        }
        self._handle = self._native.lib.pdse_tracker_create(
            calibration.raw_json.encode(), calibration.depth_mode.encode(),
            calibration.color_resolution.encode(), json.dumps(options).encode(),
        )
        if not self._handle:
            raise self._native.error()

    @property
    def version(self) -> str:
        return self._native.lib.pdse_sdk_version().decode()

    def predict(self, frame: RGBDFrame) -> dict:
        if not self._handle:
            raise RuntimeError("Body tracker is closed")
        depth, infrared = frame.depth, frame.infrared
        if depth is None or depth.format != "DEPTH16":
            raise ValueError("K4ABT requires a DEPTH16 image")
        if infrared is None:
            raise ValueError("K4ABT requires the recorded IR16 image alongside depth")
        if infrared.format != "IR16":
            raise ValueError("K4ABT requires an IR16 infrared image")
        if (infrared.width, infrared.height) != (depth.width, depth.height):
            raise ValueError("Infrared dimensions must match the depth image")
        result = self._native.read_json(self._native.lib.pdse_tracker_predict(
            self._handle, depth.data, len(depth.data), depth.width, depth.height,
            depth.stride_bytes, depth.timestamp_usec,
            infrared.data, len(infrared.data), infrared.stride_bytes, infrared.timestamp_usec,
        ))
        result["body_index_map"] = self._native.body_index_map(self._handle, depth)
        return result

    def close(self) -> None:
        if self._handle:
            self._native.lib.pdse_tracker_close(self._handle)
            self._handle = None
