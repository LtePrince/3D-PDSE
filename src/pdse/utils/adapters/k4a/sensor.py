"""Native camera ownership; Orbbec library selection happens at process launch."""

import json
import os

from pdse.utils.adapters.k4a._native import NativeLibrary, SourceAdapter


class Sensor(SourceAdapter):
    def __init__(self, config: dict) -> None:
        native = NativeLibrary()
        settings = json.dumps(config).encode()
        super().__init__(native, native.lib.pdse_camera_open(settings))

    def start_recording(self, path) -> None:
        if not self._handle:
            raise RuntimeError("Camera is not open")
        if self._native.lib.pdse_camera_start_recording(self._handle, os.fsencode(path)) != 0:
            raise self._native.error()

    def stop_recording(self) -> None:
        if self._handle and self._native.lib.pdse_camera_stop_recording(self._handle) != 0:
            raise self._native.error()

    def start_imu(self):
        self._native.bind_calibration()
        return self._native.read_json(self._native.lib.pdse_camera_start_imu(self._handle))

    def read_imu(self):
        return self._native.read_json(self._native.lib.pdse_camera_imu_samples(self._handle))

    def point_cloud(self):
        return self._native.read_json(self._native.lib.pdse_camera_point_cloud(self._handle, 4))
