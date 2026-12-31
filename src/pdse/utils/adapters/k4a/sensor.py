"""Native camera ownership; Orbbec library selection happens at process launch."""

import ctypes as ct
import json
import os

from pdse.utils.adapters.k4a._native import NativeLibrary, SourceAdapter


def camera_devices() -> dict:
    native = NativeLibrary()
    try:
        discover = native.lib.pdse_camera_devices
    except AttributeError as error:
        raise RuntimeError("Camera discovery is unavailable. Rebuild the pdse_k4a target.") from error
    discover.argtypes = []
    discover.restype = ct.c_char_p
    return native.read_json(discover())


class Sensor(SourceAdapter):
    def __init__(self, config: dict) -> None:
        native = NativeLibrary()
        settings = json.dumps(config).encode()
        super().__init__(native, native.lib.pdse_camera_open(settings))
        # Older ABI 3 bridges silently ignore new JSON keys and start standalone.
        if config.get("wired_sync_mode", "standalone") != "standalone":
            if any(self.metadata.get(key) != config[key] for key in (
                    "wired_sync_mode", "subordinate_delay_off_master_usec")):
                self.close()
                raise RuntimeError("Native bridge did not configure wired sync; rebuild the pdse_k4a target")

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
