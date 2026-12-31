"""Femto Bolt RGB/RGBD input; no inference, queues, or real-time scheduling."""

from dataclasses import asdict

from pdse.inputs.cameras.config import CameraConfig
from pdse.utils.adapters.k4a.sensor import Sensor


class FemtoBoltCamera:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._adapter = None
        self._frame_id = 0

    def __enter__(self):
        if self._adapter is not None:
            raise RuntimeError("Camera is already open")
        settings = asdict(self.config)
        settings["serial_number"] = self.config.serial_number or ""
        self._adapter = Sensor(settings)
        self._frame_id = 0
        return self

    @property
    def calibration(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        return self._adapter.calibration

    @property
    def serial_number(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        return self._adapter.metadata["serial_number"]

    def read(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        frame = self._adapter.read(self._frame_id, self.config.timeout_ms)
        if frame is not None:
            self._frame_id += 1
        return frame

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None

    def start_recording(self, path) -> None:
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        self._adapter.start_recording(path)

    def stop_recording(self) -> None:
        if self._adapter is not None:
            self._adapter.stop_recording()

    def start_imu(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        return self._adapter.start_imu()

    def read_imu(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        return self._adapter.read_imu()

    def point_cloud(self):
        if self._adapter is None:
            raise RuntimeError("Camera is not open")
        return self._adapter.point_cloud()

    def __exit__(self, *_):
        self.close()
