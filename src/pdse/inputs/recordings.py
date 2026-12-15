"""Sequential RGBD MKV playback, independent of inference."""

from pathlib import Path

from pdse.utils.adapters.k4a.playback import Playback


class RGBDRecording:
    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self._adapter = None
        self._frame_id = 0

    def __enter__(self):
        if self._adapter is not None:
            raise RuntimeError("Recording is already open")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._adapter = Playback(self.path)
        self._frame_id = 0
        return self

    @property
    def calibration(self):
        if self._adapter is None:
            raise RuntimeError("Recording is not open")
        return self._adapter.calibration

    def read(self):
        return self.read_at(self._frame_id)

    def read_at(self, frame_id: int):
        """Read a capture by its forward-only index, counting even captures without depth."""
        if self._adapter is None:
            raise RuntimeError("Recording is not open")
        if type(frame_id) is not int or frame_id < self._frame_id:
            raise ValueError("Expected a capture ID at or after the current position")
        while self._frame_id < frame_id:
            if not self._adapter.advance(0):
                return None
            self._frame_id += 1
        frame = self._adapter.read(self._frame_id, 0)
        if frame is not None:
            self._frame_id += 1
        return frame

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None

    def __exit__(self, *_):
        self.close()
