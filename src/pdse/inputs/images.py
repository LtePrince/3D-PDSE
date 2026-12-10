"""Static RGBD photo groups expose the same frame interface as recordings."""

from pdse.utils.storage.photos import read_photo


class RGBDPhoto:
    def __init__(self, path):
        self.path = path
        self._frame = None
        self.calibration = None

    def __enter__(self):
        self._frame, self.calibration = read_photo(self.path)
        return self

    def read(self):
        frame, self._frame = self._frame, None
        return frame

    def __exit__(self, *_):
        self._frame = None
