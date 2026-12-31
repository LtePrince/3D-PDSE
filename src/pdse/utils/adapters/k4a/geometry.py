"""Offline camera geometry, independent of live cameras, IMU and body inference."""

import ctypes as ct

from pdse.types.calibration import Calibration
from pdse.types.frames import Image
from pdse.utils.adapters.k4a._native import NativeLibrary, _ImageView


def color_geometry(calibration: Calibration) -> dict:
    """Decode the mode-specific RGB lens and depth-to-RGB transform without opening hardware."""
    native = NativeLibrary()
    try:
        function = native.lib.pdse_color_geometry
    except AttributeError as error:
        raise RuntimeError("Color geometry API is not built; rebuild the pdse_k4a target") from error
    function.argtypes = [ct.c_char_p] * 3
    function.restype = ct.c_char_p
    return native.read_json(function(calibration.raw_json.encode(), calibration.depth_mode.encode(),
                                     calibration.color_resolution.encode()))


class DepthProjector:
    def __init__(self, calibration):
        self._native = NativeLibrary()
        self._native.bind_geometry()
        self._handle = self._native.lib.pdse_projection_create(
            calibration.raw_json.encode(), calibration.depth_mode.encode(),
            calibration.color_resolution.encode())
        if not self._handle:
            raise self._native.error()

    def project(self, depth):
        if not self._handle:
            raise RuntimeError("Depth projection is closed")
        if (depth.format != "DEPTH16" or depth.width <= 0 or depth.height <= 0
                or depth.stride_bytes < depth.width * 2
                or len(depth.data) != depth.stride_bytes * depth.height):
            raise ValueError("Projection requires a complete DEPTH16 image")
        view = _ImageView()
        status = self._native.lib.pdse_projection_depth_to_xyz(
            self._handle, depth.data, len(depth.data), depth.width, depth.height,
            depth.stride_bytes, depth.timestamp_usec, ct.byref(view))
        if status != 0:
            raise self._native.error()
        if (not view.data or (view.width, view.height) != (depth.width, depth.height)
                or view.stride < view.width * 6 or view.size != view.stride * view.height
                or view.timestamp_usec != depth.timestamp_usec):
            raise RuntimeError("SDK returned an invalid organized XYZ image")
        return Image(ct.string_at(view.data, view.size), view.width, view.height,
                     view.stride, "XYZ16", view.timestamp_usec)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self._handle:
            self._native.lib.pdse_projection_close(self._handle)
            self._handle = None
