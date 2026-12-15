"""Bindings for PDSE's small C ABI, with native ownership kept in this package."""

import ctypes as ct
from ctypes.util import find_library
import json
import os
from pathlib import Path
from typing import Optional

from pdse.types.calibration import Calibration
from pdse.types.frames import Image, RGBDFrame


class _ImageView(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p), ("size", ct.c_size_t),
        ("width", ct.c_int), ("height", ct.c_int),
        ("stride", ct.c_int), ("format", ct.c_int),
        ("timestamp_usec", ct.c_uint64),
    ]


_FORMATS = {0: "MJPEG", 1: "NV12", 2: "YUY2", 3: "BGRA32", 4: "DEPTH16", 5: "IR16"}


class NativeLibrary:
    def __init__(self) -> None:
        configured = os.environ.get("PDSE_K4A_LIBRARY")
        checkout_library = Path(__file__).resolve().parents[5] / "build/lib/libpdse_k4a.so"
        path = configured or (str(checkout_library) if checkout_library.is_file() else find_library("pdse_k4a"))
        if not path:
            raise RuntimeError(
                "PDSE native adapter is not built. Run cmake -S . -B build -G Ninja, "
                "then cmake --build build; or set PDSE_K4A_LIBRARY to libpdse_k4a.so."
            )
        try:
            self.lib = ct.CDLL(path)
        except OSError as error:
            raise RuntimeError("Cannot load PDSE SDK adapter: {}".format(error)) from error
        signatures = {
            "pdse_abi_version": ([], ct.c_int),
            "pdse_last_error": ([], ct.c_char_p),
            "pdse_sdk_version": ([], ct.c_char_p),
            "pdse_recording_open": ([ct.c_char_p], ct.c_void_p),
            "pdse_camera_open": ([ct.c_char_p], ct.c_void_p),
            "pdse_camera_start_recording": ([ct.c_void_p, ct.c_char_p], ct.c_int),
            "pdse_camera_stop_recording": ([ct.c_void_p], ct.c_int),
            "pdse_source_metadata": ([ct.c_void_p], ct.c_char_p),
            "pdse_source_read": ([ct.c_void_p, ct.c_int], ct.c_int),
            "pdse_source_image": ([ct.c_void_p, ct.c_int, ct.POINTER(_ImageView)], ct.c_int),
            "pdse_source_close": ([ct.c_void_p], None),
            "pdse_tracker_create": ([ct.c_char_p] * 4, ct.c_void_p),
            "pdse_tracker_predict": ([ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.c_int,
                                      ct.c_int, ct.c_int, ct.c_uint64, ct.c_char_p, ct.c_size_t,
                                      ct.c_int, ct.c_uint64], ct.c_char_p),
            "pdse_tracker_close": ([ct.c_void_p], None),
        }
        for name, (arguments, result) in signatures.items():
            try:
                function = getattr(self.lib, name)
            except AttributeError as error:
                raise RuntimeError("Incompatible PDSE native adapter; rebuild libpdse_k4a.so") from error
            function.argtypes = arguments
            function.restype = result
        if self.lib.pdse_abi_version() != 3:
            raise RuntimeError("PDSE native adapter ABI mismatch; rebuild the adapter")

    def error(self) -> RuntimeError:
        return RuntimeError(self.lib.pdse_last_error().decode("utf-8", errors="replace"))

    def bind_calibration(self):
        for name, arguments in (("pdse_camera_start_imu", [ct.c_void_p]),
                                ("pdse_camera_imu_samples", [ct.c_void_p]),
                                ("pdse_camera_point_cloud", [ct.c_void_p, ct.c_int])):
            try:
                function = getattr(self.lib, name)
            except AttributeError as error:
                raise RuntimeError("Calibration camera API is not built; rebuild the pdse_k4a target") from error
            function.argtypes = arguments
            function.restype = ct.c_char_p

    def bind_masks(self):
        try:
            function = self.lib.pdse_tracker_body_index_map
        except AttributeError as error:
            raise RuntimeError("Body-mask API is not built; rebuild the pdse_k4a target") from error
        function.argtypes = [ct.c_void_p, ct.POINTER(_ImageView)]
        function.restype = ct.c_int

    def bind_geometry(self):
        signatures = {
            "pdse_projection_create": ([ct.c_char_p] * 3, ct.c_void_p),
            "pdse_projection_depth_to_xyz": ([ct.c_void_p, ct.c_char_p, ct.c_size_t,
                ct.c_int, ct.c_int, ct.c_int, ct.c_uint64, ct.POINTER(_ImageView)], ct.c_int),
            "pdse_projection_close": ([ct.c_void_p], None),
        }
        for name, (arguments, result) in signatures.items():
            try:
                function = getattr(self.lib, name)
            except AttributeError as error:
                raise RuntimeError("Offline point-cloud API is not built; rebuild the pdse_k4a target") from error
            function.argtypes, function.restype = arguments, result

    def body_index_map(self, handle, depth):
        view = _ImageView()
        status = self.lib.pdse_tracker_body_index_map(handle, ct.byref(view))
        if status < 0:
            raise self.error()
        if status == 0:
            return None
        if (not view.data or (view.width, view.height) != (depth.width, depth.height)
                or view.stride < view.width or view.size != view.stride * view.height
                or view.format != 6 or view.timestamp_usec != depth.timestamp_usec):
            raise RuntimeError("Body-index image does not match the submitted depth frame")
        return Image(ct.string_at(view.data, view.size), view.width, view.height,
                     view.stride, "CUSTOM8", view.timestamp_usec)

    def read_json(self, value) -> dict:
        if value is None:
            raise self.error()
        return json.loads(value)


class SourceAdapter:
    """Copy native images before the capture is released or replaced."""

    def __init__(self, native: NativeLibrary, handle) -> None:
        self._native = native
        self._handle = handle
        if not handle:
            raise native.error()
        try:
            self.metadata = native.read_json(native.lib.pdse_source_metadata(handle))
            self.calibration = Calibration(
                raw_json=self.metadata["raw_calibration"],
                depth_mode=self.metadata["depth_mode"],
                color_resolution=self.metadata["color_resolution"],
            )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._handle:
            self._native.lib.pdse_source_close(self._handle)
            self._handle = None

    def advance(self, timeout_ms: int) -> bool:
        """Advance one capture without copying image buffers. False means recording EOF."""
        if not self._handle:
            raise RuntimeError("Input is closed")
        status = self._native.lib.pdse_source_read(self._handle, timeout_ms)
        if status == 0:
            return False
        if status == 2:
            raise TimeoutError("Camera did not deliver a capture within {} ms".format(timeout_ms))
        if status != 1:
            raise self._native.error()
        return True

    def read(self, frame_id: int, timeout_ms: int) -> Optional[RGBDFrame]:
        if not self.advance(timeout_ms):
            return None
        images = []
        for kind in range(3):
            view = _ImageView()
            status = self._native.lib.pdse_source_image(self._handle, kind, ct.byref(view))
            if status < 0:
                raise self._native.error()
            images.append(None if status == 0 else Image(
                data=ct.string_at(view.data, view.size),
                width=view.width, height=view.height, stride_bytes=view.stride,
                format=_FORMATS.get(view.format, "SDK_FORMAT_{}".format(view.format)),
                timestamp_usec=view.timestamp_usec,
            ))
        color, depth, infrared = images
        timestamp_image = depth or color or infrared
        if timestamp_image is None:
            raise RuntimeError("SDK returned an empty capture at frame {}".format(frame_id))
        return RGBDFrame(frame_id, timestamp_image.timestamp_usec, color, depth, infrared)
