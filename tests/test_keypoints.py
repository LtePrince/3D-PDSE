import ctypes as ct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.inputs.cameras.femto_bolt import FemtoBoltCamera
from pdse.inference.keypoints.rgbd.k4abt import JOINT_NAMES, K4ABTModel
from pdse.types.calibration import Calibration
from pdse.types.config import K4ABTConfig
from pdse.types.frames import Image, RGBDFrame
from pdse.utils.adapters.k4a._native import NativeLibrary, SourceAdapter, _ImageView
from pdse.utils.adapters.k4a.body_tracking import BodyTracker


def depth_frame(frame_id=0):
    return RGBDFrame(frame_id, 1000 + frame_id, depth=Image(
        b"\x01\x00", 1, 1, 2, "DEPTH16", 1000 + frame_id,
    ))


class FakeTracker:
    version = "1.1.2"

    def __init__(self, *args):
        self.closed = False
        self.calls = 0
        self.timestamp_offset = 0

    def predict(self, frame):
        self.calls += 1
        return {
            "timestamp_usec": frame.depth.timestamp_usec + self.timestamp_offset,
            "body_index_map": Image(b"\x00", 1, 1, 1, "CUSTOM8", frame.depth.timestamp_usec),
            "bodies": [{"body_id": 7, "joints": [
                {"position": [1.0, 2.0, 3.0], "orientation": [1.0, 0.0, 0.0, 0.0],
                 "confidence": 0 if i == 0 else 2}
                for i in range(len(JOINT_NAMES))
            ]}],
        }

    def close(self):
        self.closed = True


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model_path = Path(self.directory.name) / "model.onnx"
        self.model_path.touch()
        self.calibration = Calibration('{}', "NFOV_UNBINNED", "720p")
        self.config = K4ABTConfig(model_path=self.model_path)

    @patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", FakeTracker)
    def test_confidence_is_preserved_and_not_treated_as_visibility(self):
        with K4ABTModel(self.calibration, self.config) as model:
            tracker = model._tracker
            prediction = model.predict(depth_frame())
            self.assertEqual(prediction.body_index_map.data, b"\x00")
            result = prediction.to_dict()
            self.assertNotIn("body_index_map", result)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["bodies"][0]["joint_confidences"], [0] + [2] * 31)
            self.assertEqual(result["bodies"][0]["joint_validity"], [False] + [True] * 31)
            self.assertEqual(model.metadata["visibility"], "not_provided_by_model")
        self.assertTrue(tracker.closed)

    @patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", FakeTracker)
    def test_missing_depth_keeps_frame_without_invoking_tracker(self):
        with K4ABTModel(self.calibration, self.config) as model:
            model.predict(depth_frame())
            result = model.predict(RGBDFrame(4, 1234))
            self.assertEqual(result.frame.frame_id, 4)
            self.assertEqual(result.status, "missing_depth")
            self.assertEqual(model._tracker.calls, 1)
            self.assertIsNone(result.body_index_map)

    @patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", FakeTracker)
    def test_mismatched_result_timestamp_is_rejected(self):
        with K4ABTModel(self.calibration, self.config) as model:
            model._tracker.timestamp_offset = 1
            with self.assertRaisesRegex(RuntimeError, "timestamp"):
                model.predict(depth_frame())


class TrackerCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tracker = BodyTracker.__new__(BodyTracker)
        self.tracker._handle = 1
        self.tracker._native = Mock()
        self.tracker._native.read_json.return_value = {"timestamp_usec": 100, "bodies": []}
        self.tracker._native.body_index_map.return_value = None
        self.depth = Image(b"\x01\x00", 1, 1, 2, "DEPTH16", 100)
        self.infrared = Image(b"\x02\x00", 1, 1, 2, "IR16", 101)

    def test_depth_and_infrared_buffers_and_timestamps_reach_native_tracker(self):
        self.tracker.predict(RGBDFrame(0, 100, depth=self.depth, infrared=self.infrared))
        self.tracker._native.lib.pdse_tracker_predict.assert_called_once_with(
            1, self.depth.data, 2, 1, 1, 2, 100, self.infrared.data, 2, 2, 101,
        )

    def test_missing_infrared_is_rejected_before_enqueue(self):
        with self.assertRaisesRegex(ValueError, "IR16"):
            self.tracker.predict(RGBDFrame(0, 100, depth=self.depth))
        self.tracker._native.lib.pdse_tracker_predict.assert_not_called()

    def test_infrared_dimensions_must_match_depth(self):
        infrared = Image(b"\x00" * 4, 2, 1, 4, "IR16", 100)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.tracker.predict(RGBDFrame(0, 100, depth=self.depth, infrared=infrared))
        self.tracker._native.lib.pdse_tracker_predict.assert_not_called()


class NativeImageOwnershipTests(unittest.TestCase):
    def test_body_index_image_is_copied_and_unavailable_result_does_not_reuse_it(self):
        buffer = ct.create_string_buffer(b"\x00", 1)
        available = True

        class Functions:
            def pdse_tracker_body_index_map(self, handle, view_pointer):
                if not available:
                    return 0
                view = ct.cast(view_pointer, ct.POINTER(_ImageView)).contents
                view.data, view.size = ct.addressof(buffer), 1
                view.width = view.height = view.stride = 1
                view.format, view.timestamp_usec = 6, 1000
                return 1

        native = NativeLibrary.__new__(NativeLibrary)
        native.lib = Functions()
        image = native.body_index_map(1, depth_frame().depth)
        buffer[0] = b"\xff"
        self.assertEqual(image.data, b"\x00")
        self.assertEqual(image.format, "CUSTOM8")
        available = False
        self.assertIsNone(native.body_index_map(1, depth_frame().depth))
        available = True
        with self.assertRaisesRegex(RuntimeError, "submitted depth"):
            native.body_index_map(1, depth_frame(1).depth)

    def test_images_are_copied_before_native_capture_changes(self):
        buffer = ct.create_string_buffer(b"\x10\x00", 2)

        class Functions:
            def pdse_source_read(self, handle, timeout):
                return 1

            def pdse_source_image(self, handle, kind, view_pointer):
                if kind != 1:
                    return 0
                view = ct.cast(view_pointer, ct.POINTER(_ImageView)).contents
                view.data = ct.addressof(buffer)
                view.size = 2
                view.width = view.height = 1
                view.stride = 2
                view.format = 4
                view.timestamp_usec = 123
                return 1

        class Native:
            lib = Functions()

        adapter = SourceAdapter.__new__(SourceAdapter)
        adapter._native, adapter._handle = Native(), 1
        frame = adapter.read(5, 100)
        buffer[0] = b"\x20"
        self.assertEqual(frame.depth.data, b"\x10\x00")
        self.assertEqual(frame.timestamp_usec, 123)
        self.assertEqual(frame.frame_id, 5)

    def test_camera_timeout_is_not_interpreted_as_eof(self):
        class Functions:
            def pdse_source_read(self, handle, timeout):
                return 2

        class Native:
            lib = Functions()

        adapter = SourceAdapter.__new__(SourceAdapter)
        adapter._native, adapter._handle = Native(), 1
        with self.assertRaises(TimeoutError):
            adapter.read(0, 100)


class CameraTests(unittest.TestCase):
    def test_factory_returns_explicit_camera_without_opening_sdk(self):
        camera = create_camera(CameraConfig())
        self.assertIsInstance(camera, FemtoBoltCamera)
        with self.assertRaisesRegex(RuntimeError, "not open"):
            camera.read()

    def test_invalid_mode_and_stream_settings_are_rejected(self):
        for kwargs in ({"mode": "depth-only"}, {"fps": 60}, {"color_resolution": "4k"},
                       {"driver": "unimplemented"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CameraConfig(**kwargs)

    def test_wide_depth_modes_validate_frame_rate_before_opening_camera(self):
        for mode, rates in (("WFOV_2X2BINNED", (5, 15, 30)), ("WFOV_UNBINNED", (5, 15))):
            for fps in rates:
                with self.subTest(mode=mode, fps=fps):
                    camera = create_camera(CameraConfig(depth_mode=mode, fps=fps))
                    self.assertEqual(camera.config.depth_mode, mode)
                    self.assertEqual(camera.config.fps, fps)
        with self.assertRaisesRegex(ValueError, "WFOV_UNBINNED supports only 5 or 15 FPS"):
            CameraConfig(depth_mode="WFOV_UNBINNED", fps=30)
        # RGB-only capture does not start the depth sensor.
        CameraConfig(mode="rgb", depth_mode="WFOV_UNBINNED", fps=30)

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_camera_closes_on_client_exception(self, sensor):
        camera = create_camera(CameraConfig(mode="rgb", serial_number="example"))
        with self.assertRaisesRegex(RuntimeError, "client"):
            with camera:
                self.assertEqual(sensor.call_args[0][0]["mode"], "rgb")
                raise RuntimeError("client failed")
        sensor.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
