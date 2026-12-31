"""Wired RGBD acquisition with deterministic streams and no camera SDK dependency."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.inputs.cameras.rig import preview_pairs, synchronized_pairs
from pdse.runtime.rig_capture import photograph_pairs
from pdse.types.calibration import Calibration
from pdse.types.frames import Image, RGBDFrame
from pdse.utils.adapters.k4a.sensor import Sensor
from pdse.utils.storage.photos import read_photo
from pdse.utils.processing.rig_timing import pair_skew


def frame(timestamp, tag=b"a", color_delta=0):
    return RGBDFrame(5, timestamp,
                     Image(b"\xff\xd8" + tag + b"\xff\xd9", 2, 2, 0, "MJPEG", timestamp + color_delta),
                     Image(b"\x00\x02" * 4, 2, 2, 4, "DEPTH16", timestamp),
                     Image(b"\x01\x02" * 4, 2, 2, 4, "IR16", timestamp))


class RigCaptureTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.rig = RigCaptureConfig()
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.output = Path(root.name) / "paired"
        self.preview = Path(root.name) / "preview.jpg"

    def test_rig_configuration_rejects_unsafe_or_ambiguous_settings(self):
        for settings in ({"master_index": 1}, {"subordinate_index": -1}, {"master_index": 256},
                         {"master_serial": "A"}, {"subordinate_serial": "B"},
                         {"master_serial": "A", "subordinate_serial": "A"},
                         {"master_serial": "A", "subordinate_serial": "B\x00C"},
                         {"offset_us": 159}, {"offset_us": 1001}, {"tolerance_us": True},
                         {"tolerance_us": 0}, {"tolerance_us": 5001}, {"exposure_us": 30001}, {"exposure_us": 8050}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RigCaptureConfig(**settings)
        with self.assertRaisesRegex(ValueError, "RGBD"):
            self.rig.cameras(CameraConfig(mode="rgb"))
        with self.assertRaisesRegex(ValueError, "wired sync"):
            CameraConfig(subordinate_delay_off_master_usec=160)

    @patch("pdse.utils.adapters.k4a.sensor.NativeLibrary")
    def test_outdated_native_adapter_cannot_silently_return_standalone_captures(self, backend):
        native = backend.return_value
        native.read_json.return_value = {"serial_number": "a", "raw_calibration": "{}",
                                        "depth_mode": "NFOV_UNBINNED", "color_resolution": "720p"}
        with self.assertRaisesRegex(RuntimeError, "rebuild"):
            Sensor(asdict(self.rig.cameras(CameraConfig())[1]))
        native.lib.pdse_source_close.assert_called_once_with(native.lib.pdse_camera_open.return_value)

    def test_match_by_depth_time_not_frame_number_and_drop_older_frames_on_both_sides(self):
        a, b = Mock(), Mock()
        a.read.side_effect = [TimeoutError(), frame(1000), frame(61000), frame(181000)]
        b.read.side_effect = [replace(frame(1160), infrared=None), frame(61186), frame(121160),
                              replace(frame(181150), frame_id=100)]
        pairs = synchronized_pairs(a, b, self.rig, self.stop)
        self.assertEqual(next(pairs)[2], 26)
        first, second, skew = next(pairs)
        self.assertEqual((first.timestamp_usec, second.frame_id, skew), (181000, 100, -10))

    def test_skew_and_missing_stream_timeout_instead_of_matching_nearest_frame(self):
        for b_frame in (TimeoutError(), frame(30000), frame(1160, color_delta=30000)):
            a, b = Mock(), Mock()
            a.read.return_value = frame(1000)
            b.read.side_effect = [b_frame]
            clock = iter([0, 0, 1, 11])
            with self.subTest(b=b_frame), self.assertRaisesRegex(RuntimeError, "No synchronized"):
                next(synchronized_pairs(a, b, self.rig, self.stop, lambda: next(clock)))

    def test_color_uses_subordinate_delay_and_cannot_be_one_frame_late_on_both_devices(self):
        self.assertEqual(pair_skew(10000, 10160, 8900, 9060, 160, 20, 15), 0)
        with self.assertRaisesRegex(ValueError, "color skew"):
            pair_skew(10000, 10160, 8900, 8900, 160, 20, 15)
        with self.assertRaisesRegex(ValueError, "half a frame"):
            pair_skew(10000, 10160, 43333, 43493, 160, 1000, 30)

    def test_non_monotonic_frames_cannot_be_reused_across_pairs(self):
        a, b = Mock(), Mock()
        a.read.return_value, b.read.return_value = frame(1000), frame(1160)
        pairs = synchronized_pairs(a, b, self.rig, self.stop)
        next(pairs)
        with self.assertRaisesRegex(RuntimeError, "did not advance"):
            next(pairs)

    def test_live_pairing_catches_up_after_either_camera_skips_one_frame(self):
        for lagging in ("A", "B"):
            with self.subTest(lagging=lagging):
                a, b = Mock(), Mock()
                a.read.side_effect = ([frame(1000)] if lagging == "A" else []) + [frame(67667)]
                b.read.side_effect = ([frame(1160)] if lagging == "B" else []) + [frame(67827)]
                first, second, skew = next(preview_pairs(a, b, self.rig, self.stop))
                self.assertEqual((first.timestamp_usec, second.timestamp_usec, skew), (67667, 67827, 0))

    def test_live_unpaired_images_are_not_reused_and_can_recover(self):
        a, b = Mock(), Mock()
        a.read.side_effect = [frame(1000), frame(67667), frame(134334), frame(201001)]
        b.read.side_effect = [frame(3160), frame(134494), frame(201161)]
        pairs = preview_pairs(a, b, self.rig, self.stop)
        first, second, skew = next(pairs)
        self.assertEqual((first.timestamp_usec, second.timestamp_usec, skew), (1000, 3160, None))
        first, second, skew = next(pairs)
        self.assertEqual((first.timestamp_usec, second.timestamp_usec, skew), (134334, 134494, 0))
        self.assertEqual(next(pairs)[2], 0)

    def test_persistent_clock_gap_never_holds_one_preview_indefinitely(self):
        a, b = Mock(), Mock()
        a.read.side_effect = [frame(1000), frame(67667), frame(134334), frame(201001)]
        b.read.side_effect = [frame(501160), frame(567827)]
        pairs = preview_pairs(a, b, self.rig, self.stop)
        for expected_a, expected_b in ((67667, 501160), (201001, 567827)):
            first, second, skew = next(pairs)
            self.assertEqual((first.timestamp_usec, second.timestamp_usec, skew), (expected_a, expected_b, None))

    def run_pair(self, sensor, second_read=None, serial_b="B"):
        a = Mock(metadata={"serial_number": "A"}, calibration=Calibration('{"id":1}', "NFOV_UNBINNED", "720p"))
        b = Mock(metadata={"serial_number": serial_b}, calibration=Calibration('{"id":2}', "NFOV_UNBINNED", "720p"))
        a.read.side_effect = [frame(10000), frame(80000)]
        b.read.side_effect = [frame(10179, b"b"), second_read]
        sensor.side_effect = [b, a]
        try:
            return photograph_pairs(CameraConfig(), self.rig, self.output, self.preview, 0, self.stop,
                                    count=2 if second_read else 1, warmup=0)
        finally:
            a.close.assert_called_once()
            b.close.assert_called_once()

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_subordinate_first_and_atomic_pair_contains_distinct_lossless_photos(self, sensor):
        self.assertEqual(self.run_pair(sensor), 1)
        b, a = [args[0][0] for args in sensor.call_args_list]
        self.assertEqual((a["wired_sync_mode"], b["wired_sync_mode"]), ("master", "subordinate"))
        self.assertEqual((a["device_index"], b["device_index"]), (0, 1))
        self.assertEqual((a["exposure_us"], b["exposure_us"]), (8000, 8000))
        self.assertEqual((a["subordinate_delay_off_master_usec"], b["subordinate_delay_off_master_usec"]), (0, 160))
        path = self.output / "0001"
        pair = json.loads((path / "pair.json").read_text())
        self.assertEqual(pair["schema_version"], "pdse.rig-pair.v1")
        self.assertNotIn("calibration_id", pair)
        self.assertEqual(pair["skew_us"], 19)
        for side, expected in (("a", frame(10000)), ("b", frame(10179, b"b"))):
            picture, calibration = read_photo(path / side)
            self.assertEqual(picture, expected)
            self.assertEqual(pair[side]["calibration_id"], calibration.identifier)
            self.assertEqual(pair[side]["serial_number"], side.upper())
            self.assertEqual(pair[side]["timestamp_usec"], expected.timestamp_usec)
        self.assertEqual(self.preview.read_bytes(), frame(10000).color.data)
        self.assertEqual(self.preview.with_suffix(".b.jpg").read_bytes(), frame(10179, b"b").color.data)

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_pinned_serials_follow_roles_even_when_master_has_higher_index(self, sensor):
        self.rig = RigCaptureConfig(master_index=1, subordinate_index=0, master_serial="A", subordinate_serial="B")
        self.assertEqual(self.run_pair(sensor), 1)
        opened = [(args[0][0]["device_index"], args[0][0]["serial_number"]) for args in sensor.call_args_list]
        self.assertEqual(opened, [(0, "B"), (1, "A")])

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_stale_index_releases_both_cameras_without_preview_or_capture(self, sensor):
        self.rig = RigCaptureConfig(master_serial="A", subordinate_serial="B")
        with self.assertRaisesRegex(RuntimeError, "Rescan"):
            self.run_pair(sensor, serial_b="C")
        self.assertFalse(self.preview.exists())
        self.assertFalse(self.output.exists())

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_duplicate_hardware_identity_rejected_before_read(self, sensor):
        with self.assertRaisesRegex(RuntimeError, "different camera serial"):
            self.run_pair(sensor, serial_b="A")
        self.assertFalse(self.output.exists())

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_master_open_failure_releases_subordinate(self, sensor):
        subordinate = Mock()
        sensor.side_effect = [subordinate, RuntimeError("Missing master")]
        with self.assertRaisesRegex(RuntimeError, "Missing master"):
            photograph_pairs(CameraConfig(), self.rig, self.output, self.preview, 0, self.stop)
        subordinate.close.assert_called_once()
        self.assertFalse(self.output.exists())

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_partial_pair_never_visible_on_bad_second_photo(self, sensor):
        broken = frame(80160)
        with self.assertRaisesRegex(ValueError, "JPEG"):
            self.run_pair(sensor, replace(broken, color=replace(broken.color, data=b"bad")))
        self.assertEqual(list(self.output.iterdir()), [self.output / "0001"])

    @patch("pdse.inputs.cameras.femto_bolt.Sensor")
    def test_cancelled_worker_closes_both_cameras_and_keeps_completed_pairs(self, sensor):
        def cancel(*args, **kwargs):
            self.stop.set()
        with patch("builtins.print", side_effect=cancel), self.assertRaises(InterruptedError):
            self.run_pair(sensor, frame(80160))
        self.assertEqual(list(self.output.iterdir()), [self.output / "0001"])

    @unittest.skipUnless(os.environ.get("PDSE_TEST_RIG"), "Set PDSE_TEST_RIG with two wired Femto Bolts under orbbec-exec")
    def test_actual_wired_photo_pair(self):
        photograph_pairs(CameraConfig(timeout_ms=500), self.rig, self.output, self.preview, 0, self.stop)
        path = self.output / "0001"
        a, b = (read_photo(path / side)[0] for side in "ab")
        self.assertLessEqual(abs(b.timestamp_usec - a.timestamp_usec - self.rig.offset_us), self.rig.tolerance_us)


if __name__ == "__main__":
    unittest.main()
