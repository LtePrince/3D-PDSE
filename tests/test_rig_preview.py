"""Live preview, extrinsic alignment and capture promotion with synthetic sensor data."""

from base64 import b64decode
from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.runtime.rig_capture import photograph_pairs
from pdse.runtime.rig_preview import RigPreview
from pdse.types.calibration import Calibration
from pdse.types.frames import Image
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rigs import RigRepository, cameras
from test_rig_capture import frame


def rig_cameras():
    return tuple((side, Calibration(json.dumps({"camera": side}), "NFOV_UNBINNED", "720p"))
                 for side in "AB")


def project_point(depth):
    return Image(struct.pack("<hhh", 10, 30, 1100), 1, 1, 6, "XYZ16", depth.timestamp_usec)


def publish_calibration(repo, key, created, **overrides):
    (_, a), (_, b) = rig_cameras()
    staged = repo.root.parent / "staged"
    staged.mkdir()
    repo.publish("calibrations", key, created, staged, {
        "capture_id": "c" * 32, "transform": "depth_b_to_depth_a", "position_unit": "mm",
        "serial_a": "A", "serial_b": "B", "calibration_a": a.identifier, "calibration_b": b.identifier,
        "rotation": [[0, -1, 0], [1, 0, 0], [0, 0, 1]], "translation_mm": [20, 50, 0],
        "rms_px": 0.1, "baseline_mm": math.hypot(20, 50), "square_mm": 35, "used_indices": [1, 2, 3, 4, 5],
        "rejected": [], **overrides,
    })
    return repo.path("calibrations", key) / "manifest.json"


class RigPreviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.output, self.path = root / "pairs", root / "job.jpg"
        self.command = self.path.with_suffix(".capture.json")
        self.snapshot = self.path.with_suffix(".live.json")
        self.stop, self.now = threading.Event(), 0
        self.cameras = rig_cameras()
        self.a, self.b = [Mock(metadata={"serial_number": serial}, calibration=lens)
                          for serial, lens in self.cameras]
        self.repo = RigRepository(root / "rigs")
        self.repo.root.mkdir()
        self.extrinsics = publish_calibration(self.repo, "1" * 32, 10)
        self.calibration = self.repo.read("calibrations", "1" * 32)

    def run_session(self, *, live=True, rig=RigCaptureConfig(), **options):
        with patch("pdse.inputs.cameras.femto_bolt.Sensor", side_effect=[self.b, self.a]) as sensors:
            try:
                return photograph_pairs(CameraConfig(), rig, self.output, self.path, 0, self.stop,
                                        warmup=0, clock=lambda: self.now, live=live, **options)
            finally:
                self.assertEqual(sensors.call_count, 2)
                self.a.close.assert_called_once()
                self.b.close.assert_called_once()

    def test_latest_calibration_matches_order_and_factory_settings_and_preserves_history(self):
        identity = cameras(self.calibration)
        original = self.extrinsics.read_bytes()
        latest = publish_calibration(self.repo, "2" * 32, 20)
        publish_calibration(self.repo, "3" * 32, 15)
        publish_calibration(self.repo, "4" * 32, 25, serial_a="B", serial_b="A",
                            calibration_a=identity["calibration_b"], calibration_b=identity["calibration_a"])
        for index, field in enumerate(identity, 5):
            publish_calibration(self.repo, str(index) * 32, 30 + index, **{field: "other"})
        damaged = publish_calibration(self.repo, "9" * 32, 50)
        damaged.write_text("{")
        self.assertEqual(self.repo.latest_calibration(identity), json.loads(latest.read_text()))
        self.assertEqual(self.extrinsics.read_bytes(), original)
        self.assertIsNone(self.repo.latest_calibration({**identity, "serial_b": "unknown"}))

    def test_scaled_or_reflected_rotation_cannot_hide_a_valid_calibration(self):
        newest = publish_calibration(self.repo, "2" * 32, 20)
        record = json.loads(newest.read_text())
        for scale in (2, -1):
            with self.subTest(scale=scale):
                record["rotation"] = [[scale, 0, 0], [0, 1, 0], [0, 0, 1]]
                newest.write_text(json.dumps(record))
                self.assertEqual(self.repo.latest_calibration(cameras(self.calibration)), self.calibration)

    def test_rgb_only_live_preview_expires_without_a_saved_sequence(self):
        self.b.metadata["serial_number"] = "other"
        self.a.read.side_effect = [frame(1000), frame(70000)]

        def second(_, __):
            if self.b.read.call_count == 2:
                self.now = 600
                return frame(70160)
            return frame(1162, b"b")

        self.b.read.side_effect = second
        self.assertEqual(self.run_session(rig_root=self.repo.root), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.path.read_bytes(), frame(1000).color.data)
        self.assertEqual(self.path.with_suffix(".b.jpg").read_bytes(), frame(1162, b"b").color.data)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual((data["mode"], data["synchronized"], data["skew_us"]), ("rgb", True, 2))
        self.assertEqual((data["serial_a"], data["serial_b"]), ("A", "other"))
        self.assertIsNone(data["calibration_id"])
        self.assertFalse(data["points_a"] or data["points_b"])

    def test_pair_snapshot_keeps_both_jpegs_and_configured_skews_together(self):
        rig = RigCaptureConfig(offset_us=340, tolerance_us=70)
        a, b = frame(1000, b"A", 40), frame(1348, b"B", 10)
        self.a.read.side_effect = [a, frame(70000)]

        def second(_, __):
            if self.b.read.call_count == 1:
                self.assertEqual(json.loads(self.snapshot.read_text()), {"status": "starting"})
                return b
            self.now = 600
            return frame(70340)

        self.b.read.side_effect = second
        self.assertEqual(self.run_session(rig=rig), 0)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual((data["offset_us"], data["tolerance_us"]), (340, 70))
        self.assertEqual((data["depth_skew_us"], data["color_skew_us"]), (8, -22))
        self.assertEqual((data["synchronized"], data["skew_us"]), (True, 8))
        self.assertEqual(b64decode(data["rgb_a"], validate=True), a.color.data)
        self.assertEqual(b64decode(data["rgb_b"], validate=True), b.color.data)

    def test_unmatched_color_preserves_measured_skews_and_blocks_cloud(self):
        with RigPreview(self.path, self.cameras, self.extrinsics) as preview:
            preview.publish((frame(5000), frame(5168, b"later", 1200)), None, 0)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual((data["depth_skew_us"], data["color_skew_us"]), (8, 1208))
        self.assertEqual((data["synchronized"], data["skew_us"], data["mode"]), (False, None, "rgb"))
        self.assertEqual(b64decode(data["rgb_b"], validate=True), frame(0, b"later").color.data)
        self.assertFalse(data["points_a"] or data["points_b"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Install numpy")
    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_newest_matching_extrinsics_apply_only_to_preview(self, projector):
        level = {"status": "gravity", "serial_a": "A", "calibration_a": self.cameras[0][1].identifier,
                 "up": [0, -0.8, -0.6], "tilt_degrees": math.degrees(math.acos(0.8))}
        publish_calibration(self.repo, "2" * 32, 20, translation_mm=[50, 20, 0], level=level)
        publish_calibration(self.repo, "3" * 32, 30, calibration_a="other")
        projector.return_value = nullcontext(Mock(project=project_point))
        self.a.read.return_value, self.b.read.return_value = frame(1000), frame(1160)
        self.assertEqual(self.run_session(live=False, rig_root=self.repo.root), 1)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual((data["mode"], data["calibration_id"]), ("cloud", "2" * 32))
        self.a.start_imu.assert_not_called()
        self.b.start_imu.assert_not_called()
        self.assertEqual(data["level"], level)
        self.assertEqual(data["points_a"], [[10, 30, 1100]])
        self.assertEqual(data["points_b"], [[20, 30, 1100]])
        pair = json.loads((self.output / "0001" / "pair.json").read_text())
        self.assertNotIn("level", pair)
        self.assertNotIn("calibration_id", pair)

    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_unsynchronized_streams_update_both_rgb_images_until_stopped(self, projector):
        self.a.read.side_effect = [frame(1000), frame(70000, b"left"), frame(140000)]

        def second(_, __):
            self.now += 0.25
            if self.b.read.call_count == 3:
                self.stop.set()
            return frame(284000000 + self.b.read.call_count * 70000, b"right")

        self.b.read.side_effect = second
        with self.assertRaises(InterruptedError):
            self.run_session(extrinsics=self.extrinsics)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.path.read_bytes(), frame(0, b"left").color.data)
        self.assertEqual(self.path.with_suffix(".b.jpg").read_bytes(), frame(0, b"right").color.data)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual((data["mode"], data["synchronized"], data["skew_us"]), ("rgb", False, None))
        self.assertIn("synchronized", data["notice"])
        projector.assert_not_called()

    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_command_promotes_same_devices_and_saves_only_post_request_pairs_at_interval(self, projector):
        projector.return_value = nullcontext(Mock(project=project_point))
        self.a.read.side_effect = [frame(i * 70000) for i in range(1, 7)]

        def second(_, __):
            self.now += 0.5
            index = self.b.read.call_count
            if index == 2:
                self.assertTrue(self.snapshot.exists())
                self.assertFalse(self.output.exists())
                publish_calibration(self.repo, "2" * 32, 20)
                publish_snapshot(self.command, {"count": 2, "delay": 1})
            return frame(index * 70000 + 160)

        self.b.read.side_effect = second
        self.assertEqual(self.run_session(rig_root=self.repo.root), 2)
        self.assertFalse(self.command.exists())
        self.assertEqual(sorted(path.name for path in self.output.iterdir()), ["0001", "0002"])
        for index in (1, 2):
            pair = json.loads((self.output / "{:04d}".format(index) / "pair.json").read_text())
            self.assertEqual(pair["a"]["timestamp_usec"], (2 + 2 * index) * 70000)
            self.assertNotIn("calibration_id", pair)

    def test_preview_mismatch_cannot_be_promoted_to_saved_pair(self):
        publish_snapshot(self.command, {"count": 1, "delay": 0})
        self.a.read.side_effect = [frame(1000), frame(70000), TimeoutError()]

        def second(_, __):
            self.now += 11
            return frame(284000000 + self.b.read.call_count * 70000)

        self.b.read.side_effect = second
        with self.assertRaisesRegex(RuntimeError, "No synchronized RGBD"):
            self.run_session()
        self.assertFalse(self.output.exists())

    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_rejects_wrong_device_or_factory_settings_before_projection(self, projector):
        for field in ("serial_a", "serial_b", "calibration_a", "calibration_b"):
            publish_snapshot(self.extrinsics, {**self.calibration, field: "other"})
            with self.subTest(field=field), RigPreview(self.path, self.cameras, self.extrinsics) as preview:
                preview.publish((frame(1000), frame(1160)), 0, 0)
                data = json.loads(self.snapshot.read_text())
                self.assertEqual(data["mode"], "rgb")
                self.assertIsNone(data["calibration_id"])
                self.assertIn("factory calibration", data["notice"])
        projector.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Install numpy")
    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_live_projection_bounds_and_aligns_the_same_synced_frames(self, projector):
        def project(depth):
            pixels = struct.pack("<hhh", 10, 30, 1100) * 640 * 576
            return Image(pixels, 640, 576, 640 * 6, "XYZ16", depth.timestamp_usec)

        projection = Mock()
        projection.project.side_effect = project
        projector.return_value = nullcontext(projection)
        with RigPreview(self.path, self.cameras, self.extrinsics) as preview:
            preview.publish((frame(1000), frame(1160)), 0, 0)
            preview.publish((frame(1100), frame(1260)), 0, 0.1)
            preview.publish((frame(2000), frame(2168)), 8, 0.25)
            self.assertEqual(projection.project.call_count, 4)
            preview.publish((frame(3000), frame(80000)), None, 1)
            self.assertEqual(json.loads(self.snapshot.read_text())["mode"], "rgb")
            self.assertEqual(projection.project.call_count, 4)
            preview.publish((frame(90000), frame(90168)), 8, 1.3)
            self.assertEqual(projection.project.call_count, 6)
        self.assertEqual(projector.call_count, 2)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual(data["mode"], "cloud")
        self.assertEqual(data["calibration_id"], self.calibration["id"])
        self.assertEqual(data["skew_us"], 8)
        self.assertEqual(data["points_a"][0], [10, 30, 1100])
        self.assertEqual(data["points_b"][0], [-10, 60, 1100])
        self.assertLessEqual(max(len(data[k]) for k in ("points_a", "points_b")), 4000)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Install numpy")
    @patch("pdse.runtime.rig_preview.DepthProjector")
    def test_bad_projection_timestamp_falls_back_to_rgb_without_losing_the_capture(self, projector):
        projector.return_value = nullcontext(Mock(project=lambda _: Image(b"", 1, 1, 6, "XYZ16", 0)))
        self.a.read.return_value, self.b.read.return_value = frame(1000), frame(1160)
        with patch("pdse.inputs.cameras.femto_bolt.Sensor", side_effect=[self.b, self.a]):
            photograph_pairs(CameraConfig(), RigCaptureConfig(), self.output, self.path, 0,
                             self.stop, warmup=0, extrinsics=self.extrinsics)
        pair = json.loads((self.output / "0001" / "pair.json").read_text())
        self.assertNotIn("calibration_id", pair)
        data = json.loads(self.snapshot.read_text())
        self.assertEqual(data["mode"], "rgb")
        self.assertIn("timestamp mismatch", data["notice"])


if __name__ == "__main__":
    unittest.main()
