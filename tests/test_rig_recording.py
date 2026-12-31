"""Exercise paired MKV recording and publication checks with in-memory camera adapters."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.runtime.rig_recording import record_pair_video
from pdse.utils.storage.rig_recordings import describe_recording
from test_rig_capture import frame
from test_rig_preview import rig_cameras


class RigRecordingTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.output = Path(root.name) / "result"
        self.preview = Path(root.name) / "preview.jpg"
        self.index = self.output / "pairs.jsonl"
        self.done = self.output / "result.json"
        self.now = 0
        self.stop = threading.Event()
        self.rig = RigCaptureConfig(master_serial="A", subordinate_serial="B")
        self.settings = dict(asdict(self.rig), name="walk", duration=20, color="720p",
                             depth="NFOV_UNBINNED", fps=15)
        self.a, self.b = [Mock(metadata={"serial_number": serial}, calibration=lens)
                          for serial, lens in rig_cameras()]
        for sensor in (self.a, self.b):
            sensor.start_recording.side_effect = lambda path: path.write_bytes(b"fake mkv")
        self.first_a = replace(frame(71000, b"A", 20), frame_id=1)
        self.first_b = replace(frame(71165, b"B", 50), frame_id=0)
        self.a_frames = [replace(frame(1000), frame_id=0), self.first_a, replace(frame(141000), frame_id=2)]
        self.a.read.side_effect = self.read_a
        self.b.read.side_effect = [self.first_b, replace(frame(141150), frame_id=1)]

    def read_a(self, frame_id, _timeout):
        self.a.start_recording.assert_called_once()
        self.b.start_recording.assert_called_once()
        if frame_id < len(self.a_frames):
            return self.a_frames[frame_id]
        self.now = self.settings["duration"]
        raise TimeoutError()

    def record(self):
        with patch("pdse.inputs.cameras.femto_bolt.Sensor", side_effect=[self.b, self.a]) as sensors:
            result = record_pair_video(CameraConfig(), self.rig, self.output, self.preview, self.settings["duration"],
                                       self.stop, clock=lambda: self.now)
            if sensors.called:
                self.assertEqual([call.args[0]["wired_sync_mode"] for call in sensors.call_args_list],
                                 ["subordinate", "master"])
            return result

    def describe(self, a_frame=None, b_frame=None, lens_b=None):
        a = Mock(calibration=self.a.calibration)
        b = Mock(calibration=lens_b or self.b.calibration)
        a.read_at.return_value, b.read_at.return_value = a_frame or self.first_a, b_frame or self.first_b
        tracks = {"a.mkv": a, "b.mkv": b}
        result = describe_recording(self.output, self.settings, lambda path: nullcontext(tracks[path.name]))
        if result:
            a.read_at.assert_called_once_with(1)
            b.read_at.assert_called_once_with(0)
        return result

    def test_dropped_frame_keeps_native_indices_and_one_synchronized_snapshot(self):
        self.assertEqual(self.record(), 2)
        for side, sensor in zip("ab", (self.a, self.b)):
            sensor.start_recording.assert_called_once_with(self.output / (side + ".mkv"))
            sensor.stop_recording.assert_called_once()
            sensor.close.assert_called_once()
        first, last = map(json.loads, self.index.read_text().splitlines())
        self.assertEqual((first["a"]["frame_id"], first["b"]["frame_id"]), (1, 0))
        self.assertEqual((last["a"]["frame_id"], last["b"]["frame_id"]), (2, 1))
        self.assertEqual((first["skew_us"], first["color_skew_us"], last["skew_us"]), (5, 35, -10))
        preview = json.loads(self.preview.with_suffix(".live.json").read_text())
        self.assertEqual((preview["mode"], preview["synchronized"], preview["color_skew_us"]), ("rgb", True, 35))
        # Playback may use a per-MKV time origin, but the JPEG and timing offsets must agree.
        data = self.describe(a_frame=frame(0, b"A", 20), b_frame=frame(0, b"B", 50))
        self.assertEqual((data["count"], data["max_skew_us"], data["complete"]), (2, 10, True))
        self.assertEqual(data["index_sha256"], hashlib.sha256(self.index.read_bytes()).hexdigest())
        self.assertEqual((data["name"], data["serial_a"], data["serial_b"]), ("walk", "A", "B"))
        self.assertEqual({p.name for p in self.output.iterdir()}, {"a.mkv", "b.mkv", "pairs.jsonl"})
        self.assertTrue(all(p.stat().st_mode & 0o777 == 0o644 for p in self.output.iterdir()))

    def test_stop_after_one_pair_flushes_both_and_keeps_the_valid_index(self):
        def stop(frame_id, timeout):
            if frame_id < 2:
                return self.read_a(frame_id, timeout)
            self.stop.set()
            raise TimeoutError()
        self.a.read.side_effect = stop
        self.assertEqual(self.record(), 1)
        self.assertEqual(self.describe()["count"], 1)
        for camera in (self.a, self.b):
            camera.stop_recording.assert_called_once()

    def test_expired_or_stopped_without_a_pair_has_no_publishable_recording(self):
        self.stop.set()
        self.assertEqual(self.record(), 0)
        self.assertFalse(self.output.exists())
        self.assertIsNone(self.describe())
        self.stop.clear()
        self.settings["duration"] = 1
        self.a_frames.clear()
        self.assertEqual(self.record(), 0)
        self.assertIsNone(self.describe())
        self.a.stop_recording.assert_called_once()
        self.b.stop_recording.assert_called_once()

    def test_device_swap_fails_before_recording(self):
        self.b.metadata["serial_number"] = "stale"
        with self.assertRaisesRegex(RuntimeError, "Rescan"):
            self.record()
        self.a.start_recording.assert_not_called()
        self.b.start_recording.assert_not_called()

    def test_failed_second_writer_closes_first_and_no_metadata_is_committed(self):
        self.a.start_recording.side_effect = RuntimeError("open failed")
        with self.assertRaisesRegex(RuntimeError, "open failed"):
            self.record()
        self.b.stop_recording.assert_called_once()
        for camera in (self.a, self.b):
            camera.close.assert_called_once()
        self.assertFalse(self.done.exists())

    def test_flush_failure_cannot_publish_either_track(self):
        self.a.stop_recording.side_effect = RuntimeError("flush failed")
        with self.assertRaisesRegex(RuntimeError, "flush failed"):
            self.record()
        for camera in (self.a, self.b):
            camera.stop_recording.assert_called_once()
            camera.close.assert_called_once()
        self.assertFalse(self.done.exists())
        with self.assertRaises(ValueError):
            self.describe()

    def test_reject_partial_or_wrong_playback_and_calibration(self):
        self.record()
        for change in ({"lens_b": self.a.calibration},
                       {"a_frame": replace(self.first_a, infrared=None)},
                       {"b_frame": frame(10, b"wrong", 50)},
                       {"a_frame": frame(10, b"A", 150)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.describe(**change)

    def test_reject_missing_or_mismatched_capture_settings(self):
        self.record()
        result = json.loads(self.done.read_text())
        settings = result["settings"]
        for changed in ({}, dict(settings, fps=5), dict(settings, master_index=False),
                        {key: value for key, value in settings.items() if key != "exposure_us"}):
            self.done.write_text(json.dumps(dict(result, settings=changed)))
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.describe()

    def test_reject_tampered_index_stale_identity_and_bad_tracks(self):
        self.record()
        original = self.index.read_text()
        first, last = original.splitlines(keepends=True)
        for change in (first, original + last, first + last.replace('"frame_id":2', '"frame_id":1'),
                       first + last.replace('"skew_us":-10', '"skew_us":0'),
                       first + last.replace('"timestamp_usec":141150', '"timestamp_usec":941150')):
            self.index.write_text(change)
            with self.assertRaises(ValueError):
                self.describe()
        self.index.write_text(original)
        with self.assertRaises(ValueError):
            describe_recording(self.output, dict(self.settings, subordinate_serial="unknown"), Mock())
        track = self.output / "b.mkv"
        track.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.describe()
        track.unlink()
        track.symlink_to("a.mkv")
        with self.assertRaises(ValueError):
            self.describe()


class WiredRecordingTest(unittest.TestCase):
    """Run from the normal SDK environment. The manager isolates both camera workers."""

    @unittest.skipUnless(os.environ.get("PDSE_TEST_RIG_VIDEO") == "1",
                         "Set PDSE_TEST_RIG_VIDEO=1 with two wired cameras in the SDK container")
    def test_wired_mkvs_and_playback(self):
        from pdse.runtime.jobs import JobManager
        from pdse.utils.storage.library import ResourceLibrary
        from pdse.utils.storage.rigs import RECORDINGS, RigRepository

        with TemporaryDirectory() as root:
            manager = JobManager(Path(root) / "unused")
            try:
                library = ResourceLibrary(root, [root])
                devices = {item["index"]: item["serial_number"] for item in manager.camera_devices()["devices"]}
                master = int(os.environ.get("PDSE_TEST_MASTER_INDEX", "0"))
                subordinate = int(os.environ.get("PDSE_TEST_SUBORDINATE_INDEX", "1"))
                rig = RigCaptureConfig(master, subordinate, master_serial=devices[master],
                                       subordinate_serial=devices[subordinate])
                job = manager.create(library, "rig_recording", **asdict(rig), name="wired",
                                     duration=8, color="1080p", depth="NFOV_UNBINNED", fps=15)
                key = job["id"]
                manager.jobs[key]["thread"].join(timeout=35)
                result = manager.get(key)
                self.assertEqual(result["status"], "completed", result)
                saved = RigRepository(library.folder("rigs")).read(RECORDINGS, key)
                self.assertGreater(saved["count"], 0)
                self.assertEqual(saved["count"], result["captures_read"])
            finally:
                manager.close()
