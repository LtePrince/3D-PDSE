"""RGB comparisons must use the same capture as the selected skeleton."""

import ctypes as ct
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pdse.inputs.preview import read_rgb_preview
from pdse.utils.adapters.k4a._native import _ImageView
from pdse.utils.storage.photos import write_photo
from test_api import HAS_HTTP, StubJobs
from test_photos import sample


class RGBPreviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.video = self.base / "capture.mkv"
        self.video.touch()
        self.photo = self.base / "photo with spaces"
        self.frame, self.calibration = sample()
        self.params = {"frame_id": self.frame.frame_id, "timestamp_usec": self.frame.timestamp_usec,
                       "camera_calibration_id": self.calibration.identifier}

    def test_photo_uses_original_capture_id_and_depth_time_not_color_time(self):
        write_photo(self.photo, self.frame, self.calibration)
        self.assertEqual(read_rgb_preview(self.photo, **self.params), self.frame.color.data)
        for key, value in (("frame_id", 0), ("timestamp_usec", self.frame.color.timestamp_usec),
                           ("camera_calibration_id", "0" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_rgb_preview(self.photo, **{**self.params, key: value})
        (self.photo / "color.jpg").write_bytes(b"\xff\xd8fail\xff\xd9")
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_rgb_preview(self.photo, **self.params)

    @patch("pdse.utils.adapters.k4a.playback.NativeLibrary")
    def test_recording_copies_only_the_requested_capture_and_accepts_missing_depth(self, library):
        native = library.return_value
        native.read_json.return_value = {"raw_calibration": self.calibration.raw_json,
                                         "depth_mode": self.calibration.depth_mode,
                                         "color_resolution": self.calibration.color_resolution}
        lib = native.lib
        lib.pdse_source_read.side_effect = [1, 1, 1]
        color = self.frame.color
        buffer = ct.create_string_buffer(color.data)

        def image(handle, kind, pointer):
            self.assertEqual(lib.pdse_source_read.call_count, 3)
            if kind != 0:
                return 0  # Color-only capture uses the color timestamp.
            view = ct.cast(pointer, ct.POINTER(_ImageView)).contents
            view.data, view.size = ct.addressof(buffer), len(color.data)
            view.format, view.timestamp_usec = 0, color.timestamp_usec
            return 1

        lib.pdse_source_image.side_effect = image
        result = read_rgb_preview(self.video, **{**self.params, "frame_id": 2,
                                                 "timestamp_usec": color.timestamp_usec})
        self.assertEqual(result, color.data)
        lib.pdse_source_close.assert_called_once()

    @patch("pdse.inputs.recordings.Playback")
    def test_recording_stops_at_eof_before_the_requested_capture(self, playback):
        adapter = playback.return_value
        adapter.calibration = self.calibration
        adapter.advance.side_effect = [True, False]
        with self.assertRaisesRegex(ValueError, "capture ID"):
            read_rgb_preview(self.video, **{**self.params, "frame_id": 5})
        adapter.read.assert_not_called()
        adapter.close.assert_called_once()

    def test_recording_never_substitutes_another_capture_or_invalid_color(self):
        frame = replace(self.frame, frame_id=0)
        cases = (
            (None, "capture ID"),
            (replace(frame, frame_id=1), "capture ID"),
            (replace(frame, timestamp_usec=0), "timestamp"),
            (replace(frame, color=None), "no RGB"),
            (replace(frame, color=replace(frame.color, format="BGRA32")), "MJPEG"),
            (replace(frame, color=replace(frame.color, data=b"invalid")), "MJPEG"),
        )
        for capture, reason in cases:
            with self.subTest(reason=reason), patch("pdse.inputs.recordings.Playback") as playback:
                adapter = playback.return_value
                adapter.calibration = self.calibration
                adapter.read.return_value = capture
                with self.assertRaisesRegex(ValueError, reason):
                    read_rgb_preview(self.video, **{**self.params, "frame_id": 0})
                adapter.read.assert_called_once_with(0, 0)
                adapter.close.assert_called_once()


@unittest.skipUnless(HAS_HTTP, "Install HTTP test dependencies")
class RGBPreviewAPITests(unittest.TestCase):
    url = "/api/v1/resources/rgb/preview"

    def setUp(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "outputs"
        self.jobs = StubJobs(self.base)
        self.client = TestClient(create_app(self.base, [self.root], manager=self.jobs))
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))
        self.frame, self.calibration = sample()
        self.photo = self.root / "photos" / "photo with spaces"
        write_photo(self.photo, self.frame, self.calibration)
        self.params = {"path": str(self.photo), "frame_id": self.frame.frame_id,
                       "timestamp_usec": self.frame.timestamp_usec, "camera_calibration_id": self.calibration.identifier}

    def test_original_photo_and_frame_identity_are_required(self):
        response = self.client.get(self.url, params=self.params)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.content, self.frame.color.data)
        for key, value in (("frame_id", -1), ("timestamp_usec", -1), ("camera_calibration_id", "A" * 64),
                           ("camera_calibration_id", "a" * 63), ("path", "")):
            with self.subTest(key=key):
                self.assertEqual(self.client.get(self.url, params={**self.params, key: value}).status_code, 422)
        for key in self.params:
            params = dict(self.params)
            del params[key]
            self.assertEqual(self.client.get(self.url, params=params).status_code, 422)
        self.assertEqual(self.client.get(self.url, params={**self.params, "frame_id": 0}).status_code, 400)
        self.assertFalse(self.jobs.calls)

    def test_disallowed_paths_are_rejected_without_fallback(self):
        outside = self.base / self.photo.name
        write_photo(outside, self.frame, self.calibration)
        link = self.root / "photos" / "link"
        link.symlink_to(self.photo)
        for path in (outside, link, self.photo / "metadata.json", self.photo / "color.jpg"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(self.url, params={**self.params, "path": str(path)}).status_code, 400)
        missing = self.root / "deleted" / self.photo.name
        self.assertEqual(self.client.get(self.url, params={**self.params, "path": str(missing)}).status_code, 404)

    @patch("pdse.inputs.recordings.Playback")
    def test_recording_semaphore_is_released_after_sdk_failure(self, playback):
        video = self.root / "videos" / "recording.mkv"
        video.touch()
        params = {**self.params, "path": str(video), "frame_id": 0}
        playback.side_effect = RuntimeError("Cannot load PDSE SDK adapter")
        for _ in range(2):
            response = self.client.get(self.url, params=params)
            self.assertEqual(response.status_code, 503)
            self.assertIn("SDK adapter", response.json()["detail"])
        playback.side_effect = None
        playback.return_value.calibration = self.calibration
        playback.return_value.read.return_value = replace(self.frame, frame_id=0)
        result = self.client.get(self.url, params=params)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.content, self.frame.color.data)
        self.assertEqual(result.headers["cache-control"], "no-store")
        self.assertFalse(self.jobs.calls)
