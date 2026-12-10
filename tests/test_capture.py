"""Recording and preview share one camera and close the MKV on every exit path."""

from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pdse.inputs.cameras.config import CameraConfig
from pdse.runtime.capture import record


class CaptureTests(unittest.TestCase):
    def run_capture(self, fails=False):
        stop = threading.Event()
        calls = []

        class Camera:
            def __enter__(self):
                calls.append("open")
                return self

            def start_recording(self, path):
                calls.append("start")
                path.write_bytes(b"mkv")

            def read(self):
                calls.append("read")
                stop.set()
                if fails:
                    raise RuntimeError("USB disconnected")
                return SimpleNamespace(color=SimpleNamespace(format="MJPEG", data=b"camera jpeg"))

            def stop_recording(self):
                calls.append("flush")

            def __exit__(self, *args):
                calls.append("close")

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            with patch("pdse.runtime.capture.create_camera", return_value=Camera()) as factory:
                if fails:
                    with self.assertRaisesRegex(RuntimeError, "USB disconnected"):
                        record(CameraConfig(), base / "output.mkv", base / "preview.jpg", 20, stop)
                else:
                    self.assertEqual(record(CameraConfig(), base / "output.mkv", base / "preview.jpg", 20, stop), 1)
                    self.assertEqual((base / "preview.jpg").read_bytes(), b"camera jpeg")
                    self.assertFalse((base / "preview.jpg.tmp").exists())
            factory.assert_called_once()
            self.assertEqual(calls, ["open", "start", "read", "flush", "close"])

    def test_recording_and_preview_use_one_capture(self):
        self.run_capture()

    def test_capture_failure_still_flushes_recording_and_closes_camera(self):
        self.run_capture(fails=True)


if __name__ == "__main__":
    unittest.main()
