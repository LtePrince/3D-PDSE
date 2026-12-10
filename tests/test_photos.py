"""Static photo round trips, inference and API lifecycle without camera hardware."""

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from pdse.inputs.images import RGBDPhoto
from pdse.inputs.cameras.config import CameraConfig
from pdse.runtime.capture import photograph
from pdse.runtime.jobs import JobManager
from pdse.runtime.offline import analyze_recording
from pdse.types.calibration import Calibration
from pdse.types.config import K4ABTConfig, OfflineConfig
from pdse.types.frames import Image, RGBDFrame
from pdse.types.results import KeypointResult
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.photos import PHOTO_FILES, import_photo_archive, photo_archive, photo_metadata, read_photo, write_photo


def sample():
    # Deliberate compact whitespace: preserving raw calibration text matters to its ID.
    calibration = Calibration('{"camera":{"test":true}}', "NFOV_UNBINNED", "720p")
    frame = RGBDFrame(42, 123456,
                      Image(b"\xff\xd8test\xff\xd9", 2, 2, 0, "MJPEG", 123450),
                      Image(b"\x00\x01\x00\x02" * 2, 2, 2, 4, "DEPTH16", 123456),
                      Image(b"\x03\x00\x04\x00" * 2, 2, 2, 4, "IR16", 123456))
    return frame, calibration


class PhotoTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.path = self.base / "photo with spaces"
        self.frame, self.calibration = sample()

    def test_lossless_round_trip_one_read_and_no_overwrite(self):
        write_photo(self.path, self.frame, self.calibration)
        self.assertEqual(set(p.name for p in self.path.iterdir()), set(PHOTO_FILES))
        frame, calibration = read_photo(self.path)
        self.assertEqual(frame, self.frame)
        self.assertEqual(calibration, self.calibration)
        with RGBDPhoto(self.path) as source:
            self.assertEqual(source.read(), self.frame)
            self.assertIsNone(source.read())
        with self.assertRaises(FileExistsError):
            write_photo(self.path, self.frame, self.calibration)
        self.assertEqual(read_photo(self.path)[0], self.frame)
        with zipfile.ZipFile(io.BytesIO(photo_archive(self.path))) as archive:
            self.assertEqual(archive.read(self.path.name + "/depth.raw"), self.frame.depth.data)

    def test_missing_tampered_or_symlinked_data_are_rejected(self):
        write_photo(self.path, self.frame, self.calibration)
        (self.path / "infrared.raw").unlink()
        with self.assertRaisesRegex(ValueError, "infrared.raw"):
            read_photo(self.path)
        (self.path / "infrared.raw").write_bytes(self.frame.infrared.data)
        (self.path / "depth.raw").write_bytes(b"\x00" * 8)
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_photo(self.path)
        (self.path / "depth.raw").unlink()
        (self.base / "external.raw").write_bytes(self.frame.depth.data)
        (self.path / "depth.raw").symlink_to(self.base / "external.raw")
        with self.assertRaisesRegex(ValueError, "regular files"):
            read_photo(self.path)

    def test_bad_metadata_and_incomplete_write_do_not_publish_a_photo(self):
        bad = RGBDFrame(1, 1, color=self.frame.color, depth=self.frame.depth)
        with self.assertRaises(ValueError):
            write_photo(self.path, bad, self.calibration)
        self.assertFalse(self.path.exists())
        write_photo(self.path, self.frame, self.calibration)
        metadata = photo_metadata(self.path)
        metadata["images"]["depth"]["file"] = "../external.raw"
        (self.path / "metadata.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "file or format"):
            read_photo(self.path)

    def test_archive_import_preserves_bytes_and_rejects_unsafe_entries(self):
        write_photo(self.path, self.frame, self.calibration)
        archive_path = self.base / "upload.zip"
        archive_path.write_bytes(photo_archive(self.path))
        imported = self.base / "imported"
        import_photo_archive(archive_path, imported)
        self.assertEqual(read_photo(imported), (self.frame, self.calibration))
        for names in (("../color.jpg", "depth.raw", "infrared.raw", "metadata.json"),
                      ("color.jpg", "depth.raw", "metadata.json"),
                      ("color.jpg", "depth.raw", "infrared.raw", "metadata.json", "extra.txt")):
            with zipfile.ZipFile(archive_path, "w") as archive:
                for name in names:
                    archive.writestr(name, b"data")
            with self.assertRaises(ValueError):
                import_photo_archive(archive_path, self.base / "rejected")
            self.assertFalse((self.base / "rejected").exists())

    def test_photos_list_incomplete_groups_and_delete_only_the_exact_data_group(self):
        library = ResourceLibrary(self.base / "outputs", [self.base])
        photo = library.destination("stand", "photo")
        write_photo(photo, self.frame, self.calibration)
        item = library.inspect(photo)
        self.assertEqual(item["kind"], "photo")
        self.assertTrue(item["valid"])
        self.assertEqual(item["frames"], 1)
        (photo / "infrared.raw").unlink()
        self.assertFalse(library.list()[0]["valid"])
        (photo / "notes.txt").write_text("keep this unrelated file")
        with self.assertRaisesRegex(ValueError, "extra files"):
            library.delete(photo)
        self.assertTrue((photo / "color.jpg").exists())
        (photo / "notes.txt").unlink()
        library.delete(photo)
        self.assertFalse(photo.exists())
        with self.assertRaises(ValueError):
            library.delete(library.root / "photos")

    def test_static_analysis_reuses_model_and_writes_one_frame(self):
        self.path = self.base / "photo with spaces.v2"
        write_photo(self.path, self.frame, self.calibration)
        model_path = self.base / "model.onnx"
        model_path.touch()
        output = self.base / "result.json"
        seen = []

        class Model:
            metadata = {"joint_names": ["PELVIS"], "bone_list": []}
            def __init__(inner, calibration, config): self.assertEqual(calibration, self.calibration)
            def __enter__(inner): return inner
            def predict(inner, frame):
                seen.append(frame)
                mask = Image(b"\xff" * 4, 2, 2, 2, "CUSTOM8", frame.timestamp_usec)
                return KeypointResult(frame, (), "no_body", 1, mask)
            def __exit__(inner, *args): pass

        with patch("pdse.runtime.offline.K4ABTModel", Model):
            summary = analyze_recording(self.path, output, OfflineConfig(K4ABTConfig(model_path=model_path)))
        data = json.loads(output.read_text())
        self.assertEqual(seen, [self.frame])
        self.assertEqual(summary["captures_read"], 1)
        self.assertEqual(data["input_type"], "rgbd_photo")
        self.assertEqual(data["frames"][0]["frame_id"], 42)
        masks = Path(summary["masks_path"])
        self.assertRegex(masks.name, r"^photo with spaces\.v2-masks-[0-9a-f]{8}$")
        index = json.loads((masks / "index.json").read_text())
        self.assertEqual(index["input_type"], "rgbd_photo")
        self.assertEqual(index["frames"][0]["frame_id"], 42)
        self.assertEqual(index["frames"][0]["mask_status"], "available")
        self.assertEqual(index["summary"]["status"], "completed")

    def test_self_timer_discards_warmup_frames_and_cancel_creates_no_photo(self):
        stop = threading.Event()
        clock = [0.0]
        reads = []
        frame, camera_calibration = self.frame, self.calibration
        class Camera:
            def __enter__(inner): return inner
            calibration = camera_calibration
            def read(inner):
                clock[0] += 1
                reads.append(clock[0])
                return frame
            def __exit__(inner, *args): reads.append("closed")

        with patch("pdse.runtime.capture.create_camera", return_value=Camera()), patch("pdse.runtime.capture.time.monotonic", side_effect=lambda: clock[0]):
            self.assertEqual(photograph(CameraConfig(), self.path, self.base / "preview.jpg", 3, stop, warmup=2), 1)
        self.assertEqual(reads, [1, 2, 3, 4, 5, "closed"])
        self.assertEqual(read_photo(self.path / "0001")[0], frame)
        stop.set()
        with patch("pdse.runtime.capture.create_camera", return_value=Camera()):
            with self.assertRaises(InterruptedError):
                photograph(CameraConfig(), self.base / "cancelled", self.base / "preview.jpg", 3, stop)
        self.assertFalse((self.base / "cancelled").exists())

    def test_sequence_reuses_one_camera_and_spaces_captures_by_interval(self):
        clock, shots, lifecycle = [0.0], [], []
        frame, camera_calibration = self.frame, self.calibration
        class Camera:
            calibration = camera_calibration
            def __enter__(inner): lifecycle.append("open"); return inner
            def read(inner): clock[0] += 1; return frame
            def __exit__(inner, *args): lifecycle.append("close")
        def save(path, captured, calibration):
            shots.append(clock[0])
            write_photo(path, captured, calibration)
        with patch("pdse.runtime.capture.create_camera", return_value=Camera()) as factory, \
                patch("pdse.runtime.capture.time.monotonic", side_effect=lambda: clock[0]), \
                patch("pdse.runtime.capture.write_photo", side_effect=save):
            self.assertEqual(photograph(CameraConfig(), self.path, self.base / "preview.jpg", 3,
                                        threading.Event(), count=3), 3)
        self.assertEqual(shots, [5, 8, 11])
        self.assertEqual(lifecycle, ["open", "close"])
        factory.assert_called_once()
        self.assertEqual(sorted(path.name for path in self.path.iterdir()), ["0001", "0002", "0003"])
        for path in self.path.iterdir():
            self.assertEqual(read_photo(path)[0], frame)

    def test_stopping_interval_sequence_preserves_completed_capture(self):
        clock, stop = [0.0], threading.Event()
        frame, camera_calibration = self.frame, self.calibration
        class Camera:
            calibration = camera_calibration
            def __enter__(inner): return inner
            def read(inner):
                clock[0] += 1
                if clock[0] == 6: stop.set()
                return frame
            def __exit__(inner, *args): pass
        with patch("pdse.runtime.capture.create_camera", return_value=Camera()), \
                patch("pdse.runtime.capture.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaises(InterruptedError):
                photograph(CameraConfig(), self.path, self.base / "preview.jpg", 3, stop, count=3)
        self.assertEqual([p.name for p in self.path.iterdir()], ["0001"])
        self.assertEqual(read_photo(self.path / "0001")[0], frame)

    def test_photo_job_isolates_sdk_publishes_group_and_expires_preview(self):
        library = ResourceLibrary(self.base / "outputs", [self.base])
        camera_library = self.base / "libk4a.so"
        camera_library.touch()
        manager = JobManager(self.base / "model.onnx", camera_library)
        calls = []
        frame, calibration = sample()
        class Process:
            pid = 999999
            def __init__(inner, command, **kwargs):
                calls.append(command)
                staging = Path(command[command.index("--output") + 1])
                staging.mkdir()
                count = int(command[command.index("--count") + 1])
                for index in range(1, count + 1):
                    write_photo(staging / "{:04d}".format(index), frame, calibration)
            def poll(inner): return 0
            def wait(inner): return 0

        with patch("pdse.runtime.jobs.subprocess.Popen", Process):
            job = manager.create(library, "photo", name="stand", delay=3, count=3, color="1080p", depth="WFOV_UNBINNED")
            manager.jobs[job["id"]]["thread"].join(3)
        result = manager.get(job["id"])
        self.assertEqual(result["status"], "completed", result)
        self.assertIn("--photo", calls[0])
        self.assertEqual(calls[0][calls[0].index("--delay") + 1], "3")
        self.assertEqual(calls[0][calls[0].index("--count") + 1], "3")
        self.assertIn("orbbec-exec", calls[0][1])
        self.assertEqual(library.list()[0]["kind"], "photo")
        self.assertEqual(result["captures_read"], 3)
        self.assertEqual(len(result["output_ids"]), 3)
        names = sorted(item["name"] for item in library.list())
        self.assertEqual([name[-5:] for name in names], ["_0001", "_0002", "_0003"])
        self.assertEqual(len({name[:-5] for name in names}), 1)
        self.assertRegex(names[0], r"^stand_1080p_WFOV_UNBINNED-[0-9a-f]{8}_0001$")
        self.assertEqual(manager.preview(job["id"]), frame.color.data)
        with patch("pdse.runtime.jobs.time.time", return_value=result["preview_until"] + 1):
            with self.assertRaisesRegex(FileNotFoundError, "expired"):
                manager.preview(job["id"])
        self.assertFalse(list((library.root / ".jobs").glob("*.photo")))

    def test_stopping_photo_sequence_publishes_completed_groups_only(self):
        library = ResourceLibrary(self.base / "outputs", [self.base])
        camera_library = self.base / "libk4a.so"
        camera_library.touch()
        manager = JobManager(self.base / "model.onnx", camera_library)
        launched, stopped = threading.Event(), threading.Event()
        class Process:
            pid = 999999
            def __init__(inner, command, **kwargs):
                staging = Path(command[command.index("--output") + 1])
                staging.mkdir()
                write_photo(staging / "0001", *sample())
                (staging / "0002").mkdir()
                (staging / "0002/color.jpg").write_bytes(b"interrupted")
                launched.set()
            def poll(inner): return 0 if stopped.is_set() else None
            def wait(inner): return 0
        with patch("pdse.runtime.jobs.subprocess.Popen", Process), patch.object(manager, "_signal", side_effect=lambda *args: stopped.set()):
            job = manager.create(library, "photo", name="cancel", delay=10, count=3, color="720p", depth="NFOV_UNBINNED")
            self.assertTrue(launched.wait(2))
            manager.stop(job["id"])
            manager.jobs[job["id"]]["thread"].join(3)
        self.assertEqual(manager.get(job["id"])["status"], "cancelled")
        self.assertEqual(manager.get(job["id"])["captures_read"], 1)
        self.assertEqual(len(library.list()), 1)
        self.assertTrue(library.list()[0]["name"].endswith("_0001"))
        self.assertEqual(read_photo(library.list()[0]["path"]), sample())
        self.assertEqual(manager.preview(job["id"]), sample()[0].color.data)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")), "Install HTTP test dependencies")
class PhotoAPITests(unittest.TestCase):
    def test_rgb_preview_preserves_original_bytes_and_rejects_invalid_sources(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from test_api import StubJobs
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            allowed = base / "allowed"
            allowed.mkdir()
            photo = allowed / "outputs/photos/photo with spaces"
            outside = base / "outside"
            write_photo(outside, *sample())
            with TestClient(create_app(allowed, [allowed], manager=StubJobs(allowed))) as client:
                write_photo(photo, *sample())
                url = "/api/v1/resources/photo/preview"
                response = client.get(url, params={"path": str(photo)})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["content-type"], "image/jpeg")
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.content, sample()[0].color.data)
                self.assertEqual(set(path.name for path in photo.iterdir()), set(PHOTO_FILES))
                self.assertEqual(client.get(url, params={"path": str(outside)}).status_code, 400)
                self.assertEqual(client.get(url, params={"path": str(photo / "color.jpg")}).status_code, 400)
                original = photo / "color.jpg"
                original.write_bytes(b"\xff\xd8fail\xff\xd9")
                self.assertEqual(client.get(url, params={"path": str(photo)}).status_code, 400)
                original.unlink()
                original.symlink_to(outside / "color.jpg")
                self.assertEqual(client.get(url, params={"path": str(photo)}).status_code, 400)

    def test_folder_upload_is_validated_then_published_and_partial_uploads_are_discarded(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from test_api import StubJobs
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            photo = base / "original photo"
            write_photo(photo, *sample())
            archive = photo_archive(photo)
            with TestClient(create_app(base, [base], manager=StubJobs(base))) as client:
                response = client.post("/api/v1/resources/upload?filename=selected-photo.zip", content=archive)
                self.assertEqual(response.status_code, 201, response.text)
                item = response.json()
                self.assertEqual(item["kind"], "photo")
                self.assertIn("/outputs/photos/", item["path"])
                self.assertEqual(read_photo(item["path"]), sample())
                self.assertEqual(client.post("/api/v1/jobs/inference", json={"path": item["path"]}).status_code, 202)
                (photo / "infrared.raw").write_bytes(b"corrupt")
                invalid = io.BytesIO()
                with zipfile.ZipFile(invalid, "w") as archive_file:
                    for filename in PHOTO_FILES:
                        archive_file.write(photo / filename, arcname=filename)
                response = client.post("/api/v1/resources/upload?filename=invalid.zip", content=invalid.getvalue())
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(client.post("/api/v1/resources/upload?filename=bad.zip", content=b"bad zip").status_code, 400)
                self.assertEqual(len(client.get("/api/v1/resources").json()["items"]), 1)
                self.assertFalse(list((base / "outputs/photos").glob(".*upload*")))
                self.assertFalse(list((base / "outputs/.jobs").glob("photo-upload-*")))

    def test_photo_capture_inference_validation_archive_and_group_deletion(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from test_api import StubJobs
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            jobs = StubJobs(base)
            with TestClient(create_app(base, [base], manager=jobs)) as client:
                photo = base / "outputs/photos/standing"
                write_photo(photo, *sample())
                response = client.post("/api/v1/jobs/photo", json={"delay": 5, "count": 3, "color": "1080p", "depth": "WFOV_UNBINNED"})
                self.assertEqual(response.status_code, 202, response.text)
                self.assertEqual(jobs.calls[-1][1], "photo")
                self.assertEqual(jobs.calls[-1][3]["delay"], 5)
                self.assertEqual(jobs.calls[-1][3]["count"], 3)
                self.assertEqual(client.post("/api/v1/jobs/photo", json={"delay": -1}).status_code, 422)
                for count in (0, -1, 1001, 1.5):
                    self.assertEqual(client.post("/api/v1/jobs/photo", json={"count": count}).status_code, 422)
                response = client.post("/api/v1/jobs/inference", json={"path": str(photo)})
                self.assertEqual(response.status_code, 202, response.text)
                self.assertEqual(jobs.calls[-1][2], photo)
                response = client.get("/api/v1/resources/file", params={"path": str(photo)})
                self.assertEqual(response.headers["content-type"], "application/zip")
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    self.assertEqual(len(archive.namelist()), 4)
                (photo / "infrared.raw").unlink()
                self.assertEqual(client.post("/api/v1/jobs/inference", json={"path": str(photo)}).status_code, 400)
                self.assertFalse(client.get("/api/v1/resources").json()["items"][0]["valid"])
                jobs.in_use = True
                self.assertEqual(client.request("DELETE", "/api/v1/resources/file", json={"path": str(photo)}).status_code, 409)
                jobs.in_use = False
                self.assertEqual(client.request("DELETE", "/api/v1/resources/file", json={"path": str(photo)}).status_code, 200)
                self.assertFalse(photo.exists())
