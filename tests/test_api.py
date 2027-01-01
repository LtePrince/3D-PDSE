"""Filesystem/API integration tests; never use the user's actual outputs or camera."""

import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from pdse.utils.storage.library import ResourceLibrary
from pdse.runtime.jobs import JobManager

SAMPLE = {"joint_names": ["PELVIS"], "bone_list": [], "frames": [{"frame_id": 0, "timestamp_usec": 0, "bodies": []}]}
HAS_HTTP = all(importlib.util.find_spec(name) for name in ("fastapi", "httpx"))


class LibraryTests(unittest.TestCase):
    def test_initialization_creates_directories_without_moving_existing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = json.dumps(SAMPLE)
            (root / "old.json").write_text(original)
            (root / "old.mkv").write_bytes(b"video")
            (root / "json").mkdir()
            (root / "json/old.json").write_text(original)
            library = ResourceLibrary(root, [root])
            self.assertEqual((root / "old.json").read_text(), original)
            self.assertEqual((root / "old.mkv").read_bytes(), b"video")
            self.assertEqual((root / "json/old.json").read_text(), original)
            self.assertEqual(list((root / "videos").iterdir()), [])
            self.assertEqual(len(library.list()), 1)

    def test_external_inspection_creates_no_reference_or_hidden_database(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            external = base / "external.json"
            external.write_text(json.dumps(SAMPLE))
            library = ResourceLibrary(base / "outputs", [base])
            self.assertTrue(library.inspect(external)["valid"])
            self.assertEqual(library.list(), [])
            self.assertFalse((library.root / ".panel-library.json").exists())
            library.delete(external)
            self.assertFalse(external.exists())

    def test_directory_and_outside_root_deletion_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = ResourceLibrary(base / "outputs", [base / "outputs"])
            outside = base / "outside.json"
            outside.write_text(json.dumps(SAMPLE))
            with self.assertRaises(ValueError):
                library.delete(outside)
            with self.assertRaises(ValueError):
                library.delete(library.root / "videos")
            self.assertTrue(outside.exists())


class StubJobs:
    def __init__(self, base):
        self.model_path = base / "model.onnx"
        self.model_path.touch()
        self.camera_library = base / "libk4a.so"
        self.camera_library.touch()
        self.lock = threading.RLock()
        self.calls = []
        self.in_use = False

    def create(self, library, kind, source=None, **options):
        self.calls.append((library, kind, source, options))
        return {"id": "test-job", "kind": kind, "status": "running"}

    def busy(self, path):
        return self.in_use

    def list(self):
        return []

    def preview(self, job_id):
        if job_id != "live":
            raise FileNotFoundError("No live preview")
        return b"jpeg bytes"

    def close(self):
        pass


@unittest.skipUnless(HAS_HTTP, "Install pdse[api] and httpx to test HTTP endpoints")
class APITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.jobs = StubJobs(self.base)
        self.app = create_app(self.base, [self.base], manager=self.jobs, max_upload_bytes=1024)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))

    def test_serve_bounds_shutdown_wait_for_live_event_connections(self):
        from pdse.cli.main import main
        with patch("pdse.api.app.create_app", return_value=self.app), patch("uvicorn.run") as run:
            self.assertEqual(main(["serve"]), 0)
        self.assertEqual(run.call_args.kwargs["timeout_graceful_shutdown"], 5)

    def test_default_directory_uses_repository_root_not_launch_directory(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from pdse.cli.main import build_parser
        import pdse.api.app as api_module
        repository = Path(api_module.__file__).resolve().parents[3]
        with patch.dict("os.environ", {}, clear=False):
            from os import environ
            environ.pop("PDSE_BASE_DIR", None)
            with patch("pathlib.Path.cwd", return_value=self.base / "outputs"), patch("pdse.api.app.ResourceLibrary") as store:
                with TestClient(create_app(manager=self.jobs)) as client:
                    response = client.get("/api/v1/capabilities")
                self.assertEqual(response.json()["base_directory"], str(repository))
                self.assertEqual(store.call_args.args[0], repository / "outputs")
                self.assertIsNone(build_parser().parse_args(["serve"]).base_dir)

    def test_upload_list_read_delete_and_no_hidden_state(self):
        res = self.client.post("/api/v1/resources/upload?filename=keypoints.json", content=json.dumps(SAMPLE))
        self.assertEqual(res.status_code, 201, res.text)
        item = res.json()
        self.assertIn("/json/", item["path"])
        self.assertEqual(len(self.client.get("/api/v1/resources").json()["items"]), 1)
        self.assertEqual(self.client.get("/api/v1/resources/file", params={"path": item["path"]}).json(), SAMPLE)
        res = self.client.request("DELETE", "/api/v1/resources/file", json={"path": item["path"]})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertFalse(Path(item["path"]).exists())
        self.assertFalse((self.base / "outputs/.panel-library.json").exists())

    def test_json_resources_expose_input_type_without_guessing_from_frame_count(self):
        for input_type in (None, "rgbd_recording", "rgbd_photo"):
            with self.subTest(input_type=input_type):
                data = dict(SAMPLE)
                if input_type is not None:
                    data["input_type"] = input_type
                response = self.client.post(
                    "/api/v1/resources/upload?filename={}.json".format(input_type or "official"),
                    content=json.dumps(data),
                )
                self.assertEqual(response.status_code, 201, response.text)
                uploaded = response.json()
                expected = input_type or "rgbd_recording"
                for item in (uploaded,
                             self.client.get("/api/v1/resources/inspect", params={"path": uploaded["path"]}).json(),
                             next(item for item in self.client.get("/api/v1/resources").json()["items"]
                                  if item["id"] == uploaded["id"])):
                    self.assertEqual(item["kind"], "json")
                    self.assertEqual(item["frames"], 1)
                    self.assertEqual(item["input_type"], expected)
                self.assertEqual(json.loads(Path(uploaded["path"]).read_text()), data)

    def test_reject_bad_files_oversize_and_cross_origin_mutations(self):
        self.assertEqual(self.client.post("/api/v1/resources/upload?filename=bad.mkv", content=b"not mkv").status_code, 400)
        self.assertEqual(self.client.post("/api/v1/resources/upload?filename=bad.json", content=b"{}").status_code, 400)
        self.assertEqual(self.client.post("/api/v1/resources/upload?filename=large.mkv", content=b"a" * 1025).status_code, 413)
        self.assertEqual(self.client.post("/api/v1/jobs/recording", json={}, headers={"Origin": "https://untrusted.example"}).status_code, 403)
        self.assertEqual(list((self.base / "outputs/videos").iterdir()), [])

    def test_inference_and_recording_use_validated_options_and_protect_busy_inputs(self):
        res = self.client.post("/api/v1/resources/upload?filename=rgbd.mkv", content=b"\x1a\x45\xdf\xa3test")
        path = res.json()["path"]
        response = self.client.post("/api/v1/jobs/inference", json={"path": path, "device": "cuda", "max_frames": 5})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.jobs.calls[-1][3]["max_frames"], 5)
        self.jobs.in_use = True
        self.assertEqual(self.client.request("DELETE", "/api/v1/resources/file", json={"path": path}).status_code, 409)
        self.assertTrue(Path(path).exists())
        response = self.client.post("/api/v1/jobs/recording", json={"duration": 20, "fps": 15})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.jobs.calls[-1][1], "recording")
        self.assertEqual(self.client.post("/api/v1/jobs/recording", json={"duration": -1}).status_code, 422)

    def test_inference_validates_fusion_strategy_before_starting_worker(self):
        path = self.base / "outputs/videos/walk_dual_720p_NFOV_UNBINNED_15fps-12345678"
        path.mkdir()
        (path / "manifest.json").touch()
        with patch("pdse.api.app.rig_input") as validate:
            for options, expected in (({}, "kinematic"), ({"fusion_strategy": "confidence"}, "confidence")):
                response = self.client.post("/api/v1/jobs/inference", json={"path": str(path), **options})
                self.assertEqual(response.status_code, 202, response.text)
                self.assertEqual(self.jobs.calls[-1][3]["fusion_strategy"], expected)
            response = self.client.post("/api/v1/jobs/inference", json={"path": str(path), "fusion_strategy": "other"})
            self.assertEqual(response.status_code, 422)
            self.assertEqual(validate.call_count, 2)
            self.assertEqual(len(self.jobs.calls), 2)

    def test_wide_recording_modes_reject_unsupported_fps_before_starting_a_job(self):
        for depth, fps in (("WFOV_2X2BINNED", 30), ("WFOV_UNBINNED", 15), ("WFOV_UNBINNED", 5)):
            with self.subTest(depth=depth, fps=fps):
                response = self.client.post("/api/v1/jobs/recording", json={"depth": depth, "fps": fps})
                self.assertEqual(response.status_code, 202, response.text)
                self.assertEqual(self.jobs.calls[-1][3]["depth"], depth)
                self.assertEqual(self.jobs.calls[-1][3]["fps"], fps)
        count = len(self.jobs.calls)
        response = self.client.post("/api/v1/jobs/recording", json={"depth": "WFOV_UNBINNED", "fps": 30})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("supports only 5 or 15 FPS", response.text)
        self.assertEqual(len(self.jobs.calls), count)

    def test_preview_returns_uncached_jpeg_and_missing_frame_is_not_live(self):
        response = self.client.get("/api/v1/jobs/live/preview")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"jpeg bytes")
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get("/api/v1/jobs/finished/preview").status_code, 404)


class JobTests(unittest.TestCase):
    def test_inference_launches_project_cli_and_publishes_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = ResourceLibrary(base / "outputs", [base])
            model = base / "model.onnx"
            model.touch()
            source = library.root / "videos/input.mkv"
            source.write_bytes(b"video")
            manager = JobManager(model)
            calls = []

            class Process:
                pid = 999999
                def __init__(self, command, **kwargs):
                    calls.append((command, kwargs))
                    output = Path(command[command.index("--output") + 1])
                    output.write_text(json.dumps({"summary": {"captures_read": 5}}))
                    masks = Path(command[command.index("--masks-output") + 1])
                    masks.mkdir(parents=True)
                    (masks / "index.json").write_text(json.dumps({
                        "schema_version": "pdse.body-masks.v1", "source_file": str(source.resolve()),
                        "keypoints_file": str(output.resolve()), "frames": [{"frame_id": i} for i in range(5)],
                        "summary": {"captures_read": 5, "status": "completed"},
                    }))
                def poll(self): return 0
                def wait(self): return 0

            with patch("pdse.runtime.jobs.subprocess.Popen", Process):
                job = manager.create(library, "inference", source=source, device="cuda", gpu_index=0, timeout_ms=1000, max_frames=5)
                manager.jobs[job["id"]]["thread"].join(3)
            final = manager.get(job["id"])
            self.assertEqual(final["status"], "completed", final)
            self.assertEqual(final["captures_read"], 5)
            masks = Path(final["masks_path"])
            self.assertEqual(masks.parent, library.root / "masks")
            self.assertRegex(masks.name, r"^input-masks-[0-9a-f]{8}$")
            self.assertTrue((masks / "index.json").is_file())
            self.assertEqual(final["masks_status"], "completed")
            self.assertFalse(list((library.root / ".jobs").glob("*.masks")))
            self.assertIn("--max-frames", calls[0][0])
            self.assertNotIn("--fusion-strategy", calls[0][0])
            self.assertNotIn("fusion_strategy", final)
            self.assertNotIn("orbbec-exec", " ".join(calls[0][0]))
            self.assertIsNone(manager.active)
            snapshot = manager.event_snapshot()
            self.assertEqual(snapshot["job"]["status"], "completed")
            self.assertEqual(snapshot["finished_revision"], snapshot["revision"])

    def test_failed_inference_does_not_publish_staged_masks(self):
        for exit_code in (0, 1):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                library = ResourceLibrary(base / "outputs", [base])
                model = base / "model.onnx"
                model.touch()
                source = library.root / "videos/input.mkv"
                source.touch()
                manager = JobManager(model)

                class Process:
                    pid = 999999
                    def __init__(self, command, **kwargs):
                        output = Path(command[command.index("--output") + 1])
                        output.write_text(json.dumps({"summary": {"captures_read": 1}}))
                        masks = Path(command[command.index("--masks-output") + 1])
                        masks.mkdir(parents=True)
                        (masks / "index.json").write_text(json.dumps({"schema_version": "wrong"}))
                    def poll(self): return exit_code
                    def wait(self): return exit_code

                with patch("pdse.runtime.jobs.subprocess.Popen", Process):
                    job = manager.create(library, "inference", source=source, device="cpu", gpu_index=0,
                                         timeout_ms=1000, max_frames=1)
                    manager.jobs[job["id"]]["thread"].join(3)
                final = manager.get(job["id"])
                self.assertEqual(final["status"], "failed", final)
                self.assertIsNone(final["masks_path"])
                self.assertEqual(list((library.root / "masks").iterdir()), [])
                self.assertFalse(list((library.root / ".jobs").glob("*.masks")))
                self.assertIsNone(manager.active)

    def test_recording_uses_orbbec_process_and_validates_rgbd_before_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = ResourceLibrary(base / "outputs", [base])
            camera_library = base / "libk4a.so"; camera_library.touch()
            manager = JobManager(base / "model.onnx", camera_library)
            calls = []

            class Process:
                pid = 999999
                def __init__(self, command, **kwargs):
                    calls.append(command)
                    Path(command[command.index("--output") + 1]).write_bytes(b"recorded")
                    Path(command[command.index("--preview") + 1]).write_bytes(b"jpeg")
                def poll(self): return 0
                def wait(self): return 0

            class Playback:
                def __init__(self, path): self.path = path; self.reads = 0
                def __enter__(self): return self
                def read(self):
                    from types import SimpleNamespace
                    self.reads += 1
                    return SimpleNamespace(depth=b"depth" if self.reads > 1 else None, infrared=b"ir")
                def __exit__(self, *args): pass

            with patch("pdse.runtime.jobs.subprocess.Popen", Process), patch("pdse.runtime.jobs.RGBDRecording", Playback):
                job = manager.create(library, "recording", name="camera", duration=20, fps=15, color="720p", depth="NFOV_UNBINNED")
                manager.jobs[job["id"]]["thread"].join(3)
            final = manager.get(job["id"])
            self.assertEqual(final["status"], "completed", final)
            self.assertIn("orbbec-exec", calls[0][1])
            self.assertIn("pdse.runtime.capture", calls[0])
            self.assertRegex(final["filename"], r"^camera_720p_NFOV_UNBINNED_15fps-[0-9a-f]{8}\.mkv$")
            self.assertTrue((library.root / "videos" / final["filename"]).is_file())
            self.assertEqual(len(list((library.root / "videos").glob("*.mkv"))), 1)
            self.assertFalse(list((library.root / "videos").glob(".*partial*")))
            self.assertFalse(list((library.root / ".jobs").glob("*.jpg")))

    def test_preview_rejects_stale_frames_and_finished_or_inference_jobs(self):
        import os
        import time
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "live.jpg"
            manager = JobManager(Path(temporary) / "model.onnx")
            state = {"info": {"kind": "recording", "status": "running"}, "preview": path}
            manager.jobs["job"] = state
            with self.assertRaises(FileNotFoundError):
                manager.preview("job")
            path.write_bytes(b"latest jpeg")
            self.assertEqual(manager.preview("job"), b"latest jpeg")
            os.utime(path, (time.time() - 5, time.time() - 5))
            with self.assertRaises(FileNotFoundError):
                manager.preview("job")
            path.touch()
            for kind, status in (("inference", "running"), ("recording", "completed"), ("recording", "stopping")):
                state["info"].update(kind=kind, status=status)
                with self.assertRaises(FileNotFoundError):
                    manager.preview("job")

    def test_cancel_interrupts_child_and_discards_partial_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = ResourceLibrary(base / "outputs", [base])
            model = base / "model.onnx"; model.touch()
            source = library.root / "videos/input.mkv"; source.write_bytes(b"video")
            manager = JobManager(model)
            launched, interrupted = threading.Event(), threading.Event()

            class Process:
                pid = 999999
                def __init__(self, command, **kwargs):
                    output = Path(command[command.index("--output") + 1])
                    (output.parent / ("." + output.name + "-abc.tmp")).write_text("partial")
                    masks = Path(command[command.index("--masks-output") + 1])
                    masks.parent.mkdir(parents=True)
                    (masks.parent / ".masks-interrupted").mkdir()
                    launched.set()
                def poll(self): return 130 if interrupted.is_set() else None
                def wait(self): return 130

            with patch("pdse.runtime.jobs.subprocess.Popen", Process), patch.object(manager, "_signal", lambda *args: interrupted.set()):
                job = manager.create(library, "inference", source=source, device="cpu", gpu_index=0, timeout_ms=1000, max_frames=0)
                self.assertTrue(launched.wait(2))
                manager.stop(job["id"])
                manager.jobs[job["id"]]["thread"].join(3)
            self.assertEqual(manager.get(job["id"])["status"], "cancelled")
            self.assertEqual(list((library.root / "json").iterdir()), [])
            self.assertEqual(list((library.root / "masks").iterdir()), [])
            self.assertFalse(list((library.root / ".jobs").glob("*.masks")))
            self.assertEqual(manager.event_snapshot()["job"]["status"], "cancelled")


@unittest.skipUnless(HAS_HTTP, "Install pdse[api] to test event streams")
class JobEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_notifies_progress_completion_and_changes_during_subscription(self):
        from pdse.api.app import create_app
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            manager = JobManager(base / "model.onnx")
            app = create_app(base, [base], manager=manager)
            endpoint = next(route.endpoint for route in app.routes if route.path == "/api/v1/jobs/events")

            class Request:
                async def is_disconnected(self): return False

            response = endpoint(Request())
            self.assertEqual(response.media_type, "text/event-stream")
            self.assertEqual(response.headers["cache-control"], "no-store")
            stream = response.body_iterator
            self.assertIn("retry: 15000", await stream.__anext__())
            manager._publish({"id": "one", "status": "running", "captures_read": 30})
            progress = await stream.__anext__()
            self.assertIn("event: job-update", progress)
            self.assertIn('"captures_read": 30', progress)
            # A fast completion followed by another job must still trigger sync.
            manager._publish({"id": "one", "status": "completed"}, finished=True)
            manager._publish({"id": "two", "status": "running"})
            self.assertIn("event: jobs-finished", await stream.__anext__())
            manager.close()
            with self.assertRaises(StopAsyncIteration):
                await stream.__anext__()

    async def test_changes_after_headers_baseline_are_not_lost(self):
        from pdse.api.app import create_app
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            manager = JobManager(base / "model.onnx")
            app = create_app(base, [base], manager=manager)
            endpoint = next(route.endpoint for route in app.routes if route.path == "/api/v1/jobs/events")

            class Request:
                async def is_disconnected(self): return False

            response = endpoint(Request())
            manager._publish({"id": "fast", "status": "failed"}, finished=True)
            stream = response.body_iterator
            await stream.__anext__()
            self.assertIn("event: jobs-finished", await stream.__anext__())
            await stream.aclose()
            manager.close()


if __name__ == "__main__":
    unittest.main()
