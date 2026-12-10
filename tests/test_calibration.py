"""Calibration lifecycle tests use fake cameras/processes, never actual hardware."""

import json
import importlib.util
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pdse.inputs.cameras.config import CameraConfig
from pdse.runtime.calibration import run
from pdse.runtime.jobs import JobManager
from pdse.utils.geometry.floor import orientation
from pdse.utils.storage.calibrations import list_calibrations, publish_snapshot, save_calibration
from pdse.utils.storage.library import ResourceLibrary


SESSION = "1" * 32
ATTEMPT = "2" * 32
ROTATION = [0, -1, 0, 0, 0, 1, -1, 0, 0]
RESULT = {"status": "accepted", "plane": {"n": [0, -1, 0], "p": [0, 1500, 2000], "d": 1500},
          "quality": {"total_frames": 10, "accepted_frames": 10, "rms_mm": 4}}
REFERENCE = {**RESULT, "schema_version": "pdse.floor-calibration.v1", "coordinate_system": "depth_camera",
             "position_unit": "mm", "serial_number": "camera-test", "created": 100,
             "plane": {**RESULT["plane"], "p_unit": "mm", "d_unit": "mm"}}


def live_state(job_id=SESSION, updated=None):
    return {"session_id": job_id, "updated": updated or time.time(), "imu": {"camera_tilt_degrees": 0},
            "cloud": {"points": [[0, 1500, 2000]], "age_seconds": 0}, "imu_age_seconds": 0,
            "calibration": {"id": None, "status": "idle", "elapsed_seconds": 0, "result": None}, "saved": None}


class GeometryTests(unittest.TestCase):
    def test_discovery_preserves_coefficients_and_skips_unsafe_or_invalid_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            path = save_calibration(base, SESSION, ATTEMPT, REFERENCE)
            newer = save_calibration(base, SESSION, "3" * 32, {**REFERENCE, "created": 200})
            (base / "alias.json").symlink_to(path)
            (base / "incomplete.json").write_text("{")
            invalid = [None, [], {**REFERENCE, "status": "rejected"},
                       {**REFERENCE, "plane": {**REFERENCE["plane"], "n": [0, 0, 0]}},
                       {**REFERENCE, "plane": {**REFERENCE["plane"], "d": 1400}},
                       {**REFERENCE, "plane": {**REFERENCE["plane"], "p_unit": "m"}},
                       {**REFERENCE, "created": float("nan")}]
            for i, data in enumerate(invalid):
                (base / (str(i) + ".json")).write_text(json.dumps(data))
            discovered = list_calibrations(base)
            self.assertEqual([item["path"] for item in discovered], [str(newer), str(path)])
            self.assertEqual(discovered[0]["result"], {**REFERENCE, "created": 200})
            self.assertEqual(json.loads(path.read_text()), REFERENCE)

    def test_imu_direction_rotation_and_default_vertical_tilt(self):
        sample = {"acceleration_m_s2": [0, 0, -9.81], "angular_velocity_rad_s": [0.017, 0.007, 0.006]}
        measured = orientation(sample, ROTATION)
        self.assertEqual(measured["gravity_direction_depth"], [0, 1, 0])
        self.assertEqual(measured["camera_tilt_degrees"], 0)
        theta = math.radians(25)
        sample["acceleration_m_s2"] = [9.81 * math.sin(theta), 0, -9.81 * math.cos(theta)]
        self.assertAlmostEqual(orientation(sample, ROTATION)["camera_tilt_degrees"], 25)
        with self.assertRaises(ValueError):
            orientation({"acceleration_m_s2": [0, 0, 0], "angular_velocity_rad_s": [0, 0, 0]}, ROTATION)

    def test_saved_results_are_separate_from_live_snapshots_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            path = save_calibration(base, SESSION, ATTEMPT, RESULT)
            with self.assertRaises(FileExistsError):
                save_calibration(base, SESSION, ATTEMPT, {**RESULT, "other": True})
            self.assertEqual(json.loads(path.read_text()), RESULT)
            with self.assertRaises(ValueError):
                save_calibration(base, SESSION, "../invalid", RESULT)
            with self.assertRaises(ValueError):
                save_calibration(base, SESSION, "3" * 32, {"status": "rejected"})
            snapshot = base / "live.json"
            publish_snapshot(snapshot, {"value": 1})
            publish_snapshot(snapshot, {"value": 2})
            self.assertEqual(json.loads(snapshot.read_text()), {"value": 2})
            self.assertFalse(snapshot.with_suffix(".json.tmp").exists())


class WorkerTests(unittest.TestCase):
    def exercise(self, accepted=True, camera_failure=False, fit_pending=False):
        stop, clock, calls = threading.Event(), [0.0], []
        solving, continue_fit = threading.Event(), threading.Event()

        class Camera:
            def __enter__(self): calls.append("open"); return self
            def __exit__(self, *args): calls.append("close")
            def start_imu(self): return {"serial_number": "camera-test", "accel_to_depth_rotation": ROTATION}
            def read(self):
                clock[0] += 0.1
                if camera_failure: raise RuntimeError("Camera disconnected")
                if clock[0] > 10:
                    time.sleep(0.001)
                if fit_pending and clock[0] > 10.2 and solving.is_set() and not continue_fit.is_set():
                    calls.append("capture continued during fit")
                    continue_fit.set()
                if clock[0] > 11: stop.set()
                return SimpleNamespace(frame_id=int(clock[0] * 10))
            def read_imu(self):
                stamp = 1000000 + round(clock[0] * 1000000)
                return [{"acc_timestamp_usec": stamp, "gyro_timestamp_usec": stamp,
                         "acceleration_m_s2": [0, 0, -9.81], "angular_velocity_rad_s": [0, 0, 0]}]
            def point_cloud(self):
                stamp = 1000000 + round(clock[0] * 1000000)
                return {"timestamp_usec": stamp, "points": [[0, 1500, 2000]] * 5000}

        class Solver:
            def solve(self, samples, frames, rotation, age):
                solving.set()
                if fit_pending and not continue_fit.wait(2):
                    raise RuntimeError("Camera capture blocked during geometry fitting")
                calls.append((len(samples), len(frames), rotation, age))
                return dict(RESULT) if accepted else {"status": "rejected", "plane": None, "rejection_reasons": ["gravity_direction_drift"]}

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            command, snapshot = base / "command.json", base / "live.json"
            publish_snapshot(command, {"id": ATTEMPT})
            with patch("pdse.runtime.calibration.create_camera", return_value=Camera()) as factory, patch("builtins.print"):
                if camera_failure:
                    with self.assertRaisesRegex(RuntimeError, "disconnected"):
                        run(CameraConfig(), snapshot, command, base, SESSION, stop, solver=Solver(), clock=lambda: clock[0])
                else:
                    run(CameraConfig(), snapshot, command, base, SESSION, stop, solver=Solver(), clock=lambda: clock[0])
                    data = json.loads(snapshot.read_text())
                    self.assertEqual(data["calibration"]["status"], "accepted" if accepted else "rejected")
                    self.assertLessEqual(len(data["cloud"]["points"]), 4000)
                    self.assertEqual(data["cloud"]["source_points"], 5000)
                    self.assertEqual(data["imu"]["camera_tilt_degrees"], 0)
                    self.assertEqual(data["saved"] is not None, accepted)
                    self.assertEqual(len(list(base.glob(SESSION + "-*.json"))), int(accepted))
                    if accepted:
                        self.assertTrue(data["saved"]["orientation_matches"])
            factory.assert_called_once()
            self.assertEqual(calls[0], "open")
            self.assertEqual(calls[-1], "close")
            if not camera_failure:
                solve = next(item for item in calls if isinstance(item, tuple))
                self.assertGreater(solve[0], 90)
                self.assertLessEqual(solve[1], 32)
            if fit_pending:
                self.assertIn("capture continued during fit", calls)

    def test_one_camera_provides_live_data_and_saved_calibration(self): self.exercise()
    def test_rejected_window_does_not_create_a_calibration(self): self.exercise(accepted=False)
    def test_disconnection_closes_the_camera(self): self.exercise(camera_failure=True)
    def test_fitting_does_not_block_live_camera_capture(self): self.exercise(fit_pending=True)


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.library = ResourceLibrary(self.base / "outputs", [self.base])
        camera = self.base / "libk4a.so"
        camera.touch()
        self.manager = JobManager(self.base / "model.onnx", camera)

    def state(self):
        state = {"info": {"id": SESSION, "kind": "calibration", "status": "running", "error": None},
                 "snapshot": self.library.root / ".jobs/live.json", "command": self.library.root / ".jobs/command.json",
                 "live": None, "live_mtime": None, "live_revision": 0, "pending_attempt": None}
        self.manager.jobs[SESSION] = state
        return state

    def test_stale_and_stopped_streams_clear_imu_and_cloud_but_keep_saved_results(self):
        state = self.state()
        state["live"] = {**live_state(), "saved": {"result": RESULT}}
        self.assertEqual(self.manager.calibration_snapshot(SESSION)["status"], "live")
        state["live"]["updated"] = time.time() - 4
        stale = self.manager.calibration_snapshot(SESSION)
        self.assertEqual(stale["status"], "stale")
        self.assertIsNone(stale["imu"])
        self.assertIsNone(stale["cloud"])
        self.assertEqual(self.manager.calibration_result(SESSION), RESULT)
        state["info"]["status"] = "cancelled"
        self.assertEqual(self.manager.calibration_snapshot(SESSION)["status"], "stopped")

    def test_calibration_request_requires_live_data_and_rejects_duplicate_requests(self):
        state = self.state()
        with self.assertRaises(RuntimeError): self.manager.calibrate(SESSION)
        publish_snapshot(state["snapshot"], live_state())
        self.manager._read_calibration(state)
        attempt = self.manager.calibrate(SESSION)
        self.assertEqual(json.loads(state["command"].read_text())["id"], attempt["id"])
        with self.assertRaises(RuntimeError): self.manager.calibrate(SESSION)
        self.assertIsNone(self.manager.wait_for_calibration(SESSION, 0, timeout=0).get("error"))
        state["command"].unlink()
        complete = live_state()
        complete["calibration"].update(id=attempt["id"], status="rejected")
        publish_snapshot(state["snapshot"], complete)
        self.manager._read_calibration(state)
        self.assertIsNone(state["pending_attempt"])
        self.assertNotEqual(self.manager.calibrate(SESSION)["id"], attempt["id"])

    def test_session_uses_orbbec_worker_and_reserves_camera_against_recording(self):
        entered, release = threading.Event(), threading.Event()
        commands = []
        class Process:
            pid = 999999
            def __init__(self, command, **options): commands.append(command); entered.set()
            def poll(self): return 0 if release.is_set() else None
            def wait(self, **kwargs): release.set(); return 0
        with patch("pdse.runtime.jobs.subprocess.Popen", Process), patch.object(self.manager, "_signal", side_effect=lambda *_: release.set()):
            job = self.manager.create(self.library, "calibration", duration=600)
            self.assertTrue(entered.wait(2))
            with self.assertRaises(RuntimeError):
                self.manager.create(self.library, "recording", name="test", color="720p", depth="NFOV_UNBINNED", fps=15, duration=10)
            self.manager.stop(job["id"])
            self.manager.jobs[job["id"]]["thread"].join(3)
        self.assertIn("orbbec-exec", commands[0][1])
        self.assertIn("pdse.runtime.calibration", commands[0])
        self.assertEqual(self.manager.get(job["id"])["status"], "cancelled")
        self.assertIsNone(self.manager.active)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")), "API test dependencies are unavailable")
class HTTPTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.base = base
        class Jobs:
            def __init__(self): self.calls = []
            def close(self): pass
            def create(self, store, kind, **options):
                self.calls.append((store.root, kind, options))
                return {"id": SESSION, "kind": kind, "status": "running"}
            def calibrate(self, job_id): return {"id": ATTEMPT, "status": "collecting"}
            def calibration_snapshot(self, job_id):
                return {**live_state(job_id), "revision": 1, "status": "stopped", "job_status": "completed", "imu": None, "cloud": None}
            def calibration_result(self, job_id):
                if job_id != SESSION: raise FileNotFoundError("No accepted calibration")
                return RESULT
        self.jobs = Jobs()
        self.client = TestClient(create_app(base, [base], manager=self.jobs))
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))

    def test_start_and_trigger_delegate_to_the_camera_session(self):
        response = self.client.post("/api/v1/jobs/calibration")
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.jobs.calls[0][1:], ("calibration", {"duration": 600}))
        response = self.client.post("/api/v1/jobs/{}/calibrate".format(SESSION))
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["id"], ATTEMPT)

    def test_state_and_result_preserve_units_and_disable_caching(self):
        response = self.client.get("/api/v1/jobs/{}/calibration".format(SESSION))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertIsNone(response.json()["imu"])
        response = self.client.get("/api/v1/jobs/{}/calibration/result".format(SESSION))
        self.assertEqual(response.json()["plane"]["d"], 1500)
        self.assertIn("attachment", response.headers["content-disposition"])
        self.assertEqual(self.client.get("/api/v1/jobs/missing/calibration/result").status_code, 404)

    def test_saved_references_are_available_without_camera_jobs(self):
        path = save_calibration(self.base / "outputs/calibrations", SESSION, ATTEMPT, REFERENCE)
        response = self.client.get("/api/v1/calibrations")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["items"][0]["path"], str(path))
        self.assertEqual(response.json()["items"][0]["result"], REFERENCE)
        self.assertEqual(self.jobs.calls, [])
        self.assertEqual(self.client.get("/api/v1/calibrations", params={"directory": "/etc"}).status_code, 400)

    def test_event_stream_sends_terminal_state_without_opening_a_camera(self):
        response = self.client.get("/api/v1/jobs/{}/calibration/events".format(SESSION))
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: calibration-update", response.text)
        self.assertIn('"job_status": "completed"', response.text)
        self.assertEqual(self.jobs.calls, [])


if __name__ == "__main__":
    unittest.main()
