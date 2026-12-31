"""Test camera discovery and its exclusion from capture without USB devices."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from pdse.runtime import camera_discovery
from pdse.runtime.jobs import CAMERA_JOBS, JobManager
from pdse.utils.adapters.k4a.sensor import camera_devices


HTTP = all(importlib.util.find_spec(name) for name in ("fastapi", "httpx"))
ENDPOINT = "/api/v1/rigs/devices"
CAMERAS = [{"index": 0, "serial_number": "001-A"}, {"index": 2, "serial_number": "002-B"}]


class DiscoveryTests(unittest.TestCase):
    @patch("pdse.utils.adapters.k4a.sensor.NativeLibrary")
    def test_optional_native_binding_never_starts_a_stream(self, native):
        library = native.return_value
        library.lib.pdse_camera_devices.return_value = b'{"devices":[]}'
        library.read_json.side_effect = json.loads
        self.assertEqual(camera_devices(), {"devices": []})
        library.lib.pdse_camera_devices.assert_called_once_with()
        library.lib.pdse_camera_open.assert_not_called()
        del library.lib.pdse_camera_devices
        with self.assertRaisesRegex(RuntimeError, "Rebuild.*pdse_k4a"):
            camera_devices()

    @patch("pdse.runtime.camera_discovery.subprocess.run")
    @patch("pdse.utils.adapters.k4a.sensor.camera_devices")
    def test_worker_launch_and_errors(self, discover, run):
        def worker(command, **kwargs):
            self.assertEqual(command[0], "sh")
            self.assertEqual(Path(command[1]).name, "orbbec-exec")
            self.assertEqual(command[2:5], [sys.executable, "-m", "pdse.runtime.camera_discovery"])
            self.assertTrue(Path(command[-1]).is_absolute())
            self.assertIn("PYTHONPATH", kwargs["env"])
            self.assertGreater(kwargs["timeout"], 0)
            with patch.object(sys, "argv", command[4:]):
                camera_discovery.main()

        run.side_effect = worker
        for devices in ([], CAMERAS[:1], CAMERAS):
            discover.return_value = {"devices": devices}
            self.assertEqual(camera_discovery.discover_cameras(), {"devices": devices})
            self.assertFalse(Path(run.call_args.args[0][-1]).parent.exists())
        discover.side_effect = RuntimeError("Rebuild the pdse_k4a target")
        with self.assertRaisesRegex(RuntimeError, "Rebuild"):
            camera_discovery.discover_cameras()
        run.side_effect = subprocess.TimeoutExpired("scan", 15)
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            camera_discovery.discover_cameras()
        run.side_effect = subprocess.CalledProcessError(1, "scan")
        with self.assertRaisesRegex(RuntimeError, "discovery failed"):
            camera_discovery.discover_cameras()

    def test_reject_ambiguous_or_malformed_identities(self):
        for devices in (None, {}, [None], [CAMERAS[0], dict(CAMERAS[1], index=0)],
                        [CAMERAS[0], dict(CAMERAS[0], index=2)], [dict(CAMERAS[0], index=True)],
                        [dict(CAMERAS[0], index=256)], [dict(CAMERAS[0], serial_number=" ")]):
            with self.subTest(devices=devices), self.assertRaises(RuntimeError):
                camera_discovery._validated_devices({"devices": devices})

    @patch("pdse.runtime.jobs.discover_cameras")
    def test_concurrent_scans_share_worker_while_capture_is_excluded(self, discover):
        manager = JobManager("unused", camera_library=__file__)
        entered, release, shared = threading.Event(), threading.Event(), threading.Event()

        def wait_for_release():
            entered.set()
            self.assertTrue(release.wait(5))
            return {"devices": CAMERAS}

        discover.side_effect = wait_for_release
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(manager.camera_devices)
            self.assertTrue(entered.wait(2))
            try:
                self.assertEqual(manager.list(), [])
                for kind in CAMERA_JOBS:
                    with self.assertRaisesRegex(RuntimeError, "discovery"):
                        manager.create(None, kind)
                result = manager._discovery.result

                def wait_for_shared_scan():
                    shared.set()
                    return result(timeout=5)

                with patch.object(manager._discovery, "result", side_effect=wait_for_shared_scan):
                    second = pool.submit(manager.camera_devices)
                    self.assertTrue(shared.wait(2))
            finally:
                release.set()
            self.assertEqual(first.result(), second.result())
        discover.assert_called_once_with()

    @unittest.skipUnless(HTTP, "Install pdse[api] and httpx")
    @patch("pdse.runtime.jobs.discover_cameras")
    def test_api_rescans_on_demand_and_recovers_after_failure(self, discover):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app

        with TemporaryDirectory() as name:
            root = Path(name)
            manager = JobManager(root / "model", camera_library=root / "sdk")
            with TestClient(create_app(root, [root], manager=manager)) as client:
                initial_outputs = set((root / "outputs").rglob("*"))
                self.assertEqual(client.get(ENDPOINT).status_code, 409)
                manager.camera_library.touch()
                manager.active = "in-use"
                self.assertEqual(client.get(ENDPOINT).status_code, 409)
                discover.assert_not_called()
                manager.active = None
                discover.side_effect = [RuntimeError("USB busy"), {"devices": []}, {"devices": CAMERAS}]
                failed = client.get(ENDPOINT)
                self.assertEqual(failed.status_code, 409)
                self.assertEqual(failed.json()["detail"], "USB busy")
                for devices in ([], CAMERAS):
                    response = client.get(ENDPOINT)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    self.assertEqual(response.json(), {"devices": devices})
                self.assertEqual(manager.list(), [])
                self.assertEqual(set((root / "outputs").rglob("*")), initial_outputs)
