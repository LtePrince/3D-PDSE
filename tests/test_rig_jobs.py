"""Drive the HTTP job lifecycle with temporary storage and synthetic camera inputs."""

from dataclasses import replace
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.pipeline.rig import calibrate_rig, check_overlap
from pdse.runtime import rig_analysis, rig_capture
from pdse.runtime.jobs import JobManager
from pdse.runtime.rig_preview import MAX_SNAPSHOT_BYTES, RigPreview
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rig_pairs import describe_capture, write_pair
from pdse.types.frames import Image
from pdse.utils.storage.rigs import RigRepository
from test_rig_capture import frame
from test_rig_calibration import cv, synthetic_sequence
from test_rig_preview import publish_calibration, rig_cameras


API = "/api/v1"
HTTP = all(importlib.util.find_spec(module) for module in ("fastapi", "httpx"))
GEOMETRY = hasattr(getattr(cv, "aruco", None), "CharucoDetector") and importlib.util.find_spec("scipy")


def write_pairs(path, total=1, views=None):
    path.mkdir()
    cameras = rig_cameras()
    for i in range(1, total + 1):
        a, b = frame(70000 * i), frame(70000 * i + 175, b"b")
        if views:
            a, b = (replace(item, color=replace(item.color, data=data, width=1280, height=720))
                    for item, data in zip((a, b), views[i - 1]))
        write_pair(path, i, cameras, (a, b), RigCaptureConfig(), 15, 15)


class Worker:
    def __init__(self, code=0):
        self.code = code

    def poll(self):
        return self.code

    def wait(self):
        return self.code


class RigLevelStorageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = RigRepository(Path(directory.name) / "rigs")
        self.repo.root.mkdir()
        serial, lens = rig_cameras()[0]
        self.gravity = {"serial_a": serial, "calibration_a": lens.identifier, "status": "gravity",
                        "up": [0, -1, 0], "tilt_degrees": 0}

    def test_extrinsics_preserve_optional_master_reference(self):
        plane = {"n": [0, -1, 0], "p": [0, 1500, 2000], "d": 1500, "p_unit": "mm", "d_unit": "mm"}
        floor = dict(self.gravity, status="floor", plane=plane)
        for index, fields in enumerate(({}, {"level": self.gravity}, {"level": floor})):
            key = str(index) * 32
            publish_calibration(self.repo, key, index, **fields)
            record = self.repo.read("calibrations", key)
            if fields:
                self.assertEqual(record["level"], fields["level"])
            else:
                self.assertNotIn("level", record)

    def test_invalid_or_mismatched_level_leaves_extrinsics_usable(self):
        for index, change in enumerate(({"serial_a": "B"}, {"calibration_a": "other"}, {"up": [0, 0, 0]})):
            key = str(index) * 32
            level = {**self.gravity, **change}
            path = publish_calibration(self.repo, key, index, level=level)
            saved = json.loads(path.read_text())
            self.assertNotIn("level", saved)
            original = json.dumps(dict(saved, level=level))
            path.write_text(original)
            self.assertEqual(self.repo.read("calibrations", key), saved)
            self.assertEqual(path.read_text(), original)


@unittest.skipUnless(HTTP, "Install pdse[api] and httpx")
class RigHttpCase(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.base = root / "outputs"
        self.repo = RigRepository(self.base / "rigs")
        self.manager = JobManager(root / "no-model", camera_library=root / "sdk")
        self.manager.camera_library.touch()
        self.client = TestClient(create_app(root, [root], manager=self.manager))
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))

    def start(self, action, **request):
        response = self.client.post(API + "/jobs/rig-" + action, json=request)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def finish(self, key, status="completed"):
        self.manager.jobs[key]["thread"].join(10)
        info = self.manager.get(key)
        self.assertEqual(info["status"], status, info)
        self.assertIsNone(self.manager.active)
        self.assertFalse(list((self.base / ".jobs").glob("*.rig-*")))
        return info


class RigJobTests(RigHttpCase):
    def capture(self, count=1, views=None):
        def run(command, **kwargs):
            self.assertIn("orbbec-exec", command[1])
            self.assertIn("pdse.runtime.rig_capture", command)
            self.assertNotIn("--master-serial", command)
            self.assertNotIn("--subordinate-serial", command)
            self.assertEqual(command[command.index("--offset-us") + 1], "160")
            self.assertEqual(Path(command[command.index("--rig-root") + 1]), self.repo.root)
            write_pairs(Path(command[command.index("--output") + 1]), count, views)
            return Worker()
        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("capture", color="720p", count=count)
            result = self.finish(key)
            self.assertEqual(result["output_id"], key)
            self.assertNotIn("calibration_id", result)
        return key

    def test_capture_history_reopens_with_validated_previews_and_no_loose_resources(self):
        key = self.capture()
        history = self.client.get(API + "/rigs").json()
        self.assertEqual(history["directory"], str(self.base))
        self.assertEqual(history["captures"][0]["max_skew_us"], 15)
        self.assertNotIn("calibration_id", history["captures"][0])
        self.assertEqual(RigRepository(self.repo.root).list()["captures"][0]["id"], key)
        self.assertEqual(self.client.get(API + "/resources").json()["items"], [])
        url = API + "/rigs/captures/" + key + "/pairs/1/preview"
        for side in "ab":
            response = self.client.get(url, params={"camera": side})
            self.assertEqual(response.content, frame(0, side.encode()).color.data)
        self.assertEqual(self.client.get(url, params={"camera": "c"}).status_code, 422)
        pair = self.repo.root / "captures" / key / "0001"
        self.assertEqual(self.client.request("DELETE", API + "/resources/file",
                                            json={"path": str(pair / "a")}).status_code, 400)
        (pair / "a" / "depth.raw").write_bytes(b"c" * 8)
        self.assertEqual(self.client.get(url, params={"camera": "a"}).status_code, 400)

    def test_legacy_extrinsics_are_ignored_without_rewriting_files_or_skipping_factory_checks(self):
        key = self.capture(2)
        folder = self.repo.path("captures", key)
        pair = folder / "0001" / "pair.json"
        originals = {}
        for path, old_id in ((folder / "manifest.json", "1" * 32), (pair, "2" * 32),
                             (folder / "0002" / "pair.json", None)):
            originals[path] = json.dumps(dict(json.loads(path.read_text()), calibration_id=old_id))
            path.write_text(originals[path])
        record, = self.client.get(API + "/rigs").json()["captures"]
        self.assertNotIn("calibration_id", record)
        self.assertNotIn("calibration_id", describe_capture(folder, record["settings"]))
        url = API + "/rigs/captures/" + key + "/pairs/1/preview?camera=a"
        self.assertEqual(self.client.get(url).status_code, 200)
        for path, original in originals.items():
            self.assertEqual(path.read_text(), original)
        data = json.loads(pair.read_text())
        data["a"]["calibration_id"] = "wrong"
        pair.write_text(json.dumps(data))
        self.assertEqual(self.client.get(url).status_code, 400)

    def test_invalid_settings_and_unknown_inputs_do_not_start_workers(self):
        for body in ({"master_index": 1}, {"count": True}, {"delay": -1}, {"exposure_us": 100},
                     {"offset_us": 90}, {"fps": 30, "depth": "WFOV_UNBINNED"}, {"output": "/tmp"},
                     {"name": "   "}, {"calibration_id": "1" * 32}):
            res = self.client.post(API + "/jobs/rig-capture", json=body)
            self.assertEqual(res.status_code, 422, res.text)
        url = API + "/jobs/rig-calibration"
        self.assertEqual(self.client.post(url, json={"capture_id": "../raw"}).status_code, 422)
        self.assertEqual(self.client.post(url, json={"capture_id": "a" * 32}).status_code, 404)
        self.assertEqual(self.manager.list(), [])
        key = self.capture()
        self.assertEqual(self.client.post(url, json={"capture_id": key}).status_code, 400)
        self.assertIsNone(self.manager.active)

    def test_board_download_matches_printable_target(self):
        target = Path(__file__).resolve().parents[1] / "tools" / "charuco-7x5-35mm.pdf"
        pdf = self.client.get(API + "/rigs/board.pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertIn(target.name, pdf.headers["content-disposition"])
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertEqual(pdf.content, target.read_bytes())

    def test_both_endpoints_reject_invalid_or_ambiguous_serials_before_start(self):
        invalid = [{"master_serial": "A"}, {"subordinate_serial": "B"},
                   {"master_serial": None, "subordinate_serial": None}]
        for serial in ("A", "", " B", "B ", "B C", "B\x00C", "--live", "B" * 129, 1, None):
            invalid.append({"master_serial": "A", "subordinate_serial": serial})
        for action in ("preview", "capture"):
            url = API + "/jobs/rig-" + action
            for body in invalid:
                with self.subTest(action=action, body=body):
                    self.assertEqual(self.client.post(url, json=body).status_code, 422)
        self.assertEqual(self.manager.list(), [])

    def test_preview_passes_selected_devices_through_worker_cli(self):
        with patch("pdse.runtime.jobs.subprocess.Popen", return_value=Worker()) as worker:
            key = self.start("preview", master_index=1, subordinate_index=0,
                             master_serial="001-A", subordinate_serial="002-B")
            self.finish(key)
        command = worker.call_args.args[0]
        self.assertEqual(Path(command[command.index("--rig-root") + 1]), self.repo.root)
        self.assertNotIn("--extrinsics", command)
        with patch.object(rig_capture.signal, "signal"), patch.object(rig_capture, "photograph_pairs") as capture:
            rig_capture.main(command[command.index("pdse.runtime.rig_capture") + 1:])
        rig = capture.call_args.args[1]
        self.assertEqual((rig.master_index, rig.master_serial, rig.subordinate_index, rig.subordinate_serial),
                         (1, "001-A", 0, "002-B"))

    def test_capture_does_not_publish_pairs_from_different_devices(self):
        def run(command, **kwargs):
            write_pairs(Path(command[command.index("--output") + 1]))
            return Worker()

        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("capture", color="720p", count=1, master_serial="B", subordinate_serial="A")
            self.assertIn("Rescan", self.finish(key, "failed")["error"])
        self.assertFalse(self.repo.list()["captures"])

    def test_interruption_keeps_complete_pairs_and_releases_live_previews(self):
        ready, release = threading.Event(), threading.Event()

        def run(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            preview = Path(command[command.index("--preview") + 1])
            write_pairs(output)
            (output / ".pair").mkdir()
            preview.write_bytes(b"image-a")
            preview.with_suffix(".b.jpg").write_bytes(b"image-b")
            ready.set()
            release.wait(5)
            return Worker(130)

        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("capture", count=3, color="720p")
            try:
                self.assertTrue(ready.wait(3))
                self.assertFalse(self.repo.list()["captures"])
                url = API + "/jobs/" + key
                for side in "ab":
                    preview = self.client.get(url + "/preview", params={"camera": side})
                    self.assertEqual(preview.content, ("image-" + side).encode())
                self.assertEqual(self.client.post(API + "/jobs/photo", json={}).status_code, 409)
                self.assertEqual(self.client.post(url + "/stop").json()["status"], "stopping")
            finally:
                release.set()
            self.assertEqual(self.finish(key, "cancelled")["captures_read"], 1)
        self.assertFalse(self.repo.list()["captures"][0]["complete"])
        self.assertFalse((self.repo.root / "captures" / key / ".pair").exists())
        self.assertFalse(list((self.base / ".jobs").glob("*.jpg")))

    def test_preview_opens_once_then_publishes_only_the_requested_capture(self):
        ready, release = threading.Event(), threading.Event()
        paths = {}
        previous = publish_calibration(self.repo, "1" * 32, 10)

        def run(command, **kwargs):
            self.assertIn("--live", command)
            self.assertNotIn("--count", command)
            self.assertNotIn("--delay", command)
            self.assertEqual(Path(command[command.index("--extrinsics") + 1]), previous)
            preview = Path(command[command.index("--preview") + 1])
            paths["request"] = preview.with_suffix(".capture.json")
            paths["snapshot"] = preview.with_suffix(".live.json")
            paths["snapshot"].write_text(json.dumps({"mode": "cloud", "calibration_id": "1" * 32}))
            preview.write_bytes(b"a")
            preview.with_suffix(".b.jpg").write_bytes(b"b")
            ready.set()
            release.wait(5)
            write_pairs(Path(command[command.index("--output") + 1]), 2)
            return Worker()

        with patch("pdse.runtime.jobs.subprocess.Popen", side_effect=run) as worker:
            key = self.start("preview", color="720p", master_serial="A", subordinate_serial="B",
                             calibration_id="1" * 32)
            url = API + "/jobs/" + key
            try:
                self.assertTrue(ready.wait(3))
                self.assertIsNone(self.manager.get(key)["photo_count"])
                self.assertEqual(self.client.get(url + "/preview?camera=b").content, b"b")
                self.assertEqual(self.client.get(url + "/rig-preview").json()["calibration_id"], "1" * 32)
                os.utime(paths["snapshot"], (1, 1))
                self.assertEqual(self.client.get(url + "/rig-preview").status_code, 404)
                self.assertFalse(self.repo.list()["captures"])
                target = url + "/rig-capture"
                for bad in ({"count": 0}, {"name": " "}, {"delay": True}, {"fps": 5},
                            {"calibration_id": "1" * 32}):
                    self.assertEqual(self.client.post(target, json=bad).status_code, 422)
                self.assertEqual(self.client.post(target + "?directory=other", json={}).status_code, 409)
                self.assertFalse(paths["request"].exists())
                response = self.client.post(target, json={"name": "test", "count": 2, "delay": 3})
                self.assertEqual(response.status_code, 202, response.text)
                job = response.json()
                self.assertEqual((job["id"], job["kind"], job["photo_count"]), (key, "rig_capture", 2))
                self.assertNotIn("calibration_id", job)
                self.assertEqual(self.client.post(target, json={"count": 4}).status_code, 409)
                self.assertEqual(json.loads(paths["request"].read_text()), {"count": 2, "delay": 3})
                previous.unlink()
            finally:
                release.set()
            result = self.finish(key)
            self.assertEqual(result["output_id"], key)
            self.assertNotIn("calibration_id", result)
            worker.assert_called_once()
        folder = self.repo.path("captures", key)
        saved = json.loads((folder / "manifest.json").read_text())
        self.assertEqual((saved["count"], saved["name"], saved["settings"]["delay"]), (2, "test", 3))
        self.assertNotIn("calibration_id", saved)
        self.assertNotIn("calibration_id", saved["settings"])
        pair = json.loads((folder / "0001" / "pair.json").read_text())
        self.assertNotIn("calibration_id", pair)
        for side in "ab":
            self.assertEqual(saved["calibration_" + side], pair[side]["calibration_id"])
        self.assertFalse(paths["snapshot"].exists() or paths["request"].exists())
        self.assertEqual(self.client.get(url + "/rig-preview").status_code, 404)

    def test_preview_stop_or_expiry_never_creates_a_sequence(self):
        for cancel in (False, True):
            ready, release = threading.Event(), threading.Event()

            def run(command, **kwargs):
                ready.set()
                release.wait(5)
                return Worker()

            with self.subTest(cancel=cancel), patch("pdse.runtime.jobs.subprocess.Popen", run):
                key = self.start("preview")
                url = API + "/jobs/" + key
                try:
                    self.assertTrue(ready.wait(3))
                    self.assertEqual(self.client.post(API + "/jobs/rig-capture", json={}).status_code, 409)
                    if cancel:
                        self.assertEqual(self.client.post(url + "/stop").status_code, 200)
                        self.assertEqual(self.client.post(url + "/rig-capture", json={}).status_code, 409)
                finally:
                    release.set()
                self.assertIsNone(self.finish(key, "cancelled" if cancel else "completed")["output_id"])
                self.assertFalse(self.repo.list()["captures"])

    def test_paired_rgb_poll_distinguishes_warmup_fresh_stale_and_stopped(self):
        ready, release = threading.Event(), threading.Event()

        def run(command, **kwargs):
            ready.set()
            release.wait(5)
            return Worker()

        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("preview")
            url = API + "/jobs/" + key + "/rig-preview"
            paired = url + "?include_rgb=true"
            try:
                self.assertTrue(ready.wait(3))
                path = self.manager.jobs[key]["preview"]
                snapshot = path.with_suffix(".live.json")
                response = self.client.get(paired)
                self.assertEqual((response.status_code, response.content), (204, b""))
                self.assertEqual(response.headers["cache-control"], "no-store")
                publish_snapshot(snapshot, {"status": "starting"})
                self.assertEqual(self.client.get(paired).status_code, 204)
                self.assertEqual(self.client.get(url).status_code, 404)
                publish_snapshot(snapshot, {"mode": "rgb", "rgb_a": "QQ=="})
                self.assertEqual(self.client.get(paired).status_code, 204)
                snapshot.write_bytes(b"{")
                self.assertEqual(self.client.get(paired).status_code, 204)
                with RigPreview(path, rig_cameras()) as display:
                    display.publish((frame(1000, b"A"), frame(1161, b"B")), 1, 0)
                published = json.loads(snapshot.read_text())
                # Single-camera images can advance independently of the atomic snapshot.
                path.write_bytes(b"next-a")
                self.assertEqual(self.client.get(paired).json(), published)
                metadata = self.client.get(url).json()
                self.assertNotIn("rgb_a", metadata)
                self.assertNotIn("rgb_b", metadata)
                self.assertEqual(metadata["skew_us"], 1)
                os.utime(snapshot, (1, 1))
                self.assertEqual(self.client.get(paired).status_code, 204)
                with snapshot.open("wb") as stream:
                    stream.truncate(MAX_SNAPSHOT_BYTES + 1)
                self.assertEqual(self.client.get(paired).status_code, 204)
                self.client.post(API + "/jobs/" + key + "/stop")
                self.assertEqual(self.client.get(paired).status_code, 404)
            finally:
                release.set()
            self.finish(key, "cancelled")
        self.assertEqual(self.client.get(paired).status_code, 404)
        self.assertEqual(self.client.get(API + "/jobs/missing/rig-preview?include_rgb=true").status_code, 404)

    def test_preview_only_uses_validated_extrinsics_from_this_directory(self):
        for bad in ({"calibration_id": "../old"}, {"extrinsics": "/tmp/path"}, {"count": 1}, {"master_index": 1}):
            self.assertEqual(self.client.post(API + "/jobs/rig-preview", json=bad).status_code, 422)
        cid = "e" * 32
        self.assertEqual(self.client.post(API + "/jobs/rig-preview", json={"calibration_id": cid}).status_code, 404)
        manifest = publish_calibration(self.repo, cid, 20)
        with patch("pdse.runtime.jobs.subprocess.Popen", return_value=Worker()) as worker:
            key = self.start("preview", calibration_id=cid)
            self.assertEqual(self.finish(key)["calibration_id"], cid)
            command = worker.call_args.args[0]
            self.assertEqual(Path(command[command.index("--extrinsics") + 1]), manifest)
            self.assertNotIn("--rig-root", command)

    def test_bad_pair_and_symlinks_are_not_accepted(self):
        key = self.capture()
        directory = self.repo.root / "captures" / key
        pair = directory / "0001" / "pair.json"
        data = json.loads(pair.read_text())
        data["skew_us"] += 1
        pair.write_text(json.dumps(data))
        url = API + "/rigs/captures/" + key + "/pairs/1/preview?camera=b"
        self.assertEqual(self.client.get(url).status_code, 400)
        directory.rename(self.base / "elsewhere")
        directory.symlink_to(self.base / "elsewhere", target_is_directory=True)
        self.assertEqual(self.client.get(url).status_code, 400)
        self.assertFalse(self.repo.list()["captures"])

    def test_worker_failure_publishes_no_extrinsics(self):
        key = self.capture(5)
        with patch("pdse.runtime.jobs.subprocess.Popen", return_value=Worker(1)):
            failed = self.finish(self.start("calibration", capture_id=key), "failed")
        self.assertTrue(failed["error"])
        self.assertEqual(self.repo.list()["calibrations"], [])

    def test_only_explicit_calibration_with_a_master_measures_level(self):
        board = self.capture(5)
        capture = self.repo.read("captures", board)
        original = (self.repo.path("captures", board) / "manifest.json").read_bytes()
        level = {"status": "gravity", "serial_a": capture["serial_a"], "calibration_a": capture["calibration_a"],
                 "up": [0, -1, 0], "tilt_degrees": 0}
        template = json.loads(publish_calibration(self.repo, "1" * 32, 1, capture_id=board).read_text())

        def run(command, **kwargs):
            rig_analysis.main(command[3:])
            return Worker()

        with patch("pdse.runtime.jobs.subprocess.Popen", run), patch.object(
                rig_analysis, "calibrate_rig", side_effect=lambda *a, **kw: template.copy()), patch.object(
                rig_analysis, "request_level", side_effect=[level, None]) as measure:
            offline = self.start("calibration", capture_id=board)
            self.finish(offline)
            measure.assert_not_called()
            self.assertNotIn("level", self.repo.read("calibrations", offline))
            for expected in (level, None):
                key = self.start("calibration", capture_id=board, master_index=0)
                self.finish(key)
                self.assertEqual(measure.call_args.args[2], 0)
                record = self.repo.read("calibrations", key)
                self.assertEqual(record.get("level"), expected)
                self.assertNotIn("master_index", record)
                self.assertEqual(record["rotation"], template["rotation"])
        self.assertEqual(measure.call_count, 2)
        self.assertEqual((self.repo.path("captures", board) / "manifest.json").read_bytes(), original)

    @unittest.skipUnless(GEOMETRY, "Install pdse[rig]")
    def test_board_sequence_extrinsics_and_separate_depth_check(self):
        import numpy as np
        lens_a, lens_b, expected, views = synthetic_sequence()
        previous = publish_calibration(self.repo, "1" * 32, 10)
        board = self.capture(len(views), views)
        previous.unlink()
        scene = self.capture()
        lenses = {"A": lens_a, "B": lens_b}

        def camera(lens):
            return json.loads(lens.raw_json)["camera"]

        class Projector:
            def __init__(self, lens):
                self.camera = camera(lens)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def project(self, depth):
                points = np.array([[x, y, 1100, 1] for x in (0, 50) for y in (0, 50)])
                if self.camera == "B":
                    points = points @ np.linalg.inv(expected).T
                data = struct.pack("<12h", *np.rint(points[:, :3]).astype(int).ravel())
                return Image(data, 2, 2, 12, "XYZ16", depth.timestamp_usec)

        def run(command, **kwargs):
            self.assertEqual(command[2], "pdse.runtime.rig_analysis")
            with patch.object(rig_analysis, "calibrate_rig", partial(
                    calibrate_rig, geometry=lambda lens: lenses[camera(lens)])), patch.object(
                    rig_analysis, "check_overlap", partial(check_overlap, projector=Projector)):
                rig_analysis.main(command[3:])
            return Worker()

        self.manager.camera_library.unlink()  # Offline operations need no Orbbec hardware.
        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            calibration = self.start("calibration", capture_id=board, square_mm=35)
            self.finish(calibration)
            result = self.client.get(API + "/rigs/calibrations/" + calibration).json()
            self.assertEqual(result["transform"], "depth_b_to_depth_a")
            self.assertEqual(result["capture_id"], board)
            self.assertLess(result["rms_px"], 0.6)
            job = self.start("overlap", capture_id=scene, calibration_id=calibration, pair_index=1)
            self.finish(job)
        self.assertNotIn("points_a", self.repo.list()["overlaps"][0])
        cloud = self.client.get(API + "/rigs/overlaps/" + job).json()
        self.assertLess(cloud["p95_mm"], 5.0)
        self.assertEqual(cloud["inlier_ratio"], 1)
        self.assertEqual(len(cloud["points_b"]), 4)
        self.assertEqual(cloud["capture_id"], scene)
        self.assertEqual(cloud["calibration_id"], calibration)
        file = self.repo.root / "captures" / scene / "manifest.json"
        file.write_text(json.dumps(dict(json.loads(file.read_text()), serial_a="different")))
        response = self.client.post(API + "/jobs/rig-overlap",
                                    json={"capture_id": scene, "calibration_id": calibration, "pair_index": 1})
        self.assertEqual(response.status_code, 400)
