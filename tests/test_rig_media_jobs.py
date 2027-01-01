"""Exercise dual-camera recording from the HTTP boundary to worker output publication."""

from contextlib import nullcontext
from dataclasses import replace
import io
import json
from pathlib import Path
import signal
import threading
from unittest.mock import Mock, patch
from urllib.parse import unquote
import zipfile

from pdse.runtime import rig_capture
from pdse.utils.storage.rigs import RigRepository
from test_rig_capture import frame
from test_rig_jobs import API, RigHttpCase, Worker, write_pairs
from test_rig_preview import publish_calibration, rig_cameras


DEVICES = {"master_serial": "A", "subordinate_serial": "B", "color": "720p"}


class RigMediaJobs(RigHttpCase):
    def check_resource(self, key, kind, label, count):
        suffix = "_15fps" if kind == "video" else ""
        name = "{}_dual_720p_NFOV_UNBINNED{}-{}".format(label, suffix, key[:8])
        folder = self.base / ("videos" if kind == "video" else "photos") / name
        self.assertTrue(folder.is_dir())
        item, = self.client.get(API + "/resources").json()["items"]
        self.assertTrue(item["valid"], item["error"])
        self.assertEqual((item["kind"], item["camera_mode"], item["path"]), (kind, "dual", str(folder)))
        self.assertEqual((item["name"], item["frames"], item["serial_a"], item["serial_b"]), (name, count, "A", "B"))
        params = {"path": str(folder)}
        self.assertEqual(self.client.get(API + "/resources/inspect", params=params).json(), item)
        if not item["calibration_id"]:
            self.assertEqual(self.client.post(API + "/jobs/inference", json=params).status_code, 400)
        self.assertEqual(self.client.get(API + "/resources", params={"directory": str(folder)}).status_code, 400)
        download = self.client.get(API + "/resources/file", params=params)
        self.assertEqual(download.headers["content-type"], "application/zip")
        self.assertIn(name + ".zip", unquote(download.headers["content-disposition"]))
        with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
            expected = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
            self.assertEqual(set(archive.namelist()), set(expected))
            self.assertEqual(item["size"], sum(p.stat().st_size for p in expected.values()))
            for name, path in expected.items():
                self.assertEqual(archive.read(name), path.read_bytes())
        for member in ("manifest.json", "a.mkv" if kind == "video" else "0001/a"):
            path = {"path": str(folder / member)}
            self.assertEqual(self.client.post(API + "/jobs/inference", json=path).status_code, 400)
            self.assertEqual(self.client.get(API + "/resources/file", params=path).status_code, 400)
            self.assertEqual(self.client.request("DELETE", API + "/resources/file", json=path).status_code, 400)
            self.assertTrue((folder / member).exists())
        alias = {"path": str(folder / ".." / folder.name)}
        self.assertEqual(self.client.request("DELETE", API + "/resources/file", json=alias).status_code, 400)
        self.assertTrue(folder.is_dir())
        return item

    def test_invalid_media_requests_fail_before_opening_hardware(self):
        for route in ("rig-recording", "rig-photo"):
            invalid = [{}, {"master_serial": "A"}, dict(DEVICES, subordinate_serial="A"),
                       dict(DEVICES, master_index=1), dict(DEVICES, fps=30, depth="WFOV_UNBINNED"),
                       dict(DEVICES, calibration_id="a" * 32), dict(DEVICES, name=" ")]
            invalid += ([dict(DEVICES, duration=d) for d in (0, 3601, True, "10")] + [dict(DEVICES, delay=2)]
                        if route == "rig-recording" else [dict(DEVICES, count=0), dict(DEVICES, duration=1)])
            for body in invalid:
                with self.subTest(route=route, body=body):
                    response = self.client.post(API + "/jobs/" + route, json=body)
                    self.assertEqual(response.status_code, 422)
        self.assertEqual(self.manager.list(), [])

    def test_photos_reference_matching_calibration_and_stay_out_of_board_history(self):
        publish_calibration(self.repo, "1" * 32, 10)
        publish_calibration(self.repo, "2" * 32, 20)
        publish_calibration(self.repo, "3" * 32, 30, calibration_b="other")
        publish_calibration(self.repo, "4" * 32, 40, serial_a="B", serial_b="A")
        publish_calibration(self.repo, "5" * 32, 1e12)

        def run(command, **kwargs):
            self.assertNotIn("--live", command)
            self.assertNotIn("--rig-root", command)
            self.assertNotIn("--duration", command)
            with patch.object(rig_capture.signal, "signal"), patch.object(rig_capture, "photograph_pairs") as shoot:
                rig_capture.main(command[command.index("pdse.runtime.rig_capture") + 1:])
                config, rig, path, _, delay, _, count = shoot.call_args.args
            self.assertEqual((config.color_resolution, rig.master_serial, count, delay), ("720p", "A", 2, 3))
            write_pairs(path, count)
            return Worker()

        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("photo", **DEVICES, name="standing", count=2, delay=3)
            job = self.finish(key)
        self.assertEqual((job["kind"], job["output_id"], job["filename"]),
                         ("rig_photo", key, "standing_dual_720p_NFOV_UNBINNED-" + key[:8]))
        self.assertEqual((job["captures_read"], job["photo_count"], job["calibration_id"]), (2, 2, "2" * 32))
        history = self.client.get(API + "/rigs").json()
        self.assertEqual(history["captures"], [])
        self.assertEqual(history["photos"][0]["calibration_id"], "2" * 32)
        self.assertEqual(self.client.get(API + "/rigs/photos/" + key + "/pairs/2/preview?camera=b").content,
                         frame(0, b"b").color.data)
        self.assertEqual(self.client.post(API + "/jobs/rig-calibration", json={"capture_id": key}).status_code, 404)
        item = self.check_resource(key, "photo", "standing", 2)
        self.assertEqual(item["calibration_id"], "2" * 32)
        response = self.client.request("DELETE", API + "/resources/file", json={"path": item["path"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.repo.list()["photos"], [])
        self.assertEqual(len(self.repo.list()["calibrations"]), 5)

    def test_stopped_photos_preserve_only_complete_pairs_without_extrinsics(self):
        def run(command, **kwargs):
            path = self.manager.jobs[self.manager.active]["rig"].staging / "result"
            write_pairs(path)
            (path / ".pair").mkdir()
            self.manager.stop(self.manager.active)
            return Worker(130)

        with patch("pdse.runtime.jobs.subprocess.Popen", run):
            key = self.start("photo", **DEVICES, name="站姿 1", count=5)
            job = self.finish(key, "cancelled")
        self.assertEqual((job["captures_read"], job["output_id"]), (1, key))
        record = self.repo.read("photos", key)
        self.assertFalse(record["complete"])
        self.assertIsNone(record["calibration_id"])
        self.assertFalse((self.repo.path("photos", key) / ".pair").exists())
        self.assertFalse(self.check_resource(key, "photo", "站姿 1", 1)["complete"])

    def test_stop_and_save_publishes_both_tracks_and_their_index_together(self):
        publish_calibration(self.repo, "a" * 32, 1)
        ready, release = threading.Event(), threading.Event()
        frames = [replace(frame(1000), frame_id=0), replace(frame(1165, b"b"), frame_id=0)]
        sensors = [Mock(metadata={"serial_number": device}, calibration=lens) for device, lens in rig_cameras()]
        for sensor in sensors:
            sensor.start_recording.side_effect = lambda path: path.write_bytes(b"mkv")

        def run(command, **kwargs):
            self.assertNotIn("--live", command)
            self.assertNotIn("--count", command)
            self.assertNotIn("--rig-root", command)
            self.assertEqual(command[command.index("--duration") + 1], "60")
            handlers = {}

            def next_capture(index, timeout):
                if not index:
                    return frames[0]
                ready.set()
                release.wait(5)
                handlers[signal.SIGINT]()
                raise TimeoutError()

            a, b = sensors
            a.read.side_effect, b.read.return_value = next_capture, frames[1]
            with patch.object(rig_capture.signal, "signal", handlers.__setitem__), \
                    patch("pdse.inputs.cameras.femto_bolt.Sensor", side_effect=[b, a]):
                rig_capture.main(command[command.index("pdse.runtime.rig_capture") + 1:])
            return Worker()

        def playback(path):
            index = "ab".index(path.stem)
            reader = Mock(calibration=sensors[index].calibration)
            reader.read_at.return_value = frames[index]
            return nullcontext(reader)

        with patch("pdse.runtime.jobs.subprocess.Popen", run), patch("pdse.runtime.rig_jobs.RGBDRecording", playback):
            key = self.start("recording", **DEVICES, duration=60, name="walk")
            try:
                self.assertTrue(ready.wait(4))
                url = API + "/jobs/" + key
                self.assertEqual(self.client.get(url).json()["kind"], "rig_recording")
                self.assertFalse(self.repo.list()["recordings"])
                self.assertEqual(self.client.post(API + "/jobs/recording", json={}).status_code, 409)
                self.assertEqual(self.client.get(API + "/rigs/devices").status_code, 409)
                self.assertEqual(self.client.get(url + "/preview?camera=b").content, frames[1].color.data)
                pair = self.client.get(url + "/rig-preview?include_rgb=true").json()
                self.assertTrue(pair["synchronized"])
                self.assertEqual((pair["depth_skew_us"], pair["mode"]), (5, "rgb"))
                self.assertEqual(self.client.post(url + "/stop").json()["status"], "stopping")
            finally:
                release.set()
            job = self.finish(key)
        self.assertEqual((job["captures_read"], job["output_id"], job["calibration_id"]), (1, key, "a" * 32))
        self.assertEqual(job["filename"], "walk_dual_720p_NFOV_UNBINNED_15fps-" + key[:8])
        self.assertEqual(self.client.get(url + "/rig-preview?include_rgb=true").status_code, 404)
        folder = self.repo.path("recordings", key)
        self.assertEqual({p.name for p in folder.iterdir()}, {"manifest.json", "a.mkv", "b.mkv", "pairs.jsonl"})
        self.assertEqual(json.loads((folder / "pairs.jsonl").read_text())["skew_us"], 5)
        record, = RigRepository(self.repo.root).list()["recordings"]
        self.assertEqual((record["name"], record["count"], record["calibration_id"]), ("walk", 1, "a" * 32))
        item = self.check_resource(key, "video", "walk", 1)
        self.assertEqual(item["calibration_id"], "a" * 32)
        (folder / "b.mkv").unlink()
        self.assertEqual(self.repo.list()["recordings"], [])
        self.assertFalse(self.client.get(API + "/resources").json()["items"][0]["valid"])

    def test_empty_video_and_failed_flush_are_never_published(self):
        with patch("pdse.runtime.jobs.subprocess.Popen", return_value=Worker()):
            key = self.start("recording", **DEVICES)
            self.assertIn("No synchronized", self.finish(key, "failed")["error"])

        def fail(command, **kwargs):
            self.manager.stop(self.manager.active)
            staged = Path(command[command.index("--output") + 1])
            staged.mkdir()
            (staged / "a.mkv").write_bytes(b"partial")
            (staged / "pairs.jsonl").write_bytes(b"partial index")
            kwargs["stdout"].write("Camera B flush failed\n")
            return Worker(1)

        with patch("pdse.runtime.jobs.subprocess.Popen", fail):
            key = self.start("recording", **DEVICES)
            message = self.finish(key, "failed")["error"]
        self.assertIn("flush failed", message)
        recovery = self.base / ".jobs" / (key + ".failed-recording") / "result"
        self.assertIn(str(recovery), message)
        self.assertEqual((recovery / "a.mkv").read_bytes(), b"partial")
        self.assertEqual(self.repo.list()["recordings"], [])

    def test_immediate_stop_before_worker_signal_handlers_is_cancelled(self):
        def interrupt(command, **kwargs):
            self.manager.stop(self.manager.active)
            return Worker(-signal.SIGINT)

        with patch("pdse.runtime.jobs.subprocess.Popen", interrupt):
            key = self.start("recording", **DEVICES)
            self.assertIsNone(self.finish(key, "cancelled")["output_id"])
        self.assertFalse(self.repo.list()["recordings"])
