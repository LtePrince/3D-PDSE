"""Dual offline inference through real storage, CLI and HTTP, with fake SDK handles."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch

from pdse.cli.main import main
from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.inputs.rig import rig_input
from pdse.runtime.offline import analyze_recording
from pdse.types.config import K4ABTConfig, OfflineConfig
from pdse.types.frames import Image
from pdse.utils.storage.mask_resources import mask_group
from pdse.utils.storage.rig_pairs import describe_capture, write_pair
from test_rig_capture import frame
from test_rig_jobs import API, RigHttpCase, Worker
from test_rig_preview import publish_calibration, rig_cameras


class RigInferenceTests(RigHttpCase):
    def setUp(self):
        super().setUp()
        self.manager.model_path.touch()
        self.config = OfflineConfig(K4ABTConfig(model_path=self.manager.model_path))
        self.rig = RigCaptureConfig(master_serial="A", subordinate_serial="B")
        self.settings = dict(asdict(self.rig), name="standing", fps=15, color="720p", depth="NFOV_UNBINNED")
        self.lenses = [lens for _, lens in rig_cameras()]
        self.calibration = "a" * 32
        self.base.mkdir(exist_ok=True)
        self.repo.root.mkdir(exist_ok=True)
        level = {"status": "floor", "serial_a": "A", "calibration_a": self.lenses[0].identifier,
                 "up": [0, -1, 0], "tilt_degrees": 0,
                 "plane": {"n": [0, -1, 0], "p": [0, 1500, 800], "d": 1500, "p_unit": "mm", "d_unit": "mm"}}
        publish_calibration(self.repo, self.calibration, 1, level=level)
        self.output = self.base / "json" / "fused.json"
        self.predicted = []
        tracker = patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", side_effect=self.tracker)
        tracker.start()
        self.addCleanup(tracker.stop)

    def tracker(self, lens, config):
        side = self.lenses.index(lens)
        def predict(image):
            self.predicted.append((side, image.frame_id))
            # B (0,0,1000) maps to (20,50,1000), just 10 mm left of A.
            point = [0, 0, 1000] if side else [30, 50, 1000]
            joint = {"position": point, "confidence": 2, "orientation": [1, 0, 0, 0]}
            return {"timestamp_usec": image.timestamp_usec,
                    "bodies": [{"body_id": 81 if side else 4, "joints": [joint] * 32}],
                    "body_index_map": Image(b"\x00" * 4, 2, 2, 2, "CUSTOM8", image.timestamp_usec)}
        return Mock(version="test", predict=predict)

    def photos(self, count=1):
        path = self.base / "staging"
        path.mkdir()
        for i in range(1, count + 1):
            a = replace(frame(i * 70000), frame_id=i + 77)
            b = replace(frame(i * 70000 + 175, b"b"), frame_id=i + 85)
            write_pair(path, i, rig_cameras(), (a, b), self.rig, 15, 15)
        item = describe_capture(path, dict(self.settings, count=count, delay=1))
        self.repo.publish("photos", "1" * 32, 4, path, dict(item, calibration_id=self.calibration))
        return self.repo.path("photos", "1" * 32)

    def video(self):
        path = self.base / "staging"
        path.mkdir()
        rows = []
        self.tracks = {}
        for side, lens in zip("ab", self.lenses):
            target = path / (side + ".mkv")
            target.write_bytes(b"mkv")
            self.tracks[target.name] = Mock(calibration=lens)
        for i, (a, b) in enumerate(((0, 5), (2, 8)), 1):
            row = {"index": i, "skew_us": 15, "color_skew_us": 15}
            for side, idx, ts in (("a", a, 70000 * i), ("b", b, 70000 * i + 175)):
                row[side] = {"frame_id": idx, "timestamp_usec": ts, "color_timestamp_usec": ts}
            rows.append(json.dumps(row) + "\n")
        data = "".join(rows).encode()
        (path / "pairs.jsonl").write_bytes(data)
        self.tracks["a.mkv"].read_at.side_effect = lambda idx: replace(frame(10 if idx == 0 else 70010), frame_id=idx)
        self.tracks["b.mkv"].read_at.side_effect = lambda idx: replace(frame(300 if idx == 5 else 70300), frame_id=idx)
        self.repo.publish("recordings", "2" * 32, 5, path, {
            "serial_a": "A", "serial_b": "B", "calibration_a": self.lenses[0].identifier,
            "calibration_b": self.lenses[1].identifier, "name": "standing", "count": 2, "complete": True,
            "settings": dict(self.settings, duration=2), "max_skew_us": 15,
            "index_sha256": hashlib.sha256(data).hexdigest(), "calibration_id": self.calibration})
        playback = patch("pdse.inputs.rig.RGBDRecording", lambda p: nullcontext(self.tracks[p.name]))
        playback.start()
        self.addCleanup(playback.stop)
        return self.repo.path("recordings", "2" * 32)

    def test_photo_http_to_fused_json_master_rgb_and_two_native_masks(self):
        path = self.photos()
        # A later floor or calibration must never override the selected one.
        publish_calibration(self.repo, "b" * 32, 5, translation_mm=[1000, 1000, 0])

        def worker(command, **kwargs):
            return Worker(main(command[command.index("offline"):]))

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            res = self.client.post(API + "/jobs/inference", json={"path": str(path), "device": "cpu"})
            self.assertEqual(res.status_code, 202, res.text)
            job = self.finish(res.json()["id"])
        items = self.client.get(API + "/resources").json()["items"]
        result, = [item for item in items if item["kind"] == "json"]
        self.assertEqual(job["camera_mode"], "dual")
        self.assertEqual(job["fusion_strategy"], "kinematic")
        self.assertEqual(job["matched_bodies"], 1)
        self.assertEqual(job["output_id"], result["id"])
        self.assertEqual(result["camera_mode"], "dual")
        self.assertEqual(result["rig"]["session_id"], "1" * 32)
        self.assertEqual(result["input_type"], "rgbd_photo")
        raw = json.loads(Path(result["path"]).read_text())
        self.assertEqual(raw["processing"]["fusion_strategy"], "kinematic")
        self.assertNotIn("temporal_source_selection", raw["processing"]["project_postprocessing"])
        self.assertEqual(raw["floor_calibration"]["id"], self.calibration)
        self.assertEqual(raw["calibration"]["id"], self.lenses[0].identifier)
        record, = raw["frames"]
        self.assertEqual((record["pair_index"], record["frame_id"], record["skew_us"]), (1, 78, 15))
        for value, expected in zip(record["bodies"][0]["joint_positions"][0], [25, 50, 1000]):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(record["association"]["bodies"][0]["body_id_b"], 81)
        self.assertEqual(record["association"]["bodies"][0]["chain_sources"]["right_arm"], "both")
        self.assertEqual(record["images"], frame(70000).image_metadata())
        self.assertEqual(record["views"]["b"]["frame_id"], 86)
        for key, side in (("masks_path", "a"), ("masks_b_path", "b")):
            mask, _ = mask_group(job[key], verify=True)
            self.assertEqual(mask["camera"], side)
            self.assertEqual(mask["frames"][0]["body_ids"], [4 if side == "a" else 81])
        params = {"path": str(path), "frame_id": 78, "timestamp_usec": 70000,
                  "camera_calibration_id": self.lenses[0].identifier}
        preview = API + "/resources/rgb/preview"
        self.assertEqual(self.client.get(preview, params=params).content, frame(0).color.data)
        self.assertEqual(self.client.get(preview, params=dict(params, frame_id=86)).status_code, 400)
        self.assertEqual(self.client.get(API + "/resources/photo/preview", params={"path": str(path)}).content,
                         frame(0).color.data)
        self.assertEqual(self.client.post(API + "/jobs/inference", json={"path": str(path / "0001/b")}).status_code, 400)

    def test_http_can_select_confidence_baseline_through_the_worker(self):
        path = self.photos()

        def worker(command, **kwargs):
            return Worker(main(command[command.index("offline"):]))

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            res = self.client.post(API + "/jobs/inference", json={"path": str(path), "fusion_strategy": "confidence"})
            self.assertEqual(res.status_code, 202, res.text)
            job = self.finish(res.json()["id"])
        self.assertEqual(job["fusion_strategy"], "confidence")
        raw = json.loads((self.base / "json" / job["filename"]).read_text())
        self.assertEqual(raw["processing"]["fusion_strategy"], "confidence")
        self.assertIn("confidence_weighted_fusion", raw["processing"]["project_postprocessing"])
        self.assertNotIn("chain_sources", raw["frames"][0]["association"]["bodies"][0])

    def test_photo_sequence_and_rejection_of_mismatched_calibration(self):
        path = self.photos(2)
        analyze_recording(path, self.output, self.config)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["input_type"], "rgbd_recording")
        self.assertEqual(result["rig"]["media_kind"], "photo")
        self.assertNotIn("temporal_source_selection", result["processing"]["project_postprocessing"])
        self.assertEqual([f["frame_id"] for f in result["frames"]], [78, 79])
        manifest = self.repo.path("calibrations", self.calibration) / "manifest.json"
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), serial_b="Other")))
        with self.assertRaisesRegex(ValueError, "ordered cameras"):
            rig_input(path)

    def test_video_nonconsecutive_pairs_rebased_timestamps_and_frame_limit(self):
        path = self.video()
        for limit in (None, 1):
            self.predicted.clear()
            destination = self.output.with_name("video-{}.json".format(limit))
            summary = analyze_recording(path, destination, replace(self.config, max_frames=limit))
            output = json.loads(destination.read_text())
            self.assertIn("temporal_source_selection", output["processing"]["project_postprocessing"])
            frames = output["frames"]
            self.assertEqual([f["images"]["depth"]["timestamp_usec"] for f in frames], [10, 70010][:limit])
            self.assertEqual(summary["captures_read"], limit or 2)
            self.assertEqual(self.predicted, [(0, 0), (1, 5), (0, 2), (1, 8)][:len(frames)*2])
            self.assertEqual(frames[0]["timestamp_usec"], 10)
            self.assertEqual(frames[0]["views"]["b"]["capture_timestamp_usec"], 70175)
            self.assertEqual(frames[0]["views"]["b"]["timestamp_usec"], 300)
        with patch("pdse.inputs.preview.RGBDRecording", return_value=nullcontext(self.tracks["a.mkv"])):
            response = self.client.get(API + "/resources/rgb/preview",
                                       params={"path": str(path), "frame_id": 2, "timestamp_usec": 70010,
                                               "camera_calibration_id": self.lenses[0].identifier})
            self.assertEqual(response.content, frame(0).color.data)
            unpaired = self.client.get(API + "/resources/rgb/preview",
                                       params={"path": str(path), "frame_id": 1, "timestamp_usec": 70010,
                                               "camera_calibration_id": self.lenses[0].identifier})
            self.assertEqual(unpaired.status_code, 400)

    def test_video_rejects_shifted_second_track_or_tampered_index_without_partial_outputs(self):
        path = self.video()
        self.tracks["b.mkv"].read_at.side_effect = lambda idx: replace(frame(idx * 100), frame_id=idx)
        with self.assertRaisesRegex(ValueError, "playback timing"):
            analyze_recording(path, self.output, self.config)
        self.assertFalse(self.output.exists())
        self.assertFalse(list((self.base / "masks").iterdir()))
        (path / "pairs.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            analyze_recording(path, self.output, self.config)

    def test_cli_protects_source_and_preserves_independent_body_counts(self):
        path = self.photos()
        for output, masks in ((path / "result.json", None), (self.output, path / "masks")):
            with self.assertRaisesRegex(ValueError, "outside"):
                analyze_recording(path, output, replace(self.config, masks_output=masks))
        self.assertFalse(self.predicted)
        tracker = self.tracker(self.lenses[0], self.config.model)
        empty = Mock(version="test", predict=lambda image: {
            "timestamp_usec": image.timestamp_usec, "bodies": [],
            "body_index_map": Image(b"\xff" * 4, 2, 2, 2, "CUSTOM8", image.timestamp_usec)})
        with patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", side_effect=[tracker, empty]):
            summary = analyze_recording(path, self.output, self.config)
        a, _ = mask_group(summary["masks_path"], verify=True)
        b, _ = mask_group(summary["masks_b_path"], verify=True)
        self.assertEqual(a["summary"]["body_observations"], 1)
        self.assertEqual(b["summary"]["body_observations"], 0)
        self.assertEqual(summary["matched_bodies"], 0)
        self.assertEqual(json.loads(self.output.read_text())["frames"][0]["bodies"][0]["body_id"], 4)

    def test_publication_rejects_incomplete_or_cancelled_mask_pair(self):
        path = self.photos()
        for action in ("damage", "strategy", "cancel", "collision"):
            def worker(command, **kwargs):
                code = main(command[command.index("offline"):])
                staging = Path(command[command.index("--masks-output") + 1])
                if action == "damage":
                    (staging.parent / "result-b/index.json").unlink()
                elif action == "strategy":
                    document = staging.parent / "keypoints.json"
                    data = json.loads(document.read_text())
                    data["processing"]["fusion_strategy"] = "confidence"
                    document.write_text(json.dumps(data))
                elif action == "cancel":
                    self.manager.stop(self.manager.active)
                else:
                    self.manager.jobs[self.manager.active]["output"].write_text("unrelated")
                return Worker(code)

            with self.subTest(action=action), patch("pdse.runtime.jobs.subprocess.Popen", worker):
                res = self.client.post(API + "/jobs/inference", json={"path": str(path), "device": "cpu"})
                self.assertEqual(res.status_code, 202, res.text)
                self.finish(res.json()["id"], "cancelled" if action == "cancel" else "failed")
                self.assertEqual(list((self.base / "masks").iterdir()), [])
                files = list((self.base / "json").iterdir())
                self.assertEqual([f.read_text() for f in files], ["unrelated"] if action == "collision" else [])
                self.assertFalse(list((self.base / ".jobs").glob("*.masks")))
