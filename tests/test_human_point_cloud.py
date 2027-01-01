"""Replay published inference assets with synthetic image buffers and camera handles."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.inputs.human_point_cloud import load_human_clouds
from pdse.pipeline.keypoints_to_skeleton import select_observation
from pdse.runtime.offline import analyze_recording
from pdse.types.config import K4ABTConfig, OfflineConfig
from pdse.types.frames import Image
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.storage.photos import read_photo, write_photo
from pdse.utils.storage.rig_pairs import describe_capture, write_pair
from pdse.utils.storage.rig_recordings import RecordingIndex, describe_recording
from pdse.utils.storage.rigs import RigRepository
from test_rig_capture import frame
from test_rig_preview import publish_calibration, rig_cameras


def project(depth):
    # Row padding and invalid depth must never contribute to the selected cloud.
    raw = struct.pack("<6h2x6h2x", 11, 22, 1000, -11, 22, 1000, 8, 8, 880, 0, 0, 0)
    return Image(raw, 2, 2, 14, "XYZ16", depth.timestamp_usec)


def tracker(lens, config):
    # ID 42 belongs to different people in the two views. A42 is paired to B84.
    ids = (7, 42) if lens == rig_cameras()[0][1] else (42, 84)

    def predict(image):
        bodies = []
        for body_id, z in zip(ids, (2000, 1000)):
            joint = {"position": [0, 0, z], "confidence": 2, "orientation": [1, 0, 0, 0]}
            bodies.append({"body_id": body_id, "joints": [joint] * 32})
        mask = Image(bytes([0, 1, 88, 255, 1, 88]), 2, 2, 3, "CUSTOM8", image.timestamp_usec)
        return {"timestamp_usec": image.timestamp_usec, "bodies": bodies, "body_index_map": mask}

    return Mock(version="test", predict=predict)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Point clouds use NumPy")
class HumanCloudTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.keypoints = self.root / "json" / "job.json"
        self.config = OfflineConfig(K4ABTConfig(model_path=self.root / "model"))
        self.config.model.model_path.touch()
        self.a = replace(frame(70000), frame_id=78)
        self.b = replace(frame(70175), frame_id=86)
        self.cameras = rig_cameras()
        self.photo = self.root / "photos" / "photo"
        self.photo.parent.mkdir()
        write_photo(self.photo, self.a, self.cameras[0][1])
        projector = patch("pdse.inputs.human_point_cloud.DepthProjector",
                          side_effect=lambda lens: nullcontext(Mock(project=project)))
        self.projector = projector.start()
        self.addCleanup(projector.stop)

    def infer(self, path):
        with patch("pdse.inference.keypoints.rgbd.k4abt.BodyTracker", tracker):
            summary = analyze_recording(path, self.keypoints, self.config)
        self.mask = Path(summary["masks_path"])
        self.data = json.loads(self.keypoints.read_text())
        self.obs = select_observation(self.data, frame_id=self.data["frames"][-1]["frame_id"], body_id=42)

    def dual(self, video=False, photos=1):
        if not importlib.util.find_spec("scipy"):
            self.skipTest("Dual-camera fusion requires SciPy")
        rig = RigCaptureConfig(master_serial="A", subordinate_serial="B")
        settings = dict(asdict(rig), name="capture", fps=15, color="720p", depth="NFOV_UNBINNED")
        repo = RigRepository(self.root / "rigs")
        repo.root.mkdir()
        publish_calibration(repo, "a" * 32, 1)
        path = self.root / "staging"
        if video:
            kind = "recordings"
            tracks = {}
            with RecordingIndex(path, self.cameras, rig, 15) as rows:
                for side, (_, lens) in zip("ab", self.cameras):
                    (path / (side + ".mkv")).write_bytes(b"mkv")
                    tracks[side] = Mock(calibration=lens)
                for i in range(3):
                    rows.append(replace(frame(self.a.timestamp_usec + i * 70000), frame_id=2 * i),
                                replace(frame(self.b.timestamp_usec + i * 70000), frame_id=3 * i + 1), 15)
            tracks["a"].read_at.side_effect = lambda i: replace(frame(5 + i // 2 * 70000), frame_id=i)
            tracks["b"].read_at.side_effect = lambda i: replace(frame(48 + i // 3 * 70000), frame_id=i)
            def playback(file):
                return nullcontext(tracks[file.stem])
            item = describe_recording(path, dict(settings, duration=1), playback)
            reader = patch("pdse.inputs.rig.RGBDRecording", playback)
            reader.start()
            self.addCleanup(reader.stop)
            self.tracks = tracks
        else:
            kind = "photos"
            path.mkdir()
            for i in range(photos):
                pair = tuple(replace(frame(item.timestamp_usec + i * 70000), frame_id=item.frame_id + i)
                             for item in (self.a, self.b))
                write_pair(path, i + 1, self.cameras, pair, rig, 15, 15)
            item = describe_capture(path, dict(settings, count=photos))
        repo.publish(kind, "b" * 32, 2, path, dict(item, calibration_id="a" * 32))
        self.infer(repo.path(kind, "b" * 32))

    def load(self, **options):
        return load_human_clouds(self.keypoints, self.data, self.obs, **options)

    def test_single_photo_rebases_container_paths_and_keeps_only_target_pixels(self):
        self.infer(self.photo)
        self.data["source_file"] = "/workspace/outputs/photos/photo"
        self.obs = replace(self.obs, source_file=self.data["source_file"])
        view = self.load()["a"]
        self.assertEqual((view.frame_id, view.body_id, view.timestamp_usec), (78, 42, 70000))
        self.assertEqual(view.origin_mm.tolist(), [0, 0, 0])
        self.assertEqual(view.xyz_mm.dtype.name, "float32")
        self.assertEqual(view.xyz_mm.tolist(), [[[0, 0, 0], [-11, 22, 1000]], [[0, 0, 0], [0, 0, 0]]])

    def test_single_video_seeks_recorded_frame_and_verifies_timestamp(self):
        video = self.root / "videos" / "example.mkv"
        video.parent.mkdir()
        video.touch()
        track = Mock(calibration=self.cameras[0][1])
        track.read.side_effect = [self.a, None]
        with patch("pdse.runtime.offline.RGBDRecording", return_value=nullcontext(track)):
            self.infer(video)
        with patch("pdse.inputs.human_point_cloud.RGBDRecording", return_value=nullcontext(track)):
            track.read_at.return_value = self.a
            self.assertEqual(self.load(root=self.root)["a"].frame_id, 78)
            track.read_at.assert_called_once_with(78)
            track.read_at.return_value = replace(self.a, timestamp_usec=5)
            with self.assertRaises(SkeletonFitError):
                self.load()

    def test_dual_photo_matches_distinct_ids_and_transforms_only_valid_pixels(self):
        self.dual()
        views = self.load()
        self.assertEqual(views["a"].body_id, 42)
        b = views["b"]
        self.assertEqual((b.frame_id, b.body_id, b.timestamp_usec), (86, 84, 70175))
        self.assertEqual(b.origin_mm.tolist(), [20, 50, 0])
        self.assertEqual(b.xyz_mm.tolist(), [[[0, 0, 0], [-2, 39, 1000]], [[0, 0, 0], [0, 0, 0]]])

    def test_photo_sequence_uses_pair_index_even_with_recording_input_type(self):
        self.dual(photos=2)
        self.assertEqual(self.obs.input_type, "rgbd_recording")
        with patch("pdse.inputs.rig.read_photo", wraps=read_photo) as read:
            views = self.load()
        self.assertEqual((views["a"].frame_id, views["b"].frame_id), (79, 87))
        self.assertEqual([entry.args[0].parent.name for entry in read.call_args_list], ["0002", "0002"])

    def test_unmatched_or_ambiguous_person_never_uses_camera_b(self):
        self.dual()
        for status in ("unmatched", "ambiguous"):
            self.data["frames"][0]["association"]["bodies"][1].update(status=status, body_id_b=None)
            self.assertEqual(list(self.load()), ["a"])
        self.assertEqual(self.projector.call_count, 2)

    def test_dual_video_checks_first_pair_clock_offsets_and_seeks_selected_pair(self):
        self.dual(video=True)
        for track in self.tracks.values():
            track.reset_mock()
        views = self.load()
        self.assertEqual((views["a"].timestamp_usec, views["b"].timestamp_usec), (140005, 140048))
        self.assertEqual(self.tracks["a"].read_at.call_args_list, [call(0), call(4)])
        self.assertEqual(self.tracks["b"].read_at.call_args_list, [call(1), call(7)])
        self.data["frames"][-1]["views"]["b"]["capture_timestamp_usec"] += 1
        with self.assertRaises(SkeletonFitError):
            self.load()

    def test_dual_rejects_wrong_session_calibration_or_reused_b_id(self):
        self.dual()
        for item, key, value in ((self.data["rig"], "session_id", "e" * 32),
                                 (self.data["rig_calibration"], "translation_mm", [0, 0, 0]),
                                 (self.data["frames"][0]["association"]["bodies"][1], "body_id_b", 42)):
            with patch.dict(item, {key: value}), self.assertRaises(SkeletonFitError):
                self.load()

    def test_rejects_wrong_run_duplicate_masks_changed_ids_and_corrupt_payload(self):
        self.infer(self.photo)
        path = self.mask / "index.json"
        index = json.loads(path.read_text())
        duplicate = self.mask.with_name("duplicate")
        shutil.copytree(self.mask, duplicate)
        with self.assertRaises(SkeletonFitError):
            self.load()
        shutil.rmtree(duplicate)
        for target, field, value in ((index, "keypoints_file", "another.json"),
                                     (index["frames"][0], "body_ids", [42, 7])):
            with patch.dict(target, {field: value}), self.assertRaises(SkeletonFitError):
                path.write_text(json.dumps(index))
                self.load()
        path.write_text(json.dumps(index))
        raw = self.mask / index["frames"][0]["mask"]["file"]
        raw.write_bytes(bytes(raw.stat().st_size))
        with self.assertRaises(SkeletonFitError) as caught:
            self.load()
        self.assertEqual(caught.exception.code, "invalid_point_cloud")

    def test_fails_when_only_another_person_has_depth(self):
        self.infer(self.photo)
        raw = struct.pack("<12h", 11, 22, 1000, 0, 0, 0, 8, 8, 880, 0, 0, 0)
        image = Image(raw, 2, 2, 12, "XYZ16", self.a.timestamp_usec)
        self.projector.side_effect = lambda lens: nullcontext(Mock(project=Mock(return_value=image)))
        with self.assertRaisesRegex(SkeletonFitError, "No valid depth"):
            self.load()

    def test_rejects_parent_traversal_and_symlinked_resources(self):
        self.infer(self.photo)
        with self.assertRaises(SkeletonFitError):
            self.load(root=self.root.parent)
        source = "../photos/photo"
        with patch.dict(self.data, source_file=source), self.assertRaises(SkeletonFitError):
            load_human_clouds(self.keypoints, self.data, replace(self.obs, source_file=source))
        for path in (self.photo, self.photo.parent, self.mask, self.mask / "frames", self.mask.parent):
            moved = path.rename(self.root / "moved")
            path.symlink_to(moved, target_is_directory=True)
            with self.subTest(path=path), self.assertRaises(SkeletonFitError):
                self.load()
            path.unlink()
            moved.rename(path)
        self.projector.assert_not_called()
