"""Dual-camera resource layout, streaming ZIP and exact group removal."""

from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.rig_pairs import describe_capture
from pdse.utils.storage.rig_resources import delete_rig_group, rig_archive, rig_group
from pdse.utils.storage.rigs import RigRepository, media_name
from test_rig_jobs import write_pairs
from test_rig_preview import rig_cameras


class RigResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = RigRepository(self.root / "rigs")
        self.staged = self.root / "staged"
        self.settings = dict(asdict(RigCaptureConfig(master_serial="A", subordinate_serial="B")),
                             name="../display-name", fps=15, depth="NFOV_UNBINNED", color="720p")

    def photos(self):
        write_pairs(self.staged, total=2)
        item = describe_capture(self.staged, dict(self.settings, count=3, delay=0))
        self.repo.publish("photos", "1" * 32, 1, self.staged, dict(item, calibration_id=None))
        return self.root / "photos" / "display-name_dual_720p_NFOV_UNBINNED-11111111"

    def video(self, size=4096):
        self.staged.mkdir()
        (self.staged / "a.mkv").write_bytes(b"A" * size)
        (self.staged / "b.mkv").write_bytes(b"B")
        pair = {"index": 1, "skew_us": 0, "color_skew_us": 0}
        for side, ts in (("a", 70000), ("b", 70160)):
            pair[side] = {"timestamp_usec": ts, "color_timestamp_usec": ts, "frame_id": 0}
        data = (json.dumps(pair) + "\n").encode()
        (self.staged / "pairs.jsonl").write_bytes(data)
        (_, a), (_, b) = rig_cameras()
        self.repo.publish("recordings", "2" * 32, 2, self.staged, {
            "serial_a": "A", "serial_b": "B", "calibration_a": a.identifier, "calibration_b": b.identifier,
            "settings": dict(self.settings, duration=1), "name": self.settings["name"], "count": 1,
            "complete": True, "max_skew_us": 0, "index_sha256": hashlib.sha256(data).hexdigest(),
            "calibration_id": None,
        })
        return self.root / "videos" / "display-name_dual_720p_NFOV_UNBINNED_15fps-22222222"

    def assert_archive(self, path):
        expected = {file.relative_to(path).as_posix(): file.read_bytes() for file in path.rglob("*") if file.is_file()}
        chunks = list(rig_archive(path))
        self.assertTrue(all(0 < len(chunk) <= 1024 * 1024 + 1024 for chunk in chunks))
        with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as archive:
            self.assertEqual(sorted(archive.namelist()), sorted(expected))
            for name, data in expected.items():
                self.assertEqual(archive.getinfo(name).compress_type, zipfile.ZIP_STORED)
                self.assertEqual(archive.read(name), data)

    def test_video_lists_without_reading_tracks_and_streams_including_zip64(self):
        path = self.video(3 * 1024 * 1024)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("read tracks while listing")):
            item, files = rig_group(path)
        self.assertEqual(item["count"], 1)
        self.assertEqual({file.name for file in files}, {"manifest.json", "a.mkv", "b.mkv", "pairs.jsonl"})
        with patch("zipfile.ZIP64_LIMIT", 1024 * 1024):
            self.assert_archive(path)

    def test_partial_sequence_retains_exact_numbered_pairs_and_deletes_as_one(self):
        video = self.video()
        path = self.photos()
        item, files = rig_group(path)
        self.assertEqual((item["count"], item["complete"], len(files)), (2, False, 19))
        self.assert_archive(path)
        delete_rig_group(path)
        self.assertFalse(path.exists())
        self.assertTrue(video.exists())
        delete_rig_group(video)
        self.assertFalse(video.exists())

    def test_only_descriptive_session_names_are_accepted(self):
        for group, collection in ((self.video(), "recordings"), (self.photos(), "photos")):
            key = rig_group(group)[0]["id"]
            self.assertEqual(self.repo.path(collection, key), group)
            self.assertEqual(self.repo.list()[collection][0]["id"], key)
            self.assert_rejected(group.rename(group.with_name(key)))
            self.assertFalse(self.repo.list()[collection])
            with self.assertRaises(FileNotFoundError):
                self.repo.read(collection, key)

    def test_full_id_and_manifest_name_checked_even_for_shared_prefix(self):
        path = self.video()
        self.assertEqual(self.repo.path("recordings", "2" * 32), path)
        with self.assertRaises(FileNotFoundError):
            self.repo.read("recordings", "2" * 8 + "3" * 24)
        renamed = path.rename(path.with_name("other"))
        self.assert_rejected(renamed)
        self.assertFalse(self.repo.list()["recordings"])
        library = ResourceLibrary(self.root, [self.root])
        with self.assertRaises(ValueError):
            library.validate_path(renamed / "a.mkv")

    def test_names_sanitize_labels_preserve_settings_and_bound_utf8(self):
        path = self.video()
        record, _ = rig_group(path)
        record["settings"]["name"] = "../notes/folder\\a?.MKV"
        self.assertEqual(media_name(record), "a__dual_720p_NFOV_UNBINNED_15fps-22222222")
        record["settings"]["name"] = "测" * 100
        name = media_name(record)
        self.assertLessEqual(len((name + ".zip").encode("utf-8")), 255)
        self.assertTrue(name.endswith("_dual_720p_NFOV_UNBINNED_15fps-22222222"))
        record["settings"]["depth"] = "../../other"
        with self.assertRaises(ValueError):
            media_name(record)

    def assert_rejected(self, path):
        for operation in (rig_archive, delete_rig_group):
            with self.assertRaises(ValueError):
                operation(path)
        self.assertTrue((path / "manifest.json").is_file())

    def test_reject_extra_nested_files_before_touching_either_side(self):
        path = self.photos()
        extra = path / "0001/a/notes.txt"
        extra.write_text("keep me")
        self.assert_rejected(path)
        self.assertEqual(extra.read_text(), "keep me")
        self.assertEqual(len(list(path.rglob("depth.raw"))), 4)
        extra.unlink()
        (path / "0002/b/depth.raw").write_bytes(b"X" * 8)
        self.assert_rejected(path)

    def test_reject_links_traversal_missing_tracks_and_damaged_index(self):
        path = self.video()
        self.assert_rejected(path / ".." / path.name)
        track = path / "b.mkv"
        track.unlink()
        self.assert_rejected(path)
        track.symlink_to("a.mkv")
        self.assert_rejected(path)
        track.unlink()
        track.write_bytes(b"B")
        (path / "pairs.jsonl").write_text("{}\n")
        self.assert_rejected(path)

    def test_stream_does_not_follow_new_link_after_validation(self):
        path = self.video()
        stream = rig_archive(path)
        target = path / "b.mkv"
        target.unlink()
        target.symlink_to("a.mkv")
        with self.assertRaises(ValueError):
            list(stream)
