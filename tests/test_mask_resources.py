"""Mask resource transfers and exact-group deletion use only temporary data."""

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import zlib

from pdse.types.frames import Image, RGBDFrame
from pdse.types.keypoints import Body
from pdse.types.results import KeypointResult
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.mask_resources import import_mask_archive, mask_archive, mask_group
from pdse.utils.storage.masks import MasksWriter


def write_group(path, source, keypoints):
    frame = RGBDFrame(0, 100, depth=Image(b"\x01\x00", 1, 1, 2, "DEPTH16", 100))
    result = KeypointResult(frame, (Body(7, ()),), "detected", 1,
                            Image(b"\x00", 1, 1, 1, "CUSTOM8", 100))
    with MasksWriter(path, {"source_file": str(source), "keypoints_file": str(keypoints),
                            "input_type": "rgbd_recording"}) as writer:
        writer.write(result)
        writer.prepare({"captures_read": 1})
        writer.publish()


class MaskResourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.library = ResourceLibrary(self.base / "outputs", [self.base])
        self.source = self.base / "back view.v2.mkv"
        self.source.write_bytes(b"video")
        self.keypoints = self.library.root / "json/back-keypoints-ab12cd34.json"
        self.keypoints.write_text(json.dumps({"joint_names": [], "bone_list": [], "frames": [],
                                              "source_file": str(self.source)}))
        self.group = self.library.root / "masks/back view.v2-masks-ab12cd34"
        write_group(self.group, self.source, self.keypoints)

    def archive(self):
        archive = self.base / "group.zip"
        with mask_archive(self.group) as stream:
            archive.write_bytes(stream.read())
        return archive

    def test_list_archive_import_and_delete_preserve_the_original_group_and_json(self):
        item = self.library.inspect(self.group)
        self.assertEqual(item["kind"], "masks")
        self.assertTrue(item["valid"], item)
        self.assertEqual(item["keypoints_file"], str(self.keypoints))
        self.assertEqual(item["frames"], 1)
        self.assertEqual([entry["kind"] for entry in self.library.list()].count("masks"), 1)
        archive = self.archive()
        with zipfile.ZipFile(archive) as data:
            self.assertEqual(set(data.namelist()), {"index.json", "frames/00000000.raw.zlib"})
        destination = self.library.destination(self.group.name + ".zip", "masks")
        self.assertRegex(destination.name, r"^back view\.v2-masks-[0-9a-f]{8}$")
        self.assertNotEqual(destination, self.group)
        import_mask_archive(archive, destination)
        metadata, files = mask_group(destination, verify=True)
        self.assertEqual(metadata["frames"][0]["body_ids"], [7])
        self.assertEqual(zlib.decompress(files[1].read_bytes()), b"\x00")
        self.library.delete(destination)
        self.assertFalse(destination.exists())
        self.assertTrue(self.group.exists() and self.keypoints.exists() and self.source.exists())

    def test_missing_data_is_listed_invalid_and_incomplete_import_is_discarded(self):
        (self.group / "frames/00000000.raw.zlib").unlink()
        self.assertFalse(self.library.inspect(self.group)["valid"])
        archive = self.base / "incomplete.zip"
        with zipfile.ZipFile(archive, "w") as data:
            data.write(self.group / "index.json", "index.json")
        destination = self.base / "partial"
        with self.assertRaisesRegex(ValueError, "Missing regular mask"):
            import_mask_archive(archive, destination)
        self.assertFalse(destination.exists())

    def test_extra_files_or_symlinks_block_deletion_before_any_data_is_removed(self):
        extra = self.group / "keep.txt"
        extra.write_text("unrelated")
        with self.assertRaisesRegex(ValueError, "extra"):
            self.library.delete(self.group)
        self.assertTrue((self.group / "index.json").exists())
        extra.unlink()
        frame = self.group / "frames/00000000.raw.zlib"
        frame.unlink()
        frame.symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "regular mask"):
            self.library.delete(self.group)
        self.assertEqual(self.source.read_bytes(), b"video")
        with self.assertRaises(ValueError):
            self.library.delete(self.library.root / "masks")

    def test_corrupt_and_overlong_decoded_data_are_rejected_without_publishing(self):
        frame = self.group / "frames/00000000.raw.zlib"
        for raw in (b"\x01", b"\x00" * 100000):
            frame.write_bytes(zlib.compress(raw))
            index_path = self.group / "index.json"
            index = json.loads(index_path.read_text())
            index["frames"][0]["mask"]["size_bytes"] = frame.stat().st_size
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "checksum|decoded"):
                mask_group(self.group, verify=True)

    def test_unsafe_duplicate_and_unrelated_archive_entries_are_rejected(self):
        original = self.archive()
        with zipfile.ZipFile(original) as data:
            entries = {name: data.read(name) for name in data.namelist()}
        for unsafe in ("../outside", "frames/extra.txt", "/absolute", "other/index.json"):
            archive = self.base / "bad.zip"
            with zipfile.ZipFile(archive, "w") as data:
                for name, content in entries.items():
                    data.writestr(name, content)
                data.writestr(unsafe, b"extra")
            with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                import_mask_archive(archive, self.base / "rejected")
            self.assertFalse((self.base / "rejected").exists())
        archive = self.base / "symlink.zip"
        with zipfile.ZipFile(archive, "w") as data:
            data.writestr("index.json", entries["index.json"])
            link = zipfile.ZipInfo("frames/00000000.raw.zlib")
            link.external_attr = 0o120777 << 16
            data.writestr(link, entries[link.filename])
        with self.assertRaises(ValueError):
            import_mask_archive(archive, self.base / "rejected")

    def test_archive_with_folder_prefix_is_supported_and_existing_destination_is_preserved(self):
        original = self.archive()
        prefixed = self.base / "prefixed.zip"
        with zipfile.ZipFile(original) as data, zipfile.ZipFile(prefixed, "w") as output:
            for name in data.namelist():
                output.writestr("folder/" + name, data.read(name))
        destination = self.base / "imported"
        import_mask_archive(prefixed, destination)
        self.assertTrue((destination / "frames/00000000.raw.zlib").is_file())
        with self.assertRaises(FileExistsError):
            import_mask_archive(prefixed, destination)
        self.assertTrue((destination / "index.json").is_file())


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")), "HTTP test dependencies are unavailable")
class MaskAPITests(unittest.TestCase):
    def test_upload_list_download_reference_and_delete_complete_masks_group(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from test_api import StubJobs
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            group = base / "back-masks-ab12cd34"
            write_group(group, base / "back.mkv", base / "back-keypoints.json")
            with mask_archive(group) as stream:
                payload = stream.read()
            with TestClient(create_app(base, [base], manager=StubJobs(base))) as client:
                result = client.post("/api/v1/resources/upload?filename=back-masks-ab12cd34.zip&resource_kind=masks", content=payload)
                self.assertEqual(result.status_code, 201, result.text)
                item = result.json()
                self.assertEqual(item["kind"], "masks")
                self.assertTrue(item["valid"])
                self.assertEqual(client.get("/api/v1/resources").json()["items"][0]["id"], item["id"])
                self.assertEqual(client.get("/api/v1/resources/inspect", params={"path": item["path"]}).json()["kind"], "masks")
                result = client.get("/api/v1/resources/file", params={"path": item["path"]})
                self.assertEqual(result.headers["content-type"], "application/zip")
                with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
                    self.assertEqual(len(archive.namelist()), 2)
                self.assertEqual(client.post("/api/v1/jobs/inference", json={"path": item["path"]}).status_code, 400)
                self.assertEqual(client.request("DELETE", "/api/v1/resources/file", json={"path": item["path"]}).status_code, 200)
                self.assertFalse(Path(item["path"]).exists())
                self.assertTrue(group.is_dir())


if __name__ == "__main__":
    unittest.main()
