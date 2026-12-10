"""Lossless body-index storage, frame association and failure cleanup without SDKs."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zlib

from pdse.types.frames import Image, RGBDFrame
from pdse.types.keypoints import Body
from pdse.types.results import KeypointResult
from pdse.utils.storage.masks import MasksWriter, masks_destination


def prediction(frame_id=42):
    # Padding bytes are not pixel labels; keep them in the lossless representation.
    mask = Image(bytes([0, 1, 255, 200, 201, 1, 0, 255, 202, 203]),
                 3, 2, 5, "CUSTOM8", 123456)
    frame = RGBDFrame(frame_id, mask.timestamp_usec,
                      depth=Image(b"\x01\x00" * 6, 3, 2, 6, "DEPTH16", mask.timestamp_usec))
    return KeypointResult(frame, (Body(7, ()), Body(42, ())), "detected", 1, mask)


class MasksTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "input-masks-ab12cd34"

    def test_lossless_labels_padding_timestamps_and_tracking_ids_are_preserved(self):
        result = prediction()
        with MasksWriter(self.output, {"source_file": "input.mkv"}) as writer:
            writer.write(result)
            self.assertFalse(self.output.exists())
            writer.prepare({"captures_read": 1})
            self.assertFalse(self.output.exists())
            writer.publish()
        index = json.loads((self.output / "index.json").read_text())
        self.assertEqual(index["schema_version"], "pdse.body-masks.v1")
        self.assertEqual(index["coordinate_system"], "depth_image")
        self.assertEqual(index["background_label"], 255)
        frame = index["frames"][0]
        self.assertEqual(frame["frame_id"], 42)
        self.assertEqual(frame["timestamp_usec"], 123456)
        self.assertEqual(frame["body_ids"], [7, 42])
        mask = frame["mask"]
        self.assertEqual((mask["width"], mask["height"], mask["stride_bytes"]), (3, 2, 5))
        encoded = (self.output / mask["file"]).read_bytes()
        raw = zlib.decompress(encoded)
        self.assertEqual(raw, result.body_index_map.data)
        self.assertEqual(mask["size_bytes"], len(encoded))
        self.assertEqual(mask["decoded_size_bytes"], len(raw))
        self.assertEqual(mask["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(frame["body_ids"][raw[1]], 42)
        self.assertEqual(index["summary"]["frames_with_masks"], 1)
        self.assertEqual(index["summary"]["status"], "completed")

    def test_background_missing_depth_and_unavailable_masks_remain_distinct(self):
        result = prediction(0)
        background = replace(result, bodies=(), status="no_body",
                             body_index_map=replace(result.body_index_map, data=b"\xff" * 10))
        missing = KeypointResult(RGBDFrame(1, 123457), (), "missing_depth", 1)
        unavailable = replace(background, frame=replace(background.frame, frame_id=2), body_index_map=None)
        with MasksWriter(self.output, {}) as writer:
            for item in (background, missing, unavailable):
                writer.write(item)
            writer.prepare({"captures_read": 3})
            writer.publish()
        data = json.loads((self.output / "index.json").read_text())
        frames = data["frames"]
        self.assertEqual([item["mask_status"] for item in frames], ["available", "missing_depth", "unavailable"])
        self.assertEqual(zlib.decompress((self.output / frames[0]["mask"]["file"]).read_bytes()), b"\xff" * 10)
        self.assertEqual(frames[0]["body_ids"], [])
        self.assertIsNone(frames[1]["mask"])
        self.assertIsNone(frames[2]["mask"])
        self.assertEqual(data["summary"], {"captures_read": 3, "status": "partial", "frames_with_masks": 1,
                                           "missing_depth_frames": 1, "unavailable_masks": 1})

    def test_invalid_labels_dimensions_timestamps_and_body_mapping_discard_output(self):
        result = prediction()
        invalid = (
            replace(result, body_index_map=replace(result.body_index_map, data=b"\x02" * 10)),
            replace(result, body_index_map=replace(result.body_index_map, width=2)),
            replace(result, body_index_map=replace(result.body_index_map, timestamp_usec=999)),
            replace(result, body_index_map=replace(result.body_index_map, data=b"\x00")),
            replace(result, bodies=(Body(7, ()), Body(7, ()))),
            replace(result, bodies=(Body(0xffffffff, ()),)),
            replace(result, status="missing_depth"),
        )
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                with MasksWriter(self.output, {}) as writer:
                    writer.write(item)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_duplicate_frame_or_incomplete_coverage_cannot_publish(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            with MasksWriter(self.output, {}) as writer:
                writer.write(prediction())
                writer.write(prediction())
        with self.assertRaisesRegex(ValueError, "cover"):
            with MasksWriter(self.output, {}) as writer:
                writer.write(prediction())
                writer.prepare({"captures_read": 2})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_interruption_and_destination_collision_preserve_existing_data(self):
        with self.assertRaises(KeyboardInterrupt):
            with MasksWriter(self.output, {}) as writer:
                writer.write(prediction())
                raise KeyboardInterrupt()
        self.assertEqual(list(self.root.iterdir()), [])
        with self.assertRaises(FileExistsError):
            with MasksWriter(self.output, {}) as writer:
                writer.write(prediction())
                writer.prepare({"captures_read": 1})
                self.output.mkdir()
                (self.output / "keep").write_text("existing")
                writer.publish()
        with self.assertRaises(FileExistsError):
            with MasksWriter(self.output, {}):
                pass
        self.assertEqual((self.output / "keep").read_text(), "existing")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_resource_name_comes_from_original_video_or_complete_photo_folder(self):
        video = self.root / "back view.v2.mkv"
        video.touch()
        photo = self.root / "back photo.v2"
        photo.mkdir()
        directory = self.root / "masks"
        a, b = masks_destination(directory, video), masks_destination(directory, video)
        self.assertRegex(a.name, r"^back view\.v2-masks-[0-9a-f]{8}$")
        self.assertNotEqual(a, b)
        self.assertRegex(masks_destination(directory, photo).name, r"^back photo\.v2-masks-[0-9a-f]{8}$")


if __name__ == "__main__":
    unittest.main()
