"""Opt-in test for the actual SDK, model and recording in the development container."""

import json
import os
from pathlib import Path
import tempfile
import unittest
import zlib

from pdse.runtime.offline import analyze_recording
from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.types.config import K4ABTConfig, OfflineConfig
from pdse.utils.storage.mask_resources import mask_group
from pdse.utils.storage.rigs import media_collection


@unittest.skipUnless(os.environ.get("PDSE_TEST_RECORDING"), "Set PDSE_TEST_RECORDING inside the SDK container")
class SDKIntegrationTests(unittest.TestCase):
    def test_recording_to_keypoints_with_actual_sdk(self):
        model = K4ABTConfig(
            device=os.environ.get("PDSE_TEST_DEVICE", "cpu"),
            model_path=Path(os.environ.get("PDSE_TEST_MODEL", "/usr/bin/dnn_model_2_0_op11.onnx")),
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "keypoints.json"
            summary = analyze_recording(
                Path(os.environ["PDSE_TEST_RECORDING"]), output, OfflineConfig(model, max_frames=5),
            )
            result = json.loads(output.read_text())
            if media_collection(Path(os.environ["PDSE_TEST_RECORDING"]).resolve()):
                self.assertEqual(result["camera_mode"], "dual")
                self.assertEqual(result["rig"]["reference_camera"], "a")
                secondary, _ = mask_group(summary["masks_b_path"], verify=True)
                self.assertEqual(secondary["camera"], "b")
                self.assertEqual(len(secondary["frames"]), len(result["frames"]))
                for i, (pair, mask) in enumerate(zip(result["frames"], secondary["frames"]), 1):
                    self.assertEqual(pair["pair_index"], i)
                    self.assertEqual(pair["frame_id"], pair["views"]["a"]["frame_id"])
                    self.assertEqual(mask["frame_id"], pair["views"]["b"]["frame_id"])
                    self.assertEqual(mask["body_ids"], [b["body_id"] for b in pair["views"]["b"]["bodies"]])
                    matches = pair["association"]["bodies"]
                    self.assertEqual([m["body_id_a"] for m in matches], [b["body_id"] for b in pair["bodies"]])
                    for match in matches:
                        if match["status"] == "matched":
                            self.assertIn(match["body_id_b"], mask["body_ids"])
            masks_directory = Path(summary["masks_path"])
            masks = json.loads((masks_directory / "index.json").read_text())
            self.assertEqual(masks["summary"]["status"], "completed")
            self.assertEqual(masks["summary"]["frames_with_masks"], summary["analyzed_frames"])
            self.assertEqual(len(masks["frames"]), len(result["frames"]))
            for mask_frame, keypoint_frame in zip(masks["frames"], result["frames"]):
                self.assertEqual(mask_frame["frame_id"], keypoint_frame["frame_id"])
                self.assertEqual(mask_frame["timestamp_usec"], keypoint_frame["timestamp_usec"])
                self.assertEqual(mask_frame["body_ids"], [body["body_id"] for body in keypoint_frame["bodies"]])
                if keypoint_frame["status"] == "missing_depth":
                    self.assertIsNone(mask_frame["mask"])
                    continue
                mask = mask_frame["mask"]
                depth = keypoint_frame["images"]["depth"]
                self.assertEqual((mask["width"], mask["height"]), (depth["width"], depth["height"]))
                raw = zlib.decompress((masks_directory / mask["file"]).read_bytes())
                self.assertEqual(len(raw), mask["stride_bytes"] * mask["height"])
                for row in range(mask["height"]):
                    offset = row * mask["stride_bytes"]
                    self.assertTrue(set(raw[offset:offset + mask["width"]]) <= set(range(len(mask_frame["body_ids"]))) | {255})
        self.assertGreater(summary["analyzed_frames"], 0)
        self.assertEqual(len(result["joint_names"]), 32)
        self.assertEqual(len(result["frames"]), summary["captures_read"])
        for frame in result["frames"]:
            for body in frame["bodies"]:
                self.assertEqual(len(body["joint_positions"]), 32)
                self.assertEqual(len(body["joint_confidences"]), 32)
                self.assertTrue(all(0 <= c <= 3 for c in body["joint_confidences"]))


@unittest.skipUnless(os.environ.get("PDSE_TEST_CAMERA"), "Set PDSE_TEST_CAMERA with Orbbec libraries and USB access")
class CameraIntegrationTests(unittest.TestCase):
    def test_real_rgbd_capture_returns_owned_images_and_calibration(self):
        with create_camera(CameraConfig(timeout_ms=15000)) as camera:
            calibration = camera.calibration
            frame = camera.read()
        self.assertEqual(calibration.depth_mode, "NFOV_UNBINNED")
        self.assertIsNotNone(frame.color)
        self.assertIsNotNone(frame.depth)
        self.assertEqual(frame.depth.format, "DEPTH16")
        self.assertEqual(len(frame.depth.data), frame.depth.stride_bytes * frame.depth.height)
        self.assertEqual(frame.timestamp_usec, frame.depth.timestamp_usec)
        self.assertTrue(json.loads(calibration.raw_json))


if __name__ == "__main__":
    unittest.main()
