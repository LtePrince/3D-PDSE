import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from pdse.cli.main import main
from pdse.runtime.offline import analyze_recording
from pdse.types.calibration import Calibration
from pdse.types.config import K4ABTConfig, OfflineConfig
from pdse.types.frames import Image, RGBDFrame
from pdse.types.results import KeypointResult
from pdse.utils.storage.results import ResultWriter
from pdse.utils.storage.calibrations import save_calibration


class Recording:
    frames = [RGBDFrame(0, 100, depth=Image(b"\x01\x00", 1, 1, 2, "DEPTH16", 100)),
              RGBDFrame(1, 200),
              RGBDFrame(2, 300, depth=Image(b"\x01\x00", 1, 1, 2, "DEPTH16", 300))]
    calibration = Calibration('{}', "NFOV_UNBINNED", "720p")
    closed = False

    def __init__(self, path):
        self.iterator = iter(self.frames)

    def __enter__(self):
        return self

    def read(self):
        return next(self.iterator, None)

    def __exit__(self, *_):
        Recording.closed = True


class Model:
    metadata = {"joint_names": [], "bone_list": [], "k4abt_sdk_version": "test"}
    closed = False
    fail = False

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def predict(self, frame):
        if Model.fail and frame.frame_id == 1:
            raise RuntimeError("SDK failed")
        mask = Image(b"\xff", 1, 1, 1, "CUSTOM8", frame.timestamp_usec) if frame.depth else None
        return KeypointResult(frame, (), "missing_depth" if frame.frame_id == 1 else "no_body", 1.0, mask)

    def __exit__(self, *_):
        Model.closed = True


class OfflineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input = self.root / "recording with spaces.mkv"
        self.input.touch()
        self.weights = self.root / "model.onnx"
        self.weights.touch()
        self.output = self.root / "results.json"
        self.config = OfflineConfig(K4ABTConfig(model_path=self.weights))
        Recording.closed = Model.closed = Model.fail = False
        self.recording_patch = patch("pdse.runtime.offline.RGBDRecording", Recording)
        self.model_patch = patch("pdse.runtime.offline.K4ABTModel", Model)
        self.recording_patch.start()
        self.model_patch.start()
        self.addCleanup(self.recording_patch.stop)
        self.addCleanup(self.model_patch.stop)

    def test_missing_depth_and_no_person_are_distinct_and_frames_are_preserved(self):
        summary = analyze_recording(self.input, self.output, self.config)
        result = json.loads(self.output.read_text())
        self.assertEqual([f["frame_id"] for f in result["frames"]], [0, 1, 2])
        self.assertEqual([f["status"] for f in result["frames"]], ["no_body", "missing_depth", "no_body"])
        self.assertEqual(summary["analyzed_frames"], 2)
        self.assertEqual(summary["missing_depth_frames"], 1)
        self.assertTrue(Recording.closed and Model.closed)
        self.assertIsNone(result["floor_calibration"])
        masks = Path(summary["masks_path"])
        self.assertRegex(masks.name, r"^recording with spaces-masks-[0-9a-f]{8}$")
        self.assertEqual(masks.parent, self.root / "masks")
        index = json.loads((masks / "index.json").read_text())
        self.assertEqual(index["source_file"], str(self.input))
        self.assertEqual(index["keypoints_file"], str(self.output))
        self.assertEqual([f["frame_id"] for f in index["frames"]], [0, 1, 2])
        self.assertEqual([f["timestamp_usec"] for f in index["frames"]], [100, 200, 300])
        self.assertEqual(index["summary"]["frames_with_masks"], 2)
        self.assertEqual(summary["masks_status"], "completed")
        self.assertFalse(any("mask" in key for key in result))
        self.assertNotIn("masks_path", result["summary"])
        self.assertTrue(all("body_index_map" not in frame for frame in result["frames"]))

    def test_latest_floor_reference_is_frozen_in_the_result_without_transforming_model_output(self):
        directory = self.root / "calibrations"
        directory.mkdir()
        reference = {"schema_version": "pdse.floor-calibration.v1", "status": "accepted",
                     "coordinate_system": "depth_camera", "position_unit": "mm", "serial_number": "camera",
                     "created": 100, "plane": {"n": [0, -0.8, -0.6], "p": [100, 900, 1300],
                                               "d": 1500, "p_unit": "mm", "d_unit": "mm"}}
        save_calibration(directory, "1" * 32, "2" * 32, {**reference, "created": 50})
        selected = save_calibration(directory, "1" * 32, "3" * 32, reference)
        original = Model.predict
        def predict(model, frame):
            if frame.frame_id == 0:
                save_calibration(directory, "1" * 32, "4" * 32, {**reference, "created": 200})
            return original(model, frame)
        with patch.object(Model, "predict", predict):
            analyze_recording(self.input, self.output, self.config)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["floor_calibration"]["path"], str(selected))
        self.assertEqual(result["floor_calibration"]["result"], reference)
        self.assertEqual(result["floor_calibration"]["application"], "preview")
        self.assertEqual(result["processing"]["project_postprocessing"], [])
        self.assertEqual(result["calibration"], Recording.calibration.to_dict())
        self.assertEqual([frame["timestamp_usec"] for frame in result["frames"]], [100, 200, 300])

    def test_inference_error_preserves_existing_output_and_cleans_temporary(self):
        self.output.write_text("previous result")
        Model.fail = True
        config = OfflineConfig(self.config.model, overwrite=True)
        with self.assertRaisesRegex(RuntimeError, "SDK failed"):
            analyze_recording(self.input, self.output, config)
        self.assertEqual(self.output.read_text(), "previous result")
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        self.assertTrue(Recording.closed and Model.closed)
        self.assertEqual(list((self.root / "masks").iterdir()), [])

    def test_output_is_not_overwritten_without_explicit_option(self):
        self.output.write_text("existing")
        with self.assertRaises(FileExistsError):
            analyze_recording(self.input, self.output, self.config)
        self.assertEqual(self.output.read_text(), "existing")

    def test_max_frames_limits_capture_reads(self):
        config = OfflineConfig(self.config.model, max_frames=1)
        summary = analyze_recording(self.input, self.output, config)
        self.assertEqual(summary["captures_read"], 1)
        self.assertEqual(len(json.loads(self.output.read_text())["frames"]), 1)
        index = json.loads((Path(summary["masks_path"]) / "index.json").read_text())
        self.assertEqual(len(index["frames"]), 1)

    def test_masks_default_to_resource_root_and_explicit_directory_is_supported(self):
        self.output = self.root / "outputs/json/unrelated-keypoint-name.json"
        first = analyze_recording(self.input, self.output, self.config)
        self.assertEqual(Path(first["masks_path"]).parent, self.root / "outputs/masks")
        self.assertTrue(Path(first["masks_path"]).name.startswith(self.input.stem + "-masks-"))
        custom = self.root / "custom/masks-group"
        second = analyze_recording(self.input, self.output, OfflineConfig(self.config.model, overwrite=True, masks_output=custom))
        self.assertEqual(second["masks_path"], str(custom))
        self.assertTrue(Path(first["masks_path"]).is_dir())

    def test_mask_publication_failure_reports_preserved_keypoints(self):
        with patch("pdse.runtime.offline.MasksWriter.publish", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(RuntimeError, "Keypoints were saved.*masks publication failed"):
                analyze_recording(self.input, self.output, self.config)
        self.assertEqual(json.loads(self.output.read_text())["summary"]["status"], "completed")
        self.assertEqual(list((self.root / "masks").iterdir()), [])

    def test_input_cannot_be_used_as_output_even_with_overwrite(self):
        with self.assertRaisesRegex(ValueError, "different"):
            analyze_recording(self.input, self.input, OfflineConfig(self.config.model, overwrite=True))

    def test_all_missing_depth_is_not_reported_as_success(self):
        with patch.object(Recording, "frames", [RGBDFrame(1, 123)]):
            with self.assertRaisesRegex(ValueError, "No usable depth"):
                analyze_recording(self.input, self.output, self.config)
        self.assertFalse(self.output.exists())

    def test_cli_reports_sdk_failure_as_nonzero_exit(self):
        Model.fail = True
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main(["offline", str(self.input), "-o", str(self.output), "--model", str(self.weights)])
        self.assertEqual(code, 1)
        self.assertIn("SDK failed", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_cli_passes_fusion_strategy_without_changing_single_camera_output(self):
        self.assertEqual(self.config.fusion_strategy, "kinematic")
        for extra, strategy in (([], "kinematic"), (["--fusion-strategy", "confidence"], "confidence")):
            output = self.root / (strategy + ".json")
            args = ["offline", str(self.input), "-o", str(output), "--model", str(self.weights)]
            with patch("pdse.cli.main.analyze_recording", wraps=analyze_recording) as run, redirect_stdout(io.StringIO()):
                self.assertEqual(main(args + extra), 0)
            self.assertEqual(run.call_args.args[2].fusion_strategy, strategy)
            self.assertEqual(json.loads(output.read_text())["processing"],
                             {"stage": "model_output", "project_postprocessing": []})

    def test_invalid_fusion_strategy_is_rejected_before_inference(self):
        with self.assertRaisesRegex(ValueError, "fusion strategy"):
            OfflineConfig(self.config.model, fusion_strategy="unknown")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["offline", str(self.input), "-o", str(self.output), "--fusion-strategy", "unknown"])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())


class WriterTests(unittest.TestCase):
    def test_nonfinite_results_are_rejected_and_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            with self.assertRaises(ValueError):
                with ResultWriter(path, {"schema": "test"}) as writer:
                    writer.write({"position": float("nan")})
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_competing_output_is_not_overwritten_at_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            with self.assertRaises(FileExistsError):
                with ResultWriter(path, {}) as writer:
                    writer.write({"frame_id": 0})
                    path.write_text("another writer")
                    writer.commit({})
            self.assertEqual(path.read_text(), "another writer")
            self.assertEqual(len(list(Path(directory).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
