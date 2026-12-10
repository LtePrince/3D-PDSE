"""Photo analysis uses synthetic XYZ and temporary resources, never an SDK/model."""

import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch

from pdse.analysis.back_surface import REQUIRED_JOINTS, back_cloud
from pdse.pipeline.back_surface import analyze_photo, prepare_photo_analysis
from pdse.runtime.jobs import JobManager
from pdse.types.calibration import Calibration
from pdse.types.frames import Image, RGBDFrame
from pdse.types.keypoints import Body
from pdse.types.results import KeypointResult
from pdse.utils.geometry.transforms import cross, dot, in_frame, normal_aligned_frame
from pdse.utils.storage.analyses import artifact_path, create_run, read_manifest
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.masks import MasksWriter
from pdse.utils.storage.photos import write_photo


PLANE = {"n": [0, -1, 0], "p": [0, 1500, 2000], "d": 1500, "p_unit": "mm", "d_unit": "mm"}
FLOOR = {"id": "reference", "path": "/saved/reference.json", "result": {
    "schema_version": "pdse.floor-calibration.v1", "status": "accepted", "coordinate_system": "depth_camera",
    "position_unit": "mm", "serial_number": "test-camera", "created": 1, "plane": PLANE}}
POSITIONS = {"NECK": [0, -900, 2100], "SHOULDER_LEFT": [-180, -800, 2100],
             "SHOULDER_RIGHT": [180, -800, 2100], "HIP_LEFT": [-90, -250, 2100],
             "HIP_RIGHT": [90, -250, 2100], "PELVIS": [0, -230, 2100],
             "SPINE_CHEST": [0, -700, 2100], "SPINE_NAVEL": [0, -450, 2100]}
WIDTH, HEIGHT, TIMESTAMP = 32, 40, 123456


def synthetic(groove=False):
    # Include row padding to catch flattened-buffer assumptions.
    mask_rows, xyz_rows = [], []
    for v in range(HEIGHT):
        mask_rows.append(bytes(0 if 3 <= u <= 28 and 2 <= v <= 37 else 255 for u in range(WIDTH)) + b"\xff\xff")
        xyz_rows.append(b"".join(struct.pack("<hhh", (u - 16) * 20, -900 + v * 30,
                                 2000 + (round(35 * math.exp(-0.5 * (((u - 16) * 20 - 20) / 35) ** 2)) if groove else 0))
                                 for u in range(WIDTH)) + b"\x00" * 6)
    mask = Image(b"".join(mask_rows), WIDTH, HEIGHT, WIDTH + 2, "CUSTOM8", TIMESTAMP)
    xyz = Image(b"".join(xyz_rows), WIDTH, HEIGHT, WIDTH * 6 + 6, "XYZ16", TIMESTAMP)
    body = {"body_id": 7, "mask_label": 0, "joint_positions": [POSITIONS[name] for name in REQUIRED_JOINTS],
            "joint_confidences": [2] * len(REQUIRED_JOINTS), "joint_validity": [True] * len(REQUIRED_JOINTS)}
    return mask, xyz, body


class Projector:
    calls = []
    def __init__(self, calibration): self.calibration = calibration
    def __enter__(self): self.calls.append("open"); return self
    def __exit__(self, *_): self.calls.append("close")
    def project(self, depth): self.calls.append(depth.timestamp_usec); return synthetic(groove=True)[1]


def resources(base):
    library = ResourceLibrary(base / "outputs", [base])
    source = library.root / "photos/back.v2"
    keypoints = library.root / "json/back.v2-keypoints-ab12cd34.json"
    masks = library.root / "masks/back.v2-masks-ab12cd34"
    calibration = Calibration('{"synthetic":true}', "NFOV_UNBINNED", "720p")
    image, _, body = synthetic()
    depth = Image(struct.pack("<H", 2000) * WIDTH * HEIGHT, WIDTH, HEIGHT, WIDTH * 2, "DEPTH16", TIMESTAMP)
    frame = RGBDFrame(90, TIMESTAMP, Image(b"\xff\xd8test\xff\xd9", 2, 2, 0, "MJPEG", TIMESTAMP),
                      depth, Image(depth.data, WIDTH, HEIGHT, WIDTH * 2, "IR16", TIMESTAMP))
    write_photo(source, frame, calibration)
    payload = {"input_type": "rgbd_photo", "source_file": str(source), "joint_names": list(REQUIRED_JOINTS),
               "coordinates": {"frame": "depth_camera", "unit": "mm"},
               "bone_list": [], "calibration": calibration.to_dict(), "floor_calibration": FLOOR,
               "frames": [{"frame_id": 90, "timestamp_usec": TIMESTAMP, "bodies": [body]}]}
    keypoints.write_text(json.dumps(payload))
    result = KeypointResult(frame, (Body(7, ()),), "detected", 1, image)
    with MasksWriter(masks, {"source_file": str(source), "keypoints_file": str(keypoints),
            "input_type": "rgbd_photo", "camera_calibration_id": calibration.identifier}) as writer:
        writer.write(result)
        writer.prepare({"captures_read": 1})
        writer.publish()
    return library, source, masks, keypoints


class GeometryTests(unittest.TestCase):
    def test_floor_basis_is_right_handed_and_retains_origin_and_floor_offset(self):
        # Shared numeric contract with the existing browser floor-reference fixture.
        self.assertEqual(in_frame([100, 100, 700], normal_aligned_frame([0, -0.8, -0.6])), [100, 500, 500])
        for normal in ([0, -1, 0], [0, -math.cos(0.4), -math.sin(0.4)], [0, 0, -1]):
            frame = normal_aligned_frame(normal)
            self.assertEqual(in_frame([0, 0, 0], frame), [0, 0, 0])
            self.assertAlmostEqual(dot(cross(frame["x"], frame["y"]), frame["z"]), 1)
            p = [-1500 * value for value in normal]
            self.assertAlmostEqual(in_frame(p, frame)[1], 1500)
            self.assertEqual(frame["y"], [-value for value in normal])

    def test_back_roi_excludes_head_legs_sides_and_keeps_exact_pixel_association(self):
        mask, xyz, body = synthetic()
        result = back_cloud(xyz, mask, body, list(REQUIRED_JOINTS), PLANE)
        self.assertGreater(result["quality"]["back_points"], 150)
        self.assertLess(result["quality"]["back_points"], result["quality"]["body_points"])
        self.assertEqual(result["points_camera_mm"], result["points_mm"])
        for index, (u, v) in enumerate(result["pixels"]):
            self.assertEqual(mask.data[v * mask.stride_bytes + u], 0)
            self.assertEqual(result["points_mm"][index], [(u - 16) * 20, -900 + v * 30, 2000])
        for index in result["back_indices"]:
            x, y, _ = result["points_mm"][index]
            self.assertLessEqual(abs(x), 200)
            self.assertGreater(y, -900)
            self.assertLess(y, -200)

    def test_unreliable_front_facing_and_discontinuous_surfaces_are_rejected(self):
        mask, xyz, body = synthetic()
        bad = {**body, "joint_confidences": [0] * len(REQUIRED_JOINTS)}
        with self.assertRaisesRegex(ValueError, "Unreliable"):
            back_cloud(xyz, mask, bad, list(REQUIRED_JOINTS), PLANE)
        bad = {**body, "joint_positions": [[-p[0], p[1], p[2]] for p in body["joint_positions"]]}
        with self.assertRaisesRegex(ValueError, "front view"):
            back_cloud(xyz, mask, bad, list(REQUIRED_JOINTS), PLANE)
        raw = bytearray(xyz.data)
        for v in range(HEIGHT):
            for u in range(WIDTH):
                struct.pack_into("<h", raw, v * xyz.stride_bytes + u * 6 + 4, 1500 if (u + v) % 2 else 2500)
        bad_xyz = Image(bytes(raw), WIDTH, HEIGHT, xyz.stride_bytes, "XYZ16", TIMESTAMP)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            back_cloud(bad_xyz, mask, body, list(REQUIRED_JOINTS), PLANE)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.library, self.source, self.masks, self.keypoints = resources(self.base)

    def request(self, run_id="1" * 32):
        request = prepare_photo_analysis(self.library, self.source, self.masks, self.keypoints)
        request["id"] = run_id
        return request

    def test_photo_preserves_frame90_inputs_and_full_points_while_preview_is_bounded(self):
        before = {path: path.read_bytes() for root in (self.source, self.masks) for path in root.rglob("*") if path.is_file()}
        before[self.keypoints] = self.keypoints.read_bytes()
        request = self.request()
        request["parameters"]["preview_points"] = 30
        output = self.library.root / "analyses/test"
        create_run(output, request)
        result = analyze_photo(request, output, threading.Event(), Projector)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["frame_id"], 90)
        self.assertEqual(result["floor_calibration"]["selection"], "embedded_in_keypoints")
        preview = json.loads(artifact_path(output, "cloud-preview.json").read_text())
        cloud = json.loads(artifact_path(output, "cloud.json").read_text())
        self.assertLessEqual(len(preview["points_mm"]), 30)
        self.assertEqual(len(cloud["points_mm"]), cloud["quality"]["body_points"])
        self.assertTrue(any(preview["back"]))
        self.assertEqual(cloud["frame_id"], 90)
        self.assertEqual(result["schema_version"], "pdse.back-analysis.v2")
        self.assertEqual(set(result["stages"]), {"masks", "back_cloud", "contours", "reference"})
        self.assertTrue(all(stage["status"] == "completed" for stage in result["stages"].values()))
        reference = json.loads(artifact_path(output, "reference-line.json").read_text())
        self.assertTrue(reference["accepted"])
        self.assertIn("height-contours.json", reference["source_artifacts"])
        for path, data in before.items(): self.assertEqual(path.read_bytes(), data)
        with self.assertRaises(ValueError): artifact_path(output, "../request.json")
        with self.assertRaises(ValueError): artifact_path(output, "request.json")

    def test_pairing_timestamp_calibration_and_person_mismatches_are_rejected(self):
        original = json.loads(self.keypoints.read_text())
        changes = [lambda data: data["frames"][0].update(frame_id=0),
                   lambda data: data["frames"][0].update(timestamp_usec=1),
                   lambda data: data["calibration"].update(id="other"),
                   lambda data: data["frames"][0]["bodies"][0].update(body_id=99),
                   lambda data: data["coordinates"].update(unit="m"),
                   lambda data: data.update(calibration=None),
                   lambda data: data["frames"].__setitem__(0, None),
                   lambda data: data.update(input_type="rgbd_recording")]
        for change in changes:
            data = json.loads(json.dumps(original))
            change(data)
            self.keypoints.write_text(json.dumps(data))
            with self.assertRaises(ValueError): self.request()
        self.keypoints.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            prepare_photo_analysis(self.library, self.source, self.masks, self.keypoints.parent)

    def test_reference_rejection_preserves_contours_and_exposes_only_complete_diagnostics(self):
        request = self.request()
        output = self.library.root / "analyses/flat"
        create_run(output, request)
        class Flat(Projector):
            def project(self, depth): return synthetic()[1]
        with self.assertRaisesRegex(ValueError, "depth/curvature evidence"):
            analyze_photo(request, output, threading.Event(), Flat)
        manifest = read_manifest(output)
        self.assertEqual(manifest["stage"], "reference")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["stages"]["contours"]["status"], "completed")
        self.assertTrue(artifact_path(output, "height-contours.json").is_file())
        result = json.loads(artifact_path(output, "reference-line.json").read_text())
        self.assertFalse(result["accepted"])
        self.assertEqual(result["segments"], [])

    def test_cancel_during_contours_keeps_the_completed_cloud_and_hides_unpublished_artifacts(self):
        from pdse.analysis.back_contours import extract_back_contours
        request = self.request()
        output = self.library.root / "analyses/cancel-contours"
        create_run(output, request)
        stop = threading.Event()
        def cancelling(*args):
            stop.set()
            return extract_back_contours(*args)
        with patch("pdse.pipeline.back_surface.extract_back_contours", side_effect=cancelling):
            with self.assertRaises(InterruptedError):
                analyze_photo(request, output, stop, Projector)
        manifest = read_manifest(output)
        self.assertEqual(manifest["stages"]["contours"]["status"], "cancelled")
        self.assertEqual(manifest["stages"]["back_cloud"]["status"], "completed")
        self.assertTrue(artifact_path(output, "cloud.json").is_file())
        with self.assertRaises(FileNotFoundError): artifact_path(output, "surface.json")

    def test_changed_input_and_missing_reference_fail_before_sdk_projection(self):
        request = self.request()
        output = self.library.root / "analyses/changed"
        create_run(output, request)
        self.keypoints.write_text(self.keypoints.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            analyze_photo(request, output, threading.Event(), lambda *_: self.fail("SDK must not be opened"))
        self.assertEqual(read_manifest(output)["status"], "failed")
        data = json.loads(self.keypoints.read_text())
        data.pop("floor_calibration")
        self.keypoints.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "accepted floor"):
            self.request()

    def test_latest_floor_fallback_is_frozen_once_and_invalid_embedded_reference_is_not_replaced(self):
        data = json.loads(self.keypoints.read_text())
        data.pop("floor_calibration")
        self.keypoints.write_text(json.dumps(data))
        old = self.library.root / "calibrations/old.json"
        old.write_text(json.dumps(FLOOR["result"]))
        request = self.request()
        self.assertEqual(request["floor_calibration"]["selection"], "latest_at_analysis")
        self.assertEqual(request["inputs"]["calibration"], str(old))
        self.assertTrue(any("latest" in warning for warning in request["warnings"]))
        newer = {**FLOOR["result"], "created": 2, "plane": {**PLANE, "p": [0, 1400, 2000], "d": 1400}}
        (self.library.root / "calibrations/new.json").write_text(json.dumps(newer))
        output = self.library.root / "analyses/frozen"
        create_run(output, request)
        analyze_photo(request, output, threading.Event(), Projector)
        self.assertEqual(read_manifest(output)["floor_calibration"]["result"]["plane"]["d"], 1500)
        data["floor_calibration"] = {**FLOOR, "result": {**FLOOR["result"], "status": "rejected"}}
        self.keypoints.write_text(json.dumps(data))
        with self.assertRaises(ValueError): self.request()

    def test_failed_projection_keeps_mask_result_and_cancelled_runs_do_not_publish_clouds(self):
        for cancelled in (False, True):
            request = self.request()
            output = self.library.root / "analyses" / str(cancelled)
            create_run(output, request)
            stop = threading.Event()
            class Failing(Projector):
                def project(self, depth):
                    if cancelled:
                        stop.set()
                        return super().project(depth)
                    raise RuntimeError("simulated projection failure")
            with self.assertRaises(InterruptedError if cancelled else RuntimeError):
                analyze_photo(request, output, stop, Failing)
            manifest = read_manifest(output)
            self.assertEqual(manifest["status"], "cancelled" if cancelled else "failed")
            self.assertEqual(manifest["stages"]["masks"]["status"], "completed")
            self.assertTrue(artifact_path(output, "mask-preview.json").is_file())
            with self.assertRaises(FileNotFoundError): artifact_path(output, "cloud-preview.json")

    def test_manager_analysis_uses_independent_worker_without_camera_or_model(self):
        manager = JobManager(self.base / "missing-model.onnx", self.base / "missing-camera.so")
        calls = []
        class Process:
            pid = 999999
            def __init__(self, command, **kwargs):
                calls.append(command)
                output = Path(command[command.index("--output") + 1])
                request = json.loads((output / "request.json").read_text())
                analyze_photo(request, output, threading.Event(), Projector)
            def poll(self): return 0
            def wait(self): return 0
        with patch("pdse.runtime.jobs.subprocess.Popen", Process):
            job = manager.create(self.library, "analysis", source=self.source, masks_path=self.masks, keypoints_path=self.keypoints)
            manager.jobs[job["id"]]["thread"].join(3)
        result = manager.get(job["id"])
        self.assertEqual(result["status"], "completed", result)
        self.assertIn("pdse.runtime.analysis", calls[0])
        self.assertNotIn("orbbec-exec", " ".join(calls[0]))
        self.assertEqual(result["analysis_stages"]["back_cloud"]["status"], "completed")
        self.assertTrue(Path(result["analysis_path"]).is_dir())
        self.assertIsNone(manager.active)

    def test_active_analysis_protects_all_inputs_and_cancellation_keeps_completed_masks(self):
        manager = JobManager(self.base / "missing-model", self.base / "missing-camera")
        projecting = threading.Event()
        class Waiting(Projector):
            def project(self, depth):
                projecting.set()
                stop = manager.jobs[manager.active]["event"]
                if not stop.wait(3):
                    raise RuntimeError("Test did not cancel the analysis")
                return super().project(depth)
        class Process:
            pid = 999999
            def __init__(self, command, **kwargs):
                self.code = 0
                output = Path(command[command.index("--output") + 1])
                request = json.loads((output / "request.json").read_text())
                try:
                    analyze_photo(request, output, manager.jobs[manager.active]["event"], Waiting)
                except InterruptedError:
                    self.code = 130
            def poll(self): return self.code
            def wait(self): return self.code
        with patch("pdse.runtime.jobs.subprocess.Popen", Process):
            job = manager.create(self.library, "analysis", source=self.source, masks_path=self.masks, keypoints_path=self.keypoints)
            self.assertTrue(projecting.wait(2))
            for path in (self.source, self.source / "depth.raw", self.masks, self.masks / "index.json", self.keypoints, Path(FLOOR["path"])):
                self.assertTrue(manager.busy(path), path)
            with self.assertRaises(RuntimeError):
                manager.create(self.library, "analysis", source=self.source, masks_path=self.masks, keypoints_path=self.keypoints)
            manager.stop(job["id"])
            manager.jobs[job["id"]]["thread"].join(3)
        final = manager.get(job["id"])
        self.assertEqual(final["status"], "cancelled", final)
        output = Path(final["analysis_path"])
        self.assertEqual(read_manifest(output)["stages"]["masks"]["status"], "completed")
        self.assertFalse((output / "cloud.json").exists())
        self.assertFalse(manager.busy(self.masks))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")), "HTTP test dependencies are unavailable")
class HTTPTests(unittest.TestCase):
    def test_saved_manifests_survive_new_app_and_only_published_artifacts_are_readable(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app
        from test_api import StubJobs
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library, source, masks, keypoints = resources(base)
            request = prepare_photo_analysis(library, source, masks, keypoints)
            request["id"] = "1" * 32
            output = library.root / "analyses/test"
            create_run(output, request)
            analyze_photo(request, output, threading.Event(), Projector)
            with TestClient(create_app(base, [base], manager=StubJobs(base))) as client:
                response = client.get("/api/v1/analyses", params={"source_path": str(source)})
                self.assertEqual(response.json()["items"][0]["frame_id"], 90)
                self.assertEqual(client.get("/api/v1/analyses/file", params={"path": str(output), "artifact": "cloud-preview.json"}).status_code, 200)
                self.assertEqual(client.get("/api/v1/analyses/file", params={"path": str(output), "artifact": "height-contours.json"}).status_code, 200)
                self.assertTrue(client.get("/api/v1/analyses/file", params={"path": str(output), "artifact": "reference-line.json"}).json()["accepted"])
                self.assertEqual(client.get("/api/v1/analyses/file", params={"path": str(output), "artifact": "request.json"}).status_code, 400)
                self.assertEqual(client.get("/api/v1/analyses/file", params={"path": str(source), "artifact": "manifest.json"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
