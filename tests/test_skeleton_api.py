"""HTTP contract for independent, single-frame skeleton runs."""

import hashlib
import importlib.util
import json
import unittest
from unittest.mock import patch

from pdse.analysis.posture import analyze_posture
from pdse.inputs.human_point_cloud import CloudView
from pdse.runtime.jobs import JobManager
from pdse.utils.storage.skeleton import read_skeleton_result
from test_back_analysis import FLOOR
from test_skeleton_jobs import Worker, make_inputs, write_run


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")), "HTTP dependencies unavailable")
class SkeletonAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app

        self.library, self.source, self.options = make_inputs(self)
        self.base = self.library.root.parent
        self.root = self.library.root / "skeletons"
        self.manager = JobManager(self.base / "absent.onnx")
        self.client = TestClient(create_app(self.base, [self.base], manager=self.manager))
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))
        self.request = {"path": str(self.source), **self.options}
        self.preview = "/api/v1/skeletons/point-cloud"
        self.selection = {k: self.request[k] for k in ("path", "frame_id", "body_id", "keypoints_sha256")}

    def test_fingerprint_is_the_hash_of_unmodified_keypoint_bytes(self):
        params = {"path": str(self.source), "fingerprint": "sha256"}
        response = self.client.get("/api/v1/resources/file", params=params)
        self.assertEqual(response.content, self.source.read_bytes())
        self.assertEqual(response.headers["etag"], '"' + self.options["keypoints_sha256"] + '"')
        self.assertEqual(response.headers["cache-control"], "no-store")
        params["path"] = str(self.source.relative_to(self.library.root))
        relative = self.client.get("/api/v1/resources/file", params=params)
        self.assertEqual(relative.content, response.content)
        self.assertEqual(relative.headers["etag"], response.headers["etag"])
        video = self.library.root / "videos" / "input.mkv"
        video.write_bytes(b"MKV")
        params["path"] = str(video)
        self.assertEqual(self.client.get("/api/v1/resources/file", params=params).status_code, 400)

    def test_templates_are_discovered_from_local_files_only(self):
        version = self.base / "weights" / "v3.0.2"
        version.mkdir()
        (version / "skel_male_v3.0.2.pkl").write_bytes(b"placeholder")
        (version / "skel_female_v3.0.2.pkl").symlink_to(self.source)
        result = self.client.get("/api/v1/capabilities").json()["skeleton"]
        self.assertEqual(result, {"device": "cuda", "templates": [
            {"gender": "female", "version": "1.1.1"}, {"gender": "male", "version": "3.0.2"}]})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Point clouds use NumPy")
    def test_point_cloud_preview_returns_uncached_flat_xyz_and_each_views_own_identity(self):
        import numpy as np

        source = json.loads(self.source.read_bytes())
        source.update(camera_mode="dual", rig={"reference_camera": "a", "media_kind": "photo",
                                               "session_id": "1" * 32, "calibration_id": "2" * 32})
        frame = source["frames"][0]
        a = {key: frame[key] for key in ("frame_id", "timestamp_usec", "status", "bodies")}
        b = dict(a, frame_id=108, timestamp_usec=123620, bodies=[dict(a["bodies"][0], body_id=42)])
        frame.update(pair_index=1, views={"a": a, "b": b}, association={
            "matched_count": 1, "bodies": [{"body_id_a": 7, "body_id_b": 42, "status": "matched"}]})
        self.source.write_text(json.dumps(source))
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        points = np.array([[[0, 0, 0], [1, -2.246, 1000]], [[3, 4, 1010], [7, 8, 900]]], dtype=np.float32)
        views = {"a": CloudView(points, np.zeros(3), 91, 7, 123456),
                 "b": CloudView(points[1:], np.array([10, 20, 0]), 108, 42, 123620)}
        (self.base / "weights" / "v1.1.1" / "skel_female.pkl").unlink()
        params = dict(self.selection, path=str(self.source.relative_to(self.library.root)), keypoints_sha256=digest)
        with patch("pdse.runtime.skeleton_preview.load_human_clouds", return_value=views) as load, \
                patch("pdse.utils.constants.fitting_configs.PREVIEW_POINTS_PER_VIEW", 2):
            response = self.client.get(self.preview, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json(), {
            "frame_id": 91, "body_id": 7, "timestamp_usec": 123456, "keypoints_sha256": digest,
            "views": {
                "a": {"frame_id": 91, "body_id": 7, "timestamp_usec": 123456,
                      "points_mm": [1, -2.25, 1000, 7, 8, 900]},
                "b": {"frame_id": 108, "body_id": 42, "timestamp_usec": 123620,
                      "points_mm": [3, 4, 1010, 7, 8, 900]},
            },
        })
        load.assert_called_once()
        path, data, observation = load.call_args.args
        self.assertEqual((path, data, load.call_args.kwargs["root"]), (self.source, source, self.library.root))
        self.assertEqual((observation.frame_id, observation.body_id, observation.pair_index), (91, 7, 1))
        self.assertFalse(self.manager.jobs)

    def test_point_cloud_preview_rejects_stale_or_invalid_selections_before_loading_depth(self):
        link = self.source.with_name("linked.json")
        link.symlink_to(self.source)
        video = self.library.root / "videos" / "input.mkv"
        video.touch()
        with patch("pdse.runtime.skeleton_preview.load_human_clouds") as load:
            for key, value, status, code in (
                ("keypoints_sha256", "bad", 422, "invalid_request"),
                ("keypoints_sha256", "f" * 64, 409, "input_changed"),
                ("frame_id", -1, 422, "invalid_request"), ("frame_id", 0, 400, "frame_not_found"),
                ("body_id", 0xffffffff, 422, "invalid_request"), ("body_id", 8, 400, "body_not_found"),
                ("path", str(video), 400, "invalid_input"), ("path", str(link), 400, None),
                ("path", "json/missing.json", 404, None),
            ):
                with self.subTest(key=key, value=value):
                    response = self.client.get(self.preview, params={**self.selection, key: value})
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertEqual(response.json().get("code"), code)
                    self.assertIsInstance(response.json()["detail"], str)
            load.assert_not_called()

    def test_point_cloud_preview_requires_the_selected_library_and_matching_masks(self):
        outside = self.base / "other.json"
        outside.write_bytes(self.source.read_bytes())
        for path, reason in ((str(self.source), "masks"), ("../other.json", "selected library")):
            with self.subTest(path=path):
                response = self.client.get(self.preview, params=dict(self.selection, path=path))
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()["code"], "invalid_point_cloud")
                self.assertIn(reason, response.json()["detail"])
        self.assertFalse(self.manager.jobs)

    def test_local_point_cloud_job_reports_worker_errors_and_forbids_resource_root_overrides(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            process.log.write('{"status":"failed","code":"invalid_point_cloud","message":"Missing masks"}\n')
            process.code = 1
            return process

        request = dict(self.request, fit_strategy="local_point_cloud")
        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            response = self.client.post("/api/v1/jobs/skeleton", json=dict(request, resource_root="/tmp"))
            self.assertEqual(response.status_code, 422, response.text)
            response = self.client.post("/api/v1/jobs/skeleton", json=request)
            self.assertEqual(response.status_code, 202, response.text)
            job = response.json()
            self.assertEqual(job["fit_strategy"], "local_point_cloud")
            self.manager.jobs[job["id"]]["thread"].join(3)
        done = self.client.get("/api/v1/jobs/" + job["id"]).json()
        self.assertEqual((done["status"], done["error_code"], done["error"]),
                         ("failed", "invalid_point_cloud", "Missing masks"))
        self.assertEqual(self.client.get("/api/v1/skeletons").json()["items"], [])

    def test_task_contract_and_result_association(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            request = {**self.request, "path": str(self.source.relative_to(self.library.root)),
                       "fit_strategy": "keypoints"}
            response = self.client.post("/api/v1/jobs/skeleton", json=request)
            self.assertEqual(response.status_code, 202, response.text)
            job = response.json()
            self.assertEqual(job["kind"], "skeleton")
            self.assertEqual(job["fit_strategy"], "keypoints")
            self.assertEqual(job["source_path"], str(self.source))
            self.assertIsNone(job["skeleton_id"])
            for key, value in self.options.items():
                self.assertEqual(job[key], value)
            self.manager.jobs[job["id"]]["thread"].join(3)
        result = self.client.get("/api/v1/jobs/" + job["id"]).json()
        self.assertEqual(result["status"], "completed", result)
        self.assertIsNone(result["error_code"])
        expected = "photo-skeleton-" + job["id"][:8]
        self.assertEqual(job["filename"], expected)
        self.assertEqual(result["skeleton_id"], expected)
        item, = self.client.get("/api/v1/skeletons").json()["items"]
        self.assertEqual(item["id"], expected)
        self.assertEqual(item["fit_strategy"], "keypoints")
        self.assertEqual((item["source_file"], item["input_type"]), ("photo", "rgbd_photo"))
        self.assertNotIn("name", item)
        mesh = self.client.get("/api/v1/skeletons/file", params={"id": item["id"], "artifact": "skeleton.obj"})
        self.assertEqual(mesh.content, (self.root / expected / "skeleton.obj").read_bytes())

    def test_invalid_or_stale_selection_never_starts_a_worker(self):
        with patch("pdse.runtime.jobs.subprocess.Popen") as launch:
            for key, value, status, code in (
                ("gender", "neutral", 422, "invalid_request"), ("frame_id", True, 422, "invalid_request"),
                ("body_id", "7", 422, "invalid_request"), ("version", "3", 422, "invalid_request"),
                ("keypoints_sha256", "bad", 422, "invalid_request"),
                ("fit_strategy", "depth_point_cloud", 422, "invalid_request"),
                ("model_dir", "/tmp", 422, "invalid_request"), ("device", "cpu", 422, "invalid_request"),
                ("output", "other", 422, "invalid_request"), ("body_id", 0, 400, "body_not_found"),
                ("keypoints_sha256", "0" * 64, 409, "input_changed"), ("gender", "male", 409, "model_unavailable"),
            ):
                with self.subTest(key=key):
                    response = self.client.post("/api/v1/jobs/skeleton", json={**self.request, key: value})
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertEqual(response.json()["code"], code)
                    self.assertIsInstance(response.json()["detail"], str)
            launch.assert_not_called()

    def test_cli_directory_discovery_survives_restart_without_weights_or_source(self):
        from fastapi.testclient import TestClient
        from pdse.api.app import create_app

        run = self.root / "photo-91-female"
        write_run(self.source, run)
        manifest = run / "result.json"
        previous = json.loads(manifest.read_text())
        del previous["fit_strategy"]
        manifest.write_text(json.dumps(previous))
        self.source.unlink()
        (self.base / "weights" / "v1.1.1" / "skel_female.pkl").unlink()
        filters = {k: self.options[k] for k in ("frame_id", "body_id", "keypoints_sha256")}
        with TestClient(create_app(self.base, [self.base])) as client:
            response = client.get("/api/v1/skeletons", params=filters)
            self.assertEqual(response.status_code, 200)
            item, = response.json()["items"]
            self.assertEqual(item["id"], run.name)
            self.assertEqual(item["fit_strategy"], "keypoints")
            self.assertEqual(item["weighted_rmse_mm"], 5)
            self.assertEqual(item["termination_reason"], "iteration_limit")
            self.assertEqual(item["timestamp_usec"], 123456)
            for key, value in (("frame_id", 92), ("body_id", 0), ("keypoints_sha256", "1" * 64)):
                self.assertEqual(client.get("/api/v1/skeletons", params={key: value}).json()["items"], [])
            for name in ("result.json", "skeleton.obj", "skin.obj"):
                response = client.get("/api/v1/skeletons/file", params={"id": run.name, "artifact": name})
                self.assertEqual(response.content, (run / name).read_bytes())
                self.assertEqual(response.headers["cache-control"], "no-store")

    def test_posture_reads_one_complete_fit_and_returns_an_uncached_report(self):
        source = json.loads(self.source.read_bytes())
        source.update(input_type="rgbd_recording", source_file="/videos/walk.mkv", floor_calibration=FLOOR)
        self.source.write_text(json.dumps(source))
        run = self.base / "other" / "skeletons" / "standing frame"
        write_run(self.source, run, frame_id=91)
        self.source.unlink()
        item, = self.client.get("/api/v1/skeletons", params={"directory": "other"}).json()["items"]
        self.assertEqual((item["source_file"], item["input_type"]), ("/videos/walk.mkv", "rgbd_recording"))
        params = {"directory": "other", "skeleton_id": item["id"]}
        original = {p.name: p.read_bytes() for p in run.iterdir()}
        expected = analyze_posture(json.loads(original["result.json"]))
        with patch("pdse.utils.storage.skeleton.read_skeleton_result", wraps=read_skeleton_result) as read:
            response = self.client.get("/api/v1/analyses/posture", params=params)
            read.assert_called_once_with(run)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json(), {**expected, "skeleton_id": run.name})
        self.assertEqual(response.json()["metrics"]["hips"]["values"]["left_minus_right_mm"], -20)
        self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, original)
        self.assertEqual(self.client.get("/api/v1/analyses", params={"directory": "other"}).json()["items"], [])
        self.assertFalse(self.manager.jobs)

    def test_posture_supports_legacy_fits_without_a_floor(self):
        run = self.root / "legacy"
        write_run(self.source, run)
        path = run / "result.json"
        data = json.loads(path.read_bytes())
        data["schema_version"] = "pdse.skeleton.v1"
        data["mapping"]["version"] = "k4abt32-skel24.v1"
        del data["shape"], data["quality"]["shoulders"], data["quality"]["angular_residuals"]
        data["optimization"] = {"termination_reason": "iteration_limit", "warnings": []}
        path.write_text(json.dumps(data))
        response = self.client.get("/api/v1/analyses/posture", params={"skeleton_id": run.name})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["skeleton_schema"], "pdse.skeleton.v1")
        self.assertEqual(report["schema_version"], "pdse.posture.v1")
        self.assertEqual(report["metrics"]["trunk"]["reason"], "missing_floor_calibration")

    def test_posture_rejects_unsafe_ids_and_incomplete_or_invalid_fits(self):
        url = "/api/v1/analyses/posture"
        run = self.root / "complete"
        write_run(self.source, run)
        (self.root / "linked").symlink_to(run)
        write_run(self.source, self.root / ".hidden")
        self.assertEqual(self.client.get(url).status_code, 422)
        for name in ("", ".hidden", "linked", "../complete", str(run), "complete/result.json"):
            with self.subTest(name=name):
                self.assertEqual(self.client.get(url, params={"skeleton_id": name}).status_code, 400)
        params = {"skeleton_id": run.name}
        manifest = run / "result.json"
        original = manifest.read_bytes()
        manifest.write_text(json.dumps({**json.loads(original), "status": "failed"}))
        self.assertEqual(self.client.get(url, params=params).status_code, 400)
        manifest.write_bytes(original)
        mesh = run / "skin.obj"
        mesh.unlink()
        self.assertEqual(self.client.get(url, params=params).status_code, 404)
        mesh.symlink_to(run / "skeleton.obj")
        self.assertEqual(self.client.get(url, params=params).status_code, 400)

    def test_hidden_partial_symlink_and_malicious_artifacts_are_inaccessible(self):
        run = self.root / "published"
        write_run(self.source, run)
        write_run(self.source, self.root / ".private")
        (self.root / "linked").symlink_to(run)
        for name, artifact in (("../published", "result.json"), ("linked", "skin.obj"), (".private", "skin.obj"),
                               (str(run), "result.json"), (run.name, "../result.json"), (run.name, "input.json")):
            response = self.client.get("/api/v1/skeletons/file", params={"id": name, "artifact": artifact})
            self.assertEqual(response.status_code, 400)
        self.assertEqual(len(self.client.get("/api/v1/skeletons").json()["items"]), 1)
        manifest = run / "result.json"
        self.assertEqual(self.client.request("DELETE", "/api/v1/resources/file",
                                             json={"path": str(manifest)}).status_code, 400)
        data = json.loads(manifest.read_bytes())
        data["meshes"]["skin"] = "../skin.obj"
        manifest.write_text(json.dumps(data))
        self.assertEqual(self.client.get("/api/v1/skeletons").json()["items"], [])
        data["meshes"]["skin"] = "skin.obj"
        manifest.write_text(json.dumps(data))
        (run / "skin.obj").unlink()
        self.assertEqual(self.client.get("/api/v1/skeletons").json()["items"], [])
        (run / "skin.obj").symlink_to(self.source)
        self.assertEqual(self.client.get("/api/v1/skeletons/file", params={"id": run.name}).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/skeletons").json()["items"], [])


if __name__ == "__main__":
    unittest.main()
