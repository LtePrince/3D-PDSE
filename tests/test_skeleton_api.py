"""HTTP contract for independent, single-frame skeleton runs."""

import importlib.util
import json
import unittest
from unittest.mock import patch

from pdse.runtime.jobs import JobManager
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

    def test_task_contract_and_result_association(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            request = {**self.request, "path": str(self.source.relative_to(self.library.root))}
            response = self.client.post("/api/v1/jobs/skeleton", json=request)
            self.assertEqual(response.status_code, 202, response.text)
            job = response.json()
            self.assertEqual(job["kind"], "skeleton")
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
        self.assertNotIn("name", item)
        mesh = self.client.get("/api/v1/skeletons/file", params={"id": item["id"], "artifact": "skeleton.obj"})
        self.assertEqual(mesh.content, (self.root / expected / "skeleton.obj").read_bytes())

    def test_invalid_or_stale_selection_never_starts_a_worker(self):
        with patch("pdse.runtime.jobs.subprocess.Popen") as launch:
            for key, value, status, code in (
                ("gender", "neutral", 422, "invalid_request"), ("frame_id", True, 422, "invalid_request"),
                ("body_id", "7", 422, "invalid_request"), ("version", "3", 422, "invalid_request"),
                ("keypoints_sha256", "bad", 422, "invalid_request"),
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
        self.source.unlink()
        (self.base / "weights" / "v1.1.1" / "skel_female.pkl").unlink()
        filters = {k: self.options[k] for k in ("frame_id", "body_id", "keypoints_sha256")}
        with TestClient(create_app(self.base, [self.base])) as client:
            response = client.get("/api/v1/skeletons", params=filters)
            self.assertEqual(response.status_code, 200)
            item, = response.json()["items"]
            self.assertEqual(item["id"], run.name)
            self.assertEqual(item["weighted_rmse_mm"], 5)
            self.assertEqual(item["termination_reason"], "iteration_limit")
            self.assertEqual(item["timestamp_usec"], 123456)
            for key, value in (("frame_id", 92), ("body_id", 0), ("keypoints_sha256", "1" * 64)):
                self.assertEqual(client.get("/api/v1/skeletons", params={key: value}).json()["items"], [])
            for name in ("result.json", "skeleton.obj", "skin.obj"):
                response = client.get("/api/v1/skeletons/file", params={"id": run.name, "artifact": name})
                self.assertEqual(response.content, (run / name).read_bytes())
                self.assertEqual(response.headers["cache-control"], "no-store")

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
