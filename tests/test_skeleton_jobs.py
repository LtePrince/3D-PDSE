"""Exercise the serialized SKEL worker without importing PyTorch or opening a camera."""

import hashlib
import json
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from unittest.mock import patch

from pdse.cli.skeleton import parse_args
from pdse.pipeline.keypoints_to_skeleton import prepare_skeleton
from pdse.runtime.jobs import JobManager
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.skeleton import list_skeletons, skeleton_name, write_skeleton_result
from test_skeleton import photo, sample_fit


def make_inputs(test):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    base = Path(directory.name)
    library = ResourceLibrary(base / "outputs", [base])
    source = library.root / "json" / "photo with spaces.json"
    source.write_text(json.dumps(photo(), indent=2) + "\n")
    model_root = base / "weights"
    folder = model_root / "v1.1.1"
    folder.mkdir(parents=True)
    (folder / "skel_female.pkl").write_bytes(b"test weight placeholder")
    model_patch = patch("pdse.utils.storage.skel_models.model_root", return_value=model_root)
    model_patch.start()
    test.addCleanup(model_patch.stop)
    options = {"frame_id": 91, "body_id": 7, "keypoints_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "version": "1.1.1", "gender": "female"}
    return library, source, options


def write_run(source, run, *, frame_id=None, fit_strategy="keypoints"):
    _, _, provenance = prepare_skeleton(source, frame_id=frame_id, fit_strategy=fit_strategy)
    fit = sample_fit()
    if fit_strategy == "local_point_cloud":
        distances = {"before_rmse_mm": 12.4, "after_rmse_mm": 8.1}
        fit.quality["surface"] = {**distances, "accepted": True, "views": ["a"], "keypoint_rmse_mm": 5.0,
                                  "correspondence_count": 50, "regions": [{"name": "Trunk", "count": 50, **distances}]}
    write_skeleton_result(run, fit, provenance)


class Worker:
    pid = 999999

    def __init__(self, command, **kwargs):
        self.command = command
        self.output = Path(command[command.index("--output") + 1])
        self.source = Path(command[command.index("pdse.runtime.skeleton") + 1])
        self.log = kwargs["stdout"]
        self.code = 0

    def poll(self):
        return self.code

    def wait(self, **kwargs):
        return self.code


class SkeletonJobTests(unittest.TestCase):
    def setUp(self):
        self.library, self.source, self.options = make_inputs(self)
        self.manager = JobManager(self.source.parent / "absent.onnx")
        self.addCleanup(self.manager.close)
        self.root = self.library.root / "skeletons"

    def start(self):
        return self.manager.create(self.library, "skeleton", self.source, **self.options)

    def finish(self, job):
        self.manager.jobs[job["id"]]["thread"].join(4)
        self.assertIsNone(self.manager.active)
        self.assertEqual(list((self.library.root / ".jobs").glob("*.skeleton-*")), [])
        self.assertFalse(self.manager.busy(self.source))
        snapshot = self.manager.event_snapshot()
        self.assertGreater(snapshot["finished_revision"], 0)
        self.assertEqual(snapshot["finished_revision"], snapshot["revision"])
        return self.manager.get(job["id"])

    def test_publish_complete_readable_result_and_emit_completion(self):
        workers = []

        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            workers.append(process)
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            job = self.start()
            self.assertIsNone(job["skeleton_id"])
            done = self.finish(job)
        self.assertEqual(done["status"], "completed", done)
        self.assertEqual(done["fit_strategy"], "keypoints")
        command = workers[0].command
        self.assertEqual(command[command.index("--fit-strategy") + 1], "keypoints")
        self.assertNotIn("--resource-root", command)
        self.assertRegex(done["id"], r"^[0-9a-f]{32}$")
        self.assertEqual(done["skeleton_id"], "photo-skeleton-" + done["id"][:8])
        self.assertEqual(job["filename"], done["skeleton_id"])
        self.assertEqual(done["keypoints_sha256"], self.options["keypoints_sha256"])
        self.assertEqual(list_skeletons(self.root)[0]["id"], done["skeleton_id"])
        self.assertEqual(workers[0].output.parent.parent, self.library.root / ".jobs")
        self.assertNotIn("orbbec-exec", workers[0].command)
        self.assertIn(str(self.library.root.parent / "weights" / "v1.1.1"), workers[0].command)
        published = self.root / done["skeleton_id"]
        self.assertEqual(published.stat().st_mode & 0o777, 0o755)
        for name in ("result.json", "skeleton.obj", "skin.obj"):
            self.assertEqual((published / name).stat().st_mode & 0o777, 0o644, name)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.options["keypoints_sha256"])

    def test_local_point_cloud_passes_the_selected_library_to_the_worker_and_publishes_once(self):
        invocations = []

        def worker(command, **kwargs):
            process = Worker(command, **kwargs)
            args = parse_args(command[command.index("pdse.runtime.skeleton") + 1:])
            invocations.append(args)
            write_run(args.input, args.output, frame_id=args.frame_id, fit_strategy=args.fit_strategy)
            return process

        self.options["fit_strategy"] = "local_point_cloud"
        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            done = self.finish(self.start())
        self.assertEqual(done["status"], "completed", done)
        args, = invocations
        self.assertEqual((args.input, args.resource_root), (self.source, self.library.root))
        self.assertEqual((args.fit_strategy, args.frame_id, args.body_id), ("local_point_cloud", 91, 7))
        item, = list_skeletons(self.root)
        self.assertEqual((item["id"], item["fit_strategy"]), (done["skeleton_id"], "local_point_cloud"))
        result = json.loads((self.root / item["id"] / "result.json").read_text())
        self.assertEqual(result["quality"]["surface"]["after_rmse_mm"], 8.1)

    def test_local_point_cloud_rejects_a_worker_output_from_the_keypoints_strategy(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            return process

        self.options["fit_strategy"] = "local_point_cloud"
        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            done = self.finish(self.start())
        self.assertEqual((done["status"], done["error_code"]), ("failed", "invalid_result"))
        self.assertIsNone(done["skeleton_id"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_repeated_recording_fits_use_capture_name_and_never_overwrite_a_short_id(self):
        capture = "femto-bolt_720p_NFOV_UNBINNED_30fps-31049b59"
        data = dict(photo(), input_type="rgbd_recording", source_file="/videos/" + capture + ".mkv")
        self.source.write_text(json.dumps(data))
        self.options["keypoints_sha256"] = hashlib.sha256(self.source.read_bytes()).hexdigest()

        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output, frame_id=91)
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker), patch("pdse.runtime.jobs.uuid") as uuid:
            for prefix in ("08d85567", "abcdef12"):
                uuid.uuid4.return_value.hex = prefix + "0" * 24
                done = self.finish(self.start())
                self.assertEqual(done["skeleton_id"], capture + "-skeleton-" + prefix)
            first = self.root / (capture + "-skeleton-08d85567") / "result.json"
            original = first.stat().st_ino
            uuid.uuid4.return_value.hex = "08d85567" + "1" * 24
            collision = self.finish(self.start())
        self.assertEqual(collision["status"], "failed")
        self.assertIsNone(collision["skeleton_id"])
        self.assertEqual(first.stat().st_ino, original)
        self.assertEqual(len(list_skeletons(self.root)), 2)

    def test_capture_name_is_a_single_component_with_room_for_the_export_suffix(self):
        job_id = "08d85567" + "0" * 24
        self.assertEqual(skeleton_name(r"C:\photos\背面 1.v2_0001", job_id), "背面 1.v2_0001-skeleton-08d85567")
        self.assertEqual(skeleton_name("../../.hidden.MKV", job_id), "hidden-skeleton-08d85567")
        name = skeleton_name("背" * 100, job_id)
        self.assertTrue(name.endswith("-skeleton-08d85567"))
        self.assertLessEqual(len((name + ".json").encode("utf-8")), 255)

    def test_submission_reads_one_snapshot_even_when_the_worker_is_not_started(self):
        with patch.object(Path, "read_bytes", wraps=self.source.read_bytes) as read:
            with self.assertRaises(SkeletonFitError) as error:
                self.manager.create(self.library, "skeleton", self.source, **{**self.options, "body_id": 0})
        self.assertEqual(error.exception.code, "body_not_found")
        read.assert_called_once()

    def test_inaccessible_or_incomplete_run_does_not_hide_other_fits(self):
        write_run(self.source, self.root / "valid")
        damaged = self.root / "damaged"
        write_run(self.source, damaged)
        file = damaged / "result.json"
        original = file.read_bytes()
        stat_file = Path.lstat

        def lstat(path):
            if path == file:
                raise PermissionError(path)
            return stat_file(path)

        with patch.object(Path, "lstat", lstat):
            self.assertEqual([item["id"] for item in list_skeletons(self.root)], ["valid"])
        for key, field in (("parameters", "poses_rad"), ("model", "weights_sha256"),
                           ("quality", "constraint_count"), ("optimization", "warnings"),
                           ("observation", "joint_positions"), ("mapping", "active")):
            data = json.loads(original)
            del data[key][field]
            file.write_text(json.dumps(data))
            self.assertEqual([item["id"] for item in list_skeletons(self.root)], ["valid"])

    def test_stale_input_and_missing_model_are_rejected_before_worker(self):
        with patch("pdse.runtime.jobs.subprocess.Popen") as launch:
            for field, value, code in (("keypoints_sha256", "f" * 64, "input_changed"),
                                       ("gender", "male", "model_unavailable"),
                                       ("frame_id", 0, "frame_not_found"), ("body_id", 0, "body_not_found")):
                with self.subTest(field=field), self.assertRaises(SkeletonFitError) as error:
                    self.manager.create(self.library, "skeleton", self.source, **{**self.options, field: value})
                self.assertEqual(error.exception.code, code)
            launch.assert_not_called()
        self.assertIsNone(self.manager.active)

    def test_worker_failure_propagates_structured_error_and_removes_partial_result(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            process.output.mkdir()
            (process.output / "skin.obj").touch()
            process.log.write('warning\n{"status":"failed","code":"cuda_unavailable","message":"GPU needed"}\n')
            process.code = 1
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            done = self.finish(self.start())
        self.assertEqual((done["status"], done["error_code"], done["error"]), ("failed", "cuda_unavailable", "GPU needed"))
        self.assertIsNone(done["skeleton_id"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_changed_source_during_fit_never_publishes(self):
        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            self.source.write_text(json.dumps(photo()))
            return process

        with patch("pdse.runtime.jobs.subprocess.Popen", worker):
            done = self.finish(self.start())
        self.assertEqual((done["status"], done["error_code"]), ("failed", "input_changed"))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cancel_interrupts_worker_and_wins_over_successful_exit(self):
        ready = threading.Event()
        signals = []

        def worker(*args, **kwargs):
            process = Worker(*args, **kwargs)
            write_run(process.source, process.output)
            process.code = None
            ready.set()
            return process

        def interrupt(process, value):
            signals.append(value)
            process.code = 0

        with patch("pdse.runtime.jobs.subprocess.Popen", worker), patch.object(self.manager, "_signal", interrupt):
            job = self.start()
            self.assertTrue(ready.wait(2))
            self.assertTrue(self.manager.busy(self.source))
            self.assertEqual(list_skeletons(self.root), [])
            with self.assertRaises(RuntimeError):
                self.start()
            self.assertEqual(self.manager.stop(job["id"])["status"], "stopping")
            done = self.finish(job)
        self.assertEqual(signals, [signal.SIGINT])
        self.assertEqual(done["status"], "cancelled")
        self.assertIsNone(done["skeleton_id"])
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
