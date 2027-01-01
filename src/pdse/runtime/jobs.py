"""Serialized recording/inference jobs with SDK environments isolated in processes."""

from concurrent.futures import Future
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import threading
import time
import uuid

from pdse.inputs.recordings import RGBDRecording
from pdse.runtime.camera_discovery import discover_cameras
from pdse.runtime.rig_inference import finish_rig_inference
from pdse.runtime.rig_jobs import RIG_CAMERA_COMMANDS, RIG_COMMANDS, RigJob
from pdse.runtime.rig_preview import read_preview_snapshot
from pdse.runtime.workers import SOURCE_ROOT, orbbec_command, worker_environment
from pdse.pipeline.keypoints_to_skeleton import prepare_skeleton
from pdse.types.config import DEFAULT_SKEL_FIT_STRATEGY
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.constants.fusion_configs import DEFAULT_FUSION_STRATEGY, FUSION_STRATEGIES
from pdse.utils.storage.skel_models import available_templates, model_dir
from pdse.utils.storage.skeleton import keypoint_snapshot, read_skeleton_result, skeleton_name
from pdse.utils.storage.photos import read_photo
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.masks import SCHEMA as MASKS_SCHEMA, masks_destination
from pdse.utils.storage.rigs import media_collection, read_media_manifest
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE
from pdse.pipeline.back_surface import prepare_photo_analysis
from pdse.utils.storage.analyses import AnalysisRun, create_run, read_manifest
from pdse.types.analysis import STAGES as ANALYSIS_STAGES


VIDEO_JOBS = ("recording", "rig_recording")
CAMERA_JOBS = ("recording", "photo", "calibration", *RIG_CAMERA_COMMANDS)


class JobManager:
    def __init__(self, model_path, camera_library="/opt/orbbec-k4a/lib/libk4a.so"):
        self.model_path = Path(model_path)
        self.camera_library = Path(camera_library)
        self.jobs = {}
        self.lock = threading.RLock()
        self.changes = threading.Condition(self.lock)
        self._revision = 0
        self._finished_revision = 0
        self._latest_job = None
        self.active = None
        self._discovery = None
        self.closed = False

    def camera_devices(self):
        # Share concurrent scans without holding the job/event lock during SDK calls.
        with self.lock:
            if self.closed or self.active:
                raise RuntimeError("Wait for the active job to finish before scanning cameras.")
            if not self.camera_library.is_file():
                raise RuntimeError("The Orbbec camera library is missing.")
            scan = self._discovery
            if scan is None:
                self._discovery = Future()
        if scan is not None:
            return scan.result()
        try:
            result = discover_cameras()
            self._discovery.set_result(result)
            return result
        except Exception as error:
            self._discovery.set_exception(error)
            raise
        finally:
            with self.lock:
                self._discovery = None

    def create(self, library, kind, source=None, **options):
        with self.lock:
            if self.closed or self.active:
                raise RuntimeError("Another capture, inference or analysis job is active; stop it or wait for completion")
            if kind not in (*RIG_COMMANDS, "recording", "photo", "inference", "calibration", "analysis", "skeleton"):
                raise ValueError("Unknown job kind")
            if kind == "skeleton":
                source = library.validate_path(source)
            elif source is not None and not source.exists():
                raise FileNotFoundError(source)
            if kind == "inference" and not self.model_path.is_file():
                raise FileNotFoundError("Body tracking model is missing: {}".format(self.model_path))
            leveling = kind == "rig_calibration" and options.get("master_index") is not None
            if (kind in CAMERA_JOBS or leveling) and self._discovery is not None:
                raise RuntimeError("Wait for camera discovery to finish before starting capture.")
            if kind in CAMERA_JOBS and not self.camera_library.is_file():
                raise FileNotFoundError("Orbbec camera library is missing: {}".format(self.camera_library))
            job_id = uuid.uuid4().hex
            if kind in RIG_COMMANDS:
                rig = RigJob(library, job_id, kind, options)
                output = rig.output
            elif kind == "recording":
                capture_settings = "_{}_{}_{}fps".format(options["color"], options["depth"], options["fps"])
                output = library.destination(options.get("name", "femto-bolt"), "video", stem_suffix=capture_settings)
            elif kind == "photo":
                capture_settings = "_{}_{}".format(options["color"], options["depth"])
                output = library.destination(options.get("name", "femto-bolt"), "photo", stem_suffix=capture_settings)
            elif kind == "calibration":
                output = library.root / "calibrations" / (job_id + ".json")
            elif kind == "analysis":
                request = prepare_photo_analysis(library, source, options["masks_path"], options["keypoints_path"])
                request["id"] = job_id
                output = library.root / "analyses" / (source.name[:150] + "-analysis-" + job_id[:8])
                create_run(output, request)
            elif kind == "skeleton":
                fit_strategy = options.get("fit_strategy", DEFAULT_SKEL_FIT_STRATEGY)
                observation, _, _ = prepare_skeleton(
                    source, frame_id=options["frame_id"], body_id=options["body_id"],
                    expected_sha256=options["keypoints_sha256"], fit_strategy=fit_strategy)
                template = {"gender": options["gender"], "version": options["version"]}
                if template not in available_templates():
                    raise SkeletonFitError("model_unavailable", "The selected SKEL template is unavailable")
                library.folder(".jobs")
                output = library.folder("skeletons") / skeleton_name(observation.source_file, job_id)
            else:
                session = read_media_manifest(source) if media_collection(source) else None
                output = library.destination(source.stem, "json", stem_suffix="-keypoints")
            job = {"id": job_id, "kind": kind, "status": "running", "directory": str(library.root),
                   "source_id": library.identity(source) if source else None, "source_path": str(source) if source else None, "output_id": None,
                   "captures_read": 0, "elapsed_seconds": 0, "error": None,
                   "created": time.time(), "duration": options.get("duration"), "filename": output.name,
                   "delay": options.get("delay"), "preview_until": None,
                   "photo_count": options.get("count", 1) if kind == "photo" else None,
                   "output_ids": []}
            state = {"info": job, "event": threading.Event(), "process": None, "output": output, "library": library}
            if kind in RIG_COMMANDS:
                state["rig"] = rig
                job.update(photo_count=rig.operation.total, source_id=options.get("capture_id"))
                if kind == "rig_preview":
                    job["calibration_id"] = options.get("calibration_id")
                elif kind in ("rig_recording", "rig_photo"):
                    job.update(calibration_id=None)
            if kind == "skeleton":
                job.update(**template, fit_strategy=fit_strategy, frame_id=observation.frame_id, body_id=observation.body_id,
                           timestamp_usec=observation.timestamp_usec, keypoints_sha256=options["keypoints_sha256"],
                           skeleton_id=None, error_code=None)
            if kind == "analysis":
                job.update(analysis_path=str(output), analysis_inputs=request["inputs"], analysis_revision=0,
                           analysis_stage=None, analysis_stages={stage: {"status": "pending", "artifacts": []}
                                                                for stage in ANALYSIS_STAGES})
                state.update(analysis_mtime=None, protected_paths=[Path(value) for value in request["inputs"].values() if value])
            if kind == "inference":
                if session:
                    strategy = options.get("fusion_strategy", DEFAULT_FUSION_STRATEGY)
                    if strategy not in FUSION_STRATEGIES:
                        raise ValueError("Unsupported fusion strategy: " + str(strategy))
                    job.update(camera_mode="dual", calibration_id=session["calibration_id"], session_id=session["id"],
                               fusion_strategy=strategy)
                state["masks_output"] = masks_destination(library.root / "masks", source)
                if session:
                    path = state["masks_output"]
                    state["masks_b_output"] = path.with_name(path.name + "-b")
                state["masks_staging"] = library.root / ".jobs" / (job_id + ".masks")
                job.update(masks_path=None, masks_status=None)
            if kind == "calibration":
                state.update(snapshot=library.root / ".jobs" / (job_id + ".calibration.json"),
                             command=library.root / ".jobs" / (job_id + ".calibrate.json"),
                             live=None, live_revision=0, live_mtime=None, pending_attempt=None)
            if kind == "photo":
                state["photo_outputs"] = [output.with_name("{}_{:04d}".format(output.name, index))
                                           for index in range(1, job["photo_count"] + 1)]
                state["last_photo"] = None
            state["preview"] = library.root / ".jobs" / (job_id + ".jpg")
            self.jobs[job_id] = state
            self.active = job_id
            thread = threading.Thread(target=self._run, args=(state, source, options), daemon=True)
            state["thread"] = thread
            thread.start()
            self._publish(job)
            return dict(job)

    def _publish(self, job, finished=False):
        # The latest snapshot bounds memory even when a browser reads slowly.
        with self.changes:
            self._revision += 1
            if finished:
                self._finished_revision = self._revision
            self._latest_job = dict(job)
            self.changes.notify_all()

    def event_snapshot(self):
        with self.lock:
            return {"revision": self._revision, "finished_revision": self._finished_revision,
                    "job": dict(self._latest_job) if self._latest_job else None}

    def wait_for_change(self, revision, timeout=15):
        with self.changes:
            self.changes.wait_for(lambda: self._revision > revision or self.closed, timeout)
            return None if self.closed else self.event_snapshot()

    def list(self):
        with self.lock:
            return [dict(s["info"]) for s in reversed(list(self.jobs.values()))]

    def get(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise FileNotFoundError("Job does not exist")
            return dict(self.jobs[job_id]["info"])

    def stop(self, job_id):
        with self.lock:
            self.get(job_id)
            state = self.jobs[job_id]
            if state["info"]["status"] == "running":
                state["event"].set()
                state["info"]["status"] = "stopping"
                self._publish(state["info"])
            return dict(state["info"])

    def preview(self, job_id, camera="a"):
        with self.lock:
            info = self.get(job_id)
            dual = info["kind"] in RIG_CAMERA_COMMANDS
            if camera not in ("a", "b") or (camera == "b" and not dual):
                raise ValueError("Invalid preview camera for this job")
            if info["kind"] == "photo" and info["status"] in ("completed", "cancelled", "failed"):
                if time.time() >= (info.get("preview_until") or 0):
                    raise FileNotFoundError("Photo preview has expired")
                return (self.jobs[job_id]["last_photo"] / "color.jpg").read_bytes()
            if (not dual and info["kind"] not in ("recording", "photo")) or info["status"] != "running":
                raise FileNotFoundError("No live preview for this job")
            path = self.jobs[job_id]["preview"]
            if camera == "b":
                path = path.with_suffix(".b.jpg")
            # Never display an old frame as a live camera feed.
            if not path.is_file() or time.time() - path.stat().st_mtime > 3:
                raise FileNotFoundError("Waiting for a live RGB frame")
            return path.read_bytes()

    def rig_preview(self, job_id, *, include_rgb=False):
        with self.lock:
            info = self.get(job_id)
            if info["kind"] not in RIG_CAMERA_COMMANDS or info["status"] != "running":
                raise FileNotFoundError("No live dual-camera preview for this job")
            path = self.jobs[job_id]["preview"].with_suffix(".live.json")
        # Keep large preview reads outside the job control lock.
        snapshot = read_preview_snapshot(path, include_rgb)
        if snapshot is None and not include_rgb:
            raise FileNotFoundError("Waiting for a fresh dual-camera preview")
        return snapshot

    def capture_rig(self, job_id, library, *, name, count, delay):
        with self.lock:
            info = self.get(job_id)
            if (self.closed or self.active != job_id or info["kind"] != "rig_preview"
                    or info["status"] != "running" or info["directory"] != str(library.root)):
                raise RuntimeError("No running preview for this directory")
            state = self.jobs[job_id]
            state["rig"].capture(state["preview"], name, count, delay)
            state["info"].update(kind="rig_capture", photo_count=count, delay=delay)
            state["info"].pop("calibration_id", None)
            self._publish(state["info"])
            return dict(state["info"])

    def busy(self, path):
        with self.lock:
            if not self.active:
                return False
            info = self.jobs[self.active]["info"]
            paths = [info["source_path"], self.jobs[self.active]["output"]]
            paths.append(self.jobs[self.active].get("masks_output"))
            paths.append(self.jobs[self.active].get("masks_b_output"))
            paths.extend(self.jobs[self.active].get("photo_outputs", []))
            paths.extend(self.jobs[self.active].get("protected_paths", []))
            return any(p and (Path(path) == Path(p) or Path(p) in Path(path).parents) for p in paths)

    def _read_analysis(self, state):
        if state["info"]["kind"] != "analysis":
            return
        path = state["output"] / "manifest.json"
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if state["analysis_mtime"] == stamp:
            return
        manifest = read_manifest(state["output"])
        if manifest["id"] != state["info"]["id"]:
            raise ValueError("Analysis manifest belongs to another job")
        with self.lock:
            state["analysis_mtime"] = stamp
            state["info"].update(analysis_revision=manifest["revision"], analysis_stage=manifest["stage"],
                                 analysis_stages=manifest["stages"])
            self._publish(state["info"])

    def _calibration_state(self, job_id):
        self.get(job_id)
        state = self.jobs[job_id]
        if state["info"]["kind"] != "calibration":
            raise ValueError("This job is not a calibration session")
        return state

    def calibration_snapshot(self, job_id):
        with self.lock:
            state = self._calibration_state(job_id)
            data = dict(state["live"] or {"session_id": job_id, "updated": 0, "imu": None, "cloud": None,
                                          "calibration": {"id": None, "status": "idle", "elapsed_seconds": 0, "result": None}, "saved": None})
            running = state["info"]["status"] == "running"
            stale = (not data["updated"] or time.time() - data["updated"] > 3 or
                     data.get("imu_age_seconds", 0) > 0.5 or (data.get("cloud") or {}).get("age_seconds", 0) > 1)
            data.update(revision=state["live_revision"], job_status=state["info"]["status"],
                        error=state["info"]["error"], status="stopped" if not running else "stale" if stale else "live")
            if stale or not running:
                data.update(imu=None, cloud=None)
            return data

    def wait_for_calibration(self, job_id, revision, timeout=1):
        with self.changes:
            self.changes.wait_for(lambda: self.closed or self._calibration_state(job_id)["live_revision"] > revision or
                                  self.jobs[job_id]["info"]["status"] not in ("running", "stopping"), timeout)
            return None if self.closed else self.calibration_snapshot(job_id)

    def calibrate(self, job_id):
        with self.lock:
            state = self._calibration_state(job_id)
            current = self.calibration_snapshot(job_id)
            if current["status"] != "live" or not current["imu"] or not (current["cloud"] or {}).get("points"):
                raise RuntimeError("Wait for live IMU and depth data before calibrating")
            if state["pending_attempt"] or current["calibration"]["status"] in ("collecting", "processing"):
                raise RuntimeError("A calibration window is already being collected")
            attempt_id = uuid.uuid4().hex
            if state["command"].exists():
                raise RuntimeError("A calibration request is already pending")
            publish_snapshot(state["command"], {"id": attempt_id})
            state["pending_attempt"] = attempt_id
            return {"id": attempt_id, "status": "collecting"}

    def calibration_result(self, job_id):
        with self.lock:
            state = self._calibration_state(job_id)
            saved = (state["live"] or {}).get("saved")
            if not saved:
                raise FileNotFoundError("No accepted calibration has been saved in this session")
            return saved["result"]

    def _read_calibration(self, state):
        if state["info"]["kind"] != "calibration" or not state["snapshot"].is_file():
            return
        stat = state["snapshot"].stat()
        stamp = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if state["live_mtime"] == stamp:
            return
        data = json.loads(state["snapshot"].read_text())
        if data.get("session_id") != state["info"]["id"]:
            raise ValueError("Calibration snapshot belongs to another session")
        with self.changes:
            state["live"] = data
            state["live_mtime"] = stamp
            state["live_revision"] += 1
            attempt = data["calibration"]
            if attempt["id"] == state["pending_attempt"] and attempt["status"] not in ("collecting", "processing"):
                state["pending_attempt"] = None
            self.changes.notify_all()

    @staticmethod
    def _tail(path):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            return stream.read().decode("utf-8", errors="replace")

    @staticmethod
    def _signal(process, value):
        try:
            os.killpg(process.pid, value)
        except ProcessLookupError:
            pass

    def _finish_skeleton(self, state, code, log_path):
        info, library, output = state["info"], state["library"], state["output"]
        if state["event"].is_set():
            raise InterruptedError()
        if code != 0:
            # A model warning can precede or follow the worker's structured error.
            for line in reversed(self._tail(log_path).splitlines()):
                try:
                    error = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(error, dict) and error.get("status") == "failed"
                        and isinstance(error.get("code"), str) and isinstance(error.get("message"), str)):
                    raise SkeletonFitError(error["code"], error["message"])
            raise SkeletonFitError("worker_failed", "Skeleton worker failed (exit {})".format(code))
        staged = state["skeleton_staging"] / "result"
        try:
            result = read_skeleton_result(staged)
        except (ValueError, FileNotFoundError) as error:
            raise SkeletonFitError("invalid_result", "Incomplete or invalid skeleton result") from error
        source = result["input"]
        if (result.get("fit_strategy") != info["fit_strategy"] or source["keypoints_file"] != info["source_path"]
                or any(source[k] != info[k] for k in ("frame_id", "timestamp_usec", "body_id", "keypoints_sha256"))
                or any(result["model"][k] != info[k] for k in ("version", "gender"))):
            raise SkeletonFitError("invalid_result", "Skeleton worker result does not match the request")
        keypoint_snapshot(library.validate_path(info["source_path"]), info["keypoints_sha256"])
        with self.lock:
            # A stop accepted before publication always wins, even after a clean worker exit.
            if state["event"].is_set():
                raise InterruptedError()
            library.folder("skeletons")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            staged.rename(output)
            info.update(status="completed", skeleton_id=output.name, output_id=library.identity(output), captures_read=1)

    def _run(self, state, source, options):
        info, output, library = state["info"], state["output"], state["library"]
        partial = output.with_name("." + output.stem + ".partial.mkv") if info["kind"] == "recording" else output
        if info["kind"] == "photo":
            partial = library.root / ".jobs" / (info["id"] + ".photo")
        log_path = library.root / ".jobs" / (info["id"] + ".log")
        started = time.monotonic()
        try:
            if state["event"].is_set():
                raise InterruptedError("Job cancelled before startup")
            environment = worker_environment()
            if "rig" in state:
                command = state["rig"].command(library.folder(".jobs"), state["preview"], environment)
            elif info["kind"] in ("recording", "photo", "calibration"):
                command = orbbec_command("pdse.runtime.capture") + [
                    "--output", str(partial), "--preview", str(state["preview"]),
                    "--color", options.get("color", "720p"), "--depth", options.get("depth", "NFOV_UNBINNED"),
                    "--fps", str(options.get("fps", 15))]
                if info["kind"] == "calibration":
                    command = orbbec_command("pdse.runtime.calibration") + [
                        "--snapshot", str(state["snapshot"]), "--command", str(state["command"]),
                        "--results", str(library.root / "calibrations"), "--session-id", info["id"], "--duration", "600"]
                elif info["kind"] == "photo":
                    command += ["--photo", "--delay", str(options["delay"]), "--count", str(info["photo_count"])]
                else:
                    command += ["--duration", str(options["duration"])]
            elif info["kind"] == "analysis":
                if "/opt/orbbec" in environment.get("LD_LIBRARY_PATH", ""):
                    raise ValueError("Start pdse serve in the normal Microsoft SDK environment")
                command = [sys.executable, "-m", "pdse.runtime.analysis", "--output", str(output)]
            elif info["kind"] == "skeleton":
                staging = Path(mkdtemp(dir=library.folder(".jobs"), prefix=info["id"] + ".skeleton-"))
                state["skeleton_staging"] = staging
                submodule = SOURCE_ROOT.parent / "third_party" / "SKEL"
                environment["PYTHONPATH"] += os.pathsep + str(submodule)
                command = [sys.executable, "-B", "-m", "pdse.runtime.skeleton", str(source),
                           "--frame-id", str(info["frame_id"]), "--body-id", str(info["body_id"]),
                           "--fit-strategy", info["fit_strategy"],
                           "--gender", info["gender"], "--version", info["version"],
                           "--model-dir", str(model_dir(info["version"])),
                           "--output", str(staging / "result")]
                if info["fit_strategy"] == "local_point_cloud":
                    command += ["--resource-root", str(library.root)]
            else:
                # This service must be launched in the normal Microsoft SDK environment.
                if "/opt/orbbec" in environment.get("LD_LIBRARY_PATH", ""):
                    raise ValueError("Start pdse serve without orbbec-exec or an Orbbec LD_LIBRARY_PATH")
                target = state["masks_staging"] / "keypoints.json" if "masks_b_output" in state else output
                command = [sys.executable, "-m", "pdse", "offline", str(source), "--output", str(target),
                           "--device", options["device"], "--model", str(self.model_path),
                           "--floor-calibration-dir", str(library.root / "calibrations"),
                           "--masks-output", str(state["masks_staging"] / "result"),
                           "--gpu-device-id", str(options["gpu_index"]), "--timeout-ms", str(options["timeout_ms"])]
                if options["max_frames"]:
                    command += ["--max-frames", str(options["max_frames"])]
                if "fusion_strategy" in info:
                    command += ["--fusion-strategy", info["fusion_strategy"]]
            with log_path.open("w") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
                with self.lock:
                    state["process"] = process
                stopping_at = None
                notified_elapsed = 0
                while process.poll() is None:
                    self._read_calibration(state)
                    self._read_analysis(state)
                    elapsed = time.monotonic() - started
                    requested = state["event"].is_set() or (info["kind"] in VIDEO_JOBS and elapsed >= options["duration"])
                    if requested and stopping_at is None:
                        self._signal(process, signal.SIGINT)
                        stopping_at = time.monotonic()
                    if stopping_at is not None and time.monotonic() - stopping_at > 15:
                        self._signal(process, signal.SIGKILL)
                    with self.lock:
                        info["elapsed_seconds"] = round(elapsed, 1)
                        log.flush()
                        matches = re.findall(r"Processed (\d+) captures", self._tail(log_path))
                        if matches:
                            info["captures_read"] = int(matches[-1])
                        if elapsed - notified_elapsed >= 1:
                            self._publish(info)
                            notified_elapsed = elapsed
                    time.sleep(0.2)
                code = process.wait()
                self._read_calibration(state)
                self._read_analysis(state)
            if "rig" in state:
                errors = self._tail(log_path).strip().splitlines() if code else []
                state["rig"].finish(info, state["event"], self.lock, code, errors[-1][-1000:] if errors else None)
                return
            if info["kind"] == "skeleton":
                self._finish_skeleton(state, code, log_path)
                return
            if info["kind"] == "analysis":
                manifest = read_manifest(output)
                if state["event"].is_set() and manifest["status"] != "completed":
                    with self.lock:
                        info["status"] = "cancelled"
                    return
                if code != 0 or manifest["status"] != "completed":
                    raise RuntimeError(manifest.get("error") or "Photo analysis failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
                with self.lock:
                    info.update(status="completed", captures_read=1, output_id=library.identity(output))
                return
            if info["kind"] == "calibration":
                if code != 0:
                    raise RuntimeError("Calibration camera failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
                with self.lock:
                    info["status"] = "cancelled" if state["event"].is_set() else "completed"
                return
            if "masks_b_output" in state:
                if state["event"].is_set():
                    raise InterruptedError()
                if code != 0:
                    raise RuntimeError("Inference failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
                finish_rig_inference(state, self.lock)
                return
            if state["event"].is_set() and info["kind"] == "inference":
                output.unlink(missing_ok=True)
                with self.lock:
                    info["status"] = "cancelled"
                return
            if info["kind"] == "photo":
                with self.lock:
                    info["captures_read"] = 0
                for index, destination in enumerate(state["photo_outputs"], 1):
                    captured = partial / "{:04d}".format(index)
                    if not captured.is_dir():
                        break
                    try:
                        read_photo(captured)
                    except (ValueError, OSError):
                        if code != 0 or state["event"].is_set():
                            break  # A stopped/failed write stays private; earlier photos survive.
                        raise
                    if destination.exists():
                        raise FileExistsError(destination)
                    captured.rename(destination)
                    with self.lock:
                        state["last_photo"] = destination
                        info["captures_read"] = index
                        info["output_id"] = library.identity(destination)
                        info["output_ids"] = [*info["output_ids"], info["output_id"]]
                if partial.is_dir() and not any(partial.iterdir()):
                    partial.rmdir()
                if state["event"].is_set():
                    with self.lock:
                        info["status"] = "cancelled"
                    return
                if code != 0 or info["captures_read"] != info["photo_count"]:
                    raise RuntimeError("Photo capture failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
            elif info["kind"] == "recording":
                if code != 0 or not partial.is_file():
                    raise RuntimeError("Recorder failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
                # SDK playback confirms a depth + IR capture before publication.
                with RGBDRecording(partial) as recording:
                    for _ in range(150):
                        frame = recording.read()
                        if frame is None or (frame.depth is not None and frame.infrared is not None):
                            break
                    if frame is None or frame.depth is None or frame.infrared is None:
                        raise ValueError("Recording has no usable depth/IR capture in its first 150 captures")
                partial.chmod(OUTPUT_FILE_MODE)
                os.link(partial, output)
                partial.unlink()
            elif code != 0:
                raise RuntimeError("Inference failed (exit {}): {}".format(code, self._tail(log_path)[-2000:]))
            else:
                with output.open() as stream:
                    result = json.load(stream)
                masks_partial = state["masks_staging"] / "result"
                with (masks_partial / "index.json").open() as stream:
                    masks_index = json.load(stream)
                if (masks_index.get("schema_version") != MASKS_SCHEMA
                        or masks_index.get("source_file") != str(source.resolve())
                        or masks_index.get("keypoints_file") != str(output.resolve())
                        or masks_index["summary"]["captures_read"] != result["summary"]["captures_read"]
                        or len(masks_index["frames"]) != result["summary"]["captures_read"]
                        or masks_index["summary"]["status"] not in ("completed", "partial")):
                    raise ValueError("Masks output does not match the inference result")
                if state["masks_output"].exists():
                    raise FileExistsError(state["masks_output"])
                masks_partial.rename(state["masks_output"])
                with self.lock:
                    info["captures_read"] = result["summary"]["captures_read"]
                    info["masks_path"] = str(state["masks_output"])
                    info["masks_status"] = masks_index["summary"]["status"]
            with self.lock:
                info["status"] = "completed"
                if info["kind"] != "photo":
                    info["output_id"] = library.identity(output)
        except InterruptedError:
            with self.lock:
                info["status"] = "cancelled"
        except Exception as error:
            with self.lock:
                cancelling = info["kind"] == "skeleton" or ("rig" in state and info["kind"] not in VIDEO_JOBS)
                if cancelling and state["event"].is_set():
                    info["status"] = "cancelled"
                else:
                    info.update(status="failed", error=str(error))
                    if info["kind"] == "skeleton":
                        info["error_code"] = getattr(error, "code", "io_error" if isinstance(error, OSError) else "fit_failed")
            # Keep a failed recording in .jobs for recovery, not in the usable video list.
            if partial.is_file() and info["kind"] == "recording":
                os.replace(partial, library.root / ".jobs" / partial.name)
        finally:
            process = state.get("process")
            if process is not None and process.poll() is None:
                self._signal(process, signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self._signal(process, signal.SIGKILL)
                    process.wait()
            if info["kind"] == "analysis":
                try:
                    run = AnalysisRun(output)
                    if run.manifest["status"] == "running":
                        run.finish("cancelled" if state["event"].is_set() else "failed", info.get("error") or "Analysis worker stopped")
                    self._read_analysis(state)
                except (OSError, ValueError):
                    pass
            if info["kind"] == "calibration":
                state["snapshot"].unlink(missing_ok=True)
                state["snapshot"].with_suffix(".json.tmp").unlink(missing_ok=True)
                state["command"].unlink(missing_ok=True)
                state["command"].with_suffix(".json.tmp").unlink(missing_ok=True)
            if "rig" in state:
                recovery = state["rig"].cleanup(state["preview"], failed=info["status"] == "failed")
                if recovery:
                    with self.lock:
                        info["error"] += " Unverified recording retained at {}".format(recovery)
            if info["kind"] == "skeleton":
                if state.get("skeleton_staging"):
                    shutil.rmtree(state["skeleton_staging"], ignore_errors=True)
            else:
                state["preview"].unlink(missing_ok=True)
                state["preview"].with_suffix(".jpg.tmp").unlink(missing_ok=True)
            if info["kind"] == "inference":
                if state["masks_staging"].exists():
                    shutil.rmtree(state["masks_staging"])
                for temporary in output.parent.glob("." + output.name + "-*.tmp"):
                    temporary.unlink(missing_ok=True)
            with self.lock:
                if state.get("last_photo") is not None:
                    info["preview_until"] = time.time() + 10
                info["elapsed_seconds"] = round(time.monotonic() - started, 1)
                state["process"] = None
                self.active = None
                if info["kind"] == "calibration":
                    live = state.get("live")
                    if live and live["calibration"]["status"] in ("collecting", "processing"):
                        state["live"] = {**live, "calibration": {**live["calibration"], "status": "cancelled"}}
                    state["pending_attempt"] = None
                    state["live_revision"] += 1
                self._publish(info, finished=True)

    def close(self):
        with self.lock:
            self.closed = True
            self.changes.notify_all()
            states = list(self.jobs.values())
            for state in states:
                state["event"].set()
        for state in states:
            state["thread"].join(timeout=20)
