"""Commands for the shared JobManager. Each owns its worker arguments and publication checks."""

from abc import ABC, abstractmethod
from dataclasses import fields
import json
from pathlib import Path
import shutil
import signal
import sys
from tempfile import mkdtemp
from typing import Optional

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.inputs.recordings import RGBDRecording
from pdse.pipeline.rig import check_board_sequence, check_overlap_inputs
from pdse.runtime.workers import orbbec_command
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rig_pairs import describe_capture
from pdse.utils.storage.rig_recordings import describe_recording
from pdse.utils.storage.rigs import CALIBRATIONS, CAPTURES, OVERLAPS, PHOTOS, RECORDINGS, cameras


class RigCommand(ABC):
    collection: str
    total: Optional[int]

    @abstractmethod
    def command(self, output, preview, environment) -> list:
        pass

    @abstractmethod
    def result(self, output):
        pass

    def can_publish(self, code, stopped):
        return not code and not stopped

    def check_completion(self, code, stopped, data, worker_error):
        if stopped:
            raise InterruptedError()
        if code or not data or data.get("count", self.total) != self.total:
            raise RuntimeError(worker_error or "Rig worker did not produce all requested results")


class _CameraCommand(RigCommand):
    """Share camera configuration and device identity checks across acquisition modes."""

    live = False

    def __init__(self, repository, options):
        self.options = dict(options)
        self.preview_args = ["--rig-root", str(repository.root)] if self.collection == CAPTURES else []
        self.total = options.get("count")
        self.rig = RigCaptureConfig(**{field.name: options[field.name] for field in fields(RigCaptureConfig)
                                       if field.name in options})
        self.rig.cameras(CameraConfig(color_resolution=options["color"], depth_mode=options["depth"], fps=options["fps"]))

    def command(self, output, preview, environment):
        args = orbbec_command("pdse.runtime.rig_capture") + ["--output", str(output), "--preview", str(preview)]
        if self.live:
            args.append("--live")
        args.extend(self.preview_args)
        for key, value in self.options.items():
            if value is not None and key != "name" and not (self.live and key in ("count", "delay")):
                args.extend(["--" + key.replace("_", "-"), str(value)])
        return args

    def result(self, output):
        data = self.describe(output)
        if data:
            self.rig.check_serials(data["serial_a"], data["serial_b"])
        return data

    @abstractmethod
    def describe(self, output):
        pass


class CapturePairs(_CameraCommand):
    collection = CAPTURES

    def can_publish(self, code, stopped):
        # Each completed pair is independently committed, even if the worker failed later.
        return True

    def describe(self, output):
        # A killed worker can leave only its last, uncommitted pair in this directory.
        shutil.rmtree(output / ".pair", ignore_errors=True)
        return describe_capture(output, self.options)


class PhotographRig(CapturePairs):
    """Keep subject photo sequences out of the board calibration history."""

    collection = PHOTOS


class RecordRig(_CameraCommand):
    collection = RECORDINGS

    def can_publish(self, code, stopped):
        # Stop requests a clean flush of both tracks, just like duration expiry.
        return not code

    def check_completion(self, code, stopped, data, worker_error):
        if code:
            raise RuntimeError(worker_error or "Dual-camera recording failed (exit {})".format(code))
        if not data:
            if stopped:
                raise InterruptedError()
            raise RuntimeError("No synchronized RGBD pairs recorded. Check duration, sync cables and camera roles.")

    def describe(self, output):
        return describe_recording(output, self.options, RGBDRecording)

    @staticmethod
    def has_recorded_data(output):
        def nonempty(path):
            return not path.is_symlink() and path.is_file() and path.stat().st_size > 0

        return (not output.is_symlink() and nonempty(output / "pairs.jsonl")
                and any(nonempty(output / side) for side in ("a.mkv", "b.mkv")))


class PreviewRig(CapturePairs):
    """Keep both cameras open until stopped or promoted to one saved sequence."""

    live = True

    def __init__(self, repository, options):
        super().__init__(repository, options)
        selected = self.options.pop("calibration_id", None)
        if selected:
            repository.read(CALIBRATIONS, selected)
            self.preview_args = ["--extrinsics", str(repository.path(CALIBRATIONS, selected) / "manifest.json")]

    def capture(self, preview, name, count, delay):
        if self.total is not None:
            raise RuntimeError("This session already has a capture request")
        publish_snapshot(preview.with_suffix(".capture.json"), {"count": count, "delay": delay})
        self.options = dict(self.options, name=name, count=count, delay=delay)
        self.total = count


class _OfflineCommand(RigCommand):
    """Share the Microsoft SDK environment and check every derived result before publication."""

    @abstractmethod
    def validate(self, data, output):
        pass

    def __init__(self, repository, options):
        self.repository = repository
        self.options = options
        self.capture = repository.read(CAPTURES, options["capture_id"])

    def command(self, output, preview, environment):
        if "/opt/orbbec" in environment.get("LD_LIBRARY_PATH", ""):
            raise ValueError("Start pdse serve in the normal Microsoft SDK environment")
        args = [sys.executable, "-m", "pdse.runtime.rig_analysis", "--root", str(self.repository.root),
                "--output", str(output)]
        for key, value in self.options.items():
            args.extend(["--" + key.replace("_", "-"), str(value)])
        return args

    def result(self, output):
        path = output / "result.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError("Missing rig worker result")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or any(data.get(k) != v for k, v in self.options.items()):
            raise ValueError("Rig result does not match the request")
        self.validate(data, output)
        path.unlink()
        return data


class CalibrateRig(_OfflineCommand):
    collection = CALIBRATIONS

    def __init__(self, repository, options):
        settings = dict(options)
        # The current USB index is a launch option, never a persistent camera identity.
        self.master_index = settings.pop("master_index", None)
        super().__init__(repository, settings)
        self.total = self.capture["count"]
        check_board_sequence(self.capture, options["square_mm"])

    def command(self, output, preview, environment):
        args = super().command(output, preview, environment)
        if self.master_index is not None:
            args.extend(["--master-index", str(self.master_index)])
        return args

    def validate(self, data, output):
        if cameras(data) != cameras(self.capture):
            raise ValueError("Extrinsics do not belong to the selected cameras")


class CheckOverlap(_OfflineCommand):
    collection = OVERLAPS
    total = 1

    def __init__(self, repository, options):
        super().__init__(repository, options)
        calibration = repository.read(CALIBRATIONS, options["calibration_id"])
        check_overlap_inputs(self.capture, calibration, options["pair_index"])

    def validate(self, data, output):
        path = output / "cloud.json"
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing overlap point cloud")


RIG_CAMERA_COMMANDS = {"rig_preview": PreviewRig, "rig_capture": CapturePairs,
                       "rig_recording": RecordRig, "rig_photo": PhotographRig}
RIG_COMMANDS = {**RIG_CAMERA_COMMANDS,
                "rig_calibration": CalibrateRig, "rig_overlap": CheckOverlap}


class RigJob:
    """Stage an entire run privately, then publish it once under the manager's cancellation lock."""

    def __init__(self, library, key, kind, options):
        self.repository = library.rigs
        self.operation: RigCommand = RIG_COMMANDS[kind](self.repository, options)
        self.output = self.repository.destination(self.operation.collection, key, options)
        self.key = key
        self.staging = None

    def command(self, directory, preview, environment):
        self.staging = Path(mkdtemp(dir=directory, prefix=self.key + ".rig-"))
        return self.operation.command(self.staging / "result", preview, environment)

    def capture(self, preview, name, count, delay):
        if not isinstance(self.operation, PreviewRig):
            raise RuntimeError("Only a live preview can start a sequence")
        self.operation.capture(preview, name, count, delay)

    def finish(self, info, event, lock, code, worker_error):
        with lock:
            if info["kind"] == "rig_preview":
                if event.is_set():
                    raise InterruptedError()
                if code:
                    raise RuntimeError(worker_error or "Dual-camera preview failed")
                info["status"] = "completed"
                return
        operation = self.operation
        staged = self.staging / "result"
        # SIGINT can arrive before the worker installs its graceful stop handler.
        if event.is_set() and code in (-signal.SIGINT, 130) and not staged.exists():
            raise InterruptedError()
        data = operation.result(staged) if operation.can_publish(code, event.is_set()) else None
        if data and operation.collection in (RECORDINGS, PHOTOS):
            # Resolve against actual device identities, never a browser guess or a later calibration.
            calibration = self.repository.latest_calibration(data, as_of=info["created"])
            data["calibration_id"] = calibration["id"] if calibration else None
        with lock:
            if data and operation.can_publish(code, event.is_set()):
                self.repository.publish(operation.collection, self.key, info["created"], staged, data)
                info.update(output_id=self.key, captures_read=data.get("count", operation.total))
                if operation.collection in (RECORDINGS, PHOTOS):
                    info["calibration_id"] = data["calibration_id"]
            operation.check_completion(code, event.is_set(), data, worker_error)
            info["status"] = "completed"

    def cleanup(self, preview, *, failed=False):
        for suffix in (".b.jpg", ".live.json", ".capture.json"):
            for extension in ("", ".tmp"):
                preview.with_suffix(suffix + extension).unlink(missing_ok=True)
        if not self.staging:
            return None
        # A late SDK/validation failure must not erase an otherwise recoverable session.
        if failed and isinstance(self.operation, RecordRig):
            try:
                if self.operation.has_recorded_data(self.staging / "result"):
                    recovery = self.staging.with_name(self.key + ".failed-recording")
                    self.staging.rename(recovery)
                    return recovery / "result"
            except OSError:
                return self.staging / "result"
        shutil.rmtree(self.staging, ignore_errors=True)
        return None
