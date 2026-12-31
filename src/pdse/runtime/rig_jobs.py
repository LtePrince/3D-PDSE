"""Commands for the shared JobManager. Each owns its worker arguments and publication checks."""

from abc import ABC, abstractmethod
from dataclasses import fields
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
from typing import Optional, Protocol

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.pipeline.rig import check_board_sequence, check_overlap_inputs
from pdse.runtime.workers import orbbec_command
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rig_pairs import describe_capture
from pdse.utils.storage.rigs import CALIBRATIONS, CAPTURES, OVERLAPS, RigRepository, cameras


class RigCommand(Protocol):
    collection: str
    total: Optional[int]

    def command(self, output, preview, environment) -> list:
        ...

    def result(self, output):
        ...


class CapturePairs:
    collection = CAPTURES
    live = False

    def __init__(self, repository, options):
        self.options = dict(options)
        self.preview_args = ["--rig-root", str(repository.root)]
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
        # A killed worker can leave only its last, uncommitted pair in this directory.
        shutil.rmtree(output / ".pair", ignore_errors=True)
        data = describe_capture(output, self.options)
        if data:
            self.rig.check_serials(data["serial_a"], data["serial_b"])
        return data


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


class _OfflineCommand(ABC):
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


RIG_COMMANDS = {"rig_preview": PreviewRig, "rig_capture": CapturePairs,
                "rig_calibration": CalibrateRig, "rig_overlap": CheckOverlap}


class RigJob:
    """Stage an entire run privately, then publish it once under the manager's cancellation lock."""

    def __init__(self, library, key, kind, options):
        self.repository = RigRepository(library.folder("rigs"))
        self.operation: RigCommand = RIG_COMMANDS[kind](self.repository, options)
        self.output = self.repository.path(self.operation.collection, key)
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
        capture = self.operation.collection == CAPTURES
        staged = self.staging / "result"
        data = self.operation.result(staged) if capture or (not code and not event.is_set()) else None
        with lock:
            if data and (capture or not event.is_set()):
                self.repository.publish(self.operation.collection, self.key, info["created"], staged, data)
                info.update(output_id=self.key, captures_read=data.get("count", self.operation.total))
            if event.is_set():
                raise InterruptedError()
            if code or not data or info["captures_read"] != self.operation.total:
                raise RuntimeError(worker_error or "Rig worker did not produce all requested results")
            info["status"] = "completed"

    def cleanup(self, preview):
        if self.staging:
            shutil.rmtree(self.staging, ignore_errors=True)
        for suffix in (".b.jpg", ".live.json", ".capture.json"):
            for extension in ("", ".tmp"):
                preview.with_suffix(suffix + extension).unlink(missing_ok=True)
