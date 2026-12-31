"""Atomic per-run manifests and artifacts, separate from inference resources."""

import json
import os
from pathlib import Path
import re
import tempfile
import time

from pdse.types.analysis import ARTIFACTS, SCHEMA, STAGES
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE, create_output_directory


def atomic_json(path, data, replace=False):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + "-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(OUTPUT_FILE_MODE)
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_manifest(directory):
    directory = Path(directory)
    path = directory / "manifest.json"
    if (directory.is_symlink() or not directory.is_dir() or path.is_symlink()
            or not path.is_file() or path.stat().st_size > 2 * 1024 ** 2):
        raise ValueError("Invalid analysis manifest path")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA
            or re.fullmatch(r"[0-9a-f]{32}", str(data.get("id", ""))) is None
            or data.get("status") not in ("running", "completed", "failed", "cancelled")
            or set(data.get("stages", {})) != set(STAGES)):
        raise ValueError("Invalid photo analysis manifest")
    return data


def create_run(directory, request):
    directory = Path(directory)
    create_output_directory(directory)
    created = time.time()
    manifest = {"schema_version": SCHEMA, "id": request["id"], "input_type": "rgbd_photo",
                "status": "running", "stage": None, "revision": 0, "created": created, "updated": created,
                "inputs": request["inputs"], "fingerprints": request["fingerprints"],
                "frame_id": request["frame_id"], "timestamp_usec": request["timestamp_usec"],
                "body_id": request["body_id"], "camera_calibration_id": request["camera_calibration_id"],
                "floor_calibration": request["floor_calibration"], "parameters": request["parameters"],
                "coordinate_system": "floor_aligned_camera_origin", "position_unit": "mm",
                "y_direction": "-n", "warnings": request.get("warnings", []), "error": None,
                "stages": {stage: {"status": "pending", "artifacts": []} for stage in STAGES}}
    try:
        atomic_json(directory / "request.json", request)
        atomic_json(directory / "manifest.json", manifest)
    except BaseException:
        for name in ("request.json", "manifest.json"):
            (directory / name).unlink(missing_ok=True)
        directory.rmdir()
        raise
    return manifest


class AnalysisRun:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = read_manifest(directory)

    def publish(self):
        self.manifest["revision"] += 1
        self.manifest["updated"] = time.time()
        atomic_json(self.directory / "manifest.json", self.manifest, replace=True)

    def start(self, stage):
        self.manifest["stage"] = stage
        self.manifest["stages"][stage] = {"status": "running", "artifacts": []}
        self.publish()

    def artifact(self, name, data):
        if name not in ARTIFACTS:
            raise ValueError("Unknown analysis artifact")
        atomic_json(self.directory / name, data)

    def complete(self, stage, artifacts, **details):
        self.manifest["stages"][stage] = {"status": "completed", "artifacts": artifacts, **details}
        self.publish()

    def finish(self, status, error=None):
        stage = self.manifest.get("stage")
        if stage and self.manifest["stages"][stage]["status"] == "running":
            self.manifest["stages"][stage]["status"] = status
        self.manifest.update(status=status, error=error)
        self.publish()


def artifact_path(directory, name):
    manifest = read_manifest(directory)
    if name != "manifest.json":
        if name not in ARTIFACTS:
            raise ValueError("Unknown analysis artifact")
        if not any(name in stage.get("artifacts", []) and (stage["status"] == "completed"
                   or (stage_id == "reference" and stage["status"] == "failed" and name == "reference-line.json"))
                   for stage_id, stage in manifest["stages"].items()):
            raise FileNotFoundError("Analysis artifact is not available")
    path = Path(directory) / name
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Analysis artifact does not exist")
    return path
