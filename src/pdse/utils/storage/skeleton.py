"""Read a keypoint snapshot and publish a separate, complete skeleton result."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Optional, Tuple

from pdse import __version__
from pdse.types.config import SKEL_FIT_STRATEGIES, SKEL_GENDERS, SKEL_VERSIONS
from pdse.types.skeleton import (LEGACY_SCHEMA, SCHEMA, SkeletonFit, SkeletonFitError, TriangleMesh,
                                 is_depth_camera, is_keypoint_source, is_vector, shape_coefficient_limit,
                                 valid_joint_quality, valid_rig_observation)
from pdse.utils.processing.k4abt_skel import MAPPING_VERSION
from pdse.utils.storage.analyses import atomic_json
from pdse.utils.storage.library import MAX_JSON_BYTES
from pdse.utils.storage.permissions import OUTPUT_DIR_MODE, OUTPUT_FILE_MODE, create_output_directory


MESHES = {"skeleton": "skeleton.obj", "skin": "skin.obj"}
ARTIFACTS = ("result.json", *MESHES.values())


def skeleton_name(source_file: str, job_id: str) -> str:
    """Use the original capture name even when the recording or photo is offline."""
    name = Path(source_file.replace("\\", "/")).name
    if name.lower().endswith(".mkv"):
        name = name[:-4]
    name = re.sub(r"[^\w .-]", "_", name).strip(" .")
    suffix = "-skeleton-" + job_id[:8]
    # Keep the short ID intact even when exporting a long UTF-8 name as JSON.
    limit = 255 - len(suffix + ".json")
    stem = name.encode("utf-8")[:limit].decode("utf-8", "ignore").rstrip(" .")
    return (stem or "capture") + suffix


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite number")
    return value


def keypoint_snapshot(path: Path, expected_sha256: Optional[str] = None) -> Tuple[bytes, str]:
    """Check a viewer selection against the exact bytes to be parsed. CLI files have no viewer limit."""
    path = Path(path)
    if expected_sha256 is not None and (
            path.suffix.lower() != ".json" or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES):
        raise SkeletonFitError("invalid_input", "Select a keypoint JSON up to 50 MB")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise SkeletonFitError("input_changed", "Keypoints changed. Reload the result and select the frame again.")
    return raw, digest


def read_keypoints(path: Path, expected_sha256: Optional[str] = None) -> Tuple[dict, str]:
    raw, digest = keypoint_snapshot(path, expected_sha256)
    try:
        data = json.loads(raw, parse_constant=_finite_number, parse_float=_finite_number)
    except (ValueError, RecursionError) as error:
        raise SkeletonFitError("invalid_input", "Cannot decode the keypoint JSON") from error
    if not isinstance(data, dict):
        raise SkeletonFitError("invalid_input", "Expected a keypoint result object")
    return data, digest


def write_obj(path: Path, mesh: TriangleMesh) -> None:
    if not mesh.vertices_mm or not mesh.faces:
        raise SkeletonFitError("invalid_mesh", "An exported mesh must contain vertices and faces")
    stream = path.open("x", encoding="ascii")
    try:
        with stream:
            stream.write("# PDSE depth_camera mm, X right, Y down, Z forward\n")
            for point in mesh.vertices_mm:
                if not is_vector(point):
                    raise SkeletonFitError("invalid_mesh", "Invalid mesh vertex")
                stream.write("v {:.9g} {:.9g} {:.9g}\n".format(*point))
            for face in mesh.faces:
                if len(face) != 3 or any(type(i) is not int or not 0 <= i < len(mesh.vertices_mm) for i in face):
                    raise SkeletonFitError("invalid_mesh", "Invalid triangle vertex index")
                stream.write("f {} {} {}\n".format(*(i + 1 for i in face)))
            stream.flush()
            os.fsync(stream.fileno())
        path.chmod(OUTPUT_FILE_MODE)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value, minimum=-math.inf):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def _valid_progress(record):
    return (type(record["iterations"]) is int and record["iterations"] >= 0
            and _number(record["initial_loss"], 0) and _number(record["final_loss"], 0))


def _validate_shape(shape, betas, mapping_version):
    source, reason, segments = shape["source"], shape["reason"], shape["segments"]
    if (not _valid_progress(shape) or shape["final_loss"] > shape["initial_loss"]
            or not isinstance(segments, list) or source not in ("estimated", "template")
            or (source == "estimated" and (reason is not None or not segments))
            or (source == "template" and (not _text(reason) or any(betas)))):
        raise SkeletonFitError("invalid_result", "Invalid SKEL shape estimate")
    for row in segments:
        if (not _text(row["name"]) or any(not _number(row[key]) or row[key] <= 0
                for key in ("observed_mm", "template_mm", "estimated_mm", "weight"))
                or ("sigma_mm" in row and (not _number(row["sigma_mm"]) or row["sigma_mm"] <= 0))):
            raise SkeletonFitError("invalid_result", "Invalid SKEL shape segment")
    limit = shape_coefficient_limit(row["name"] for row in segments) if mapping_version == MAPPING_VERSION else 2
    if any(abs(b) > limit for b in betas):
        raise SkeletonFitError("invalid_result", "Out-of-range SKEL shape coefficients")


def _validate_geometry(parameters, skeleton, schema):
    betas = parameters["betas"]
    if (parameters["betas_fixed"] is not True or parameters["parameter_frame"] != "skel_solver"
            or not is_vector(betas, 10)
            or (schema == LEGACY_SCHEMA and any(betas))
            or not is_vector(parameters["poses_rad"], 46) or not is_vector(parameters["trans_m"])):
        raise SkeletonFitError("invalid_result", "Invalid SKEL parameters")
    names, parents = skeleton["joint_names"], skeleton["parents"]
    positions, rotations = skeleton["joint_positions_mm"], skeleton["joint_orientations"]
    if (any(not isinstance(v, (tuple, list)) or len(v) != 24 for v in (names, parents, positions, rotations))
            or not all(map(_text, names)) or len(set(names)) != 24 or parents[0] != -1
            or any(type(p) is not int or not 0 <= p < i for i, p in enumerate(parents[1:], 1))
            or not all(map(is_vector, positions))
            or any(len(m) != 3 or not all(map(is_vector, m)) for m in rotations)):
        raise SkeletonFitError("invalid_result", "Invalid SKEL joints or topology")


def _validate_quality(quality, mapping, optimization):
    count, rows = quality["constraint_count"], quality["joint_residuals"]
    if (type(count) is not int or count <= 0 or not isinstance(rows, list) or len(rows) != count
            or not _text(mapping["version"]) or not isinstance(mapping["excluded"], list)
            or not isinstance(mapping["active"], list) or len(mapping["active"]) != count
            or not _text(optimization["termination_reason"]) or not isinstance(optimization["warnings"], list)
            or not all(map(_text, optimization["warnings"]))):
        raise SkeletonFitError("invalid_result", "Incomplete SKEL diagnostics")
    for stage in ("before", "after"):
        for metric in ("mean_mm", "rmse_mm", "max_mm", "weighted_rmse_mm"):
            value = quality[stage][metric]
            if not _number(value, 0):
                raise SkeletonFitError("invalid_result", "Invalid SKEL metric: " + metric)


def _validate_surface(data):
    quality = data["quality"]
    if data.get("fit_strategy") != "local_point_cloud":
        if "surface" in quality:
            raise SkeletonFitError("invalid_result", "Unexpected surface diagnostics for a keypoint fit")
        return
    surface = quality["surface"]
    views, regions, count = surface["views"], surface["regions"], surface["correspondence_count"]
    cameras = ("a", "b") if data["input"].get("camera_mode") == "dual" else ("a",)
    if (data["schema_version"] != SCHEMA or type(surface["accepted"]) is not bool
            or not isinstance(views, list) or not views or any(side not in cameras for side in views)
            or len(set(views)) != len(views) or type(count) is not int or count <= 0
            or not _number(surface["keypoint_rmse_mm"], 0)
            or not isinstance(regions, list) or not regions
            or any(not _text(r["name"]) or type(r["count"]) is not int or r["count"] <= 0 for r in regions)
            or len({r["name"] for r in regions}) != len(regions) or sum(r["count"] for r in regions) != count
            or any(not _number(row[k], 0) for row in [surface, *regions]
                   for k in ("before_rmse_mm", "after_rmse_mm"))
            or surface["after_rmse_mm"] > surface["before_rmse_mm"]
            or (not surface["accepted"] and surface["after_rmse_mm"] != surface["before_rmse_mm"])):
        raise SkeletonFitError("invalid_result", "Invalid local surface diagnostics")


def _validate_pose(optimization):
    names, stages = optimization["pose_names"], optimization["stages"]
    active, frozen = optimization["active_pose_indices"], optimization["frozen_pose_indices"]
    reasons = optimization["frozen_reasons"]
    if (not isinstance(names, (tuple, list)) or len(names) != 46 or not all(map(_text, names))
            or len(set(names)) != 46 or not is_vector(optimization["initial_poses"], 46)
            or not isinstance(stages, list) or not stages
            or not isinstance(active, (tuple, list)) or not isinstance(frozen, (tuple, list))
            or any(type(i) is not int for i in (*active, *frozen))
            or sorted((*active, *frozen)) != list(range(46))
            or not isinstance(reasons, dict) or set(reasons) != set(map(str, frozen))
            or not all(map(_text, reasons.values()))):
        raise SkeletonFitError("invalid_result", "Invalid SKEL pose parameter selection")
    for stage in stages:
        if not _text(stage["name"]) or not _text(stage["termination_reason"]) or not _valid_progress(stage):
            raise SkeletonFitError("invalid_result", "Invalid SKEL optimization stage")


def _validate_alignment(quality, mapping):
    shoulders, angular = quality["shoulders"], quality["angular_residuals"]
    if (mapping["version"] not in ("k4abt32-skel24.v2", MAPPING_VERSION) or not isinstance(angular, list)
            or (mapping["version"] == MAPPING_VERSION and quality["constraint_count"] > 13)
            or not _number(shoulders["width_error_mm"]) or not _number(shoulders["midpoint_error_mm"], 0)):
        raise SkeletonFitError("invalid_result", "Invalid SKEL alignment diagnostics")
    for row in quality["joint_residuals"]:
        if "head_alignment" not in row:
            continue
        correction = row["head_alignment"]
        if (mapping["version"] != MAPPING_VERSION or row["source_name"] != "HEAD" or row["target_name"] != "head"
                or not is_vector(correction["target_mm"]) or not is_vector(correction["offset_mm"])
                or not _number(correction["raw_error_after_mm"], 0)
                or not isinstance(correction["landmarks"], (tuple, list)) or not correction["landmarks"]
                or not all(map(_text, correction["landmarks"]))):
            raise SkeletonFitError("invalid_result", "Invalid SKEL head alignment")
    for row in angular:
        if (not _text(row["name"]) or row["kind"] not in ("direction", "orientation", "landmark")
                or not _number(row["weight"]) or row["weight"] <= 0
                or any(not _number(row[k], 0) or row[k] > 180 for k in ("error_before_deg", "error_after_deg"))):
            raise SkeletonFitError("invalid_result", "Invalid SKEL angular residual")


def _validate_manifest(data):
    try:
        source, model, obs = data["input"], data["model"], data["observation"]
        schema = data["schema_version"]
        if data.get("fit_strategy", "keypoints") not in SKEL_FIT_STRATEGIES:
            raise SkeletonFitError("invalid_result", "Unknown SKEL fit strategy")
        if (schema not in (LEGACY_SCHEMA, SCHEMA) or data["status"] != "completed" or data["meshes"] != MESHES
                or not is_depth_camera(data["coordinates"]) or data["coordinates"]["floor_applied"] is not False):
            raise SkeletonFitError("invalid_result", "Invalid skeleton format or coordinates")
        if (not is_keypoint_source(source) or not _text(source["keypoints_file"])
                or not re.fullmatch("[0-9a-f]{64}", source["keypoints_sha256"])
                or any(type(source[k]) is not int or source[k] < 0 for k in ("frame_id", "body_id", "timestamp_usec"))
                or source["body_id"] >= 0xffffffff):
            raise SkeletonFitError("invalid_result", "Invalid keypoint source")
        if source.get("camera_mode") == "dual" and not valid_rig_observation(
                source.get("rig"), source.get("pair_index")):
            raise SkeletonFitError("invalid_result", "Invalid dual-camera skeleton source")
        if (not is_depth_camera(obs["coordinates"]) or not isinstance(obs["joint_names"], list)
                or len(obs["joint_names"]) != 32 or len(set(obs["joint_names"])) != 32
                or not all(map(_text, obs["joint_names"])) or not valid_joint_quality(
                    obs["joint_confidences"], obs["joint_validity"], 32)
                or len(obs["joint_positions"]) != 32 or not all(map(is_vector, obs["joint_positions"]))):
            raise SkeletonFitError("invalid_result", "Invalid saved joint observation")
        if (model["name"] != "SKEL" or model["device"] != "cuda"
                or model["gender"] not in SKEL_GENDERS or model["version"] not in SKEL_VERSIONS
                or not re.fullmatch("[0-9a-f]{64}", model["weights_sha256"])):
            raise SkeletonFitError("invalid_result", "Invalid SKEL model")
        _validate_geometry(data["parameters"], data["skeleton"], schema)
        _validate_quality(data["quality"], data["mapping"], data["optimization"])
        _validate_surface(data)
        if schema == SCHEMA:
            _validate_shape(data["shape"], data["parameters"]["betas"], data["mapping"]["version"])
            _validate_pose(data["optimization"])
            _validate_alignment(data["quality"], data["mapping"])
    except (KeyError, TypeError, OverflowError) as error:
        raise SkeletonFitError("invalid_result", "Incomplete skeleton result") from error


def write_skeleton_result(directory: Path, result: SkeletonFit, provenance: dict) -> dict:
    manifest = {
        **provenance,
        "schema_version": SCHEMA, "pdse_version": __version__, "status": "completed",
        "model": result.model, "shape": result.shape,
        "parameters": {"betas": result.betas, "betas_fixed": True, "poses_rad": result.poses,
                       "trans_m": result.trans_m, "parameter_frame": "skel_solver"},
        "skeleton": {"joint_names": result.joint_names, "parents": result.parents,
                     "joint_positions_mm": result.joint_positions_mm,
                     "joint_orientations": result.joint_orientations},
        "meshes": dict(MESHES),
        "quality": result.quality, "optimization": result.optimization,
    }
    directory = Path(directory)
    create_output_directory(directory.parent, parents=True, exist_ok=True)
    directory.mkdir(mode=0o700)
    written = []
    try:
        _validate_manifest(manifest)
        for name, mesh in (("skeleton", result.skeleton_mesh), ("skin", result.skin_mesh)):
            path = directory / manifest["meshes"][name]
            write_obj(path, mesh)
            written.append(path)
        # Only a published result.json makes the pair of OBJ files a complete result.
        atomic_json(directory / "result.json", manifest)
        written.append(directory / "result.json")
        directory.chmod(OUTPUT_DIR_MODE)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()
        raise
    return manifest


def read_skeleton_result(directory: Path) -> dict:
    """Validate a complete v1 or v2 group. Never open paths supplied by result.json."""
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("Expected a regular skeleton directory")
    for name in ARTIFACTS:
        info = (directory / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            raise ValueError("Expected a nonempty regular skeleton artifact: " + name)
        if name == "result.json" and info.st_size > 2 * 1024 ** 2:
            raise ValueError("Skeleton manifest exceeds 2 MB")
    try:
        data = json.loads((directory / "result.json").read_bytes(),
                          parse_constant=_finite_number, parse_float=_finite_number)
    except (RecursionError, ValueError) as error:
        raise ValueError("Cannot decode the skeleton result") from error
    _validate_manifest(data)
    return data


def _valid_id(name):
    return _text(name) and not name.startswith(".") and not any(char in name for char in ("/", "\\", "\x00"))


def read_skeleton_by_id(root: Path, run_id: str) -> dict:
    """Read a complete, published fit from the selected skeletons folder."""
    if not _valid_id(run_id) or root.is_symlink():
        raise ValueError("Invalid skeleton ID")
    return read_skeleton_result(root / run_id)


def skeleton_artifact(root: Path, run_id: str, artifact: str) -> Path:
    if artifact not in ARTIFACTS:
        raise ValueError("Invalid skeleton ID or artifact")
    read_skeleton_by_id(root, run_id)
    return root / run_id / artifact


def list_skeletons(root: Path, *, keypoints_sha256=None, frame_id=None, body_id=None) -> list:
    if root.is_symlink():
        raise ValueError("Skeleton directory must not be a symlink")
    items = []
    for run in root.iterdir():
        if not _valid_id(run.name):
            continue
        try:
            data = read_skeleton_result(run)
            modified = (run / "result.json").stat().st_mtime
        except (FileNotFoundError, PermissionError, ValueError):
            continue
        source = data["input"]
        if any(value is not None and value != source[key] for key, value in (
                ("keypoints_sha256", keypoints_sha256), ("frame_id", frame_id), ("body_id", body_id))):
            continue
        items.append({
            "id": run.name, "modified": modified, "fit_strategy": data.get("fit_strategy", "keypoints"),
            **{k: source[k] for k in ("source_file", "input_type", "keypoints_file", "keypoints_sha256",
                                      "frame_id", "timestamp_usec", "body_id")},
            "gender": data["model"]["gender"], "version": data["model"]["version"],
            "constraint_count": data["quality"]["constraint_count"],
            "weighted_rmse_mm": data["quality"]["after"]["weighted_rmse_mm"],
            "termination_reason": data["optimization"]["termination_reason"],
        })
    return sorted(items, key=lambda item: (-item["modified"], item["id"]))
