"""Repository for immutable synchronized media, board sequences, extrinsics and overlap reports."""

import json
import math
from pathlib import Path
import re
from typing import Optional

from pdse.utils.geometry.rig_calibration import MIN_PAIRS
from pdse.utils.geometry.rig_level import validate_level
from pdse.utils.storage.permissions import OUTPUT_DIR_MODE, OUTPUT_FILE_MODE, create_output_directory
from pdse.utils.storage.photos import read_photo
from pdse.utils.storage.rig_pairs import check_pair


CAPTURES = "captures"
PHOTOS = "photos"
RECORDINGS = "recordings"
CALIBRATIONS = "calibrations"
OVERLAPS = "overlaps"
MEDIA_FOLDERS = {RECORDINGS: "videos", PHOTOS: "photos"}
_SCHEMAS = {CAPTURES: "pdse.rig-capture.v1", CALIBRATIONS: "pdse.rig-calibration.v1",
            PHOTOS: "pdse.rig-photo.v1", RECORDINGS: "pdse.rig-recording.v1",
            OVERLAPS: "pdse.rig-overlap.v1"}
_CAMERA_FIELDS = ("serial_a", "serial_b", "calibration_a", "calibration_b")


def _id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def _rotation(value):
    """Reject scaled or reflected transforms before they can mask an older valid calibration."""
    if not isinstance(value, list) or len(value) != 3 or not all(map(_vector, value)):
        return False
    columns = list(zip(*value))
    for i, left in enumerate(columns):
        for j, right in enumerate(columns):
            dot = sum(x * y for x, y in zip(left, right))
            if not math.isclose(dot, float(i == j), abs_tol=1e-6):
                return False
    (a, b, c), (d, e, f), (g, h, i) = value
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) > 0


def _load(path, limit=1024 * 1024):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Expected a regular, bounded rig artifact: {}".format(path.name))
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Invalid rig artifact")
    return value


def save_json(path, data):
    """Write once inside private staging. The whole directory is published together."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    path.chmod(OUTPUT_FILE_MODE)


def cameras(record):
    return {key: record[key] for key in _CAMERA_FIELDS}


def _validate_media(collection, item):
    settings = item["settings"]
    if (not isinstance(settings, dict) or not isinstance(item["name"], str) or not item["name"].strip()
            or item["name"] != settings["name"] or type(item["count"]) is not int or item["count"] < 1
            or type(item["complete"]) is not bool
            or type(item["max_skew_us"]) is not int or not 0 <= item["max_skew_us"] <= settings["tolerance_us"]
            or item["serial_a"] != settings["master_serial"] or item["serial_b"] != settings["subordinate_serial"]
            or (item["calibration_id"] is not None and not _id(item["calibration_id"]))):
        raise ValueError("Invalid dual-camera media manifest")
    if collection == PHOTOS:
        if (type(settings["count"]) is not int or not item["count"] <= settings["count"] <= 1000
                or item["complete"] != (item["count"] == settings["count"])):
            raise ValueError("Invalid paired photo count")
    elif (not item["complete"] or type(settings["duration"]) is not int or not 1 <= settings["duration"] <= 3600
          or not re.fullmatch("[0-9a-f]{64}", item["index_sha256"])):
        raise ValueError("Invalid dual-camera video")


def _validate(collection, key, item):
    try:
        if (not _id(key) or item["schema_version"] != _SCHEMAS[collection] or item["id"] != key
                or not _number(item["created"])):
            raise ValueError("Rig manifest does not match its directory")
        if collection != OVERLAPS:
            if (any(not isinstance(v, str) or not v for v in cameras(item).values())
                    or item["serial_a"] == item["serial_b"]):
                raise ValueError("Invalid camera identities")
        if collection == CAPTURES:
            # Older v1 sequences recorded the preview transform. Ignore it without rewriting the files.
            item.pop("calibration_id", None)
            if (type(item["count"]) is not int or not 1 <= item["count"] <= 1000
                    or not isinstance(item["name"], str) or not _number(item["max_skew_us"])
                    or not isinstance(item["settings"], dict)):
                raise ValueError("Invalid rig capture")
        elif collection in (PHOTOS, RECORDINGS):
            _validate_media(collection, item)
        elif not _id(item["capture_id"]):
            raise ValueError("Invalid source capture")
        elif collection == CALIBRATIONS:
            if (item["transform"] != "depth_b_to_depth_a" or item["position_unit"] != "mm"
                    or not _vector(item["translation_mm"]) or not _rotation(item["rotation"])
                    or not all(_number(item[k]) and item[k] > 0 for k in ("square_mm", "baseline_mm"))
                    or not _number(item["rms_px"]) or item["rms_px"] < 0
                    or not isinstance(item["used_indices"], list) or len(item["used_indices"]) < MIN_PAIRS
                    or any(type(i) is not int or i < 1 for i in item["used_indices"])
                    or not isinstance(item["rejected"], list)
                    or any(type(r["index"]) is not int or not isinstance(r["reason"], str)
                           for r in item["rejected"])):
                raise ValueError("Invalid rig extrinsics")
            if "level" in item:
                try:
                    item["level"] = validate_level(item["level"], item)
                except ValueError:
                    # The transform remains usable without a valid master-camera reference.
                    del item["level"]
        elif (not _id(item["calibration_id"]) or type(item["pair_index"]) is not int
              or item["pair_index"] < 1 or not 0 <= item["inlier_ratio"] <= 1
              or not all(_number(item[k]) and item[k] >= 0 for k in ("median_mm", "p95_mm", "threshold_mm"))):
            raise ValueError("Invalid overlap metrics")
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Incomplete rig manifest") from error
    return item


def read_extrinsics(path):
    """Use the same manifest checks for an explicit worker input and the rig history."""
    item = _load(path)
    return _validate(CALIBRATIONS, item.get("id"), item)


def media_collection(path):
    """Recognize a session directory, including the previous rigs/<collection> layout."""
    if not _id(path.name):
        return None
    if path.parent.name == "videos" or (path.parent.name == RECORDINGS and path.parent.parent.name == "rigs"):
        return RECORDINGS
    if path.parent.name == PHOTOS:
        # An ordinary photo may have been given a 32-digit name outside PDSE.
        if (path / "metadata.json").is_file() and not (path / "manifest.json").exists():
            return None
        return PHOTOS
    return None


def read_media_manifest(path):
    collection = media_collection(path)
    if not collection or path.is_symlink() or path.parent.is_symlink() or not path.is_dir():
        raise ValueError("Invalid dual-camera session path")
    return _validate(collection, path.name, _load(path / "manifest.json"))


class RigRepository:
    def __init__(self, root):
        self.root = Path(root)

    def _folder(self, collection):
        path = (self.root.parent / MEDIA_FOLDERS[collection] if collection in MEDIA_FOLDERS
                else self.root / collection)
        if collection not in _SCHEMAS or self.root.is_symlink() or path.is_symlink():
            raise ValueError("Invalid rig collection")
        return path

    def legacy_media(self, collection):
        if collection not in MEDIA_FOLDERS:
            return
        folder = self.root / collection
        if not self.root.is_symlink() and not folder.is_symlink():
            for path in folder.glob("*"):
                if not path.is_symlink() and path.is_dir() and media_collection(path) == collection:
                    yield path

    def path(self, collection, key):
        if not _id(key):
            raise ValueError("Invalid rig identifier")
        path = self._folder(collection) / key
        if path.is_symlink():
            raise ValueError("A rig record cannot be a symlink")
        if collection in MEDIA_FOLDERS and not path.exists():
            legacy = self.root / collection / key
            if not legacy.parent.is_symlink() and not legacy.is_symlink() and legacy.is_dir():
                return legacy
        return path

    def read(self, collection, key):
        path = self.path(collection, key)
        if not path.is_dir():
            raise FileNotFoundError("Rig record does not exist")
        item = (read_media_manifest(path) if collection in MEDIA_FOLDERS else
                _validate(collection, key, _load(path / "manifest.json")))
        if collection == RECORDINGS:
            for name in ("a.mkv", "b.mkv", "pairs.jsonl"):
                file = path / name
                if file.is_symlink() or not file.is_file() or not file.stat().st_size:
                    raise ValueError("Missing dual-camera recording data")
        return item

    def _records(self, collection):
        items = []
        keys = {path.name for path in self._folder(collection).glob("*") if _id(path.name)}
        keys.update(path.name for path in self.legacy_media(collection))
        for key in keys:
            try:
                items.append(self.read(collection, key))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda item: (-item["created"], item["id"]))

    def list(self):
        return {collection: self._records(collection) for collection in _SCHEMAS}

    def latest_calibration(self, identity: dict, *, as_of: Optional[float] = None) -> Optional[dict]:
        """Match the ordered devices and their factory calibrations, including stream modes."""
        expected = cameras(identity)
        return next((item for item in self._records(CALIBRATIONS)
                     if (as_of is None or item["created"] <= as_of) and cameras(item) == expected), None)

    def pair(self, capture, index):
        if type(index) is not int or not 1 <= index <= capture["count"]:
            raise ValueError("Pair index outside the selected sequence")
        collection = PHOTOS if capture["schema_version"] == _SCHEMAS[PHOTOS] else CAPTURES
        path = self.path(collection, capture["id"]) / "{:04d}".format(index)
        identity, _ = check_pair(path, index, capture["settings"])
        if identity != cameras(capture):
            raise ValueError("Camera order or factory calibration changed")
        return tuple(read_photo(path / side) for side in "ab")

    def overlap(self, key):
        report = self.read(OVERLAPS, key)
        cloud = _load(self.path(OVERLAPS, key) / "cloud.json", 16 * 1024 ** 2)
        for name in ("points_a", "points_b"):
            points = cloud.get(name)
            if not isinstance(points, list) or not 1 <= len(points) <= 50000 or not all(map(_vector, points)):
                raise ValueError("Invalid overlap preview")
        return {**report, "points_a": cloud["points_a"], "points_b": cloud["points_b"]}

    def publish(self, collection, key, created, staged, result):
        destination = self.path(collection, key)
        create_output_directory(destination.parent, exist_ok=True)
        if destination.exists() or staged.is_symlink():
            raise FileExistsError(destination)
        item = {**result, "schema_version": _SCHEMAS[collection], "id": key, "created": created}
        save_json(staged / "manifest.json", _validate(collection, key, item))
        staged.chmod(OUTPUT_DIR_MODE)
        staged.rename(destination)
