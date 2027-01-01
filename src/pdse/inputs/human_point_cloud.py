"""Recover one tracked person's organized depth clouds without running inference again."""

from contextlib import closing
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional
import zlib

from pdse.inputs.recordings import RGBDRecording
from pdse.inputs.rig import iter_pairs, rig_input
from pdse.types.skeleton import SkeletonFitError, SkeletonObservation, valid_rig_observation
from pdse.utils.adapters.k4a.geometry import DepthProjector
from pdse.utils.storage.mask_resources import mask_group
from pdse.utils.storage.photos import read_photo

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True)
class CloudView:
    """A-frame millimetres in the source camera's pixel order. Invalid pixels are zero."""

    xyz_mm: "ndarray"
    origin_mm: "ndarray"
    frame_id: int
    body_id: int
    timestamp_usec: int


def _media_name(value, folder):
    # A container path is provenance only. Never follow it outside the local library.
    path = Path(value)
    if (not path.name or path.name.startswith(".") or ".." in path.parts or "\\" in value
            or path.parent.name not in ("", folder)):
        raise ValueError("Invalid source reference for " + folder)
    return path.name


def _resources(keypoints, root, data):
    directory = Path(root).absolute() if root is not None else keypoints.parent.parent
    allowed = (directory, directory / "json") if root is not None else (directory / "json",)
    if (keypoints.parent not in allowed or keypoints.suffix.lower() != ".json"
            or keypoints.resolve(strict=True) != keypoints or not keypoints.is_file()):
        raise ValueError("Expected a regular keypoints file in the selected library")
    photo = (data["rig"]["media_kind"] == "photo" if data.get("camera_mode") == "dual"
             else data["input_type"] == "rgbd_photo")
    folder = "photos" if photo else "videos"
    source = directory / folder / _media_name(data["source_file"], folder)
    masks = directory / "masks"
    if source.is_symlink() or source.parent.is_symlink() or masks.is_symlink():
        raise ValueError("Media and mask paths cannot be symlinks")
    return source, masks


def _targets(record, body_id):
    """Never use a coincident tracking ID from the other camera as an association."""
    association = record["association"]
    reports = association["bodies"]
    matches = [report for report in reports if report["body_id_a"] == body_id]
    if len(matches) != 1:
        raise ValueError("Expected one association record for the selected camera A body")
    selected = matches[0]
    targets = {"a": body_id}
    other = selected["body_id_b"]
    if selected["status"] == "matched":
        if (type(other) is not int or other in association.get("b_unmatched_ids", ())
                or sum(r["body_id_b"] == other for r in reports) != 1):
            raise ValueError("Invalid or duplicate camera B association")
        targets["b"] = other
    elif selected["status"] not in ("ambiguous", "unmatched") or other is not None:
        raise ValueError("Inconsistent dual-camera body association")
    return targets


def _captures(source, data, record, observation):
    if data.get("camera_mode") != "dual":
        if observation.input_type == "rgbd_photo":
            frame, lens = read_photo(source)
        else:
            if source.suffix.lower() != ".mkv":
                raise ValueError("Expected a single-camera MKV recording")
            with RGBDRecording(source) as track:
                frame, lens = track.read_at(observation.frame_id), track.calibration
        return {"a": (frame, lens, record)}, None

    rig, index = data["rig"], observation.pair_index
    session, calibration = rig_input(source)
    photo = source.parent.name == "photos"
    expected_type = "rgbd_photo" if photo and session["count"] == 1 else "rgbd_recording"
    if (not valid_rig_observation(rig, index) or rig["session_id"] != session["id"]
            or rig["calibration_id"] != calibration["id"] or data["rig_calibration"] != calibration
            or expected_type != observation.input_type):
        raise ValueError("Keypoints do not match the recorded session and its linked calibration")
    with closing(iter_pairs(source, session, pair_index=index)) as pairs:
        pair = next(pairs, None)
    if pair is None or pair.index != index or pair.skew_us != record["skew_us"]:
        raise ValueError("Synchronized pair does not match the selected keypoint frame")
    captures = {}
    for side, frame, lens, timestamp in zip("ab", pair.frames, pair.lenses, pair.capture_times):
        view = record["views"][side]
        if (view["capture_timestamp_usec"] != timestamp
                or (view["frame_id"], view["timestamp_usec"]) != (frame.frame_id, frame.timestamp_usec)
                or (side == "b" and data["calibration_b"]["id"] != lens.identifier)):
            raise ValueError("Camera {} view does not match the recorded pair".format(side))
        captures[side] = frame, lens, view
    return captures, calibration


def _mask_entries(directory, keypoints, source, data, targets, offset):
    """Match the exact inference run. Mask filenames have independent random suffixes."""
    found = {}
    for path in directory.iterdir():
        if path.name.startswith(".") or path.is_symlink() or not path.is_dir():
            continue
        try:
            index, _ = mask_group(path)
            if (_media_name(index["keypoints_file"], keypoints.parent.name) != keypoints.name
                    or _media_name(index["source_file"], source.parent.name) != source.name):
                continue
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
        side = index.get("camera", "a")
        if side not in targets:
            continue
        if (index.get("camera_mode") != data.get("camera_mode") or index.get("rig") != data.get("rig")
                or (data.get("camera_mode") == "dual" and "camera" not in index)
                or index["input_type"] != data["input_type"] or len(index["frames"]) != len(data["frames"])
                or side in found):
            raise ValueError("Inconsistent or ambiguous masks for camera " + side)
        found[side] = path, index["camera_calibration_id"], index["frames"][offset]
    if found.keys() != targets.keys():
        raise ValueError("Missing matching body masks for this inference run")
    return found


def _target_mask(mask, frame, lens, view, body_id):
    import numpy as np

    path, calibration_id, entry = mask
    if (calibration_id != lens.identifier or entry["mask_status"] != "available"
            or (entry["frame_id"], entry["timestamp_usec"]) != (frame.frame_id, frame.timestamp_usec)
            or entry["body_ids"] != [body["body_id"] for body in view["bodies"]]
            or body_id not in entry["body_ids"]):
        raise ValueError("Mask does not match the selected camera, frame and tracked people")
    info, depth = entry["mask"], frame.depth
    if (depth is None or depth.timestamp_usec != frame.timestamp_usec
            or (info["width"], info["height"]) != (depth.width, depth.height)):
        raise ValueError("Mask dimensions or timestamp do not match the depth image")
    # mask_group already checked paths and size bounds. Decode only the requested frame.
    size = info["decoded_size_bytes"]
    decoder = zlib.decompressobj()
    raw = decoder.decompress((path / info["file"]).read_bytes(), size + 1)
    if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or len(raw) != size
            or hashlib.sha256(raw).hexdigest() != info["sha256"]):
        raise ValueError("Invalid mask size or checksum")
    labels = np.frombuffer(raw, dtype=np.uint8).reshape(depth.height, info["stride_bytes"])[:, :depth.width]
    if np.any((labels != 255) & (labels >= len(entry["body_ids"]))):
        raise ValueError("Unknown body index in mask")
    return labels == entry["body_ids"].index(body_id)


def _project(frame, lens, target, body_id, extrinsics):
    import numpy as np

    with DepthProjector(lens) as projector:
        image = projector.project(frame.depth)
    xyz = np.ndarray((image.height, image.width, 3), dtype="<i2", buffer=image.data,
                     strides=(image.stride_bytes, 6, 2))
    valid = target & (xyz[:, :, 2] > 0)
    if not valid.any():
        raise ValueError("No valid depth pixels for the selected person")
    cloud = np.zeros(xyz.shape, dtype=np.float32)
    origin = np.zeros(3, dtype=np.float32)
    points = xyz[valid].astype(np.float32)
    if extrinsics is not None:
        origin[:] = extrinsics["translation_mm"]
        points = points @ np.asarray(extrinsics["rotation"], dtype=np.float32).T + origin
    cloud[valid] = points
    return CloudView(cloud, origin, frame.frame_id, body_id, frame.timestamp_usec)


def load_human_clouds(keypoints_path: Path, data: dict, observation: SkeletonObservation, *,
                      root: Optional[Path] = None) -> Dict[str, CloudView]:
    """Read the original RGBD frame and its associated masks under the resource root."""
    try:
        keypoints_path = Path(keypoints_path).absolute()
        source, directory = _resources(keypoints_path, root, data)
        indices = [i for i, frame in enumerate(data["frames"]) if frame["frame_id"] == observation.frame_id]
        if len(indices) != 1:
            raise ValueError("Expected one keypoint frame for the selected observation")
        offset = indices[0]
        record = data["frames"][offset]
        if (observation.source_file != data["source_file"] or observation.input_type != data["input_type"]
                or observation.timestamp_usec != record["timestamp_usec"]
                or observation.pair_index != record.get("pair_index")
                or observation.body_id not in [body["body_id"] for body in record["bodies"]]):
            raise ValueError("Selected observation does not match the keypoints")
        targets = (_targets(record, observation.body_id) if data.get("camera_mode") == "dual"
                   else {"a": observation.body_id})
        masks = _mask_entries(directory, keypoints_path, source, data, targets, offset)
        captures, calibration = _captures(source, data, record, observation)
        master, lens, _ = captures["a"]
        if (master is None or (master.frame_id, master.timestamp_usec) != (observation.frame_id, observation.timestamp_usec)
                or lens.identifier != data["calibration"]["id"]):
            raise ValueError("Source frame or camera calibration does not match the selected observation")
        clouds = {}
        for side, body_id in targets.items():
            frame, lens, view = captures[side]
            target = _target_mask(masks[side], frame, lens, view, body_id)
            clouds[side] = _project(frame, lens, target, body_id, calibration if side == "b" else None)
        return clouds
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, ImportError, OverflowError,
            zlib.error) as error:
        raise SkeletonFitError("invalid_point_cloud", "Cannot load human point cloud: {}".format(error)) from error
