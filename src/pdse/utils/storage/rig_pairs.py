"""Store and verify immutable pairs of self-contained RGBD photos."""

import json
import shutil

from pdse.utils.processing.rig_timing import pair_skew
from pdse.utils.storage.permissions import OUTPUT_DIR_MODE, OUTPUT_FILE_MODE
from pdse.utils.storage.photos import photo_metadata, write_photo


def write_pair(output, index, cameras, frames, rig, skew, fps):
    """Only expose a numbered pair after both complete photo groups pass read-back."""
    staging = output / ".pair"
    staging.mkdir(mode=0o700)
    try:
        manifest = {"schema_version": "pdse.rig-pair.v1", "index": index, "fps": fps,
                    "offset_us": rig.offset_us, "tolerance_us": rig.tolerance_us,
                    "skew_us": skew, "exposure_us": rig.exposure_us}
        for key, (serial, calibration), frame, device in zip(
                "ab", cameras, frames, (rig.master_index, rig.subordinate_index)):
            write_photo(staging / key, frame, calibration)
            manifest[key] = {"serial_number": serial, "device_index": device,
                             "calibration_id": calibration.identifier,
                             "timestamp_usec": frame.depth.timestamp_usec}
        with (staging / "pair.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
        (staging / "pair.json").chmod(OUTPUT_FILE_MODE)
        staging.chmod(OUTPUT_DIR_MODE)
        staging.rename(output / "{:04d}".format(index))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def check_pair(path, index, settings):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Missing or invalid RGBD pair {}".format(index))
    manifest = path / "pair.json"
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16384:
        raise ValueError("Missing or invalid pair manifest")
    pair = json.loads(manifest.read_text(encoding="utf-8"))
    try:
        if (pair["schema_version"] != "pdse.rig-pair.v1" or pair["index"] != index
                or any(pair[k] != settings[k] for k in ("fps", "offset_us", "tolerance_us", "exposure_us"))):
            raise ValueError("Pair settings do not match the capture")
        identity = {}
        color_time = []
        for side, role in (("a", "master_index"), ("b", "subordinate_index")):
            metadata = photo_metadata(path / side)
            calibration = metadata["calibration"]
            if (pair[side]["device_index"] != settings[role]
                    or pair[side]["timestamp_usec"] != metadata["timestamp_usec"]
                    or metadata["images"]["infrared"]["timestamp_usec"] != metadata["timestamp_usec"]
                    or pair[side]["calibration_id"] != calibration["id"]
                    or settings["color"] != calibration["color_resolution"]
                    or settings["depth"] != calibration["depth_mode"]):
                raise ValueError("Camera {} does not match the pair manifest".format(side.upper()))
            identity["serial_" + side] = pair[side]["serial_number"]
            identity["calibration_" + side] = calibration["id"]
            color_time.append(metadata["images"]["color"]["timestamp_usec"])
        skew = pair_skew(pair["a"]["timestamp_usec"], pair["b"]["timestamp_usec"], *color_time,
                         settings["offset_us"], settings["tolerance_us"], settings["fps"])
        if skew != pair["skew_us"]:
            raise ValueError("Incorrect timestamp skew in pair manifest")
    except (TypeError, KeyError) as error:
        raise ValueError("Malformed pair metadata") from error
    return identity, pair


def describe_capture(path, settings):
    """Only contiguous, atomically completed pairs from one fixed rig are eligible."""
    count, maximum, identity, previous = 0, 0, None, None
    for index in range(1, settings["count"] + 1):
        folder = path / "{:04d}".format(index)
        if not folder.exists():
            break
        current, pair = check_pair(folder, index, settings)
        if previous and (identity != current or any(
                pair[side]["timestamp_usec"] <= previous[side]["timestamp_usec"] for side in "ab")):
            raise ValueError("Camera order, factory calibration or timestamp sequence changed during capture")
        identity, previous = current, pair
        count, maximum = index, max(maximum, abs(pair["skew_us"]))
    if not count:
        return None
    return {**identity, "count": count, "max_skew_us": maximum, "name": settings["name"],
            "settings": settings, "complete": count == settings["count"]}
