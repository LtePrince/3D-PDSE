"""Streaming pair index for independently recorded RGBD MKV tracks."""

from dataclasses import asdict
import hashlib
import json

from pdse.utils.processing.rig_timing import corrected_skews, pair_skew
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE
from pdse.utils.storage.rigs import cameras, save_json


def _entry(frame):
    return {"frame_id": frame.frame_id, "timestamp_usec": frame.depth.timestamp_usec,
            "color_timestamp_usec": frame.color.timestamp_usec}


class RecordingIndex:
    """A private result becomes eligible for publication only after both MKVs flush."""

    def __init__(self, path, devices, rig, fps):
        self.path = path
        self.rig = rig
        self.count = 0
        self.digest = hashlib.sha256()
        self.metadata = {"settings": {**asdict(rig), "fps": fps}}
        for side, (serial, lens) in zip("ab", devices):
            self.metadata["serial_" + side] = serial
            self.metadata["calibration_" + side] = lens.identifier

    def __enter__(self):
        self.path.mkdir(mode=0o700)
        self.stream = (self.path / "pairs.jsonl").open("xb")
        return self

    def append(self, a, b, skew):
        if not self.count:
            for side, frame in zip("ab", (a, b)):
                self.metadata["jpeg_" + side] = hashlib.sha256(frame.color.data).hexdigest()
        _, color_skew = corrected_skews(a.timestamp_usec, b.timestamp_usec, a.color.timestamp_usec,
                                         b.color.timestamp_usec, self.rig.offset_us)
        row = {"index": self.count + 1, "a": _entry(a), "b": _entry(b),
               "skew_us": skew, "color_skew_us": color_skew}
        line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
        self.stream.write(line)
        self.digest.update(line)
        self.count += 1

    def __exit__(self, exc_type, exc, traceback):
        self.stream.close()
        if exc_type is None:
            for side in "ab":
                self.metadata["bytes_" + side] = (self.path / (side + ".mkv")).stat().st_size
            save_json(self.path / "result.json", {**self.metadata, "count": self.count,
                                                  "index_sha256": self.digest.hexdigest()})


def _check_row(row, index, previous, settings):
    if type(row["index"]) is not int or row["index"] != index:
        raise ValueError("Recording pair index is not contiguous")
    for side in "ab":
        for field in ("frame_id", "timestamp_usec", "color_timestamp_usec"):
            value = row[side][field]
            if type(value) is not int or value < 0 or (previous and value <= previous[side][field]):
                raise ValueError("Recording frame IDs and timestamps must advance on each camera")
    a, b = row["a"], row["b"]
    depth_a, depth_b = a["timestamp_usec"], b["timestamp_usec"]
    color_a, color_b = a["color_timestamp_usec"], b["color_timestamp_usec"]
    skew = pair_skew(depth_a, depth_b, color_a, color_b, settings["offset_us"],
                     settings["tolerance_us"], settings["fps"])
    _, color_skew = corrected_skews(depth_a, depth_b, color_a, color_b, settings["offset_us"])
    if (type(row["skew_us"]) is not int or type(row["color_skew_us"]) is not int
            or (skew, color_skew) != (row["skew_us"], row["color_skew_us"])):
        raise ValueError("Incorrect recording pair skew")
    return abs(skew)


def recording_pairs(path, metadata, settings):
    """Replay the same timing and monotonicity checks used at publication."""
    previous = None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for index in range(1, metadata["count"] + 1):
            line = stream.readline(1024)
            if not line.endswith(b"\n"):
                raise ValueError("Missing or oversized recording pair")
            digest.update(line)
            try:
                row = json.loads(line)
                _check_row(row, index, previous, settings)
            except (KeyError, TypeError, RecursionError) as error:
                raise ValueError("Malformed recording pair {}".format(index)) from error
            previous = row
            yield row
        if stream.read(1) or metadata["index_sha256"] != digest.hexdigest():
            raise ValueError("Recording pair index does not match the worker result")


def _read_index(path, metadata, settings):
    first, maximum = None, 0
    for row in recording_pairs(path, metadata, settings):
        if first is None:
            first = row
        maximum = max(maximum, abs(row["skew_us"]))
    return first, maximum


def _check_track(path, side, first, metadata, settings, playback):
    size = path.stat().st_size
    if size != metadata["bytes_" + side] or not size:
        raise ValueError("Empty or truncated recording")
    # The matcher times out after 10 seconds without a pair. Bound native playback
    # to the first match, with an extra second for any queued camera captures.
    if first["frame_id"] > 11 * settings["fps"]:
        raise ValueError("First synchronized recording frame is too late")
    with playback(path) as recording:
        lens = recording.calibration
        if (lens.identifier != metadata["calibration_" + side] or lens.color_resolution != settings["color"]
                or lens.depth_mode != settings["depth"]):
            raise ValueError("Recording camera calibration or stream modes changed")
        frame = recording.read_at(first["frame_id"])
        if frame is None or frame.depth is None or frame.infrared is None or frame.color is None:
            raise ValueError("Recording has no complete RGBD capture at its first indexed pair")
        # Some playback implementations rebase each MKV independently. Validate
        # the exact JPEG and relative sensor timing without changing the live clock.
        if (frame.depth.timestamp_usec != frame.infrared.timestamp_usec
                or frame.color.timestamp_usec - frame.depth.timestamp_usec !=
                first["color_timestamp_usec"] - first["timestamp_usec"]
                or hashlib.sha256(frame.color.data).hexdigest() != metadata["jpeg_" + side]):
            raise ValueError("RGBD recording differs from its first indexed pair")


def describe_recording(path, settings, playback):
    """Stream-validate the complete pair index, then open both closed MKVs for playback."""
    if path.is_symlink():
        raise ValueError("Invalid recording directory")
    if not path.exists():
        return None
    result = path / "result.json"
    index = path / "pairs.jsonl"
    files = {result, index, path / "a.mkv", path / "b.mkv"}
    if (not path.is_dir() or set(path.iterdir()) != files or any(p.is_symlink() or not p.is_file() for p in files)
            or result.stat().st_size > 16384):
        raise ValueError("Missing or invalid recording files")
    try:
        metadata = json.loads(result.read_text(encoding="utf-8"))
        identity = cameras(metadata)
        count = metadata["count"]
        # Both the capture settings and the stream modes must match. Playback
        # supplies the actual color/depth modes independently from the two MKVs.
        expected = {k: v for k, v in settings.items() if k not in ("name", "duration", "color", "depth")}
        if (type(count) is not int or not 0 <= count <= (settings["duration"] + 1) * settings["fps"]
                or metadata["settings"] != expected
                or any(type(metadata["settings"][k]) is not type(v) for k, v in expected.items())
                or identity["serial_a"] != settings["master_serial"]
                or identity["serial_b"] != settings["subordinate_serial"]):
            raise ValueError("Recording result does not match the request")
        first, maximum = _read_index(index, metadata, settings)
        if first is None:
            return None
        for side in "ab":
            _check_track(path / (side + ".mkv"), side, first[side], metadata, settings, playback)
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("Malformed recording metadata or pair index") from error
    result.unlink()
    for file in files - {result}:
        file.chmod(OUTPUT_FILE_MODE)
    return {**identity, "name": settings["name"], "settings": settings, "count": count,
            "max_skew_us": maximum, "index_sha256": metadata["index_sha256"], "complete": True}
