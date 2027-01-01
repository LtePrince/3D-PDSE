"""Read synchronized subjects from a published rig, with camera A as reference."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from pdse.inputs.recordings import RGBDRecording
from pdse.types.calibration import Calibration
from pdse.types.frames import RGBDFrame
from pdse.utils.storage.photos import photo_metadata, read_photo
from pdse.utils.storage.rig_pairs import check_pair
from pdse.utils.storage.rig_recordings import recording_pairs
from pdse.utils.storage.rig_resources import rig_group
from pdse.utils.storage.rigs import CALIBRATIONS, PHOTOS, RECORDINGS, RigRepository, cameras, media_collection


@dataclass(frozen=True)
class RigPair:
    index: int
    skew_us: int
    frames: Tuple[RGBDFrame, RGBDFrame]
    lenses: Tuple[Calibration, Calibration]
    # Some MKV readers independently rebase each camera's timestamp.
    capture_times: Tuple[int, int]


def rig_root(path: Path) -> Path:
    return path.parent.parent / "rigs"


def rig_input(path: Path):
    """Use only the calibration attached to this session, never a later one."""
    recording = media_collection(path) == RECORDINGS
    session, _ = rig_group(path, verify=recording)
    if not session["calibration_id"]:
        raise ValueError("Dual-camera fusion requires a calibration linked at capture time")
    repo = RigRepository(rig_root(path))
    calibration = repo.read(CALIBRATIONS, session["calibration_id"])
    if cameras(calibration) != cameras(session):
        raise ValueError("Dual-camera calibration does not match the ordered cameras and lenses")
    return session, calibration


def _recorded_frame(track, row, side, offsets):
    entry = row[side]
    frame = track.read_at(entry["frame_id"])
    if (frame is None or frame.frame_id != entry["frame_id"] or frame.depth is None
            or frame.color is None or frame.infrared is None):
        raise ValueError("Missing complete RGBD capture for camera {} pair {}".format(side, row["index"]))
    offset = offsets.setdefault(side, frame.depth.timestamp_usec - entry["timestamp_usec"])
    if (frame.timestamp_usec != frame.depth.timestamp_usec or frame.infrared.timestamp_usec != frame.timestamp_usec
            or frame.timestamp_usec - entry["timestamp_usec"] != offset
            or frame.color.timestamp_usec - entry["color_timestamp_usec"] != offset):
        raise ValueError("Camera {} playback timing does not match pair {}".format(side, row["index"]))
    return frame


def iter_pairs(path: Path, session: dict, *, pair_index=None):
    """Read all synchronized pairs or just one, preserving each MKV's clock offset."""
    if pair_index is not None and (type(pair_index) is not int or not 1 <= pair_index <= session["count"]):
        raise ValueError("Pair index outside the selected session")
    settings = session["settings"]
    if media_collection(path) == PHOTOS:
        indices = (pair_index,) if pair_index is not None else range(1, session["count"] + 1)
        for index in indices:
            folder = path / "{:04d}".format(index)
            identity, row = check_pair(folder, index, settings)
            if identity != cameras(session):
                raise ValueError("Photo pair does not match the recorded cameras")
            (a, lens_a), (b, lens_b) = (read_photo(folder / side) for side in "ab")
            yield RigPair(index, row["skew_us"], (a, b), (lens_a, lens_b), (a.timestamp_usec, b.timestamp_usec))
        return

    with ExitStack() as stack:
        tracks = [stack.enter_context(RGBDRecording(path / (side + ".mkv"))) for side in "ab"]
        lenses = tuple(track.calibration for track in tracks)
        for side, lens in zip("ab", lenses):
            if (lens.identifier != session["calibration_" + side] or lens.color_resolution != settings["color"]
                    or lens.depth_mode != settings["depth"]):
                raise ValueError("Camera {} recording does not match session calibration".format(side))
        offsets = {}
        rows = stack.enter_context(closing(recording_pairs(path / "pairs.jsonl", session, settings)))
        for row in rows:
            # The first pair establishes the clock offsets. Skip intervening image copies.
            if pair_index is not None and row["index"] not in (1, pair_index):
                continue
            frames = tuple(_recorded_frame(track, row, side, offsets) for side, track in zip("ab", tracks))
            if pair_index is not None and row["index"] != pair_index:
                continue
            yield RigPair(row["index"], row["skew_us"], frames, lenses,
                          (row["a"]["timestamp_usec"], row["b"]["timestamp_usec"]))
            if pair_index is not None:
                return


def master_rgb_source(path: Path, frame_id=None):
    """Resolve a public group to its own A track or the selected A photo only."""
    session, _ = rig_group(path)
    if media_collection(path) == RECORDINGS:
        if frame_id is None:
            raise ValueError("Select a dual-camera photo group for a photo preview")
        with closing(recording_pairs(path / "pairs.jsonl", session, session["settings"])) as rows:
            for row in rows:
                if row["a"]["frame_id"] == frame_id:
                    return path / "a.mkv"
                if row["a"]["frame_id"] > frame_id:
                    break
        raise ValueError("No synchronized pair for that master camera frame")
    for index in range(1, session["count"] + 1):
        photo = path / "{:04d}".format(index) / "a"
        if frame_id is None or photo_metadata(photo)["frame_id"] == frame_id:
            return photo
    raise ValueError("No matching master camera photo")
