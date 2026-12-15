"""Read the original JPEG for one saved RGBD capture without running inference."""

from pathlib import Path
import re

from pdse.inputs.images import RGBDPhoto
from pdse.inputs.recordings import RGBDRecording


def read_rgb_preview(path: Path, *, frame_id: int, timestamp_usec: int, camera_calibration_id: str) -> bytes:
    """Require the same camera calibration, capture ID and capture time as the observation."""
    if any(type(value) is not int or value < 0 for value in (frame_id, timestamp_usec)):
        raise ValueError("Expected a nonnegative capture ID and timestamp")
    if not isinstance(camera_calibration_id, str) or not re.fullmatch("[0-9a-f]{64}", camera_calibration_id):
        raise ValueError("Expected a camera calibration SHA256")
    path = Path(path)
    if path.is_symlink():
        raise ValueError("RGB preview sources must not be symlinks")
    photo = path.is_dir()
    if not photo and (not path.is_file() or path.suffix.lower() != ".mkv"):
        raise ValueError("RGB preview requires an RGBD photo folder or MKV recording")

    with (RGBDPhoto(path) if photo else RGBDRecording(path)) as source:
        if source.calibration.identifier != camera_calibration_id:
            raise ValueError("RGB source calibration does not match the selected observation")
        # Photos retain their original capture ID. MKV playback assigns IDs from
        # zero, including captures without depth, exactly as offline inference does.
        frame = source.read() if photo else source.read_at(frame_id)
        if frame is None or frame.frame_id != frame_id:
            raise ValueError("Selected capture ID is absent from the RGB source")
        # The color sensor's own timestamp can differ slightly from the capture time.
        if frame.timestamp_usec != timestamp_usec:
            raise ValueError("RGB capture timestamp does not match the selected observation")
        if frame.color is None:
            raise ValueError("Selected capture has no RGB image")
        if frame.color.format != "MJPEG" or not frame.color.data.startswith(b"\xff\xd8"):
            raise ValueError("Selected capture has no valid MJPEG color image")
        return frame.color.data
