"""Bounded live RGB and calibrated depth previews for one camera session."""

from base64 import b64encode
from contextlib import ExitStack
import json
import math
import os
import time

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.utils.adapters.k4a.geometry import DepthProjector
from pdse.utils.processing.rig_timing import corrected_skews
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rigs import RigRepository, cameras as camera_identity, read_extrinsics


MAX_POINTS = 4000
PREVIEW_INTERVAL = 0.2
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024


def read_preview_snapshot(path, include_rgb):
    """Read the timestamps, both JPEGs and any cloud from the same published pair."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            # Check the opened file since the next preview may already have replaced it.
            stat = os.fstat(stream.fileno())
            if time.time() - stat.st_mtime > 3 or stat.st_size > MAX_SNAPSHOT_BYTES:
                return None
            payload = stream.read(stat.st_size + 1)
    except FileNotFoundError:
        return None  # The session ended during the read.
    if len(payload) != stat.st_size:
        return None
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("status") == "starting":
        return None
    if include_rgb:
        if not all(isinstance(data.get(key), str) and data[key] for key in ("rgb_a", "rgb_b")):
            return None
        return payload
    data.pop("rgb_a", None)
    data.pop("rgb_b", None)
    return json.dumps(data, allow_nan=False).encode("utf-8")


def _sample(projector, depth):
    """Sample an organized SDK projection on a regular grid in depth-camera mm."""
    import numpy as np

    xyz = projector.project(depth)
    if xyz.timestamp_usec != depth.timestamp_usec:
        raise RuntimeError("Depth projection timestamp mismatch")
    view = np.ndarray((xyz.height, xyz.width, 3), dtype="<i2", buffer=xyz.data,
                      strides=(xyz.stride_bytes, 6, 2))
    step = math.ceil(math.sqrt(xyz.width * xyz.height / MAX_POINTS))
    grid = view[::step, ::step]
    return grid[grid[:, :, 2] > 0][:MAX_POINTS]


class _AlignedCloud:
    """Keep both SDK projection contexts open for the duration of the preview."""

    def __init__(self, resources, cameras, calibration):
        import numpy as np

        self.rotation = np.asarray(calibration["rotation"], dtype=float)
        self.translation = np.asarray(calibration["translation_mm"], dtype=float)
        if (calibration["transform"] != "depth_b_to_depth_a" or calibration["position_unit"] != "mm"
                or self.rotation.shape != (3, 3) or self.translation.shape != (3,)
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6, rtol=0)
                or np.linalg.det(self.rotation) < 0 or not np.isfinite(self.translation).all()):
            raise ValueError("Invalid depth B to A transform")
        self.a, self.b = [resources.enter_context(DepthProjector(lens)) for _, lens in cameras]

    def project(self, frames):
        a = _sample(self.a, frames[0].depth)
        b = _sample(self.b, frames[1].depth)
        if not len(a) or not len(b):
            return None
        aligned = b @ self.rotation.T + self.translation
        return a.tolist(), aligned.round(3).tolist()


class RigPreview(ExitStack):
    """Emit at most one preview per interval. Preview failures cannot discard a valid capture."""

    def __init__(self, path, cameras, extrinsics=None, *, rig_root=None, rig=RigCaptureConfig()):
        super().__init__()
        self.images = (path, path.with_suffix(".b.jpg"))
        self.snapshot = path.with_suffix(".live.json")
        self.cameras = cameras
        self.rig = rig
        self.cloud = None
        self.notice = None
        # Pin the display transform for this session. Raw board pairs are independent of it.
        self.extrinsics = self._resolve(extrinsics, rig_root)
        self.calibration_id = self.extrinsics["id"] if self.extrinsics else None
        self.level = self.extrinsics.get("level") if self.extrinsics else None
        self.last_publish = float("-inf")
        self.last_match = float("-inf")
        for target in (*self.images, self.snapshot):
            self.callback(target.with_suffix(target.suffix + ".tmp").unlink, missing_ok=True)

    def _resolve(self, path, rig_root):
        (serial_a, a), (serial_b, b) = self.cameras
        identity = {"serial_a": serial_a, "serial_b": serial_b,
                    "calibration_a": a.identifier, "calibration_b": b.identifier}
        try:
            if path is None:
                if rig_root is not None:
                    return RigRepository(rig_root).latest_calibration(identity)
                return None
            calibration = read_extrinsics(path)
            if camera_identity(calibration) != identity:
                self.notice = "Camera order or factory calibration differs. Showing RGB only."
                return None
            return calibration
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.notice = "Extrinsics unavailable. Showing RGB only. {}".format(error)
            return None

    def publish(self, frames, skew, now):
        if skew is not None:
            self.last_match = now
        # Let the matcher recover from an isolated dropped frame without flickering to RGB.
        elif now - self.last_match < 0.5:
            return
        if now - self.last_publish < PREVIEW_INTERVAL:
            return
        for path, frame in zip(self.images, frames):
            if frame.color.format != "MJPEG":
                raise ValueError("Rig preview requires MJPEG camera output")
            temporary = path.with_suffix(".jpg.tmp")
            temporary.write_bytes(frame.color.data)
            temporary.replace(path)
        a, b = frames
        depth_skew, color_skew = corrected_skews(a.depth.timestamp_usec, b.depth.timestamp_usec,
                                                 a.color.timestamp_usec, b.color.timestamp_usec, self.rig.offset_us)
        # The separate JPEG endpoints remain available for single-camera consumers.
        # Paired clients receive both original MJPEG payloads in one atomic snapshot.
        data = {"serial_a": self.cameras[0][0], "serial_b": self.cameras[1][0],
                "rgb_a": b64encode(a.color.data).decode("ascii"), "rgb_b": b64encode(b.color.data).decode("ascii"),
                "depth_skew_us": depth_skew, "color_skew_us": color_skew,
                "offset_us": self.rig.offset_us, "tolerance_us": self.rig.tolerance_us,
                "synchronized": skew is not None, "skew_us": skew, "mode": "rgb",
                "calibration_id": None, "points_a": [], "points_b": []}
        if self.level:
            # Both clouds remain in master depth coordinates. Apply the shared basis once in the viewer.
            data["level"] = self.level
        if skew is None:
            data["notice"] = "Waiting for synchronized depth and color frames. Showing RGB only."
        else:
            try:
                if self.extrinsics:
                    self.cloud = _AlignedCloud(self, self.cameras, self.extrinsics)
                    self.extrinsics = None
                if self.cloud:
                    points = self.cloud.project(frames)
                    if points:
                        data.update(mode="cloud", calibration_id=self.calibration_id,
                                    points_a=points[0], points_b=points[1])
                    else:
                        data["notice"] = "Waiting for valid depth points in both views."
            except (OSError, ImportError, RuntimeError, ValueError, KeyError, TypeError) as error:
                self.cloud = self.extrinsics = None
                self.notice = "Point cloud unavailable. Showing RGB only. {}".format(error)
            if self.notice:
                data["notice"] = self.notice
        publish_snapshot(self.snapshot, {**data, "updated": time.time()})
        self.last_publish = now
