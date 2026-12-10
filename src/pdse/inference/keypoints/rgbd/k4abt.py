"""Explicit K4ABT keypoint model; no model factory or subprocess invocation."""

from pathlib import Path
from time import perf_counter

from pdse.types.calibration import Calibration
from pdse.types.config import K4ABTConfig
from pdse.types.frames import RGBDFrame
from pdse.types.keypoints import Body, Joint, JointConfidence
from pdse.types.results import KeypointResult
from pdse.utils.adapters.k4a.body_tracking import BodyTracker


# K4ABT 1.1 joint order and topology; this is a model-specific definition.
JOINT_NAMES = (
    "PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "NECK",
    "CLAVICLE_LEFT", "SHOULDER_LEFT", "ELBOW_LEFT", "WRIST_LEFT",
    "HAND_LEFT", "HANDTIP_LEFT", "THUMB_LEFT", "CLAVICLE_RIGHT",
    "SHOULDER_RIGHT", "ELBOW_RIGHT", "WRIST_RIGHT", "HAND_RIGHT",
    "HANDTIP_RIGHT", "THUMB_RIGHT", "HIP_LEFT", "KNEE_LEFT", "ANKLE_LEFT",
    "FOOT_LEFT", "HIP_RIGHT", "KNEE_RIGHT", "ANKLE_RIGHT", "FOOT_RIGHT",
    "HEAD", "NOSE", "EYE_LEFT", "EAR_LEFT", "EYE_RIGHT", "EAR_RIGHT",
)

BONE_LIST = (
    ("SPINE_CHEST", "SPINE_NAVEL"), ("SPINE_NAVEL", "PELVIS"),
    ("SPINE_CHEST", "NECK"), ("NECK", "HEAD"), ("HEAD", "NOSE"),
    ("SPINE_CHEST", "CLAVICLE_LEFT"), ("CLAVICLE_LEFT", "SHOULDER_LEFT"),
    ("SHOULDER_LEFT", "ELBOW_LEFT"), ("ELBOW_LEFT", "WRIST_LEFT"),
    ("WRIST_LEFT", "HAND_LEFT"), ("HAND_LEFT", "HANDTIP_LEFT"),
    ("WRIST_LEFT", "THUMB_LEFT"), ("SPINE_CHEST", "CLAVICLE_RIGHT"),
    ("CLAVICLE_RIGHT", "SHOULDER_RIGHT"), ("SHOULDER_RIGHT", "ELBOW_RIGHT"),
    ("ELBOW_RIGHT", "WRIST_RIGHT"), ("WRIST_RIGHT", "HAND_RIGHT"),
    ("HAND_RIGHT", "HANDTIP_RIGHT"), ("WRIST_RIGHT", "THUMB_RIGHT"),
    ("PELVIS", "HIP_LEFT"), ("HIP_LEFT", "KNEE_LEFT"),
    ("KNEE_LEFT", "ANKLE_LEFT"), ("ANKLE_LEFT", "FOOT_LEFT"),
    ("PELVIS", "HIP_RIGHT"), ("HIP_RIGHT", "KNEE_RIGHT"),
    ("KNEE_RIGHT", "ANKLE_RIGHT"), ("ANKLE_RIGHT", "FOOT_RIGHT"),
    ("NOSE", "EYE_LEFT"), ("EYE_LEFT", "EAR_LEFT"),
    ("NOSE", "EYE_RIGHT"), ("EYE_RIGHT", "EAR_RIGHT"),
)


class K4ABTModel:
    def __init__(self, calibration: Calibration, config: K4ABTConfig) -> None:
        self.calibration = calibration
        self.config = config
        self._tracker = None

    def __enter__(self):
        if self._tracker is not None:
            raise RuntimeError("K4ABT model is already open")
        if self.calibration.format != "k4a-json":
            raise ValueError("K4ABT requires K4A camera calibration")
        if self.calibration.depth_mode in ("OFF", "PASSIVE_IR"):
            raise ValueError("K4ABT requires an active depth mode")
        if not Path(self.config.model_path).is_file():
            raise FileNotFoundError(self.config.model_path)
        self._tracker = BodyTracker(self.calibration, self.config)
        return self

    @property
    def metadata(self) -> dict:
        if self._tracker is None:
            raise RuntimeError("K4ABT model is not open")
        return {
            "k4abt_sdk_version": self._tracker.version,
            "model": {
                "name": "k4abt", "model_path": str(self.config.model_path.resolve()),
                "requested_device": self.config.device,
                "gpu_device_id": self.config.gpu_device_id,
                "timeout_ms": self.config.timeout_ms,
            },
            "skeleton_definition": "k4abt-32-v1.1",
            "joint_names": JOINT_NAMES,
            "bone_list": BONE_LIST,
            "confidence_levels": {str(int(level)): level.name.lower() for level in JointConfidence},
            "validity_definition": "SDK confidence is not NONE; not a guarantee of accurate observation",
            "visibility": "not_provided_by_model",
            "coordinates": {
                "frame": "depth_camera", "unit": "mm", "x": "right", "y": "down", "z": "forward",
                "scale": "metric", "orientation_order": "wxyz",
            },
        }

    def predict(self, frame: RGBDFrame) -> KeypointResult:
        if self._tracker is None:
            raise RuntimeError("K4ABT model is not open")
        start = perf_counter()
        if frame.depth is None:
            return KeypointResult(frame, (), "missing_depth", (perf_counter() - start) * 1000)
        raw = self._tracker.predict(frame)
        if raw["timestamp_usec"] != frame.depth.timestamp_usec:
            raise RuntimeError("Tracker result timestamp does not match the submitted depth frame")
        bodies = []
        for raw_body in raw["bodies"]:
            if len(raw_body["joints"]) != len(JOINT_NAMES):
                raise RuntimeError("Unexpected K4ABT joint count")
            joints = tuple(Joint(
                tuple(joint["position"]), tuple(joint["orientation"]),
                JointConfidence(joint["confidence"]),
            ) for joint in raw_body["joints"])
            bodies.append(Body(raw_body["body_id"], joints))
        status = "no_body" if not bodies else (
            "partial" if any(not joint.valid for body in bodies for joint in body.joints) else "detected"
        )
        return KeypointResult(frame, tuple(bodies), status, (perf_counter() - start) * 1000,
                              raw.get("body_index_map"))

    def close(self) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None

    def __exit__(self, *_):
        self.close()
