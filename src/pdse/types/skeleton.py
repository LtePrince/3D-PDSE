"""Data shared by the single-frame skeleton workflow, independent of the model runtime."""

from dataclasses import dataclass
import math
import re
from typing import Optional, Tuple


SCHEMA = "pdse.skeleton.v2"
LEGACY_SCHEMA = "pdse.skeleton.v1"
CAMERA = {"frame": "depth_camera", "unit": "mm", "x": "right", "y": "down", "z": "forward"}
Point3 = Tuple[float, float, float]
Quaternion = Tuple[float, float, float, float]
Matrix3 = Tuple[Point3, Point3, Point3]


def shape_coefficient_limit(segment_names):
    """Allow a wider shape range only with an independent measurement of trunk length."""
    return 3.0 if "spine_to_head" in segment_names else 2.0


def is_keypoint_source(data) -> bool:
    return (isinstance(data, dict) and data.get("schema_version") == "pdse.keypoints.v1"
            and data.get("skeleton_definition") == "k4abt-32-v1.1"
            and data.get("input_type") in ("rgbd_photo", "rgbd_recording")
            and isinstance(data.get("source_file"), str) and bool(data["source_file"].strip()))


def is_depth_camera(coords) -> bool:
    return (isinstance(coords, dict) and all(coords.get(k) == v for k, v in CAMERA.items())
            and coords.get("scale", "metric") == "metric" and coords.get("orientation_order", "wxyz") == "wxyz")


def valid_rig_observation(rig, pair_index) -> bool:
    return (isinstance(rig, dict) and rig.get("reference_camera") == "a"
            and rig.get("media_kind") in ("photo", "video")
            and all(isinstance(rig.get(k), str) and re.fullmatch("[0-9a-f]{32}", rig[k])
                    for k in ("session_id", "calibration_id"))
            and type(pair_index) is int and pair_index > 0)


def valid_joint_quality(confidences, validity, size) -> bool:
    return (isinstance(confidences, (list, tuple)) and isinstance(validity, (list, tuple))
            and len(confidences) == len(validity) == size
            and all(type(c) is int and 0 <= c <= 3 for c in confidences)
            and all(type(v) is bool for v in validity))


def is_vector(values, size=3) -> bool:
    return (isinstance(values, (tuple, list)) and len(values) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


class SkeletonFitError(ValueError):
    def __init__(self, code: str, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class SkeletonObservation:
    source_file: str
    input_type: str
    skeleton_definition: str
    frame_id: int
    timestamp_usec: int
    body_id: int
    status: str
    joint_names: Tuple[str, ...]
    positions_mm: Tuple[Point3, ...]
    confidences: Tuple[int, ...]
    validity: Tuple[bool, ...]
    orientations_wxyz: Optional[Tuple[Quaternion, ...]]
    pair_index: Optional[int] = None


@dataclass(frozen=True)
class JointConstraint:
    source_name: str
    target_name: str
    target_m: Point3
    weight: float
    landmarks: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AngularConstraint:
    """One axis, a virtual landmark direction, or a complete anatomical frame."""
    name: str
    kind: str
    bone: str
    target: Tuple[Point3, ...]
    weight: float
    axis: Optional[Point3] = None
    tip: Optional[str] = None


@dataclass(frozen=True)
class TriangleMesh:
    """Camera-space vertices and zero-based triangular faces."""

    vertices_mm: Tuple[Point3, ...]
    faces: Tuple[Tuple[int, int, int], ...]


@dataclass(frozen=True)
class SkeletonFit:
    """Model parameters in the solver frame, geometry in the depth-camera frame."""

    model: dict
    betas: Tuple[float, ...]
    poses: Tuple[float, ...]
    trans_m: Point3
    joint_names: Tuple[str, ...]
    parents: Tuple[int, ...]
    joint_positions_mm: Tuple[Point3, ...]
    joint_orientations: Tuple[Matrix3, ...]
    skeleton_mesh: TriangleMesh
    skin_mesh: TriangleMesh
    quality: dict
    optimization: dict
    shape: dict
