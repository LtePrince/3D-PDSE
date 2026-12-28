"""Quantify one standing pose from an existing SKEL result, without loading the model."""

import math
from types import MappingProxyType
from typing import Iterable

from pdse.analysis.posture_metrics import DEFAULT_STRATEGIES, MetricUnavailable, PostureFrame, PostureStrategy
from pdse.types.skeleton import LEGACY_SCHEMA, SCHEMA, is_depth_camera, is_vector
from pdse.utils.constants import error
from pdse.utils.constants.analysis_configs import HEAD, NORMAL_UNIT_TOLERANCE, PLANE_RESIDUAL_TOLERANCE_MM
from pdse.utils.geometry.transforms import dot, unit
from pdse.utils.processing.k4abt_skel import MIN_CONFIDENCE, POSITION_PAIRS


def _floor_up(reference):
    """Use only the calibration captured with this fit. Camera Y may be tilted."""
    if reference is None:
        raise MetricUnavailable(error.MISSING_FLOOR)
    try:
        result = reference["result"]
        plane = result["plane"]
        n, p, d = plane["n"], plane["p"], plane["d"]
        if (isinstance(reference["id"], str) and reference["id"].strip()
                and result["schema_version"] == "pdse.floor-calibration.v1" and result["status"] == "accepted"
                and result["coordinate_system"] == "depth_camera" and result["position_unit"] == "mm"
                and plane["p_unit"] == plane["d_unit"] == "mm" and plane.get("normal_direction", "up") == "up"
                and is_vector(n) and is_vector(p) and type(d) in (int, float) and math.isfinite(d) and d > 0
                and abs(math.hypot(*n) - 1) <= NORMAL_UNIT_TOLERANCE
                and abs(dot(n, p) + d) <= PLANE_RESIDUAL_TOLERANCE_MM):
            return tuple(unit(n))
    except (KeyError, TypeError, OverflowError):
        pass
    raise MetricUnavailable(error.INVALID_FLOOR)


def _supported_joints(mapping, observation):
    """Check the recorded correspondence against its original tracking evidence."""
    pairs = {source: target for source, target, _ in POSITION_PAIRS}
    evidence = zip(observation["joint_confidences"], observation["joint_validity"])
    quality = dict(zip(observation["joint_names"], evidence))
    minimum = mapping["minimum_confidence"]
    if type(minimum) is not int or not MIN_CONFIDENCE <= minimum <= 3:
        raise ValueError(error.INVALID_SKELETON)
    supported = set()
    for row in mapping["active"]:
        source, target = row.get("source_name"), row.get("target_name")
        confidence, weight = row.get("confidence"), row.get("weight")
        if (target and pairs.get(source) == target and row.get("validity") is True
                and type(confidence) is int and minimum <= confidence <= 3
                and quality.get(source) == (confidence, True)
                and type(weight) in (int, float) and math.isfinite(weight) and weight > 0):
            supported.add(target)
    return supported


def _skeleton(result):
    """Index by name, retaining only fitted centres supported by position constraints."""
    try:
        coords = result["coordinates"]
        skeleton, mapping = result["skeleton"], result["mapping"]
        names, points = skeleton["joint_names"], skeleton["joint_positions_mm"]
        if (result["schema_version"] not in (LEGACY_SCHEMA, SCHEMA) or result["status"] != "completed"
                or result["model"]["name"] != "SKEL" or not is_depth_camera(coords)
                or coords["floor_applied"] is not False or len(names) != len(points)
                or not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names)):
            raise ValueError(error.INVALID_SKELETON)
        active = _supported_joints(mapping, result["observation"])
        aligned = result["schema_version"] == SCHEMA and any(
            row.get("target_name") == HEAD and row.get("source_name") == "HEAD" and row.get("head_alignment")
            for row in result["quality"]["joint_residuals"])
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(error.INVALID_SKELETON) from exc

    joints, rejected = {}, {}
    for name, point in zip(names, points):
        if not is_vector(point):
            rejected[name] = error.INVALID_JOINT
        elif name not in active:
            rejected[name] = error.UNCONSTRAINED_JOINT
        else:
            joints[name] = tuple(point)
    return MappingProxyType(joints), rejected, aligned


def analyze_posture(result: dict, *, strategies: Iterable[PostureStrategy] = DEFAULT_STRATEGIES) -> dict:
    """Measure a validated skeleton manifest. Positive values mean left higher, leftward or forward."""
    joints, rejected, aligned = _skeleton(result)
    floor = result.get("floor_calibration")
    try:
        frame = PostureFrame(joints, _floor_up(floor), aligned)
    except MetricUnavailable as exc:
        frame = PostureFrame(joints, None, aligned, str(exc))

    metrics = {}
    for strategy in strategies:
        if strategy.key in metrics:
            raise ValueError(error.DUPLICATE_STRATEGY, strategy.key)
        entry = {"joints": list(strategy.joints)}
        try:
            for name in strategy.joints:
                if name not in joints:
                    entry["joint"] = name
                    raise MetricUnavailable(rejected.get(name, error.MISSING_JOINT))
            values = strategy.measure(frame)
            if not values or not all(math.isfinite(value) for value in values.values()):
                raise MetricUnavailable(error.DEGENERATE_GEOMETRY)
            entry.update(status="available", values=values, reason=None)
        except MetricUnavailable as exc:
            entry.update(status="unavailable", values=None, reason=str(exc))
        metrics[strategy.key] = entry

    if not metrics:
        raise ValueError(error.EMPTY_STRATEGIES)
    try:
        source = {key: result["input"][key] for key in ("frame_id", "timestamp_usec", "body_id", "keypoints_sha256")}
        version = result["model"]["version"]
        warnings = list(result["optimization"]["warnings"])
    except (KeyError, TypeError) as exc:
        raise ValueError(error.INVALID_SKELETON) from exc
    return {
        "schema_version": "pdse.posture.v1",
        "source": source,
        "skeleton_schema": result["schema_version"],
        "model_version": version,
        "floor_calibration_id": floor["id"] if frame.floor_normal is not None else None,
        "up_depth_camera": list(frame.floor_normal) if frame.floor_normal is not None else None,
        "fit_warnings": warnings,
        "metrics": metrics,
    }
