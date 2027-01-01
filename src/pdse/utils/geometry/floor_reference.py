"""Embedded floor geometry shared by SKEL fitting and standing posture measurements."""

import math

from pdse.types.skeleton import is_vector
from pdse.utils.constants.analysis_configs import NORMAL_UNIT_TOLERANCE, PLANE_RESIDUAL_TOLERANCE_MM
from pdse.utils.geometry.transforms import dot


def matching_floor(reference, source):
    """A dual-camera floor must come from the extrinsics that registered the pair in A."""
    if not isinstance(source, dict) or source.get("camera_mode") != "dual":
        return reference
    try:
        rig = source["rig"]
        if rig["reference_camera"] != "a" or rig["calibration_id"] != reference["id"]:
            return None
        # Only raw keypoints carry the complete calibration. Saved fits retain the rig ID.
        if "rig_calibration" in source:
            extrinsics, result = source["rig_calibration"], reference["result"]
            level = extrinsics["level"]
            if (extrinsics["id"] != reference["id"] or level["status"] != "floor"
                    or extrinsics["calibration_a"] != source["calibration"]["id"]
                    or extrinsics["serial_a"] != result["serial_number"]
                    or level["plane"] != result["plane"]):
                return None
    except (KeyError, TypeError):
        return None
    return reference


def camera_floor_plane(reference):
    """Return the unit up normal and matching plane offset in depth-camera millimetres."""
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
            length = math.hypot(*n)
            return tuple(value / length for value in n), d / length
    except (KeyError, TypeError, OverflowError):
        pass
    return None
