"""A horizontal reference expressed in the master's depth-camera frame."""

import math

from pdse.utils.geometry.transforms import dot


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def validate_level(level, identity):
    """Accept only a measured up direction, optionally with a verified floor in mm."""
    if not isinstance(level, dict) or level.get("status") not in ("floor", "gravity"):
        raise ValueError("Missing or invalid horizontal reference")
    for key in ("serial_a", "calibration_a"):
        if not isinstance(level.get(key), str) or not level[key] or level[key] != identity.get(key):
            raise ValueError("Horizontal reference does not match the master camera")
    up, tilt = level.get("up"), level.get("tilt_degrees")
    if (not _vector(up) or abs(dot(up, up) - 1) > 1e-6 or not _number(tilt) or not 0 <= tilt <= 180
            or abs(math.cos(math.radians(tilt)) + up[1]) > 1e-6):
        raise ValueError("Invalid master camera orientation")
    result = {key: level[key] for key in ("serial_a", "calibration_a", "status", "up", "tilt_degrees")}
    plane = level.get("plane")
    if level["status"] == "floor":
        if (not isinstance(plane, dict) or not _vector(plane.get("n")) or not _vector(plane.get("p"))
                or plane["n"] != up or not _number(plane.get("d")) or plane["d"] <= 0
                or plane.get("d_unit") != "mm" or plane.get("p_unit") != "mm"
                or abs(dot(up, plane["p"]) + plane["d"]) > 1e-3):
            raise ValueError("Invalid master ground plane")
        result["plane"] = {key: plane[key] for key in ("n", "p", "d", "p_unit", "d_unit")}
    elif plane is not None:
        raise ValueError("Gravity alone does not establish floor height")
    return result


def level_from_result(result, identity):
    """A stationary IMU can establish vertical even when the floor is occluded."""
    gravity = result["gravity"]
    if gravity["accepted"] is not True:
        raise ValueError("Unstable gravity reference: {}".format(result.get("rejection_reasons")))
    level = {**identity, "status": "gravity", "up": gravity["up_direction_depth"],
             "tilt_degrees": result["camera_tilt_degrees"]}
    if result["status"] == "accepted":
        level.update(status="floor", plane=result["plane"])
    return validate_level(level, identity)
