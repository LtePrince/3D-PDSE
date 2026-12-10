"""Backend calibration math; the solver shares the validated C++ implementation."""

import ctypes as ct
import json
import math
import os
from pathlib import Path


def orientation(sample, rotation):
    """Specific force points up at rest; compare gravity with camera +Y down."""
    acceleration = sample["acceleration_m_s2"]
    gyro = sample["angular_velocity_rad_s"]
    if not all(math.isfinite(x) for x in [*acceleration, *gyro, *rotation]):
        raise ValueError("Non-finite IMU data")
    transformed = [sum(rotation[row * 3 + col] * acceleration[col] for col in range(3)) for row in range(3)]
    magnitude = math.sqrt(sum(x * x for x in transformed))
    if magnitude <= 0:
        raise ValueError("IMU returned zero acceleration")
    down = [-x / magnitude for x in transformed]
    return {**sample, "acceleration_norm_m_s2": magnitude,
            "gravity_direction_depth": down,
            "camera_tilt_degrees": math.degrees(math.acos(max(-1, min(1, down[1]))))}


class FloorSolver:
    def __init__(self):
        path = os.environ.get("PDSE_GEOMETRY_LIBRARY") or str(Path(__file__).resolve().parents[4] / "build/lib/libpdse_geometry.so")
        try:
            self.library = ct.CDLL(path)
            self.function = self.library.pdse_solve_floor
        except (OSError, AttributeError) as error:
            raise RuntimeError("Calibration geometry is not built; build the pdse_geometry target: {}".format(error)) from error
        self.function.argtypes = [ct.c_char_p]
        self.function.restype = ct.c_char_p

    def solve(self, samples, frames, rotation, imu_age_seconds):
        payload = {"imu": samples, "frames": frames, "accel_to_depth_rotation": rotation,
                   "imu_age_seconds": imu_age_seconds}
        result = json.loads(self.function(json.dumps(payload, allow_nan=False).encode()))
        if "error" in result:
            raise ValueError(result["error"])
        return result
