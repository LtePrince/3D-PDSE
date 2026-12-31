"""Measure the master camera's vertical only during an explicit board calibration."""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import time

from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.runtime.workers import orbbec_command, worker_environment
from pdse.utils.geometry.floor import FloorSolver
from pdse.utils.geometry.rig_level import level_from_result, validate_level
from pdse.utils.log import get_logger
from pdse.utils.storage.rigs import CAPTURES, RigRepository


WINDOW_SECONDS = 10
LOG = get_logger(__name__)


def request_level(root, capture, master_index, directory):
    """Keep the Orbbec SDK out of the stereo solver and share the job's cancellation group."""
    path = directory / "level.json"
    command = orbbec_command("pdse.runtime.rig_level") + [
        "--root", str(root.resolve()), "--capture-id", capture["id"],
        "--master-index", str(master_index), "--output", str(path.absolute())]
    try:
        subprocess.run(command, env=worker_environment(), check=True, timeout=30)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
            raise ValueError("Invalid level worker output")
        return validate_level(json.loads(path.read_text(encoding="utf-8")), capture)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        LOG.warning("Saving stereo calibration without a horizontal reference: %s", error)
        return None
    finally:
        path.unlink(missing_ok=True)


def measure_level(capture, master_index, *, solver=None, clock=time.monotonic):
    """Use the same stationary IMU and depth-plane checks as single-camera calibration."""
    solver = solver or FloorSolver()
    settings = capture["settings"]
    config = CameraConfig(device_index=master_index, serial_number=capture["serial_a"],
                          color_resolution=settings["color"], depth_mode=settings["depth"],
                          fps=settings["fps"], timeout_ms=20)
    samples, clouds = [], deque(maxlen=32)
    with create_camera(config) as camera:
        identity = {"serial_a": camera.serial_number, "calibration_a": camera.calibration.identifier}
        if any(capture[key] != value for key, value in identity.items()):
            raise ValueError("Master camera or factory calibration differs from the board sequence")
        metadata = camera.start_imu()
        if metadata["serial_number"] != identity["serial_a"]:
            raise ValueError("IMU does not belong to the master camera")
        started = last_imu = now = clock()
        depth_available = True
        while now - started < WINDOW_SECONDS:
            try:
                frame = camera.read()
            except TimeoutError:
                frame = None
            batch = camera.read_imu()
            now = clock()
            if batch:
                last_imu = now
                samples.extend(batch)
                if len(samples) > 40000:
                    raise RuntimeError("IMU samples exceeded the bounded calibration window")
            if now - last_imu > 3:
                raise RuntimeError("Master IMU stream stopped")
            if depth_available and frame is not None and frame.depth is not None and (
                    not clouds or frame.depth.timestamp_usec - clouds[-1]["timestamp_usec"] >= 250000):
                try:
                    cloud = camera.point_cloud()
                    if cloud["timestamp_usec"] == frame.depth.timestamp_usec:
                        clouds.append(cloud)
                except (OSError, RuntimeError, ValueError) as error:
                    LOG.warning("Master depth projection unavailable: %s", error)
                    depth_available = False
                    clouds.clear()
    # Release the device before running the CPU solver or restarting preview.
    result = solver.solve(samples, list(clouds), metadata["accel_to_depth_rotation"], now - last_imu)
    return level_from_result(result, identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--capture-id", required=True)
    parser.add_argument("--master-index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    capture = RigRepository(args.root).read(CAPTURES, args.capture_id)
    result = measure_level(capture, args.master_index)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
