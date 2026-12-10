"""One Orbbec camera supplies live telemetry and bounded calibration windows."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import signal
import threading
import time

from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.utils.geometry.floor import FloorSolver, orientation
from pdse.utils.storage.calibrations import publish_snapshot, save_calibration


def run(config, snapshot, command, results, session_id, stop, duration=600, solver=None, clock=time.monotonic):
    solver = solver or FloorSolver()  # Fail before opening the camera if geometry is unavailable.
    started = clock()
    last_frame = started
    last_imu = started
    last_cloud = float("-inf")
    last_publish = float("-inf")
    current_imu, cloud = None, None
    attempt = {"id": None, "status": "idle", "elapsed_seconds": 0, "result": None}
    samples, frames = [], deque(maxlen=32)
    collecting_since, computing = None, None
    latest_saved = None
    with ThreadPoolExecutor(max_workers=1) as executor, create_camera(config) as camera:
        metadata = camera.start_imu()
        rotation = metadata["accel_to_depth_rotation"]
        last_frame = last_imu = clock()
        while not stop.is_set() and clock() - started < duration:
            now = clock()
            if command.is_file():
                request = json.loads(command.read_text())
                command.unlink()
                if collecting_since is None and computing is None:
                    attempt = {"id": request["id"], "status": "collecting", "elapsed_seconds": 0, "result": None}
                    collecting_since = now
                    samples, frames = [], deque(maxlen=32)
            try:
                frame = camera.read()
            except TimeoutError:
                frame = None
            if frame is not None:
                last_frame = clock()
            batch = camera.read_imu()
            if batch:
                last_imu = clock()
                current_imu = orientation(batch[-1], rotation)
                if collecting_since is not None:
                    samples.extend(batch)
                    if len(samples) > 40000:
                        raise RuntimeError("IMU samples exceeded the bounded calibration window")
            now = clock()
            if now - last_frame > 10 or now - last_imu > 3:
                raise RuntimeError("Camera depth or IMU stream stopped; check the camera connection")
            if frame is not None and now - last_cloud >= 0.2:
                cloud = camera.point_cloud()
                last_cloud = now
                if collecting_since is not None and (not frames or cloud["timestamp_usec"] - frames[-1]["timestamp_usec"] >= 250000):
                    frames.append(cloud)
            if collecting_since is not None:
                attempt["elapsed_seconds"] = round(now - collecting_since, 1)
                if now - collecting_since >= 10:
                    # Geometry owns immutable samples only; SDK calls stay on this thread.
                    computing = executor.submit(solver.solve, samples, list(frames), rotation, max(0, now - last_imu))
                    attempt.update(status="processing", elapsed_seconds=10)
                    collecting_since = None
                    samples, frames = [], deque(maxlen=32)
            if computing is not None and computing.done():
                try:
                    result = computing.result()
                    result.update(serial_number=metadata["serial_number"], session_id=session_id,
                                  attempt_id=attempt["id"], created=time.time(),
                                  capture_config={"color": config.color_resolution, "depth": config.depth_mode, "fps": config.fps})
                    attempt.update(status=result["status"], result=result)
                    if result["status"] == "accepted":
                        path = save_calibration(results, session_id, attempt["id"], result)
                        latest_saved = {"path": str(path), "result": result}
                except (ValueError, RuntimeError) as error:
                    attempt.update(status="rejected", result=None, error=str(error))
                computing = None
            now = clock()
            if cloud is not None and current_imu is not None and now - last_publish >= 0.2:
                # Fit with every sampled point; transmit a bounded display subset.
                points = cloud["points"]
                step = max(1, math.ceil(len(points) / 4000))
                saved = None
                if latest_saved is not None:
                    n = latest_saved["result"]["plane"]["n"]
                    down = current_imu["gravity_direction_depth"]
                    change = math.degrees(math.acos(max(-1, min(1, -sum(a * b for a, b in zip(n, down))))))
                    saved = {**latest_saved, "orientation_change_degrees": change, "orientation_matches": change <= 1}
                state = {"schema_version": "pdse.calibration-live.v1", "session_id": session_id,
                         "updated": time.time(), "serial_number": metadata["serial_number"],
                         "coordinate_system": "depth_camera", "position_unit": "mm",
                         "imu": current_imu, "imu_age_seconds": max(0, now - last_imu),
                         "cloud": {"timestamp_usec": cloud["timestamp_usec"], "points": points[::step],
                                   "source_points": len(points), "age_seconds": max(0, now - last_cloud)},
                         "calibration": attempt, "saved": saved}
                publish_snapshot(snapshot, state)
                last_publish = now
            if frame is not None:
                print("Processed {} captures".format(frame.frame_id + 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--command", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--duration", type=int, default=600)
    args = parser.parse_args()
    stop = threading.Event()
    for value in (signal.SIGINT, signal.SIGTERM):
        signal.signal(value, lambda *_: stop.set())
    run(CameraConfig(timeout_ms=10), args.snapshot, args.command, args.results, args.session_id, stop, args.duration)


if __name__ == "__main__":
    main()
