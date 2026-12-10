"""Internal Orbbec worker: one camera supplies RGBD recording and RGB preview."""

import argparse
from pathlib import Path
import signal
import threading
import time

from pdse.inputs.cameras.config import CameraConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.utils.storage.photos import write_photo


def photograph(config, output, preview, delay, stop, count=1, warmup=2.0):
    """Keep one camera open and save complete captures at the requested interval."""
    if not 1 <= count <= 1000 or not 0 <= delay <= 300:
        raise ValueError("Photo count must be 1–1000 and interval 0–300 seconds")
    temporary = preview.with_suffix(".jpg.tmp")
    output.mkdir(mode=0o755)
    saved = 0
    try:
        with create_camera(config) as camera:
            started = time.monotonic()
            last_capture, last_preview = started, float("-inf")
            due = started + warmup + delay
            while not stop.is_set():
                try:
                    frame = camera.read()
                except TimeoutError:
                    if time.monotonic() - last_capture > 10:
                        raise RuntimeError("Camera delivered no capture for 10 seconds")
                    continue
                if frame is None:
                    raise RuntimeError("Camera capture ended unexpectedly")
                now = time.monotonic()
                last_capture = now
                if frame.color is not None and now - last_preview >= 0.2:
                    if frame.color.format != "MJPEG":
                        raise ValueError("Photo preview requires MJPEG camera output")
                    temporary.write_bytes(frame.color.data)
                    temporary.replace(preview)
                    last_preview = now
                if now < due:
                    continue
                if frame.color is None or frame.depth is None or frame.infrared is None:
                    if now > due + 10:
                        raise RuntimeError("Camera delivered no complete RGB/depth/IR capture")
                    continue
                if stop.is_set():
                    break
                write_photo(output / "{:04d}".format(saved + 1), frame, camera.calibration)
                saved += 1
                print("Processed {} captures".format(saved), flush=True)
                if saved == count:
                    return saved
                # Schedule from the actual capture, avoiding catch-up bursts after delays.
                due = now + delay
        raise InterruptedError("Photo sequence stopped")
    finally:
        temporary.unlink(missing_ok=True)
        if not any(output.iterdir()):
            output.rmdir()


def record(config, output, preview, duration, stop):
    """Write every SDK capture to MKV; publish only the latest RGB JPEG at 5 Hz."""
    started = time.monotonic()
    last_capture = started
    last_preview = float("-inf")
    temporary = preview.with_suffix(".jpg.tmp")
    count = 0
    try:
        with create_camera(config) as camera:
            camera.start_recording(output)
            try:
                while not stop.is_set() and time.monotonic() - started < duration:
                    try:
                        frame = camera.read()
                    except TimeoutError:
                        if time.monotonic() - last_capture > 10:
                            raise RuntimeError("Camera delivered no capture for 10 seconds")
                        continue
                    if frame is None:
                        raise RuntimeError("Camera capture ended unexpectedly")
                    now = time.monotonic()
                    last_capture = now
                    count += 1
                    if frame.color is not None and now - last_preview >= 0.2:
                        if frame.color.format != "MJPEG":
                            raise ValueError("Live RGB preview requires MJPEG camera output")
                        temporary.write_bytes(frame.color.data)
                        temporary.replace(preview)
                        last_preview = now
                    if count % 30 == 0:
                        print("Processed {} captures".format(count), flush=True)
            finally:
                # Flush errors must reach the parent; an unclosed file is never published.
                camera.stop_recording()
    finally:
        temporary.unlink(missing_ok=True)
    print("Processed {} captures".format(count), flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", action="store_true")
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--color", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--fps", required=True, type=int)
    args = parser.parse_args()
    stop = threading.Event()
    for value in (signal.SIGINT, signal.SIGTERM):
        signal.signal(value, lambda *_: stop.set())
    config = CameraConfig(color_resolution=args.color, depth_mode=args.depth,
                          fps=args.fps, timeout_ms=1000)
    if args.photo:
        if not 0 <= args.delay <= 300 or not 1 <= args.count <= 1000:
            parser.error("Photo interval must be 0–300 seconds and count 1–1000")
        try:
            photograph(config, args.output, args.preview, args.delay, stop, count=args.count)
        except InterruptedError:
            return
    else:
        record(config, args.output, args.preview, args.duration, stop)


if __name__ == "__main__":
    main()
