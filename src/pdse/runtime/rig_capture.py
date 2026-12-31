"""Orbbec worker for dual-camera preview, paired photos and synchronized recording."""

import argparse
import json
from pathlib import Path
import signal
import threading
import time

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.inputs.cameras.factory import create_camera
from pdse.inputs.cameras.rig import preview_pairs, synchronized_pairs
from pdse.runtime.rig_preview import RigPreview
from pdse.runtime.rig_recording import record_pair_video
from pdse.utils.storage.calibrations import publish_snapshot
from pdse.utils.storage.rig_pairs import write_pair


PREVIEW_SECONDS = 600


def _check_schedule(count, delay):
    if type(count) is not int or not 1 <= count <= 1000 or type(delay) is not int or not 0 <= delay <= 300:
        raise ValueError("Pair count must be 1–1000 and interval 0–300 seconds")


def _wait_for_capture(pairs, preview, command, expires, stop, clock):
    for frame_a, frame_b, skew in pairs:
        now = clock()
        if command.is_file():
            request = json.loads(command.read_text(encoding="utf-8"))
            command.unlink()
            _check_schedule(request["count"], request["delay"])
            return request["count"], request["delay"]
        if now >= expires:
            return None
        preview.publish((frame_a, frame_b), skew, now)
    if stop.is_set():
        raise InterruptedError("Camera preview stopped")
    raise RuntimeError("Camera preview ended unexpectedly")


def photograph_pairs(config, rig, output, preview, delay, stop, count=1, warmup=2.0, clock=time.monotonic,
                     *, live=False, extrinsics=None, rig_root=None):
    """Own the hardware once. Only strict pairs acquired after a request may be saved."""
    _check_schedule(count, delay)
    master, subordinate = rig.cameras(config)
    if stop.is_set():
        raise InterruptedError("Paired capture stopped")
    if live:
        publish_snapshot(preview.with_suffix(".live.json"), {"status": "starting"})
    # Arm the subordinate before the master emits its first sync pulse.
    with create_camera(subordinate) as b, create_camera(master) as a:
        rig.check_serials(a.serial_number, b.serial_number)
        cameras = ((a.serial_number, a.calibration), (b.serial_number, b.calibration))
        with RigPreview(preview, cameras, extrinsics, rig_root=rig_root, rig=rig) as display:
            started = clock()
            if live:
                schedule = _wait_for_capture(preview_pairs(a, b, rig, stop, clock, config.fps), display,
                                             preview.with_suffix(".capture.json"), started + PREVIEW_SECONDS, stop, clock)
                if schedule is None:
                    return 0
                count, delay = schedule
            due = max(started + warmup, clock()) + delay
            saved = 0
            for frame_a, frame_b, skew in synchronized_pairs(a, b, rig, stop, clock, fps=config.fps):
                now = clock()
                frames = (frame_a, frame_b)
                display.publish(frames, skew, now)
                if now < due or stop.is_set():
                    continue
                if saved == 0:
                    output.mkdir(mode=0o755)
                try:
                    write_pair(output, saved + 1, cameras, frames, rig, skew, config.fps)
                finally:
                    if not saved and not any(output.iterdir()):
                        output.rmdir()
                saved += 1
                print("Processed {} captures (depth skew {} us)".format(saved, skew), flush=True)
                if saved == count:
                    return saved
                due = now + delay
        raise InterruptedError("Paired capture stopped")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--duration", type=int, help="Record paired MKVs for this many wall-clock seconds")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--extrinsics", type=Path)
    calibration.add_argument("--rig-root", type=Path)
    parser.add_argument("--color", default="1080p")
    parser.add_argument("--depth", default="NFOV_UNBINNED")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--master-index", type=int, default=RigCaptureConfig.master_index)
    parser.add_argument("--subordinate-index", type=int, default=RigCaptureConfig.subordinate_index)
    parser.add_argument("--master-serial")
    parser.add_argument("--subordinate-serial")
    parser.add_argument("--offset-us", type=int, default=RigCaptureConfig.offset_us)
    parser.add_argument("--tolerance-us", type=int, default=RigCaptureConfig.tolerance_us)
    parser.add_argument("--exposure-us", type=int, default=RigCaptureConfig.exposure_us)
    args = parser.parse_args(argv)
    stop = threading.Event()
    for value in (signal.SIGINT, signal.SIGTERM):
        signal.signal(value, lambda *_: stop.set())
    config = CameraConfig(color_resolution=args.color, depth_mode=args.depth, fps=args.fps, timeout_ms=500)
    rig = RigCaptureConfig(args.master_index, args.subordinate_index, args.offset_us,
                           args.tolerance_us, args.exposure_us, master_serial=args.master_serial,
                           subordinate_serial=args.subordinate_serial)
    try:
        if args.duration is not None:
            record_pair_video(config, rig, args.output, args.preview, args.duration, stop)
        else:
            photograph_pairs(config, rig, args.output, args.preview, args.delay, stop, args.count,
                             live=args.live, extrinsics=args.extrinsics, rig_root=args.rig_root)
    except InterruptedError:
        if not stop.is_set():
            raise


if __name__ == "__main__":
    main()
