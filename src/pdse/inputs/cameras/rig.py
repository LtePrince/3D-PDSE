"""Bounded, timestamp-based pairing of two wired, same-host RGBD streams."""

import time

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.utils.processing.rig_timing import pair_skew


MAX_PREVIEW_HOLD_US = 1_000_000


def synchronized_pairs(master, subordinate, rig: RigCaptureConfig, stop, clock=time.monotonic, fps=15):
    """Drop the older of two mismatched captures. Never estimate a clock offset from frame IDs."""
    return _frames(master, subordinate, rig, stop, clock, fps, preview=False)


def preview_pairs(master, subordinate, rig: RigCaptureConfig, stop, clock=time.monotonic, fps=15):
    """Also expose unpaired images for RGB preview only, identified by a null skew."""
    return _frames(master, subordinate, rig, stop, clock, fps, preview=True)


def _frames(master, subordinate, rig, stop, clock, fps, preview):
    streams = (master, subordinate)
    pending = [None, None]
    last_depth = [None, None]
    retried = False
    deadline = clock() + 10
    diagnostic = "waiting for frames"
    while not stop.is_set():
        if clock() >= deadline:
            raise RuntimeError("No synchronized RGBD pair for 10 seconds ({}). "
                               "Check sync cables, roles and timestamps.".format(diagnostic))
        index = 0 if pending[0] is None else 1
        try:
            frame = streams[index].read()
        except TimeoutError:
            diagnostic = "camera {} timed out".format("AB"[index])
            continue
        if frame is None:
            raise RuntimeError("Camera {} stream ended unexpectedly".format("AB"[index]))
        if frame.depth is None or frame.color is None or frame.infrared is None:
            diagnostic = "camera {} incomplete capture".format("AB"[index])
            continue
        timestamp = frame.depth.timestamp_usec
        if frame.timestamp_usec != timestamp or frame.infrared.timestamp_usec != timestamp:
            raise RuntimeError("Camera {} depth/IR timestamp mismatch".format("AB"[index]))
        if last_depth[index] is not None and timestamp <= last_depth[index]:
            raise RuntimeError("Camera {} depth timestamp did not advance".format("AB"[index]))
        last_depth[index] = timestamp
        pending[index] = frame
        a, b = pending
        if a is None or b is None:
            continue
        depth_delta = b.timestamp_usec - a.timestamp_usec - rig.offset_us
        # For a missed frame, try the next sample from the lagging camera
        # before displaying a mismatch. Bound the retry so both images keep
        # refreshing even when the device clocks cannot be aligned.
        if (preview and not retried and abs(depth_delta) * fps >= 500000
                and abs(depth_delta) < MAX_PREVIEW_HOLD_US):
            pending[0 if depth_delta > 0 else 1] = None
            retried = True
            continue
        try:
            skew = pair_skew(a.timestamp_usec, b.timestamp_usec, a.color.timestamp_usec,
                             b.color.timestamp_usec, rig.offset_us, rig.tolerance_us, fps)
        except ValueError as error:
            diagnostic = str(error)
            skew = None
        if not stop.is_set() and (skew is not None or preview):
            yield a, b, skew
            deadline = clock() + 10
        # A displayed candidate consumes both frames, even in RGB-only mode.
        # Strict capture keeps the newer frame until it matches or times out.
        if not preview and abs(depth_delta) > rig.tolerance_us:
            pending[0 if depth_delta > 0 else 1] = None
        else:
            pending = [None, None]
            retried = False
