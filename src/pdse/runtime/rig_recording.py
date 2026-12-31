"""Orbbec worker for two native MKV streams with a shared, strict pair index."""

from contextlib import ExitStack
import time

from pdse.inputs.cameras.factory import create_camera
from pdse.inputs.cameras.rig import synchronized_pairs
from pdse.runtime.rig_preview import RigPreview
from pdse.utils.storage.rig_recordings import RecordingIndex


class _RecordingWindow:
    """Let the pair matcher check wall time even while one camera is timing out."""

    def __init__(self, stop, clock, duration):
        self.stop = stop
        self.clock = clock
        self.deadline = clock() + duration

    def is_set(self):
        return self.stop.is_set() or self.clock() >= self.deadline


def record_pair_video(config, rig, output, preview, duration, stop, clock=time.monotonic):
    """Arm both native writers before the first read. Index only synchronized captures."""
    if type(duration) is not int or not 1 <= duration <= 3600:
        raise ValueError("Recording duration must be 1–3600 seconds")
    window = _RecordingWindow(stop, clock, duration)
    master, subordinate = rig.cameras(config)
    if window.is_set():
        return 0
    with create_camera(subordinate) as b, create_camera(master) as a:
        rig.check_serials(a.serial_number, b.serial_number)
        if window.is_set():
            return 0
        cameras = ((a.serial_number, a.calibration), (b.serial_number, b.calibration))
        index = RecordingIndex(output, cameras, rig, config.fps)
        # Flush both streams even if the second writer or either flush fails.
        # Only a clean exit from the writer stack allows the index to be finalized.
        with index, RigPreview(preview, cameras, rig=rig) as display, ExitStack() as writers:
            for side, camera in (("b", b), ("a", a)):
                camera.start_recording(output / (side + ".mkv"))
                writers.callback(camera.stop_recording)
            for first, second, skew in synchronized_pairs(a, b, rig, window, clock, fps=config.fps):
                index.append(first, second, skew)
                display.publish((first, second), skew, clock())
                if index.count == 1 or index.count % config.fps == 0:
                    print("Processed {} captures".format(index.count), flush=True)
    print("Processed {} captures".format(index.count), flush=True)
    return index.count
