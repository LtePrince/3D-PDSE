"""Explicit capture settings for the implemented Femto Bolt input."""

from dataclasses import dataclass, replace
import re
from typing import Optional


@dataclass(frozen=True)
class CameraConfig:
    driver: str = "femto_bolt"
    device_index: int = 0
    serial_number: Optional[str] = None
    mode: str = "rgbd"
    color_resolution: str = "720p"
    depth_mode: str = "NFOV_UNBINNED"
    fps: int = 15
    timeout_ms: int = 5000
    wired_sync_mode: str = "standalone"
    subordinate_delay_off_master_usec: int = 0
    exposure_us: Optional[int] = None

    def __post_init__(self) -> None:
        if self.driver != "femto_bolt":
            raise ValueError("Only the femto_bolt camera driver is implemented")
        if self.device_index < 0 or self.timeout_ms <= 0:
            raise ValueError("Device index must be nonnegative and timeout must be positive")
        if self.mode not in ("rgb", "rgbd"):
            raise ValueError("Camera mode must be rgb or rgbd")
        if self.color_resolution not in ("720p", "1080p"):
            raise ValueError("This minimal camera input supports 720p and 1080p color")
        if self.depth_mode not in ("NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED"):
            raise ValueError("Unsupported Femto Bolt depth mode")
        if self.fps not in (5, 15, 30):
            raise ValueError("Frame rate must be 5, 15 or 30")
        if self.mode == "rgbd" and self.depth_mode == "WFOV_UNBINNED" and self.fps == 30:
            raise ValueError("WFOV_UNBINNED supports only 5 or 15 FPS")
        if self.wired_sync_mode == "standalone":
            if self.subordinate_delay_off_master_usec or self.exposure_us is not None:
                raise ValueError("Rig timing settings require wired sync")
            return
        if self.wired_sync_mode not in ("master", "subordinate") or self.mode != "rgbd":
            raise ValueError("Wired sync requires a master or subordinate RGBD camera")
        _check_exposure(self.exposure_us)
        if self.wired_sync_mode == "subordinate":
            _check_int("subordinate delay", self.subordinate_delay_off_master_usec, 160, 1000)
        elif self.subordinate_delay_off_master_usec:
            raise ValueError("Only the subordinate camera can be delayed")


def _check_int(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("{} must be an integer in {}–{}".format(name, low, high))


def _check_exposure(value):
    _check_int("exposure_us", value, 500, 30000)
    # Wrapper 1.10.5 converts microseconds to integer 100-us camera units.
    if value % 100:
        raise ValueError("exposure_us must be a multiple of 100 microseconds")


def is_camera_serial(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value) is not None


@dataclass(frozen=True)
class RigCaptureConfig:
    """Timing and USB device assignments for two Femto Bolts on the same host."""

    master_index: int = 0
    subordinate_index: int = 1
    offset_us: int = 160
    tolerance_us: int = 1000
    exposure_us: int = 8000
    master_serial: Optional[str] = None
    subordinate_serial: Optional[str] = None

    def __post_init__(self):
        _check_int("master_index", self.master_index, 0, 255)
        _check_int("subordinate_index", self.subordinate_index, 0, 255)
        if self.master_index == self.subordinate_index:
            raise ValueError("Master and subordinate must use different device indices")
        if self.master_serial is not None or self.subordinate_serial is not None:
            if not is_camera_serial(self.master_serial) or not is_camera_serial(self.subordinate_serial):
                raise ValueError("Provide both valid camera serial numbers or omit both")
            if self.master_serial == self.subordinate_serial:
                raise ValueError("Master and subordinate must use different camera serial numbers")
        _check_int("offset_us", self.offset_us, 160, 1000)
        _check_int("tolerance_us", self.tolerance_us, 1, 5000)
        _check_exposure(self.exposure_us)

    def check_serials(self, master, subordinate):
        """Reject a stale USB enumeration before preview or publication."""
        if not is_camera_serial(master) or not is_camera_serial(subordinate) or master == subordinate:
            raise RuntimeError("Wired capture requires two different camera serial numbers. Rescan cameras.")
        if self.master_serial is not None and (master, subordinate) != (self.master_serial, self.subordinate_serial):
            raise RuntimeError("Camera indices no longer match the selected serial numbers. Rescan cameras.")

    def cameras(self, base: CameraConfig):
        if base.serial_number or base.wired_sync_mode != "standalone":
            raise ValueError("Rig requires common camera settings without a serial number or sync role")
        return (
            replace(base, device_index=self.master_index, serial_number=self.master_serial,
                    wired_sync_mode="master", exposure_us=self.exposure_us),
            replace(base, device_index=self.subordinate_index, serial_number=self.subordinate_serial,
                    wired_sync_mode="subordinate", exposure_us=self.exposure_us,
                    subordinate_delay_off_master_usec=self.offset_us),
        )
