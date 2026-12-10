"""The input interface shared by recording playback and camera acquisition."""

from typing import Optional, Protocol

from pdse.types.calibration import Calibration
from pdse.types.frames import RGBDFrame


class FrameInput(Protocol):
    @property
    def calibration(self) -> Calibration:
        ...

    def read(self) -> Optional[RGBDFrame]:
        """Return an owned frame, or None at recording EOF; timeouts raise."""
        ...

    def close(self) -> None:
        ...
