"""Native playback ownership for a K4A-compatible recording."""

import os
from pathlib import Path

from pdse.utils.adapters.k4a._native import NativeLibrary, SourceAdapter


class Playback(SourceAdapter):
    def __init__(self, path: Path) -> None:
        native = NativeLibrary()
        super().__init__(native, native.lib.pdse_recording_open(os.fsencode(path)))
