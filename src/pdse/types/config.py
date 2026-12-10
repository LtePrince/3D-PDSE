"""Settings used by the implemented K4ABT analysis path."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class K4ABTConfig:
    device: str = "cpu"
    model_path: Path = Path("/usr/bin/dnn_model_2_0_op11.onnx")
    gpu_device_id: int = 0
    timeout_ms: int = 60000

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("K4ABT device must be 'cpu' or 'cuda'")
        if self.gpu_device_id < 0 or self.timeout_ms <= 0:
            raise ValueError("GPU index must be nonnegative and timeout must be positive")


@dataclass(frozen=True)
class OfflineConfig:
    model: K4ABTConfig
    max_frames: Optional[int] = None
    overwrite: bool = False
    floor_calibration_dir: Optional[Path] = None
    masks_output: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
