"""Settings for keypoint inference and single-frame skeletal estimation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, get_args

from pdse.utils.constants.fusion_configs import DEFAULT_FUSION_STRATEGY, FUSION_STRATEGIES, FusionStrategy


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
    fusion_strategy: FusionStrategy = DEFAULT_FUSION_STRATEGY

    def __post_init__(self) -> None:
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if self.fusion_strategy not in FUSION_STRATEGIES:
            raise ValueError("Unsupported fusion strategy: " + str(self.fusion_strategy))


SKELGender = Literal["female", "male"]
SKELVersion = Literal["1.1.1", "3.0.2"]
SKELFitStrategy = Literal["keypoints", "local_point_cloud"]
SKEL_GENDERS = get_args(SKELGender)
SKEL_VERSIONS = get_args(SKELVersion)
SKEL_FIT_STRATEGIES = get_args(SKELFitStrategy)
DEFAULT_SKEL_FIT_STRATEGY: SKELFitStrategy = "keypoints"


@dataclass(frozen=True)
class SKELConfig:
    model_dir: Path
    gender: SKELGender
    version: SKELVersion

    def __post_init__(self) -> None:
        if self.gender not in SKEL_GENDERS:
            raise ValueError("Unsupported SKEL gender: " + str(self.gender))
        if self.version not in SKEL_VERSIONS:
            raise ValueError("Unsupported SKEL version: " + str(self.version))

    @property
    def loader_version(self) -> Optional[str]:
        # SKEL identifies its original, unversioned files by passing None.
        return None if self.version == "1.1.1" else self.version

    @property
    def weights_path(self) -> Path:
        suffix = "_v" + self.loader_version if self.loader_version else ""
        return self.model_dir / f"skel_{self.gender}{suffix}.pkl"
