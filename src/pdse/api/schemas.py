"""HTTP request settings; model paths remain server-controlled."""

from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional

from pdse.inputs.cameras.config import CameraConfig, RigCaptureConfig
from pdse.types.config import DEFAULT_SKEL_FIT_STRATEGY, SKELFitStrategy, SKELGender, SKELVersion
from pdse.utils.constants.fusion_configs import DEFAULT_FUSION_STRATEGY, FusionStrategy


class FileAction(BaseModel):
    path: str


class AnalysisRequest(BaseModel):
    path: str
    masks_path: str
    keypoints_path: str


class SkeletonRequest(BaseModel, extra="forbid"):
    path: str = Field(min_length=1)
    keypoints_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    frame_id: int = Field(strict=True, ge=0)
    body_id: int = Field(strict=True, ge=0, lt=0xffffffff)
    gender: SKELGender
    version: SKELVersion
    fit_strategy: SKELFitStrategy = DEFAULT_SKEL_FIT_STRATEGY


class InferenceRequest(BaseModel):
    path: str
    device: Literal["cpu", "cuda"] = "cuda"
    gpu_index: int = Field(default=0, ge=0)
    timeout_ms: int = Field(default=60000, ge=1000)
    max_frames: int = Field(default=0, ge=0)
    fusion_strategy: FusionStrategy = DEFAULT_FUSION_STRATEGY


class RecordingRequest(BaseModel):
    name: str = Field(default="femto-bolt", min_length=1, max_length=100)
    duration: int = Field(default=20, ge=1, le=3600)
    color: Literal["720p", "1080p"] = "720p"
    depth: Literal["NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED"] = "NFOV_UNBINNED"
    fps: Literal[5, 15, 30] = 15

    @model_validator(mode="after")
    def validate_capture_settings(self):
        CameraConfig(color_resolution=self.color, depth_mode=self.depth, fps=self.fps)
        return self


class PhotoRequest(BaseModel):
    name: str = Field(default="femto-bolt", min_length=1, max_length=100)
    delay: int = Field(default=0, ge=0, le=300)
    count: int = Field(default=1, ge=1, le=1000)
    color: Literal["720p", "1080p"] = "720p"
    depth: Literal["NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED"] = "NFOV_UNBINNED"


class RigCameraSettings(BaseModel, extra="forbid", strict=True):
    color: Literal["720p", "1080p"] = "1080p"
    depth: Literal["NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_2X2BINNED", "WFOV_UNBINNED"] = "NFOV_UNBINNED"
    fps: Literal[5, 15, 30] = 15
    master_index: int = RigCaptureConfig.master_index
    subordinate_index: int = RigCaptureConfig.subordinate_index
    master_serial: Optional[str] = None
    subordinate_serial: Optional[str] = None
    offset_us: int = RigCaptureConfig.offset_us
    tolerance_us: int = RigCaptureConfig.tolerance_us
    exposure_us: int = RigCaptureConfig.exposure_us

    @model_validator(mode="after")
    def validate_rig(self):
        if self.model_fields_set & {"master_serial", "subordinate_serial"} and (
                self.master_serial is None or self.subordinate_serial is None):
            raise ValueError("Provide both camera serial numbers or omit both")
        rig = RigCaptureConfig(self.master_index, self.subordinate_index, self.offset_us,
                               self.tolerance_us, self.exposure_us, master_serial=self.master_serial,
                               subordinate_serial=self.subordinate_serial)
        rig.cameras(CameraConfig(color_resolution=self.color, depth_mode=self.depth, fps=self.fps))
        return self


class RigPreviewRequest(RigCameraSettings):
    calibration_id: Optional[str] = Field(default=None, pattern="^[0-9a-f]{32}$")


class RigSequenceRequest(BaseModel, extra="forbid", strict=True):
    name: str = Field(default="dual", min_length=1, max_length=100, pattern=r"\S")
    count: int = Field(default=12, ge=1, le=1000)
    delay: int = Field(default=2, ge=0, le=300)


class RigCaptureRequest(RigCameraSettings, RigSequenceRequest):
    """Capture raw board pairs independently of any previous extrinsics."""


class RigMediaRequest(RigCameraSettings):
    """Pin both devices selected by the operator, even after USB re-enumeration."""

    master_serial: str
    subordinate_serial: str
    name: str = Field(default="femto-bolt", min_length=1, max_length=100, pattern=r"\S")


class RigRecordingRequest(RigMediaRequest):
    duration: int = Field(default=20, ge=1, le=3600)


class RigPhotoRequest(RigMediaRequest):
    count: int = Field(default=1, ge=1, le=1000)
    delay: int = Field(default=0, ge=0, le=300)


class RigCalibrationRequest(BaseModel, extra="forbid", strict=True):
    capture_id: str = Field(pattern="^[0-9a-f]{32}$")
    square_mm: float = Field(default=35.0, ge=5, le=200)
    master_index: Optional[int] = Field(default=None, ge=0, le=255)


class RigOverlapRequest(BaseModel, extra="forbid", strict=True):
    capture_id: str = Field(pattern="^[0-9a-f]{32}$")
    calibration_id: str = Field(pattern="^[0-9a-f]{32}$")
    pair_index: int = Field(ge=1, le=1000)
