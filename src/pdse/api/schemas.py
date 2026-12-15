"""HTTP request settings; model paths remain server-controlled."""

from pydantic import BaseModel, Field, model_validator
from typing import Literal

from pdse.inputs.cameras.config import CameraConfig
from pdse.types.config import SKELGender, SKELVersion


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


class InferenceRequest(BaseModel):
    path: str
    device: Literal["cpu", "cuda"] = "cuda"
    gpu_index: int = Field(default=0, ge=0)
    timeout_ms: int = Field(default=60000, ge=1000)
    max_frames: int = Field(default=0, ge=0)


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
