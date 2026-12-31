"""HTTP adapter for the two-camera rig, using the service's library and job queue."""

from pathlib import Path
import sysconfig
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, Response

from pdse.api.schemas import (RigCalibrationRequest, RigCaptureRequest, RigOverlapRequest, RigPhotoRequest,
                              RigPreviewRequest, RigRecordingRequest, RigSequenceRequest)
from pdse.utils.storage.rigs import CALIBRATIONS, CAPTURES, PHOTOS


BOARD_FILENAME = "charuco-7x5-35mm.pdf"


def _board_path():
    # Editable installs use the checkout. Wheels install the PDF as shared data.
    path = Path(__file__).resolve().parents[3] / "tools" / BOARD_FILENAME
    if not path.is_file():
        path = Path(sysconfig.get_path("data")) / "share" / "pdse" / "tools" / BOARD_FILENAME
    if not path.is_file():
        raise FileNotFoundError("ChArUco board PDF is missing")
    return path


def rig_routes(library, jobs):
    router = APIRouter(prefix="/api/v1", tags=["Dual camera"])
    headers = {"Cache-Control": "no-store"}

    def repository(directory):
        return library(directory).rigs

    @router.get("/rigs/devices")
    def devices():
        return JSONResponse(jobs.camera_devices(), headers=headers)

    @router.get("/rigs")
    def history(directory: str = "outputs"):
        repo = repository(directory)
        return JSONResponse({"directory": str(repo.root.parent), **repo.list()}, headers=headers)

    @router.get("/rigs/board.pdf")
    def board():
        return FileResponse(_board_path(), media_type="application/pdf", filename=BOARD_FILENAME)

    def pair_preview(collection, key, index, camera, directory):
        repo = repository(directory)
        pair = repo.pair(repo.read(collection, key), index)
        frame, _ = pair[0 if camera == "a" else 1]
        return Response(frame.color.data, media_type="image/jpeg", headers=headers)

    @router.get("/rigs/captures/{key}/pairs/{index}/preview")
    def preview(key: str, index: int, camera: Literal["a", "b"], directory: str = "outputs"):
        return pair_preview(CAPTURES, key, index, camera, directory)

    @router.get("/rigs/photos/{key}/pairs/{index}/preview")
    def photo_preview(key: str, index: int, camera: Literal["a", "b"], directory: str = "outputs"):
        return pair_preview(PHOTOS, key, index, camera, directory)

    @router.get("/rigs/calibrations/{key}")
    def extrinsics(key: str, directory: str = "outputs"):
        data = repository(directory).read(CALIBRATIONS, key)
        return JSONResponse(data, headers={**headers, "Content-Disposition":
                            'attachment; filename="depth-b-to-a-{}.json"'.format(key)})

    @router.get("/rigs/overlaps/{key}")
    def overlap(key: str, directory: str = "outputs"):
        return JSONResponse(repository(directory).overlap(key), headers=headers)

    @router.post("/jobs/rig-preview", status_code=202)
    def start_preview(request: RigPreviewRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_preview", **request.model_dump(exclude_none=True))

    @router.get("/jobs/{job_id}/rig-preview", responses={204: {"description": "Waiting for a fresh RGB pair"}})
    def live_preview(job_id: str, include_rgb: bool = False):
        snapshot = jobs.rig_preview(job_id, include_rgb=include_rgb)
        if snapshot is None:
            return Response(status_code=204, headers=headers)
        return Response(snapshot, media_type="application/json", headers=headers)

    @router.post("/jobs/{job_id}/rig-capture", status_code=202)
    def capture_live(job_id: str, request: RigSequenceRequest, directory: str = "outputs"):
        return jobs.capture_rig(job_id, library(directory), **request.model_dump())

    @router.post("/jobs/rig-capture", status_code=202)
    def capture(request: RigCaptureRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_capture", **request.model_dump(exclude_none=True))

    @router.post("/jobs/rig-recording", status_code=202)
    def record(request: RigRecordingRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_recording", **request.model_dump())

    @router.post("/jobs/rig-photo", status_code=202)
    def photograph(request: RigPhotoRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_photo", **request.model_dump())

    @router.post("/jobs/rig-calibration", status_code=202)
    def calibrate(request: RigCalibrationRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_calibration", **request.model_dump(exclude_none=True))

    @router.post("/jobs/rig-overlap", status_code=202)
    def check(request: RigOverlapRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "rig_overlap", **request.model_dump())

    return router
