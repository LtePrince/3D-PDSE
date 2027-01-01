"""Local FastAPI boundary for filesystem resources and serialized SDK jobs."""

from contextlib import asynccontextmanager
import asyncio
import hashlib
import json
import os
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
from typing import Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from pdse.analysis.posture import analyze_posture
from pdse.api.rigs import rig_routes
from pdse.api.schemas import AnalysisRequest, FileAction, InferenceRequest, RecordingRequest, PhotoRequest, SkeletonRequest
from pdse.inputs.preview import read_rgb_preview
from pdse.inputs.rig import master_rgb_source, rig_input
from pdse.runtime.jobs import JobManager
from pdse.runtime.skeleton_preview import preview_clouds
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.storage.calibrations import list_calibrations
from pdse.utils.storage.library import ResourceLibrary
from pdse.utils.storage.mask_resources import MAX_MASK_BYTES, import_mask_archive, mask_archive
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE
from pdse.utils.storage.photos import MAX_PHOTO_BYTES, import_photo_archive, photo_archive, read_photo
from pdse.utils.storage.rig_resources import rig_archive
from pdse.utils.storage.rigs import media_collection
from pdse.utils.storage.analyses import artifact_path, read_manifest
from pdse.utils.storage.skel_models import available_templates
from pdse.utils.storage.skeleton import list_skeletons, read_skeleton_by_id, skeleton_artifact


def create_app(base_dir=None, allowed_roots=None, manager=None, origins=None, max_upload_bytes=8 * 1024 ** 3):
    # Resolve relative resource paths from this checkout, never the shell working directory.
    base = Path(base_dir or os.environ.get("PDSE_BASE_DIR") or Path(__file__).resolve().parents[3]).resolve()
    roots = allowed_roots or [base.parent]
    jobs = manager or JobManager(os.environ.get("PDSE_MODEL_PATH", "/usr/bin/dnn_model_2_0_op11.onnx"))
    libraries = {}
    library_lock = threading.Lock()
    # A cancelled browser request can leave an SDK playback read in progress.
    recording_previews = threading.BoundedSemaphore(2)

    def library(directory):
        path = Path(directory).expanduser()
        path = (base / path).resolve() if not path.is_absolute() else path.resolve()
        with library_lock:
            if str(path) not in libraries:
                libraries[str(path)] = ResourceLibrary(path, roots)
            return libraries[str(path)]

    @asynccontextmanager
    async def lifespan(app):
        library("outputs")
        yield
        jobs.close()

    app = FastAPI(title="3D-PDSE local service", lifespan=lifespan)
    app.include_router(rig_routes(library, jobs))
    allowed_origins = origins or ["http://localhost:3000", "http://127.0.0.1:3000"]
    app.add_middleware(CORSMiddleware, allow_origins=allowed_origins,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def origin_guard(request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in allowed_origins:
            return JSONResponse({"detail": "Origin is not allowed"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(FileNotFoundError)
    async def not_found(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(SkeletonFitError)
    async def skeleton_error(request, error):
        status = 409 if error.code in ("input_changed", "model_unavailable") else 400
        return JSONResponse({"detail": error.message, "code": error.code, "details": error.details}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def request_error(request, error):
        if (request.url.path.startswith(("/api/v1/jobs/rig-", "/api/v1/rigs/"))
                or request.url.path.endswith("/rig-capture")
                or request.url.path in ("/api/v1/jobs/skeleton", "/api/v1/skeletons", "/api/v1/skeletons/file",
                                        "/api/v1/skeletons/point-cloud", "/api/v1/analyses/posture")):
            first = error.errors()[0]
            message = "{}: {}".format(".".join(map(str, first["loc"])), first["msg"])
            return JSONResponse({"detail": message, "code": "invalid_request"}, status_code=422)
        return await request_validation_exception_handler(request, error)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(FileExistsError)
    async def duplicate(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(PermissionError)
    async def permission(request, error):
        return JSONResponse({"detail": "Service filesystem permission denied: {}".format(error)}, status_code=403)

    @app.exception_handler(RuntimeError)
    async def conflict(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/api/v1/capabilities")
    def capabilities():
        return {"service": "3D-PDSE", "default_directory": "outputs", "base_directory": str(base),
                "inference_ready": jobs.model_path.is_file(), "recording_ready": jobs.camera_library.is_file(),
                "inputs": ["k4a_rgbd_mkv", "rgbd_photo", "rig_recording", "rig_photo"], "devices": ["cpu", "cuda"],
                "skeleton": {"device": "cuda", "templates": available_templates()}}

    @app.get("/api/v1/resources")
    def resources(directory: str = "outputs"):
        store = library(directory)
        return {"directory": str(store.root), "items": store.list()}

    @app.get("/api/v1/calibrations")
    def calibrations(directory: str = "outputs"):
        store = library(directory)
        return JSONResponse({"items": list_calibrations(store.root / "calibrations")},
                            headers={"Cache-Control": "no-store"})

    def analysis_directory(store, path):
        original = Path(path).expanduser()
        if original.is_symlink():
            raise ValueError("Analysis directory must not be a symlink")
        resolved = original.resolve(strict=True)
        if resolved.parent != store.root / "analyses":
            raise ValueError("Select a run inside this resource directory's analyses folder")
        return resolved

    @app.get("/api/v1/analyses")
    def analyses(directory: str = "outputs", source_path: str = "", masks_path: str = "", keypoints_path: str = ""):
        store = library(directory)
        items = []
        for path in (store.root / "analyses").iterdir():
            if path.is_symlink() or not path.is_dir() or path.name.startswith("."):
                continue
            try:
                item = read_manifest(path)
                inputs = item["inputs"]
                if all(not value or inputs[key] == value for key, value in (
                        ("source", source_path), ("masks", masks_path), ("keypoints", keypoints_path))):
                    items.append({**item, "path": str(path)})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return JSONResponse({"items": sorted(items, key=lambda item: (-item["created"], item["id"]))},
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/analyses/file")
    def analysis_file(path: str, artifact: str = "manifest.json", directory: str = "outputs"):
        store = library(directory)
        source = artifact_path(analysis_directory(store, path), artifact)
        return FileResponse(source, media_type="application/json", filename=source.name,
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/analyses/posture")
    def posture(skeleton_id: str, directory: str = "outputs"):
        fit = read_skeleton_by_id(library(directory).folder("skeletons"), skeleton_id)
        return JSONResponse({**analyze_posture(fit), "skeleton_id": skeleton_id},
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/jobs/analysis", status_code=202)
    def start_analysis(settings: AnalysisRequest, directory: str = "outputs"):
        store = library(directory)
        return jobs.create(store, "analysis", source=store.validate_path(settings.path),
                           masks_path=settings.masks_path, keypoints_path=settings.keypoints_path)

    @app.post("/api/v1/jobs/skeleton", status_code=202)
    def start_skeleton(settings: SkeletonRequest, directory: str = "outputs"):
        store = library(directory)
        return jobs.create(store, "skeleton", source=store.root / settings.path,
                           **settings.model_dump(exclude={"path"}))

    @app.get("/api/v1/skeletons")
    def skeletons(directory: str = "outputs", keypoints_sha256: Optional[str] = Query(None, pattern="^[0-9a-f]{64}$"),
                  frame_id: Optional[int] = Query(None, ge=0), body_id: Optional[int] = Query(None, ge=0, lt=0xffffffff)):
        runs = list_skeletons(library(directory).folder("skeletons"), keypoints_sha256=keypoints_sha256,
                              frame_id=frame_id, body_id=body_id)
        return JSONResponse({"items": runs}, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/skeletons/point-cloud")
    def point_cloud(path: str, keypoints_sha256: str = Query(..., pattern="^[0-9a-f]{64}$"),
                    frame_id: int = Query(..., ge=0), body_id: int = Query(..., ge=0, lt=0xffffffff),
                    directory: str = "outputs"):
        with recording_previews:
            result = preview_clouds(library(directory), path, keypoints_sha256, frame_id, body_id)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/skeletons/file")
    def skeleton_file(id: str, artifact: str = "result.json", directory: str = "outputs"):
        path = skeleton_artifact(library(directory).folder("skeletons"), id, artifact)
        return FileResponse(path, media_type="application/json" if artifact == "result.json" else "model/obj",
                            filename=artifact, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/resources/inspect")
    def inspect(path: str, directory: str = "outputs"):
        return library(directory).inspect(path)

    @app.get("/api/v1/resources/photo/preview")
    def photo_preview(path: str, directory: str = "outputs"):
        source = library(directory).validate_path(path, allow_dual=True)
        if media_collection(source):
            source = master_rgb_source(source)
        frame, _ = read_photo(source)
        return Response(frame.color.data, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/resources/rgb/preview")
    def rgb_preview(path: str = Query(..., min_length=1), frame_id: int = Query(..., ge=0, lt=2 ** 63),
                    timestamp_usec: int = Query(..., ge=0, lt=2 ** 63),
                    camera_calibration_id: str = Query(..., pattern="^[0-9a-f]{64}$"), directory: str = "outputs"):
        store = library(directory)
        source = store.validate_path(store.root / path, allow_dual=True)
        if media_collection(source):
            source = master_rgb_source(source, frame_id)
        recording = source.is_file() and source.suffix.lower() == ".mkv"
        if recording and not recording_previews.acquire(blocking=False):
            raise HTTPException(429, "Recording previews are busy. Retry shortly.")
        try:
            data = read_rgb_preview(source, frame_id=frame_id, timestamp_usec=timestamp_usec,
                                    camera_calibration_id=camera_calibration_id)
        except RuntimeError as error:
            raise HTTPException(503, "RGB playback unavailable: {}".format(error)) from error
        finally:
            if recording:
                recording_previews.release()
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/resources/file")
    def file(path: str, directory: str = "outputs", fingerprint: str = ""):
        store = library(directory)
        source = store.validate_path(store.root / path if fingerprint else path, allow_dual=not fingerprint)
        if fingerprint:
            if fingerprint != "sha256" or not source.is_file() or source.suffix.lower() != ".json":
                raise ValueError("SHA256 fingerprints are supported only for keypoint JSON")
            raw, _ = store.json_snapshot(source)
            return Response(raw, media_type="application/json",
                            headers={"Cache-Control": "no-store", "ETag": '"' + hashlib.sha256(raw).hexdigest() + '"'})
        if source.is_dir():
            if media_collection(source):
                return StreamingResponse(rig_archive(source), media_type="application/zip",
                                         headers={"Content-Disposition": "attachment; filename*=UTF-8''{}".format(
                                             quote(source.name + ".zip"))})
            if store.inspect(source)["kind"] == "masks":
                archive = mask_archive(source)
                def chunks():
                    try:
                        while True:
                            block = archive.read(128 * 1024)
                            if not block:
                                break
                            yield block
                    finally:
                        archive.close()
                return StreamingResponse(chunks(), media_type="application/zip",
                                         background=BackgroundTask(archive.close),
                                         headers={"Content-Disposition": "attachment; filename*=UTF-8''{}".format(
                                             quote(source.name + ".zip"))})
            return Response(photo_archive(source), media_type="application/zip",
                            headers={"Content-Disposition": "attachment; filename*=UTF-8''{}".format(
                                quote(source.name + ".zip"))})
        # FileResponse streams large MKVs rather than loading them into memory.
        return FileResponse(source, filename=source.name, media_type="application/json" if source.suffix.lower() == ".json" else "video/x-matroska")

    @app.delete("/api/v1/resources/file")
    def delete(action: FileAction, directory: str = "outputs"):
        store = library(directory)
        source = store.validate_path(action.path, allow_dual=True)
        with jobs.lock:
            if jobs.busy(source):
                raise RuntimeError("This file is in use by an active job")
            store.delete(source)
        return {"deleted": str(source)}

    @app.post("/api/v1/resources/upload", status_code=201)
    async def upload(request: Request, filename: str, directory: str = "outputs", resource_kind: str = ""):
        store = library(directory)
        suffix = Path(filename).suffix.lower()
        if resource_kind not in ("", "masks") or (resource_kind == "masks" and suffix != ".zip"):
            raise HTTPException(400, "Masks uploads require one complete folder archive")
        if suffix not in (".json", ".mkv", ".zip"):
            raise HTTPException(400, "Only JSON, RGBD MKV and photo-group ZIP uploads are supported")
        limit = min(max_upload_bytes, 50 * 1024 ** 2) if suffix == ".json" else max_upload_bytes
        if suffix == ".zip":
            limit = min(limit, MAX_MASK_BYTES + 16 * 1024 ** 2 if resource_kind == "masks" else MAX_PHOTO_BYTES + 2 * 1024 ** 2)
        declared = request.headers.get("content-length")
        if declared and int(declared) > limit:
            raise HTTPException(413, "Upload exceeds {} MB".format(limit // 1024 ** 2))
        kind = "masks" if resource_kind == "masks" else "photo" if suffix == ".zip" else "json" if suffix == ".json" else "video"
        destination = store.destination(Path(filename).stem if kind == "photo" else filename, kind)
        temporary = destination.with_name("." + destination.name + ".upload")
        count = 0
        try:
            with temporary.open("xb") as stream:
                async for chunk in request.stream():
                    count += len(chunk)
                    if count > limit:
                        raise HTTPException(413, "Upload size limit exceeded")
                    stream.write(chunk)
            if not count:
                raise ValueError("The uploaded file is empty")
            if suffix == ".zip":
                with TemporaryDirectory(prefix=kind + "-upload-", dir=store.root / ".jobs") as staging:
                    group = Path(staging) / kind
                    (import_mask_archive if kind == "masks" else import_photo_archive)(temporary, group)
                    if await request.is_disconnected():
                        raise HTTPException(499, "Upload disconnected")
                    if destination.exists():
                        raise FileExistsError(destination)
                    group.rename(destination)
                return store.inspect(destination)
            if suffix == ".json":
                store.read_json(temporary)
            else:
                with temporary.open("rb") as stream:
                    if stream.read(4) != b"\x1a\x45\xdf\xa3":
                        raise ValueError("The uploaded file is not an MKV container")
            if await request.is_disconnected():
                raise HTTPException(499, "Upload disconnected")
            temporary.chmod(OUTPUT_FILE_MODE)
            os.link(temporary, destination)
            return store.inspect(destination)
        finally:
            temporary.unlink(missing_ok=True)

    @app.get("/api/v1/jobs")
    def list_jobs():
        return jobs.list()

    @app.get("/api/v1/jobs/events")
    def job_events(request: Request):
        # Capture the baseline before response headers/open; changes during the
        # client's initial GET cannot fall into a subscription gap.
        baseline = jobs.event_snapshot()

        async def events():
            revision, finished = baseline["revision"], baseline["finished_revision"]
            yield "retry: 15000\n\n"
            while not await request.is_disconnected():
                snapshot = await asyncio.get_running_loop().run_in_executor(
                    None, jobs.wait_for_change, revision)
                if snapshot is None:
                    return
                if snapshot["revision"] == revision:
                    yield ": keepalive\n\n"
                    continue
                event = "jobs-finished" if snapshot["finished_revision"] > finished else "job-update"
                data = snapshot["job"] if event == "job-update" else snapshot["finished_revision"]
                yield "event: {}\ndata: {}\n\n".format(event, json.dumps(data))
                revision, finished = snapshot["revision"], snapshot["finished_revision"]

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/v1/jobs/inference", status_code=202)
    def inference(action: InferenceRequest, directory: str = "outputs"):
        store = library(directory)
        source = store.validate_path(action.path, allow_dual=True)
        if media_collection(source):
            rig_input(source)
        elif source.is_dir() and store.inspect(source)["kind"] == "photo":
            read_photo(source)  # Complete buffers and calibration are checked before starting a job.
        elif not source.is_file() or source.suffix.lower() != ".mkv":
            raise ValueError("Inference requires an RGBD photo folder or MKV recording")
        options = action.model_dump()
        options.pop("path")
        return jobs.create(store, "inference", source=source, **options)

    @app.post("/api/v1/jobs/recording", status_code=202)
    def recording(action: RecordingRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "recording", **action.model_dump())

    @app.post("/api/v1/jobs/photo", status_code=202)
    def photo(action: PhotoRequest, directory: str = "outputs"):
        return jobs.create(library(directory), "photo", **action.model_dump())

    @app.post("/api/v1/jobs/calibration", status_code=202)
    def calibration(directory: str = "outputs"):
        return jobs.create(library(directory), "calibration", duration=600)

    @app.get("/api/v1/jobs/{job_id}/calibration")
    def calibration_state(job_id: str):
        return JSONResponse(jobs.calibration_snapshot(job_id), headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/jobs/{job_id}/calibrate", status_code=202)
    def calibrate(job_id: str):
        return jobs.calibrate(job_id)

    @app.get("/api/v1/jobs/{job_id}/calibration/result")
    def calibration_result(job_id: str):
        return JSONResponse(jobs.calibration_result(job_id), headers={
            "Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="floor-calibration.json"'})

    @app.get("/api/v1/jobs/{job_id}/calibration/events")
    def calibration_events(job_id: str, request: Request):
        baseline = jobs.calibration_snapshot(job_id)

        async def events():
            snapshot, previous = baseline, None
            yield "retry: 2000\n\n"
            while snapshot is not None and not await request.is_disconnected():
                identity = (snapshot["revision"], snapshot["status"], snapshot["job_status"])
                if identity != previous:
                    yield "event: calibration-update\ndata: {}\n\n".format(json.dumps(snapshot))
                    previous = identity
                else:
                    yield ": keepalive\n\n"
                if snapshot["job_status"] not in ("running", "stopping"):
                    return
                snapshot = await asyncio.get_running_loop().run_in_executor(
                    None, jobs.wait_for_calibration, job_id, snapshot["revision"])

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str):
        return jobs.get(job_id)

    @app.get("/api/v1/jobs/{job_id}/preview")
    def preview(job_id: str, camera: Literal["a", "b"] = "a"):
        data = jobs.preview(job_id) if camera == "a" else jobs.preview(job_id, camera)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/jobs/{job_id}/stop")
    def stop(job_id: str):
        return jobs.stop(job_id)

    return app
