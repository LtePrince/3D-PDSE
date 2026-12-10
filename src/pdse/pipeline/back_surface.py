"""Reusable single-photo back-surface workflow; no frame selection or fusion."""

import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import zlib

from pdse.analysis.back_surface import PARAMETERS, back_cloud
from pdse.analysis.back_contours import extract_back_contours
from pdse.analysis.spinal_surface import (PARAMETERS as REFERENCE_PARAMETERS,
                                        spinal_surface_candidates, trace_spinal_surface_line)
from pdse.types.frames import Image
from pdse.utils.adapters.k4a.geometry import DepthProjector
from pdse.utils.geometry.surface import PARAMETERS as CONTOUR_PARAMETERS
from pdse.utils.storage.analyses import AnalysisRun
from pdse.utils.storage.calibrations import list_calibrations
from pdse.utils.storage.mask_resources import mask_group
from pdse.utils.storage.photos import photo_metadata, read_photo


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _floor_reference(keypoints, directory):
    reference = copy.deepcopy(keypoints.get("floor_calibration"))
    fallback = not reference
    if fallback:
        items = list_calibrations(directory)
        if not items:
            raise ValueError("An accepted floor calibration is required for photo analysis")
        reference = copy.deepcopy(items[0])
    try:
        result, plane = reference["result"], reference["result"]["plane"]
        n, p, d = plane["n"], plane["p"], plane["d"]
        if (result["schema_version"] != "pdse.floor-calibration.v1" or result["status"] != "accepted"
                or result["coordinate_system"] != "depth_camera" or result["position_unit"] != "mm"
                or not isinstance(reference.get("id"), str) or not reference["id"]
                or (reference.get("path") is not None and not isinstance(reference["path"], str))
                or not isinstance(result.get("serial_number"), str)
                or type(result.get("created")) not in (int, float) or not math.isfinite(result["created"])
                or len(n) != 3 or len(p) != 3 or plane["p_unit"] != "mm" or plane["d_unit"] != "mm"
                or not all(type(value) in (int, float) and math.isfinite(value) for value in [*n, *p, d])
                or abs(math.sqrt(sum(value * value for value in n)) - 1) > 1e-3
                or d <= 0 or abs(sum(a * b for a, b in zip(n, p)) + d) > 1e-3):
            raise ValueError("Invalid accepted floor calibration")
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid floor calibration reference") from error
    reference["selection"] = "latest_at_analysis" if fallback else "embedded_in_keypoints"
    reference["application"] = "floor_aligned_back_cloud"
    return reference, fallback


def prepare_photo_analysis(library, source, masks_path, keypoints_path):
    source = library.validate_path(source)
    masks_path = library.validate_path(masks_path)
    keypoints_path = library.validate_path(keypoints_path)
    if library.inspect(source)["kind"] != "photo" or library.inspect(masks_path)["kind"] != "masks" or keypoints_path.suffix.lower() != ".json":
        raise ValueError("Analysis requires an RGBD photo, masks folder and keypoint JSON")
    photo = photo_metadata(source)
    masks, _ = mask_group(masks_path)
    keypoints = library.read_json(keypoints_path)
    if masks.get("input_type") != "rgbd_photo" or keypoints.get("input_type") != "rgbd_photo":
        raise ValueError("Video analysis is not implemented; select photo inference resources")
    coordinates = keypoints.get("coordinates")
    if not isinstance(coordinates, dict) or coordinates.get("frame") != "depth_camera" or coordinates.get("unit") != "mm":
        raise ValueError("Keypoints must retain depth-camera coordinates in millimeters")
    for data in (masks, keypoints):
        if not isinstance(data.get("source_file"), str) or Path(data["source_file"]).name != source.name:
            raise ValueError("Masks/keypoints source does not match the selected photo")
    if not isinstance(masks.get("keypoints_file"), str) or Path(masks["keypoints_file"]).name != keypoints_path.name:
        raise ValueError("Selected masks and keypoints are from different inference runs")
    camera_id = photo["calibration"]["id"]
    keypoint_calibration = keypoints.get("calibration")
    if masks.get("camera_calibration_id") != camera_id or not isinstance(keypoint_calibration, dict) or keypoint_calibration.get("id") != camera_id:
        raise ValueError("Photo, masks and keypoints camera calibrations do not match")
    if len(masks["frames"]) != 1 or len(keypoints["frames"]) != 1:
        raise ValueError("A photo analysis requires exactly one corresponding inference frame")
    mask_frame, key_frame = masks["frames"][0], keypoints["frames"][0]
    if not isinstance(key_frame, dict):
        raise ValueError("Invalid keypoint photo frame")
    identity = (photo["frame_id"], photo["timestamp_usec"])
    if any((frame.get("frame_id"), frame.get("timestamp_usec")) != identity for frame in (mask_frame, key_frame)):
        raise ValueError("Photo/masks/keypoints frame IDs or timestamps do not match")
    if mask_frame["mask_status"] != "available":
        raise ValueError("No body mask is available for this photo")
    image, depth = mask_frame["mask"], photo["images"]["depth"]
    if (image["width"], image["height"]) != (depth["width"], depth["height"]):
        raise ValueError("Mask dimensions do not match photo depth")
    bodies = key_frame.get("bodies", [])
    if (not isinstance(bodies, list) or len(bodies) != 1 or not isinstance(bodies[0], dict)
            or type(bodies[0].get("body_id")) is not int or mask_frame["body_ids"] != [bodies[0]["body_id"]]):
        raise ValueError("Photo analysis currently requires one unambiguous tracked person")
    reference, fallback = _floor_reference(keypoints, library.root / "calibrations")
    return {"inputs": {"source": str(source), "masks": str(masks_path), "keypoints": str(keypoints_path),
                       "calibration": reference.get("path")},
            "fingerprints": {"photo_metadata_sha256": digest(source / "metadata.json"),
                             "keypoints_sha256": digest(keypoints_path), "masks_index_sha256": digest(masks_path / "index.json"),
                             "photo_images_sha256": {name: image["sha256"] for name, image in photo["images"].items()}},
            "frame_id": identity[0], "timestamp_usec": identity[1], "body_id": bodies[0]["body_id"],
            "camera_calibration_id": camera_id, "floor_calibration": reference,
            "parameters": {**PARAMETERS, **CONTOUR_PARAMETERS, **REFERENCE_PARAMETERS},
            "warnings": (["Using the latest saved floor reference because keypoints contain none; the camera pose must match."] if fallback else [])
                        + ["Floor alignment assumes the photo camera pose matches the saved calibration.",
                           "The visible back candidate may include clothing; no hidden surface is reconstructed."]}


def analyze_photo(request, output, stop, projector_factory=DepthProjector):
    run = AnalysisRun(output)
    def check_cancel():
        if stop.is_set():
            raise InterruptedError("Photo analysis cancelled")
    try:
        check_cancel()
        run.start("masks")
        paths = {key: Path(value) for key, value in request["inputs"].items() if key != "calibration"}
        expected = request["fingerprints"]
        if (digest(paths["source"] / "metadata.json") != expected["photo_metadata_sha256"]
                or digest(paths["keypoints"]) != expected["keypoints_sha256"]
                or digest(paths["masks"] / "index.json") != expected["masks_index_sha256"]):
            raise ValueError("An analysis input changed after submission; start a new analysis")
        frame, calibration = read_photo(paths["source"])
        index, _ = mask_group(paths["masks"], verify=True)
        entry = index["frames"][0]
        info = entry["mask"]
        decoder = zlib.decompressobj()
        raw = decoder.decompress((paths["masks"] / info["file"]).read_bytes(), info["decoded_size_bytes"] + 1)
        if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
                or len(raw) != info["decoded_size_bytes"] or hashlib.sha256(raw).hexdigest() != info["sha256"]):
            raise ValueError("Mask bytes changed or failed checksum verification")
        mask = Image(raw, info["width"], info["height"], info["stride_bytes"], "CUSTOM8", info["timestamp_usec"])
        label = entry["body_ids"].index(request["body_id"])
        labels = b"".join(raw[row * mask.stride_bytes:row * mask.stride_bytes + mask.width] for row in range(mask.height))
        target_pixels = labels.count(label)
        if not target_pixels:
            raise ValueError("Selected person has no mask pixels")
        check_cancel()
        run.artifact("mask-preview.json", {"width": mask.width, "height": mask.height,
            "labels_base64": base64.b64encode(labels).decode("ascii"), "body_ids": entry["body_ids"],
            "selected_label": label, "body_id": request["body_id"], "frame_id": frame.frame_id,
            "timestamp_usec": frame.timestamp_usec, "target_pixels": target_pixels})
        run.complete("masks", ["mask-preview.json"], target_pixels=target_pixels)
        check_cancel()
        run.start("back_cloud")
        with projector_factory(calibration) as projector:
            xyz = projector.project(frame.depth)
        check_cancel()
        keypoints = json.loads(paths["keypoints"].read_text(encoding="utf-8"))
        body = {**keypoints["frames"][0]["bodies"][0], "mask_label": label}
        cloud = back_cloud(xyz, mask, body, keypoints["joint_names"],
                           request["floor_calibration"]["result"]["plane"], request["parameters"], check_cancel)
        cloud.update(frame_id=frame.frame_id, timestamp_usec=frame.timestamp_usec, body_id=request["body_id"],
                     camera_calibration_id=calibration.identifier, floor_calibration=request["floor_calibration"])
        check_cancel()
        run.artifact("cloud.json", cloud)
        step = max(1, math.ceil(len(cloud["points_mm"]) / request["parameters"]["preview_points"]))
        samples = list(range(0, len(cloud["points_mm"]), step))
        selected = set(cloud["back_indices"])
        preview = {key: cloud[key] for key in ("coordinate_system", "position_unit", "y_direction", "frame_id",
                   "timestamp_usec", "body_id", "floor_calibration", "transform", "quality", "roi")}
        preview.update(points_camera_mm=[cloud["points_camera_mm"][i] for i in samples],
                       points_mm=[cloud["points_mm"][i] for i in samples], back=[i in selected for i in samples])
        run.artifact("cloud-preview.json", preview)
        check_cancel()
        run.complete("back_cloud", ["cloud.json", "cloud-preview.json"], quality=cloud["quality"])
        check_cancel()
        run.start("contours")
        surface, sections, isolines, contour_preview = extract_back_contours(cloud, request["parameters"], check_cancel)
        for name, data in (("surface.json", surface), ("height-contours.json", sections),
                           ("depth-contours.json", isolines), ("contours-preview.json", contour_preview)):
            check_cancel()
            run.artifact(name, data)
        check_cancel()
        run.complete("contours", ["surface.json", "height-contours.json", "depth-contours.json", "contours-preview.json"],
                     quality=contour_preview["quality"])
        check_cancel()
        run.start("reference")
        candidates = spinal_surface_candidates(sections, request["parameters"], check_cancel)
        reference = trace_spinal_surface_line(sections, candidates, request["parameters"], check_cancel)
        check_cancel()
        run.artifact("reference-line.json", reference)
        check_cancel()
        if not reference["accepted"]:
            # Complete diagnostic payload, published atomically with the failed state.
            run.manifest["stages"]["reference"]["artifacts"] = ["reference-line.json"]
            raise ValueError(" ".join(reference["rejection_reasons"]))
        run.complete("reference", ["reference-line.json"], quality=reference["quality"])
        run.finish("completed")
        return run.manifest
    except InterruptedError as error:
        run.finish("cancelled", str(error))
        raise
    except Exception as error:
        run.finish("failed", str(error))
        raise
