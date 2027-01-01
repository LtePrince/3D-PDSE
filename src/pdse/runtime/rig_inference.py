"""Run both native trackers on synchronized pairs and publish one A-frame result."""

from collections import deque
from contextlib import ExitStack, closing
from dataclasses import replace
from itertools import chain, islice
import json
import os
from pathlib import Path
import shutil
import time

from pdse import __version__
from pdse.inference.keypoints.rgbd.k4abt import K4ABTModel
from pdse.inputs.rig import iter_pairs, rig_input, rig_root
from pdse.pipeline.rig_fusion import fuse_sequence, fusion_processing
from pdse.types.frames import RGBDFrame
from pdse.utils.storage.mask_resources import mask_group
from pdse.utils.storage.masks import MasksWriter
from pdse.utils.storage.results import ResultWriter
from pdse.utils.storage.rigs import PHOTOS, media_collection


def _floor_reference(source, calibration):
    level = calibration.get("level")
    if not level or level["status"] != "floor":
        return None
    key = calibration["id"]
    return {
        "id": key, "path": str(rig_root(source) / "calibrations" / key / "manifest.json"),
        "selection": "linked_rig_calibration", "application": "preview",
        "result": {"schema_version": "pdse.floor-calibration.v1", "status": "accepted",
                   "serial_number": calibration["serial_a"], "created": calibration["created"],
                   "coordinate_system": "depth_camera", "position_unit": "mm", "plane": level["plane"]},
    }


def _frame_metadata(pair, results):
    # Preserve each SDK's unmodified observations (including B-only people).
    views = {side: {"frame_id": result.frame.frame_id, "timestamp_usec": result.frame.timestamp_usec,
                    "capture_timestamp_usec": capture_time, "status": result.status,
                    "bodies": [body.to_dict() for body in result.bodies]}
             for side, result, capture_time in zip("ab", results, pair.capture_times)}
    return {"pair_index": pair.index, "skew_us": pair.skew_us,
            "views": views, "images": results[0].frame.image_metadata()}


def analyze_rig(source: Path, destination: Path, masks_path: Path, config, progress):
    start = time.perf_counter()
    session, calibration = rig_input(source)
    photo = media_collection(source) == PHOTOS
    # A single static frame retains the photo contract. Photo sequences use the
    # existing timeline, with their actual media kind preserved in rig.
    input_type = "rgbd_photo" if photo and session["count"] == 1 else "rgbd_recording"
    rig = {"session_id": session["id"], "media_kind": "photo" if photo else "video",
           "reference_camera": "a", "calibration_id": calibration["id"]}
    summary = {"captures_read": 0, "analyzed_frames": 0, "missing_depth_frames": 0,
               "frames_with_bodies": 0, "body_observations": 0, "matched_bodies": 0,
               "pairs_with_matches": 0, "max_frames": config.max_frames}
    paths = (masks_path, masks_path.with_name(masks_path.name + "-b"))
    for path in (destination, *paths):
        if source == path.resolve() or source in path.resolve().parents:
            raise ValueError("Keep inference outputs outside the dual-camera session")
    counts = [dict(frames_with_bodies=0, body_observations=0) for _ in paths]
    with ExitStack() as stack:
        pairs = stack.enter_context(closing(iter_pairs(source, session)))
        first = next(pairs, None)
        if first is None:
            raise ValueError("No synchronized RGBD pairs")
        models = [stack.enter_context(K4ABTModel(lens, config.model)) for lens in first.lenses]
        metadata = {
            **models[0].metadata, "schema_version": "pdse.keypoints.v1", "pdse_version": __version__,
            "source_file": str(source), "input_type": input_type, "camera_mode": "dual", "rig": rig,
            "calibration": first.lenses[0].to_dict(), "calibration_b": first.lenses[1].to_dict(),
            "rig_calibration": calibration, "floor_calibration": _floor_reference(source, calibration),
            "processing": fusion_processing(config.fusion_strategy, temporal=not photo),
            "validity_definition": "Fused confidence above NONE. Raw SDK levels are preserved in each view.",
        }
        masks = []
        for side, lens, path in zip("ab", first.lenses, paths):
            mask_metadata = {"source_file": str(source), "keypoints_file": str(destination),
                             "input_type": input_type, "created": time.time(), "camera_mode": "dual",
                             "camera": side, "rig": rig, "camera_calibration_id": lens.identifier,
                             "k4abt_sdk_version": metadata.get("k4abt_sdk_version"), "model": metadata.get("model")}
            masks.append(stack.enter_context(MasksWriter(path, mask_metadata)))
        writer = stack.enter_context(ResultWriter(destination, metadata, config.overwrite))
        pending = deque()

        def observations():
            for pair in islice(chain((first,), pairs), config.max_frames):
                results = [model.predict(frame) for model, frame in zip(models, pair.frames)]
                for mask, result, count in zip(masks, results, counts):
                    mask.write(result)
                    count["frames_with_bodies"] += int(bool(result.bodies))
                    count["body_observations"] += len(result.bodies)
                # Keep raw observations for export, but never buffer image or mask bytes for the video solver.
                pending.append(_frame_metadata(pair, results))
                summary["captures_read"] += 1
                if progress:
                    progress(summary["captures_read"])
                yield tuple(replace(r, frame=RGBDFrame(r.frame.frame_id, r.frame.timestamp_usec), body_index_map=None)
                            for r in results)

        for fused, match in fuse_sequence(observations(), calibration["rotation"], calibration["translation_mm"],
                                          strategy=config.fusion_strategy, temporal=not photo):
            writer.write({**fused.to_dict(), **pending.popleft(), "association": match})
            summary["analyzed_frames"] += 1
            summary["frames_with_bodies"] += int(bool(fused.bodies))
            summary["body_observations"] += len(fused.bodies)
            summary["matched_bodies"] += match["matched_count"]
            summary["pairs_with_matches"] += int(match["matched_count"] > 0)
        summary.update(status="completed", elapsed_seconds=round(time.perf_counter() - start, 6))
        for mask, count in zip(masks, counts):
            mask.prepare({**summary, **count})
        # Publish the keypoints last. Each mask directory is new and owned by this run.
        with ExitStack() as rollback:
            for mask in masks:
                published = mask.publish()
                rollback.callback(shutil.rmtree, published)
            writer.commit(summary)
            rollback.pop_all()
    status = "partial" if any(mask.status == "partial" for mask in masks) else "completed"
    return {**summary, "masks_path": str(paths[0]), "masks_b_path": str(paths[1]), "masks_status": status}


def finish_rig_inference(state, lock):
    """Check both private mask tracks before making a fused job visible to readers."""
    info, library, output = state["info"], state["library"], state["output"]
    folder = state["masks_staging"]
    staged = folder / "keypoints.json"
    result = library.read_json(staged)
    summary = result["summary"]
    if (result.get("camera_mode") != "dual" or result["rig"]["calibration_id"] != info["calibration_id"]
            or result["processing"]["fusion_strategy"] != info["fusion_strategy"]
            or result["rig"]["session_id"] != info["session_id"] or result["rig"]["reference_camera"] != "a"
            or result["source_file"] != info["source_path"] or summary["status"] != "completed"
            or not result["frames"] or len(result["frames"]) != summary["captures_read"]
            or any(type(summary.get(key)) is not int or summary[key] < 0
                   for key in ("matched_bodies", "pairs_with_matches"))):
        raise ValueError("Expected fused camera A keypoints for the selected session")
    moves = [(folder / "result", state["masks_output"]), (folder / "result-b", state["masks_b_output"])]
    status = "completed"
    for side, (src, _) in zip("ab", moves):
        index, _ = mask_group(src)
        if (index.get("camera") != side or index.get("rig") != result["rig"]
                or index.get("source_file") != info["source_path"] or index.get("keypoints_file") != str(staged)
                or index.get("camera_calibration_id") != result["rig_calibration"]["calibration_" + side]
                or len(index["frames"]) != len(result["frames"])):
            raise ValueError("Dual-camera mask track does not match keypoints")
        for frame, pair in zip(index["frames"], result["frames"]):
            view = pair["views"][side]
            if (frame["frame_id"] != view["frame_id"] or frame["timestamp_usec"] != view["timestamp_usec"]
                    or frame["body_ids"] != [body["body_id"] for body in view["bodies"]]):
                raise ValueError("Dual-camera mask frame does not match keypoints")
        if index["summary"]["status"] == "partial":
            status = "partial"
        index["keypoints_file"] = str(output)
        (src / "index.json").write_text(json.dumps(index, allow_nan=False, separators=(",", ":")), encoding="utf-8")

    with lock, ExitStack() as rollback:
        if state["event"].is_set():
            raise InterruptedError()
        library.folder("json")
        library.folder("masks")
        for src, dst in moves:
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(dst)
            src.rename(dst)
            rollback.callback(dst.rename, src)
        os.link(staged, output)
        rollback.pop_all()
        info.update(status="completed", output_id=library.identity(output), captures_read=summary["captures_read"],
                    masks_path=str(moves[0][1]), masks_b_path=str(moves[1][1]), masks_status=status,
                    matched_bodies=summary["matched_bodies"], pairs_with_matches=summary["pairs_with_matches"])
