"""RGBD input -> one K4ABT prediction -> keypoint JSON and body-mask group."""

from pathlib import Path
from time import perf_counter
import time
from typing import Callable, Optional

from pdse import __version__
from pdse.inputs.base import FrameInput
from pdse.inputs.images import RGBDPhoto
from pdse.inputs.recordings import RGBDRecording
from pdse.inference.keypoints.rgbd.k4abt import K4ABTModel
from pdse.types.config import OfflineConfig
from pdse.utils.storage.calibrations import list_calibrations
from pdse.utils.storage.results import ResultWriter
from pdse.utils.storage.masks import MasksWriter, masks_destination
from pdse.utils.storage.rigs import media_collection


def analyze_recording(
    input_path: Path,
    output_path: Path,
    config: OfflineConfig,
    progress: Optional[Callable[[int], None]] = None,
) -> dict:
    source_path, destination = Path(input_path).resolve(), Path(output_path).resolve()
    if source_path == destination:
        raise ValueError("Input and output paths must be different")
    is_photo = source_path.is_dir()
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if destination.exists() and not config.overwrite:
        raise FileExistsError("Output exists; use --overwrite to replace it: {}".format(destination))
    if not Path(config.model.model_path).is_file():
        raise FileNotFoundError(config.model.model_path)

    resource_root = destination.parent.parent if destination.parent.name == "json" else destination.parent
    masks_path = config.masks_output or masks_destination(resource_root / "masks", source_path)
    if media_collection(source_path):
        from pdse.runtime.rig_inference import analyze_rig
        return analyze_rig(source_path, destination, masks_path, config, progress)
    references = list_calibrations(config.floor_calibration_dir or resource_root / "calibrations")
    # Freeze once before inference. Later calibrations cannot change this result's reference.
    floor_reference = ({**references[0], "selection": "latest_at_inference", "application": "preview"}
                       if references else None)
    start = perf_counter()
    summary = {"captures_read": 0, "analyzed_frames": 0, "missing_depth_frames": 0,
               "frames_with_bodies": 0, "body_observations": 0}
    source: FrameInput
    with (RGBDPhoto(source_path) if is_photo else RGBDRecording(source_path)) as source:
        with K4ABTModel(source.calibration, config.model) as model:
            metadata = {
                "schema_version": "pdse.keypoints.v1", "pdse_version": __version__,
                "source_file": str(source_path), "input_type": "rgbd_photo" if is_photo else "rgbd_recording",
                "calibration": source.calibration.to_dict(),
                "processing": {"stage": "model_output", "project_postprocessing": []},
                **model.metadata,
                "floor_calibration": floor_reference,
            }
            mask_metadata = {"source_file": str(source_path), "keypoints_file": str(destination),
                             "input_type": metadata["input_type"], "created": time.time(),
                             "camera_calibration_id": source.calibration.identifier,
                             "k4abt_sdk_version": metadata.get("k4abt_sdk_version"),
                             "model": metadata.get("model")}
            with MasksWriter(masks_path, mask_metadata) as masks, ResultWriter(destination, metadata, config.overwrite) as writer:
                while config.max_frames is None or summary["captures_read"] < config.max_frames:
                    frame = source.read()
                    if frame is None:
                        break
                    result = model.predict(frame)
                    masks.write(result)
                    writer.write(result.to_dict())
                    summary["captures_read"] += 1
                    summary["missing_depth_frames"] += int(result.status == "missing_depth")
                    summary["analyzed_frames"] += int(result.status != "missing_depth")
                    summary["frames_with_bodies"] += int(bool(result.bodies))
                    summary["body_observations"] += len(result.bodies)
                    if progress:
                        progress(summary["captures_read"])
                if summary["analyzed_frames"] == 0:
                    raise ValueError("No usable depth captures were available for inference")
                summary["elapsed_seconds"] = round(perf_counter() - start, 6)
                summary["max_frames"] = config.max_frames
                summary["status"] = "completed"
                masks.prepare(summary)
                writer.commit(summary)
                try:
                    masks.publish()
                except OSError as error:
                    raise RuntimeError("Keypoints were saved in {}; masks publication failed: {}".format(destination, error)) from error
    return {**summary, "masks_path": str(masks.directory), "masks_status": masks.status}
