"""Fit one selected person in a saved K4ABT frame without opening the source capture."""

import math
from pathlib import Path
from typing import Optional, Tuple

from pdse.inference.keypoints.rgbd.k4abt import JOINT_NAMES
from pdse.inference.skeleton.skel import SKELModel, check_finite
from pdse.pipeline.skel_pose_initialization import initial_parameters
from pdse.pipeline.skel_pose_optimization import optimize
from pdse.pipeline.skel_shape_optimization import estimate_shape
from pdse.types.config import DEFAULT_SKEL_FIT_STRATEGY, SKELConfig, SKELFitStrategy
from pdse.types.skeleton import (CAMERA, JointConstraint, SkeletonFit, SkeletonFitError, SkeletonObservation,
                                 TriangleMesh, is_depth_camera, is_keypoint_source, is_vector, shape_coefficient_limit,
                                 valid_joint_quality, valid_rig_observation)
from pdse.utils.geometry.skel_landmarks import estimate_head_alignment
from pdse.utils.geometry.transforms import (CAMERA_TO_SOLVER, bone_orientation_to_camera, camera_mm_to_skel_m,
                                            skel_m_to_camera_mm)
from pdse.utils.processing.k4abt_skel import (MIN_CONFIDENCE, POSITION_PAIRS, build_angular_constraints,
                                             build_constraints, face_landmarks, spine_length_m, validate_constraints)
from pdse.utils.storage.skeleton import read_keypoints, write_skeleton_result


def _validate_header(data):
    if not is_keypoint_source(data):
        raise SkeletonFitError("invalid_input", "Expected a pdse.keypoints.v1 K4ABT photo or recording")
    if not is_depth_camera(data.get("coordinates")):
        raise SkeletonFitError("invalid_input", "Expected raw depth-camera millimeters and WXYZ orientations")
    names = data.get("joint_names")
    if (not isinstance(names, list) or len(names) != len(JOINT_NAMES)
            or not all(isinstance(name, str) for name in names) or set(names) != set(JOINT_NAMES)):
        raise SkeletonFitError("invalid_input", "Expected each K4ABT joint name exactly once")
    bones = data.get("bone_list", [])
    if not isinstance(bones, list) or any(
            not isinstance(bone, list) or len(bone) != 2 or any(name not in names for name in bone)
            for bone in bones):
        raise SkeletonFitError("invalid_input", "Invalid K4ABT bone list")


def _select(items, kind, requested):
    """Select by the recorded ID. In a one-frame photo it is often nonzero."""
    key = kind + "_id"
    if not isinstance(items, list) or not items:
        raise SkeletonFitError("invalid_input", "Expected a nonempty list of " + kind + " records")
    indexed = {}
    for item in items:
        value = item.get(key) if isinstance(item, dict) else None
        if (type(value) is not int or value < 0 or value in indexed
                or (kind == "body" and value >= 0xffffffff)):
            raise SkeletonFitError("invalid_input", "Invalid or repeated " + key)
        indexed[value] = item
    if requested is None:
        if len(items) != 1:
            raise SkeletonFitError(kind + "_selection_required", "Select a " + key,
                                   {key + "s": list(indexed)})
        return items[0]
    if type(requested) is not int or requested < 0:
        raise SkeletonFitError("invalid_input", "Invalid " + key)
    if requested not in indexed:
        raise SkeletonFitError(kind + "_not_found", "Unknown {}: {}".format(key, requested))
    return indexed[requested]


def _vectors(body, key, size):
    values = body.get(key)
    try:
        if (isinstance(values, list) and len(values) == len(JOINT_NAMES)
                and all(is_vector(row, size) for row in values)):
            return tuple(tuple(row) for row in values)
    except OverflowError:
        pass
    raise SkeletonFitError("invalid_input", "Invalid or non-finite " + key)


def select_observation(data: dict, *, frame_id: Optional[int] = None,
                       body_id: Optional[int] = None) -> SkeletonObservation:
    _validate_header(data)
    frames = data.get("frames")
    if data["input_type"] == "rgbd_photo":
        if not isinstance(frames, list) or len(frames) != 1:
            raise SkeletonFitError("invalid_input", "A photo requires exactly one frame")
    elif frame_id is None:
        raise SkeletonFitError("frame_selection_required", "Select a recording frame by frame_id")
    frame = _select(frames, "frame", frame_id)
    timestamp, status = frame.get("timestamp_usec"), frame.get("status")
    if type(timestamp) is not int or timestamp < 0:
        raise SkeletonFitError("invalid_input", "Invalid frame timestamp_usec")
    if status == "missing_depth":
        raise SkeletonFitError(status, "The selected frame has no depth capture")
    if status == "no_body":
        raise SkeletonFitError(status, "No body detected in the selected frame")
    if status not in ("detected", "partial"):
        raise SkeletonFitError("invalid_input", "Unknown keypoint frame status")
    pair_index = None
    if data.get("camera_mode") == "dual":
        pair_index = frame.get("pair_index")
        if not valid_rig_observation(data.get("rig"), pair_index):
            raise SkeletonFitError("invalid_input", "Expected a dual-camera pair in camera A coordinates")
        if "views" in frame:
            views = frame["views"]
            master = views.get("a") if isinstance(views, dict) else None
            if (not isinstance(master, dict) or master.get("frame_id") != frame["frame_id"]
                    or master.get("timestamp_usec") != timestamp):
                raise SkeletonFitError("invalid_input", "Fused frame does not match camera A")
    # The primary bodies already contain the fusion result. The views are raw SDK observations.
    bodies = frame.get("bodies")
    if "num_bodies" in frame and (not isinstance(bodies, list) or type(frame["num_bodies"]) is not int
                                  or frame["num_bodies"] != len(bodies)):
        raise SkeletonFitError("invalid_input", "Frame body count does not match bodies")
    body = _select(bodies, "body", body_id)

    # A partial frame can contain other people with missing joints.
    confidences, validity = body.get("joint_confidences"), body.get("joint_validity")
    if confidences is None or validity is None:
        raise SkeletonFitError("missing_joint_quality", "Joint confidences and validity are required")
    if not valid_joint_quality(confidences, validity, len(JOINT_NAMES)):
        raise SkeletonFitError("invalid_input", "Invalid joint confidences or validity")
    orientations = None
    if body.get("joint_orientations") is not None:
        orientations = _vectors(body, "joint_orientations", 4)
    return SkeletonObservation(
        source_file=data["source_file"], input_type=data["input_type"],
        skeleton_definition=data["skeleton_definition"], frame_id=frame["frame_id"],
        timestamp_usec=timestamp, body_id=body["body_id"], status=status, pair_index=pair_index,
        joint_names=tuple(data["joint_names"]), positions_mm=_vectors(body, "joint_positions", 3),
        confidences=tuple(confidences), validity=tuple(validity), orientations_wxyz=orientations,
    )


def prepare_skeleton(
    keypoints_path: Path, *, frame_id: Optional[int] = None, body_id: Optional[int] = None,
    expected_sha256: Optional[str] = None, fit_strategy: SKELFitStrategy = DEFAULT_SKEL_FIT_STRATEGY,
) -> Tuple[SkeletonObservation, Tuple[JointConstraint, ...], dict]:
    if fit_strategy != "keypoints":
        raise SkeletonFitError("invalid_input", "Unsupported SKEL fit strategy: " + str(fit_strategy))
    data, digest = read_keypoints(keypoints_path, expected_sha256)
    observation = select_observation(data, frame_id=frame_id, body_id=body_id)
    constraints, mapping = build_constraints(observation, joint_names=JOINT_NAMES)
    validate_constraints(constraints)

    source = {key: data[key] for key in ("schema_version", "skeleton_definition", "source_file", "input_type",
                                         "pdse_version", "k4abt_sdk_version", "model", "processing") if key in data}
    source.update(keypoints_file=str(Path(keypoints_path).resolve()), keypoints_sha256=digest,
                  frame_id=observation.frame_id, timestamp_usec=observation.timestamp_usec,
                  body_id=observation.body_id, status=observation.status)
    if isinstance(data.get("calibration"), dict):
        source["camera_calibration_id"] = data["calibration"].get("id")
    if observation.pair_index is not None:
        source.update(camera_mode="dual", rig=data["rig"], pair_index=observation.pair_index)
    raw = {"joint_names": data["joint_names"], "bone_list": data.get("bone_list"),
           "coordinates": data["coordinates"], "joint_positions": observation.positions_mm,
           "joint_confidences": observation.confidences, "joint_validity": observation.validity}
    if observation.orientations_wxyz is not None:
        raw["joint_orientations"] = observation.orientations_wxyz
    provenance = {
        "fit_strategy": fit_strategy, "input": source, "observation": raw, "mapping": mapping,
        "floor_calibration": data.get("floor_calibration"),
        "coordinates": {**CAMERA, "floor_applied": False, "camera_to_solver_rotation": CAMERA_TO_SOLVER,
                        "camera_to_solver_scale": 0.001, "solver_unit": "m",
                        "joint_orientations": "bone_local_to_depth_camera_matrix"},
    }
    return observation, constraints, provenance


def _pelvis_m(observation):
    index = observation.joint_names.index("PELVIS")
    if observation.validity[index] and observation.confidences[index] >= MIN_CONFIDENCE:
        return camera_mm_to_skel_m(observation.positions_mm[index])
    return None


def _residuals(joint_names, observation, constraints, before_mm, after_mm):
    def residual(constraint):
        source, target = constraint.source_name, constraint.target_name
        observed = observation.positions_mm[observation.joint_names.index(source)]
        index = joint_names.index(target)
        fitted = after_mm[index]
        reference = observed
        extra = {}
        if constraint.landmarks:
            reference = skel_m_to_camera_mm(constraint.target_m)
            extra["head_alignment"] = {
                "target_mm": reference, "offset_mm": tuple(x - y for x, y in zip(reference, observed)),
                "landmarks": constraint.landmarks, "raw_error_after_mm": math.dist(fitted, observed),
            }
        return {"source_name": source, "target_name": target, "weight": constraint.weight,
                "observed_mm": observed, "fitted_mm": fitted, **extra,
                "residual_xyz_mm": tuple(x - y for x, y in zip(fitted, reference)),
                "error_before_mm": math.dist(before_mm[index], reference),
                "error_after_mm": math.dist(fitted, reference)}

    rows = [residual(c) for c in constraints]

    def summary(field):
        errors = [row[field] for row in rows]
        weighted = sum(row["weight"] * row[field] ** 2 for row in rows)
        return {"mean_mm": sum(errors) / len(rows), "rmse_mm": math.sqrt(sum(e ** 2 for e in errors) / len(rows)),
                "max_mm": max(errors), "weighted_rmse_mm": math.sqrt(weighted / sum(r["weight"] for r in rows))}

    quality = {"constraint_count": len(rows), "joint_residuals": rows,
               "before": summary("error_before_mm"), "after": summary("error_after_mm")}
    shoulders = [row for row in rows if row["source_name"].startswith("SHOULDER_")]
    observed, fitted = ([row[key] for row in shoulders] for key in ("observed_mm", "fitted_mm"))
    quality["shoulders"] = {
        "width_error_mm": math.dist(*fitted) - math.dist(*observed),
        "midpoint_error_mm": math.dist([sum(axis) / 2 for axis in zip(*observed)],
                                       [sum(axis) / 2 for axis in zip(*fitted)]),
    }
    pelvis = _pelvis_m(observation)
    if pelvis is not None:
        quality["pelvis_diagnostic"] = residual(JointConstraint("PELVIS", "pelvis", pelvis, 0.0))
    return quality


def _mesh(vertices, faces):
    check_finite("mesh vertices", vertices)
    if (vertices.ndim != 3 or vertices.shape[0] != 1 or vertices.shape[2] != 3
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= vertices.shape[1]):
        raise SkeletonFitError("invalid_model", "Invalid SKEL triangle mesh")
    return TriangleMesh(tuple(skel_m_to_camera_mm(p) for p in vertices[0].tolist()),
                        tuple(tuple(face) for face in faces.tolist()))


def fit_observation(config: SKELConfig, observation: SkeletonObservation,
                    constraints: Tuple[JointConstraint, ...]) -> SkeletonFit:
    """Fit one validated observation and express the geometry in camera millimeters."""
    model = SKELModel(config)
    model.load_model()
    if any(name not in model.joint_names for _, name, _ in POSITION_PAIRS):
        raise SkeletonFitError("invalid_model", "SKEL joint names do not match the K4ABT mapping")
    try:
        import torch

        angular = build_angular_constraints(observation, constraints)
        alignment = estimate_head_alignment(model, constraints, angular, face_landmarks(observation))
        betas, shape = estimate_shape(model, constraints, spine_length_m=spine_length_m(observation),
                                      head_alignment=alignment)
        if alignment is not None:
            constraints = alignment.apply(constraints, betas)
        with torch.no_grad():
            initial, translation = initial_parameters(model, betas, constraints, angular)
        poses, trans, before, angles, optimization = optimize(
            model, betas, initial, translation, constraints, angular)
        if shape["reason"]:
            optimization["warnings"].append(shape["reason"])
        if betas.abs().max() >= shape_coefficient_limit(row["name"] for row in shape["segments"]):
            optimization["warnings"].append("shape_coefficient_at_limit")
        with torch.no_grad():
            output = model.forward(poses, betas, trans, mesh=True)
        before_mm = tuple(skel_m_to_camera_mm(p) for p in before.joints[0].tolist())
        check_finite("joint orientations", output.joints_ori)
        if output.joints_ori.shape != (1, 24, 3, 3):
            raise SkeletonFitError("invalid_model", "Expected 24 SKEL joint orientations")
        positions = tuple(skel_m_to_camera_mm(p) for p in output.joints[0].tolist())
        quality = _residuals(model.joint_names, observation, constraints, before_mm, positions)
        quality["angular_residuals"] = angles.residuals(before, output)
        if quality["after"]["weighted_rmse_mm"] > quality["before"]["weighted_rmse_mm"]:
            raise SkeletonFitError("optimization_failed", "SKEL weighted joint error increased", quality)
        return SkeletonFit(
            model=dict(model.metadata), betas=tuple(betas.tolist()),
            poses=tuple(poses.tolist()), trans_m=tuple(trans.tolist()),
            joint_names=model.joint_names, parents=model.parents, joint_positions_mm=positions,
            joint_orientations=tuple(bone_orientation_to_camera(r) for r in output.joints_ori[0].tolist()),
            skeleton_mesh=_mesh(output.skel_verts, model.skeleton_faces),
            skin_mesh=_mesh(output.skin_verts, model.skin_faces),
            quality=quality, optimization=optimization, shape=shape,
        )
    except (RuntimeError, ArithmeticError, ImportError) as error:
        raise SkeletonFitError("numerical_failure", f"SKEL fitting failed: {error}") from error


def fit_skeleton(keypoints_path: Path, output_dir: Path, config: SKELConfig, *,
                 frame_id: Optional[int] = None, body_id: Optional[int] = None,
                 fit_strategy: SKELFitStrategy = DEFAULT_SKEL_FIT_STRATEGY) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("Skeleton output already exists: {}".format(output_dir))
    observation, constraints, provenance = prepare_skeleton(
        keypoints_path, frame_id=frame_id, body_id=body_id, fit_strategy=fit_strategy)
    result = fit_observation(config, observation, constraints)
    return write_skeleton_result(output_dir, result, provenance)
