"""K4ABT observations and the SKEL joint centres used by the single-frame fit."""

from typing import Tuple

from pdse.types.skeleton import JointConstraint, SkeletonFitError, SkeletonObservation
from pdse.utils.geometry.transforms import camera_mm_to_skel_m, cross, dot, unit


MAPPING_VERSION = "k4abt32-skel24.v1"
MIN_CONFIDENCE = 2
_MIN_CONSTRAINTS = 8
_REQUIRED = ("HIP_LEFT", "HIP_RIGHT", "SHOULDER_LEFT", "SHOULDER_RIGHT")
_ONE_SIDE = ("KNEE", "ELBOW")

# Process each limb from proximal to distal. SKEL names identify the bone
# beginning at the joint, e.g. hand_l starts at the left wrist.
POSITION_PAIRS = tuple(
    (joint + "_" + side, bone + "_" + suffix, weight)
    for side, suffix in (("LEFT", "l"), ("RIGHT", "r"))
    for joint, bone, weight in (
        ("HIP", "femur", 1.0), ("KNEE", "tibia", 1.0), ("ANKLE", "talus", 0.8),
        ("SHOULDER", "humerus", 0.8), ("ELBOW", "ulna", 1.0), ("WRIST", "hand", 0.8),
    )
)
_PROXIMAL = {"KNEE": "HIP", "ANKLE": "KNEE", "ELBOW": "SHOULDER", "WRIST": "ELBOW"}


def build_constraints(observation: SkeletonObservation, *, joint_names=None) -> Tuple[Tuple[JointConstraint, ...], dict]:
    """Map by anatomical name and account for every excluded SDK joint."""
    indices = {name: i for i, name in enumerate(observation.joint_names)}
    pairs = {name: (target, weight) for name, target, weight in POSITION_PAIRS}
    constraints, active, excluded = [], [], []
    included = set()
    remaining = [joint for joint in (joint_names or observation.joint_names) if joint not in pairs]
    for name in [*pairs, *remaining]:
        i = indices[name]
        target, weight = pairs.get(name, ("pelvis" if name == "PELVIS" else None, 0.0))
        confidence, valid = observation.confidences[i], observation.validity[i]
        entry = {"source_name": name, "target_name": target, "base_weight": weight,
                 "confidence": confidence, "validity": valid}
        joint, _, side = name.partition("_")
        if confidence == 0:
            reason = "no_confidence"
        elif not valid:
            reason = "invalid_joint"
        elif confidence < MIN_CONFIDENCE:
            reason = "low_confidence"
        elif name == "PELVIS":
            reason = "initialization_only"
        elif target is None:
            reason = "not_mapped"
        elif joint in _PROXIMAL and _PROXIMAL[joint] + "_" + side not in included:
            reason = "missing_proximal"
            entry["required_joint"] = _PROXIMAL[joint] + "_" + side
        else:
            position = camera_mm_to_skel_m(observation.positions_mm[i])
            constraints.append(JointConstraint(name, target, position, weight))
            included.add(name)
            active.append({**entry, "weight": weight})
            continue
        excluded.append({**entry, "weight": 0.0, "reason": reason})
    return tuple(constraints), {
        "version": MAPPING_VERSION, "active": active, "excluded": excluded,
        "minimum_confidence": MIN_CONFIDENCE, "minimum_count": _MIN_CONSTRAINTS,
        "required_joints": _REQUIRED, "at_least_one_side": _ONE_SIDE,
    }


def validate_constraints(constraints: Tuple[JointConstraint, ...]) -> None:
    points = {item.source_name: item.target_m for item in constraints}
    names = points.keys()
    missing = [name for name in _REQUIRED if name not in names]
    for joint in _ONE_SIDE:
        if joint + "_LEFT" not in names and joint + "_RIGHT" not in names:
            missing.append(joint + "_LEFT or " + joint + "_RIGHT")
    if missing or len(names) < _MIN_CONSTRAINTS:
        raise SkeletonFitError(
            "insufficient_constraints",
            "Fitting requires at least eight reliable joints including both hips, both shoulders, "
            "one knee and one elbow.",
            {"active_count": len(names), "minimum_count": _MIN_CONSTRAINTS, "missing": missing},
        )

    # Measure agreement around the observed trunk axis, independent of camera
    # rotation. Do not level or otherwise alter the observed hips or shoulders.
    hl, hr = points["HIP_LEFT"], points["HIP_RIGHT"]
    sl, sr = points["SHOULDER_LEFT"], points["SHOULDER_RIGHT"]
    try:
        trunk = unit([(sl[i] + sr[i] - hl[i] - hr[i]) / 2 for i in range(3)])
        hips = unit(cross([a - b for a, b in zip(hl, hr)], trunk))
        shoulders = unit(cross([a - b for a, b in zip(sl, sr)], trunk))
    except ValueError as error:
        raise SkeletonFitError("insufficient_constraints", "Degenerate torso geometry") from error
    if dot(hips, shoulders) < 0:
        raise SkeletonFitError("insufficient_constraints", "Shoulder and hip left/right directions disagree")
