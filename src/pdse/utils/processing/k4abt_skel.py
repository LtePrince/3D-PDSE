"""K4ABT observations and the SKEL joint centres used by the single-frame fit."""

import math
from typing import Optional, Tuple

from pdse.types.skeleton import AngularConstraint, JointConstraint, SkeletonFitError, SkeletonObservation
from pdse.utils.geometry.transforms import camera_mm_to_skel_m, cross, dot, quaternion_axes, unit


MAPPING_VERSION = "k4abt32-skel24.v3"
MIN_CONFIDENCE = 2
_MIN_CONSTRAINTS = 8
_REQUIRED = ("HIP_LEFT", "HIP_RIGHT", "SHOULDER_LEFT", "SHOULDER_RIGHT")
_ONE_SIDE = ("KNEE", "ELBOW")

# Process each limb from proximal to distal. SKEL names identify the bone
# beginning at the joint, e.g. hand_l starts at the left wrist.
LIMB_PAIRS = tuple(
    (joint + "_" + side, bone + "_" + suffix, weight)
    for side, suffix in (("LEFT", "l"), ("RIGHT", "r"))
    for joint, bone, weight in (
        ("HIP", "femur", 1.0), ("KNEE", "tibia", 1.0), ("ANKLE", "talus", 0.8),
        ("SHOULDER", "humerus", 0.8), ("ELBOW", "ulna", 1.0), ("WRIST", "hand", 0.8),
    )
)
POSITION_PAIRS = LIMB_PAIRS + (("HEAD", "head", 1.25),)
_PROXIMAL = {"KNEE": "HIP", "ANKLE": "KNEE", "ELBOW": "SHOULDER", "WRIST": "ELBOW"}


def _reliable(observation, index):
    return observation.validity[index] and observation.confidences[index] >= MIN_CONFIDENCE


def _plausible_head(observation, indices):
    """Reject collapsed or disconnected head tracks, independent of camera tilt."""
    points = observation.positions_mm
    head, neck = points[indices["HEAD"]], indices["NECK"]
    if _reliable(observation, neck) and not 20 < math.dist(head, points[neck]) < 200:
        return False
    left, right = (points[indices["SHOULDER_" + side]] for side in ("LEFT", "RIGHT"))
    midpoint = [(a + b) / 2 for a, b in zip(left, right)]
    return 15 < math.dist(head, midpoint) < 300


def spine_length_m(observation: SkeletonObservation) -> Optional[float]:
    """Measure the tracked spine along its segments so bending does not shorten the estimate."""
    names = ("HIP_LEFT", "HIP_RIGHT", "SPINE_NAVEL", "SPINE_CHEST", "NECK", "HEAD")
    indices = [observation.joint_names.index(name) for name in names]
    if not all(_reliable(observation, i) for i in indices):
        return None
    left, right, *spine = [observation.positions_mm[i] for i in indices]
    hips = [(a + b) / 2 for a, b in zip(left, right)]
    lengths = [math.dist(a, b) for a, b in zip([hips, *spine], spine)]
    total = sum(lengths)
    if not all(0.05 * total < length < 0.5 * total for length in lengths):
        return None
    return total / 1000


def face_landmarks(observation):
    """Only compare complete bilateral pairs so visibility cannot shift the face centre."""
    indices = {name: i for i, name in enumerate(observation.joint_names)}
    if not _reliable(observation, indices["NOSE"]):
        return {}
    names = ["NOSE"]
    for pair in (("EAR_LEFT", "EAR_RIGHT"), ("EYE_LEFT", "EYE_RIGHT")):
        if all(_reliable(observation, indices[name]) for name in pair):
            names.extend(pair)
    if len(names) < 3:
        return {}
    return {name: camera_mm_to_skel_m(observation.positions_mm[indices[name]]) for name in names}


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
            reason = "diagnostic_only"
        elif name == "HEAD" and not _plausible_head(observation, indices):
            reason = "inconsistent_head_geometry"
        elif target is None:
            reason = "no_joint_center_pair"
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
    # An optional head observation cannot replace a missing limb measurement.
    limb_count = len(names - {"HEAD"})
    if missing or limb_count < _MIN_CONSTRAINTS:
        raise SkeletonFitError(
            "insufficient_constraints",
            "Fitting requires at least eight reliable limb joints including both hips, both shoulders, "
            "one knee and one elbow.",
            {"active_count": limb_count, "minimum_count": _MIN_CONSTRAINTS, "missing": missing},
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


def build_angular_constraints(observation, positions):
    """Select independent axes in the neutral SKEL convention (left, up, forward).

    A direction derived from SDK positions is a fallback for an equivalent quaternion
    axis. A full frame requires independent evidence of its anatomical axis convention.
    """
    active = {c.source_name for c in positions}
    points, axes = {}, {}
    for i, name in enumerate(observation.joint_names):
        if name == "HEAD" and name not in active:
            continue
        if _reliable(observation, i):
            points[name] = camera_mm_to_skel_m(observation.positions_mm[i])
            if observation.orientations_wxyz is not None:
                axes[name] = quaternion_axes(observation.orientations_wxyz[i])

    def direction(a, b):
        if a in points and b in points:
            delta = tuple(y - x for x, y in zip(points[a], points[b]))
            if 0.015 ** 2 < dot(delta, delta) < 0.8 ** 2:
                return tuple(unit(delta))
        return None

    def axis(name, bone, target, local, weight, tip=None):
        if target is not None:
            kind = "landmark" if tip else "direction"
            rows.append(AngularConstraint(name, kind, bone, (target,), weight, local, tip))

    def rotation(name, bone, basis, weight):
        rows.append(AngularConstraint(name, "orientation", bone, tuple(basis), weight))

    rows = []
    # A head position also pulls on the spine. Balance it with the observed
    # axial directions to avoid explaining a length mismatch by bending the back.
    axial_weight = 2.0 if "HEAD" in active else 1.0
    # K4ABT axial bones have local X up the spine and Z towards anatomical left.
    for source, end, bone, left, right in (
        ("PELVIS", "SPINE_NAVEL", "pelvis", "HIP_LEFT", "HIP_RIGHT"),
        ("SPINE_NAVEL", "SPINE_CHEST", "lumbar_body", "HIP_LEFT", "HIP_RIGHT"),
        ("SPINE_CHEST", "NECK", "thorax", "CLAVICLE_LEFT", "CLAVICLE_RIGHT"),
    ):
        up = direction(source, end)
        lateral = direction(right, left)
        frame = axes.get(source)
        if (frame and up and lateral and dot(up, frame[0]) > 0.94 and dot(lateral, frame[2]) > 0.85):
            rotation(source, bone, (frame[2], frame[0], frame[1]), 0.35 * axial_weight)
        else:
            axis(source, bone, up, (0, 1, 0), 0.3 * axial_weight)

    # The head centre alone gives no yaw. Ears or eyes and the nose resolve the face.
    lateral = direction("EAR_RIGHT", "EAR_LEFT") or direction("EYE_RIGHT", "EYE_LEFT")
    nose = direction("HEAD", "NOSE")
    neck = direction("NECK", "HEAD")
    frame = axes.get("HEAD")
    if (frame and lateral and nose and dot(lateral, frame[2]) > 0.94 and dot(nose, frame[1]) > 0.85):
        rotation("HEAD", "head", (frame[2], frame[0], frame[1]), 1.6)
    else:
        axis("NECK", "head", neck, (0, 1, 0), 0.5)
        if lateral and nose and abs(dot(lateral, nose)) < 0.6:
            axis("FACE", "head", lateral, (1, 0, 0), 0.7)
            # Remove the vertical component of the nose offset using the eye/ear midpoint.
            for pair in (("EAR_LEFT", "EAR_RIGHT"), ("EYE_LEFT", "EYE_RIGHT")):
                if all(name in points for name in pair):
                    mid = [(a + b) / 2 for a, b in zip(points[pair[0]], points[pair[1]])]
                    delta = [a - b for a, b in zip(points["NOSE"], mid)]
                    if dot(delta, delta) > 0.02 ** 2:
                        axis("NOSE", "head", tuple(unit(delta)), (0, 0, 1), 0.3)
                    break

    for side, suffix, sign in (("LEFT", "l", 1), ("RIGHT", "r", -1)):
        shoulder = "SHOULDER_" + side
        clavicle = "CLAVICLE_" + side
        # A clavicle starts near the midline. SKEL's scapula origin is lateral.
        axis(clavicle, "thorax", direction(clavicle, shoulder), None, 0.3, "humerus_" + suffix)
        wrist, hand = "WRIST_" + side, "HAND_" + side
        if wrist in active:
            fingers = direction(wrist, hand) or direction(wrist, "HANDTIP_" + side)
            thumb = direction(wrist, "THUMB_" + side)
            if fingers:
                axis(hand, "hand_" + suffix, fingers, (sign, 0, 0), 0.65)
                if thumb and abs(dot(thumb, fingers)) < 0.97:
                    across = unit(cross(cross(fingers, thumb), fingers))
                    axis("THUMB_" + side, "hand_" + suffix, tuple(across), (0, 0, 1), 0.3)

        ankle, foot = "ANKLE_" + side, "FOOT_" + side
        forward = direction(ankle, foot)
        if ankle in active and forward:
            # The ray to the metatarsal joint constrains the ankle, not toe flexion.
            axis(ankle, "talus_" + suffix, forward, None, 0.5, "toes_" + suffix)
            frame = axes.get(foot)
            if frame:
                # Foot local X points forward on the left, backward on the right.
                longitudinal = tuple(sign * v for v in frame[0])
                if dot(forward, longitudinal) > 0.7 and abs(dot(forward, frame[2])) < 0.25:
                    rotation(foot, "toes_" + suffix,
                             (frame[2], tuple(-sign * v for v in frame[1]), longitudinal), 0.2)
    return tuple(rows)
