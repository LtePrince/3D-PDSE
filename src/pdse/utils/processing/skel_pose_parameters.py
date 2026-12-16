"""Observation support and regularization for the SKEL 46-parameter pose."""

import math


ROOT = (0, 1, 2)
SPINE = (17, 18, 19, 20, 21, 22)
SCAPULAE = (26, 27, 28, 36, 37, 38)
TORSO = ROOT + SPINE + SCAPULAE
# Symmetric excursions from the SKEL rest pose, in radians. The two scapulae
# use opposite elevation conventions. Zero must remain feasible on both sides.
LIMITS = {i: (-math.pi, math.pi) for i in range(3, 46)}
for _indices, _limit in (
    ((5, 12, 30, 40, 33, 34, 43, 44), math.pi / 2),
    ((7, 8, 9, 14, 15, 16, *SPINE, 23, 24, 25, 35, 45), math.pi / 4),
    ((17,), math.pi / 6), ((26, 36), 0.63), ((27, 37), 0.4), ((28, 38), 0.32),
):
    LIMITS.update({i: (-_limit, _limit) for i in _indices})
LIMITS.update({i: (0.0, 3 * math.pi / 4) for i in (6, 13, 32, 42)})


def prior_weight(index):
    """Weak neutral prior for directly constrained limbs, stronger for coupled rotations."""
    if index in SCAPULAE:
        return 0.4 if index in (28, 38) else 0.18
    if index in SPINE or index in (9, 16):
        return 0.3
    if index in (5, 12, 30, 40, 33, 43):
        return 0.03
    return 0.005


def pose_support(constraints, angular):
    """Map frozen degrees of freedom to the evidence needed to release them."""
    names = {c.target_name for c in constraints}
    signals = {c.name for c in angular}
    frames = {c.name for c in angular if c.kind == "orientation"}
    frozen = {}

    def require(indices, condition, reason):
        if not condition:
            frozen.update({i: reason for i in indices})

    # The two hip/shoulder pairs always constrain overall torso swing and twist.
    require((19,), "SPINE_NAVEL" in frames or "SPINE_CHEST" in frames, "missing_spine_rotation")
    require((20, 21), signals.intersection(("SPINE_NAVEL", "SPINE_CHEST")), "missing_spine_direction")
    # SKEL's curved neck moves the head joint with bending and extension.
    # Twist changes the face orientation but leaves the centre unchanged.
    require((23, 24), "head" in names or signals.intersection(("HEAD", "NECK", "NOSE")), "missing_head_direction")
    require((25,), "HEAD" in frames or "FACE" in signals, "missing_face_direction")
    for side, suffix, hip, shoulder in (("RIGHT", "r", 3, 29), ("LEFT", "l", 10, 39)):
        knee = "tibia_" + suffix in names
        ankle = "talus_" + suffix in names
        elbow = "ulna_" + suffix in names
        wrist = "hand_" + suffix in names
        require((hip, hip + 1), knee, "missing_knee")
        require((hip + 2, hip + 3), ankle, "missing_ankle")
        require((hip + 4, hip + 5), "ANKLE_" + side in signals, "missing_foot_direction")
        require((hip + 6,), "FOOT_" + side in frames, "missing_foot_rotation")
        require((shoulder - 3, shoulder - 2), elbow, "missing_elbow")
        require((shoulder - 1,), elbow and "CLAVICLE_" + side in signals, "missing_shoulder_girdle_direction")
        require((shoulder, shoulder + 2), elbow, "missing_elbow")
        require((shoulder + 1, shoulder + 3), wrist, "missing_wrist")
        require((shoulder + 4,), "THUMB_" + side in signals, "missing_palm_plane")
        require((shoulder + 5, shoulder + 6), "HAND_" + side in signals, "missing_hand_direction")
    return frozen


def active_pose_indices(constraints, angular=()):
    frozen = pose_support(constraints, angular)
    return tuple(i for i in range(46) if i not in frozen)
