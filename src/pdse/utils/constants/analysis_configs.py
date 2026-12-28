"""Single-frame posture conventions for fitted SKEL joint centres."""

# Bilateral pairs are always ordered by the subject's anatomical left, then right.
SHOULDERS = ("humerus_l", "humerus_r")
HIPS = ("femur_l", "femur_r")
HEAD = "head"

# Numerical tolerances only. No clinical cut-offs are applied to the measurements.
LENGTH_EPSILON_MM = 1e-6
NORMAL_UNIT_TOLERANCE = 1e-3
PLANE_RESIDUAL_TOLERANCE_MM = 1e-3
