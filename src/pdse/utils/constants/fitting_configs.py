"""Local SKEL registration settings. Keep all solver distances in metres."""

PREVIEW_POINTS_PER_VIEW = 18000
VOXEL_M = 0.008
DEPTH_EDGE_M = 0.045
NORMAL_RADIUS_PX = 2
NORMAL_AGREEMENT = 0.35
MIN_FACING = 0.12
SEARCH_RADII_M = (0.085, 0.055, 0.035)
MIN_REGION_SAMPLES = 12
MIN_TOTAL_SAMPLES = 40
SURFACE_SCALE_M = 0.022
JOINT_SCALE_M = 0.035
ANGLE_SCALE_RAD = 0.45
TRANSLATION_LIMIT_M = 0.025
ROTATION_LIMIT_RAD = 0.28
ROOT_ROTATION_LIMIT_RAD = 0.05
MAX_JOINT_REGRESSION_MM = 4.0
MIN_SURFACE_GAIN_MM = 0.01
MIN_OVERLAP_RATIO = 0.85
BACKTRACK_STEPS = 4
CONTACT_BAND_M = 0.025
MIN_CONTACT_POINTS = 4
MAX_ITERATIONS = 14

# Region name, contributing SKEL skin weights, pose DOFs, influence, fusion chain.
# Soft tissues and loose clothes are poor evidence for trunk movement.
REGIONS = (
    ("Trunk", ("pelvis", "lumbar_body", "thorax"), (17, 18, 19, 20, 21, 22), 0.18, None),
    ("Head", ("head",), (23, 24, 25), 0.45, "head"),
)
for side, suffix, hip, arm in (("Right", "r", 3, 29), ("Left", "l", 10, 39)):
    leg_chain = side.lower() + "_leg"
    arm_chain = side.lower() + "_arm"
    REGIONS += (
        (side + " thigh", ("femur_" + suffix,), (hip, hip + 1, hip + 2), 0.55, leg_chain),
        (side + " shin", ("tibia_" + suffix,), (hip + 3,), 1.0, leg_chain),
        (side + " foot", ("talus_" + suffix, "calcn_" + suffix, "toes_" + suffix),
         (hip + 4, hip + 5, hip + 6), 1.15, leg_chain),
        (side + " shoulder", ("scapula_" + suffix,), (arm - 3, arm - 2, arm - 1), 0.55, arm_chain),
        (side + " upper arm", ("humerus_" + suffix,), (arm, arm + 1, arm + 2), 0.65, arm_chain),
        (side + " forearm", ("ulna_" + suffix, "radius_" + suffix), (arm + 3, arm + 4), 1.0, arm_chain),
        (side + " hand", ("hand_" + suffix,), (arm + 5, arm + 6), 0.45, arm_chain),
    )
