"""Dual K4ABT association gates and dimensionless fusion costs."""

from typing import Literal, get_args


FusionStrategy = Literal["kinematic", "confidence"]
FUSION_STRATEGIES = get_args(FusionStrategy)
DEFAULT_FUSION_STRATEGY: FusionStrategy = "kinematic"

TORSO_ANCHORS = ("PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "NECK",
                 "SHOULDER_LEFT", "SHOULDER_RIGHT", "HIP_LEFT", "HIP_RIGHT")
MIN_ANCHORS = 3
MAX_BODY_MM = 150.0
MIN_MARGIN_MM = 60.0
MAX_JOINT_MM = 150.0
CONFIDENCE_WEIGHTS = (0, 0, 1, 2)

# Each chain starts at a shared torso joint. All other entries are disjoint.
CHAINS = {
    "head": ("NECK", "HEAD", "NOSE", "EYE_LEFT", "EAR_LEFT", "EYE_RIGHT", "EAR_RIGHT"),
    "left_arm": ("SHOULDER_LEFT", "ELBOW_LEFT", "WRIST_LEFT", "HAND_LEFT", "HANDTIP_LEFT", "THUMB_LEFT"),
    "right_arm": ("SHOULDER_RIGHT", "ELBOW_RIGHT", "WRIST_RIGHT", "HAND_RIGHT", "HANDTIP_RIGHT", "THUMB_RIGHT"),
    "left_leg": ("HIP_LEFT", "KNEE_LEFT", "ANKLE_LEFT", "FOOT_LEFT"),
    "right_leg": ("HIP_RIGHT", "KNEE_RIGHT", "ANKLE_RIGHT", "FOOT_RIGHT"),
}
MAX_TRACK_GAP_US = 500_000
MAX_BLEND_GAP_MM = 100.0
MAX_LENGTH_ERROR = 0.20
MIN_SEGMENT_MM = 1.0
SPEED_SCALE_MM_S = 1000.0
ACCELERATION_SCALE_MM_S2 = 8000.0
CONFIDENCE_COST = (8.0, 1.25, 0.25, 0.0)  # NONE, LOW, MEDIUM, HIGH
BONE_WEIGHT = 1.0
VELOCITY_WEIGHT = 1.0
ACCELERATION_WEIGHT = 0.5
SWITCH_COST = 0.25
BLEND_BONUS = 0.35
# A competing path within one MEDIUM-to-LOW penalty cannot settle a large disagreement.
CONFIDENCE_MARGIN = CONFIDENCE_COST[1] - CONFIDENCE_COST[2]
