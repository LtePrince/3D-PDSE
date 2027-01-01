"""Select coherent head and limb observations in a torso-relative frame."""

from typing import Sequence

from pdse.inference.keypoints.rgbd.k4abt import BONE_LIST, JOINT_NAMES
from pdse.pipeline.fusion.base import Match
from pdse.pipeline.fusion.confidence import blend_orientation, combine_joint
from pdse.types.keypoints import Joint, JointConfidence
from pdse.utils.constants import fusion_configs as cfg


_SOURCES = ("a", "b", "both")
_CHAINS = {key: tuple(JOINT_NAMES.index(j) for j in names) for key, names in cfg.CHAINS.items()}
_TORSO = sorted(set(range(len(JOINT_NAMES))) - {i for chain in _CHAINS.values() for i in chain[1:]})


def _length_cost(relative, quality, names):
    """Estimate one reference per segment from reliable raw views of this track only."""
    import numpy as np

    # Follow the SDK edges, including the wrist-thumb and nose-eye branches.
    edges = [(names.index(a), names.index(b)) for a, b in BONE_LIST if a in names and b in names]
    left, right = zip(*edges)
    lengths = np.linalg.norm(relative[:, :, left] - relative[:, :, right], axis=-1)
    visible = np.minimum(quality[:, :, left], quality[:, :, right])
    usable = (visible[:, :2] >= JointConfidence.MEDIUM) & (lengths[:, :2] >= cfg.MIN_SEGMENT_MM)
    reference = np.ma.median(np.ma.array(lengths[:, :2], mask=~usable), axis=(0, 1)).filled(0)
    error = np.abs(lengths - reference) / np.maximum(reference, cfg.MIN_SEGMENT_MM)
    error = np.where((reference > 0) & (visible > 0), error, 0)
    cost = np.sum((error / cfg.MAX_LENGTH_ERROR) ** 2, axis=-1)
    return cost, error.max(axis=-1) > cfg.MAX_LENGTH_ERROR


def _candidates(track, name, indices):
    """Build A, B and one common-weight blend. Axis order is time, source, joint, XYZ."""
    import numpy as np

    raw = [[[body.joints[j] for j in indices] for body in (row.a, row.b)] for row in track]
    xyz = np.array([[[j.position_mm for j in chain] for chain in row] for row in raw], dtype=float)
    quality = np.array([[[j.confidence for j in chain] for chain in row] for row in raw], dtype=int)
    reliable = (quality >= JointConfidence.MEDIUM).all(axis=1)
    # Missing or weak joints can carry arbitrary positions. They cannot establish a conflict.
    distance = np.where(reliable, np.linalg.norm(xyz[:, 0] - xyz[:, 1], axis=-1), 0)
    relative = xyz - xyz[:, :, :1]
    gap = np.linalg.norm(relative[:, 0] - relative[:, 1], axis=-1)
    agree = (reliable.all(axis=1)
             & (distance.max(axis=1) <= cfg.MAX_JOINT_MM) & (gap.max(axis=1) <= cfg.MAX_BLEND_GAP_MM))
    weights = np.asarray(cfg.CONFIDENCE_WEIGHTS)[quality].mean(axis=-1)
    blend = (relative * weights[:, :, None, None]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1)[:, None, None]
    relative = np.concatenate((relative, blend[:, None]), axis=1)
    quality = np.concatenate((quality, quality.max(axis=1, keepdims=True)), axis=1)

    bone, inconsistent = _length_cost(relative, quality, cfg.CHAINS[name])
    costs = np.asarray(cfg.CONFIDENCE_COST)[quality].sum(axis=-1) + cfg.BONE_WEIGHT * bone
    # A missing pivot cannot provide a reliable translation to the fused torso.
    costs[:, :2] += (quality[:, :2, 0] == 0) * len(indices) * cfg.CONFIDENCE_COST[0]
    costs[:, 2] = np.where(agree & ~inconsistent[:, 2], costs[:, 2] - cfg.BLEND_BONUS, np.inf)
    return relative, quality, weights, costs, distance, inconsistent


def _motion_cost(vectors, usable, scale):
    """Pseudo-Huber penalty, ignoring tracks with no joint observation."""
    import numpy as np

    magnitude = np.sum((vectors / scale) ** 2, axis=-1)
    return np.where(usable, np.sqrt(1 + magnitude) - 1, 0).mean(axis=-1)


def _solve_path(costs, transition, acceleration):
    """Find the optimal path and the best full-track cost conditional on each frame's source."""
    import numpy as np

    # A state is (source at i, source at i+1). Keeping both makes acceleration additive.
    transition = transition + costs[1:, None, :]
    prefix = np.empty_like(transition)
    prefix[0] = costs[0, :, None] + transition[0]
    for i in range(1, len(prefix)):
        prefix[i] = (prefix[i - 1, :, :, None] + acceleration[i - 1]).min(axis=0) + transition[i]

    path = np.empty(len(costs), dtype=int)
    path[-2:] = np.unravel_index(prefix[-1].argmin(), prefix[-1].shape)
    best = np.empty_like(costs)
    best[-1] = prefix[-1].min(axis=0)
    suffix = np.zeros_like(prefix[-1])
    for i in reversed(range(len(prefix))):
        best[i] = (prefix[i] + suffix).min(axis=1)
        if i:
            j, k = path[i:i + 2]
            path[i - 1] = (prefix[i - 1, :, j] + acceleration[i - 1, :, j, k]).argmin()
            suffix = (acceleration[i - 1] + transition[i] + suffix).min(axis=2)
    return path.tolist(), best


def _best_path(relative, quality, costs, dt):
    """Score motion using actual frame intervals for each candidate pair and triple."""
    import numpy as np

    count = len(costs)
    if count == 1:
        return [int(costs[0].argmin())], costs

    # Discard the zero pivot vector. A speed uses two consecutive source choices.
    pos = relative[:, :, 1:]
    valid = (quality[:, :, 1:] > 0) & (quality[:, :, :1] > 0)
    velocity = (pos[1:, None] - pos[:-1, :, None]) / dt[:, None, None, None, None]
    observed = valid[1:, None] & valid[:-1, :, None]
    motion = _motion_cost(velocity, observed, cfg.SPEED_SCALE_MM_S)
    # Penalise a source that jumps alone, even if the previous chosen source was different.
    raw = motion[:, (0, 1), (0, 1)]
    transition = cfg.VELOCITY_WEIGHT * motion + cfg.SWITCH_COST * (1 - np.eye(3))
    transition[:, :, :2] += cfg.VELOCITY_WEIGHT * np.maximum(raw - raw[:, ::-1], 0)[:, None]
    acceleration = np.empty((count - 2, 3, 3, 3))
    for i in range(2, count):
        delta = velocity[i - 1, None] - velocity[i - 2, :, :, None]
        present = observed[i - 1, None] & observed[i - 2, :, :, None]
        scale = cfg.ACCELERATION_SCALE_MM_S2 * (dt[i - 1] + dt[i - 2]) / 2
        acceleration[i - 2] = cfg.ACCELERATION_WEIGHT * _motion_cost(delta, present, scale)
    return _solve_path(costs, transition, acceleration)


def _fuse_chain(track, name, indices, dt):
    relative, quality, weights, costs, distance, inconsistent = _candidates(track, name, indices)
    path, best = _best_path(relative, quality, costs, dt)
    for i, (match, choice) in enumerate(zip(track, path)):
        anchor = match.joints[indices[0]]
        source = _SOURCES[choice]
        match.report["chain_sources"][name] = source
        # Even a long track may have two almost equally plausible, incompatible trajectories.
        unresolved = (distance[i].max() > cfg.MAX_JOINT_MM
                      and abs(best[i, 0] - best[i, 1]) < cfg.CONFIDENCE_MARGIN)
        uncertain = (unresolved or inconsistent[i, choice] or anchor.confidence < JointConfidence.MEDIUM
                     or quality[i, choice, 0] < JointConfidence.MEDIUM)
        if uncertain:
            match.report["uncertain_chains"].append(name)
        for local, j in enumerate(indices[1:], 1):
            a, b = match.a.joints[j], match.b.joints[j]
            if choice == 2:
                orientation = blend_orientation(a.orientation_wxyz, b.orientation_wxyz, *weights[i])
            else:
                orientation = (a, b)[choice].orientation_wxyz
                if choice == 0 and distance[i, local] > cfg.MAX_JOINT_MM:
                    match.report["rejected_joints"].append(j)
            level = JointConfidence(int(quality[i, choice, local]))
            if uncertain:
                level = min(level, JointConfidence.LOW)
            if not anchor.valid or quality[i, choice, 0] == 0:
                level = JointConfidence.NONE
            position = tuple((relative[i, choice, local] + anchor.position_mm).tolist())
            match.set_joint(j, Joint(position, orientation, level), source)


class KinematicFusion:
    step = "kinematic_chain_fusion"
    temporal_step = "temporal_source_selection"

    def apply(self, track: Sequence[Match]) -> None:
        import numpy as np

        for match in track:
            match.report.update(chain_sources={}, uncertain_chains=[])
            for index in _TORSO:
                combine_joint(match, index)
        dt = np.diff([match.timestamp_usec for match in track]) / 1e6
        for name, indices in _CHAINS.items():
            _fuse_chain(track, name, indices, dt)
