"""Associate synchronized K4ABT bodies in depth A and fuse independent pairs or video tracks."""

from dataclasses import replace
import math
from statistics import median
from typing import Iterable, Iterator, Tuple

from pdse.inference.keypoints.rgbd.k4abt import JOINT_NAMES
from pdse.pipeline.fusion.base import BodyFusion, Match
from pdse.pipeline.fusion.confidence import ConfidenceFusion
from pdse.pipeline.fusion.kinematic import KinematicFusion
from pdse.types.keypoints import Body, Joint, JointConfidence
from pdse.types.results import KeypointResult
from pdse.utils.constants import fusion_configs as cfg


_ANCHORS = tuple(JOINT_NAMES.index(name) for name in cfg.TORSO_ANCHORS)
_STRATEGIES = {"kinematic": KinematicFusion, "confidence": ConfidenceFusion}


def _strategy(name: cfg.FusionStrategy) -> BodyFusion:
    if name not in _STRATEGIES:
        raise ValueError("Unsupported fusion strategy: " + str(name))
    return _STRATEGIES[name]()


def fusion_processing(strategy: cfg.FusionStrategy, *, temporal: bool) -> dict:
    fusion = _strategy(strategy)
    steps = ["depth_b_to_depth_a", "mutual_torso_association", fusion.step]
    if temporal and fusion.temporal_step:
        steps.append(fusion.temporal_step)
    return {"stage": "rig_fusion", "fusion_strategy": strategy, "project_postprocessing": steps}


def _check_bodies(bodies):
    ids = [body.body_id for body in bodies]
    if any(type(i) is not int or not 0 <= i < 0xffffffff for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid K4ABT body IDs within one camera")
    for body in bodies:
        if len(body.joints) != len(JOINT_NAMES) or any(
                type(j.confidence) not in (int, JointConfidence) or j.confidence not in range(4) for j in body.joints):
            raise ValueError("Expected 32 K4ABT joints with SDK confidence levels")


def _transform(bodies, rotation, translation_mm):
    """Left-compose the depth B to depth A rotation with each local-to-camera orientation."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    r, t = np.asarray(rotation), np.asarray(translation_mm)
    if (r.shape != (3, 3) or t.shape != (3,) or r.dtype.kind not in "iuf" or t.dtype.kind not in "iuf"
            or not np.isfinite(r).all() or not np.isfinite(t).all()):
        raise ValueError("Expected a finite 3x3 rotation and a 3-vector translation in mm")
    r = r.astype(float)
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(r) < 0:
        raise ValueError("Depth B to depth A rotation must be proper and orthonormal")
    basis = Rotation.from_matrix(r)
    transformed = []
    for body in bodies:
        points = basis.apply([joint.position_mm for joint in body.joints]) + t
        joints = []
        for joint, position in zip(body.joints, points.tolist()):
            q = joint.orientation_wxyz
            if 0.9 <= math.hypot(*q) <= 1.1:
                x, y, z, w = (basis * Rotation.from_quat((*q[1:], q[0]))).as_quat().tolist()
                orientation = (w, x, y, z)
            else:
                # A zero quaternion remains unusable by the downstream angular solver.
                orientation = (0.0,) * 4
            joints.append(Joint(tuple(position), orientation, joint.confidence))
        transformed.append(Body(body.body_id, tuple(joints)))
    return transformed


def _score(a, b):
    distances = [math.dist(a.joints[i].position_mm, b.joints[i].position_mm) for i in _ANCHORS
                 if min(a.joints[i].confidence, b.joints[i].confidence) >= JointConfidence.MEDIUM]
    return (median(distances) if len(distances) >= cfg.MIN_ANCHORS else math.inf, len(distances))


def _nearest(scores):
    """Rank distances in one view. Keep the closest rejected candidate for diagnostics."""
    ranked = sorted((distance, -count, index) for index, (distance, count) in enumerate(scores))
    if not ranked:
        return None, False
    return ranked[0][2], len(ranked) > 1 and ranked[1][0] < ranked[0][0] + cfg.MIN_MARGIN_MM


def _associate(a, b, rotation, translation_mm):
    """Gate mutual nearest neighbours independently of the fusion strategy."""
    _check_bodies(a.bodies)
    _check_bodies(b.bodies)
    secondary = _transform(b.bodies, rotation, translation_mm)
    scores = [[_score(left, right) for right in secondary] for left in a.bodies]
    reverse = [_nearest(column) for column in zip(*scores)]
    matched, reports = {}, []
    for i, (body, row) in enumerate(zip(a.bodies, scores)):
        j, ambiguous = _nearest(row)
        report = {"body_id_a": body.body_id, "body_id_b": None, "status": "unmatched",
                  "anchor_count": 0, "median_mm": None, "rejected_joints": [],
                  "joint_sources": ["a" if joint.valid else "none" for joint in body.joints]}
        if j is not None:
            distance, report["anchor_count"] = row[j]
            report["median_mm"] = distance if math.isfinite(distance) else None
            if distance <= cfg.MAX_BODY_MM:
                if ambiguous or reverse[j] != (i, False):
                    report["status"] = "ambiguous"
                else:
                    report.update(status="matched", body_id_b=secondary[j].body_id)
                    matched[i] = Match(a.frame.timestamp_usec, body, secondary[j], report)
        reports.append(report)
    assigned = {match.b.body_id for match in matched.values()}
    association = {"matched_count": len(matched), "bodies": reports,
                   "b_unmatched_ids": [body.body_id for body in secondary if body.body_id not in assigned]}
    return replace(a, processing_ms=a.processing_ms + b.processing_ms), matched, association


def _result(master, matched, association):
    bodies = list(master.bodies)
    for index, match in matched.items():
        bodies[index] = Body(match.a.body_id, tuple(match.joints))
    status = master.status
    if bodies:
        status = "partial" if any(not j.valid for body in bodies for j in body.joints) else "detected"
    return replace(master, bodies=tuple(bodies), status=status), association


def _tracks(frames):
    """A missing or ambiguous pair breaks the track, even if IDs are later reused."""
    active = {}
    for _, matched, _ in frames:
        current = {}
        for match in matched.values():
            key = (match.a.body_id, match.b.body_id)
            track = active.pop(key, [])
            if track and not 0 < match.timestamp_usec - track[-1].timestamp_usec <= cfg.MAX_TRACK_GAP_US:
                yield track
                track = []
            track.append(match)
            current[key] = track
        yield from active.values()
        active = current
    yield from active.values()


def fuse_sequence(pairs: Iterable[Tuple[KeypointResult, KeypointResult]], rotation, translation_mm, *,
                  strategy: cfg.FusionStrategy = cfg.DEFAULT_FUSION_STRATEGY,
                  temporal: bool = True) -> Iterator[Tuple[KeypointResult, dict]]:
    """Keep A's frame and body order. Video callers should detach RGBD buffers before buffering."""
    fusion = _strategy(strategy)
    frames = (_associate(a, b, rotation, translation_mm) for a, b in pairs)
    if not temporal or not fusion.temporal_step:
        for frame in frames:
            for match in frame[1].values():
                fusion.apply([match])
            yield _result(*frame)
        return

    sequence = list(frames)
    for track in _tracks(sequence):
        fusion.apply(track)
    for frame in sequence:
        yield _result(*frame)


def fuse_pair(a: KeypointResult, b: KeypointResult, rotation, translation_mm, *,
              strategy: cfg.FusionStrategy = cfg.DEFAULT_FUSION_STRATEGY) -> Tuple[KeypointResult, dict]:
    """Fuse a single photo pair without history or future observations."""
    return next(fuse_sequence([(a, b)], rotation, translation_mm, strategy=strategy, temporal=False))
