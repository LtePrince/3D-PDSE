"""Initialize a fixed-shape SKEL pose from reliable joint positions in metres."""

import logging
import math

from pdse.inference.skeleton.skel import check_finite
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.geometry.skel_landmarks import AngularTargets
from pdse.utils.geometry.transforms import kabsch_rotation
from pdse.utils.processing.skel_pose_parameters import LIMITS, ROOT, active_pose_indices


_LOG = logging.getLogger(__name__)
_TORSO = ("femur_r", "femur_l", "humerus_r", "humerus_l")
# Each row lists two swing angles, axial rotation and distal flexion.
_LIMBS = (
    ("femur_r", "tibia_r", "talus_r", (3, 4, 5, 6)),
    ("femur_l", "tibia_l", "talus_l", (10, 11, 12, 13)),
    ("humerus_r", "ulna_r", "hand_r", (29, 31, 30, 32)),
    ("humerus_l", "ulna_l", "hand_l", (39, 41, 40, 42)),
)


def _align_root(model, rest, source, target):
    import torch

    check_finite("torso observations", target)
    try:
        rotation = kabsch_rotation(source, target)
    except ValueError as error:
        raise SkeletonFitError("insufficient_constraints",
                               "Cannot orient SKEL from degenerate hips and shoulders") from error

    # The pelvis uses a conjugated Ry(q2) Rx(q1) Rz(q0) in the official loader.
    rest_root = rest.joints_ori[0, 0]
    basis = rest_root @ model.pelvis_basis.T
    local = basis.T @ rotation @ basis
    cosine = torch.linalg.vector_norm(local[1, :2])
    poses = source.new_zeros(46)
    poses[1] = torch.atan2(-local[1, 2], cosine)
    if cosine < 1e-6:
        poses[2] = torch.atan2(-local[2, 0], local[0, 0])
    else:
        poses[0] = torch.atan2(local[1, 0], local[1, 1])
        poses[2] = torch.atan2(local[0, 2], local[2, 2])

    # SDK PELVIS and the SKEL root can have different anatomical origins.
    pivot = rest.joints[0, 0]
    rotated_hips = (source[:2] - pivot) @ rotation.T + pivot
    return poses, (target[:2] - rotated_hips).mean(0), rotation @ rest_root


def _limb_data(model, targets, poses):
    import torch

    joints, angles, points, weights = [], [], [], []
    for root, middle, end, indices in _LIMBS:
        if middle not in targets:
            continue
        # Repeat the middle joint with zero distal weight for incomplete limbs.
        tip = end if end in targets else middle
        names = (root, middle, tip)
        joints.append([model.joint_names.index(name) for name in names])
        angles.append(indices)
        points.append([targets[name].target_m for name in names])
        weights.append([targets[middle].weight, targets[end].weight if end in targets else 0.0])
    return (poses.new_tensor(joints, dtype=torch.long), poses.new_tensor(angles, dtype=torch.long),
            poses.new_tensor(points), poses.new_tensor(weights))


def _directions(points):
    import torch

    return torch.nn.functional.normalize(points.diff(dim=-2), dim=-1, eps=1e-6)


def _limb_ik(model, betas, trans, seed, joints, angles, points):
    """Use a short damped solve on bone directions, independent of segment lengths."""
    import torch

    observed = _directions(points)
    valid = points.diff(dim=1).norm(dim=-1) > 1e-5
    valid[:, 1] &= valid[:, 0]
    # With no distal point, only the two proximal swing angles are observable.
    active = valid.repeat_interleave(2, dim=1)
    mask = valid.repeat_interleave(3, dim=1)[..., None] & active[:, None, :]
    lower = seed.new_tensor([-math.pi, -math.pi, -math.pi / 2, 0.0])
    upper = seed.new_tensor([math.pi, math.pi, math.pi / 2, 3 * math.pi / 4])
    identity = torch.eye(4, dtype=seed.dtype, device=seed.device)
    epsilon = 1e-3
    # The four chains are independent. Perturb one angle per chain together
    # so five poses give every limb's 6 x 4 Jacobian in one SKEL call.
    for iteration in range(3):
        probes = seed.expand(5, -1).clone()
        probes[1:, angles] += epsilon * identity[:, None, :]
        output = model.forward_batch(probes, betas.expand(5, -1), trans.expand(5, -1))
        if iteration:
            yield seed, output.joints[0]
        directions = _directions(output.joints[:, joints])
        residual = ((observed - directions[0]) * valid[..., None]).flatten(1)
        jacobian = ((directions[1:] - directions[0]) / epsilon).flatten(2).permute(1, 2, 0)
        jacobian = jacobian * mask
        jt = jacobian.transpose(1, 2)
        step = torch.linalg.solve(jt @ jacobian + 0.02 * identity, jt @ residual[..., None])
        seed = seed.clone()
        seed[angles] = (seed[angles] + step.squeeze(-1).clamp(-0.7, 0.7)).clamp(lower, upper)
        check_finite("limb seed", seed)
    yield seed, model.forward(seed, betas, trans).joints[0]


def _articulation_seed(model, betas, rest, seed, trans, constraints, angular):
    """Seed spine, head, shoulder girdle and distal joints without displacing the hip anchor."""
    import torch

    # With only the additional head centre, leave the selected limb seeds alone.
    active = [i for i in active_pose_indices(constraints, angular) if i not in ROOT] if angular else [23, 24]
    bounds = seed.new_tensor([LIMITS[i] for i in active])
    indices = seed.new_tensor([model.joint_names.index(c.target_name) for c in constraints], dtype=torch.long)
    target = seed.new_tensor([c.target_m for c in constraints])
    weight = seed.new_tensor([c.weight for c in constraints]).sqrt()
    angles = AngularTargets(model.joint_names, rest, angular)
    identity = torch.eye(len(active), device=seed.device, dtype=seed.dtype)
    epsilon = 1e-3

    def residual(poses):
        out = model.forward_batch(poses, betas.expand(len(poses), -1), trans.expand(len(poses), -1))
        position = ((out.joints[:, indices] - target) * weight[:, None]).flatten(1)
        if not angles.rows:
            return position
        # A 0.5-radian angular residual has the leverage of a 40 mm position error.
        return torch.cat((position, 0.08 * angles.differences(out)), dim=1)

    # One damped inverse-kinematics step, tested at two step sizes. Keep the
    # original seed if the new evidence conflicts with the position constraints.
    probes = seed.repeat(len(active) + 1, 1)
    probes[1:, active] += epsilon * identity
    error = residual(probes)
    jt = (error[1:] - error[0]) / epsilon
    step = torch.linalg.solve(jt @ jt.T + 0.01 * identity, -jt @ error[0])
    check_finite("articulation seed", step)
    seeds = seed.repeat(3, 1)
    steps = seed.new_tensor([0.5, 1.0])[:, None] * step.clamp(-0.5, 0.5)
    seeds[1:, active] = (seed[active] + steps).clamp(bounds[:, 0], bounds[:, 1])
    squared = residual(seeds).square()
    position = squared[:, :len(indices) * 3].sum(1)
    score = squared.sum(1).masked_fill(position > position[0], float("inf"))
    return seeds[score.argmin()]


def initial_parameters(model, betas, constraints, angular=()):
    """Align the torso and keep the lowest-error valid seed for each limb."""
    import torch

    targets = {c.target_name: c for c in constraints}
    torso = [model.joint_names.index(name) for name in _TORSO]
    rest = model.forward(betas.new_zeros(46), betas, betas.new_zeros(3))
    target = betas.new_tensor([targets[name].target_m for name in _TORSO])
    poses, trans, root = _align_root(model, rest, rest.joints[0, torso], target)
    seeds = poses.repeat(2, 1)
    seeds[1, 29], seeds[1, 39] = math.pi / 2, -math.pi / 2
    initial = model.forward_batch(seeds, betas.expand(2, -1), trans.expand(2, -1))
    if not torch.allclose(initial.joints_ori[0, 0], root, atol=1e-4):
        raise SkeletonFitError("numerical_failure", "SKEL pelvis rotation failed its forward check")

    joints, angles, points, weights = _limb_data(model, targets, poses)
    if not len(joints):
        return poses, trans
    check_finite("limb observations", points)

    def best(candidates, positions):
        # Shoulder/hip centres are unaffected by the corresponding limb angles.
        errors = (positions[:, joints[:, 1:]] - points[:, 1:]).square().sum(-1)
        rows = (weights * errors).sum(-1).argmin(dim=0)
        chosen = poses.clone()
        chosen[angles] = candidates[rows[:, None], angles]
        return chosen

    baseline = best(seeds, initial.joints)
    candidates = list(zip(seeds, initial.joints))
    try:
        candidates.extend(_limb_ik(model, betas, trans, baseline, joints, angles, points))
    except (SkeletonFitError, torch.linalg.LinAlgError) as error:
        if isinstance(error, SkeletonFitError) and error.code != "numerical_failure":
            raise
        _LOG.warning("Keeping valid SKEL seeds after limb initialization stopped: %s", error)
    angles_by_pose, joint_positions = zip(*candidates)
    seed = best(torch.stack(angles_by_pose), torch.stack(joint_positions))
    if angular or "head" in targets:
        try:
            seed = _articulation_seed(model, betas, rest, seed, trans, constraints, angular)
        except (SkeletonFitError, torch.linalg.LinAlgError) as error:
            if isinstance(error, SkeletonFitError) and error.code != "numerical_failure":
                raise
            _LOG.warning("Keeping the limb seed after articulation initialization stopped: %s", error)
    return seed, trans
