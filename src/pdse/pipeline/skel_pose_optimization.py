"""Estimate SKEL pose and translation from joint constraints in solver coordinates."""

import logging
import math

from pdse.inference.skeleton.skel import SKELModel, check_finite
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.geometry.transforms import kabsch_rotation


_LOG = logging.getLogger(__name__)
_TORSO = ("femur_r", "femur_l", "humerus_r", "humerus_l")
_AXIAL = (5, 12, 30, 40)
_LIMITS = {i: (0.0, 3 * math.pi / 4) for i in (6, 13, 32, 42)}
_LIMITS.update({i: (-math.pi / d, math.pi / d) for i, d in ((17, 6), (18, 4), (22, 4))})
_SCALE_M, _POSE_WEIGHT, _LIMIT_WEIGHT = 0.1, 0.01, 10.0
_LBFGS = {"lr": 0.5, "line_search_fn": "strong_wolfe", "tolerance_grad": 1e-5,
          "tolerance_change": 1e-7}


def initial_parameters(model, betas, constraints, pelvis_m):
    """Align the mean pose to the torso, then initialize each arm independently."""
    import torch

    poses, trans = betas.new_zeros((46,)), betas.new_zeros((3,))
    rest = model.forward(poses, betas, trans)
    targets = {c.target_name: c.target_m for c in constraints}
    source = rest.joints[0, [model.joint_names.index(name) for name in _TORSO]]
    target = poses.new_tensor([targets[name] for name in _TORSO])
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
    poses[1] = torch.atan2(-local[1, 2], cosine)
    if cosine < 1e-6:
        poses[2] = torch.atan2(-local[2, 0], local[0, 0])
    else:
        poses[0] = torch.atan2(local[1, 0], local[1, 1])
        poses[2] = torch.atan2(local[0, 2], local[2, 2])

    pivot = rest.joints[0, 0]
    if pelvis_m is not None:
        trans = poses.new_tensor(pelvis_m) - pivot
    else:
        rotated_hips = (source[:2] - pivot) @ rotation.T + pivot
        trans = (target[:2] - rotated_hips).mean(0)
    upright = model.forward(poses, betas, trans)
    if not torch.allclose(upright.joints_ori[0, 0], rotation @ rest_root, atol=1e-4):
        raise SkeletonFitError("numerical_failure", "SKEL pelvis rotation failed its forward check")

    # Test arm seeds independently so asymmetric poses keep their observed sides.
    down = poses.clone()
    down[29], down[39] = math.pi / 2, -math.pi / 2
    lowered = model.forward(down, betas, trans)
    for side, index in (("r", 29), ("l", 39)):
        arm = [c for c in constraints if c.target_name in ("ulna_" + side, "hand_" + side)]
        if arm:
            args = _targets(model, poses, arm)
            if joint_loss(lowered.joints[0], *args) < joint_loss(upright.joints[0], *args):
                poses[index] = down[index]
    return poses, trans


def active_pose_indices(constraints):
    names = {c.target_name for c in constraints}
    active = [0, 1, 2, 17, 18, 22]
    for side, hip, shoulder in (("r", 3, 29), ("l", 10, 39)):
        if "tibia_" + side in names:
            active.extend((hip, hip + 1))
            if "talus_" + side in names:
                active.extend((hip + 2, hip + 3))
        if "ulna_" + side in names:
            active.extend((shoulder, shoulder + 2))
            if "hand_" + side in names:
                active.extend((shoulder + 1, shoulder + 3))
    return tuple(sorted(active))


def _targets(model, poses, constraints):
    import torch

    indices = [model.joint_names.index(c.target_name) for c in constraints]
    return (poses.new_tensor(indices, dtype=torch.long),
            poses.new_tensor([c.target_m for c in constraints]),
            poses.new_tensor([c.weight for c in constraints]))


def joint_loss(joints, indices, targets, weights):
    squared = (joints[indices] - targets).square().sum(dim=1)
    return (weights * squared).sum() / (_SCALE_M ** 2 * weights.sum())


def pose_loss(angles, initial, penalties, bounds):
    prior = (penalties * (angles - initial).square()).mean()
    violation = (bounds[:, 0] - angles).relu() + (angles - bounds[:, 1]).relu()
    return _POSE_WEIGHT * prior + _LIMIT_WEIGHT * violation.square().sum()


def _optimize_stage(model, betas, name, poses, trans, initial, active, constraints, max_iter):
    import torch

    targets = _targets(model, poses, constraints)
    indices = poses.new_tensor(active, dtype=torch.long)
    local = active[3:]  # No prior on the root orientation or translation.
    penalties = poses.new_tensor([5 if i in _AXIAL else 1 for i in local])
    bounds = poses.new_tensor([_LIMITS.get(i, (-math.inf, math.inf)) for i in local])
    parameters = torch.cat((poses[indices], trans)).detach().requires_grad_()
    optimizer = torch.optim.LBFGS([parameters], max_iter=max_iter, **_LBFGS)

    def evaluate():
        q, t = poses.scatter(0, indices, parameters[:-3]), parameters[-3:]
        loss = joint_loss(model.forward(q, betas, t).joints[0], *targets)
        if local:
            loss = loss + pose_loss(parameters[3:-3], initial[indices[3:]], penalties, bounds)
        check_finite("loss", loss)
        return q, t, loss

    def closure():
        optimizer.zero_grad()
        loss = evaluate()[2]
        loss.backward()
        check_finite("gradient", parameters.grad)
        return loss

    # LBFGS.step returns the starting loss. Line search may evaluate several trial poses.
    starting_loss = optimizer.step(closure).item()
    with torch.no_grad():
        check_finite("parameters", parameters)
        q, t, loss = evaluate()
        final_loss = loss.item()
    state = optimizer.state[parameters]
    iterations, evaluations = state["n_iter"], state["func_evals"]
    if final_loss > starting_loss:
        raise SkeletonFitError("optimization_failed", f"SKEL {name} objective increased")
    max_eval = optimizer.param_groups[0]["max_eval"]
    # LBFGS can stop for small gradients, steps or loss changes. Its public
    # state does not identify which one triggered an early return.
    reason = "optimizer_stopped"
    if iterations >= max_iter or evaluations >= max_eval:
        reason = "iteration_limit" if iterations >= max_iter else "evaluation_limit"
        if final_loss == starting_loss:
            raise SkeletonFitError("optimization_failed", f"SKEL {name} reached {reason} without improvement")
        _LOG.warning("SKEL %s reached %s", name, reason)
    stage = {"name": name, "max_iter": max_iter, "max_eval": max_eval,
             "iterations": iterations, "evaluations": evaluations,
             "initial_loss": starting_loss, "final_loss": final_loss, "termination_reason": reason,
             "active_pose_indices": active, "constraint_count": len(constraints)}
    _LOG.info("SKEL %s finished in %d iterations, loss %g -> %g", name, iterations, starting_loss, final_loss)
    return q, t.detach(), stage


def optimize(model: SKELModel, betas, constraints, pelvis_m=None):
    """Align the root, then fit the supported pose degrees of freedom at fixed shape."""
    import torch

    active = active_pose_indices(constraints)
    torso = tuple(c for c in constraints if c.target_name in _TORSO)
    with torch.no_grad():
        initial, translation = initial_parameters(model, betas, constraints, pelvis_m)
        before = model.forward(initial, betas, translation).joints[0]
    q, t, root = _optimize_stage(model, betas, "root", initial, translation, initial, (0, 1, 2), torso, 30)
    q, t, pose = _optimize_stage(model, betas, "pose", q, t, initial, active, constraints, 80)
    optimization = {
        "method": "LBFGS", **_LBFGS, "stages": [root, pose], "termination_reason": pose["termination_reason"],
        "warnings": [stage["name"] + "_" + stage["termination_reason"] for stage in (root, pose)
                     if stage["termination_reason"].endswith("_limit")],
        "initial_poses": initial.tolist(), "initial_trans_m": translation.tolist(),
        "active_pose_indices": active, "frozen_pose_indices": tuple(i for i in range(46) if i not in active),
        "position_scale_m": _SCALE_M, "pose_weight": _POSE_WEIGHT, "limit_weight": _LIMIT_WEIGHT,
        "pose_penalties": {str(i): 5 if i in _AXIAL else 1 for i in active[3:]},
        "limits_rad": {str(i): limits for i, limits in _LIMITS.items() if i in active},
    }
    return q, t, before, optimization
