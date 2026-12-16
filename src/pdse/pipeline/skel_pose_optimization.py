"""Staged, observation-dependent SKEL pose fitting with a fixed estimated shape."""

import logging

from pdse.inference.skeleton.skel import SKELModel, check_finite
from pdse.utils.geometry.skel_landmarks import AngularTargets
from pdse.utils.processing.skel_pose_parameters import LIMITS, ROOT, TORSO, active_pose_indices, pose_support, prior_weight


_LOG = logging.getLogger(__name__)
_ANCHORS = ("femur_r", "femur_l", "humerus_r", "humerus_l")
_SCALE_M, _SCALE_RAD = 0.04, 0.45
_TRANSLATION_SCALE = 0.25
_LBFGS = {"lr": 0.8, "line_search_fn": "strong_wolfe", "tolerance_grad": 1e-5,
          "tolerance_change": 1e-7}


def _robust(squared):
    """Pseudo-Huber loss on squared, dimensionless residuals."""
    return 2 * squared / ((1 + squared).sqrt() + 1)


def _optimize_stage(model, betas, name, poses, trans, active, constraints, angles, max_iter):
    import torch

    joints = poses.new_tensor([model.joint_names.index(c.target_name) for c in constraints], dtype=torch.long)
    targets = poses.new_tensor([c.target_m for c in constraints])
    # Keep reporting weights unchanged across versions. Give shoulders additional
    # leverage during optimization when distal observations pull the torso away.
    weights = poses.new_tensor([c.weight * (1.6 if c.target_name.startswith("humerus") else 1)
                               for c in constraints])
    indices = poses.new_tensor(active, dtype=torch.long)
    local = [i for i in active if i not in ROOT]
    penalties = poses.new_tensor([prior_weight(i) for i in local])
    bounds = poses.new_tensor([LIMITS[i] for i in local])
    # Root and full stages include translation. Limb refinement holds the torso fixed.
    move_root = 0 in active
    start = poses[indices]
    if move_root:
        start = torch.cat((start, trans / _TRANSLATION_SCALE))
    parameters = start.detach().requires_grad_()
    optimizer = torch.optim.LBFGS([parameters], max_iter=max_iter, **_LBFGS)

    def evaluate():
        values = parameters[:len(active)]
        t = parameters[-3:] * _TRANSLATION_SCALE if move_root else trans
        prior = 0
        if local:
            raw = values[-len(local):]
            bounded = raw.clamp(bounds[:, 0], bounds[:, 1])
            prior = (penalties * bounded.square()).sum() + 20 * (raw - bounded).square().sum()
            values = torch.cat((values[:-len(local)], bounded))
        q = poses.scatter(0, indices, values)
        output = model.forward(q, betas, t)
        errors = (output.joints[0, joints] - targets).square().sum(dim=1)
        loss = prior + (weights * _robust(errors / _SCALE_M ** 2)).sum()
        if angles.rows:
            loss = loss + (angles.weights * _robust((angles.angles(output) / _SCALE_RAD).square())).sum()
        check_finite("loss", loss)
        return q, t, loss

    def closure():
        optimizer.zero_grad()
        loss = evaluate()[2]
        loss.backward()
        check_finite("gradient", parameters.grad)
        return loss

    starting_loss = optimizer.step(closure).item()
    with torch.no_grad():
        check_finite("parameters", parameters)
        q, t, loss = evaluate()
        final_loss = loss.item()
    state = optimizer.state[parameters]
    iterations, evaluations = state["n_iter"], state["func_evals"]
    max_eval = optimizer.param_groups[0]["max_eval"]
    reason = "optimizer_stopped"
    if final_loss > starting_loss:
        q, t, final_loss, reason = poses, trans, starting_loss, "stage_reverted"
    elif iterations >= max_iter or evaluations >= max_eval:
        reason = "iteration_limit" if iterations >= max_iter else "evaluation_limit"
    stage = {"name": name, "max_iter": max_iter, "max_eval": max_eval,
             "iterations": iterations, "evaluations": evaluations,
             "initial_loss": starting_loss, "final_loss": final_loss, "termination_reason": reason,
             "active_pose_indices": active, "constraint_count": len(constraints),
             "angular_count": len(angles.rows)}
    _LOG.info("SKEL %s finished in %d iterations, loss %g -> %g", name, iterations, starting_loss, final_loss)
    return q, t, stage


def optimize(model: SKELModel, betas, initial, translation, constraints, angular):
    """Register the root and shoulder girdle before fitting limbs and refining the full pose."""
    import torch

    active = active_pose_indices(constraints, angular)
    frozen = pose_support(constraints, angular)
    anchors = tuple(c for c in constraints if c.target_name in _ANCHORS)
    central = tuple(c for c in angular if c.bone in ("pelvis", "lumbar_body", "thorax"))
    with torch.no_grad():
        rest = model.forward(betas.new_zeros(46), betas, betas.new_zeros(3))
        before = model.forward(initial, betas, translation)
        angles = AngularTargets(model.joint_names, rest, angular)
        torso_angles = AngularTargets(model.joint_names, rest, central)

    stages = []
    q, t = initial, translation
    for name, indices, positions, directions, steps in (
        ("root", ROOT, anchors, AngularTargets(model.joint_names, rest, ()), 20),
        ("torso", tuple(i for i in active if i in TORSO), anchors, torso_angles, 35),
        ("limbs", tuple(i for i in active if i not in TORSO), constraints, angles, 40),
        ("pose", active, constraints, angles, 80),
    ):
        q, t, stage = _optimize_stage(model, betas, name, q, t, indices, positions, directions, steps)
        stages.append(stage)
    warnings = [s["name"] + "_" + s["termination_reason"] for s in stages
                if s["termination_reason"] != "optimizer_stopped"]
    # A nearly exact initial fit can have a lower position error than the
    # regularized optimum. Retain its centres instead of failing the entire job.
    with torch.no_grad():
        indices = [model.joint_names.index(c.target_name) for c in constraints]
        targets = q.new_tensor([c.target_m for c in constraints])
        weights = q.new_tensor([c.weight for c in constraints])

        def position_error(output):
            return (weights * (output.joints[0, indices] - targets).square().sum(1)).sum()

        if position_error(model.forward(q, betas, t)) > position_error(before):
            # Only these terminal rotations leave all reported centres unchanged.
            terminal = (7, 8, 9, 14, 15, 16, 25, 34, 35, 44, 45)
            if not any(c.target_name == "head" for c in constraints):
                terminal += (23, 24)
            candidate = initial.clone()
            candidate[list(terminal)] = q[list(terminal)]
            q, t = initial, translation
            if angles.rows:
                alternative = model.forward(candidate, betas, t)
                if (angles.weights * (angles.angles(alternative) - angles.angles(before))).sum() < 0:
                    q = candidate
            warnings.append("initial_joint_positions_retained")
    optimization = {
        "method": "LBFGS", **_LBFGS, "stages": stages, "termination_reason": stages[-1]["termination_reason"],
        "warnings": warnings, "pose_names": model.pose_names,
        "initial_poses": initial.tolist(), "initial_trans_m": translation.tolist(),
        "active_pose_indices": active, "frozen_pose_indices": sorted(frozen),
        "frozen_reasons": {str(i): reason for i, reason in frozen.items()},
        "position_scale_m": _SCALE_M, "angular_scale_rad": _SCALE_RAD, "shoulder_weight_multiplier": 1.6,
        "pose_penalties": {str(i): prior_weight(i) for i in active if i not in ROOT},
        "limits_rad": {str(i): limits for i, limits in LIMITS.items() if i in active},
    }
    return q, t, before, angles, optimization
