"""Coarse-to-fine registration of posed skin to local, visible surfaces at fixed shape."""

from pdse.inference.skeleton.skel import check_finite
from pdse.utils.constants import fitting_configs as cfg
from pdse.utils.geometry.correspondence import SurfaceMatcher
from pdse.utils.processing.skel_pose_parameters import LIMITS, ROOT
from pdse.utils.processing.skel_surface_losses import SurfaceLoss, floor_plane, joint_rmse_mm, robust


def _joint_targets(model, constraints, pose):
    import torch

    ids = torch.tensor([model.joint_names.index(c.target_name) for c in constraints], device=pose.device)
    targets = pose.new_tensor([c.target_m for c in constraints])
    weights = pose.new_tensor([c.weight for c in constraints])
    # Fusion already marks uncertain distal joints LOW and the mapper excludes them.
    # Preserve the reliable hips and shoulders anchoring those limbs.
    return ids, targets, weights


def _step(model, betas, initial, current, active, surface, joints, angles, accept):
    """One differentiable pose update. The only parameters are pose offsets and translation."""
    import torch

    q0, t0 = initial
    q, t = current
    ids, targets, trust = joints
    indices = torch.as_tensor(active, device=q.device)
    limits = q.new_tensor([LIMITS.get(i, (-float("inf"), float("inf"))) for i in active])
    radius = q.new_tensor([cfg.ROOT_ROTATION_LIMIT_RAD if i in ROOT else cfg.ROTATION_LIMIT_RAD for i in active])
    lower = torch.maximum(limits[:, 0], q0[indices] - radius)
    upper = torch.minimum(limits[:, 1], q0[indices] + radius)
    delta = torch.zeros(len(active) + 3, device=q.device, dtype=q.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([delta], lr=0.8, max_iter=cfg.MAX_ITERATIONS, line_search_fn="strong_wolfe")

    def evaluate():
        raw = q[indices] + delta[:-3]
        bounded = raw.clamp(lower, upper)
        pose = q.scatter(0, indices, bounded)
        shift = (t - t0) + delta[-3:] * 0.2
        trans = t0 + shift.clamp(-cfg.TRANSLATION_LIMIT_M, cfg.TRANSLATION_LIMIT_M)
        output = model.forward(pose, betas, trans)
        joint_errors = torch.linalg.vector_norm(output.joints[0, ids] - targets, dim=1)
        loss = surface(output.skin_verts[0]) + (trust * robust(joint_errors / cfg.JOINT_SCALE_M)).sum()
        if angles.rows:
            loss = loss + (angles.weights * robust(angles.angles(output) / cfg.ANGLE_SCALE_RAD)).sum()
        # Penalize total drift from the keypoint fit, not just from the last ICP pass.
        loss = loss + 0.2 * ((raw - q0[indices]) / radius).square().sum()
        loss = loss + 0.25 * (shift / cfg.TRANSLATION_LIMIT_M).square().sum()
        check_finite("surface loss", loss)
        return pose, trans, output, loss

    def closure():
        optimizer.zero_grad()
        loss = evaluate()[-1]
        loss.backward()
        check_finite("surface gradient", delta.grad)
        return loss

    start = optimizer.step(closure).item()
    state = optimizer.state[delta]
    max_eval = optimizer.param_groups[0]["max_eval"]
    reason = "optimizer_stopped"
    if state["n_iter"] >= cfg.MAX_ITERATIONS:
        reason = "iteration_limit"
    elif state["func_evals"] >= max_eval:
        reason = "evaluation_limit"
    with torch.no_grad():
        # A large point-to-plane correction may overrule a reliable SDK anchor. Try
        # shorter steps against the *same* baseline instead of relaxing that bound.
        for trial in range(cfg.BACKTRACK_STEPS + 1):
            pose, trans, output, loss = evaluate()
            if loss.item() <= start and accept(output):
                break
            delta.mul_(0.5)
        else:
            reason = "stage_reverted"
    stage = {"name": "local_surface", "iterations": state["n_iter"], "evaluations": state["func_evals"],
             "max_iter": cfg.MAX_ITERATIONS, "max_eval": max_eval, "initial_loss": start,
             "final_loss": start if reason == "stage_reverted" else loss.item(),
             "step_fraction": 0.0 if reason == "stage_reverted" else 0.5 ** trial,
             "termination_reason": reason, "active_pose_indices": active,
             "constraint_count": len(surface.indices), "angular_count": len(angles.rows)}
    return pose, trans, output, stage


def _rmse(distances):
    return distances.square().mean().sqrt().item() * 1000


def _report(matches, before, after, accepted, baseline):
    import numpy as np

    regions = []
    for i in np.unique(matches.regions):
        keep = matches.regions == i
        regions.append({"name": cfg.REGIONS[i][0], "count": int(keep.sum()),
                        "before_rmse_mm": _rmse(before[keep]), "after_rmse_mm": _rmse(after[keep])})
    return {"before_rmse_mm": _rmse(before), "after_rmse_mm": _rmse(after),
            "keypoint_rmse_mm": baseline, "correspondence_count": len(matches.indices),
            "accepted": accepted, "views": sorted(set(matches.views.tolist())), "regions": regions}


def refine_surface(model, betas, poses, trans, constraints, angles, optimization, *, clouds, floor, uncertain):
    """Score every candidate against the same initial samples so it cannot win by dropping hard points."""
    import torch

    matcher = SurfaceMatcher(clouds, model)
    plane = floor_plane(floor)
    joints = _joint_targets(model, constraints, poses)
    ids, targets, weights = joints
    with torch.no_grad():
        output = model.forward(poses, betas, trans)
        baseline = joint_rmse_mm(output.joints[0, ids], targets, weights)
        reference = matcher.reference(output.skin_verts[0].cpu().numpy())
        evaluator = SurfaceLoss(reference, matcher.labels, plane, poses, uncertain)
        before = evaluator.distances(output.skin_verts[0]).cpu()
    after = before
    accepted = False
    current = poses, trans

    def accept(candidate):
        error = joint_rmse_mm(candidate.joints[0, ids], targets, weights)
        skin = candidate.skin_verts[0]
        if (error > baseline + cfg.MAX_JOINT_REGRESSION_MM
                or _rmse(evaluator.distances(skin).cpu()) + cfg.MIN_SURFACE_GAIN_MM > _rmse(after)
                or evaluator.registration(skin) >= evaluator.registration(output.skin_verts[0])):
            return False
        # Fixed planes are insensitive to tangential drift. Check visibility again
        # at the original radius before accepting the updated pose.
        overlap = matcher.match(skin.cpu().numpy(), cfg.SEARCH_RADII_M[0])
        return overlap is not None and len(overlap.indices) >= cfg.MIN_OVERLAP_RATIO * len(reference.indices)

    for round_index, radius in enumerate(cfg.SEARCH_RADII_M):
        match = reference if round_index == 0 else matcher.match(output.skin_verts[0].cpu().numpy(), radius)
        if match is None:
            optimization["warnings"].append("surface_insufficient_overlap")
            break
        supported = {index for region in set(match.regions) for index in cfg.REGIONS[region][2]}
        active = sorted(set(ROOT) | supported)
        surface = SurfaceLoss(match, matcher.labels, plane, poses, uncertain)
        pose, shift, candidate, stage = _step(model, betas, (poses, trans), current, active, surface, joints, angles,
                                              accept)
        stage["search_radius_mm"] = radius * 1000
        if stage["termination_reason"] != "stage_reverted":
            output, current, accepted = candidate, (pose, shift), True
            after = evaluator.distances(output.skin_verts[0]).cpu()
            # Reliable depth may constrain an ankle or wrist without an SDK rotation.
            for index in supported:
                optimization["frozen_reasons"].pop(str(index), None)
            frozen = sorted(map(int, optimization["frozen_reasons"]))
            optimization["frozen_pose_indices"] = frozen
            optimization["active_pose_indices"] = [i for i in range(46) if i not in frozen]
        optimization["stages"].append(stage)
        optimization["termination_reason"] = stage["termination_reason"]
        if stage["termination_reason"] != "optimizer_stopped":
            optimization["warnings"].append("surface_{}_{}".format(round_index + 1, stage["termination_reason"]))
    if not accepted:
        optimization["warnings"].append("keypoint_fit_retained")
    return (*current, _report(reference, before, after, accepted, baseline))
