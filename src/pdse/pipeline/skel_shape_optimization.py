"""Estimate one regularized SKEL shape from reliable metric joint distances."""

import logging
import math
from typing import Tuple

from pdse.inference.skeleton.skel import SKELModel
from pdse.types.skeleton import JointConstraint, shape_coefficient_limit


_LOG = logging.getLogger(__name__)
# Nominal distance uncertainties in metres. The forearm spans two SKEL bones.
_LIMBS = (
    ("thigh", "femur", "tibia", 0.014),
    ("shin", "tibia", "talus", 0.015),
    ("upper_arm", "humerus", "ulna", 0.014),
    ("forearm", "ulna", "hand", 0.017),
)
_HIPS = ("femur_r", "femur_l")
_SHOULDERS = ("humerus_r", "humerus_l")


def _measurements(joint_names, rest, constraints, spine_length_m):
    """Build observed lengths and the affine rest vectors that predict them."""
    import numpy as np

    points = {c.target_name: c for c in constraints if math.isfinite(c.weight) and c.weight > 0}
    samples = []

    def segment(name, start, end, sigma, weight=1.0, measured_length=None):
        if not all(j in points for j in start + end):
            return

        def centre(names):
            observed = np.mean([points[j].target_m for j in names], axis=0)
            predicted = rest[:, [joint_names.index(j) for j in names]].mean(axis=1)
            return observed, predicted

        a, u = centre(start)
        b, v = centre(end)
        length = float(np.linalg.norm(b - a)) if measured_length is None else measured_length
        vectors = v - u
        template = float(np.linalg.norm(vectors[0]))
        # Discard collapsed or grossly mistracked segments before comparing sides.
        if not (template > 0 and 0.5 * template < length < 1.5 * template):
            return
        weight *= min(points[j].weight for j in start + end)
        samples.append((name, length, vectors, weight, sigma))

    supported = 0
    for limb, start, end, sigma in _LIMBS:
        first = len(samples)
        for side in ("_r", "_l"):
            segment(limb + side, (start + side,), (end + side,), sigma)
        if len(samples) - first == 2:
            # Allow for small asymmetries already present in the SKEL template.
            errors = [length - np.linalg.norm(v[0]) for _, length, v, _, _ in samples[first:]]
            consistency = 1 / (1 + ((errors[0] - errors[1]) / (2 * sigma)) ** 2)
            samples[first:] = [(n, d, v, w * consistency, s) for n, d, v, w, s in samples[first:]]
        if any(w >= 0.2 for _, _, _, w, _ in samples[first:]):
            supported += 1
    if supported < 2:
        return []

    segment("hip_width", _HIPS[:1], _HIPS[1:], 0.012)
    # Scapular motion and spine curvature change these distances with pose.
    segment("shoulder_width", _SHOULDERS[:1], _SHOULDERS[1:], 0.025, 0.5)
    segment("torso", _HIPS, _SHOULDERS, 0.040, 0.5)
    if spine_length_m is not None:
        # The neutral hip-to-head span approximates the length of the spine.
        # On the posed SDK skeleton use the path through navel, chest and neck.
        segment("spine_to_head", _HIPS, ("head",), 0.015, measured_length=spine_length_m)
    return samples


def _solve(samples):
    """Fit ten bounded coefficients with Cauchy data loss and a unit normal prior."""
    import numpy as np
    from scipy.optimize import minimize

    names, observed, vectors, weights, sigma = zip(*samples)
    observed, vectors, weights, sigma = map(np.asarray, (observed, vectors, weights, sigma))
    base = vectors[:, 0]
    directions = vectors[:, 1:] - base[:, None]

    def objective(betas):
        predicted = base + betas @ directions
        lengths = np.linalg.norm(predicted, axis=1)
        residual = (lengths - observed) / sigma
        squared = (residual / 2) ** 2
        loss = 2 * weights @ np.log1p(squared) + 0.5 * (betas @ betas)
        unit = predicted / lengths[:, None]
        jacobian = np.einsum("nij,nj->ni", directions, unit)
        gradient = (weights * residual / ((1 + squared) * sigma)) @ jacobian + betas
        return loss, gradient

    zero = np.zeros(10)
    initial = objective(zero)[0]
    bound = shape_coefficient_limit(names)
    fit = minimize(objective, zero, jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * 10,
                   options={"maxiter": 40})
    if (not fit.success or not np.isfinite(fit.x).all() or not math.isfinite(fit.fun)
            or not 0 <= fit.fun <= initial):
        raise ArithmeticError("Shape solver failed to improve the regularized objective")

    template = np.linalg.norm(base, axis=1)
    estimated = np.linalg.norm(base + fit.x @ directions, axis=1)
    segments = [
        {"name": name, "observed_mm": float(length * 1000), "template_mm": float(before * 1000),
         "estimated_mm": float(after * 1000), "weight": float(weight), "sigma_mm": float(noise * 1000)}
        for name, length, before, after, weight, noise in zip(names, observed, template, estimated, weights, sigma)
    ]
    return fit.x, {"source": "estimated", "reason": None, "segments": segments, "iterations": int(fit.nit),
                   "initial_loss": float(initial), "final_loss": float(fit.fun)}


def estimate_shape(model: SKELModel, constraints: Tuple[JointConstraint, ...], *,
                   spine_length_m=None, head_alignment=None):
    """Return detached betas on the model device and JSON-safe shape diagnostics."""
    import numpy as np
    import torch

    def template(reason):
        return torch.zeros(10, device=model.device, dtype=torch.float32), {
            "source": "template", "reason": reason, "segments": [], "iterations": 0,
            "initial_loss": 0.0, "final_loss": 0.0,
        }

    try:
        # One small transfer avoids a full mesh forward pass per solver evaluation.
        with torch.no_grad(), np.errstate(over="raise", invalid="raise", divide="raise"):
            rest = model.rest_joints_by_shape().detach().cpu().numpy().astype(np.float64)
            if rest.shape != (11, 24, 3) or not np.isfinite(rest).all():
                return template("invalid_shape_basis")
            if head_alignment is not None:
                # Compare the observed path to the corresponding virtual SDK
                # centre at every shape, before choosing the final betas.
                rest[:, model.joint_names.index("head")] -= head_alignment.offsets
            samples = _measurements(model.joint_names, rest, constraints, spine_length_m)
            if not samples:
                return template("insufficient_segments")
            betas, info = _solve(samples)
            return torch.tensor(betas, device=model.device, dtype=torch.float32), info
    except (ArithmeticError, RuntimeError, ValueError) as error:
        _LOG.warning("Using the SKEL template after shape estimation failed: %s", error)
        return template("shape_estimation_failed")
