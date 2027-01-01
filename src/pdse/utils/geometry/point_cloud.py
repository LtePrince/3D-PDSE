"""Organized target depths in camera A, reduced for either preview or local registration."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pdse.utils.constants import fitting_configs as cfg
from pdse.utils.geometry.transforms import CAMERA_TO_SOLVER

if TYPE_CHECKING:
    from numpy import ndarray


def preview_points(view):
    """Keep a deterministic sample from every occupied part of the image."""
    import numpy as np

    points = view.xyz_mm.reshape(-1, 3)
    points = points[np.any(points != 0, axis=1)]
    if len(points) > cfg.PREVIEW_POINTS_PER_VIEW:
        points = points[np.linspace(0, len(points) - 1, cfg.PREVIEW_POINTS_PER_VIEW, dtype=int)]
    # Round in Python's output precision so JSON doesn't expand float32 tails.
    return points.astype(float).round(2).ravel().tolist()


def unit_rows(vectors):
    import numpy as np

    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10)


@dataclass(frozen=True)
class SurfaceView:
    points: "ndarray"
    normals: "ndarray"
    origin: "ndarray"


def surface_view(view):
    """Reject mask boundaries and depth jumps before estimating camera-facing normals."""
    import numpy as np

    r = cfg.NORMAL_RADIUS_PX
    basis = np.asarray(CAMERA_TO_SOLVER, dtype=np.float32)
    xyz = view.xyz_mm @ basis.T * 0.001
    origin = view.origin_mm @ basis.T * 0.001
    center = xyz[r:-r, r:-r]
    valid = np.any(center != 0, axis=2)
    left, right = xyz[r:-r, :-2*r], xyz[r:-r, 2*r:]
    top, bottom = xyz[:-2*r, r:-r], xyz[2*r:, r:-r]
    for neighbor in (left, right, top, bottom):
        valid &= np.any(neighbor != 0, axis=2)
        valid &= np.sum((neighbor - center)**2, axis=2) < cfg.DEPTH_EDGE_M ** 2
    points = center[valid]
    normals = unit_rows(np.cross(right[valid] - left[valid], bottom[valid] - top[valid]))
    cosine = (normals * unit_rows(origin - points)).sum(axis=1)
    normals[cosine < 0] *= -1
    keep = np.abs(cosine) > cfg.MIN_FACING
    points, normals = points[keep], normals[keep]
    _, indices = np.unique(np.floor(points / cfg.VOXEL_M).astype(int), axis=0, return_index=True)
    return SurfaceView(points[indices], normals[indices], origin)
