"""Validate a fixed depth B to depth A transform against a synchronized XYZ pair."""

import math
import os

from pdse.types.frames import Image


MAX_PREVIEW_POINTS = 50000


def _points(image, camera):
    import numpy as np

    if (not isinstance(image, Image) or image.format != "XYZ16"
            or any(type(n) is not int or n <= 0 for n in (image.width, image.height, image.stride_bytes))
            or image.stride_bytes < image.width * 6 or not isinstance(image.data, (bytes, bytearray))
            or len(image.data) != image.height * image.stride_bytes):
        raise ValueError("Camera {} requires a complete XYZ16 image".format(camera))
    xyz = np.ndarray((image.height, image.width, 3), dtype="<i2", buffer=image.data,
                     strides=(image.stride_bytes, 6, 2))
    points = xyz[xyz[:, :, 2] > 0].astype(float)
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        raise ValueError("Camera {} needs at least three non-collinear valid points".format(camera))
    return points


def _preview(points):
    import numpy as np

    # A fixed seed keeps inspections reproducible without repeatedly skipping the same columns.
    if len(points) > MAX_PREVIEW_POINTS:
        indices = np.random.default_rng(0).choice(len(points), MAX_PREVIEW_POINTS, replace=False)
        points = points[indices]
    return points.round(3).tolist()


def _summary(distances, threshold):
    import numpy as np

    index = (95 * len(distances) - 1) // 100
    return {"count": len(distances), "median_mm": float(np.median(distances)),
            "p95_mm": float(np.partition(distances, index)[index]),
            "inlier_ratio": float(np.mean(distances <= threshold))}


def _balanced_quantiles(ab, ba):
    """Compute the median and nearest-rank P95 with equal mass for each camera."""
    import numpy as np

    # An A sample has weight 1/(2*N_A). Multiply both weights by 2*N_A*N_B
    # to accumulate exact integer ranks even if the two valid pixel counts differ.
    distances = np.concatenate((ab, ba))
    order = np.argsort(distances)
    ranks = np.cumsum(np.where(order < len(ab), len(ba), len(ab)), dtype=np.int64)
    half = len(ab) * len(ba)
    indices = np.searchsorted(ranks, [half, half + 1, (19 * half + 9) // 10])
    lower, upper, p95 = distances[order[indices]]
    return float((lower + upper) / 2), float(p95)


def evaluate_overlap(xyz_a: Image, xyz_b: Image, rotation, translation_mm, threshold_mm=20.0) -> dict:
    """Measure whole-scene agreement in millimetres without refining the supplied calibration.

    Each valid point is compared with its closest neighbour in the opposite cloud.
    One-sided surfaces and occlusions count towards the errors. Only the viewer
    samples are thinned. Both previews use the original depth A coordinate system.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    if type(threshold_mm) not in (float, int) or not math.isfinite(threshold_mm) or threshold_mm <= 0:
        raise ValueError("Overlap threshold must be positive and finite")
    r, t = np.asarray(rotation), np.asarray(translation_mm)
    if (r.shape != (3, 3) or t.shape != (3,) or r.dtype.kind not in "iuf" or t.dtype.kind not in "iuf"
            or not np.isfinite(r).all() or not np.isfinite(t).all()):
        raise ValueError("Expected a finite 3x3 rotation and a 3-vector translation in mm")
    r = r.astype(float)
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(r) < 0:
        raise ValueError("Depth B to depth A rotation must be proper and orthonormal")
    a = _points(xyz_a, "A")
    b = _points(xyz_b, "B") @ r.T + t
    # Larger leaves limit tree traversal for dense regions visible in just one view.
    workers = min(8, os.cpu_count() or 1)
    ab = cKDTree(b, leafsize=256).query(a, workers=workers)[0]
    ba = cKDTree(a, leafsize=256).query(b, workers=workers)[0]
    if not np.isfinite(ab).all() or not np.isfinite(ba).all():
        raise ValueError("Non-finite point cloud distances")
    forward, backward = _summary(ab, threshold_mm), _summary(ba, threshold_mm)
    median, p95 = _balanced_quantiles(ab, ba)
    return {"method": "equal_view_bidirectional_nearest_neighbor", "coordinate_system": "depth_a",
            "position_unit": "mm", "threshold_mm": float(threshold_mm),
            "directional": {"a_to_b": forward, "b_to_a": backward},
            "median_mm": median, "p95_mm": p95,
            "inlier_ratio": (forward["inlier_ratio"] + backward["inlier_ratio"]) / 2,
            "points_a": _preview(a), "points_b": _preview(b)}
