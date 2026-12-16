"""Spatial transforms for the camera, floor and SKEL solver frames."""

import math

from pdse.types.skeleton import Matrix3, Point3


CAMERA_TO_SOLVER = ((1, 0, 0), (0, -1, 0), (0, 0, -1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(vector):
    length = math.sqrt(dot(vector, vector))
    if not math.isfinite(length) or length < 1e-9:
        raise ValueError("Cannot normalize an empty or invalid direction")
    return [value / length for value in vector]


def normal_aligned_frame(normal):
    y = [-value for value in unit(normal)]
    forward = [0, 0, 1]
    z = [forward[i] - dot(forward, y) * y[i] for i in range(3)]
    if math.sqrt(dot(z, z)) < 1e-6:
        right = [1, 0, 0]
        x = unit([right[i] - dot(right, y) * y[i] for i in range(3)])
        return {"x": x, "y": y, "z": cross(x, y)}
    z = unit(z)
    return {"x": cross(y, z), "y": y, "z": z}


def in_frame(point, frame):
    return [dot(point, frame[axis]) for axis in ("x", "y", "z")]


def camera_mm_to_skel_m(point: Point3) -> Point3:
    """Rotate 180 degrees around camera X, preserving handedness and origin."""
    x, y, z = point
    return x / 1000, -y / 1000, -z / 1000


def skel_m_to_camera_mm(point: Point3) -> Point3:
    x, y, z = point
    return x * 1000, -y * 1000, -z * 1000


def bone_orientation_to_camera(rotation: Matrix3) -> Matrix3:
    """Convert a bone-local to model rotation. Only the world basis changes."""
    x, y, z = rotation
    return tuple(x), tuple(-v for v in y), tuple(-v for v in z)


def kabsch_rotation(source, target):
    """Align corresponding 3D point tensors by a proper rotation about their centroids."""
    import torch

    u, singular, vh = torch.linalg.svd((source - source.mean(0)).T @ (target - target.mean(0)))
    if singular[1] < 1e-8:
        raise ValueError("Cannot determine a rotation from degenerate points")
    correction = source.new_ones((3,))
    correction[2] = torch.linalg.det(vh.T @ u.T).sign()
    return vh.T @ correction.diag() @ u.T


def quaternion_axes(wxyz):
    """Rotate K4ABT local unit axes into the solver frame, rejecting unusable quaternions."""
    length = math.hypot(*wxyz)
    if not 0.9 <= length <= 1.1:
        return None
    w, x, y, z = (v / length for v in wxyz)
    # Columns of C @ R, where C changes the world basis, not the joint's local axes.
    return (
        (1 - 2 * (y*y + z*z), -2 * (x*y + w*z), -2 * (x*z - w*y)),
        (2 * (x*y - w*z), 2 * (x*x + z*z) - 1, -2 * (y*z + w*x)),
        (2 * (x*z + w*y), -2 * (y*z - w*x), 2 * (x*x + y*y) - 1),
    )
