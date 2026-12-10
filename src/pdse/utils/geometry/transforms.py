"""Camera-origin, right-handed floor frame matching the existing viewer."""

import math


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
