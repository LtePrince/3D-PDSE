"""Piecewise-linear marching triangles with shared-edge identities."""

import bisect
import math


def levels_between(low, high, step):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Contour interval must be positive and finite")
    first, last = math.ceil(low / step), math.floor(high / step)
    if last - first > 500:
        raise ValueError("Too many contour levels")
    return [index * step for index in range(first, last + 1)]


def mesh_contours(vertices, triangles, axis, levels, minimum_length=0, check_cancel=lambda: None):
    """Return open/closed 3-D polylines; masked boundaries stay open."""
    if axis not in (0, 1, 2) or levels != sorted(set(levels)):
        raise ValueError("Invalid contour axis or levels")
    buckets = [{"points": {}, "edges": set()} for _ in levels]
    for number, face in enumerate(triangles):
        if number % 256 == 0:
            check_cancel()
        values = [vertices[i][axis] for i in face]
        low, high = min(values), max(values)
        if high - low < 1e-8:
            continue  # A constant scalar face is an area, not an isoline.
        for level_index in range(bisect.bisect_left(levels, low), bisect.bisect_right(levels, high)):
            value = levels[level_index]
            hits = {}
            for index in range(3):
                a, b = face[index], face[(index + 1) % 3]
                p, q = vertices[a], vertices[b]
                if p[axis] == q[axis]:
                    if abs(p[axis] - value) < 1e-8:
                        hits[(a, a)], hits[(b, b)] = p, q
                    continue
                t = (value - p[axis]) / (q[axis] - p[axis])
                if not -1e-8 <= t <= 1 + 1e-8:
                    continue
                key = (a, a) if abs(t) < 1e-8 else (b, b) if abs(t - 1) < 1e-8 else tuple(sorted((a, b)))
                point = [p[k] + t * (q[k] - p[k]) for k in range(3)]
                point[axis] = value
                hits[key] = point
            if len(hits) == 2:
                bucket = buckets[level_index]
                bucket["points"].update(hits)
                bucket["edges"].add(tuple(sorted(hits)))
    results = []
    for value, bucket in zip(levels, buckets):
        check_cancel()
        points, unused = bucket["points"], set(bucket["edges"])
        neighbors = {}
        for a, b in unused:
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        lines = []
        starts = sorted(key for key, adjacent in neighbors.items() if len(adjacent) != 2)
        starts += sorted(key for key, adjacent in neighbors.items() if len(adjacent) == 2)
        for start in starts:
            for next_key in sorted(neighbors[start]):
                edge = tuple(sorted((start, next_key)))
                if edge not in unused:
                    continue
                unused.remove(edge)
                keys, current = [start, next_key], next_key
                while current != start and len(neighbors[current]) == 2:
                    choices = [key for key in neighbors[current] if tuple(sorted((current, key))) in unused]
                    if not choices:
                        break
                    next_key = min(choices)
                    unused.remove(tuple(sorted((current, next_key))))
                    keys.append(next_key)
                    current = next_key
                line = [points[key] for key in keys]
                length = sum(math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3))) for a, b in zip(line, line[1:]))
                if length >= minimum_length:
                    lines.append(line)
        results.append({"value_mm": value, "lines_shd_mm": lines})
    return results
