"""Depth-supported spinal surface candidates and a continuity-constrained path.

This is an unvalidated surface estimate, not a reconstruction of vertebral centres.
Scores express geometric evidence, not calibrated probabilities.
"""

import math
from statistics import median

from pdse.utils.geometry.surface import camera_point, profile_depth


PARAMETERS = {"reference_search_radius_mm": 85.0, "reference_minimum_prominence_mm": 1.5,
              "reference_feature_scales_mm": [15.0, 25.0], "reference_maximum_candidates": 6,
              "reference_maximum_gap_mm": 30.0, "reference_maximum_slope": 1.2,
              "reference_minimum_segment_mm": 80.0, "reference_minimum_span_mm": 150.0,
              "reference_minimum_coverage": 0.35, "reference_smoothing_weight": 2.0,
              "reference_maximum_smoothing_shift_mm": 5.0}


def _linear(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    for index in range(1, len(xs)):
        if x <= xs[index]:
            t = (x - xs[index - 1]) / (xs[index] - xs[index - 1])
            return ys[index - 1] + t * (ys[index] - ys[index - 1])
    return ys[-1]


def _quadratic(samples, center, radius):
    rows = [(float((x - center) / radius), z, math.exp(-2 * ((x - center) / radius) ** 2))
            for x, z in samples if abs(x - center) <= radius + 1e-6]
    if len(rows) < 5:
        return None
    # Fit z = a*t^2 + b*t + c, using scaled coordinates for conditioning.
    sums = [sum(weight * t ** power for t, _, weight in rows) for power in range(5)]
    rhs = [sum(weight * z * t ** power for t, z, weight in rows) for power in (2, 1, 0)]
    matrix = [[sums[4], sums[3], sums[2], rhs[0]],
              [sums[3], sums[2], sums[1], rhs[1]], [sums[2], sums[1], sums[0], rhs[2]]]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        if abs(matrix[column][column]) < 1e-10:
            return None
        scale = matrix[column][column]
        matrix[column] = [value / scale for value in matrix[column]]
        for row in range(3):
            if row != column:
                scale = matrix[row][column]
                matrix[row] = [a - scale * b for a, b in zip(matrix[row], matrix[column])]
    return [matrix[row][3] for row in range(3)]


def spinal_surface_candidates(sections, parameters=None, check_cancel=lambda: None):
    settings = {**PARAMETERS, **(parameters or {})}
    priors = sections["joint_priors_sh_mm"]
    heights, laterals = [p[1] for p in priors], [p[0] for p in priors]
    rows = []
    scales = settings["reference_feature_scales_mm"]
    radius = max(scales)
    for profile in sections["profiles"]:
        check_cancel()
        height = profile["height_mm"]
        prior = _linear(heights, laterals, height)
        candidates = []
        noise_values = []
        for segment in profile["segments"]:
            samples = segment["samples_sd_mm"]
            if len(samples) < 7:
                continue
            noise = 1.4826 * median(abs(b[1] - (a[1] + c[1]) / 2)
                                    for a, b, c in zip(samples, samples[1:], samples[2:]))
            noise_values.append(noise)
            threshold = max(settings["reference_minimum_prominence_mm"], 2.5 * noise)
            for lateral, _ in samples:
                if (abs(lateral - prior) > settings["reference_search_radius_mm"]
                        or lateral - samples[0][0] < radius or samples[-1][0] - lateral < radius):
                    continue  # A cut boundary cannot create a central groove candidate.
                fits = [_quadratic(samples, lateral, scale) for scale in scales]
                if any(fit is None for fit in fits):
                    continue
                prominences = [-fit[0] for fit in fits]
                prominence = min(prominences)
                if prominence < threshold:
                    continue
                curvature = 2 * fits[-1][0] / radius ** 2 / (1 + (fits[-1][1] / radius) ** 2) ** 1.5
                depth = profile_depth(profile, lateral)
                if depth is None:
                    continue
                candidates.append({"height_mm": height, "lateral_mm": lateral, "depth_mm": depth,
                                   "point_camera_mm": camera_point(sections["frame"], lateral, height, depth),
                                   "prominence_mm": prominence, "curvature_per_mm": curvature,
                                   "evidence_strength": min(8.0, prominence / threshold),
                                   "prior_lateral_mm": prior})
        # Multi-scale negative curvature peaks, separated by a physical distance.
        selected = []
        for candidate in sorted(candidates, key=lambda p: (-p["evidence_strength"], abs(p["lateral_mm"] - prior), p["lateral_mm"])):
            if all(abs(candidate["lateral_mm"] - item["lateral_mm"]) >= 15 for item in selected):
                selected.append(candidate)
            if len(selected) >= settings["reference_maximum_candidates"]:
                break
        rows.append({"height_mm": height, "prior_lateral_mm": prior,
                     "noise_mm": median(noise_values) if noise_values else None,
                     "candidates": sorted(selected, key=lambda p: p["lateral_mm"])})
    return rows


def _paths(rows, settings, check_cancel):
    paths, states, previous_height = [], [], None
    def initial(row):
        return [(_cost(point, settings), [point]) for point in row["candidates"]]
    for row in rows:
        check_cancel()
        if not row["candidates"]:
            continue
        height = row["height_mm"]
        if states and height - previous_height > settings["reference_maximum_gap_mm"]:
            paths.append(min(states, key=lambda state: state[0])[1])
            states = []
        if not states:
            states = initial(row)
        else:
            next_states = {}
            for cost, path in states:
                last = path[-1]
                dh = height - last["height_mm"]
                for index, point in enumerate(row["candidates"]):
                    slope = (point["lateral_mm"] - last["lateral_mm"]) / dh
                    if abs(slope) > settings["reference_maximum_slope"]:
                        continue
                    previous_slope = ((last["lateral_mm"] - path[-2]["lateral_mm"]) /
                                      (last["height_mm"] - path[-2]["height_mm"])) if len(path) > 1 else slope
                    total = cost + _cost(point, settings) + 0.5 * slope ** 2 + 3 * (slope - previous_slope) ** 2
                    key = (last["lateral_mm"], index)
                    if key not in next_states or total < next_states[key][0]:
                        next_states[key] = (total, [*path, point])
            if not next_states:
                paths.append(min(states, key=lambda state: state[0])[1])
                states = initial(row)
            else:
                states = list(next_states.values())
        previous_height = height
    if states:
        paths.append(min(states, key=lambda state: state[0])[1])
    return paths


def _cost(point, settings):
    # Bone joints are only a weak prior; depth evidence determines the path.
    prior = (point["lateral_mm"] - point["prior_lateral_mm"]) / settings["reference_search_radius_mm"]
    return -point["evidence_strength"] + 0.15 * prior ** 2


def _smooth(path, weight):
    n = len(path)
    original = [point["lateral_mm"] for point in path]
    weights = [min(4.0, point["evidence_strength"]) for point in path]
    base_step = median(path[i]["height_mm"] - path[i - 1]["height_mm"] for i in range(1, n))
    terms = []
    for i in range(1, n - 1):
        left = base_step / (path[i]["height_mm"] - path[i - 1]["height_mm"])
        right = base_step / (path[i + 1]["height_mm"] - path[i]["height_mm"])
        terms.append((i, (left, -left - right, right)))
    def multiply(values):
        result = [w * x for w, x in zip(weights, values)]
        for i, coefficients in terms:
            product = weight * sum(coefficients[j] * values[i + j - 1] for j in range(3))
            for j in range(3):
                result[i + j - 1] += coefficients[j] * product
        return result
    rhs = [w * x for w, x in zip(weights, original)]
    result = list(original)
    residual = [a - b for a, b in zip(rhs, multiply(result))]
    direction = list(residual)
    squared = sum(value ** 2 for value in residual)
    for _ in range(200):
        if squared < 1e-12:
            break
        product = multiply(direction)
        alpha = squared / sum(a * b for a, b in zip(direction, product))
        result = [a + alpha * b for a, b in zip(result, direction)]
        residual = [a - alpha * b for a, b in zip(residual, product)]
        next_squared = sum(value ** 2 for value in residual)
        direction = [a + next_squared / squared * b for a, b in zip(residual, direction)]
        squared = next_squared
    return result


def trace_spinal_surface_line(sections, candidates, parameters=None, check_cancel=lambda: None):
    settings = {**PARAMETERS, **(parameters or {})}
    frame, segments = sections["frame"], []
    raw_paths = _paths(candidates, settings, check_cancel)
    for path in raw_paths:
        if len(path) < 3 or path[-1]["height_mm"] - path[0]["height_mm"] < settings["reference_minimum_segment_mm"]:
            continue
        smooth = _smooth(path, settings["reference_smoothing_weight"])
        maximum = settings["reference_maximum_smoothing_shift_mm"]
        xs = [max(p["lateral_mm"] - maximum, min(p["lateral_mm"] + maximum, value)) for p, value in zip(path, smooth)]
        hs = [point["height_mm"] for point in path]
        by_height = {point["height_mm"]: point for point in path}
        segment = []
        for profile in sections["profiles"]:
            check_cancel()
            height = profile["height_mm"]
            if not hs[0] <= height <= hs[-1]:
                continue
            lateral = _linear(hs, xs, height)
            depth = profile_depth(profile, lateral)
            if depth is None:
                if len(segment) >= 2:
                    segments.append(segment)
                segment = []
                continue
            observed = by_height.get(height)
            segment.append({"point_shd_mm": [lateral, height, depth],
                            "point_camera_mm": camera_point(frame, lateral, height, depth),
                            "interpolated": observed is None,
                            "evidence_strength": observed["evidence_strength"] if observed else None})
        if len(segment) >= 2:
            segments.append(segment)
    segments = [segment for segment in segments
                if segment[-1]["point_shd_mm"][1] - segment[0]["point_shd_mm"][1] >= settings["reference_minimum_segment_mm"]]
    span = sum(segment[-1]["point_shd_mm"][1] - segment[0]["point_shd_mm"][1] for segment in segments)
    profiles = sections["profiles"]
    full_span = profiles[-1]["height_mm"] - profiles[0]["height_mm"] if len(profiles) > 1 else 0
    coverage = span / full_span if full_span else 0
    reasons = []
    if span < settings["reference_minimum_span_mm"] or coverage < settings["reference_minimum_coverage"]:
        reasons.append("Insufficient continuous depth/curvature evidence for a spinal surface line ({:.0f} mm, {:.0%} coverage).".format(span, coverage))
    accepted = not reasons
    # Keep rejected candidate diagnostics, but do not publish a rejected curve as an estimate.
    return {"schema_version": "pdse.spinal-surface-line.v1", "position_unit": "mm", "frame": frame,
            "method": "multiscale-depth-curvature-dynamic-path.v1", "accepted": accepted,
            "source_artifacts": ["surface.json", "height-contours.json"], "parameters": settings,
            "segments": segments if accepted else [], "candidate_rows": candidates,
            "rejection_reasons": reasons,
            "quality": {"supported_span_mm": span, "coverage": coverage,
                        "observed_rows": sum(not p["interpolated"] for line in segments for p in line),
                        "interpolated_rows": sum(p["interpolated"] for line in segments for p in line)},
            "limitations": "Unvalidated spinal surface estimate. Clothing, occlusion and weak grooves affect the result; evidence scores are not probabilities."}
