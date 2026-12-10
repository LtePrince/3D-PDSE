"""A measured, pixel-connected back surface; no hole filling or SDK calls."""

import bisect
import math
from statistics import median

from pdse.utils.geometry.transforms import dot, unit


PARAMETERS = {"mesh_maximum_edge_mm": 45.0, "mesh_maximum_depth_jump_mm": 40.0,
              "maximum_surface_points": 150000, "section_step_mm": 10.0,
              "profile_sample_step_mm": 5.0, "display_section_step_mm": 20.0,
              "depth_contour_step_mm": 10.0, "minimum_contour_length_mm": 30.0}


def camera_point(frame, lateral, height, depth):
    return [frame["origin_camera_mm"][i] + lateral * frame["lateral_axis_camera"][i]
            + (height - frame["origin_height_mm"]) * frame["up_axis_camera"][i]
            + depth * frame["depth_axis_camera"][i] for i in range(3)]


def build_back_surface(cloud, parameters=None, check_cancel=lambda: None):
    settings = {**PARAMETERS, **(parameters or {})}
    indices = cloud["back_indices"]
    if not 3 <= len(indices) <= settings["maximum_surface_points"]:
        raise ValueError("Back surface point count is outside the supported range")
    up = unit(cloud["floor_calibration"]["result"]["plane"]["n"])
    lateral = unit(cloud["roi"]["lateral_axis_camera"])
    depth_axis = unit(cloud["roi"]["depth_axis_camera"])
    if max(abs(dot(a, b)) for a, b in ((up, lateral), (up, depth_axis), (lateral, depth_axis))) > 1e-5:
        raise ValueError("Back surface axes must be orthogonal")
    # ROI joints use the saved floor frame. Invert that rotation once.
    joints = cloud["roi"]["joints_mm"]
    hip = [(a + b) / 2 for a, b in zip(joints["HIP_LEFT"], joints["HIP_RIGHT"])]
    rotation = cloud["transform"]
    origin = [sum(hip[j] * rotation[axis][i] for j, axis in enumerate(("x", "y", "z"))) for i in range(3)]
    plane = cloud["floor_calibration"]["result"]["plane"]
    offset = plane["d"] / math.sqrt(dot(plane["n"], plane["n"]))
    frame = {"origin_camera_mm": origin, "origin_height_mm": dot(origin, up) + offset,
             "lateral_axis_camera": lateral, "up_axis_camera": up, "depth_axis_camera": depth_axis,
             "depth_definition": "Signed distance along the fixed torso depth axis; positive into the torso."}
    vertices, points, pixels, lookup = [], [], [], {}
    for index in indices:
        if len(vertices) % 1024 == 0:
            check_cancel()
        point, pixel = cloud["points_camera_mm"][index], tuple(cloud["pixels"][index])
        if pixel in lookup or not all(math.isfinite(value) for value in point):
            raise ValueError("Invalid or repeated back surface point")
        delta = [point[i] - origin[i] for i in range(3)]
        lookup[pixel] = len(vertices)
        vertices.append([dot(delta, lateral), dot(point, up) + offset, dot(delta, depth_axis)])
        points.append(point)
        pixels.append(list(pixel))
    maximum_edge = settings["mesh_maximum_edge_mm"] ** 2
    jump = settings["mesh_maximum_depth_jump_mm"]
    triangles, rejected = [], 0
    for number, ((u, v), a) in enumerate(lookup.items()):
        if number % 512 == 0:
            check_cancel()
        b, c, d = (lookup.get(pixel) for pixel in ((u + 1, v), (u, v + 1), (u + 1, v + 1)))
        # Complete pixel cells only: never close an invalid pixel or mask hole.
        if None in (b, c, d):
            continue
        for face in ((a, b, d), (a, d, c)):
            edges = [(face[i], face[(i + 1) % 3]) for i in range(3)]
            if any(sum((points[x][k] - points[y][k]) ** 2 for k in range(3)) > maximum_edge
                   or abs(points[x][2] - points[y][2]) > jump for x, y in edges):
                rejected += 1
                continue
            # The later (s,h) representation must be locally single-valued.
            p, q, r = (vertices[index] for index in face)
            area = abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
            if area < 1e-6:
                rejected += 1
                continue
            triangles.append(list(face))
    if not triangles:
        raise ValueError("No connected back surface triangles survived depth/spacing checks")
    priors = []
    for name in ("PELVIS", "SPINE_NAVEL", "SPINE_CHEST", "NECK"):
        joint = joints[name]
        point = [sum(joint[j] * rotation[axis][i] for j, axis in enumerate(("x", "y", "z"))) for i in range(3)]
        priors.append([dot([point[i] - origin[i] for i in range(3)], lateral), dot(point, up) + offset])
    return {"schema_version": "pdse.back-surface.v1", "position_unit": "mm", "frame": frame,
            "points_camera_mm": points, "vertices_shd_mm": vertices, "pixels": pixels, "triangles": triangles,
            "joint_priors_sh_mm": sorted(priors, key=lambda item: item[1]),
            "quality": {"vertices": len(vertices), "triangles": len(triangles), "rejected_triangles": rejected}}


def profile_segments(lines, height, step):
    """Resample only monotone measured pieces, never sort across a fold or gap."""
    results = []
    for line in lines:
        if len(line) < 2:
            continue
        if line[-1][0] < line[0][0]:
            line = list(reversed(line))
        if any(b[0] < a[0] - 1e-5 or (abs(b[0] - a[0]) < 1e-5 and abs(b[2] - a[2]) > 1)
               for a, b in zip(line, line[1:])):
            continue
        points = []
        for point in line:
            if points and abs(point[0] - points[-1][0]) < 1e-5:
                continue
            points.append(point)
        if len(points) < 2:
            continue
        xs = [point[0] for point in points]
        samples = []
        for index in range(math.ceil(xs[0] / step), math.floor(xs[-1] / step) + 1):
            x = index * step
            right = min(len(points) - 1, max(1, bisect.bisect_left(xs, x)))
            a, b = points[right - 1], points[right]
            t = (x - a[0]) / (b[0] - a[0])
            samples.append([x, a[2] + t * (b[2] - a[2])])
        if len(samples) >= 3:
            results.append({"samples_sd_mm": samples,
                            "measured_sd_mm": [[p[0], p[2]] for p in points],
                            "measured_spacing_mm": median(b - a for a, b in zip(xs, xs[1:]))})
    return {"height_mm": height, "segments": results}


def profile_depth(profile, lateral):
    values = []
    for segment in profile["segments"]:
        samples = segment.get("measured_sd_mm", segment["samples_sd_mm"])
        if not samples[0][0] <= lateral <= samples[-1][0]:
            continue
        right = min(len(samples) - 1, max(1, bisect.bisect_left([p[0] for p in samples], lateral)))
        a, b = samples[right - 1], samples[right]
        values.append(a[1] + (lateral - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
    if not values or max(values) - min(values) > 1.0:
        return None
    return sum(values) / len(values)
