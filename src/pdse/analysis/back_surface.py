"""Conservative visible-back candidates from one depth-aligned body instance."""

from collections import deque
import math
import struct

from pdse.utils.geometry.transforms import cross, dot, in_frame, normal_aligned_frame, unit


PARAMETERS = {"minimum_joint_confidence": 2, "lateral_margin_mm": 20,
              "depth_half_extent_mm": 300, "maximum_yaw_degrees": 50,
              "neighbor_depth_jump_mm": 40, "minimum_back_points": 150,
              "preview_points": 8000}
REQUIRED_JOINTS = ("NECK", "SHOULDER_LEFT", "SHOULDER_RIGHT", "HIP_LEFT", "HIP_RIGHT",
                   "PELVIS", "SPINE_CHEST", "SPINE_NAVEL")


def back_cloud(xyz, mask, body, joint_names, plane, parameters=None, check_cancel=lambda: None):
    settings = {**PARAMETERS, **(parameters or {})}
    if (xyz.format != "XYZ16" or mask.format != "CUSTOM8"
            or (xyz.width, xyz.height, xyz.timestamp_usec) != (mask.width, mask.height, mask.timestamp_usec)
            or xyz.stride_bytes < xyz.width * 6 or mask.stride_bytes < mask.width
            or len(xyz.data) != xyz.stride_bytes * xyz.height
            or len(mask.data) != mask.stride_bytes * mask.height):
        raise ValueError("Organized XYZ does not match the body mask")
    joints = {}
    for name in REQUIRED_JOINTS:
        try:
            index = joint_names.index(name)
            position = body["joint_positions"][index]
            confidence = body["joint_confidences"][index]
            valid = body.get("joint_validity", [True] * len(joint_names))[index]
            if (type(confidence) is not int or not settings["minimum_joint_confidence"] <= confidence <= 3
                    or type(valid) is not bool or not valid or len(position) != 3
                    or not all(type(value) in (int, float) and math.isfinite(value) for value in position)):
                raise ValueError("Unreliable torso joint: " + name)
            joints[name] = list(position)
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Missing or invalid torso joint: " + name) from error
    frame = normal_aligned_frame(plane["n"])
    up = unit(plane["n"])
    floor_offset = plane["d"] / math.sqrt(dot(plane["n"], plane["n"]))
    average = lambda a, b: [(x + y) / 2 for x, y in zip(a, b)]
    shoulders = average(joints["SHOULDER_LEFT"], joints["SHOULDER_RIGHT"])
    hips = average(joints["HIP_LEFT"], joints["HIP_RIGHT"])
    shoulder_vector = [b - a for a, b in zip(joints["SHOULDER_LEFT"], joints["SHOULDER_RIGHT"])]
    hip_vector = [b - a for a, b in zip(joints["HIP_LEFT"], joints["HIP_RIGHT"])]
    horizontal = lambda vector: [value - dot(vector, up) * up[i] for i, value in enumerate(vector)]
    lateral = unit(horizontal(shoulder_vector))
    hip_axis = unit(horizontal(hip_vector))
    if dot(lateral, hip_axis) < 0.5:
        raise ValueError("Shoulder and hip left/right directions are inconsistent")
    facing = dot(lateral, frame["x"])
    if facing <= 0:
        raise ValueError("Expected a back-facing photo; joint ordering suggests a front view")
    yaw = math.degrees(math.acos(min(1, max(-1, facing))))
    if yaw > settings["maximum_yaw_degrees"]:
        raise ValueError("Torso is too side-on for back-surface analysis")
    forward = unit(cross(lateral, [-value for value in up]))
    shoulder_width = math.sqrt(dot(horizontal(shoulder_vector), horizontal(shoulder_vector)))
    hip_width = math.sqrt(dot(horizontal(hip_vector), horizontal(hip_vector)))
    shoulder_h, hip_h = dot(shoulders, up), dot(hips, up)
    length = shoulder_h - hip_h
    if not 200 <= length <= 1000 or not 150 <= shoulder_width <= 800 or not 80 <= hip_width <= 600:
        raise ValueError("Torso dimensions are invalid or insufficiently visible")
    lower = hip_h - 0.08 * length
    upper = min(dot(joints["NECK"], up), shoulder_h + 0.12 * length)
    label = body["mask_label"]
    points, pixels, by_pixel, candidates = [], [], {}, set()
    width, height = xyz.width, xyz.height
    for v in range(height):
        if v % 16 == 0:
            check_cancel()
        for u in range(width):
            if mask.data[v * mask.stride_bytes + u] != label:
                continue
            point = list(struct.unpack_from("<hhh", xyz.data, v * xyz.stride_bytes + u * 6))
            if point[2] <= 0:
                continue
            pixel = v * width + u
            by_pixel[pixel] = len(points)
            points.append(point)
            pixels.append([u, v])
            level = dot(point, up)
            if not lower <= level <= upper:
                continue
            fraction = max(0, min(1, (level - hip_h) / length))
            center = [hips[i] + fraction * (shoulders[i] - hips[i]) for i in range(3)]
            half_width = ((1 - fraction) * max(0.8 * hip_width, 0.35 * shoulder_width)
                          + fraction * 0.5 * shoulder_width + settings["lateral_margin_mm"])
            delta = [point[i] - center[i] for i in range(3)]
            if abs(dot(delta, lateral)) <= half_width and abs(dot(delta, forward)) <= settings["depth_half_extent_mm"]:
                candidates.add(pixel)
    # Keep one-pixel body boundaries/depth discontinuities out of the measured surface.
    jump = settings["neighbor_depth_jump_mm"]
    interior = set()
    for pixel in candidates:
        u, v = pixel % width, pixel // width
        neighbors = (pixel - 1, pixel + 1, pixel - width, pixel + width)
        z = points[by_pixel[pixel]][2]
        if (0 < u < width - 1 and 0 < v < height - 1
                and all(neighbor in by_pixel and abs(points[by_pixel[neighbor]][2] - z) <= jump for neighbor in neighbors)):
            interior.add(pixel)
    # Reject disconnected fragments; use the largest torso component without filling holes.
    remaining, largest = set(interior), []
    while remaining:
        check_cancel()
        first = remaining.pop()
        queue, component = deque([first]), [first]
        while queue:
            pixel = queue.popleft()
            z = points[by_pixel[pixel]][2]
            for neighbor in (pixel - 1, pixel + 1, pixel - width, pixel + width):
                if neighbor in remaining and abs(points[by_pixel[neighbor]][2] - z) <= jump:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    component.append(neighbor)
            if len(component) % 2048 == 0:
                check_cancel()
        if len(component) > len(largest):
            largest = component
    if len(largest) < settings["minimum_back_points"]:
        raise ValueError("Not enough connected back-surface points after torso filtering")
    heights = [dot(points[by_pixel[pixel]], up) for pixel in largest]
    if max(heights) - min(heights) < 0.5 * length:
        raise ValueError("Back surface has insufficient vertical coverage")
    check_cancel()
    back_indices = sorted(by_pixel[pixel] for pixel in largest)
    quality = {"body_points": len(points), "roi_points": len(candidates), "back_points": len(back_indices),
               "boundary_or_fragment_points_removed": len(candidates) - len(back_indices),
               "yaw_degrees": yaw, "height_range_mm": [min(heights) + floor_offset, max(heights) + floor_offset]}
    return {"coordinate_system": "floor_aligned_camera_origin", "position_unit": "mm", "y_direction": "-n",
            "width": width, "height": height, "points_camera_mm": points,
            "points_mm": [in_frame(point, frame) for point in points], "pixels": pixels,
            "back_indices": back_indices, "transform": frame,
            "roi": {"joints_mm": {name: in_frame(point, frame) for name, point in joints.items()},
                    "lateral_axis_camera": lateral, "depth_axis_camera": forward,
                    "lower_height_mm": lower + floor_offset, "upper_height_mm": upper + floor_offset},
            "quality": quality}
