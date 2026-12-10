"""Dense gravity profiles are the computational input to spinal surface tracing."""

import math

from pdse.utils.geometry.contours import levels_between, mesh_contours
from pdse.utils.geometry.surface import PARAMETERS, build_back_surface, camera_point, profile_segments


def extract_back_contours(cloud, parameters=None, check_cancel=lambda: None):
    settings = {**PARAMETERS, **(parameters or {})}
    surface = build_back_surface(cloud, settings, check_cancel)
    vertices, triangles, frame = surface["vertices_shd_mm"], surface["triangles"], surface["frame"]
    heights = levels_between(min(p[1] for p in vertices), max(p[1] for p in vertices), settings["section_step_mm"])
    depths = levels_between(min(p[2] for p in vertices), max(p[2] for p in vertices), settings["depth_contour_step_mm"])
    sections = mesh_contours(vertices, triangles, 1, heights, settings["minimum_contour_length_mm"], check_cancel)
    isolines = mesh_contours(vertices, triangles, 2, depths, settings["minimum_contour_length_mm"], check_cancel)
    profiles = [profile_segments(section["lines_shd_mm"], section["value_mm"], settings["profile_sample_step_mm"])
                for section in sections]
    if sum(bool(profile["segments"]) for profile in profiles) < 5:
        raise ValueError("Insufficient measured horizontal sections for back analysis")
    def display_lines(groups, display_step=None):
        result = []
        for group in groups:
            if display_step and abs(group["value_mm"] / display_step - round(group["value_mm"] / display_step)) > 1e-6:
                continue
            for line in group["lines_shd_mm"]:
                step = max(1, math.ceil(len(line) / 250))
                simplified = line[::step]
                if simplified[-1] != line[-1]:
                    simplified = [*simplified, line[-1]]
                result.append({"value_mm": group["value_mm"], "points_shd_mm": simplified,
                               "points_camera_mm": [camera_point(frame, *point) for point in simplified]})
        return result
    metadata = {"schema_version": "pdse.back-contours.v1", "position_unit": "mm", "frame": frame,
                "source_artifact": "cloud.json", "method": "pixel-mesh-marching-triangles.v1"}
    height_result = {**metadata, "interval_mm": settings["section_step_mm"], "profiles": profiles,
                     "sections": sections, "joint_priors_sh_mm": surface["joint_priors_sh_mm"]}
    depth_result = {**metadata, "interval_mm": settings["depth_contour_step_mm"], "contours": isolines}
    quality = {**surface["quality"], "valid_sections": sum(bool(p["segments"]) for p in profiles),
               "height_sections": len(profiles), "depth_levels": sum(bool(g["lines_shd_mm"]) for g in isolines),
               "depth_range_mm": [min(p[2] for p in vertices), max(p[2] for p in vertices)]}
    step = max(1, math.ceil(len(vertices) / 4000))
    preview = {**metadata, "floor_calibration": cloud["floor_calibration"], "quality": quality,
               "points_camera_mm": surface["points_camera_mm"][::step],
               "height_lines": display_lines(sections, settings["display_section_step_mm"]),
               "depth_lines": display_lines(isolines)}
    return surface, height_result, depth_result, preview
