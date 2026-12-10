"""Implemented photo-analysis stages; later video steps remain independent."""

SCHEMA = "pdse.back-analysis.v2"
STAGES = ("masks", "back_cloud", "contours", "reference")
ARTIFACTS = {"mask-preview.json", "cloud-preview.json", "cloud.json", "surface.json",
             "height-contours.json", "depth-contours.json", "contours-preview.json", "reference-line.json"}
