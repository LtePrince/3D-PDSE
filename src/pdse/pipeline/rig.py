"""Offline rig workflows. Inputs are immutable pairs, independent of the camera process."""

from pdse.utils.adapters.k4a.geometry import DepthProjector, color_geometry
from pdse.utils.geometry.rig_calibration import MIN_PAIRS, RigCalibrator
from pdse.utils.geometry.rig_overlap import evaluate_overlap
from pdse.utils.storage.rigs import cameras


MAX_BOARD_PAIRS = 40


def check_board_sequence(capture, square_mm):
    if not MIN_PAIRS <= capture["count"] <= MAX_BOARD_PAIRS:
        raise ValueError("Select a sequence of {}–{} board pairs".format(MIN_PAIRS, MAX_BOARD_PAIRS))
    if type(square_mm) not in (float, int) or not 5 <= square_mm <= 200:
        raise ValueError("Measured square size must be 5–200 mm")


def check_overlap_inputs(capture, calibration, index):
    if cameras(capture) != cameras(calibration):
        raise ValueError("Camera order or factory calibration differs from the selected extrinsics")
    if type(index) is not int or not 1 <= index <= capture["count"]:
        raise ValueError("Pair index outside the selected sequence")


def calibrate_rig(repository, capture, strategy: RigCalibrator, geometry=color_geometry, progress=None):
    lenses = None
    for index in range(1, capture["count"] + 1):
        (a, lens_a), (b, lens_b) = repository.pair(capture, index)
        if lenses is None:
            lenses = geometry(lens_a), geometry(lens_b)
        strategy.add_pair(index, a.color.data, b.color.data)
        if progress:
            progress(index)
    if not lenses:
        raise ValueError("Empty rig capture")
    return {**strategy.solve(*lenses), **cameras(capture), "capture_id": capture["id"],
            "transform": "depth_b_to_depth_a", "position_unit": "mm"}


def check_overlap(repository, capture, calibration, index, projector=DepthProjector, measure=evaluate_overlap):
    check_overlap_inputs(capture, calibration, index)
    images = []
    for frame, lens in repository.pair(capture, index):
        with projector(lens) as projection:
            images.append(projection.project(frame.depth))
    metrics = measure(*images, calibration["rotation"], calibration["translation_mm"])
    return {**metrics, "capture_id": capture["id"], "calibration_id": calibration["id"], "pair_index": index}
