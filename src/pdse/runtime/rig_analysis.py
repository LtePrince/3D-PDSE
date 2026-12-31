"""Solve saved camera geometry in the Microsoft SDK environment; isolate live leveling."""

import argparse
from pathlib import Path

from pdse.pipeline.rig import calibrate_rig, check_board_sequence, check_overlap
from pdse.runtime.rig_level import request_level
from pdse.utils.geometry.rig_calibration import ChArUcoCalibrator
from pdse.utils.storage.rigs import CAPTURES, CALIBRATIONS, RigRepository, save_json


def _progress(index):
    print("Processed {} captures".format(index), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--square-mm", type=float)
    action.add_argument("--calibration-id")
    parser.add_argument("--pair-index", type=int)
    parser.add_argument("--master-index", type=int)
    args = parser.parse_args(argv)
    repo = RigRepository(args.root)
    capture = repo.read(CAPTURES, args.capture_id)
    args.output.mkdir()
    if args.square_mm is not None:
        check_board_sequence(capture, args.square_mm)
        result = calibrate_rig(repo, capture, ChArUcoCalibrator(args.square_mm), progress=_progress)
        result["square_mm"] = args.square_mm
        if args.master_index is not None:
            level = request_level(repo.root, capture, args.master_index, args.output)
            if level is not None:
                result["level"] = level
    else:
        extrinsics = repo.read(CALIBRATIONS, args.calibration_id)
        result = check_overlap(repo, capture, extrinsics, args.pair_index)
        cloud = {key: result.pop(key) for key in ("points_a", "points_b")}
        save_json(args.output / "cloud.json", cloud)
        _progress(1)
    save_json(args.output / "result.json", result)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
