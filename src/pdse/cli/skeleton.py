"""Shared arguments for the skeleton command and the standalone fit worker."""

import argparse
from pathlib import Path

from pdse.types.config import DEFAULT_SKEL_FIT_STRATEGY, SKEL_FIT_STRATEGIES, SKEL_GENDERS, SKEL_VERSIONS


def add_skeleton_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="Original pdse.keypoints.v1 JSON")
    parser.add_argument("--frame-id", type=int, help="Capture ID (required for recordings)")
    parser.add_argument("--body-id", type=int, help="Tracking ID (required for multiple bodies)")
    parser.add_argument("--fit-strategy", choices=SKEL_FIT_STRATEGIES, default=DEFAULT_SKEL_FIT_STRATEGY,
                        help="Direct keypoints or local refinement from matched depth and masks (default: %(default)s)")
    parser.add_argument("--resource-root", type=Path,
                        help="Media and mask library for local refinement (default: parent of json/)")
    parser.add_argument("--model-dir", type=Path, help="Trusted model directory (default: models/skel/v<version>)")
    parser.add_argument("--gender", choices=SKEL_GENDERS, required=True, help="SKEL template")
    parser.add_argument("--version", choices=SKEL_VERSIONS, required=True, help="SKEL model version")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit SKEL to one saved K4ABT observation on CUDA.")
    add_skeleton_arguments(parser)
    return parser.parse_args(argv)
