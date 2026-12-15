"""CLI entrypoints for keypoints, single-frame SKEL fitting and the HTTP service."""

import argparse
from pathlib import Path
import sys

from pdse import __version__
from pdse.cli.skeleton import add_skeleton_arguments
from pdse.runtime import skeleton
from pdse.runtime.offline import analyze_recording
from pdse.types.config import K4ABTConfig, OfflineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pdse", description="RGBD photo and recording keypoint analysis")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("offline", help="Analyze an RGBD photo folder or K4A-compatible MKV")
    offline.add_argument("input", type=Path, help="RGBD photo folder or MKV with depth, IR and calibration")
    offline.add_argument("-o", "--output", type=Path, required=True, help="Output keypoint JSON")
    offline.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    offline.add_argument("--model", type=Path, default=Path("/usr/bin/dnn_model_2_0_op11.onnx"))
    offline.add_argument("--gpu-device-id", type=int, default=0)
    offline.add_argument("--timeout-ms", type=int, default=60000, help="Timeout per SDK enqueue/result call")
    offline.add_argument("--max-frames", type=int, help="Limit captures read, including captures missing depth")
    offline.add_argument("--overwrite", action="store_true", help="Replace an existing output after successful inference")
    offline.add_argument("--floor-calibration-dir", type=Path,
                         help="Accepted floor references (default: calibrations/ under the output resource root)")
    offline.add_argument("--masks-output", type=Path,
                         help="New mask group directory (default: masks/<source>-masks-<hash> under the output resource root)")
    add_skeleton_arguments(commands.add_parser("skeleton", help="Fit SKEL to one saved K4ABT observation"))
    service = commands.add_parser("serve", help="Run the local VisualPanel HTTP service")
    service.add_argument("--host", default="0.0.0.0")
    service.add_argument("--port", type=int, default=8000)
    service.add_argument("--base-dir", type=Path, help="Base for relative resource paths (default: PDSE_BASE_DIR or repository root)")
    service.add_argument("--allow-root", action="append", type=Path)
    service.add_argument("--origin", action="append", help="Allowed browser origin (repeatable)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "skeleton":
        return skeleton.run(args)
    if args.command == "serve":
        try:
            import uvicorn
            from pdse.api.app import create_app
        except ImportError:
            print("Install HTTP dependencies: python3 -m pip install -e '.[api]'", file=sys.stderr)
            return 1
        app = create_app(base_dir=args.base_dir, allowed_roots=args.allow_root, origins=args.origin)
        # SSE responses stay open; bound connection draining before lifespan
        # cleanup stops SDK jobs, so Ctrl+C cannot wait forever on a browser.
        uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=5)
        return 0
    try:
        config = OfflineConfig(
            model=K4ABTConfig(args.device, args.model, args.gpu_device_id, args.timeout_ms),
            max_frames=args.max_frames, overwrite=args.overwrite,
            floor_calibration_dir=args.floor_calibration_dir,
            masks_output=args.masks_output,
        )

        def report(count):
            if count % 30 == 0:
                print("Processed {} captures".format(count), file=sys.stderr, flush=True)

        summary = analyze_recording(args.input, args.output, config, progress=report)
    except KeyboardInterrupt:
        print("Analysis interrupted; incomplete output was discarded.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print("pdse: {}".format(error), file=sys.stderr)
        return 1
    print("Analyzed {} depth frames; {} frames with bodies; {} captures missing depth.".format(
        summary["analyzed_frames"], summary["frames_with_bodies"], summary["missing_depth_frames"],
    ))
    print("Results saved in {}".format(args.output.resolve()))
    print("Masks saved in {} ({})".format(summary["masks_path"], summary["masks_status"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
