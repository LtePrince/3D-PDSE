"""Fit SKEL to one saved K4ABT observation on CUDA."""

import json
import sys
from argparse import Namespace

from pdse.cli.skeleton import parse_args
from pdse.pipeline.skeleton_fitting import fit_skeleton
from pdse.types.config import SKELConfig
from pdse.types.skeleton import SkeletonFitError
from pdse.utils.storage.skel_models import model_dir


def run(args: Namespace) -> int:
    try:
        config = SKELConfig(args.model_dir or model_dir(args.version), args.gender, args.version)
        result = fit_skeleton(args.input, args.output, config, frame_id=args.frame_id, body_id=args.body_id,
                              fit_strategy=args.fit_strategy, resource_root=args.resource_root)
        summary = {"status": result["status"], "result": str(args.output / "result.json"),
                   "fit_strategy": args.fit_strategy,
                   "quality": result["quality"], "optimization": result["optimization"]}
        print(json.dumps(summary, allow_nan=False))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error, SkeletonFitError):
            code = error.code
        elif isinstance(error, FileExistsError):
            code = "output_exists"
        else:
            code = "io_error" if isinstance(error, OSError) else "fit_failed"
        print(json.dumps({"status": "failed", "code": code, "message": str(error),
                          "details": getattr(error, "details", {})}, allow_nan=False), file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
