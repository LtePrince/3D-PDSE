"""Isolated photo-analysis worker; no model inference or camera acquisition."""

import argparse
import json
from pathlib import Path
import signal
import threading

from pdse.pipeline.back_surface import analyze_photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    request = json.loads((args.output / "request.json").read_text(encoding="utf-8"))
    try:
        analyze_photo(request, args.output, stop)
    except InterruptedError:
        return 130
    except Exception as error:
        print(str(error), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
