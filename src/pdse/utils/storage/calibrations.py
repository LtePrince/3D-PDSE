"""Atomic live snapshots and immutable per-attempt calibration results."""

import json
import math
import os
from pathlib import Path

from pdse.utils.storage.permissions import OUTPUT_FILE_MODE


def list_calibrations(directory):
    """Discover accepted floor references independently of in-memory camera jobs."""
    items = []
    for path in Path(directory).glob("*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if path.stat().st_size > 1024 * 1024:
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result["schema_version"] != "pdse.floor-calibration.v1" or result["status"] != "accepted"
                    or result["coordinate_system"] != "depth_camera" or result["position_unit"] != "mm"):
                continue
            plane = result["plane"]
            n, p, d = plane["n"], plane["p"], plane["d"]
            values = [*n, *p, d, result["created"]]
            if (len(n) != 3 or len(p) != 3 or plane["p_unit"] != "mm" or plane["d_unit"] != "mm"
                    or not all(type(value) in (int, float) and math.isfinite(value) for value in values)
                    or abs(math.sqrt(sum(value * value for value in n)) - 1) > 1e-3
                    or d <= 0 or abs(sum(a * b for a, b in zip(n, p)) + d) > 1e-3
                    or not isinstance(result["serial_number"], str)):
                continue
            items.append({"id": path.stem, "path": str(path), "result": result})
        except (OSError, ValueError, KeyError, TypeError):
            continue  # An incomplete or unrelated JSON must not hide valid references.
    return sorted(items, key=lambda item: (-item["result"]["created"], item["id"]))


def publish_snapshot(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_calibration(directory, session_id, attempt_id, result):
    if result.get("status") != "accepted" or result.get("plane") is None:
        raise ValueError("Only accepted calibration results can be saved")
    if any(len(value) != 32 or any(c not in "0123456789abcdef" for c in value) for value in (session_id, attempt_id)):
        raise ValueError("Invalid calibration identifier")
    path = Path(directory) / (session_id + "-" + attempt_id + ".json")
    temporary = path.with_suffix(".tmp")
    created = False
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            created = True
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.chmod(OUTPUT_FILE_MODE)
        os.link(temporary, path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    return path
