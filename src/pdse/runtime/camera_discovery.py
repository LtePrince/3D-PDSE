"""Read SDK camera identities in the same isolated environment as capture."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from pdse.inputs.cameras.config import is_camera_serial
from pdse.runtime.workers import orbbec_command, worker_environment


def _validated_devices(result):
    if isinstance(result, dict) and isinstance(result.get("error"), str) and result["error"]:
        raise RuntimeError(result["error"])
    devices = result.get("devices") if isinstance(result, dict) else None
    if not isinstance(devices, list) or len(devices) > 256:
        raise RuntimeError("Invalid camera discovery response")
    indices, serials = set(), set()
    for device in devices:
        if not isinstance(device, dict):
            raise RuntimeError("Invalid camera identity")
        index, serial = device.get("index"), device.get("serial_number")
        if type(index) is not int or not 0 <= index <= 255 or not is_camera_serial(serial):
            raise RuntimeError("Invalid camera index or serial number. Rescan cameras.")
        if index in indices or serial in serials:
            raise RuntimeError("Duplicate camera index or serial number. Rescan cameras.")
        indices.add(index)
        serials.add(serial)
    return {"devices": devices}


def discover_cameras():
    # The SDK also logs to stdout. Keep its output separate from the response.
    with TemporaryDirectory(prefix="pdse-devices-") as directory:
        output = Path(directory).resolve() / "devices.json"
        command = orbbec_command("pdse.runtime.camera_discovery") + ["--output", str(output)]
        try:
            subprocess.run(command, env=worker_environment(), timeout=15, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            result = json.loads(output.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Camera discovery timed out. Check USB connections and rescan.") from error
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            raise RuntimeError("Camera discovery failed. Check the Orbbec SDK and USB access.") from error
    return _validated_devices(result)


def main():
    from pdse.utils.adapters.k4a.sensor import camera_devices

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = camera_devices()
    except (OSError, RuntimeError, ValueError) as error:
        result = {"error": str(error)}
    args.output.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
