"""Shared launch settings for isolated PDSE workers."""

import os
from pathlib import Path
import shutil
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[2]


def worker_environment():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SOURCE_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    return environment


def orbbec_command(module):
    wrapper = shutil.which("orbbec-exec") or SOURCE_ROOT.parent / "docker/orbbec-exec"
    return ["sh", str(wrapper), sys.executable, "-m", module]
