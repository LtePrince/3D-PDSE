"""Permissions for published PDSE data shared through a Docker bind mount."""

from pathlib import Path


OUTPUT_DIR_MODE = 0o755
OUTPUT_FILE_MODE = 0o644


def create_output_directory(path: Path, *, parents=False, exist_ok=False) -> None:
    """Apply the output mode despite umask, leaving existing directories untouched."""
    if parents and not path.parent.exists():
        create_output_directory(path.parent, parents=True, exist_ok=True)
    try:
        path.mkdir(mode=OUTPUT_DIR_MODE)
    except FileExistsError:
        if not exist_ok or not path.is_dir():
            raise
    else:
        path.chmod(OUTPUT_DIR_MODE)
