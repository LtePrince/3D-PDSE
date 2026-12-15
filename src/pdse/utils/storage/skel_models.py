"""Local SKEL weight directories and available templates."""

from pathlib import Path

from pdse.types.config import SKEL_GENDERS, SKEL_VERSIONS, SKELConfig


def model_root() -> Path:
    return Path(__file__).resolve().parents[4] / "models" / "skel"


def model_dir(version: str) -> Path:
    return model_root() / ("v" + version)


def available_templates() -> list:
    """Report trusted local weight files without importing SKEL or probing CUDA."""
    templates = []
    for version in SKEL_VERSIONS:
        directory = model_dir(version)
        for gender in SKEL_GENDERS:
            path = SKELConfig(directory, gender, version).weights_path
            if (not directory.is_symlink() and not path.is_symlink()
                    and path.is_file() and path.stat().st_size > 0):
                templates.append({"version": version, "gender": gender})
    return templates
