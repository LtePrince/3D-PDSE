"""Lossless, self-contained RGBD photos without native SDK or image dependencies."""

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from pdse.types.calibration import Calibration
from pdse.types.frames import Image, RGBDFrame
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE, create_output_directory


SCHEMA = "pdse.rgbd-photo.v1"
PHOTO_FILES = ("color.jpg", "depth.raw", "infrared.raw", "metadata.json")
MAX_PHOTO_BYTES = 64 * 1024 ** 2
_IMAGES = {"color": ("color.jpg", "MJPEG"), "depth": ("depth.raw", "DEPTH16"),
           "infrared": ("infrared.raw", "IR16")}


def _integer(value, name, minimum=0, maximum=2 ** 63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid photo {}".format(name))
    return value


def photo_metadata(path):
    """Validate the manifest and required regular files, without loading image buffers."""
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("RGBD photo input must be a regular photo directory")
    missing = [name for name in PHOTO_FILES if not (path / name).is_file() or (path / name).is_symlink()]
    if missing:
        raise ValueError("Incomplete RGBD photo; missing regular files: {}".format(", ".join(missing)))
    if (path / "metadata.json").stat().st_size > 1024 ** 2:
        raise ValueError("Photo metadata exceeds 1 MB")
    try:
        metadata = json.loads((path / "metadata.json").read_text())
        if metadata["schema_version"] != SCHEMA:
            raise ValueError("Unsupported RGBD photo schema")
        _integer(metadata["frame_id"], "frame ID")
        _integer(metadata["timestamp_usec"], "timestamp")
        calibration = metadata["calibration"]
        if calibration["format"] != "k4a-json" or not isinstance(calibration["raw_calibration"], dict) or not calibration["raw_calibration"]:
            raise ValueError("Photo requires raw K4A camera calibration")
        if calibration["depth_mode"] not in ("NFOV_UNBINNED", "NFOV_2X2BINNED", "WFOV_UNBINNED", "WFOV_2X2BINNED"):
            raise ValueError("Photo requires an active depth mode")
        if calibration["color_resolution"] not in ("720p", "1080p"):
            raise ValueError("Unsupported photo color resolution")
        raw_json = calibration["raw_calibration_json"]
        if not isinstance(raw_json, str) or json.loads(raw_json) != calibration["raw_calibration"]:
            raise ValueError("Photo raw calibration does not match its metadata")
        camera_calibration = Calibration(raw_json,
                                         calibration["depth_mode"], calibration["color_resolution"])
        if calibration["id"] != camera_calibration.identifier:
            raise ValueError("Photo calibration identifier does not match its contents")
        if metadata["depth_unit"] != "mm" or metadata["byte_order"] != "little":
            raise ValueError("Photo depth must use little-endian millimeters")
        total = 0
        for kind, (filename, format_name) in _IMAGES.items():
            image = metadata["images"][kind]
            if image["file"] != filename or image["format"] != format_name:
                raise ValueError("Invalid photo {} file or format".format(kind))
            width = _integer(image["width"], "width", 1, 4096)
            height = _integer(image["height"], "height", 1, 4096)
            stride = _integer(image["stride_bytes"], "stride", 0, 16384)
            _integer(image["timestamp_usec"], "image timestamp")
            size = (path / filename).stat().st_size
            if not 0 < size <= MAX_PHOTO_BYTES or image["size_bytes"] != size:
                raise ValueError("Photo {} data size does not match metadata".format(kind))
            if kind != "color" and (stride < width * 2 or size != stride * height):
                raise ValueError("Photo {} must retain its original 16-bit image buffer".format(kind))
            digest = image["sha256"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid photo image checksum")
            total += size
        depth, infrared = (metadata["images"][kind] for kind in ("depth", "infrared"))
        if (depth["width"], depth["height"]) != (infrared["width"], infrared["height"]):
            raise ValueError("Photo depth and IR dimensions must match")
        if depth["timestamp_usec"] != metadata["timestamp_usec"]:
            raise ValueError("Photo timestamp must match its depth image")
        if total > MAX_PHOTO_BYTES:
            raise ValueError("Photo exceeds the 64 MB input limit")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid RGBD photo metadata: {}".format(error)) from error
    return metadata


def read_photo(path):
    path = Path(path)
    metadata = photo_metadata(path)
    images = {}
    for kind in _IMAGES:
        info = metadata["images"][kind]
        data = (path / info["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("Photo {} checksum mismatch".format(kind))
        if kind == "color" and not data.startswith(b"\xff\xd8"):
            raise ValueError("Photo color.jpg is not a JPEG image")
        images[kind] = Image(data, info["width"], info["height"], info["stride_bytes"],
                             info["format"], info["timestamp_usec"])
    info = metadata["calibration"]
    calibration = Calibration(info["raw_calibration_json"], info["depth_mode"], info["color_resolution"])
    if info["id"] != calibration.identifier:
        raise ValueError("Photo calibration identifier does not match its contents")
    return RGBDFrame(metadata["frame_id"], metadata["timestamp_usec"], **images), calibration


def write_photo(path, frame, calibration):
    """Create a new folder; callers publish staging folders only after this succeeds."""
    path = Path(path)
    if any(getattr(frame, kind) is None for kind in _IMAGES):
        raise ValueError("A photo requires synchronized RGB, depth and infrared images")
    metadata = {"schema_version": SCHEMA, "frame_id": frame.frame_id,
                "timestamp_usec": frame.timestamp_usec, "depth_unit": "mm", "byte_order": "little",
                "calibration": {**calibration.to_dict(), "raw_calibration_json": calibration.raw_json}, "images": {}}
    create_output_directory(path)
    try:
        for kind, (filename, format_name) in _IMAGES.items():
            image = getattr(frame, kind)
            if image.format != format_name:
                raise ValueError("Unexpected {} image format".format(kind))
            file = path / filename
            with file.open("xb") as stream:
                stream.write(image.data)
            file.chmod(OUTPUT_FILE_MODE)
            metadata["images"][kind] = {**image.metadata(), "file": filename,
                                        "size_bytes": len(image.data), "sha256": hashlib.sha256(image.data).hexdigest()}
        file = path / "metadata.json"
        with file.open("x") as stream:
            json.dump(metadata, stream, indent=2)
        file.chmod(OUTPUT_FILE_MODE)
        read_photo(path)
    except BaseException:
        # Only remove files created in this new, privately owned directory.
        for filename in PHOTO_FILES:
            (path / filename).unlink(missing_ok=True)
        path.rmdir()
        raise


def photo_archive(path):
    """Download exactly one validated photo group as a portable ZIP."""
    read_photo(path)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for filename in PHOTO_FILES:
            archive.write(Path(path) / filename, arcname=Path(path).name + "/" + filename)
    return buffer.getvalue()


def import_photo_archive(archive_path, destination):
    """Unpack only four known photo files into a new private staging directory."""
    destination = Path(destination)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            names = [PurePosixPath(member.filename) for member in members]
            if (len(members) != len(PHOTO_FILES) or
                    any(name.is_absolute() or ".." in name.parts or len(name.parts) not in (1, 2) for name in names) or
                    len({name.parent for name in names}) != 1 or
                    {name.name for name in names} != set(PHOTO_FILES)):
                raise ValueError("Upload must contain exactly one complete RGBD photo group")
            for member in members:
                limit = 1024 ** 2 if PurePosixPath(member.filename).name == "metadata.json" else MAX_PHOTO_BYTES
                if (member.is_dir() or member.flag_bits & 1 or not 0 < member.file_size <= limit or
                        member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("Invalid photo archive entry")
            if sum(member.file_size for member in members) > MAX_PHOTO_BYTES + 1024 ** 2:
                raise ValueError("Photo archive exceeds its 65 MB data limit")
            create_output_directory(destination)
            try:
                for member, name in zip(members, names):
                    # Never extract archive paths, symlinks, permissions or unrelated files.
                    data = archive.read(member)
                    file = destination / name.name
                    with file.open("xb") as stream:
                        stream.write(data)
                    file.chmod(OUTPUT_FILE_MODE)
                read_photo(destination)
            except BaseException:
                for filename in PHOTO_FILES:
                    (destination / filename).unlink(missing_ok=True)
                destination.rmdir()
                raise
    except (zipfile.BadZipFile, NotImplementedError, EOFError) as error:
        raise ValueError("Invalid RGBD photo upload archive: {}".format(error)) from error
