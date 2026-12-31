"""Validate, transfer and delete complete body-mask groups without SDKs."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import TemporaryFile
import zipfile
import zlib

from pdse.utils.storage.masks import SCHEMA
from pdse.utils.storage.permissions import OUTPUT_FILE_MODE, create_output_directory


MAX_MASK_BYTES = 512 * 1024 ** 2
MAX_INDEX_BYTES = 50 * 1024 ** 2
MAX_FRAME_BYTES = 64 * 1024 ** 2
MAX_MASK_FILES = 65535


def mask_group(path, verify=False):
    """Check layout and indexed files; optionally decode and verify every map."""
    path = Path(path)
    index, frames = path / "index.json", path / "frames"
    if (path.is_symlink() or not path.is_dir() or index.is_symlink() or not index.is_file()
            or frames.is_symlink() or not frames.is_dir()):
        raise ValueError("Masks require a regular index.json and frames directory")
    if index.stat().st_size > MAX_INDEX_BYTES:
        raise ValueError("Masks index exceeds 50 MB")
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
        if (data["schema_version"] != SCHEMA or data["format"] != "CUSTOM8"
                or data["compression"] != "zlib" or data["background_label"] != 255
                or data["coordinate_system"] != "depth_image" or not isinstance(data["frames"], list)
                or data["summary"]["status"] not in ("completed", "partial")
                or data["summary"]["captures_read"] != len(data["frames"])):
            raise ValueError("Invalid masks schema or summary")
        if any(data.get(key) is not None and not isinstance(data[key], str)
               for key in ("source_file", "keypoints_file", "input_type")):
            raise ValueError("Invalid masks source metadata")
        files, names, previous, available, unavailable = [index], set(), -1, 0, 0
        for frame in data["frames"]:
            frame_id, timestamp = frame["frame_id"], frame["timestamp_usec"]
            if (type(frame_id) is not int or frame_id <= previous
                    or type(timestamp) is not int or timestamp < 0):
                raise ValueError("Invalid masks frame identity")
            previous = frame_id
            state, mask = frame["mask_status"], frame["mask"]
            if state in ("missing_depth", "unavailable"):
                if mask is not None:
                    raise ValueError("Unavailable mask must not contain image data")
                unavailable += int(state == "unavailable")
                continue
            if state != "available":
                raise ValueError("Invalid mask availability")
            expected = "{:08d}.raw.zlib".format(frame_id)
            if mask["file"] != "frames/" + expected:
                raise ValueError("Mask path does not match its frame")
            file = frames / expected
            if file.is_symlink() or not file.is_file():
                raise ValueError("Missing regular mask frame: " + expected)
            width, height, stride = (mask[key] for key in ("width", "height", "stride_bytes"))
            if (any(type(value) is not int for value in (width, height, stride))
                    or not 0 < width <= stride or height <= 0
                    or not 0 < stride * height <= MAX_FRAME_BYTES
                    or mask["decoded_size_bytes"] != stride * height
                    or not 0 < file.stat().st_size == mask["size_bytes"] <= MAX_FRAME_BYTES
                    or mask["timestamp_usec"] != timestamp
                    or not isinstance(mask["sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", mask["sha256"]) is None):
                raise ValueError("Invalid mask image layout, timestamp or size")
            body_ids = frame["body_ids"]
            if (not isinstance(body_ids, list) or len(body_ids) > 255
                    or any(type(value) is not int or not 0 <= value < 0xffffffff for value in body_ids)
                    or len(set(body_ids)) != len(body_ids)):
                raise ValueError("Invalid mask tracking-ID mapping")
            if verify:
                decoder = zlib.decompressobj()
                raw = decoder.decompress(file.read_bytes(), stride * height + 1)
                if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail
                        or len(raw) != stride * height
                        or hashlib.sha256(raw).hexdigest() != mask["sha256"]):
                    raise ValueError("Mask checksum or decoded size mismatch")
                labels = set()
                for row in range(height):
                    labels.update(raw[row * stride:row * stride + width])
                if labels - {255} - set(range(len(body_ids))):
                    raise ValueError("Mask references an unknown body index")
            files.append(file)
            names.add(expected)
            available += 1
        if (data["summary"]["frames_with_masks"] != available
                or data["summary"]["unavailable_masks"] != unavailable
                or data["summary"]["status"] != ("partial" if unavailable else "completed")):
            raise ValueError("Masks summary does not match its frames")
        if ({entry.name for entry in path.iterdir()} != {"index.json", "frames"}
                or {entry.name for entry in frames.iterdir()} != names):
            raise ValueError("Masks folder contains extra or unindexed entries")
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, zlib.error) as error:
        raise ValueError("Invalid masks data: {}".format(error)) from error
    return data, files


def mask_archive(path):
    """Build a ZIP on temporary disk so a large download stays bounded in memory."""
    path = Path(path)
    _, files = mask_group(path, verify=True)
    stream = TemporaryFile()
    try:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for file in files:
                archive.write(file, arcname=file.relative_to(path).as_posix())
        stream.seek(0)
        return stream
    except BaseException:
        stream.close()
        raise


def import_mask_archive(archive_path, destination):
    """Extract only the known group layout into a new, caller-owned staging path."""
    destination = Path(destination)
    created = False
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if not 1 <= len(members) <= MAX_MASK_FILES:
                raise ValueError("Masks archive exceeds the 65,535-file limit")
            raw_names = [PurePosixPath(member.filename) for member in members]
            indexes = [name for name in raw_names if name.name == "index.json"]
            if len(indexes) != 1 or len(indexes[0].parts) not in (1, 2):
                raise ValueError("Upload must contain one masks index")
            prefix = indexes[0].parent
            names = []
            for member, name in zip(members, raw_names):
                if name.is_absolute() or ".." in name.parts or "\\" in member.filename:
                    raise ValueError("Unsafe masks archive path")
                try:
                    relative = name.relative_to(prefix)
                except ValueError as error:
                    raise ValueError("Upload must contain one masks folder") from error
                text = relative.as_posix()
                limit = MAX_INDEX_BYTES if text == "index.json" else MAX_FRAME_BYTES
                mode = stat.S_IFMT(member.external_attr >> 16)
                if (text != "index.json" and re.fullmatch(r"frames/[0-9]{8,}\.raw\.zlib", text) is None
                        or member.is_dir() or member.flag_bits & 1 or mode not in (0, stat.S_IFREG)
                        or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or not 0 < member.file_size <= limit):
                    raise ValueError("Invalid masks archive entry")
                names.append(relative)
            if len(set(names)) != len(names) or sum(member.file_size for member in members) > MAX_MASK_BYTES:
                raise ValueError("Masks archive has duplicate files or exceeds 512 MB")
            create_output_directory(destination)
            created = True
            create_output_directory(destination / "frames")
            for member, name in zip(members, names):
                with archive.open(member) as source, (destination / str(name)).open("xb") as target:
                    shutil.copyfileobj(source, target)
                (destination / str(name)).chmod(OUTPUT_FILE_MODE)
            mask_group(destination, verify=True)
    except BaseException as error:
        if created:
            shutil.rmtree(destination)
        if isinstance(error, (zipfile.BadZipFile, NotImplementedError, EOFError)):
            raise ValueError("Invalid masks upload archive: {}".format(error)) from error
        raise


def delete_mask_group(path):
    path = Path(path)
    _, files = mask_group(path)
    for file in files:
        file.unlink()
    (path / "frames").rmdir()
    path.rmdir()
