"""Manage a dual-camera recording or photo sequence as a single resource."""

import hashlib
import io
from pathlib import Path
import zipfile

from pdse.utils.storage.photos import PHOTO_FILES, read_photo
from pdse.utils.storage.rig_pairs import describe_capture
from pdse.utils.storage.rigs import read_media_manifest


_BLOCK = 1024 * 1024


def _require_entries(folder, names):
    """Refuse extra files, nested links and incomplete groups before any mutation."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a regular dual-camera directory")
    missing = set(names)
    for entry in folder.iterdir():
        if entry.is_symlink() or entry.name not in missing:
            raise ValueError("Unexpected dual-camera group entry: " + entry.name)
        missing.remove(entry.name)
    if missing:
        raise ValueError("Incomplete dual-camera group")


def _video_files(path, item, verify):
    names = ("a.mkv", "b.mkv", "pairs.jsonl")
    _require_entries(path, ("manifest.json", *names))
    files = [path / name for name in names]
    if any(not file.is_file() or not file.stat().st_size for file in files):
        raise ValueError("Missing dual-camera video or pair index")
    if verify:
        digest = hashlib.sha256()
        with (path / "pairs.jsonl").open("rb") as source:
            for chunk in iter(lambda: source.read(_BLOCK), b""):
                digest.update(chunk)
        if digest.hexdigest() != item["index_sha256"]:
            raise ValueError("Dual-camera pair index checksum mismatch")
    return files


def _photo_files(path, item, verify):
    names = ["{:04d}".format(i) for i in range(1, item["count"] + 1)]
    _require_entries(path, ("manifest.json", *names))
    files = []
    for name in names:
        pair = path / name
        _require_entries(pair, ("pair.json", "a", "b"))
        files.append(pair / "pair.json")
        for side in ("a", "b"):
            photo = pair / side
            _require_entries(photo, PHOTO_FILES)
            files.extend(photo / filename for filename in PHOTO_FILES)
    # Reuse the capture-time metadata and timing checks, including partial sequences.
    actual = describe_capture(path, item["settings"])
    if not actual or any(item[key] != value for key, value in actual.items()):
        raise ValueError("Photo pairs do not match the dual-camera manifest")
    if verify:
        for name in names:
            for side in ("a", "b"):
                read_photo(path / name / side)
    return files


def rig_group(path, verify=False):
    """Inspect the exact group layout without reading image buffers or MKV data."""
    path = Path(path)
    if ".." in path.parts or path.is_symlink() or any(folder.is_symlink() for folder in path.parents):
        raise ValueError("Invalid dual-camera resource path")
    item = read_media_manifest(path)
    if item["schema_version"] == "pdse.rig-recording.v1":
        files = _video_files(path, item, verify)
    else:
        files = _photo_files(path, item, verify)
    return item, [path / "manifest.json", *files]


class _ZipSink(io.RawIOBase):
    """Unseekable target so zipfile can emit data descriptors incrementally."""

    def __init__(self):
        self.pending = bytearray()

    def write(self, data):
        self.pending.extend(data)
        return len(data)

    def drain(self):
        chunk = bytes(self.pending)
        self.pending.clear()
        return chunk


def _stream_zip(path, files):
    sink = _ZipSink()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED) as archive:
        for file in files:
            # A later member may have changed while an earlier MKV streamed.
            if file.resolve() != file.absolute() or not file.is_file():
                raise ValueError("Dual-camera resource changed during download")
            info = zipfile.ZipInfo.from_file(file, file.relative_to(path).as_posix(), strict_timestamps=False)
            with file.open("rb") as source, archive.open(info, "w") as target:
                for chunk in iter(lambda: source.read(_BLOCK), b""):
                    target.write(chunk)
                    yield sink.drain()
    # Includes the last data descriptor and the bounded central directory.
    yield sink.drain()


def rig_archive(path):
    """Validate before serving headers, then stream a portable ZIP without a staging copy."""
    _, files = rig_group(path, verify=True)
    return _stream_zip(Path(path), files)


def delete_rig_group(path):
    """Unlink only validated members and remove their known, now-empty directories."""
    _, files = rig_group(path, verify=True)
    folders = {file.parent for file in files}
    for file in reversed(files):
        file.unlink()
    for folder in sorted(folders, key=lambda directory: len(directory.parts), reverse=True):
        folder.rmdir()
