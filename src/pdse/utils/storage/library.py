"""Backend-owned resource files. Hiding and references are browser state."""

import hashlib
import json
from pathlib import Path
import re
import uuid

from pdse.utils.storage.mask_resources import delete_mask_group, mask_group
from pdse.utils.storage.permissions import create_output_directory
from pdse.utils.storage.photos import PHOTO_FILES, photo_metadata
from pdse.utils.storage.rig_resources import delete_rig_group, rig_group
from pdse.utils.storage.rigs import MEDIA_FOLDERS, RECORDINGS, RigRepository, media_collection


RESOURCE_DIRECTORIES = ("json", "videos", "photos", "masks", "calibrations", "analyses", "skeletons", "rigs", ".jobs")
MAX_JSON_BYTES = 50 * 1024 * 1024


class ResourceLibrary:
    def __init__(self, directory, allowed_roots):
        self.root = Path(directory).resolve()
        self.allowed_roots = [Path(p).resolve() for p in allowed_roots]
        self._check_allowed(self.root)
        self._cache = {}
        create_output_directory(self.root, parents=True, exist_ok=True)
        for name in RESOURCE_DIRECTORIES:
            folder = self.folder(name)
            if name == ".jobs":
                folder.mkdir(mode=0o700, exist_ok=True)
            else:
                create_output_directory(folder, exist_ok=True)
        self.rigs = RigRepository(self.folder("rigs"))

    def folder(self, name):
        folder = self.root / name
        if name not in RESOURCE_DIRECTORIES or folder.is_symlink():
            raise ValueError("Resource subdirectories must not be symlinks")
        return folder

    def _check_allowed(self, path, *, allow_dual=False):
        if any(media_collection(parent) for parent in path.parents):
            raise ValueError("Manage both cameras together by selecting the dual-camera session folder")
        collection = media_collection(path)
        if collection:
            if not allow_dual:
                raise ValueError("A dual-camera session cannot be used as a single-camera input")
            # Legacy sessions may be on read-only mounts. Only the exact group under
            # the selected library can pass the otherwise private rigs boundary.
            if path.parent == self.root / "rigs" / collection:
                return
        for root in self.allowed_roots:
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            # Neither a private staging file nor the manifest of a published
            # result group is a standalone keypoint resource for reading/deletion.
            if {".jobs", "skeletons", "rigs"}.intersection(relative.parts):
                raise ValueError("Select a public resource outside job, skeleton and rig directories")
            return
        raise ValueError("Path is outside the service's allowed roots: {}".format(path))

    @staticmethod
    def identity(path):
        return hashlib.sha256(str(path).encode()).hexdigest()[:24]

    def validate_path(self, path, *, allow_dual=False):
        original = Path(path).expanduser()
        if original.is_symlink():
            raise ValueError("Resource paths must not be symlinks")
        path = original.resolve(strict=True)
        if media_collection(path) and (".." in original.parts or path != original.absolute()):
            raise ValueError("Select the exact dual-camera session path")
        self._check_allowed(path, allow_dual=allow_dual)
        if path.is_dir():
            if path == self.root or path in [self.root / name for name in RESOURCE_DIRECTORIES]:
                raise ValueError("Select a data group, not a resource directory")
            if (media_collection(path) or path.parent in (self.root / "photos", self.root / "masks")
                    or (path / "metadata.json").is_file() or (path / "index.json").is_file()):
                return path
            raise ValueError("Select an RGBD photo or masks folder, not a resource directory")
        if not path.is_file() or path.suffix.lower() not in (".json", ".mkv"):
            raise ValueError("Only JSON, MKV, RGBD photo and masks groups can be managed")
        return path

    def inspect(self, path):
        path = self.validate_path(path, allow_dual=True)
        stat = path.stat()
        masks = path.is_dir() and (path.parent == self.root / "masks" or (path / "index.json").is_file())
        item = {"id": self.identity(path), "name": path.name, "path": str(path),
                "kind": "masks" if masks else "photo" if path.is_dir() else "json" if path.suffix.lower() == ".json" else "video",
                "size": stat.st_size, "modified": stat.st_mtime,
                "valid": True, "error": None}
        collection = media_collection(path)
        if collection:
            item.update(camera_mode="dual", kind="video" if collection == RECORDINGS else "photo", size=0)
            try:
                record, files = rig_group(path)
                item.update(name=record["name"], frames=record["count"], modified=record["created"],
                            size=sum(file.stat().st_size for file in files), complete=record["complete"],
                            serial_a=record["serial_a"], serial_b=record["serial_b"],
                            calibration_id=record["calibration_id"])
            except (OSError, ValueError) as error:
                item.update(valid=False, error=str(error))
        elif item["kind"] == "json":
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            if key not in self._cache:
                try:
                    data = self.read_json(path)
                    self._cache[key] = {"frames": len(data["frames"]), "joints": len(data["joint_names"]),
                                        "input_type": data.get("input_type", "rgbd_recording"),
                                        "source_file": data.get("source_file") if isinstance(data.get("source_file"), str) else None}
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self._cache[key] = {"valid": False, "error": str(error)}
            item.update(self._cache[key])
        elif item["kind"] == "masks":
            try:
                data, files = mask_group(path)
                item.update(size=sum(file.stat().st_size for file in files),
                            modified=(path / "index.json").stat().st_mtime,
                            frames=len(data["frames"]), mask_status=data["summary"]["status"],
                            input_type=data.get("input_type"), source_file=data.get("source_file"),
                            keypoints_file=data.get("keypoints_file"))
            except (OSError, ValueError) as error:
                item.update(valid=False, error=str(error))
        elif item["kind"] == "photo":
            item["size"] = sum((path / name).stat().st_size for name in PHOTO_FILES
                               if (path / name).is_file() and not (path / name).is_symlink())
            try:
                metadata = photo_metadata(path)
                item.update(frames=1, color_resolution=metadata["calibration"]["color_resolution"],
                            depth_mode=metadata["calibration"]["depth_mode"])
            except (OSError, ValueError) as error:
                item.update(valid=False, error=str(error))
        return item

    def list(self):
        paths = [p for folder, suffix in (("json", ".json"), ("videos", ".mkv"))
                 for p in self.folder(folder).iterdir() if p.suffix.lower() == suffix]
        paths.extend(p for p in self.folder("videos").iterdir() if p.is_dir() and media_collection(p))
        paths.extend(p for p in self.folder("photos").iterdir() if p.is_dir() and not p.name.startswith("."))
        paths.extend(p for p in self.folder("masks").iterdir() if p.is_dir() and not p.name.startswith("."))
        for collection in MEDIA_FOLDERS:
            paths.extend(self.rigs.legacy_media(collection))
        items = [self.inspect(p) for p in paths if not p.is_symlink()]
        return sorted(items, key=lambda p: (-p["modified"], p["name"]))

    def delete(self, path):
        path = self.validate_path(path, allow_dual=True)
        if path.is_dir():
            if media_collection(path):
                delete_rig_group(path)
                return
            if path.parent == self.root / "masks" or (path / "index.json").is_file():
                delete_mask_group(path)
                return
            # An explicit photo-group deletion never recursively removes arbitrary data.
            entries = list(path.iterdir())
            if any(p.name not in PHOTO_FILES or p.is_symlink() or not p.is_file() for p in entries):
                raise ValueError("Photo folder contains extra files; only the known photo data group can be deleted")
            if path.parent != self.root / "photos":
                photo_metadata(path)
            for entry in entries:
                entry.unlink()
            path.rmdir()
            return
        path.unlink()  # Exact validated UI path only, never a recursive operation.

    @staticmethod
    def read_json(path):
        return ResourceLibrary.json_snapshot(path)[1]

    @staticmethod
    def json_snapshot(path):
        if path.stat().st_size > MAX_JSON_BYTES:
            raise ValueError("JSON exceeds the 50 MB viewer limit")
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("frames"), list) or not isinstance(data.get("joint_names"), list) or not isinstance(data.get("bone_list"), list):
            raise ValueError("Not a skeleton result JSON (joint_names, bone_list, frames required)")
        return raw, data

    def destination(self, filename, kind, *, stem_suffix=""):
        if kind == "masks":
            stem = Path(filename).name
            if stem.lower().endswith(".zip"):
                stem = stem[:-4]
            stem = re.sub(r"-masks-[0-9a-f]{8}$", "", stem)
            return self.root / "masks" / (stem + "-masks-" + uuid.uuid4().hex[:8])
        if kind == "photo":
            stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in Path(filename).name)[:100 - len(stem_suffix)].strip() or "photo"
            return self.root / "photos" / (stem + stem_suffix + "-" + uuid.uuid4().hex[:8])
        suffix = ".json" if kind == "json" else ".mkv"
        stem = Path(filename).name
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
        # Reserve room for runtime-supplied capture settings when the user name is long.
        stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem)[:100 - len(stem_suffix)].strip() or "recording"
        return self.root / ("json" if kind == "json" else "videos") / (stem + stem_suffix + "-" + uuid.uuid4().hex[:8] + suffix)
