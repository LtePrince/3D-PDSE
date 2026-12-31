"""Stream lossless, depth-aligned body-index masks alongside keypoint JSON."""

import hashlib
from pathlib import Path
import shutil
import tempfile
import uuid
import zlib

from pdse.utils.storage.permissions import OUTPUT_DIR_MODE, OUTPUT_FILE_MODE, create_output_directory
from pdse.utils.storage.results import ResultWriter


SCHEMA = "pdse.body-masks.v1"


def masks_destination(directory, source):
    source = Path(source)
    name = source.name if source.is_dir() else source.stem
    return Path(directory) / (name + "-masks-" + uuid.uuid4().hex[:8])


class MasksWriter:
    """Publish a new complete group; all incomplete files stay in a private directory."""

    def __init__(self, directory, metadata):
        self.directory = Path(directory).resolve()
        self.metadata = {**metadata, "schema_version": SCHEMA, "coordinate_system": "depth_image",
                         "format": "CUSTOM8", "background_label": 255, "compression": "zlib",
                         "body_index_definition": "pixel value indexes the frame's body_ids array"}
        self._stage = None
        self._index = None
        self._previous_frame = -1
        self._frames = self._available = self._missing_depth = self._unavailable = 0
        self._prepared = False
        self.status = None

    def __enter__(self):
        if self.directory.exists():
            raise FileExistsError("Masks output exists: {}".format(self.directory))
        create_output_directory(self.directory.parent, parents=True, exist_ok=True)
        self._stage = Path(tempfile.mkdtemp(prefix=".masks-", dir=self.directory.parent))
        try:
            create_output_directory(self._stage / "frames")
            self._index = ResultWriter(self._stage / "index.json", self.metadata)
            self._index.__enter__()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def write(self, result):
        if self._prepared or self._stage is None:
            raise RuntimeError("Masks writer is not accepting frames")
        frame, image = result.frame, result.body_index_map
        if type(frame.frame_id) is not int or frame.frame_id <= self._previous_frame:
            raise ValueError("Mask frame IDs must be nonnegative and strictly increasing")
        body_ids = [body.body_id for body in result.bodies]
        if (len(body_ids) > 255 or len(set(body_ids)) != len(body_ids)
                or any(type(value) is not int or not 0 <= value < 0xffffffff for value in body_ids)):
            raise ValueError("Invalid mask body-index to body-ID mapping")
        entry = {"frame_id": frame.frame_id, "timestamp_usec": frame.timestamp_usec,
                 "status": result.status, "body_ids": body_ids, "mask": None}
        if result.status == "missing_depth":
            if image is not None:
                raise ValueError("A missing-depth frame cannot contain a body mask")
            entry["mask_status"] = "missing_depth"
            self._missing_depth += 1
        elif image is None:
            entry["mask_status"] = "unavailable"
            self._unavailable += 1
        else:
            depth = frame.depth
            if (depth is None or image.format != "CUSTOM8" or image.width <= 0 or image.height <= 0
                    or (image.width, image.height) != (depth.width, depth.height)
                    or image.timestamp_usec != depth.timestamp_usec or frame.timestamp_usec != depth.timestamp_usec
                    or image.stride_bytes < image.width or len(image.data) != image.stride_bytes * image.height):
                raise ValueError("Body mask does not match its depth frame")
            labels = set()
            for row in range(image.height):
                offset = row * image.stride_bytes
                labels.update(image.data[offset:offset + image.width])
            if labels - {255} - set(range(len(body_ids))):
                raise ValueError("Body mask references an unknown body index")
            relative = "frames/{:08d}.raw.zlib".format(frame.frame_id)
            encoded = zlib.compress(image.data, level=1)
            path = self._stage / relative
            with path.open("xb") as stream:
                stream.write(encoded)
            path.chmod(OUTPUT_FILE_MODE)
            entry.update(mask_status="available", mask={
                "file": relative, "width": image.width, "height": image.height,
                "stride_bytes": image.stride_bytes, "timestamp_usec": image.timestamp_usec,
                "size_bytes": len(encoded), "decoded_size_bytes": len(image.data),
                "sha256": hashlib.sha256(image.data).hexdigest(),
            })
            self._available += 1
        self._index.write(entry)
        self._previous_frame = frame.frame_id
        self._frames += 1

    def prepare(self, summary):
        if self._prepared or self._index is None:
            raise RuntimeError("Masks index cannot be prepared")
        if self._frames != summary["captures_read"]:
            raise ValueError("Mask index does not cover the keypoint frames")
        self.status = "partial" if self._unavailable else "completed"
        self._index.commit({**summary, "status": self.status, "frames_with_masks": self._available,
                            "missing_depth_frames": self._missing_depth, "unavailable_masks": self._unavailable})
        self._prepared = True

    def publish(self):
        if not self._prepared or self._stage is None:
            raise RuntimeError("Masks output has not been prepared")
        if self.directory.exists():
            raise FileExistsError("Masks output exists: {}".format(self.directory))
        self._stage.chmod(OUTPUT_DIR_MODE)
        self._stage.rename(self.directory)
        self._stage = None
        return self.directory

    def __exit__(self, *args):
        if self._index is not None:
            self._index.__exit__(*args)
        if self._stage is not None:
            shutil.rmtree(self._stage)
            self._stage = None
