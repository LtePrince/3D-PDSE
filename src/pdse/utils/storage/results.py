"""Stream results without retaining image frames; publish only complete JSON."""

import json
import os
from pathlib import Path
import tempfile

from pdse.utils.storage.permissions import OUTPUT_FILE_MODE, create_output_directory


class ResultWriter:
    def __init__(self, path: Path, metadata: dict, overwrite: bool = False) -> None:
        self.path = Path(path)
        self.metadata = metadata
        self.overwrite = overwrite
        self._file = None
        self._temporary = None
        self._count = 0

    def __enter__(self):
        if self.path.exists() and not self.overwrite:
            raise FileExistsError("Output exists; use --overwrite to replace it: {}".format(self.path))
        create_output_directory(self.path.parent, parents=True, exist_ok=True)
        # Encode before creating a temporary file, so metadata errors leave no residue.
        prefix = json.dumps(self.metadata, allow_nan=False)
        self._file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent,
            prefix=".{}-".format(self.path.name), suffix=".tmp", delete=False,
        )
        self._temporary = Path(self._file.name)
        try:
            self._file.write(prefix[:-1] + ("," if self.metadata else "") + '"frames":[')
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def write(self, result: dict) -> None:
        encoded = json.dumps(result, allow_nan=False, separators=(",", ":"))
        self._file.write(("," if self._count else "") + encoded)
        self._count += 1

    def commit(self, summary: dict) -> None:
        self._file.write('],"summary":' + json.dumps(summary, allow_nan=False) + '}\n')
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._temporary.chmod(OUTPUT_FILE_MODE)
        if self.overwrite:
            os.replace(self._temporary, self.path)
        else:
            # Atomic no-clobber publication, including a competing writer's output.
            os.link(self._temporary, self.path)
            self._temporary.unlink()
        self._temporary = None

    def __exit__(self, *_):
        if self._file is not None:
            self._file.close()
        if self._temporary is not None:
            self._temporary.unlink(missing_ok=True)
