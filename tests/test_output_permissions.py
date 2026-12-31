"""Published results remain readable outside the container under a restrictive umask."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from pdse.inputs.cameras.config import RigCaptureConfig
from pdse.pipeline.back_surface import prepare_photo_analysis
from pdse.utils.storage.analyses import create_run
from pdse.utils.storage.library import RESOURCE_DIRECTORIES, ResourceLibrary
from pdse.utils.storage.results import ResultWriter
from pdse.utils.storage.rig_pairs import describe_capture
from pdse.utils.storage.rigs import RigRepository, save_json
from test_back_analysis import resources
from test_rig_jobs import write_pairs
from test_rig_preview import publish_calibration
from test_skeleton import photo
from test_skeleton_jobs import write_run


@unittest.skipUnless(os.name == "posix", "Requires POSIX permissions")
class OutputPermissionsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        previous_umask = os.umask(0o077)
        self.addCleanup(os.umask, previous_umask)
        self.base = Path(temporary.name)
        self.root = ResourceLibrary(self.base / "outputs", [self.base]).root

    def assertMode(self, path, expected):
        self.assertEqual(oct(stat.S_IMODE(path.stat().st_mode)), oct(expected), str(path))

    def assertPublished(self, root):
        self.assertMode(root, 0o755)
        for path in root.rglob("*"):
            self.assertMode(path, 0o755 if path.is_dir() else 0o644)

    def test_new_library_preserves_private_staging_and_existing_paths(self):
        self.assertMode(self.root, 0o755)
        for name in RESOURCE_DIRECTORIES:
            self.assertMode(self.root / name, 0o700 if name == ".jobs" else 0o755)
        self.root.chmod(0o750)
        (self.root / "json").chmod(0o750)
        old = self.root / "json/old.json"
        old.write_text("{}")
        ResourceLibrary(self.root, [self.base])
        self.assertMode(self.root, 0o750)
        self.assertMode(old.parent, 0o750)
        self.assertMode(old, 0o600)

    def test_direct_skeleton_and_streamed_json(self):
        source = self.root / "json/input.json"
        source.write_text(json.dumps(photo()))
        target = self.root / "skeletons/fit"
        write_run(source, target)
        self.assertPublished(target)
        self.assertMode(source, 0o600)
        output = self.base / "cli/nested/frames.json"
        for overwrite in (False, True):
            with ResultWriter(output, {}, overwrite=overwrite) as writer:
                writer.commit({"captures_read": 0})
            self.assertMode(output, 0o644)
        self.assertPublished(self.base / "cli")

    def test_rig_pairs_calibration_and_overlap(self):
        repo = RigRepository(self.root / "rigs")
        staged = self.root / ".jobs/result"
        write_pairs(staged)
        settings = dict(asdict(RigCaptureConfig()), name="dual", count=1, color="720p", depth="NFOV_UNBINNED", fps=15)
        repo.publish("captures", "c" * 32, 1, staged, describe_capture(staged, settings))
        publish_calibration(repo, "a" * 32, 2)
        staged.mkdir()
        save_json(staged / "cloud.json", {"points_a": [[0, 0, 1]], "points_b": [[0, 0, 1]]})
        repo.publish("overlaps", "b" * 32, 3, staged, {
            "capture_id": "c" * 32, "calibration_id": "a" * 32, "pair_index": 1,
            "median_mm": 0, "p95_mm": 0, "inlier_ratio": 1, "threshold_mm": 20,
        })
        self.assertPublished(repo.root)
        self.assertMode(staged.parent, 0o700)

    def test_photo_mask_frames_and_analysis(self):
        library, source, masks, keypoints = resources(self.base)
        request = prepare_photo_analysis(library, source, masks, keypoints)
        output = self.root / "analyses/run"
        create_run(output, dict(request, id="a" * 32))
        for group in (source, masks, output):
            self.assertPublished(group)
