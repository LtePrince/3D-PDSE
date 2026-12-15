"""Load the official SKEL model and evaluate one pose in solver coordinates."""

import hashlib
import logging

from pdse.types.config import SKELConfig
from pdse.types.skeleton import SkeletonFitError


_LOG = logging.getLogger(__name__)


def check_finite(label, tensor):
    if not tensor.isfinite().all():
        raise SkeletonFitError("numerical_failure", f"Non-finite SKEL {label}")


class SKELModel:
    def __init__(self, config: SKELConfig) -> None:
        self.config = config
        self._model = None

    def load_model(self):
        config = self.config
        path = config.weights_path
        if not path.is_file():
            raise SkeletonFitError("model_unavailable", f"Missing SKEL weights: {path}")
        try:
            import torch
            from skel.kin_skel import skel_joints_name
            from skel.skel_model import SKEL
        except (ImportError, OSError) as error:
            raise SkeletonFitError("model_unavailable", f"Cannot import the SKEL runtime: {error}") from error
        if not torch.cuda.is_available():
            raise SkeletonFitError("cuda_unavailable", "SKEL fitting requires CUDA-enabled PyTorch and an available GPU")
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            # Only trusted local SKEL weights are supported. The official loader reads pickle.
            model = SKEL(gender=config.gender, model_path=str(config.model_dir), version=config.loader_version)
            names, parents = tuple(skel_joints_name), (-1, *model.parent.tolist())
            if (model.version != config.version or model.num_betas != 10 or model.num_q_params != 46
                    or model.num_joints != 24 or len(names) != 24 or len(set(names)) != 24
                    or names[0] != "pelvis" or len(parents) != 24
                    or any(not 0 <= parent < i for i, parent in enumerate(parents[1:], 1))):
                raise ValueError("Incompatible SKEL version, parameter count or joint tree")
        except Exception as error:
            raise SkeletonFitError("invalid_model", f"Cannot load {path.name}: {error}") from error
        try:
            device = torch.device("cuda", torch.cuda.current_device())
            model = model.to(device).eval().requires_grad_(False)
        except RuntimeError as error:
            raise SkeletonFitError("cuda_unavailable", f"Cannot initialize SKEL on CUDA: {error}") from error
        self._model = model
        self.device = device
        self.joint_names, self.parents = names, parents
        self.pelvis_basis = model.apose_rel_transfo[0, :3, :3]
        self.skeleton_faces, self.skin_faces = model.skel_f, model.skin_f
        self.metadata = {"name": "SKEL", "version": model.version, "gender": config.gender,
                         "device": "cuda", "gpu_device_id": device.index, "dtype": "float32",
                         "torch_version": str(torch.__version__), "weights_sha256": digest.hexdigest()}
        _LOG.info("Loaded SKEL %s (%s) on %s", model.version, config.gender, device)

    def forward(self, poses, betas, trans, mesh=False):
        """Evaluate unbatched pose, shape and translation tensors without detaching gradients."""
        if self._model is None:
            raise RuntimeError("SKEL model is not loaded")
        output = self._model(poses[None], betas[None], trans[None], skelmesh=mesh)
        if output.joints.shape != (1, 24, 3):
            raise SkeletonFitError("invalid_model", "Expected 24 SKEL joint positions")
        check_finite("joint positions", output.joints)
        return output
