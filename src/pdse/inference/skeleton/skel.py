"""Load the official SKEL model and evaluate one pose in solver coordinates."""

import hashlib
import logging

from pdse.types.config import SKELConfig
from pdse.types.skeleton import SkeletonFitError


_LOG = logging.getLogger(__name__)
# Zero-based landmarks on SKEL's 6,890-vertex SMPL skin, not the bone mesh.
_FACE_VERTICES = {"NOSE": 332, "EAR_LEFT": 583, "EAR_RIGHT": 4071, "EYE_LEFT": 2800, "EYE_RIGHT": 6260}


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
            from skel.kin_skel import pose_param_names, skel_joints_name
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
                    or len(pose_param_names) != 46 or len(set(pose_param_names)) != 46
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
        self.pose_names = tuple(pose_param_names)
        self.pelvis_basis = model.apose_rel_transfo[0, :3, :3]
        self.skeleton_faces, self.skin_faces = model.skel_f, model.skin_f
        self.metadata = {"name": "SKEL", "version": model.version, "gender": config.gender,
                         "device": "cuda", "gpu_device_id": device.index, "dtype": "float32",
                         "torch_version": str(torch.__version__), "weights_sha256": digest.hexdigest()}
        _LOG.info("Loaded SKEL %s (%s) on %s", model.version, config.gender, device)

    def forward(self, poses, betas, trans, mesh=False):
        """Evaluate unbatched pose, shape and translation tensors without detaching gradients."""
        return self.forward_batch(poses[None], betas[None], trans[None], mesh=mesh)

    def forward_batch(self, poses, betas, trans, mesh=False):
        """Evaluate pose candidates together during inverse kinematics."""
        if self._model is None:
            raise RuntimeError("SKEL model is not loaded")
        output = self._model(poses, betas, trans, skelmesh=mesh)
        if output.joints.shape != (len(poses), 24, 3):
            raise SkeletonFitError("invalid_model", "Expected 24 SKEL joints per pose")
        check_finite("joint positions", output.joints)
        return output

    def rest_joints_by_shape(self):
        """Regress neutral joints for zero and each unit shape, in metres."""
        import torch

        model = self._model
        if model is None:
            raise RuntimeError("SKEL model is not loaded")
        # Both template deformation and the anatomical joint regressor are linear.
        base = model.J_regressor_osim @ model.skin_template_v
        offsets = model.J_regressor_osim @ model.shapedirs.flatten(1)
        return torch.cat((base[None], base[None] + offsets.reshape(24, 3, 10).permute(2, 0, 1)))

    def skin_regions(self):
        """Dominant joint for each skin vertex, in the loaded template's joint order."""
        return self._model.skin_weights.to_dense().argmax(dim=1).cpu().numpy()

    def rest_face_offsets_by_shape(self, names):
        """Neutral skin landmarks relative to the SKEL head for zero and each unit beta."""
        import torch

        model = self._model
        if model is None:
            raise RuntimeError("SKEL model is not loaded")
        if len(model.skin_template_v) != 6890:
            return None
        indices = [_FACE_VERTICES[name] for name in names]
        base = model.skin_template_v[indices][None]
        vertices = torch.cat((base, base + model.shapedirs[indices].permute(2, 0, 1)))
        return vertices - self.rest_joints_by_shape()[:, self.joint_names.index("head"), None]
