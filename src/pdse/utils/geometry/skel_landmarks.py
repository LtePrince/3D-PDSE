"""Compare SDK observations with landmarks in the SKEL neutral frame."""

from dataclasses import dataclass, replace
from typing import Tuple

from pdse.types.skeleton import Matrix3, Point3
from pdse.utils.geometry.transforms import kabsch_rotation


@dataclass(frozen=True)
class HeadAlignment:
    """SKEL head minus SDK HEAD in the neutral frame, for zero and each unit beta."""

    offsets: Tuple[Point3, ...]
    axes: Matrix3
    landmarks: Tuple[str, ...]

    def apply(self, constraints, betas):
        """Convert the SDK centre into the SKEL target once, before the first pose solve."""
        import numpy as np

        offsets = np.asarray(self.offsets)
        local = offsets[0] + betas.detach().cpu().numpy() @ (offsets[1:] - offsets[0])
        delta = local @ self.axes
        return tuple(replace(c, target_m=tuple((c.target_m + delta).tolist()), landmarks=self.landmarks)
                     if c.target_name == "head" else c for c in constraints)


def estimate_head_alignment(model, constraints, angular, landmarks):
    """Estimate the origin shift from rigid face correspondences, independent of pose errors."""
    head = next((c for c in constraints if c.target_name == "head"), None)
    if head is None or not landmarks:
        return None
    rest = model.rest_face_offsets_by_shape(tuple(landmarks))
    if rest is None:
        return None
    rest = rest.detach().cpu().double()
    observed = rest.new_tensor(list(landmarks.values())) - rest.new_tensor(head.target_m)
    frame = next((c for c in angular if c.name == "HEAD" and c.kind == "orientation"), None)
    if frame:
        axes = rest.new_tensor(frame.target)
    else:
        # Without a verified SDK frame, the ears and nose give a wide triangle.
        # The eyes and nose alone have too short a baseline to infer pitch.
        if "EAR_LEFT" not in landmarks:
            return None
        try:
            axes = kabsch_rotation(rest[0], observed).T
        except ValueError:
            return None

    # Each face point predicts the same origin shift. Reject inconsistent pairs
    # and large shifts rather than absorbing tracking errors into the anatomy.
    shifts = observed @ axes.T - rest
    offsets = shifts.mean(1)
    scatter = (shifts[0] - offsets[0]).norm(dim=1)
    if not (scatter.max() < 0.035 and offsets[0].norm() < 0.04):
        return None
    return HeadAlignment(tuple(map(tuple, offsets.tolist())), tuple(map(tuple, axes.tolist())), tuple(landmarks))


class AngularTargets:
    """Precompute local landmarks and frame corrections once per pose stage."""

    def __init__(self, names, rest, rows):
        import torch

        self.rows = rows
        if not rows:
            return
        joints = rest.joints[0]
        self.bones = joints.new_tensor([names.index(c.bone) for c in rows], dtype=torch.long)
        self.tips = joints.new_tensor([names.index(c.tip or c.bone) for c in rows], dtype=torch.long)
        self.landmarks = (self.tips != self.bones)[:, None]
        self.frames = joints.new_tensor([c.kind == "orientation" for c in rows], dtype=torch.bool)
        self.weights = joints.new_tensor([c.weight for c in rows])
        # Neutral bone axes differ by side, template and beta. Compose with their
        # inverse to express a neutral anatomical direction in the posed frame.
        self.inverse = rest.joints_ori[0, self.bones].transpose(1, 2)
        axes = joints.new_tensor([c.axis or (0, 0, 0) for c in rows])
        # Locate each virtual clavicle origin one fifth of the way from the
        # thorax to its shoulder. Only the direction of the ray is compared.
        for i, row in enumerate(rows):
            if row.tip and row.bone == "thorax":
                axes[i] = 0.2 * (joints[self.tips[i]] - joints[self.bones[i]])
        self.axes = axes.unsqueeze(-1)
        self.targets = joints.new_tensor([c.target if len(c.target) == 3 else c.target * 3 for c in rows])

    def _project(self, output):
        import torch

        rotation = output.joints_ori[:, self.bones] @ self.inverse
        axis = (rotation @ self.axes).squeeze(-1)
        delta = output.joints[:, self.tips] - output.joints[:, self.bones]
        return rotation, torch.where(self.landmarks, delta - axis, axis)

    def differences(self, output):
        """Signed residuals for the batched finite-difference initialization."""
        import torch

        rotations, axes = self._project(output)
        frames = (rotations.transpose(-2, -1) - self.targets) / (2 ** 0.5)
        rays = torch.nn.functional.normalize(axes, dim=-1) - self.targets[:, 0]
        return torch.cat(((frames * self.weights.sqrt()[:, None, None])[:, self.frames].flatten(1),
                          (rays * self.weights.sqrt()[:, None])[:, ~self.frames].flatten(1)), dim=1)

    def angles(self, output):
        """Return stable geodesic or unit-vector angles in radians, including near zero."""
        import torch

        rotations, vectors = self._project(output)
        rotation, vector = rotations[0], vectors[0]
        # Frame targets hold the three axes as rows, so this is R_pred @ R_obs.T.
        relative = rotation @ self.targets
        skew = relative - relative.transpose(1, 2)
        sin_frame = torch.linalg.vector_norm(skew, dim=(1, 2)) / (8 ** 0.5)
        cos_frame = (relative.diagonal(dim1=1, dim2=2).sum(1) - 1) * 0.5
        target = self.targets[:, 0]
        sine = torch.linalg.vector_norm(torch.linalg.cross(vector, target), dim=1)
        cosine = (vector * target).sum(1)
        # Select the applicable branch before atan2, avoiding atan2(0, 0)
        # on the unused axis of full-frame observations.
        return torch.atan2(torch.where(self.frames, sin_frame, sine),
                           torch.where(self.frames, cos_frame, cosine))

    def residuals(self, before, after):
        if not self.rows:
            return []
        import torch

        values = torch.rad2deg(torch.stack((self.angles(before), self.angles(after)), 1)).tolist()
        return [{"name": row.name, "kind": row.kind, "bone": row.bone, "weight": row.weight,
                 "error_before_deg": min(a, 180.0), "error_after_deg": min(b, 180.0)}
                for row, (a, b) in zip(self.rows, values)]
