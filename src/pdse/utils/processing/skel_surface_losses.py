"""Robust local registration losses, in solver metres and radians."""

from pdse.utils.constants import fitting_configs as cfg
from pdse.utils.geometry.floor_reference import camera_floor_plane
from pdse.utils.geometry.transforms import CAMERA_TO_SOLVER, dot


def floor_plane(reference):
    """Transform the embedded floor once. Never rotate or translate the observations."""
    plane = camera_floor_plane(reference)
    if plane is None:
        return None
    normal, offset_mm = plane
    return tuple(dot(row, normal) for row in CAMERA_TO_SOLVER), offset_mm / 1000


def robust(scaled):
    return 2 * ((1 + scaled.square()).sqrt() - 1)


def joint_rmse_mm(joints, targets, weights):
    squared = (joints - targets).square().sum(dim=-1)
    return float(((squared * weights).sum() / weights.sum()).sqrt().item() * 1000)


class SurfaceLoss:
    """Freeze all associations within one optimizer pass. Normalize density per body region."""

    def __init__(self, match, labels, plane, like, uncertain):
        import numpy as np
        import torch

        self.indices = torch.as_tensor(match.indices, device=like.device, dtype=torch.long)
        self.targets = like.new_tensor(match.targets)
        self.normals = like.new_tensor(match.normals)
        counts = np.bincount(match.regions, minlength=len(cfg.REGIONS))
        weights = [strength * (1.4 if chain in uncertain else 1) / max(1, counts[i])
                   for i, (_, _, _, strength, chain) in enumerate(cfg.REGIONS)]
        self.weights = like.new_tensor(weights)[torch.as_tensor(match.regions, device=like.device)]
        self.feet = []
        if plane is None:
            return
        normal, self.offset = plane
        self.up = like.new_tensor(normal)
        heights = match.targets @ np.array(normal) + self.offset
        for i, (name, *_) in enumerate(cfg.REGIONS):
            if not name.endswith(" foot") or not np.any(labels == i):
                continue
            # Only attract a sole to the floor if several depth samples support contact.
            contact = np.count_nonzero((match.regions == i) & (heights >= 0) &
                                       (heights < cfg.CONTACT_BAND_M)) >= cfg.MIN_CONTACT_POINTS
            ids = torch.as_tensor(np.flatnonzero(labels == i), device=like.device)
            self.feet.append((ids, contact))

    def distances(self, skin):
        return ((skin[self.indices] - self.targets) * self.normals).sum(dim=1)

    def registration(self, skin):
        return (self.weights * robust(self.distances(skin) / cfg.SURFACE_SCALE_M)).sum()

    def __call__(self, skin):
        loss = self.registration(skin)
        for ids, contact in self.feet:
            height = skin[ids] @ self.up + self.offset
            loss = loss + 2 * (height.clamp_max(0) / 0.01).square().mean()
            if contact:
                loss = loss + 0.5 * robust(height.min().clamp_min(0) / 0.015)
        return loss
