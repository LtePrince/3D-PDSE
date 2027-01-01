"""Visibility and spatial gates for measured surfaces and SKEL skin vertices."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pdse.types.skeleton import SkeletonFitError
from pdse.utils.constants import fitting_configs as cfg
from pdse.utils.geometry.point_cloud import surface_view, unit_rows

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True)
class Correspondences:
    indices: "ndarray"
    targets: "ndarray"
    normals: "ndarray"
    regions: "ndarray"
    views: "ndarray"


def vertex_normals(vertices, faces):
    import numpy as np

    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces, np.cross(b - a, c - a)[:, None])
    return unit_rows(normals)


class SurfaceMatcher:
    """Keep each camera's depth samples and visibility test separate across ICP passes."""

    def __init__(self, clouds, model):
        import numpy as np
        from scipy.spatial import cKDTree

        self.samples = {}
        for side, cloud in clouds.items():
            view = surface_view(cloud)
            if len(view.points):
                rays = unit_rows(view.points - view.origin)
                self.samples[side] = (view, cKDTree(view.points), cKDTree(rays))
        self.faces = model.skin_faces.cpu().numpy()
        mapping = {joint: i for i, region in enumerate(cfg.REGIONS) for joint in region[1]}
        self.labels = np.array([mapping[name] for name in model.joint_names])[model.skin_regions()]

    def match(self, vertices, radius):
        import numpy as np
        from scipy.spatial import cKDTree

        skin_tree = cKDTree(vertices)
        normals = vertex_normals(vertices, self.faces)
        matches = []
        for side, (view, tree, rays) in self.samples.items():
            directions = unit_rows(vertices - view.origin)
            facing = (normals * directions).sum(axis=1) < -cfg.MIN_FACING
            distance, nearest = tree.query(vertices)
            agreement = (normals * view.normals[nearest]).sum(axis=1)
            # A nearby point in 3D may belong to an arm occluding the torso or to the other leg.
            ray_delta, pixel = rays.query(directions)
            behind = ((vertices - view.points[pixel]) * directions).sum(axis=1)
            occluded = (ray_delta < 0.012) & (behind > radius)
            _, reverse = skin_tree.query(view.points[nearest])
            same_region = self.labels == self.labels[reverse]
            valid = facing & ~occluded & same_region & (distance < radius) & (agreement > cfg.NORMAL_AGREEMENT)
            ids = np.flatnonzero(valid)
            if not len(ids):
                continue
            # Use a measured sample at most once per camera, retaining its closest vertex.
            ids = ids[np.argsort(distance[ids])]
            _, unique = np.unique(nearest[ids], return_index=True)
            ids = ids[unique]
            targets = nearest[ids]
            matches.append((ids, view.points[targets], view.normals[targets], self.labels[ids],
                            np.full(len(ids), side)))
        if not matches:
            return None
        indices, points, normals, regions, views = (np.concatenate(items) for items in zip(*matches))
        support = np.bincount(regions)[regions] >= cfg.MIN_REGION_SAMPLES
        if support.sum() < cfg.MIN_TOTAL_SAMPLES:
            return None
        return Correspondences(*(v[support] for v in (indices, points, normals, regions, views)))

    def reference(self, vertices):
        matches = self.match(vertices, cfg.SEARCH_RADII_M[0])
        if matches is None:
            raise SkeletonFitError("insufficient_surface", "Too few visible skin correspondences for local refinement")
        return matches
