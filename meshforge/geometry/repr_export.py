"""Surface, exact signed-distance and sparse occupancy targets in one unit frame.

AABB center and unit bounding radius define the common sampling domain. GLB
coordinates are first mapped to Blender Z-up. Each archive includes the affine
map from original file coordinates to this frame. SDF is negative inside.
For an open surface the field is unsigned and occupancy is a surface band.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _load(path):
    scene = trimesh.load_scene(path, process=False)
    parts = []
    vertices, faces = [], []
    offset = 0
    for name in scene.graph.nodes_geometry:
        matrix, key = scene.graph[name]
        part = scene.geometry[key]
        if not isinstance(part, trimesh.Trimesh) or not len(part.faces):
            continue
        part = part.copy().apply_transform(matrix)
        vertices.append(np.asarray(part.vertices))
        faces.append(part.faces + offset)
        parts.append(part)
        offset += len(part.vertices)
    if not parts:
        raise ValueError("No mesh triangles")
    points = np.concatenate(vertices)
    indices = np.concatenate(faces)
    rotation = np.eye(3)
    if Path(path).suffix.lower() in {".glb", ".gltf"}:
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    points = points @ rotation.T
    used = points[np.unique(indices)]
    center = (used.min(axis=0) + used.max(axis=0)) / 2
    radius = np.linalg.norm(used - center, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid mesh bounds")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation / radius, -center / radius
    # Weld exact positions only for topology. Keep the original face order
    # and per-corner seams in parts to evaluate textures at sample locations.
    unique, inverse = np.unique((points - center) / radius, axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=unique, faces=inverse.ravel()[indices], process=False)
    if not mesh.area > 0:
        raise ValueError("Empty mesh surface")
    return mesh, parts, transform


def _stratified(weights, count, rng):
    if count == 0:
        return np.empty(0, dtype=int)
    cdf = np.cumsum(weights, dtype=float)
    return np.searchsorted(
        cdf, (np.arange(count) + rng.random(count)) * (cdf[-1] / count), side="right"
    ).clip(max=len(weights) - 1)


def _surface(mesh, count, rng, sharp_fraction=0.0):
    sharp = int(count * sharp_fraction)
    if sharp:
        edges = np.flatnonzero(mesh.face_adjacency_angles >= np.deg2rad(40))
        if not len(edges):
            sharp = 0
    n = count - sharp
    face = _stratified(mesh.area_faces, n, rng)
    u, v = rng.random((2, n))
    root = np.sqrt(u)
    bary = np.stack((1 - root, root * (1 - v), root * v), axis=1)
    if sharp:
        pairs = mesh.face_adjacency_edges[edges]
        lengths = np.linalg.norm(mesh.vertices[pairs[:, 0]] - mesh.vertices[pairs[:, 1]], axis=1)
        selected = _stratified(lengths, sharp, rng)
        sides = mesh.face_adjacency[edges[selected], rng.integers(2, size=sharp)]
        triangle = mesh.faces[sides]
        left, right = pairs[selected].T
        t = rng.random((sharp, 1))
        weights = (triangle == left[:, None]) * t + (triangle == right[:, None]) * (1 - t)
        face = np.concatenate([face, sides])
        bary = np.concatenate([bary, weights])
    order = rng.permutation(count)
    face, bary = face[order], bary[order]
    points = np.einsum("ij,ijk->ik", bary, mesh.triangles[face])
    return points.astype(np.float32), face, bary


def _colors(parts, face, bary):
    colors = np.full((len(face), 3), 180.0)
    start = 0
    for part in parts:
        stop = start + len(part.faces)
        sel = np.flatnonzero((face >= start) & (face < stop))
        local = face[sel] - start
        start = stop
        if not len(sel):
            continue
        visual = part.visual
        ids = part.faces[local]
        if visual.kind == "vertex":
            colors[sel] = np.einsum("ij,ijk->ik", bary[sel], visual.vertex_colors[ids, :3])
        elif visual.kind == "face":
            colors[sel] = visual.face_colors[local, :3]
        elif visual.kind == "texture":
            materials = getattr(visual.material, "materials", [visual.material])
            assignments = getattr(visual, "face_materials", None)
            uv = None if visual.uv is None else np.einsum("ij,ijk->ik", bary[sel], visual.uv[ids])
            for index, material in enumerate(materials):
                mask = (
                    np.ones(len(sel), bool) if assignments is None else assignments[local] == index
                )
                image = getattr(material, "baseColorTexture", None)
                if image is None:
                    image = getattr(material, "image", None)
                if image is not None and uv is not None:
                    samples = trimesh.visual.color.uv_to_color(uv[mask], image)[:, :3].astype(float)
                    factor = getattr(material, "baseColorFactor", None)
                    if factor is not None:
                        samples *= np.asarray(factor)[:3] / 255
                    colors[sel[mask]] = samples
                else:
                    colors[sel[mask]] = material.main_color[:3]
    return np.rint(np.clip(colors, 0, 255)).astype(np.uint8)


class _NumpyBVH:
    """Exact CPU fallback for base installs without Open3D or libspatialindex."""

    def __init__(self, mesh):
        self.triangles = np.asarray(mesh.triangles[mesh.area_faces > 0])
        self.vertices = cKDTree(self.triangles.reshape(-1, 3))
        centers = self.triangles.mean(axis=1)

        def build(indices):
            tris = self.triangles[indices]
            bounds = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
            if len(indices) <= 12:
                return bounds, indices, ()
            axis = np.ptp(centers[indices], axis=0).argmax()
            split = len(indices) // 2
            order = indices[np.argpartition(centers[indices, axis], split)]
            return bounds, None, (build(order[:split]), build(order[split:]))

        self.root = build(np.arange(len(centers)))

    def _pairs(self, points, distances=None):
        stack = [(self.root, np.arange(len(points)))]
        while stack:
            ((lo, hi), faces, children), candidates = stack.pop()
            p = points[candidates]
            if distances is None:
                keep = ((p[:, :2] >= lo[:2]) & (p[:, :2] <= hi[:2])).all(axis=1) & (p[:, 2] < hi[2])
            else:
                delta = p - np.clip(p, lo, hi)
                keep = np.einsum("ij,ij->i", delta, delta) < distances[candidates] ** 2
            ids = candidates[keep]
            if not len(ids):
                continue
            if children:
                stack.extend((child, ids) for child in children)
            else:
                for start in range(0, len(ids), 4096):
                    batch = ids[start : start + 4096]
                    yield np.repeat(batch, len(faces)), self.triangles[np.tile(faces, len(batch))]

    def distance(self, points):
        distances = self.vertices.query(points)[0]
        for ids, triangles in self._pairs(points, distances):
            closest = trimesh.triangles.closest_point(triangles, points[ids])
            np.minimum.at(distances, ids, np.linalg.norm(closest - points[ids], axis=1))
        return distances

    def inside(self, points):
        # Half-open edge crossing rule counts a shared edge only once for +Z rays.
        inside = np.zeros(len(points), bool)
        for ids, triangles in self._pairs(points):
            a, b, c = triangles.transpose(1, 0, 2)
            p = points[ids]
            hits = np.zeros(len(p), bool)
            for left, right in ((a, b), (b, c), (c, a)):
                d = right - left
                across = (left[:, 1] > p[:, 1]) != (right[:, 1] > p[:, 1])
                side = d[:, 0] * (p[:, 1] - left[:, 1]) - d[:, 1] * (p[:, 0] - left[:, 0])
                hits ^= across & ((side > 0) == (d[:, 1] > 0)) & (side != 0)
            normal = np.cross(b - a, c - a)
            above = np.einsum("ij,ij->i", normal, a - p) * normal[:, 2] > 0
            np.logical_xor.at(inside, ids, hits & above)
        return inside


class _Queries:
    def __init__(self, mesh):
        self.closed = bool(mesh.is_watertight)
        try:
            import open3d as o3d
        except (ImportError, OSError):
            fallback = _NumpyBVH(mesh)
            self.distance, self.inside = fallback.distance, fallback.inside
        else:
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(
                np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)
            )
            self.distance = lambda x: scene.compute_distance(x).numpy()
            self.inside = lambda x: scene.compute_occupancy(x, nsamples=3).numpy() > 0.5

    def sdf(self, points):
        distances = self.distance(points)
        if self.closed:
            distances[self.inside(points)] *= -1
        return distances.astype(np.float32)

    def voxels(self, resolution):
        occupied = []
        for start in range(0, resolution**3, 65536):
            indices = np.arange(start, min(resolution**3, start + 65536))
            coords = np.stack(np.unravel_index(indices, (resolution,) * 3), axis=1)
            centers = ((coords + 0.5) * (2 / resolution) - 1).astype(np.float32)
            mask = (
                self.inside(centers)
                if self.closed
                else self.distance(centers) <= np.sqrt(3) / resolution
            )
            occupied.append(coords[mask])
        return np.concatenate(occupied).astype(np.int16)


def export_representations(
    path: str | Path,
    output_dir: str | Path,
    *,
    n_points: int = 16384,
    sdf_samples: int = 32768,
    voxel_res: int = 64,
    seed: int = 0,
    sharp_fraction: float = 0.15,
) -> dict:
    """Write deterministic, pickle-free NPZs. Grid indices are XYZ, centered at i+0.5."""
    if n_points < 1 or sdf_samples < 4 or not 0 <= sharp_fraction <= 1:
        raise ValueError("Invalid sample counts or sharp_fraction")
    if voxel_res not in (64, 128):
        raise ValueError("voxel_res must be 64 or 128")
    mesh, parts, transform = _load(path)
    rng = np.random.default_rng(seed)
    points, face, bary = _surface(mesh, n_points, rng, sharp_fraction)
    colors = _colors(parts, face, bary)
    normals = mesh.face_normals[face].astype(np.float32)
    close, medium = sdf_samples // 2, sdf_samples // 4
    surface = _surface(mesh, close + medium, rng)[0]
    queries = np.concatenate(
        [
            surface[:close] + rng.normal(0, 0.02, (close, 3)),
            surface[close:] + rng.normal(0, 0.08, (medium, 3)),
            rng.uniform(-1, 1, (sdf_samples - close - medium, 3)),
        ]
    ).astype(np.float32)
    engine = _Queries(mesh)
    sdf = engine.sdf(queries)
    coords = engine.voxels(voxel_res)
    occupancy = len(coords) / voxel_res**3
    if not np.isfinite(sdf).all():
        raise ValueError("Non-finite distance field")
    output = Path(output_dir).resolve()
    output.mkdir(exist_ok=True, parents=True)
    paths = {}
    for name, arrays in (
        ("pointcloud", {"points": points, "normals": normals, "colors": colors}),
        ("sdf", {"query_points": queries, "sdf": sdf, "is_watertight_sdf": engine.closed}),
        ("voxel", {"coords": coords, "resolution": voxel_res, "occupancy_ratio": occupancy}),
    ):
        target = output / f"{name}.npz"
        np.savez_compressed(target, **arrays, mesh_to_unit=transform)
        paths[f"{name}_npz"] = str(target)
    return {
        **paths,
        "n_points": n_points,
        "sdf_samples": sdf_samples,
        "voxel_res": voxel_res,
        "is_watertight_sdf": engine.closed,
    }
