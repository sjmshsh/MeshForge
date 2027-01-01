"""L0 topology and BVH inspection with additional surface and UV diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def audit_mesh(path: str | Path, **config) -> dict:
    from meshforge.contracts import AssetRecord
    from meshforge.geometry import AuditV1Op

    with AuditV1Op(**config) as op:
        asset = op.process(AssetRecord(asset_id=Path(path).stem, mesh_path=str(path)))
        return getattr(asset, "audit_v1", None) or asset.extra["audit_v1"]


def _unreadable(error):
    return {
        "audit": {
            "loadable": False,
            "error": error,
            "defects": ["load_error"],
            "recommended_tier": "discarded",
        },
        "audit_v1": {
            "face_count": 0,
            "vertex_count": 0,
            "non_manifold_edges": 0,
            "open_boundary_edges": 0,
            "self_intersection_ratio": 0.0,
            "flipped_normal_ratio": 0.0,
            "degenerate_face_ratio": 0.0,
            "sliver_face_ratio": 0.0,
            "tiny_island_ratio": 0.0,
            "uv_present": False,
            "uv_stretch_ratio": 0.0,
            "uv_overlap_ratio": 0.0,
            "is_watertight": False,
            "bounds_canonical": False,
            "front_axis_aligned": False,
            "texture_present": False,
            "severity_score": 1.0,
        },
    }


def sliver_face_ratio(points: np.ndarray) -> float:
    """Fraction of faces with edge aspect > 20 or a minimum angle below 5 degrees."""
    if not len(points):
        return 0.0
    lengths = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2)
    a, b, c = np.sort(lengths, axis=1).T
    # a is opposite the smallest angle. The rearranged cosine rule avoids division.
    narrow = a * a < (b - c) ** 2 + 2 * b * c * (1 - np.cos(np.deg2rad(5)))
    return float(((a == 0) | (c > 20 * a) | narrow).mean())


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _coverage(uv, resolution):
    """Rasterize triangle interiors in bounded batches, excluding edge-only contact."""
    span = np.ptp(uv, axis=(0, 1))
    if np.any(span <= 0):
        return 0, 0
    points = np.clip((uv - uv.min(axis=(0, 1))) * (resolution / span), 0, resolution)
    lo = np.floor(points.min(axis=1)).astype(int)
    hi = np.ceil(points.max(axis=1)).astype(int)
    counts = np.prod(hi - lo, axis=1)
    ends = counts.cumsum()
    coverage = np.zeros(resolution**2, dtype=np.int32)
    # Bound memory even when a triangle spans the entire atlas.
    for start in range(0, ends[-1], 131072):
        indices = np.arange(start, min(start + 131072, ends[-1]))
        face = ends.searchsorted(indices, side="right")
        index = indices - ends[face] + counts[face]
        width = hi[face, 0] - lo[face, 0]
        x, y = lo[face, 0] + index % width, lo[face, 1] + index // width
        p = np.stack((x + 0.467, y + 0.531), axis=1)
        a, b, c = points[face].transpose(1, 0, 2)
        signs = np.stack((_cross(b - a, p - a), _cross(c - b, p - b), _cross(a - c, p - c)))
        inside = (signs > 0).all(axis=0) | (signs < 0).all(axis=0)
        np.add.at(coverage, y[inside] * resolution + x[inside], 1)
    return int(np.count_nonzero(coverage > 1)), int(np.count_nonzero(coverage))


def uv_quality(areas, uv, materials=None, *, resolution=256, stretch_limit=2.0):
    """Surface area outside a relative texel-density range, and multiply covered UV area.

    Normalize triangle areas within each material atlas so independent textures
    can reuse the same coordinates. Degenerate UVs contribute to stretch.
    """
    areas = np.asarray(areas, dtype=float)
    uv = np.asarray(uv, dtype=float)
    if uv.shape != (len(areas), 3, 2) or not np.isfinite(uv).all():
        raise ValueError("Expected finite per-corner UVs with shape (faces, 3, 2)")
    if not 8 <= resolution <= 4096 or stretch_limit <= 1:
        raise ValueError("Use an 8–4096 UV grid and a stretch limit greater than one")
    if materials is None:
        materials = np.zeros(len(areas), dtype=int)
    else:
        materials = np.asarray(materials)
        if materials.shape != areas.shape:
            raise ValueError("Expected one material index per face")
    area_uv = np.abs(_cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])) * 0.5
    distorted = 0.0
    overlap = covered = 0
    for material in np.unique(materials):
        group = (materials == material) & (areas > 0)
        world, flat = areas[group], area_uv[group]
        if not flat.sum():
            distorted += world.sum()
            continue
        ratio = (flat / flat.sum()) / (world / world.sum())
        distorted += world[(ratio < 1 / stretch_limit) | (ratio > stretch_limit)].sum()
        multiple, total = _coverage(uv[group][flat > 0], resolution)
        overlap += multiple
        covered += total
    return float(distorted / areas.sum()) if areas.sum() else 0.0, overlap / max(1, covered)


def _front_aligned(vertices, options):
    """Use declared Blender-world front if available, otherwise test horizontal PCA.

    The geometric fallback measures axial alignment only. It cannot infer a
    semantic front or resolve the sign of a principal axis.
    """
    declared = options.get("front_axis")
    if declared is not None:
        return str(declared).upper() == str(options.get("expected_front_axis", "-Y")).upper()
    values, vectors = np.linalg.eigh(np.cov(vertices[:, :2].T))
    return bool(
        values[0] >= 0.95 * values[1] or np.abs(vectors[:, -1]).max() >= np.cos(np.deg2rad(10))
    )


def _audit(lib, options):
    """Run against one joined static object, welding seams by exact position as in L0."""
    geometries = lib._geometry()
    (geom,) = geometries
    # L0 otherwise skips BVH checks above its default face limit. Never report an
    # unchecked high-poly mesh as intersection-free.
    config = {**options, "max_intersection_faces": len(geom.triangles)}
    base = lib._audit(geometries, config)
    points = geom.vertices[geom.triangles]
    _, topology, areas = lib._triangle_stats(geom.vertices, geom.triangles)
    valid = topology[areas > max(areas.max() * 1e-12, np.finfo(float).tiny)]
    edges = np.sort(valid[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    low, _, center, radius = lib._bounds(geometries)
    stretch = overlap = 0.0
    diagnostics = {}
    mesh = geom.obj.data
    if base["has_uv"]:
        loops = np.empty(len(points) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        coords = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", coords)
        # Blender runs the geometry directory as standalone modules.
        if __package__:
            from meshforge.geometry.retopo_v13 import uv_metrics
        else:
            from retopo_v13 import uv_metrics

        corners = coords.reshape(-1, 2)[loops].reshape(-1, 3, 2)
        diagnostics = uv_metrics(
            points, corners, geom.material_indices,
            resolution=int(options.get("atlas_resolution", 512)),
            stretch_limit=float(options.get("jacobian_limit", 4.0)),
        )
        # Preserve the original raster overlap metric and severity policy.
        diagnostics["uv_atlas_overlap_ratio"] = diagnostics.pop("uv_overlap_ratio")
        stretch, overlap = uv_quality(
            areas,
            corners,
            geom.material_indices,
            resolution=int(options.get("uv_grid", 256)),
            stretch_limit=float(options.get("stretch_limit", 2.0)),
        )
    metrics = {
        key: base[key]
        for key in (
            "face_count",
            "vertex_count",
            "self_intersection_ratio",
            "flipped_normal_ratio",
            "degenerate_face_ratio",
            "tiny_island_ratio",
            "is_watertight",
        )
    }
    metrics.update(diagnostics)
    metrics.update(
        non_manifold_edges=int(np.count_nonzero(counts > 2)),
        open_boundary_edges=int(np.count_nonzero(counts == 1)),
        sliver_face_ratio=sliver_face_ratio(points),
        uv_present=base["has_uv"],
        uv_stretch_ratio=stretch,
        uv_overlap_ratio=overlap,
        bounds_canonical=bool(lib._is_canonical(low, center, radius)),
        front_axis_aligned=_front_aligned(geom.vertices, options),
        texture_present=base["has_textures"],
    )
    # Dimensionless [0, 1] policy score. Preserve individual metrics for rerouting.
    problems = [
        min(1.0, 10 * metrics[k])
        for k in (
            "self_intersection_ratio",
            "flipped_normal_ratio",
            "degenerate_face_ratio",
            "sliver_face_ratio",
            "tiny_island_ratio",
        )
    ]
    problems += [
        not metrics[k]
        for k in (
            "is_watertight",
            "bounds_canonical",
            "front_axis_aligned",
            "uv_present",
            "texture_present",
        )
    ]
    problems += [stretch, overlap, min(1.0, 20 * base["non_manifold_edge_ratio"])]
    metrics["severity_score"] = float(np.mean(problems))
    return {"audit": base, "audit_v1": metrics}
