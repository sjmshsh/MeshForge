"""Headless retopology and native polygon, surface and atlas diagnostics.

An accepted quad_flow result includes a packed Blender library for DCC use.
Use mesh_path for downstream processing (original on rollback, GLB on success).
GLB stores triangles, so its round-trip audit is separate from the polygon audit.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

if __package__:
    from meshforge.eval.calibration import uv_jacobian_ratio
    from meshforge.geometry import audit_v1, watertight_bake
else:
    # Blender bundles NumPy, but need not have the host Python packages installed.
    _ROOT = Path(__file__).resolve().parent
    sys.path[:0] = [str(_ROOT), str(_ROOT.parent / "eval"), str(_ROOT.parent / "ops")]
    import audit_v1
    import watertight_bake
    from calibration import uv_jacobian_ratio


def _atlas_area(uv, resolution):
    """Integrate union and multiple coverage within the unit square by scanline.

    Clip horizontal intervals *after* intersecting the actual triangles. Integrate
    x exactly, sample y at row centers and bound temporary memory by row batches.
    """
    triangles = np.take_along_axis(uv, np.argsort(uv[:, :, 1])[:, :, None], axis=1)
    low, middle, high = triangles.transpose(1, 0, 2)
    step = max(1, 262144 // len(uv))
    union = overlap = 0.0
    for start in range(0, resolution, step):
        levels = (np.arange(start, min(start + step, resolution)) + 0.5) / resolution
        row, face = np.nonzero((levels[:, None] >= low[:, 1]) & (levels[:, None] < high[:, 1]))
        if not len(row):
            continue
        a, b, c = low[face], middle[face], high[face]
        y = levels[row]
        end = np.where((y < b[:, 1])[:, None], a, c)
        left = a[:, 0] + (c[:, 0] - a[:, 0]) * ((y - a[:, 1]) / (c[:, 1] - a[:, 1]))
        right = b[:, 0] + (end[:, 0] - b[:, 0]) * ((y - b[:, 1]) / (end[:, 1] - b[:, 1]))
        events = np.sort(np.clip(np.column_stack((left, right)), 0, 1), axis=1)
        positions = (events + 2 * row[:, None]).ravel()
        order = positions.argsort()
        depth = np.cumsum(1 - 2 * (order % 2))[:-1]
        widths = np.diff(positions[order])
        union += widths[depth > 0].sum()
        overlap += widths[depth > 1].sum()
    return union / resolution, overlap / resolution


def uv_metrics(triangles, uv, materials=None, *, resolution=512, stretch_limit=4.0):
    """Per-triangle Jacobian condition numbers and independent unit material atlases.

    Missing tangent planes are excluded. Collapsed UVs count as bad and yield
    null for unbounded percentiles. OOB is the fraction of out-of-square corners.
    """
    points = np.asarray(triangles, float)
    coords = np.asarray(uv, float)
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(coords).all():
        raise ValueError("Expected nonempty finite triangles and UVs")
    if not 8 <= resolution <= 4096 or not 1 < stretch_limit < math.inf:
        raise ValueError("Invalid atlas resolution or stretch limit")
    ratios = uv_jacobian_ratio(points, coords)
    ratios = ratios[~np.isnan(ratios)]
    # Nearest rank remains well-defined for a mixture of finite and infinite values.
    quantiles = (
        np.percentile(ratios, [50, 95], method="inverted_cdf") if ratios.size else [np.nan] * 2
    )
    p50, p95 = (float(value) if np.isfinite(value) else None for value in quantiles)
    ids = np.zeros(len(coords), dtype=int) if materials is None else np.asarray(materials)
    if ids.shape != (len(coords),):
        raise ValueError("Expected one material per triangle")
    atlases = np.unique(ids)
    union = overlap = 0.0
    for material in atlases:
        area, shared = _atlas_area(coords[ids == material], resolution)
        union += area
        overlap += shared
    return {
        "uv_present": True,
        "uv_jacobian_p50": p50,
        "uv_jacobian_p95": p95,
        "uv_bad_face_ratio": float(np.mean(ratios > stretch_limit)) if ratios.size else None,
        "uv_collapsed_faces": int(np.isinf(ratios).sum()),
        "uv_atlas_utilization": float(union / len(atlases)),
        "uv_overlap_ratio": float(overlap / union) if union else 0.0,
        "uv_out_of_bounds_ratio": float(((coords < 0) | (coords > 1)).any(axis=2).mean()),
    }


def _edges(vertices, indices, sizes):
    """Polygon boundary edges, welded across attribute seams without adding diagonals."""
    points, mapping = np.unique(vertices, axis=0, return_inverse=True)
    corners = mapping.ravel()[indices]
    stops = sizes.cumsum()
    starts = stops - sizes
    ends = np.roll(corners, -1)
    ends[stops - 1] = corners[starts]
    edges, inverse, counts = np.unique(
        np.sort(np.column_stack((corners, ends)), axis=1),
        axis=0,
        return_counts=True,
        return_inverse=True,
    )
    normals = np.add.reduceat(np.cross(points[corners], points[ends]), starts, axis=0)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    pairs = np.flatnonzero(counts[inverse.ravel()] == 2)
    pairs = pairs[inverse.ravel()[pairs].argsort()].reshape(-1, 2)
    incident = np.repeat(np.arange(len(sizes)), sizes)[pairs]
    left, right = normals[incident].transpose(1, 0, 2)
    sharp = np.einsum("ij,ij->i", left, right) < math.cos(math.radians(30))
    features = points[edges[inverse.ravel()[pairs[sharp, 0]]]]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    stats = {
        "face_count": len(sizes),
        "quad_face_ratio": float(np.mean(sizes == 4)),
        "edge_count": len(edges),
        "edge_length_cv": float(lengths.std() / lengths.mean()) if lengths.mean() else None,
        "edge_length_p05_p50_p95": np.percentile(lengths, [5, 50, 95]).tolist(),
        "sharp_edge_count": len(features),
        "non_manifold_edges": int((counts > 2).sum()),
        "open_boundary_edges": int((counts == 1).sum()),
        "is_watertight": bool((counts == 2).all() and lengths.min() > 0),
        # Uncompressed quantized XYZ tokens per triangle corner plus BOS/EOS.
        "estimated_tokens": int(9 * (sizes - 2).sum() + 2),
    }
    return stats, features


def wireframe_metrics(vertices, faces):
    """Native polygon counts, edge flow and a triangulated face-token estimate."""
    vertices = np.asarray(vertices, float)
    sizes = np.asarray([len(f) for f in faces], dtype=int)
    if not sizes.size or sizes.min() < 3 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Expected vertices and polygons with at least three corners")
    indices = np.concatenate(faces)
    if (
        indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Invalid mesh coordinates or indices")
    return _edges(vertices, indices, sizes)[0]


def _directed_distances(points, vertices, faces):
    """Exhaustive query set, exact nearest vertices and triangles (no sampling)."""
    if __package__:
        import trimesh
        from scipy.spatial import cKDTree

        from meshforge.geometry.repr_export import _NumpyBVH

        tree = _NumpyBVH(trimesh.Trimesh(vertices=vertices, faces=faces, process=False))
        return tree.distance(points), cKDTree(vertices).query(points)[0]
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    coords = vertices.tolist()
    bvh = BVHTree.FromPolygons(coords, faces.tolist(), all_triangles=True)
    kd = KDTree(len(coords))
    for i, vertex in enumerate(coords):
        kd.insert(vertex, i)
    kd.balance()
    samples = points.tolist()
    return (
        np.asarray([bvh.find_nearest(p)[3] for p in samples], float),
        np.asarray([kd.find(p)[2] for p in samples], float),
    )


def mesh_deviation(source_vertices, source_faces, target_vertices, target_faces):
    """Exact discrete Hausdorff and symmetric unsquared Chamfer on all unique vertices.

    Also measure both directions against triangle interiors, in the same frame.
    The latter avoids penalizing mere changes in tessellation. These are discrete
    distances, not a continuous surface supremum or an area integral.
    """

    def clean(vertices, faces):
        v, f = np.asarray(vertices, float), np.asarray(faces)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError("Expected a finite indexed triangle mesh")
        triangles = v[f]
        a, b, c = triangles.transpose(1, 0, 2)
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
        if not valid.any():
            raise ValueError("No nondegenerate faces")
        points, mapping = np.unique(triangles[valid].reshape(-1, 3), axis=0, return_inverse=True)
        return points, mapping.reshape(-1, 3)

    source, src = clean(source_vertices, source_faces)
    target, dst = clean(target_vertices, target_faces)
    diag = np.linalg.norm(np.ptp(source, axis=0))
    a, av = _directed_distances(source, target, dst)
    b, bv = _directed_distances(target, source, src)
    if not all(np.isfinite(d).all() for d in (a, av, b, bv)):
        raise ValueError("Distance query failed")
    return {
        "hausdorff": float(max(av.max(), bv.max())),
        "chamfer": float((av.mean() + bv.mean()) / 2),
        "source_diagonal": float(diag),
        "surface_hausdorff_ratio": float(max(a.max(), b.max()) / diag),
        "surface_chamfer_ratio": float((a.mean() + b.mean()) / (2 * diag)),
    }


def self_intersection_pass(ratio, limit=0.001):
    """An unchecked or invalid value can never qualify as intersection-free."""
    if not 0 <= limit <= 1:
        raise ValueError("Invalid self-intersection limit")
    return ratio is not None and bool(0 <= ratio <= limit)


def _inspect(lib, obj, options):
    geom = next(g for g in lib._geometry() if g.obj == obj)
    mesh, vertices, triangles = obj.data, geom.vertices, geom.triangles
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    sizes = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    stats, features = _edges(vertices, corners, sizes)
    points = vertices[triangles]
    unique, welded, areas = lib._triangle_stats(vertices, triangles)
    ratio = lib._intersection_ratio([unique], [welded.reshape(-1, 3)])
    stats.update(
        triangle_count=len(triangles),
        degenerate_faces=int((areas == 0).sum()),
        sliver_face_ratio=audit_v1.sliver_face_ratio(points),
        self_intersection_ratio=ratio,
        self_intersection_pass=self_intersection_pass(
            ratio, options.get("max_self_intersection_ratio", 0.001)
        ),
        uv_present=False,
    )
    if mesh.uv_layers.active and options.get("measure_uv", True):
        loops = np.empty(triangles.size, np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        coords = np.empty((len(corners), 2), np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", coords.ravel())
        stats.update(
            uv_metrics(
                points,
                coords[loops.reshape(-1, 3)],
                geom.material_indices,
                resolution=options.get("uv_grid", 512),
                stretch_limit=options.get("stretch_limit", 4.0),
            )
        )
    return stats, geom, features


def _clean(target, *, triangulate=False):
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(target.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
        bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=1e-8)
        if triangulate:
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
        if not bm.faces:
            raise ValueError("Empty retopology")
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        bm.verts.index_update()
        weights = np.ones(len(bm.verts))
        closed = all(v.is_manifold for v in bm.verts)
        for edge in bm.edges:
            angle = edge.calc_face_angle(math.pi)
            if angle > math.radians(30):
                edge.smooth = False
            if edge.seam or not edge.smooth:
                angle = max(angle, math.pi * 0.5)
            for v in edge.verts:
                weights[v.index] = min(weights[v.index], max(0.02, 1 - angle * 2 / math.pi))
        bm.to_mesh(target.data)
        target.data.update()
        return closed, weights
    finally:
        bm.free()


def _native(lib, target, budget, options):
    import bpy

    lib._active(target)
    _clean(target, triangulate=True)
    if len(target.data.polygons) <= budget:
        return
    planar = target.modifiers.new("Planar patches", "DECIMATE")
    planar.decimate_type = "DISSOLVE"
    planar.angle_limit = math.radians(1)
    planar.delimit = {"NORMAL", "SEAM", "SHARP", "MATERIAL", "UV"}
    bpy.ops.object.modifier_apply(modifier=planar.name)
    _, weights = _clean(target, triangulate=True)
    # Blender collapse uses high group weights for vertices eligible for
    # removal. Quantize the weights to avoid a Python call for each vertex.
    group = target.vertex_groups.new(name="Feature protection")
    group_name = group.name
    bins = np.rint(weights * 64).astype(int)
    for value in np.unique(bins):
        group.add(np.flatnonzero(bins == value).tolist(), float(value / 64), "REPLACE")
    count = len(target.data.polygons)
    if count > budget:
        collapse = target.modifiers.new("Angle weighted", "DECIMATE")
        collapse.decimate_type = "COLLAPSE"
        collapse.vertex_group = group.name
        # A strong bias forces collapses through thin walls before creases
        # are touched. Keep the angle bias secondary to quadric error.
        collapse.vertex_group_factor = float(options.get("feature_weight", 0.01))
        collapse.use_collapse_triangulate = True
        collapse.use_symmetry = bool(options.get("use_symmetry", False))
        collapse.ratio = (budget - 1) / count
        if "FINISHED" not in bpy.ops.object.modifier_apply(modifier=collapse.name):
            raise RuntimeError("Decimation cancelled")
    if group_name in target.vertex_groups:
        target.vertex_groups.remove(target.vertex_groups[group_name])


def _quadriflow(target, budget, options):
    import bpy

    closed, _ = _clean(target)
    if not closed:
        return False
    status = bpy.ops.object.quadriflow_remesh(
        mode="FACES",
        target_faces=budget,
        use_mesh_symmetry=bool(options.get("use_symmetry", False)),
        use_preserve_sharp=True,
        use_preserve_boundary=True,
        seed=int(options.get("seed", 0)),
    )
    return "FINISHED" in status and bool(target.data.polygons)


def _retry_quadriflow(lib, source, budget, options):
    """Regularize pinched voxel junctions and retry from the untouched source."""
    import bpy

    # A finer grid can separate parts that touched on the coarse grid.
    # The final shape gate always compares to the source.
    for cells in (56, 96):
        pitch = max(source.dimensions) / cells
        target, _ = watertight_bake._remesh(
            lib, source, max(3 * budget, 2000), {**options, "voxel_size": pitch}
        )
        smooth = target.modifiers.new("Regularize junctions", "SMOOTH")
        smooth.factor = 0.5
        smooth.iterations = 3
        bpy.ops.object.modifier_apply(modifier=smooth.name)
        target.data.validate()
        target.data.update()
        if _quadriflow(target, budget, options):
            target.name = "Retopo"
            target["regularized"] = True
            return target, pitch
        bpy.data.objects.remove(target, do_unlink=True)
    raise RuntimeError("QuadriFlow could not remesh this surface")


def _candidate(lib, source, pre, budget, options):
    import bpy

    profile = options["profile"]
    voxel = None
    if profile == "quad_flow" and (not pre["is_watertight"] or pre["self_intersection_ratio"]):
        target, voxel = watertight_bake._remesh(lib, source, max(4 * budget, 4000), options)
    else:
        target = bpy.data.objects.new("Retopo", source.data.copy())
        bpy.context.scene.collection.objects.link(target)
    target.name = "Retopo"
    lib._active(target)
    if profile == "native_lowpoly":
        _native(lib, target, budget, options)
        # Intersecting shells and crowded seams can block safe collapses.
        # Retry once on a higher resolution closed proxy, then run exactly
        # the same final checks against the untouched original.
        trial, _, _ = _inspect(lib, target, {**options, "measure_uv": False})
        limit = min(
            pre["self_intersection_ratio"], options.get("max_self_intersection_ratio", 0.001)
        )
        if (
            trial["triangle_count"] > budget
            or trial["self_intersection_ratio"] > limit
            or (pre["is_watertight"] and not trial["is_watertight"])
        ):
            bpy.data.objects.remove(target, do_unlink=True)
            target, voxel = watertight_bake._remesh(
                lib, source, max(2400, budget * 12 // 5), options
            )
            target.name = "Retopo"
            _native(lib, target, budget, options)
    else:
        if not _quadriflow(target, budget, options):
            bpy.data.objects.remove(target, do_unlink=True)
            target, voxel = _retry_quadriflow(lib, source, budget, options)
        bpy.ops.object.shade_smooth()
    bpy.context.view_layer.update()
    return target, voxel


def _gate(pre, post, deviation, options):
    """Collect every reason to retain the source. Missing measurements fail closed."""
    reasons = []
    limit = options.get("max_self_intersection_ratio", 0.001)
    ratio = post.get("self_intersection_ratio")
    if not self_intersection_pass(ratio, limit):
        reasons.append("self_intersection_limit")
    elif ratio > pre["self_intersection_ratio"]:
        reasons.append("new_self_intersections")
    tolerance = options.get("max_hausdorff_ratio", 0.05)
    error = deviation.get("surface_hausdorff_ratio")
    if error is None or not 0 <= error <= tolerance:
        reasons.append("hausdorff_limit")
    if (pre["is_watertight"] or options["profile"] == "quad_flow") and not post["is_watertight"]:
        reasons.append("not_watertight")
    if post["degenerate_faces"]:
        reasons.append("degenerate_geometry")
    if options["profile"] == "native_lowpoly" and post["triangle_count"] > options["target_faces"]:
        reasons.append("face_budget")
    if not post.get("uv_atlas_utilization") or post.get("uv_collapsed_faces"):
        reasons.append("invalid_atlas")
    elif post["uv_overlap_ratio"] > options.get("max_uv_overlap", 0.001):
        reasons.append("uv_overlap")
    return reasons


def _rebake(lib, source, target, output, options, result):
    import bpy

    scene = bpy.context.scene
    result["device"] = lib._gpu(scene, options.get("backend", "CPU").upper())
    scene.cycles.samples = int(options.get("bake_samples", 4))
    scene.cycles.use_denoising = False
    resolution = int(options.get("bake_resolution", 1024))
    margin = int(options.get("bake_margin", max(2, resolution // 512)))
    # xatlas expects triangles. Smart project preserves native quad loops.
    if options["profile"] == "quad_flow":
        for uv in list(target.data.uv_layers):
            target.data.uv_layers.remove(uv)
        watertight_bake._smart_project(lib, target, resolution, margin)
        result["unwrap"] = "smart_project"
    else:
        result["unwrap"] = watertight_bake._unwrap(lib, target, resolution, margin)
    post, geom, _ = _inspect(lib, target, options)
    result["post"] = post
    if options["profile"] == "quad_flow" and post["quad_face_ratio"] < 0.8:
        result["review_reasons"].append("low_quad_ratio")
    size = result["voxel_size"] or max(source.dimensions) / 160
    extrusion = float(options.get("cage_extrusion", 2.5 * size))
    distance = float(options.get("max_ray_distance", 3 * extrusion))
    result["baked_maps"] = watertight_bake._transfer(
        lib, source, target, output, resolution, extrusion, distance, margin
    )
    lib._active(target)
    if options["profile"] == "quad_flow":
        bpy.data.libraries.write(
            str(output / "topology.blend"), {target}, fake_user=True, compress=True
        )
    path = output / "candidate.glb"
    status = bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_animations=False,
        export_tangents=True,
    )
    if "FINISHED" not in status or not path.is_file():
        raise RuntimeError("Candidate export failed")
    return path, geom


def _run_asset(path, output, options):
    import _blender_fused_worker as lib
    import ingest

    start = time.perf_counter()
    budget = options["target_faces"]
    result = {
        "status": "rolled_back",
        "profile": options["profile"],
        "target_faces": budget,
        "mesh_path": str(path),
        "output_glb": None,
        "review_reasons": [],
    }
    ingest._import(path, options)
    source = ingest._flatten(lib, join=True)
    pre, before, _ = _inspect(lib, source, options)
    result["pre"] = pre
    if options["profile"] == "audit":
        return pre
    reasons = result["review_reasons"]
    try:
        _, _, center, radius = lib._bounds([before])
        target, result["voxel_size"] = _candidate(lib, source, pre, budget, options)
        result["regularized"] = bool(target.get("regularized"))
        glb, candidate = _rebake(lib, source, target, output, options, result)
        result["candidate_glb"] = str(glb)
        original = watertight_bake._views(lib, source, output, "original", center, radius, options)
        lib._load(glb)
        (reloaded,) = lib._geometry()
        after, exported, _ = _inspect(lib, reloaded.obj, options)
        result["roundtrip"] = after
        result["deviation"] = mesh_deviation(
            before.vertices, before.triangles, exported.vertices, exported.triangles
        )
        reasons.extend(_gate(pre, after, result["deviation"], options))
        if options["profile"] == "quad_flow":
            native = mesh_deviation(
                before.vertices, before.triangles, candidate.vertices, candidate.triangles
            )
            result["native_deviation"] = native
            for reason in _gate(pre, result["post"], native, options):
                if reason not in reasons:
                    reasons.append(reason)
        rebaked = watertight_bake._views(
            lib, reloaded.obj, output, "rebaked", center, radius, options
        )
        scores = [
            watertight_bake.visual_metrics(
                watertight_bake._composite(lib, a), watertight_bake._composite(lib, b)
            )
            for a, b in zip(original, rebaked, strict=True)
        ]
        result["psnr_vs_pre"], result["ssim_vs_pre"] = np.mean(scores, axis=0).tolist()
        if result["psnr_vs_pre"] < options.get("min_psnr", 20):
            reasons.append("low_psnr")
        if result["ssim_vs_pre"] < options.get("min_ssim", 0.8):
            reasons.append("low_ssim")
        if not reasons:
            result.update(status="passed", mesh_path=str(glb), output_glb=str(glb))
            if options["profile"] == "quad_flow":
                result["output_blend"] = str(output / "topology.blend")
    except (RuntimeError, ValueError, OSError, AttributeError, TypeError) as exc:
        reasons.append(str(exc))
    result["elapsed_s"] = time.perf_counter() - start
    return result


def _wait_for_blender(process, timeout, max_rss_mib):
    """Bound runtime everywhere and watch resident memory on Linux.

    A remesher can grow far beyond its input size. Virtual memory includes
    mapped GPU address space and is not an appropriate physical limit.
    """
    deadline = time.monotonic() + timeout
    status = Path(f"/proc/{process.pid}/status")
    try:
        while process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            if sys.platform == "linux" and status.exists():
                try:
                    for line in status.read_text().splitlines():
                        if line.startswith("VmRSS:") and int(line.split()[1]) > max_rss_mib * 1024:
                            raise RuntimeError(f"Blender exceeded {max_rss_mib} MiB RSS")
                except FileNotFoundError:
                    pass  # Process exited between the status check and the read.
            try:
                process.wait(timeout=min(remaining, 0.5))
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def _headless(path, directory, options):
    """Use one isolated Blender per job so even a native remesher crash rolls back."""
    from importlib.util import find_spec

    from meshforge.geometry.auto_ingest import auto_ingest

    config = options.copy()
    executable = str(
        config.pop("blender_path", None)
        or os.getenv("BLENDER_EXECUTABLE")
        or shutil.which("blender-headless")
        or "blender"
    )
    threads = int(config.pop("blender_threads", 8))
    timeout = float(config.pop("timeout_sec", 600))
    max_rss_mib = int(config.pop("max_rss_mib", 4096))
    if threads < 1 or not 0 < timeout < math.inf or max_rss_mib <= 0:
        raise ValueError("Invalid worker resources")
    prepared = auto_ingest(
        path,
        config.pop("cache_dir", directory.parent / "ingest_cache"),
        blender_path=executable,
        blender_threads=threads,
        timeout_sec=timeout,
        up_axis=config.get("up_axis"),
    )
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    if find_spec("xatlas") is not None:
        env["MESHFORGE_XATLAS_PYTHON"] = sys.executable
    job = directory / "job.json"
    job.write_text(
        json.dumps(
            {"mesh_path": str(Path(prepared.mesh_path).resolve()), "config": config},
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    with (
        (directory / "blender.log").open("w") as log,
        subprocess.Popen(
            [
                executable,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--threads",
                str(threads),
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                str(job),
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        _wait_for_blender(process, timeout, max_rss_mib)
    return json.loads((directory / "result.json").read_text(encoding="utf-8"))


def audit_asset(path: str | Path, **config) -> dict:
    """Run the extended topology and UV audit alone on a static mesh."""
    with tempfile.TemporaryDirectory() as work:
        config.setdefault("cache_dir", Path(work) / "cache")
        return _headless(path, Path(work), dict(config, profile="audit", target_faces=0))


def retopologize_asset(
    path: str | Path,
    output_dir: str | Path,
    *,
    profile: str = "quad_flow",
    target_faces: int = 2000,
    max_hausdorff_ratio: float = 0.05,
    max_self_intersection_ratio: float = 0.001,
    **config,
) -> dict:
    """Clean and rebake one asset without modifying the source.

    quad_flow targets a quad count. native_lowpoly enforces a triangle ceiling.
    max_hausdorff_ratio limits bidirectional vertex-to-surface error as a fraction
    of the source bounding-box diagonal. Set max_self_intersection_ratio=0 for
    a zero-tolerance gate. Pass backend="OPTIX" for GPU Cycles, or use CPU.
    timeout_sec (600) and max_rss_mib (4096, Linux) bound the Blender worker.
    Failed candidates are retained only as diagnostics in the job directory.
    """
    if profile not in {"quad_flow", "native_lowpoly"}:
        raise ValueError("Expected quad_flow or native_lowpoly")
    if (
        not isinstance(target_faces, int)
        or target_faces < 4
        or int(config.get("bake_resolution", 1024)) < 16
    ):
        raise ValueError("Invalid target_faces or bake_resolution")
    if not 0 <= max_hausdorff_ratio < math.inf or not 0 <= max_self_intersection_ratio <= 1:
        raise ValueError("Invalid geometric tolerance")
    options = dict(
        config,
        profile=profile,
        target_faces=target_faces,
        max_hausdorff_ratio=max_hausdorff_ratio,
        max_self_intersection_ratio=max_self_intersection_ratio,
    )
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=profile + "-", dir=root))
    try:
        result = _headless(path, directory, options)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        result = {"status": "rolled_back", "profile": profile, "review_reasons": [str(exc)]}
    if result["status"] != "passed":
        result.update(mesh_path=str(path), output_glb=None)
    return {**result, "original_path": str(path), "job_dir": str(directory)}


if __name__ == "__main__":
    job = Path(sys.argv[sys.argv.index("--") + 1])
    request = json.loads(job.read_text(encoding="utf-8"))
    result = _run_asset(Path(request["mesh_path"]), job.parent, request["config"])
    (job.parent / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
