"""Metric, Z-up sequences with material-point correspondence.

A mesh sample is bound once by triangle index and barycentric coordinates.
Cameras use OpenCV axes, half-integer pixel centres and axial depth in metres.
Only numpy and the standard library are required inside the Blender worker.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from meshforge.ad_gs import GaussianAsset
    from meshforge.sequence import RightsRecord


def _triangles(value, vertices):
    a = np.asarray(value)
    if (
        a.dtype.kind not in "iu"
        or a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or a.min() < 0
        or a.max() >= len(vertices)
    ):
        raise ValueError("expected non-empty in-range triangle indices")
    return a


@dataclass(frozen=True, eq=False)
class Dynamic4DAsset:
    """Time-major metric positions. Row identity must be stable for correspondence.

    Supply a shared (F,3) index array or one per frame, including ragged input
    for L0. Gaussian rows are persistent splat centres. Optional basis columns
    are their oriented one-sigma axes. Explicit sample times override nominal
    fps for every derivative. Duration measures first to last observation.
    """

    vertices: np.ndarray | tuple[np.ndarray, ...]
    faces: np.ndarray | tuple[np.ndarray, ...] | None = None
    fps: float = 12.0
    timestamps: np.ndarray | None = None
    kind: Literal["mesh", "glb", "4dgs"] = "mesh"
    rights: RightsRecord | None = None
    bone_count: int = 0
    loop: bool = False
    part_ids: np.ndarray | None = None
    bone_ids: np.ndarray | None = None
    face_rgb: np.ndarray | None = None
    gaussian_axes: np.ndarray | None = None
    point_ids: np.ndarray | None = None
    # Maps coordinates in the original source to the current metric frame.
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    smoothed_frames: tuple[int, ...] = ()
    rolled_back: bool = False
    topology_constant: bool = field(init=False)

    def __post_init__(self):
        if (
            self.kind not in ("mesh", "glb", "4dgs")
            or type(self.bone_count) is not int
            or self.bone_count < 0
        ):
            raise ValueError("invalid representation or bone count")
        if self.T < 2 or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("need at least two frames and positive finite fps")
        ts = (
            np.arange(self.T) / self.fps
            if self.timestamps is None
            else np.asarray(self.timestamps, dtype=float)
        )
        if ts.shape != (self.T,) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
            raise ValueError("timestamps must increase strictly")
        object.__setattr__(self, "timestamps", ts)
        frames = tuple(np.asarray(v, dtype=float) for v in self.vertices)
        if any(
            v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all() for v in frames
        ):
            raise ValueError("expected finite non-empty (N,3) positions per frame")
        stable = all(len(v) == len(frames[0]) for v in frames)
        if (self.faces is None) != (self.kind == "4dgs"):
            raise ValueError("only Gaussian sequences omit faces")
        if self.faces is not None:
            if not len(self.faces):
                raise ValueError("empty topology")
            if np.ndim(self.faces[0]) == 1:
                faces = _triangles(self.faces, min(frames, key=len))
            else:
                if len(self.faces) != self.T:
                    raise ValueError("one connectivity array required per frame")
                faces = tuple(_triangles(f, v) for f, v in zip(self.faces, frames))
                stable &= all(np.array_equal(f, faces[0]) for f in faces[1:])
                if stable:
                    faces = faces[0]
            object.__setattr__(self, "faces", faces)
            count = len(self.frame_faces(0))
            for labels, limit in ((self.part_ids, 2**31 - 1), (self.bone_ids, self.bone_count)):
                if labels is not None and (
                    labels.shape != (count,)
                    or labels.dtype.kind not in "iu"
                    or labels.min() < 0
                    or labels.max() > limit
                ):
                    raise ValueError("invalid per-triangle labels")
            if self.face_rgb is not None and (
                self.face_rgb.shape != (count, 3) or not np.isfinite(self.face_rgb).all()
            ):
                raise ValueError("expected RGB per face")
        if self.point_ids is not None:
            if len(self.point_ids) != self.T:
                raise ValueError("expected point identities at every time")
            for ids, v in zip(self.point_ids, frames):
                if len(ids) != len(v) or len(np.unique(ids)) != len(v):
                    raise ValueError("expected unique point identities")
                stable &= np.array_equal(ids, self.point_ids[0])
        if self.gaussian_axes is not None and (
            self.kind != "4dgs"
            or not stable
            or self.gaussian_axes.shape != (self.T, len(frames[0]), 3, 3)
            or not np.isfinite(self.gaussian_axes).all()
        ):
            raise ValueError("expected (T,N,3,3) Gaussian axes")
        object.__setattr__(self, "topology_constant", stable)
        if stable:
            frames = (
                self.vertices
                if isinstance(self.vertices, np.ndarray) and self.vertices.dtype == float
                else np.stack(frames)
            )
        object.__setattr__(self, "vertices", frames)

    @property
    def T(self):
        return len(self.vertices)

    @property
    def duration_s(self):
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def has_skeleton(self):
        return self.bone_count > 0

    def frame_faces(self, index):
        return self.faces[index] if isinstance(self.faces, tuple) else self.faces

    @classmethod
    def from_gaussians(cls, splats: GaussianAsset, poses, timestamps, *, rights=None):
        """Bind object-local splats to SE(3) object-to-world poses, retaining row order."""
        splats.conventions.require_metric()
        splats.validate()
        matrices = np.asarray(poses, dtype=float)
        if len(timestamps) < 2 or matrices.shape != (len(timestamps), 4, 4):
            raise ValueError("one rigid pose per timestamp required")
        r = matrices[:, :3, :3]
        if not (
            np.isfinite(matrices).all()
            and np.allclose(matrices[:, 3], [0, 0, 0, 1])
            and np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-6)
            and np.allclose(np.linalg.det(r), 1)
        ):
            raise ValueError("invalid rigid pose")
        centres = splats.xyz @ r.transpose(0, 2, 1) + matrices[:, None, :3, 3]
        basis = splats._rotation(slice(None)) * splats.scales_m[:, None, :]
        dt = np.median(np.diff(timestamps))
        return cls(
            centres,
            kind="4dgs",
            timestamps=timestamps,
            fps=1 / dt if dt > 0 else 0,
            rights=rights,
            gaussian_axes=r[:, None] @ basis,
        )


@dataclass(frozen=True)
class Dynamic4DAudit:
    topology_constant: bool
    min_edge_ratio: float | None
    max_edge_ratio: float | None
    torn_edges: tuple[int, ...]
    self_intersections: tuple[int, ...]
    intersection_spikes: tuple[int, ...]
    penetration_m: tuple[float, ...]
    velocity_p95: float | None
    acceleration_p95: float | None
    jerk_p95: float | None
    centroid_velocity_p95: float
    centroid_acceleration_p95: float
    centroid_jerk_p95: float
    teleport_frames: tuple[int, ...]
    jitter_frames: tuple[int, ...]
    loop_seam_snap: bool
    static_animation_flag: bool
    flags: tuple[str, ...]


@dataclass(frozen=True)
class Dynamic4DBundle:
    """Paths to a completed, independently reprojected bundle."""

    root: Path
    point_tracks_3d: Path
    scene_flow_3d: Path
    manifest: Path
    reprojection_p95_px: float
    conservation_max_m: float
    optical_flow_max_px: float


def _triangle_pairs_intersect(a, b):
    """Separating axes for triangles, including in-plane edges for coplanar pairs.

    Count proper overlaps. A shared boundary or isolated tangent is not a tear.
    """
    ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    axes = np.concatenate(
        (
            na[:, None],
            nb[:, None],
            np.cross(ea[:, :, None], eb[:, None]).reshape(len(a), 9, 3),
            np.cross(na[:, None], ea),
            np.cross(nb[:, None], eb),
        ),
        axis=1,
    )
    # Project relative to the first vertex to retain precision far from the origin.
    pa = (a - a[:, :1]) @ axes.transpose(0, 2, 1)
    pb = (b - a[:, :1]) @ axes.transpose(0, 2, 1)
    gap = np.maximum(pa.min(1) - pb.max(1), pb.min(1) - pa.max(1))
    # Positions are normalized by rest extent. Float32 pose evaluation can
    # move touching edges by a few ULPs between otherwise rigid samples.
    tolerance = 1e-6 * np.linalg.norm(axes, axis=2)
    flat = (np.ptp(pa, axis=1) <= tolerance) & (np.ptp(pb, axis=1) <= tolerance)
    return np.all(np.where(flat, gap <= tolerance, gap < -tolerance), axis=1)


def _intersections(vertices, faces):
    from scipy.spatial import cKDTree

    tri = vertices[faces]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    centres, radius = (lo + hi) / 2, (hi - lo).max(1) / 2
    tree = cKDTree(centres)
    total = 0
    # Visit each pair from its larger bounding cube. Bound temporary SAT storage.
    for start in range(0, len(tri), 256):
        rows = tree.query_ball_point(
            centres[start : start + 256], 2 * radius[start : start + 256], p=np.inf
        )
        i = np.repeat(np.arange(start, start + len(rows)), list(map(len, rows)))
        j = np.concatenate(rows).astype(int)
        keep = (radius[i] > radius[j]) | ((radius[i] == radius[j]) & (i < j))
        keep &= ((lo[i] <= hi[j]) & (lo[j] <= hi[i])).all(1)
        i, j = i[keep], j[keep]
        separate = ~(faces[i, :, None] == faces[j, None, :]).any((1, 2))
        i, j = i[separate], j[separate]
        for k in range(0, len(i), 4096):
            total += int(
                _triangle_pairs_intersect(tri[i[k : k + 4096]], tri[j[k : k + 4096]]).sum()
            )
    return total


def _motion(points, times):
    values = []
    for _ in range(3):
        dt = np.diff(times)
        points = np.diff(points, axis=0) / dt.reshape((-1,) + (1,) * (points.ndim - 1))
        times = (times[1:] + times[:-1]) / 2
        values.append(float(np.percentile(np.linalg.norm(points, axis=-1), 95)) if len(dt) else 0.0)
    return tuple(values)


def _isolated(points, times, scale):
    """Out-and-back movement far outside both adjacent velocity predictions."""
    if len(times) < 5:
        return {}
    dt = np.diff(times)[:, None, None]
    velocity = np.diff(points, axis=0) / dt
    expected = points[1:-3] + (points[3:-1] - points[1:-3]) * dt[1:-2] / (dt[1:-2] + dt[2:-1])
    residual = np.linalg.norm(points[2:-2] - expected, axis=-1)
    left = points[1:-3] + velocity[:-3] * dt[1:-2]
    right = points[3:-1] - velocity[3:] * dt[2:-1]
    disagreement = np.maximum(
        np.linalg.norm(left - expected, axis=-1), np.linalg.norm(right - expected, axis=-1)
    )
    mask = (residual > 0.01 * scale) & (residual > 6 * disagreement)
    return {int(k + 2): (mask[k], expected[k]) for k in np.flatnonzero(mask.any(1))}


def _scale(asset):
    size = np.ptp(asset.vertices[0], axis=0).max()
    if asset.gaussian_axes is not None:
        size = max(size, 2 * np.linalg.norm(asset.gaussian_axes[0], axis=2).max())
    return float(size)


def audit_dynamic_4d_asset(asset: Dynamic4DAsset) -> Dynamic4DAudit:
    """L0. Ratios use the first pose and derivatives use actual elapsed seconds.

    Gaussian penetration refers to the one-sigma envelope when available.
    Mesh-only tests and untrackable point metrics remain explicitly unavailable.
    """
    v, t = asset.vertices, asset.timestamps
    scale = max(_scale(asset), 1e-9)
    stable = asset.topology_constant
    centroid = np.stack([p.mean(axis=0) for p in v])[:, None]
    motion = _motion(v, t) if stable else (None,) * 3
    path = v if stable else centroid
    step = np.linalg.norm(np.diff(path, axis=0), axis=-1).max(1)
    speeds = step / np.diff(t)
    typical = np.median(speeds)
    teleports = tuple(
        int(k + 1)
        for k in np.flatnonzero((step > scale * 0.25) & ((speeds > 5 * typical) | (step > scale)))
    )
    seam = bool(
        asset.loop
        and np.linalg.norm(path[-1] - path[0], axis=-1).max()
        > max(scale * 0.05, 4 * np.median(step))
    )
    jitter = set(_isolated(path, t, scale))
    if len(path) >= 4:
        # Consecutive sharp reversals are suspect even if neither excursion is
        # isolated enough for automatic correction. Ignore sub-percent noise.
        d = np.diff(path, axis=0)
        lengths = np.linalg.norm(d, axis=-1)
        reversal = np.sum(d[1:] * d[:-1], axis=-1) < -np.sqrt(0.5) * lengths[1:] * lengths[:-1]
        reversal &= np.minimum(lengths[1:], lengths[:-1]) > 0.01 * scale
        for i in np.flatnonzero(np.any(reversal[1:] & reversal[:-1], axis=1)):
            jitter.update([int(i + 1), int(i + 2)])
    static = bool(stable and np.max(np.abs(v - v[0])) <= scale * 1e-6)
    if static and asset.gaussian_axes is not None:
        axes = asset.gaussian_axes
        static = bool(np.max(np.abs(axes - axes[0])) <= scale * 1e-6)
    depth = []
    intersections = []
    torn = []
    minimum = maximum = None
    if asset.faces is not None and stable:
        f = asset.faces
        edges = np.unique(
            np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
        )
        u, w = edges.T
        rest = np.linalg.norm(v[0, u] - v[0, w], axis=1)
        valid = rest > 1e-12 * scale
        u, w, rest = u[valid], w[valid], rest[valid]
    for k, frame in enumerate(v):
        z = frame[:, 2]
        if asset.gaussian_axes is not None:
            z = z - np.linalg.norm(asset.gaussian_axes[k, :, 2], axis=1)
        depth.append(max(0.0, float(-z.min())))
        if asset.faces is not None:
            intersections.append(_intersections((frame - frame[0]) / scale, asset.frame_faces(k)))
            if stable and len(rest):
                ratio = np.linalg.norm(frame[u] - frame[w], axis=1) / rest
                minimum = min(1.0 if minimum is None else minimum, float(ratio.min()))
                maximum = max(1.0 if maximum is None else maximum, float(ratio.max()))
                torn.append(int(np.count_nonzero((ratio > 2.5) | (ratio < 0.2))))
    spikes = tuple(i for i, n in enumerate(intersections) if n > intersections[0])
    flags = tuple(
        name
        for name, bad in (
            ("topology_change", not stable),
            ("skinning_tear", any(torn)),
            ("self_intersection_spike", spikes),
            ("ground_penetration", max(depth) > scale * 1e-6),
            ("teleport", teleports),
            ("jitter", jitter),
            ("loop_seam_snap", seam),
            ("static_animation", static),
        )
        if bad
    )
    return Dynamic4DAudit(
        stable,
        minimum,
        maximum,
        tuple(torn),
        tuple(intersections),
        spikes,
        tuple(depth),
        *motion,
        *_motion(centroid, t),
        teleports,
        tuple(sorted(jitter)),
        seam,
        static,
        flags,
    )


def _safe_change(before, after):
    if not set(after.flags) <= set(before.flags):
        return False
    for name in (
        "torn_edges",
        "penetration_m",
        "self_intersections",
        "velocity_p95",
        "acceleration_p95",
        "jerk_p95",
        "centroid_velocity_p95",
        "centroid_acceleration_p95",
        "centroid_jerk_p95",
        "max_edge_ratio",
    ):
        a, b = getattr(before, name), getattr(after, name)
        if a is not None and np.any(np.asarray(b) > np.asarray(a) + 1e-9):
            return False
    return (
        (before.min_edge_ratio is None or after.min_edge_ratio >= before.min_edge_ratio - 1e-9)
        and set(after.teleport_frames) <= set(before.teleport_frames)
        and set(after.jitter_frames) < set(before.jitter_frames)
    )


def clean_dynamic_4d_asset(
    asset: Dynamic4DAsset, *, target_size_m: float | None = 1.0, max_correction: float = 0.08
) -> Dynamic4DAsset:
    """L1. Use one similarity for the clip, then try a bounded temporal median.

    Pass target_size_m=None for measured scale. The correction cap is a fraction
    of rest size. Leave large events, endpoints and unsupported motion untouched.
    """
    if not asset.topology_constant:
        raise ValueError("cannot clean changing topology")
    size = _scale(asset)
    if (
        size <= 0
        or not 0 <= max_correction <= 1
        or (target_size_m is not None and (not np.isfinite(target_size_m) or target_size_m <= 0))
    ):
        raise ValueError("invalid rest extent, target size or correction cap")
    s = 1.0 if target_size_m is None else target_size_m / size
    rest = asset.vertices[0]
    offset = (rest.min(axis=0) + rest.max(axis=0)) / 2
    offset[2] = rest[:, 2].min()
    axes = asset.gaussian_axes
    if axes is not None:
        offset[2] = (rest[:, 2] - np.linalg.norm(axes[0, :, 2], axis=1)).min()
    transform = np.diag([s, s, s, 1.0])
    transform[:3, 3] = -s * offset
    base = replace(
        asset,
        vertices=(asset.vertices - offset) * s,
        transform=transform @ asset.transform,
        gaussian_axes=None if axes is None else axes * s,
        smoothed_frames=(),
        rolled_back=False,
    )
    if not max_correction:
        return base
    candidates = _isolated(base.vertices, base.timestamps, s * size)
    if not candidates:
        return base
    proposal = base.vertices.copy()
    changed = []
    for k, (mask, expected) in candidates.items():
        if k - 1 in candidates or k + 1 in candidates:
            continue
        # Median of forward, backward and interpolated positions.
        p = base.vertices
        dt = np.diff(asset.timestamps)
        left = p[k - 1] + (p[k - 1] - p[k - 2]) * dt[k - 1] / dt[k - 2]
        right = p[k + 1] - (p[k + 2] - p[k + 1]) * dt[k] / dt[k + 1]
        median = np.median([left, expected, right], axis=0)
        if np.max(np.linalg.norm(median[mask] - p[k, mask], axis=1)) <= max_correction * size * s:
            proposal[k, mask] = median[mask]
            changed.append(k)
    if not changed:
        return base
    trial = replace(base, vertices=proposal, smoothed_frames=tuple(changed))
    if _safe_change(audit_dynamic_4d_asset(base), audit_dynamic_4d_asset(trial)):
        return trial
    return replace(base, rolled_back=True)


def _blender(work, blender_path, **job):
    request = work / "job.json"
    request.write_text(json.dumps(job, allow_nan=False))
    command = [
        str(blender_path),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--threads",
        "8",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        str(request),
    ]
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(
            command, check=False, stdout=log, stderr=subprocess.STDOUT, timeout=1800
        )
        if result.returncode:
            log.seek(max(0, log.tell() - 2000))
            raise RuntimeError("Blender worker failed: " + log.read().decode(errors="replace"))


def load_animated_glb(
    path, *, frame_count=16, fps=12.0, start_s=0.0, rights=None, loop=False, blender_path="blender"
) -> Dynamic4DAsset:
    """Evaluate Blender's active glTF clip at evenly spaced times in seconds.

    Accept embedded GLBs only. Material base colours are sampled per triangle
    for an opaque geometry pass. A rig or animation header alone proves no motion.
    """
    path = Path(path).resolve()
    if frame_count < 2 or not np.isfinite(fps) or fps <= 0 or not np.isfinite(start_s):
        raise ValueError("invalid sampling interval")
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("truncated GLB header")
        magic, version, total, size, kind = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF"
            or version != 2
            or kind != b"JSON"
            or total != path.stat().st_size
            or size > min(total - 20, 64 << 20)
        ):
            raise ValueError("invalid GLB header")
        doc = json.loads(stream.read(size))
    if not isinstance(doc, dict) or not doc:
        raise ValueError("invalid GLB JSON")
    for key in ("buffers", "images"):
        entries = doc.get(key, [])
        if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
            raise ValueError(f"invalid GLB {key}")
        for item in entries:
            uri = item.get("uri", "data:")
            if not isinstance(uri, str) or not uri.startswith("data:"):
                raise ValueError("external GLB resources are unsupported")
    times = np.arange(frame_count) / fps
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        _blender(work, blender_path, source=str(path), times=(times + start_s).tolist())
        with np.load(work / "clip.npz") as clip:
            return Dynamic4DAsset(
                clip["vertices"],
                clip["faces"],
                fps,
                times,
                kind="glb",
                rights=rights,
                loop=loop,
                bone_count=int(clip["bone_count"]),
                bone_ids=clip["bone_ids"],
                part_ids=clip["part_ids"],
                face_rgb=clip["face_rgb"],
            )


def _base_colours(mesh, cache):
    rgb = np.full((len(mesh.loop_triangles), 3), 0.57)
    uv = mesh.uv_layers.active
    if uv:
        coords = np.empty(len(uv.data) * 2, dtype=np.float32)
        uv.data.foreach_get("uv", coords)
        loops = np.empty(len(rgb) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        coords = coords.reshape(-1, 2)[loops.reshape(-1, 3)].mean(1) % 1
    slots = np.empty(len(rgb), np.int32)
    mesh.loop_triangles.foreach_get("material_index", slots)
    for slot, material in enumerate(mesh.materials):
        if not material:
            continue
        mask = slots == slot
        rgb[mask] = material.diffuse_color[:3]
        if not material.use_nodes:
            continue
        shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if shader:
            base = shader.inputs["Base Color"]
            rgb[mask] = base.default_value[:3]
            source = base.links[0].from_node if base.is_linked else None
            if uv and source and source.type == "TEX_IMAGE" and source.image:
                img = source.image
                w, h = img.size
                if 0 < w * h <= 4096**2:
                    if img.name not in cache:
                        data = np.empty(h * w * 4, np.float32)
                        img.pixels.foreach_get(data)
                        cache[img.name] = data.reshape(h, w, 4)
                    x, y = (coords[mask] * [w, h]).astype(int).T
                    rgb[mask] = cache[img.name][y, x, :3]
    return rgb.clip(0, 1)


def _read_clip(bpy, work, job):
    from collections import defaultdict

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=job["source"])
    objects = sorted(
        (
            o
            for o in scene.objects
            if o.type == "MESH" and len(o.data.polygons) and o.visible_get() and not o.hide_render
        ),
        key=lambda o: o.name,
    )
    if not objects:
        raise ValueError("no mesh in GLB")
    bones = {}
    for obj in scene.objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                bones[obj.name, bone.name] = len(bones) + 1
    positions, topology, parts, labels, colours = [], [], [], [], []
    cache = {}
    for i, seconds in enumerate(job["times"]):
        frame = seconds * scene.render.fps / scene.render.fps_base
        scene.frame_set(int(np.floor(frame)), subframe=frame - np.floor(frame))
        graph = bpy.context.evaluated_depsgraph_get()
        points, faces = [], []
        offset = 0
        for part, obj in enumerate(objects, 1):
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.data
            mesh.calc_loop_triangles()
            v = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", v)
            m = np.asarray(evaluated.matrix_world)
            points.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
            f = np.empty(len(mesh.loop_triangles) * 3, np.int32)
            mesh.loop_triangles.foreach_get("vertices", f)
            f = f.reshape(-1, 3)
            faces.append(f + offset)
            offset += len(mesh.vertices)
            if i == 0:
                parts.extend([part] * len(f))
                colours.append(_base_colours(mesh, cache))
                rig = obj.find_armature()
                groups = (
                    {g.index: bones.get((rig.name, g.name)) for g in obj.vertex_groups}
                    if rig
                    else {}
                )
                for triangle in f:
                    weights = defaultdict(float)
                    if groups:
                        for idx in triangle:
                            for g in mesh.vertices[int(idx)].groups:
                                if groups.get(g.group) and g.weight > 0:
                                    weights[groups[g.group]] += g.weight
                    labels.append(max(weights, key=weights.get) if weights else 0)
        positions.append(np.concatenate(points))
        topology.append(np.concatenate(faces))
    np.savez(
        work / "clip.npz",
        vertices=positions,
        faces=topology,
        bone_count=len(bones),
        part_ids=parts,
        bone_ids=labels,
        face_rgb=np.concatenate(colours),
    )


def _render(bpy, work, job):
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
    from _blender_fused_worker import _gpu

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _gpu(scene, job["backend"])
    scene.cycles.samples = job["samples"]
    scene.cycles.max_bounces = 2
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_x = scene.render.resolution_y = side = job["resolution"]
    scene.render.resolution_percentage = 100
    world = bpy.data.worlds.new("Sky")
    world.color = (0.28, 0.34, 0.43)
    scene.world = world
    for direction, power in [((1, -2, 4), 3.0), ((-3, 2, 2), 1.5)]:
        light = bpy.data.lights.new("Sun", "SUN")
        light.energy = power
        light.angle = 0.2
        obj = bpy.data.objects.new("Sun", light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("Calibrated")
    camera = bpy.data.objects.new("Camera", cam)
    scene.collection.objects.link(camera)
    scene.camera = camera
    with np.load(work / "render.npz") as data:
        vertices, faces, colors, K, poses = (
            data[k] for k in ("vertices", "faces", "colors", "K", "poses")
        )
    cam.sensor_fit = "HORIZONTAL"
    cam.lens = K[0, 0] * cam.sensor_width / side
    cam.clip_start = max(1e-6, float(np.linalg.norm(poses[0, :3, 3] - vertices[0].mean(0))) * 1e-4)
    cam.clip_end = max(100.0, float(np.max(np.abs(vertices))) * 100)
    mesh = bpy.data.meshes.new("Surface")
    mesh.from_pydata(vertices[0].tolist(), [], faces.tolist())
    actor = bpy.data.objects.new("Actor", mesh)
    scene.collection.objects.link(actor)
    layer = mesh.color_attributes.new(name="Base", type="FLOAT_COLOR", domain="CORNER")
    rgba = np.column_stack([colors, np.ones(len(colors))]).astype(np.float32)
    layer.data.foreach_set("color", np.repeat(rgba, 3, axis=0).ravel())
    mat = bpy.data.materials.new("Matte")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = layer.name
    mat.node_tree.links.new(
        color.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"]
    )
    mesh.materials.append(mat)
    projection = []
    for t, v in enumerate(vertices):
        scene.frame_set(t)
        mesh.vertices.foreach_set("co", np.ascontiguousarray(v, dtype=np.float32).ravel())
        mesh.update()
        for j, pose in enumerate(poses):
            camera.matrix_world = Matrix((pose @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist())
            bpy.context.view_layer.update()
            if t == 0:
                graph = bpy.context.evaluated_depsgraph_get()
                clip = camera.calc_matrix_camera(graph, x=side, y=side)
                projection.append(np.asarray(clip @ camera.matrix_world.inverted()))
            scene.render.filepath = str(work / f"{t:04d}" / f"{j:02d}" / "rgb.png")
            bpy.ops.render.render(write_still=True)
    np.save(work / "projection.npy", projection)


def _cameras(vertices, views, side):
    low, high = vertices.min((0, 1)), vertices.max((0, 1))
    centre = (low + high) / 2
    radius = np.linalg.norm(vertices - centre, axis=-1).max()
    if not radius:
        raise ValueError("no spatial extent")
    K = np.array([[1.2 * side, 0.0, side / 2], [0.0, 1.2 * side, side / 2], [0.0, 0.0, 1.0]])
    poses = []
    for angle in np.arange(views) * 2 * np.pi / views + 0.55:
        back = np.array([np.sin(angle), -np.cos(angle), 0.35])
        back /= np.linalg.norm(back)
        right = np.array([np.cos(angle), np.sin(angle), 0.0])
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, np.cross(-back, right), -back], axis=1)
        pose[:3, 3] = centre + back * (3 * radius)
        poses.append(pose)
    return K, np.stack(poses)


def _project(points, K, pose):
    cam = (points - pose[:3, 3]) @ pose[:3, :3]
    if np.any(cam[..., 2] <= 0):
        raise ValueError("point behind the camera")
    return (cam @ K.T)[..., :2] / cam[..., 2:], cam[..., 2]


def _expand(counts):
    """Owner index and local offset for each element of a ragged array."""
    end = np.cumsum(counts)
    owner = np.repeat(np.arange(len(counts)), counts)
    return owner, np.arange(end[-1]) - (end - counts)[owner]


def _zbuffer(uv, z, faces, queries, side):
    """Perspective-correct nearest triangle at pixel centres AND continuous queries.

    A pixel-centre lookup for an off-centre track can cross a silhouette or a
    steep depth gradient. Query the identical triangles at the actual track UV.
    """
    xy = uv[faces]
    lo = np.floor(xy.min(1)).astype(int).clip(0, side)
    hi = (np.floor(xy.max(1)).astype(int) + 1).clip(0, side)
    extent = np.maximum(hi - lo, 0)
    area = np.prod(extent, axis=1)
    # Group all subpixel queries by the cell that contains them.
    cells = np.floor(queries).astype(int)
    inside = ((cells >= 0) & (cells < side)).all(1)
    keys = cells[inside] @ [1, side]
    query_ids = np.flatnonzero(inside)[np.argsort(keys)]
    counts = np.bincount(keys, minlength=side * side)
    starts = np.cumsum(counts) - counts
    depth = np.full(side * side + len(queries), np.inf)
    index = np.full(side * side, -1, dtype=np.int32)
    bary = np.zeros((side * side, 3))
    # Bound expansion by the number of samples, including concentrated
    # subpixel queries when the surface collapses into just a few pixels.
    integral = np.pad(counts.reshape(side, side), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    x0, y0 = lo.T
    x1, y1 = hi.T
    work = area + integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    end = np.cumsum(work)
    first = 0
    while first < len(faces):
        stop = max(
            first + 1, int(np.searchsorted(end, end[first] - work[first] + 200000, side="right"))
        )
        fi, offset = _expand(area[first:stop])
        fi += first
        first = stop
        if not len(fi):
            continue
        x = lo[fi, 0] + offset % extent[fi, 0]
        y = lo[fi, 1] + offset // extent[fi, 0]
        pixels = x + y * side
        parent, offset = _expand(counts[pixels])
        q = query_ids[starts[pixels[parent]] + offset]
        ids = np.concatenate((pixels, side * side + q))
        fi = np.concatenate((fi, fi[parent]))
        p = np.vstack((np.column_stack((x, y)) + 0.5, queries[q]))
        a, b, c = xy[fi].transpose(1, 0, 2)
        u, v, d = b - a, c - a, p - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        nz = np.abs(det) > 1e-14
        det[~nz] = 1.0
        w1 = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det
        w2 = (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det
        weights = np.stack([1 - w1 - w2, w1, w2], axis=1)
        keep = nz & (weights.min(1) >= -1e-10)
        ids, fi = ids[keep], fi[keep]
        weights = weights[keep] / z[faces[fi]]
        hit = 1 / weights.sum(1)
        np.minimum.at(depth, ids, hit)
        nearest = (ids < side * side) & (hit == depth[ids])
        index[ids[nearest]] = fi[nearest]
        bary[ids[nearest]] = weights[nearest] * hit[nearest, None]
    image = depth[: side * side].reshape(side, side)
    image[~np.isfinite(image)] = 0
    return image, index.reshape(side, side), bary.reshape(side, side, 3), depth[side * side :]


def _sample(vertices, faces, count, seed):
    rng = np.random.default_rng(seed)
    a, b, c = vertices[0, faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        raise ValueError("rest surface has zero area")
    indices = rng.choice(len(faces), count, p=area / area.sum())
    weights = rng.dirichlet(np.ones(3), count)
    return indices, weights


def _interpolate(vertices, triangles, weights):
    return np.einsum("...nij,ni->...nj", vertices[..., triangles, :], weights)


def _surface(asset):
    if asset.kind != "4dgs":
        return asset.vertices, asset.faces
    if asset.gaussian_axes is None:
        raise ValueError("need oriented axes for Gaussian surface export")
    # Gaussian densities have no unique surface. Bind a one-sigma triangulation
    # once in splat-local coordinates so its material points follow rotation.
    from trimesh.creation import icosphere

    sphere = icosphere(subdivisions=0)
    n = asset.vertices.shape[1]
    offsets = np.asarray(sphere.vertices) @ asset.gaussian_axes.swapaxes(-1, -2)
    vertices = asset.vertices[:, :, None] + offsets
    faces = np.asarray(sphere.faces) + np.arange(n)[:, None, None] * len(sphere.vertices)
    return vertices.reshape(asset.T, -1, 3), faces.reshape(-1, 3)


def _pixel_pass(folder, v, next_v, faces, part, bone, K, pose, queries, query_z, side):
    folder.mkdir(parents=True, exist_ok=True)
    uv, z = _project(v, K, pose)
    image, labels, bary, near = _zbuffer(uv, z, faces, queries, side)
    hit = labels >= 0
    if not hit.any():
        raise ValueError("empty depth image at the requested resolution")
    np.save(folder / "z_depth_m.npy", image.astype(np.float32))
    for name, ids in (("part", part), ("bone", bone)):
        np.save(folder / f"{name}_mask.npy", np.where(hit, ids[labels], 0).astype(np.int32))
    if next_v is not None:
        triangles = faces[labels[hit]]
        weights = bary[hit]
        delta = _interpolate(next_v - v, triangles, weights)
        destination = _interpolate(next_v, triangles, weights)
        pixel = np.argwhere(hit)[:, ::-1] + 0.5
        projected, _ = _project(destination, K, pose)
        # Rows correspond to nonzero depth in scanline order.
        np.savez(
            folder / "scene_flow_3d.npz",
            pixel_xy=pixel.astype(np.float32),
            world=delta.astype(np.float32),
            camera=(delta @ pose[:3, :3]).astype(np.float32),
            optical_flow=(projected - pixel).astype(np.float32),
        )
    return np.isfinite(near) & (query_z <= near * (1 + 1e-8))


def _write_bundle(a, root, *, views, resolution, points, seed, samples, backend, blender_path):
    from PIL import Image

    v, f = _surface(a)
    # Use the exact float coordinates consumed by Blender in both modalities.
    v = v.astype(np.float32).astype(float)
    idx, weights = _sample(v, f, points, seed)
    xyz = _interpolate(v, f[idx], weights)
    flow = _interpolate(np.diff(v, axis=0), f[idx], weights)
    residual = float(np.linalg.norm(xyz[:-1] + flow - xyz[1:], axis=-1).max())
    K, poses = _cameras(v, views, resolution)
    part = a.part_ids if a.part_ids is not None else np.ones(len(f), dtype=int)
    if a.kind == "4dgs":
        part = np.repeat(np.arange(1, a.vertices.shape[1] + 1), len(f) // a.vertices.shape[1])
    bone = a.bone_ids if a.bone_ids is not None else np.zeros(len(f), dtype=int)
    colors = a.face_rgb if a.face_rgb is not None else np.tile([0.18, 0.45, 0.67], (len(f), 1))
    np.savez(root / "render.npz", vertices=v, faces=f, colors=colors, K=K, poses=poses)
    _blender(root, blender_path, backend=backend, resolution=resolution, samples=samples)
    clip_matrices = np.load(root / "projection.npy")
    for filename in ("render.npz", "projection.npy", "job.json"):
        (root / filename).unlink()
    xy, visible, camera, errors = [], [], [], []
    optical_max = 0.0
    for j, pose in enumerate(poses):
        uv, z = _project(xyz, K, pose)
        clip = xyz @ clip_matrices[j, :, :3].T + clip_matrices[j, :, 3]
        check = (clip[..., :2] / clip[..., 3:] * [1, -1] + 1) * resolution / 2
        errors.append(np.linalg.norm(uv - check, axis=-1))
        camera.append(flow @ pose[:3, :3])
        projected, _ = _project(xyz[:-1] + flow, K, pose)
        optical_max = max(
            optical_max,
            float(np.linalg.norm((projected - uv[:-1]) - np.diff(check, axis=0), axis=-1).max()),
        )
        xy.append(uv)
        mask = []
        for t, frame in enumerate(v):
            folder = root / f"{t:04d}" / f"{j:02d}"
            with Image.open(folder / "rgb.png") as image:
                if image.size != (resolution, resolution):
                    raise ValueError("wrong image dimensions")
                rgb = image.convert("RGB")
            rgb.info.clear()
            rgb.save(folder / "rgb.png")
            mask.append(
                _pixel_pass(
                    folder,
                    frame,
                    v[t + 1] if t + 1 < a.T else None,
                    f,
                    part,
                    bone,
                    K,
                    pose,
                    uv[t],
                    z[t],
                    resolution,
                )
            )
        visible.append(mask)
    p95 = float(np.percentile(errors, 95))
    if (
        not np.isfinite([p95, residual, optical_max]).all()
        or p95 > 1
        or optical_max > 1
        or residual > 1e-6
    ):
        raise ValueError("projection or flow conservation check failed")
    xy = np.stack(xy)
    np.savez(
        root / "point_tracks_3d.npz",
        world=xyz,
        xy=xy,
        visible=visible,
        triangle=idx,
        barycentric=weights,
        part_id=part[idx],
        bone_id=bone[idx],
        timestamps=a.timestamps,
        K=K,
        T_world_camera=poses,
    )
    np.savez(
        root / "scene_flow_3d.npz", world=flow, camera=camera, optical_flow=np.diff(xy, axis=1)
    )
    metadata = {
        "kind": a.kind,
        "rights": a.rights.to_dict(),
        "timestamps": a.timestamps.tolist(),
        "fps": a.fps,
        "duration_s": a.duration_s,
        "has_skeleton": a.has_skeleton,
        "bone_count": a.bone_count,
        "topology_constant": a.topology_constant,
        "source_to_world": a.transform.tolist(),
        "smoothed_frames": list(a.smoothed_frames),
        "rolled_back": a.rolled_back,
        "surface": "one-sigma icosahedra" if a.kind == "4dgs" else "evaluated triangles",
        "backend": backend,
        "samples": samples,
        "resolution": resolution,
        "views": views,
        "points": points,
        "seed": seed,
        "K": K.tolist(),
        "T_world_camera": poses.tolist(),
        "coordinates": "metres, Z up, OpenCV cameras, pixel centres i+0.5",
        "layout": "frame/view. Track arrays T,N. View-dependent arrays V,T,N. Forward flow has T-1 samples.",
        "masks": "0 background or unbound. Part is object or splat. Bone is largest summed triangle weight.",
        "pixel_flow": "Nonzero depth pixels in row-major order. No forward flow at the last sample.",
        "reprojection_p95_px": p95,
        "conservation_max_m": residual,
        "optical_flow_max_px": optical_max,
    }
    (root / "manifest.json").write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n")
    return p95, residual, optical_max


def export_dynamic_4d_bundle(
    asset: Dynamic4DAsset,
    output_dir,
    *,
    views=4,
    resolution=256,
    points=2048,
    seed=0,
    samples=4,
    backend="OPTIX",
    blender_path="blender",
) -> Dynamic4DBundle:
    """Render fixed cameras and exact tracks, visibility, masks and forward flow.

    The output directory must be new. One Blender process uses a single device.
    For Gaussians, visibility and tracks refer to triangulated one-sigma shells,
    not a threshold on accumulated volume opacity. No appearance is inferred
    from opaque RGB when computing geometry.
    """
    from meshforge.sequence import RightsRecord

    if not isinstance(asset.rights, RightsRecord) or not asset.rights.export_allowed:
        raise PermissionError("explicit exportable rights required")
    if not asset.topology_constant:
        raise ValueError("cannot track changing topology")
    if (
        backend not in ("OPTIX", "CPU")
        or resolution < 8
        or any(type(i) is not int or i < 1 for i in (points, resolution, views, samples))
    ):
        raise ValueError("invalid render settings")
    root = Path(output_dir).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=root.parent, prefix=".dynamic-"))
    try:
        checks = _write_bundle(
            asset,
            stage,
            views=views,
            resolution=resolution,
            points=points,
            seed=seed,
            samples=samples,
            backend=backend,
            blender_path=blender_path,
        )
        os.rename(stage, root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return Dynamic4DBundle(
        root,
        root / "point_tracks_3d.npz",
        root / "scene_flow_3d.npz",
        root / "manifest.json",
        *checks,
    )


if __name__ == "__main__":
    import bpy

    request = Path(sys.argv[sys.argv.index("--") + 1])
    settings = json.loads(request.read_text())
    if "source" in settings:
        _read_clip(bpy, request.parent, settings)
    else:
        _render(bpy, request.parent, settings)
