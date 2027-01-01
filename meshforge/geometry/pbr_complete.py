"""Geometry-conditioned, six-view PBR completion for static, Y-up meshes.

Call complete_pbr(src, dst, painter) with a joint predictor such as HunyuanPaint.
It receives six View objects and returns one MaterialView per camera. World
coordinates and orthographic depth retain input units (metres for glTF).
Images use a top-left origin, UVs a bottom-left origin.

For example, given a resident SDXL-Turbo img2img pipeline and local checkpoints:

    model = HunyuanPaint(paint_weights, dino_weights)

    def paint(views):
        ref = reference_from_clay(views[0], "wooden chair", studio, seed=13)
        return model(views, reference=ref, seed=13)

    metrics = complete_pbr("chair.glb", "painted.glb", paint)

This replaces the entire material. It cannot restore an unknown historical
appearance or repair topology. Inspect direct coverage separately from inpainting.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from meshforge.geometry.watertight_bake import _atlas_uv


@dataclass(frozen=True)
class View:
    """First hits. Basis rows point right, up and towards the camera."""

    name: str
    basis: np.ndarray
    center: np.ndarray
    radius: float
    depth: np.ndarray
    normal: np.ndarray
    face: np.ndarray

    @property
    def mask(self) -> np.ndarray:
        return self.face >= 0

    @property
    def position(self) -> np.ndarray:
        """Unproject metric depth into world coordinates."""
        size = len(self.depth)
        y, x = np.indices(self.depth.shape)
        step = _span(self.radius) / size
        local = np.stack(
            (
                (x + 0.5 - size / 2) * step,
                (size / 2 - y - 0.5) * step,
                2 * self.radius - self.depth,
            ),
            axis=-1,
        )
        points = local @ self.basis + self.center
        points[~self.mask] = 0
        return points


@dataclass(frozen=True)
class MaterialView:
    """De-lit sRGB albedo (H,W,3) and linear roughness/metallic (H,W), all in [0,1]."""

    albedo: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray

    def linear(self, size: int) -> np.ndarray:
        rgb = np.asarray(self.albedo, np.float32)
        if rgb.shape != (size, size, 3) or any(
            np.shape(channel) != (size, size) for channel in (self.roughness, self.metallic)
        ):
            raise ValueError("Expected one aligned RGB and two scalar maps per view")
        values = np.dstack((rgb, self.roughness, self.metallic)).astype(np.float32)
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Material predictions must be finite and in [0,1]")
        values[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return values


def _surface(path: Path) -> trimesh.Trimesh:
    # Preserve instances and mirrored transforms. Do not condition on old UV,
    # vertex color, material or potentially missing texture files.
    scene = trimesh.load(path, force="scene", process=False, skip_materials=True)
    parts = [
        trimesh.Trimesh(m.vertices, m.faces, process=False)
        for m in scene.dump()
        if isinstance(m, trimesh.Trimesh) and len(m.faces)
    ]
    if not parts or not all(np.isfinite(m.vertices).all() for m in parts):
        raise ValueError("Expected a finite triangle surface")
    mesh = trimesh.util.concatenate(parts)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces) or not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("No positive-area triangles")
    return mesh


def _unwrap(mesh, size):
    # Translation and units should not affect the precision of chart generation.
    xyz = (mesh.vertices - mesh.bounds.mean(axis=0)) / mesh.extents.max()
    try:
        uv = _atlas_uv(np.asarray(xyz, np.float32), mesh.faces, size, 2)
        return uv.reshape(-1, 3, 2), "xatlas"
    except ImportError:
        # Small meshes can use disjoint, padded charts without xatlas.
        side = int(np.ceil(np.sqrt(len(mesh.faces))))
        if side * 6 > size:
            raise ImportError("Install xatlas or increase texture_size for this mesh") from None
        i = np.arange(len(mesh.faces))
        offsets = np.column_stack((i % side, i // side))
        corners = np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85]])
        return (offsets[:, None] + corners) / side, "triangle_grid"


def _prepare_atlas(mesh, size):
    """Validate the actual bake grid before spending time on synthesis."""
    uv, method = _unwrap(mesh, size)
    try:
        samples = _texels(uv, size)
    except ValueError:
        if method != "xatlas":
            raise
        # Coincident shells can make xatlas join unrelated faces. Translate
        # triangles into separate cells ONLY for chart construction. Their
        # areas, shape, corner order and the actual surface stay unchanged.
        count = len(mesh.faces)
        side = int(np.ceil(np.cbrt(count)))
        cells = np.column_stack(np.unravel_index(np.arange(count), (side,) * 3))
        local = (mesh.triangles - mesh.triangles[:, :1]) / mesh.extents.max()
        charts = np.asarray(local + 3 * cells[:, None], dtype=np.float32)
        uv = _atlas_uv(charts, np.arange(3 * count), size, 2).reshape(-1, 3, 2)
        method = "xatlas_isolated"
        samples = _texels(uv, size)
    return uv, method, samples


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _fragments(xy, size):
    """Yield pixel indices, faces and barycentrics in bounded batches."""
    low = np.floor(xy.min(axis=1)).astype(np.int64).clip(0, size)
    high = np.ceil(xy.max(axis=1)).astype(np.int64).clip(0, size)
    extent = high - low
    counts = extent.prod(axis=1)
    ends = counts.cumsum()
    a, b, c = xy.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = _cross(u, v)
    for start in range(0, ends[-1], 65536):
        index = np.arange(start, min(start + 65536, ends[-1]))
        face = ends.searchsorted(index, side="right")
        offset = index - ends[face] + counts[face]
        width = extent[face, 0]
        x, y = low[face, 0] + offset % width, low[face, 1] + offset // width
        p = np.column_stack((x, y)) + 0.5 - a[face]
        area = det[face]
        with np.errstate(divide="ignore", invalid="ignore"):
            s, t = _cross(p, v[face]) / area, _cross(u[face], p) / area
            weights = np.column_stack((1 - s - t, s, t))
        inside = (np.abs(area) > 1e-12) & (weights >= -1e-9).all(axis=1)
        yield (y * size + x)[inside], face[inside], weights[inside]


def _span(radius):
    return 2 * radius * 1.2 / 1.15


def _project(points, basis, center, radius, size):
    local = (points - center) @ basis.T
    xy = local[:, :2] * [1, -1] * (size / _span(radius)) + size / 2
    return xy, 2 * radius - local[:, 2]


def render_views(mesh: trimesh.Trimesh, size: int = 512) -> list[View]:
    """Render six calibrated depth, normal, silhouette and face-ID buffers on CPU."""
    if not 16 <= size <= 2048:
        raise ValueError("view_size must be in [16,2048]")
    if not len(mesh.faces):
        raise ValueError("Expected a triangle surface")
    center = mesh.bounds.mean(axis=0)
    radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid mesh radius")
    x, y, z = np.eye(3)
    cameras = [
        ("front", z, y),
        ("right", x, y),
        ("back", -z, y),
        ("left", -x, y),
        ("top", y, -z),
        ("bottom", -y, z),
    ]
    views = []
    for name, direction, up in cameras:
        basis = np.stack((np.cross(up, direction), up, direction))
        xy, depths = _project(mesh.vertices, basis, center, radius, size)
        depth = np.full(size * size, np.inf)
        faces = np.full(size * size, -1, dtype=np.int32)
        normal = np.zeros((size * size, 3), np.float32)
        for index, face, bary in _fragments(xy[mesh.faces], size):
            corners = mesh.faces[face]
            distance = np.einsum("ij,ij->i", bary, depths[corners])
            np.minimum.at(depth, index, distance)
            first = depth[index] == distance
            hit = index[first]
            faces[hit] = face[first]
            normals = np.einsum("ij,ijk->ik", bary[first], mesh.vertex_normals[corners[first]])
            length = np.linalg.norm(normals, axis=1, keepdims=True)
            normal[hit] = np.where(
                length > 1e-8, normals / np.maximum(length, 1e-8), mesh.face_normals[face[first]]
            )
        depth[faces < 0] = 0
        views.append(
            View(
                name,
                basis,
                center,
                radius,
                depth.reshape(size, size),
                normal.reshape(size, size, 3),
                faces.reshape(size, size),
            )
        )
    return views


def _rgb8(values):
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def reference_from_clay(view: View, category: str, pipeline, seed: int = 0) -> Image.Image:
    """Generate an optional style reference with an SDXL-Turbo img2img pipeline.

    Only the reference sees this clay shading. No shaded pixels go into the bake.
    """
    import torch

    if not view.mask.any() or not category.strip():
        raise ValueError("Expected a nonempty view and object category")
    size = len(view.depth)
    shade = np.clip(view.normal @ np.array([0.35, 0.65, 0.68]), 0, 1)
    clay = np.where(view.mask, 0.38 + 0.42 * shade, 1)
    image = Image.fromarray(_rgb8(clay)).convert("RGB")
    result = (
        pipeline(
            prompt=f"Studio product photo of a single {category}, detailed realistic materials, "
            "front view, full object centered on pure white, soft diffuse lighting",
            image=image,
            strength=0.75,
            guidance_scale=0.0,
            num_inference_steps=4,
            generator=torch.Generator(device=pipeline.device).manual_seed(seed),
        )
        .images[0]
        .convert("RGBA")
        .resize((size, size))
    )
    result.putalpha(Image.fromarray(_rgb8(view.mask)))
    return result


def _controls(view):
    # Paint uses the reflected (-X, Z, -Y) vertex frame. The oriented normal
    # (cross product) changes sign under reflection, as does the position encoding.
    def encode(values):
        data = values[..., [0, 2, 1]] * [1, -1, 1] * 0.5 + 0.5
        data[~view.mask] = 1
        return Image.fromarray(_rgb8(data))

    return encode(view.normal), encode((view.position - view.center) / view.radius)


class HunyuanPaint:
    """Joint Hunyuan3D-2.1 Paint inference with a local model and DINOv2-giant.

    Use a CUDA environment with torch, diffusers, transformers, einops and
    the upstream hy3dpaint/hunyuanpaintpbr package on the Python path.
    Supply the local hunyuan3d-paintpbr-v2-1 and dinov2-giant directories.
    Bind a reference with functools.partial(model, reference=image, seed=seed).
    The learned PBR tokens replace text conditioning. Only UNet, VAE, scheduler
    and DINO weights are needed. No remote pipeline code or rasterizer is loaded.
    """

    def __init__(self, weights: str | Path, dino: str | Path, device: str = "cuda"):
        import torch
        from diffusers import AutoencoderKL, UniPCMultistepScheduler
        from hunyuanpaintpbr.pipeline import HunyuanPaintPipeline
        from hunyuanpaintpbr.unet.modules import Dino_v2, UNet2p5DConditionModel

        root = Path(weights)
        self.device = torch.device(device)
        self.pipeline = HunyuanPaintPipeline(
            vae=AutoencoderKL.from_pretrained(root / "vae", torch_dtype=torch.float16),
            unet=UNet2p5DConditionModel.from_pretrained(root / "unet", torch_dtype=torch.float16),
            scheduler=UniPCMultistepScheduler.from_pretrained(
                root / "scheduler", timestep_spacing="trailing"
            ),
            tokenizer=None,
            text_encoder=None,
            feature_extractor=None,
        ).to(self.device)
        self.pipeline.eval()
        self.pipeline.set_progress_bar_config(disable=True)
        self.dino = Dino_v2(str(dino)).eval().to(self.device, dtype=torch.float16)

    def __call__(
        self, views: Sequence[View], *, reference: Image.Image, seed: int = 0, steps: int = 15
    ) -> list[MaterialView]:
        import torch

        size = len(views[0].depth) if views else 0
        if (
            not 256 <= size <= 512
            or size % 64
            or len(views) != 6
            or steps < 1
            or any(v.depth.shape != (size, size) for v in views)
        ):
            raise ValueError(
                "Paint requires six 256–512 px views in multiples of 64 and steps >= 1"
            )
        rgba = reference.convert("RGBA").resize((size, size))
        if not rgba.getchannel("A").getbbox():
            raise ValueError("Empty style reference")
        style = Image.new("RGB", rgba.size, "white")
        style.paste(rgba, mask=rgba.getchannel("A"))
        normals, positions = zip(*map(_controls, views), strict=True)
        # The upstream VAE also samples from the default device generator.
        with (
            torch.inference_mode(),
            torch.cuda.device(self.device),
            torch.random.fork_rng(devices=[self.device]),
        ):
            torch.cuda.manual_seed(seed)
            result = self.pipeline(
                [style],
                width=size,
                height=size,
                num_in_batch=len(views),
                images_normal=[list(normals)],
                images_position=[list(positions)],
                dino_hidden_states=self.dino(style),
                guidance_scale=3.0,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                num_inference_steps=steps,
            ).images
        colors = []
        for image, packed in zip(result[: len(views)], result[len(views) :], strict=True):
            mr = np.asarray(packed, np.float32) / 255
            colors.append(MaterialView(np.asarray(image, np.float32) / 255, mr[..., 1], mr[..., 0]))
        return colors


def _texels(uv, size):
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise ValueError("Invalid UV coordinates")
    xy = (uv * [1, -1] + [0, 1]) * size
    face_map = np.full(size * size, -1, dtype=np.int32)
    interior = np.zeros(size * size, dtype=bool)
    weights = np.zeros((size * size, 3), dtype=np.float32)
    for index, face, bary in _fragments(xy, size):
        # Shared edges are valid. Repeated triangle interiors are not.
        pixels = index[bary.min(axis=1) > 1e-7]
        if interior[pixels].any() or len(np.unique(pixels)) != len(pixels):
            raise ValueError("Overlapping UV interiors")
        interior[pixels] = True
        face_map[index] = face
        weights[index] = bary
    pixels = np.flatnonzero(face_map >= 0)
    if not len(pixels):
        raise ValueError("Atlas contains no rasterized texels")
    return pixels, face_map[pixels], weights[pixels]


def _project_visible(view, points, face, normals):
    """Require a front-facing triangle and the same z-buffer winner.

    Matching triangle IDs avoids a depth epsilon that leaks between close
    parallel shells. Even a back-facing triangle can occlude another surface.
    """
    size = len(view.depth)
    xy, _ = _project(points, view.basis, view.center, view.radius, size)
    x, y = np.floor(xy).astype(int).T
    cosine = normals @ view.basis[2]
    valid = (view.face[y, x] == face) & (cosine > 0)
    return valid, y[valid], x[valid], cosine[valid] ** 4


def _inpaint(values, seen, points, normals):
    """Interpolate across UV cuts using oriented surface samples in world space."""
    if not seen.any():
        raise ValueError("No visible surface samples. Check the mesh winding")
    if seen.all():
        return
    # Folded or opposite surfaces may be close in XYZ and far in normal space.
    scale = max(np.ptp(points, axis=0).max(), 1e-12)
    features = np.column_stack(((points - points.mean(axis=0)) / scale, normals * 0.15))
    known = np.flatnonzero(seen)
    tree = cKDTree(features[known])
    missing = np.flatnonzero(~seen)
    prior = None
    for start in range(0, len(missing), 32768):
        idx = missing[start : start + 32768]
        d, i = tree.query(features[idx], k=list(range(1, min(8, len(known)) + 1)))
        similarity = np.einsum("ij,ikj->ik", normals[idx], normals[known[i]])
        weights = similarity.clip(0, 1) ** 2 / np.maximum(d, 1e-8) ** 2
        total = weights.sum(axis=1, keepdims=True)
        weights /= np.where(total > 0, total, 1)
        values[idx] = np.einsum("ij,ijk->ik", weights, values[known[i]])
        # Never copy a spatial pattern through a thin wall when the only
        # nearby evidence faces away. Use a single material prior there.
        if (total == 0).any():
            if prior is None:
                prior = np.median(values[known], axis=0)
            values[idx[total[:, 0] == 0]] = prior


def _bake_views(
    mesh, samples, views: Sequence[View], predictions: Sequence[MaterialView], size: int
):
    """Blend linear PBR observations, inpaint holes and pad UV chart boundaries."""
    pixels, face, bary = samples
    # Evaluate relative to a corner to keep float32 barycentric rounding
    # from moving texels on a mesh far from the world origin.
    a, b, c = mesh.triangles[face].transpose(1, 0, 2)
    points = a + (b - a) * bary[:, 1:2] + (c - a) * bary[:, 2:3]
    normals = mesh.face_normals[face]
    values = np.zeros((len(face), 5), dtype=np.float32)
    total = np.zeros(len(face))
    observations = {}
    for view, maps in zip(views, predictions, strict=True):
        colors = maps.linear(len(view.depth))
        valid, y, x, weight = _project_visible(view, points, face, normals)
        values[valid] += colors[y, x] * weight[:, None]
        total[valid] += weight
        observations[view.name] = int(valid.sum())
    seen = total > 0
    values[seen] /= total[seen, None]
    _inpaint(values, seen, points, normals)
    linear = values[:, :3].clip(0, 1)
    values[:, :3] = np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    atlas = np.zeros((size, size, 5), np.uint8)
    atlas.reshape(-1, 5)[pixels] = _rgb8(values)
    outside = np.ones(size * size, dtype=bool)
    outside[pixels] = False
    nearest = distance_transform_edt(
        outside.reshape(size, size), return_distances=False, return_indices=True
    )
    atlas = atlas[tuple(nearest)]
    # glTF packs occlusion, roughness and metallic in R, G and B respectively.
    orm = np.dstack((np.full((size, size), 255, np.uint8), atlas[..., 3:]))
    stats = {
        "atlas_texels": len(pixels),
        "atlas_utilization": len(pixels) / size**2,
        "direct_coverage": float(seen.mean()),
        "inpainted_texels": int((~seen).sum()),
        "observations": observations,
    }
    return Image.fromarray(atlas[..., :3]), Image.fromarray(orm), stats


def _export(mesh, uv, albedo, orm, destination):
    # Split only UV seams and keep pre-split normals for continuous shading.
    corners, inverse = np.unique(
        np.column_stack((mesh.faces.ravel(), uv.reshape(-1, 2))), axis=0, return_inverse=True
    )
    index = corners[:, 0].astype(int)
    result = trimesh.Trimesh(
        vertices=mesh.vertices[index],
        faces=inverse.reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[index],
        process=False,
    )
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=albedo,
        metallicRoughnessTexture=orm,
        baseColorFactor=[255, 255, 255, 255],
        roughnessFactor=1.0,
        metallicFactor=1.0,
    )
    result.visual = trimesh.visual.TextureVisuals(uv=corners[:, 1:], material=material)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_bytes(result.export(file_type="glb"))
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def complete_pbr(
    source: str | Path,
    output: str | Path,
    painter: Callable[[Sequence[View]], Sequence[MaterialView]],
    *,
    view_size: int = 512,
    texture_size: int = 1024,
) -> dict:
    """Produce a packed GLB and report direct coverage, inpainting and orientation.

    If over three quarters of all silhouette pixels see a backface, reverse
    the entire winding before synthesis. Two-sided sheets have balanced votes.
    """
    path, destination = Path(source), Path(output)
    if path.resolve() == destination.resolve() or destination.suffix.lower() != ".glb":
        raise ValueError("Choose a separate .glb output")
    if not 32 <= texture_size <= 2048:
        raise ValueError("texture_size must be in [32,2048]")
    mesh = _surface(path)
    views = render_views(mesh, view_size)
    hits = sum(np.count_nonzero(view.mask) for view in views)
    if not hits:
        raise ValueError("No camera sees the mesh at this resolution")
    backfaces = sum(
        np.count_nonzero(mesh.face_normals[view.face[view.mask]] @ view.basis[2] < 0)
        for view in views
    )
    reverse = bool(backfaces > 0.75 * hits)
    if reverse:
        # Recompute normals from the reversed indices, including cached
        # shading normals on versions of trimesh that retain them on invert.
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[:, ::-1], process=False)
        views = render_views(mesh, view_size)
    uv, method, samples = _prepare_atlas(mesh, texture_size)
    albedo, orm, stats = _bake_views(mesh, samples, views, painter(views), texture_size)
    _export(mesh, uv, albedo, orm, destination)
    return {
        "output_glb": str(destination),
        "unwrap": method,
        "winding_reversed": reverse,
        "input_backface_fraction": float(backfaces / hits),
        **stats,
    }
