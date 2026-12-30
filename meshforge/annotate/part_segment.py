"""Transfer SAM2 prompts to the mesh using calibrated, occlusion-aware face IDs.

Install transformers with Sam2Model support and optionally embreex for fast rays.
Part IDs are 1-based. Faces follow the order of the transformed triangle instances
in trimesh.load(..., force="scene", process=False).dump(). Bounds and the colored
GLB are in the source mesh frame. Conversion to Blender Z-up is for projection only.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from meshforge.contracts import AssetRecord
from meshforge.ops.base import BaseOp, register_op

SAM2 = "facebook/sam2.1-hiera-small"
# Index zero is background.
PALETTE = np.array(
    [
        [242, 244, 248],
        [29, 148, 196],
        [249, 137, 57],
        [19, 177, 126],
        [173, 104, 225],
        [228, 72, 98],
        [238, 191, 33],
        [65, 87, 215],
        [136, 187, 49],
        [229, 106, 194],
        [38, 197, 202],
        [168, 95, 63],
        [105, 112, 128],
    ],
    dtype=np.uint8,
)


def mesh_path(record: AssetRecord) -> Path:
    repaired = record.repair and record.repair.repaired_mesh_path
    return Path(repaired or record.mesh_path)


def asset_dir(record: AssetRecord, output_dir: str | Path | None) -> Path:
    key = hashlib.sha256(record.asset_id.encode()).hexdigest()
    root = output_dir or (record.render.output_dir if record.render else mesh_path(record).parent)
    path = Path(root).resolve() / "layer4" / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_instances(path: Path) -> list[trimesh.Trimesh]:
    scene = trimesh.load(path, force="scene", process=False)
    meshes = [m for m in scene.dump() if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not meshes or not all(np.isfinite(m.vertices).all() for m in meshes):
        raise ValueError("Expected a finite triangle mesh")
    return meshes


def render_images(record: AssetRecord) -> list[Image.Image]:
    if not record.render or not record.render.rgb_paths:
        raise ValueError(f"Missing RGB views for {record.asset_id}")
    images = []
    for path in record.render.rgb_paths:
        with Image.open(path) as source:
            rgba = source.convert("RGBA")
        image = Image.new("RGB", rgba.size, tuple(PALETTE[0].tolist()))
        image.paste(rgba, mask=rgba.getchannel("A"))
        images.append(image)
    return images


def _z_buffer(triangles: np.ndarray, width: int, height: int) -> np.ndarray:
    """Portable fallback for Embree. Input is in homogeneous pixel coordinates."""
    # For pixel p=(u,v,1), p @ inverse(triangle) is barycentric weight / depth.
    # Testing the sign before division also clips intersections behind the camera.
    depth = triangles[:, :, 2]
    valid = (depth.max(axis=1) > 0) & (np.linalg.det(triangles) != 0)
    ids = np.flatnonzero(valid)
    triangles = triangles[valid]
    depth = depth[valid]
    xy = triangles[:, :, :2] / np.where(depth > 0, depth, 1)[:, :, None]
    lo = np.clip(np.floor(xy.min(axis=1)), 0, [width, height]).astype(int)
    hi = np.clip(np.ceil(xy.max(axis=1)), 0, [width, height]).astype(int)
    crossing = depth.min(axis=1) <= 0
    lo[crossing], hi[crossing] = 0, [width, height]
    spans = hi - lo
    ends = np.cumsum(spans[:, 0] * spans[:, 1])
    inverse = np.linalg.inv(triangles)
    best = np.zeros(width * height)
    out = np.full(width * height, -1, dtype=np.int32)
    total = ends[-1] if len(ends) else 0
    for start in range(0, total, 250_000):
        positions = np.arange(start, min(start + 250_000, total))
        face = np.searchsorted(ends, positions, side="right")
        local = ends[face] - positions - 1
        v, u = np.divmod(local, spans[face, 0])
        u += lo[face, 0]
        v += lo[face, 1]
        p = np.column_stack((u + 0.5, v + 0.5, np.ones_like(u)))
        weights = np.einsum("ij,ijk->ik", p, inverse[face])
        inside = (weights >= -1e-10).all(axis=1)
        pixels = (v * width + u)[inside]
        inv_z = weights[inside].sum(axis=1)
        np.maximum.at(best, pixels, inv_z)
        keep = (inv_z > 0) & (inv_z == best[pixels])
        out[pixels[keep]] = ids[face[inside][keep]]
    return out.reshape(height, width)


def rasterize_faces(
    mesh: trimesh.Trimesh,
    camera: dict,
    size: tuple[int, int],
) -> np.ndarray:
    """Nearest triangle at each pixel center, or -1. OpenCV axes, (width, height)."""
    width, height = size
    k = np.asarray(camera["K"], dtype=float)
    if "world_to_camera" in camera:
        matrix = np.asarray(camera["world_to_camera"], dtype=float)
        r, t = matrix[:3, :3], matrix[:3, 3]
    else:
        r, t = np.asarray(camera["R"], dtype=float), np.asarray(camera["T"], dtype=float)
    if min(size) <= 0 or k.shape != (3, 3) or r.shape != (3, 3) or t.size != 3:
        raise ValueError("Invalid camera calibration or image size")
    t = t.reshape(3)
    if not np.isfinite([k, r]).all() or not np.isfinite(t).all():
        raise ValueError("Nonfinite camera calibration")
    if trimesh.ray.has_embree:
        inv = np.linalg.inv(r).T
        origin = -t @ inv
        rays = np.linalg.inv(k).T @ inv
        out = np.empty(width * height, dtype=np.int32)
        for start in range(0, out.size, 262144):
            chunk = out[start : start + 262144]
            y, x = divmod(np.arange(start, start + len(chunk)), width)
            directions = np.column_stack((x + 0.5, y + 0.5, np.ones_like(x))) @ rays
            chunk[:] = mesh.ray.intersects_first(
                np.broadcast_to(origin, directions.shape), directions
            )
        return out.reshape(height, width)
    pixels = (mesh.vertices @ r.T + t) @ k.T
    return _z_buffer(pixels[mesh.faces], width, height)


def _project_views(record: AssetRecord, mesh: trimesh.Trimesh, images: list[Image.Image]):
    if not record.render.cameras_json_path:
        raise ValueError("SAM2 back-projection requires cameras_json_path")
    calibration = json.loads(Path(record.render.cameras_json_path).read_text(encoding="utf-8"))
    views = calibration["views"]
    if len(views) != len(images):
        raise ValueError("Expected one camera per RGB view")
    gltf = mesh_path(record).suffix.lower() in {".glb", ".gltf"}
    if gltf and "Blender world" in calibration.get("coordinate_system", ""):
        mesh = mesh.copy()
        mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    result = []
    silhouette_iou = []
    for view, image, path in zip(views, images, record.render.rgb_paths, strict=True):
        if "rgb" in view and Path(view["rgb"]).name != Path(path).name:
            raise ValueError("Camera and RGB order disagree")
        if tuple(calibration.get("resolution", image.size)) != image.size:
            raise ValueError("Camera calibration does not match render resolution")
        face_map = rasterize_faces(mesh, view, image.size)
        iou = None
        with Image.open(path) as source:
            if "A" in source.getbands():
                visible = np.asarray(source.getchannel("A")) > 127
                if not visible.all():
                    hit = face_map >= 0
                    iou = float((visible & hit).sum() / max(1, (visible | hit).sum()))
                    if iou < 0.5:
                        raise ValueError(f"Mesh/render silhouette mismatch (IoU {iou:.3f})")
                    face_map[~visible] = -1
        if not (face_map >= 0).any():
            raise ValueError("No projected faces in a calibrated view")
        result.append(face_map)
        silhouette_iou.append(iou)
    return result, silhouette_iou


def _grid(foreground: np.ndarray, count: int) -> np.ndarray:
    """Stratify positives across occupied cells, even on slender objects."""
    y, x = np.nonzero(foreground)
    points = np.column_stack((x, y))
    lo, extent = points.min(axis=0), np.ptp(points, axis=0) + 1
    bin_xy = (points - lo) * count // extent
    cells = bin_xy[:, 1] * count + bin_xy[:, 0]
    target = lo + (bin_xy + 0.5) * extent / count
    dist = ((points - target) ** 2).sum(axis=1)
    order = np.lexsort((dist, cells))
    selected = order[np.r_[True, np.diff(cells[order]) != 0]]
    return points[selected] + 0.5


def _filter_masks(logits, scores, foreground: np.ndarray, min_iou: float) -> np.ndarray:
    """Stability, foreground and overlap filtering, followed by mask IoU NMS."""
    import torch
    import torch.nn.functional as F

    logits = logits.flatten(0, 1)
    scores = scores.flatten().float()
    keep = scores.argsort(descending=True)[:256]
    logits, scores = logits[keep], scores[keep]
    stable = (logits > 0.7).sum((1, 2)) / (logits > -0.7).sum((1, 2)).clamp_min(1)
    fg = torch.as_tensor(foreground, device=logits.device)
    small = F.interpolate(fg[None, None].float(), logits.shape[-2:], mode="nearest")[0, 0].bool()
    raw = logits > 0
    positive = raw & small
    area = positive.sum((1, 2))
    valid = (
        (scores >= min_iou)
        & (stable > 0.78)
        & (area >= small.sum() * 0.012)
        & (area <= small.sum() * 0.94)
        & (area > 0.75 * raw.sum((1, 2)))
    )
    candidates = logits[valid]
    labels = np.zeros(foreground.shape, dtype=np.int32)
    if not len(candidates):
        return labels
    binary = positive[valid].flatten(1).float()
    intersections = binary @ binary.T
    sizes = area[valid]
    iou = (intersections / (sizes[:, None] + sizes - intersections)).cpu().numpy()
    selected = []
    for i in range(len(iou)):
        if not selected or iou[i, selected].max() < 0.72:
            selected.append(i)
            if len(selected) == 24:
                break
    # Give small, nested parts precedence over masks of whole assemblies.
    ordered = candidates[selected][sizes[selected].argsort(descending=True)]
    masks = (
        F.interpolate(
            ordered[:, None].float(), foreground.shape, mode="bilinear", align_corners=False
        )[:, 0]
        > 0
    )
    for part_id, mask in enumerate(masks.cpu().numpy(), 1):
        labels[mask & foreground] = part_id
    return labels


def _face_votes(face_map: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Majority mask per face. -1 is invisible and 0 is visible residual surface."""
    seen = face_map >= 0
    width = int(labels.max()) + 1
    pair = face_map[seen].astype(np.int64) * width + labels[seen]
    keys, support = np.unique(pair, return_counts=True)
    votes = np.full(count, -1, dtype=np.int32)
    # Stable, ascending counts put the largest mask vote last for each face.
    keys = keys[support.argsort(kind="stable")]
    votes[keys // width] = keys % width
    return votes


def _partition(
    mesh: trimesh.Trimesh,
    votes: list[np.ndarray],
    max_parts: int,
    angle: float,
) -> np.ndarray:
    """Grow coherent patches, then absorb fragments by least-cost adjacency paths."""
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    n = len(mesh.faces)
    if n < 2 or not mesh.area > 0:
        raise ValueError("Part segmentation needs at least two faces and positive area")
    a, b = mesh.face_adjacency.T
    together = np.zeros(len(a))
    boundary = np.zeros(len(a))
    for vote in votes:
        both = (vote[a] >= 0) & (vote[b] >= 0)
        together += both & (vote[a] == vote[b]) & (vote[a] > 0)
        boundary += both & (vote[a] != vote[b])
    crease = mesh.face_adjacency_angles / np.deg2rad(angle)
    # Cross-view agreement discounts isolated noisy boundaries. A repeatedly
    # observed discontinuity can cut even a smooth geometric patch.
    cost = (crease + 2.5 * boundary) / (1 + 0.32 * together)
    strong = cost < 1
    graph = csr_matrix((np.ones(strong.sum()), (a[strong], b[strong])), shape=(n, n))
    count, patch = connected_components(graph, directed=False)
    areas = mesh.area_faces
    centers = mesh.triangles_center
    if count == 1 and votes:
        # Hidden faces may connect both sides of a real boundary. In that
        # case grow two regions from the strongest visible SAM2 split along
        # the original weighted graph, including the weak boundary edges.
        def split_score(vote):
            seen = vote >= 0
            area = np.bincount(vote[seen], weights=areas[seen])
            return area.sum() - area.max(initial=0)

        split = max(votes, key=split_score)
        visible = np.flatnonzero(split >= 0)
        if len(visible) < 2 or np.ptp(split[visible]) == 0:
            raise ValueError("No distinct SAM2 regions survived back-projection")
        links = csr_matrix((cost + 0.01, (a, b)), shape=(n, n))
        _, _, source = dijkstra(
            links, directed=False, indices=visible, min_only=True, return_predecessors=True
        )
        largest = np.bincount(split[visible], weights=areas[visible]).argmax()
        return (split[source] != largest).astype(np.int32) + 1
    if count == 1:
        # A smooth single connected component (e.g. a sphere) has no crease
        # cut. Split it on its longest axis to guarantee two nonempty regions.
        axis = np.ptp(centers, axis=0).argmax()
        labels = np.ones(n, dtype=np.int32)
        labels[np.argsort(centers[:, axis], kind="stable")[n // 2 :]] = 2
        return labels

    mass = np.bincount(patch, weights=areas)
    order = np.argsort(-mass, kind="stable")
    keep = min(max_parts, max(2, int((mass >= mass.sum() * 0.032).sum())))
    seeds = order[:keep]
    # Collapse parallel boundaries to the *cheapest* edge between patches.
    different = patch[a] != patch[b]
    src, dst = np.sort(np.column_stack((patch[a], patch[b]))[different], axis=1).T
    links, reverse = np.unique(src.astype(np.int64) * count + dst, return_inverse=True)
    weights = np.full(len(links), np.inf)
    np.minimum.at(weights, reverse, cost[different] + 0.01)
    graph = csr_matrix((weights, divmod(links, count)), shape=(count, count))
    _, _, nearest = dijkstra(
        graph, directed=False, indices=seeds, min_only=True, return_predecessors=True
    )
    lookup = np.zeros(count, dtype=np.int32)
    lookup[seeds] = np.arange(1, keep + 1)
    owners = np.zeros(count, dtype=np.int32)
    assigned = nearest >= 0
    owners[assigned] = lookup[nearest[assigned]]
    if not assigned.all():
        # Detached geometry (wheels, bolts, missing adjacency) has no path to
        # a seed. Attach each island as a whole to the closest retained surface.
        _, island = connected_components(graph, directed=False)
        anchored = assigned[patch]
        distances, hits = cKDTree(centers[anchored]).query(centers[~anchored])
        islands = island[patch[~anchored]]
        order = np.argsort(distances, kind="stable")
        unique, first = np.unique(islands[order], return_index=True)
        by_island = np.zeros(count, dtype=np.int32)
        by_island[unique] = owners[patch[anchored][hits[order[first]]]]
        owners[~assigned] = by_island[island[~assigned]]
    return owners[patch]


def _consistency(parts: np.ndarray, labels: np.ndarray) -> float:
    """Visible-area weighted best IoU between SAM2 regions and reprojected parts."""
    if not labels.any() or not parts.any():
        return 0.0
    width = int(labels.max()) + 1
    hits = np.bincount(
        (parts * width + labels).ravel(), minlength=(int(parts.max()) + 1) * width
    ).reshape(-1, width)[1:]
    area = hits.sum(axis=1)
    union = area[:, None] + hits.sum(axis=0) - hits
    return float((hits / np.maximum(union, 1)).max(axis=1) @ area / area.sum())


def paint_parts(image: Image.Image, parts: np.ndarray, numbered: bool = False) -> Image.Image:
    """Shade categorical colors with the original render, and optionally label them."""
    rgb = PALETTE[parts].astype(float)
    light = np.asarray(image.convert("L"), dtype=float) / 255
    rgb[parts > 0] *= 0.68 + 0.43 * light[parts > 0, None]
    result = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    if numbered:
        draw = ImageDraw.Draw(result)
        radius = max(6, round(min(image.size) * 0.036))
        font = ImageFont.load_default(size=radius)
        occupied = np.zeros(parts.shape, dtype=bool)
        for part_id in range(1, int(parts.max()) + 1):
            region = (parts == part_id) & ~occupied
            if not region.any():
                continue
            y, x = np.unravel_index(np.argmax(distance_transform_edt(region)), region.shape)
            x = int(np.clip(x, radius, image.width - radius))
            y = int(np.clip(y, radius, image.height - radius))
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill="#121a2f",
                outline="white",
                width=2,
            )
            draw.text((x, y), f"#{part_id}", font=font, anchor="mm", fill="white")
            occupied[
                max(0, y - 2 * radius) : y + 2 * radius, max(0, x - 2 * radius) : x + 2 * radius
            ] = True
    return result


def contact_sheet(tiles: list[Image.Image]) -> Image.Image:
    width, height = tiles[0].size
    cols = min(3, len(tiles))
    sheet = Image.new("RGB", (cols * width, ((len(tiles) + cols - 1) // cols) * height), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i % cols * width, i // cols * height))
    return sheet


@register_op("part_segment")
class PartSegmentOp(BaseOp):
    """Use real SAM2 on CUDA, or geometric region growing on an unconfigured CPU.

    Supply model_path for a local SAM2 directory. Set method='sam2' to require
    inference on CPU too. save_views=True retains 2D and reprojected label maps.
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.method = config.get("method", "auto")
        self.max_parts = int(config.get("max_parts", 8))
        self.angle = float(config.get("angle_deg", 48))
        self.grid = int(config.get("grid_size", 10))
        self.min_iou = float(config.get("min_iou", 0.68))
        if self.method not in {"sam2", "auto", "geometry"} or not 2 <= self.max_parts <= 12:
            raise ValueError("Expected method auto, geometry or sam2 and max_parts in [2,12]")
        if not 0 < self.angle <= 180 or not 2 <= self.grid <= 32 or not 0 <= self.min_iou <= 1:
            raise ValueError("Invalid angle, grid size or SAM2 score threshold")

    @cached_property
    def device(self):
        if self.config.get("device"):
            return str(self.config["device"])
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @cached_property
    def _sam(self):
        from transformers import Sam2Model, Sam2Processor

        path = self.config.get("model_path", SAM2)
        model = Sam2Model.from_pretrained(path).eval().to(self.device)
        return model, Sam2Processor.from_pretrained(path)

    def _segment(self, images, maps):
        import torch

        model, processor = self._sam
        labels = []
        with torch.inference_mode():
            for image, face_map in zip(images, maps, strict=True):
                foreground = face_map >= 0
                points = _grid(foreground, self.grid)
                inputs = processor(
                    images=image,
                    input_points=points[None, :, None].tolist(),
                    input_labels=[[[1]] * len(points)],
                    return_tensors="pt",
                ).to(self.device)
                output = model(**inputs)
                labels.append(
                    _filter_masks(
                        output.pred_masks[0], output.iou_scores[0], foreground, self.min_iou
                    )
                )
        if not any(mask.any() for mask in labels):
            raise ValueError("SAM2 produced no usable part masks across calibrated views")
        return labels

    def process(self, record: AssetRecord) -> AssetRecord:
        started = time.perf_counter()
        method = self.method
        if method == "auto":
            method = "sam2" if self.device != "cpu" or self.config.get("model_path") else "geometry"
        if method == "geometry" and self.device != "cpu":
            raise ValueError("Geometry fallback is CPU only")
        instances = load_instances(mesh_path(record))
        # Keep seam welding and image atlas packing out of the saved face order.
        mesh = trimesh.util.concatenate(
            [trimesh.Trimesh(m.vertices, m.faces, process=False) for m in instances]
        )
        if record.render and record.render.cameras_json_path and record.render.rgb_paths:
            images = render_images(record)
            maps, silhouette_iou = _project_views(record, mesh, images)
        elif method == "sam2":
            raise ValueError("SAM2 requires calibrated RGB views")
        else:
            images = [Image.new("RGB", (256, 256), "white")]
            rotation = trimesh.transformations.euler_matrix(0.55, 0.68, 0.0)[:3, :3]
            camera = {
                "K": [[320, 0, 128], [0, 320, 128], [0, 0, 1]],
                "R": rotation,
                "T": [0, 0, mesh.scale * 2] - rotation @ mesh.bounds.mean(axis=0),
            }
            maps = [rasterize_faces(mesh, camera, images[0].size)]
            silhouette_iou = []
        masks = self._segment(images, maps) if method == "sam2" else []
        votes = [_face_votes(m, s, len(mesh.faces)) for m, s in zip(maps, masks)]
        ids = _partition(mesh, votes, self.max_parts, self.angle)
        directory = asset_dir(record, self.config.get("output_dir"))
        np.save(directory / "part_ids.npy", ids, allow_pickle=False)
        colored = trimesh.Trimesh(
            mesh.triangles.reshape(-1, 3),
            np.arange(ids.size * 3).reshape(-1, 3),
            vertex_colors=np.repeat(PALETTE[ids], 3, axis=0),
            process=False,
        )
        colored.export(directory / "parts.glb")
        bounds = []
        for index in range(1, int(ids.max()) + 1):
            points = mesh.vertices[mesh.faces[ids == index].ravel()]
            bounds.append([points.min(axis=0).tolist(), points.max(axis=0).tolist()])
        tiles, scores, projections = [], [], []
        for i, (image, face_map) in enumerate(zip(images, maps, strict=True)):
            parts = np.where(face_map >= 0, ids[face_map], 0)
            tiles.append(paint_parts(image, parts, numbered=True))
            if silhouette_iou:
                projections.append(parts.astype(np.uint8))
            if masks:
                scores.append(_consistency(parts, masks[i]))
                if self.config.get("save_views"):
                    np.savez_compressed(
                        directory / f"view_{i:02d}.npz", masks=masks[i], parts=parts
                    )
        contact_sheet(tiles).save(directory / "parts.png")
        if projections:
            np.savez_compressed(directory / "part_views.npz", parts=np.stack(projections))
        record.extra["part_segmentation"] = {
            "method": method,
            "num_parts": len(bounds),
            "face_part_ids_path": str(directory / "part_ids.npy"),
            "part_bboxes": bounds,
            "part_face_ratios": (np.bincount(ids)[1:] / len(ids)).tolist(),
            "part_colored_glb": str(directory / "parts.glb"),
            "part_preview_png": str(directory / "parts.png"),
            "part_views_path": str(directory / "part_views.npz") if projections else None,
            "multiview_consistency": float(np.mean(scores)) if scores else None,
            "silhouette_iou": silhouette_iou,
            "elapsed_s": time.perf_counter() - started,
        }
        record.part_segmentation = record.extra["part_segmentation"]
        return record
