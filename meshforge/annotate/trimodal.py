"""Uni3D-B + EVA02-E-14-plus shared embeddings, with separate SigLIP/DINO signals.

The point encoder follows BAAI's Uni3D inference architecture and weights
(https://github.com/baaivision/Uni3D). Farthest-point sampling and k-NN use
stock PyTorch, without pointnet2_ops or a custom CUDA build. Install timm and
open-clip-torch alongside the annotation dependencies.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh

from meshforge.annotate.part_segment import asset_dir, mesh_path, render_images
from meshforge.contracts import AssetRecord
from meshforge.ops.align_dedup import AlignDedupOp, _unit_rows, _view_metrics
from meshforge.ops.base import BaseOp, register_op

UNI3D_REPO = "BAAI/Uni3D"
UNI3D_WEIGHTS = "modelzoo/uni3d-b/model.pt"
EVA_MODEL = "EVA02-E-14-plus"
EVA_REPO = "timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k"


def _sample_rgb(mesh, faces, barycentric):
    visual = mesh.visual
    corners = mesh.faces[faces]

    def interpolate(values):
        return np.einsum("ij,ijk->ik", barycentric, values[corners])

    if visual.kind == "vertex":
        return interpolate(visual.vertex_colors)[:, :3] / 255
    if visual.kind == "face":
        return visual.face_colors[faces, :3] / 255
    rgb = np.full((len(faces), 3), 0.4)
    if visual.kind == "texture":
        material = visual.material
        if visual.uv is not None:
            color = material.to_color(interpolate(visual.uv))
            if color is not None:
                rgb[:] = np.asarray(color)[..., :3] / 255
                return rgb
        rgb[:] = np.asarray(material.main_color)[:3] / 255
    return rgb


def sample_colored_points(path: str | Path, count: int = 10_000, seed: int = 0) -> np.ndarray:
    """Area-weighted, reproducible surface samples. Center/unit radius XYZ and [0,1] RGB."""
    # Scene.dump() deep-copies a whole texture atlas for every instance. Keep
    # one material per geometry and transform positions only. World-space area
    # handles non-uniform scales as well as rigid scene graph transforms.
    scene = trimesh.load(Path(path), force="scene", process=False)
    instances = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        vertices = np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3]
        if not np.isfinite(vertices).all():
            raise ValueError("Expected a finite triangle mesh")
        a, b, c = vertices[mesh.faces].transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
        instances.append((name, transform, areas))
    areas = np.array([area.sum() for _, _, area in instances])
    if count < 2 or not np.isfinite(areas.sum()) or areas.sum() <= 0:
        raise ValueError("Sampling needs positive surface area and at least two points")
    rng = np.random.default_rng(seed)
    samples = {}
    for instance, n in zip(instances, rng.multinomial(count, areas / areas.sum()), strict=True):
        if n == 0:
            continue
        name, transform, face_areas = instance
        mesh = scene.geometry[name]
        cumulative = face_areas.cumsum()
        faces = np.searchsorted(cumulative, rng.random(n) * cumulative[-1], side="right")
        barycentric = rng.dirichlet(np.ones(3), size=n)
        xyz = np.einsum("ij,ijk->ik", barycentric, mesh.vertices[mesh.faces[faces]])
        xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
        samples.setdefault(name, []).append((xyz, faces, barycentric))
    clouds = []
    for name, group in samples.items():
        xyz, faces, barycentric = map(np.concatenate, zip(*group, strict=True))
        rgb = _sample_rgb(scene.geometry[name], faces, barycentric)
        clouds.append(np.column_stack((xyz, rgb)))
    data = np.concatenate(clouds)
    data[:, :3] -= data[:, :3].mean(axis=0)
    radius = np.linalg.norm(data[:, :3], axis=1).max()
    if not np.isfinite(data).all() or radius <= 0:
        raise ValueError("Degenerate point cloud")
    data[:, :3] /= radius
    rng.shuffle(data)
    return data.astype(np.float32)


def _groups(points):
    """Deterministic FPS centers and local point tokens for Uni3D-B."""
    import torch

    xyz = points[:, :3].contiguous()
    idx = torch.zeros(1, dtype=torch.long, device=xyz.device)
    nearest = torch.full((len(points),), torch.inf, device=xyz.device)
    selected = []
    for _ in range(512):
        center = xyz.index_select(0, idx)
        selected.append(center)
        nearest = torch.minimum(nearest, (xyz - center).square().sum(dim=-1))
        idx = nearest.argmax().reshape(1)
    centers = torch.cat(selected)
    neighbors = torch.cdist(centers, xyz).topk(64, largest=False, sorted=False).indices
    local = points[neighbors]
    local[..., :3] -= centers[:, None]
    return centers, local.transpose(1, 2)


def _load_uni3d(path, device):
    import timm
    import torch
    from torch import nn

    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(UNI3D_REPO, UNI3D_WEIGHTS)
    if Path(path).is_dir():
        path = Path(path) / UNI3D_WEIGHTS

    class PointEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = timm.create_model("eva02_base_patch14_448", pretrained=False)
            self.cls_token = nn.Parameter(torch.empty(1, 1, 768))
            self.cls_pos = nn.Parameter(torch.empty(1, 1, 768))
            self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 768))
            self.encoder = nn.ModuleDict(
                {
                    name: nn.Sequential(
                        nn.Conv1d(in_dim, hidden, 1),
                        nn.BatchNorm1d(hidden),
                        nn.ReLU(),
                        nn.Conv1d(hidden, out_dim, 1),
                    )
                    for name, in_dim, hidden, out_dim in (
                        ("first_conv", 6, 128, 256),
                        ("second_conv", 512, 512, 512),
                    )
                }
            )
            self.encoder2trans = nn.Linear(512, 768)
            self.trans2embed = nn.Linear(768, 1024)

        def forward(self, points):
            centers, local = _groups(points)
            features = self.encoder["first_conv"](local)
            pooled = features.amax(dim=2, keepdim=True).expand_as(features)
            patch = self.encoder["second_conv"](torch.cat((pooled, features), dim=1))
            tokens = self.encoder2trans(patch.amax(2)) + self.pos_embed(centers)
            sequence = torch.cat((self.cls_token + self.cls_pos, tokens[None]), dim=1)
            for block in self.visual.blocks:
                sequence = block(sequence)
            cls = self.visual.fc_norm(self.visual.norm(sequence[:, 0]))
            return self.trans2embed(cls)

    state = torch.load(path, map_location="cpu", weights_only=True)["module"]
    model = PointEncoder()
    model.load_state_dict(
        {
            k.removeprefix("point_encoder."): v
            for k, v in state.items()
            if k.startswith("point_encoder.")
        },
        strict=True,
    )
    return model.eval().to(device)


def alignment_scores(point: np.ndarray, image: np.ndarray, text: np.ndarray) -> dict:
    """Raw shared-space cosines. Nonpositive evidence zeros the harmonic score."""
    shape, view, caption = _unit_rows(np.stack([point, image, text]))
    scores = np.clip([shape @ caption, shape @ view, view @ caption], -1.0, 1.0).astype(float)
    return {
        "score_3d_text": float(scores[0]),
        "score_3d_image": float(scores[1]),
        "score_image_text": float(scores[2]),
        "trimodal_harmonic": float(3.0 / np.sum(1.0 / scores)) if min(scores) > 0 else 0.0,
    }


@register_op("trimodal")
class TriModalOp(BaseOp):
    """Write unit vectors and scores without replacing legacy AlignmentMetrics.

    Local overrides are uni3d_model_path (repo root or checkpoint), eva_model_path
    (repo root or safetensors), siglip_model_path and dinov2_model_path.
    """

    def __init__(self, **config):
        super().__init__(**config)
        self.device = config.get("device", "cuda")
        self.aux = AlignDedupOp(
            device=self.device,
            clip_model_path=config.get("siglip_model_path"),
            dinov2_model_path=config.get("dinov2_model_path"),
        )

    @cached_property
    def _point(self):
        return _load_uni3d(self.config.get("uni3d_model_path"), self.device)

    @cached_property
    def _eva(self):
        import open_clip

        path = self.config.get("eva_model_path")
        if not path:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(EVA_REPO, "open_clip_model.safetensors")
        if Path(path).is_dir():
            path = Path(path) / "open_clip_model.safetensors"
        precision = "pure_fp16" if str(self.device).startswith("cuda") else "fp32"
        model, _, preprocess = open_clip.create_model_and_transforms(
            EVA_MODEL,
            pretrained=str(path),
            precision=precision,
            device=self.device,
        )
        return model.eval(), preprocess, open_clip.get_tokenizer(EVA_MODEL)

    def embeddings(self, points, images, caption):
        import torch

        model, preprocess, tokenize = self._eva
        with torch.inference_mode():
            xyzrgb = torch.from_numpy(points).to(self.device)
            shape = self._point(xyzrgb)
            batch = torch.stack([preprocess(v) for v in images])
            views = model.encode_image(batch.to(self.device, dtype=next(model.parameters()).dtype))
            text = model.encode_text(tokenize([caption]).to(self.device))
        views = _unit_rows(views.float().cpu().numpy())
        return _unit_rows(
            np.stack([shape[0].float().cpu().numpy(), views.mean(0), text[0].float().cpu().numpy()])
        )

    def process(self, record: AssetRecord) -> AssetRecord:
        caption = record.extra.get("hierarchical_annotation", {}).get("global_short_caption")
        if not caption and record.annotation:
            caption = record.annotation.short_caption or record.annotation.detailed_caption
        if not (caption or "").strip():
            raise ValueError(f"Missing caption for {record.asset_id}")
        images = render_images(record)
        points = sample_colored_points(mesh_path(record))
        shape, image, text = self.embeddings(points, images, caption.strip())
        scores = alignment_scores(shape, image, text)
        consistency, dino = _view_metrics(self.aux._dino_features(images))
        siglip = self.aux._clip_scores(images, caption.strip())
        directory = asset_dir(record, self.config.get("output_dir"))
        for name, vector in (("3d", shape), ("img", image), ("text", text), ("dino", dino)):
            path = directory / f"{name}.npy"
            np.save(path, vector, allow_pickle=False)
            scores[f"embedding_{name}_path"] = str(path)
        record.extra["trimodal_scores"] = {
            "encoder_3d": "BAAI/Uni3D-B",
            "shared_encoder": EVA_MODEL,
            **scores,
            "multiview_dino_consistency": consistency,
            "score_image_text_siglip": float(np.mean(siglip)),
            "min_image_text_siglip": float(np.min(siglip)),
        }
        record.trimodal_scores = record.extra["trimodal_scores"]
        return record


def cluster_near_duplicates(
    dino: np.ndarray,
    shapes: np.ndarray,
    threshold: float = 0.96,
    *,
    shape_weight: float = 0.5,
    block_size: int = 1024,
    device: str = "cpu",
) -> np.ndarray:
    """Return smallest row indices in the transitive cosine threshold graph.

    Inputs may span libraries but must have corresponding rows, and all rows
    must use the same two encoders. Pass device='cuda' for batched torch GEMM.
    The fused cosine is the weighted mean of two separately normalized cosines.
    """
    if not (0 < threshold <= 1 and 0 <= shape_weight <= 1 and block_size > 0):
        raise ValueError("Invalid threshold, modality weight or block size")
    if len(dino) != len(shapes):
        raise ValueError("Expected paired embeddings")
    n = len(shapes)
    if not n:
        return np.empty(0, dtype=np.int64)
    vectors = np.concatenate(
        (
            _unit_rows(dino) * np.float32(np.sqrt(1 - shape_weight)),
            _unit_rows(shapes) * np.float32(np.sqrt(shape_weight)),
        ),
        axis=1,
    )
    if device != "cpu":
        import torch

        vectors = torch.as_tensor(vectors, device=device)
    parents = list(range(n))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = vectors[start:end] @ vectors[:end].T
        matches = block >= threshold - 4 * np.finfo(np.float32).eps
        if device == "cpu":
            links = np.tril(matches, k=start - 1)
            rows, cols = np.nonzero(links)
        else:
            links = torch.tril(matches, diagonal=start - 1)
            rows, cols = torch.nonzero(links, as_tuple=False).cpu().numpy().T
        rows += start
        if len(rows) > 4 * end:
            # Avoid a Python union per edge in dense duplicate families.
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components

            graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(end, end))
            count, labels = connected_components(graph, directed=False)
            first = np.full(count, end)
            np.minimum.at(first, labels, np.arange(end))
            cols = first[labels]
            rows = np.flatnonzero(cols != np.arange(end))
            cols = cols[rows]
        for a, b in zip(rows.tolist(), cols.tolist(), strict=True):
            left, right = root(a), root(b)
            parents[max(left, right)] = min(left, right)
    return np.array([root(i) for i in range(n)])
