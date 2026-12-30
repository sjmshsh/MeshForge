"""Sharded frozen features and trainable probes for the v1 studies.

The feature stage uses the four-view orbit of MeshForge's fused renderer.
Compute features once per asset version, then distribute independent head
fits over devices. A fitted pair can score validation and later the sealed
test without reinitializing or optimizing either head.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import Example, TrainConfig
from .geometry_ablation import DenseDecoder, GeometryAblation, GeometryMetrics
from .retrieval_ablation import DualAdapter, RetrievalAblation, _contrastive_loss, caption_key


def orbit_radius(views: list[dict]) -> float:
    """Recover scene units per canonical metre from calibrated camera poses.

    The renderer points cameras 3.4 object radii from a common centre.
    C_i = centre - 3.4 radius * R_i[2]. Fit this scalar to all poses,
    independent of predicted or target depth. Reject other camera rigs.
    """
    if len(views) < 2:
        raise ValueError("at least two camera positions are required")
    rotation = np.array([v["R"] for v in views], dtype=float)
    translation = np.array([v["T"] for v in views], dtype=float)
    centers = -np.einsum("nij,ni->nj", rotation, translation)
    directions = -rotation[:, 2, :]
    x = directions - directions.mean(axis=0)
    y = centers - centers.mean(axis=0)
    denom = float(np.sum(x * x))
    if denom <= 1e-8:
        raise ValueError("degenerate camera baseline")
    distance = float(np.sum(x * y)) / denom
    if (
        not math.isfinite(distance)
        or distance <= 0
        or not np.allclose(y, x * distance, rtol=1e-3, atol=distance * 1e-3)
    ):
        raise ValueError("inconsistent orbit cameras")
    return distance / 3.4


def _cache_path(directory: Path, key: str) -> Path:
    if not key or Path(key).name != key:
        raise ValueError("expected a simple cache key")
    return directory / f"{key}.pt"


@torch.no_grad()
def encode_shard(
    examples: Sequence[Example],
    output: Path,
    *,
    dinov2: str,
    siglip: str,
    device: torch.device,
    views: int = 4,
    chunk_size: int = 12,
) -> None:
    """Write atomic, version-keyed tensor bundles for a single rank."""
    if views < 2 or chunk_size < 1:
        raise ValueError("invalid orbit or chunk size")
    if len({x.asset_id for x in examples}) != len(examples):
        raise ValueError("expected one cache key per mesh version")
    geometry = GeometryAblation(device, views=views, dinov2_model=dinov2, local_files_only=True)
    retrieval = RetrievalAblation(device, views=views, model_id=siglip, local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(examples), chunk_size):
        batch = list(examples[start : start + chunk_size])
        if geometry.prepare(batch):
            raise ValueError("missing dense supervision")
        retrieval.prepare(batch)
        images, texts, _ = retrieval._arrays(batch)
        for i, ex in enumerate(batch):
            dense = geometry.cache[ex.cache_key]
            if len(dense) != views or len(ex.render.rgb_paths) != views:
                raise ValueError(f"expected {views} valid views for {ex.asset_id}")
            cameras = json.loads(Path(ex.render.cameras_json_path).read_text())
            radius = orbit_radius(cameras["views"])
            bundle = {
                "key": ex.asset_id,
                "caption": caption_key(ex.caption),
                "image": images[i].clone(),
                "text": texts[i].clone(),
                "radius": radius,
                "depth": torch.stack([v.depth for v in dense]) / radius,
                "normal": torch.stack([v.normal for v in dense]),
                "features": [
                    torch.stack(xs) for xs in zip(*(v.features for v in dense), strict=True)
                ],
            }
            if not all(
                torch.isfinite(t).all()
                for t in (
                    images[i],
                    texts[i],
                    bundle["depth"],
                    bundle["normal"],
                    *bundle["features"],
                )
            ):
                raise ValueError(f"invalid feature in {ex.asset_id}")
            file = _cache_path(output, ex.asset_id)
            temporary = file.with_suffix(".partial")
            torch.save(bundle, temporary)
            temporary.replace(file)
        geometry.cache.clear()
        retrieval.image_cache.clear()
        retrieval.text_cache.clear()


class FrozenPool:
    """Load bundles once on the selected device, preserving caption positives."""

    def __init__(self, rows: Sequence[dict], directory: Path, device: torch.device):
        if not rows or any(len({r[k] for r in rows}) != len(rows) for k in ("asset_id", "key")):
            raise ValueError("expected nonempty, distinct asset IDs")
        self.ids = [r["asset_id"] for r in rows]
        data = []
        for row in rows:
            key = row["key"]
            bundle = torch.load(_cache_path(directory, key), map_location="cpu", weights_only=True)
            if bundle["key"] != key or bundle["caption"] != caption_key(row["caption"]):
                raise ValueError("mismatched cached example")
            data.append(bundle)
        captions = [d["caption"] for d in data]
        labels = {s: i for i, s in enumerate(dict.fromkeys(captions))}
        self.labels = torch.tensor([labels[s] for s in captions], device=device)
        self.images = torch.stack([d["image"] for d in data]).to(device)
        self.texts = torch.stack([d["text"] for d in data]).to(device)
        self.views = data[0]["depth"].shape[0]
        self.depth = torch.stack([d["depth"] for d in data]).flatten(0, 1).to(device)
        self.normal = torch.stack([d["normal"] for d in data]).flatten(0, 1).to(device)
        self.pyramid = [
            torch.cat(stage).to(device)
            for stage in zip(*(d["features"] for d in data), strict=True)
        ]
        self.device = device

    def predict(self, head: DenseDecoder, index) -> tuple[Tensor, Tensor]:
        return head([f[index].float() for f in self.pyramid], self.depth.shape[-2:])


def _batches(size: int, config: TrainConfig) -> Iterator[Tensor]:
    """Shuffle complete epochs without replacement and carry partial batches."""
    rng = torch.Generator().manual_seed(config.seed)
    total = config.steps * config.batch_size
    order = torch.cat([torch.randperm(size, generator=rng) for _ in range(math.ceil(total / size))])
    yield from order[:total].split(config.batch_size)


def fit_probes(train: FrozenPool, config: TrainConfig) -> tuple[DenseDecoder, DualAdapter, dict]:
    """Fit both task heads from scratch with the same optimizer and schedule."""
    if not 2 <= config.batch_size <= len(train.ids):
        raise ValueError("invalid shared batch size")
    device = train.device
    torch.manual_seed(config.seed)
    decoder = DenseDecoder(tuple(x.shape[1] for x in train.pyramid)).to(device)
    adapter = DualAdapter(train.images.shape[1], train.texts.shape[1]).to(device)

    def optimize(head, losses):
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for loss in losses:
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return float(loss.detach())

    def dense_losses():
        for indices in _batches(len(train.depth), config):
            idx = indices.to(device)
            pred_depth, pred_normal = train.predict(decoder, idx)
            depth, normal = train.depth[idx], train.normal[idx]
            valid = depth > 0
            depth_loss = F.smooth_l1_loss(pred_depth[valid].log(), depth[valid].log())
            cos = (pred_normal * F.normalize(normal, dim=1)).sum(dim=1)
            yield depth_loss + (1 - cos[normal.norm(dim=1) > 0]).mean()

    def retrieval_losses():
        for indices in _batches(len(train.ids), config):
            idx = indices.to(device)
            logits = adapter(train.images[idx], train.texts[idx])
            labels = train.labels[idx]
            yield _contrastive_loss(logits / 0.07, labels[:, None] == labels[None, :])

    losses = {
        "geometry": optimize(decoder, dense_losses()),
        "retrieval": optimize(adapter, retrieval_losses()),
    }
    return decoder.eval(), adapter.eval(), losses


def _ranks(logits: Tensor, labels: Tensor) -> list[int]:
    if not torch.isfinite(logits).all():
        raise ValueError("invalid similarities")
    order = logits.argsort(dim=1, descending=True, stable=True)
    relevant = labels[order] == labels[:, None]
    return (relevant.int().argmax(dim=1) + 1).tolist()


@torch.no_grad()
def evaluate_probes(decoder: DenseDecoder, adapter: DualAdapter, gallery: FrozenPool) -> list[dict]:
    """Keep per-asset pixel weights and full-gallery ranks for every slice."""
    scores = adapter(gallery.images, gallery.texts)
    forward = _ranks(scores, gallery.labels)
    backward = _ranks(scores.T, gallery.labels)
    per_asset = []
    for i, uid in enumerate(gallery.ids):
        index = slice(i * gallery.views, (i + 1) * gallery.views)
        metric = GeometryMetrics()
        metric.update(*gallery.predict(decoder, index), gallery.depth[index], gallery.normal[index])
        if not metric.depth_pixels or not metric.normal_pixels:
            raise ValueError("empty gallery supervision")
        per_asset.append(
            {
                "asset_id": uid,
                **metric.compute(),
                "text_to_3d_rank": forward[i],
                "3d_to_text_rank": backward[i],
            }
        )
    return per_asset
