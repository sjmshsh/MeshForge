"""Multiview text alignment and corpus-level visual deduplication."""

from __future__ import annotations

import hashlib
import time
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from PIL import Image

from meshforge.contracts import AlignmentMetrics, AssetRecord
from meshforge.ops.base import BaseOp, register_op

DEFAULT_CLIP_MODEL = "ViT-SO400M-14-SigLIP-384"
DEFAULT_DINOV2_MODEL = "dinov2_vitb14"
_SIGLIP_REPOS = {DEFAULT_CLIP_MODEL: "google/siglip-so400m-patch14-384"}
_DINOV2_REPOS = {DEFAULT_DINOV2_MODEL: "facebook/dinov2-base"}


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not all(vectors.shape):
        raise ValueError("Expected a nonempty matrix of embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Embedding norms must be finite and positive")
    return vectors / norms


def _view_metrics(features: np.ndarray) -> tuple[float, np.ndarray]:
    views = _unit_rows(features)
    if len(views) < 2:
        consistency = 0.0
    else:
        # The squared norm of the sum contains every pairwise dot product twice.
        summed = views.sum(axis=0, dtype=np.float64)
        count = len(views)
        consistency = float(np.clip((summed @ summed - count) / (count * (count - 1)), -1, 1))
    return consistency, _unit_rows(views.mean(axis=0, keepdims=True))[0]


def _duplicate_roots(vectors: np.ndarray, threshold: float, block_size: int) -> list[int]:
    """Find connected components of the cosine threshold graph in bounded memory."""
    vectors = _unit_rows(vectors)
    parents = list(range(len(vectors)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left in range(0, len(vectors), block_size):
        for right in range(left, len(vectors), block_size):
            similarities = vectors[left : left + block_size] @ vectors[right : right + block_size].T
            meets_threshold = similarities >= threshold - 4 * np.finfo(vectors.dtype).eps
            if left == right:
                meets_threshold = np.triu(meets_threshold, k=1)
            for row, column in zip(*np.nonzero(meets_threshold)):
                first, second = sorted((root(left + int(row)), root(right + int(column))))
                parents[second] = first
    return [root(index) for index in range(len(parents))]


def mark_duplicates(
    records: list[AssetRecord], threshold: float = 0.96, block_size: int = 1024
) -> list[AssetRecord]:
    """Compare saved embeddings across the supplied corpus, including merged shards.

    A connected component keeps its lexicographically first asset ID. Call this
    with one common DINOv2 model across shards.
    """
    if not 0 < threshold <= 1 or block_size < 1:
        raise ValueError("Dedup threshold must be in (0, 1] and block size must be positive")
    eligible = sorted(
        (record for record in records if record.alignment and record.alignment.embedding_path),
        key=lambda record: record.asset_id,
    )
    if not eligible:
        return records
    if len({record.asset_id for record in eligible}) != len(eligible):
        raise ValueError("Duplicate asset IDs in deduplication input")

    vectors = np.stack(
        [np.load(record.alignment.embedding_path, allow_pickle=False) for record in eligible]
    )
    roots = _duplicate_roots(vectors, threshold, block_size)
    for index, representative in enumerate(roots):
        alignment = eligible[index].alignment
        alignment.is_duplicate = index != representative
        alignment.duplicate_of = (
            eligible[representative].asset_id if index != representative else None
        )
    return records


@register_op("align_and_dedup")
class AlignDedupOp(BaseOp):
    """Aligns one asset at a time and deduplicates the full input to process_batch."""

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self.clip_model = config.get("clip_model", DEFAULT_CLIP_MODEL)
        self.dinov2_model = config.get("dinov2_model", DEFAULT_DINOV2_MODEL)
        self.clip_backend = config.get(
            "clip_backend",
            "siglip" if self.clip_model in _SIGLIP_REPOS or "/" in self.clip_model else "open_clip",
        )
        if self.clip_backend not in {"siglip", "open_clip"}:
            raise ValueError("CLIP backend must be 'siglip' or 'open_clip'")
        self.threshold = float(config.get("dedup_cosine_threshold", 0.96))
        self.block_size = int(config.get("dedup_block_size", 1024))
        self.view_batch_size = int(config.get("view_batch_size", 16))
        if not 0 < self.threshold <= 1 or min(self.block_size, self.view_batch_size) < 1:
            raise ValueError("Dedup threshold must be in (0, 1] and batch sizes must be positive")

    @cached_property
    def _device(self) -> str:
        import torch

        return self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    @cached_property
    def _clip(self) -> tuple[Any, ...]:
        model_path = self.config.get("clip_model_path")
        if self.clip_backend == "siglip":
            from transformers import AutoProcessor, SiglipModel

            model_path = model_path or _SIGLIP_REPOS.get(self.clip_model, self.clip_model)
            model = SiglipModel.from_pretrained(model_path).to(self._device).eval()
            return model, AutoProcessor.from_pretrained(model_path)
        import open_clip

        default_pretrained = "webli" if "SigLIP" in self.clip_model else "laion2b_s34b_b79k"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.clip_model,
            pretrained=model_path or self.config.get("clip_pretrained", default_pretrained),
            device=self._device,
        )
        return model.eval(), preprocess, open_clip.get_tokenizer(self.clip_model)

    @cached_property
    def _dino(self) -> tuple[Any, Any]:
        from transformers import AutoImageProcessor, Dinov2Model

        model_path = self.config.get("dinov2_model_path") or _DINOV2_REPOS.get(
            self.dinov2_model, self.dinov2_model
        )
        model = Dinov2Model.from_pretrained(model_path).to(self._device).eval()
        return model, AutoImageProcessor.from_pretrained(model_path)

    def _clip_scores(self, images: list[Image.Image], caption: str) -> np.ndarray:
        import torch
        from torch.nn.functional import normalize

        model, processor, *tokenizers = self._clip
        chunks = range(0, len(images), self.view_batch_size)
        with torch.inference_mode():
            if self.clip_backend == "siglip":
                inputs = processor(
                    text=[caption], padding="max_length", truncation=True, return_tensors="pt"
                ).to(self._device)
                text_features = model.get_text_features(**inputs)
                text = normalize(getattr(text_features, "pooler_output", text_features), dim=-1)
                scores = []
                for start in chunks:
                    batch = processor(
                        images=images[start : start + self.view_batch_size], return_tensors="pt"
                    ).to(self._device)
                    image_features = model.get_image_features(**batch)
                    views = normalize(
                        getattr(image_features, "pooler_output", image_features), dim=-1
                    )
                    logits = (views @ text.T) * model.logit_scale.exp() + model.logit_bias
                    scores.append(logits.sigmoid().flatten())
            else:
                tokens = tokenizers[0]([caption]).to(self._device)
                text = normalize(model.encode_text(tokens), dim=-1)
                scores = []
                for start in chunks:
                    batch = torch.stack(
                        [processor(image) for image in images[start : start + self.view_batch_size]]
                    ).to(self._device)
                    views = normalize(model.encode_image(batch), dim=-1)
                    scores.append(((views @ text.T + 1) * 0.5).clamp(0, 1).flatten())
        return torch.cat(scores).float().cpu().numpy()

    def _dino_features(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        model, processor = self._dino
        features = []
        with torch.inference_mode():
            for start in range(0, len(images), self.view_batch_size):
                batch = processor(
                    images=images[start : start + self.view_batch_size], return_tensors="pt"
                ).to(self._device)
                features.append(model(**batch).last_hidden_state[:, 0].float().cpu().numpy())
        return np.concatenate(features)

    def process(self, record: AssetRecord) -> AssetRecord:
        if record.render is None or not record.render.rgb_paths:
            raise ValueError(f"Asset {record.asset_id!r} requires RGB renders for alignment")
        annotation = record.annotation
        caption = (
            (annotation.short_caption or annotation.detailed_caption).strip() if annotation else ""
        )
        if not caption:
            raise ValueError(f"Asset {record.asset_id!r} requires a caption for alignment")
        images = []
        for path in record.render.rgb_paths:
            with Image.open(path) as image:
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, (235, 235, 235))
                rgb.paste(rgba, (0, 0), rgba)
                images.append(rgb)
        started = time.perf_counter()
        scores = self._clip_scores(images, caption)
        siglip_elapsed = time.perf_counter() - started
        started = time.perf_counter()
        consistency, embedding = _view_metrics(self._dino_features(images))
        record.extra["alignment_timings"] = {
            "clip_sec": siglip_elapsed, "dinov2_sec": time.perf_counter() - started,
        }

        directory = Path(self.config.get("embedding_dir") or record.render.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        asset_key = hashlib.sha256(record.asset_id.encode()).hexdigest()
        destination = directory / f"{asset_key}.dinov2.npy"
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                np.save(temporary, embedding, allow_pickle=False)
                temporary.close()
                path.replace(destination)
            finally:
                path.unlink(missing_ok=True)
        record.alignment = AlignmentMetrics(
            clip_text_image_mean=float(scores.mean()),
            clip_text_image_min=float(scores.min()),
            dinov2_multiview_consistency=consistency,
            embedding_path=str(destination.resolve()),
        )
        return record

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        records = super().process_batch(records)
        return mark_duplicates(records, self.threshold, self.block_size)
