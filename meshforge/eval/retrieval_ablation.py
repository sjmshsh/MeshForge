"""Fit two lightweight projection adapters over a frozen SigLIP encoder."""

from __future__ import annotations

from collections import defaultdict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import Example, TrainConfig, load_rgb, view_indices

DEFAULT_SIGLIP = "google/siglip-base-patch16-224"


def caption_key(caption: str) -> str:
    return " ".join(caption.casefold().split())


def retrieval_metrics(similarity: Tensor, positives: Tensor | None = None) -> dict[str, float]:
    """Rows are text queries and columns are 3D galleries.

    Rank the highest matching item for each query, with 1-based ranks and stable tie ordering.
    Identical captions can map to multiple true assets through the relevance matrix.
    """
    if similarity.ndim != 2 or not similarity.numel() or not torch.isfinite(similarity).all():
        raise ValueError("Retrieval similarities must be a nonempty finite matrix")
    if positives is None:
        if similarity.shape[0] != similarity.shape[1]:
            raise ValueError("A non-square gallery requires an explicit relevance matrix")
        positives = torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
    if positives.shape != similarity.shape or positives.dtype != torch.bool:
        raise ValueError("Retrieval relevance must be a boolean matrix matching the gallery")

    def ranks(scores: Tensor, relevant: Tensor) -> Tensor:
        if not relevant.any(dim=1).all():
            raise ValueError("Each query must have at least one matching gallery item")
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        return relevant.gather(1, order).to(dtype=torch.int32).argmax(dim=1) + 1

    text_ranks = ranks(similarity, positives)
    asset_ranks = ranks(similarity.T, positives.T)
    return {
        "text_to_3d_r1": (text_ranks <= 1).double().mean().item(),
        "text_to_3d_r5": (text_ranks <= 5).double().mean().item(),
        "text_to_3d_mean_rank": text_ranks.double().mean().item(),
        "3d_to_text_r1": (asset_ranks <= 1).double().mean().item(),
        "3d_to_text_r5": (asset_ranks <= 5).double().mean().item(),
    }


class SiglipFeatures:
    def __init__(self, model_id: str, device: torch.device, *, local_files_only: bool) -> None:
        from transformers import AutoProcessor, SiglipModel

        self.device = device
        self.model = (
            SiglipModel.from_pretrained(
                model_id,
                local_files_only=local_files_only,
            )
            .requires_grad_(False)
            .eval()
            .to(device)
        )
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            use_fast=False,
        )

    @staticmethod
    def _pooled(output) -> Tensor:
        # Transformers releases return either a feature tensor or a ModelOutput.
        return output if isinstance(output, Tensor) else output.pooler_output

    @torch.no_grad()
    def encode_images(self, images: list) -> Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self._pooled(self.model.get_image_features(pixel_values=inputs["pixel_values"]))

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> Tensor:
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
        ).to(self.device)
        return self._pooled(self.model.get_text_features(**inputs))


class DualAdapter(nn.Module):
    def __init__(self, image_dim: int, text_dim: int, projection_dim: int = 128) -> None:
        super().__init__()
        self.image = self._adapter(image_dim, projection_dim)
        self.text = self._adapter(text_dim, projection_dim)

    @staticmethod
    def _adapter(source: int, target: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(source), nn.Linear(source, target), nn.GELU(), nn.Linear(target, target)
        )

    def forward(self, image: Tensor, text: Tensor) -> Tensor:
        image = F.normalize(self.image(image), dim=-1)
        text = F.normalize(self.text(text), dim=-1)
        return text @ image.T


def _contrastive_loss(logits: Tensor, positives: Tensor) -> Tensor:
    positive_logits = logits.masked_fill(~positives, -torch.inf)
    row_loss = logits.logsumexp(dim=1) - positive_logits.logsumexp(dim=1)
    col_loss = logits.logsumexp(dim=0) - positive_logits.logsumexp(dim=0)
    return (row_loss.mean() + col_loss.mean()) / 2


class RetrievalAblation:
    """Pool normalized view features once, then train fresh text and 3D adapters per arm."""

    def __init__(
        self,
        device: torch.device,
        *,
        views: int = 4,
        feature_batch_size: int = 16,
        model_id: str = DEFAULT_SIGLIP,
        local_files_only: bool = False,
        encoder=None,
    ) -> None:
        if min(views, feature_batch_size) < 1:
            raise ValueError("Retrieval views and feature batch size must be positive")
        self.device = device
        self.views = views
        self.feature_batch_size = feature_batch_size
        self.encoder = (
            SiglipFeatures(model_id, device, local_files_only=local_files_only)
            if encoder is None
            else encoder
        )
        self.image_cache: dict[tuple[str, ...], Tensor] = {}
        self.text_cache: dict[str, Tensor] = {}

    def _image_key(self, example: Example) -> tuple[str, ...]:
        paths = example.render.rgb_paths
        return tuple(paths[index] for index in view_indices(len(paths), self.views))

    @torch.no_grad()
    def prepare(self, examples: list[Example]) -> None:
        image_keys = dict.fromkeys(self._image_key(example) for example in examples)
        paths = [(key, path) for key in image_keys if key not in self.image_cache for path in key]
        sums: dict[tuple, list[Tensor]] = defaultdict(list)
        for start in range(0, len(paths), self.feature_batch_size):
            batch = paths[start : start + self.feature_batch_size]
            features = self.encoder.encode_images([load_rgb(path) for _, path in batch])
            features = F.normalize(features.float(), dim=-1).cpu()
            for (key, _), feature in zip(batch, features, strict=True):
                sums[key].append(feature)
        for key, features in sums.items():
            self.image_cache[key] = F.normalize(torch.stack(features).mean(dim=0), dim=0)

        texts = list(dict.fromkeys(caption_key(example.caption) for example in examples))
        texts = [text for text in texts if text not in self.text_cache]
        for start in range(0, len(texts), self.feature_batch_size):
            batch = texts[start : start + self.feature_batch_size]
            features = F.normalize(self.encoder.encode_texts(batch).float(), dim=-1).cpu()
            self.text_cache.update(zip(batch, features, strict=True))

    def _arrays(self, examples: list[Example]) -> tuple[Tensor, Tensor, Tensor]:
        captions = [caption_key(example.caption) for example in examples]
        labels = {caption: index for index, caption in enumerate(dict.fromkeys(captions))}
        return (
            torch.stack([self.image_cache[self._image_key(example)] for example in examples]),
            torch.stack([self.text_cache[caption] for caption in captions]),
            torch.tensor([labels[caption] for caption in captions]),
        )

    def run(self, train: list[Example], test: list[Example], config: TrainConfig) -> dict:
        if not 2 <= config.batch_size <= len(train):
            raise ValueError("Retrieval needs a shared batch size between 2 and the smallest arm")
        torch.manual_seed(config.seed)
        generator = torch.Generator().manual_seed(config.seed)
        train_images, train_texts, labels = self._arrays(train)
        adapter = DualAdapter(train_images.shape[1], train_texts.shape[1]).to(self.device)
        optimizer = torch.optim.AdamW(
            adapter.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        for _ in range(config.steps):
            indices = torch.randperm(len(train), generator=generator)[: config.batch_size]
            batch_labels = labels[indices].to(self.device)
            positives = batch_labels[:, None] == batch_labels[None, :]
            logits = adapter(
                train_images[indices].to(self.device), train_texts[indices].to(self.device)
            )
            loss = _contrastive_loss(logits / 0.07, positives)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite retrieval training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        adapter.eval()
        images, texts, test_labels = self._arrays(test)
        with torch.no_grad():
            scores = adapter(images.to(self.device), texts.to(self.device))
            positives = (test_labels[:, None] == test_labels[None, :]).to(self.device)
            return {
                **retrieval_metrics(scores, positives),
                "test_assets": len(test),
                "unique_test_captions": int(test_labels.unique().numel()),
                "final_train_loss": float(loss),
            }
