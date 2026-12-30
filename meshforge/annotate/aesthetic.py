"""Absolute, batch-independent view quality from PickScore preference contrasts.

The output is a bounded ranking signal, not a calibrated probability of human
acceptance. Version the prompt pairs along with the checkpoint when comparing runs.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from meshforge.annotate.part_segment import render_images
from meshforge.contracts import AssetRecord
from meshforge.ops.base import BaseOp, register_op

PICKSCORE = "yuvalkirstain/PickScore_v1"
PROMPTS = (
    (
        "a high resolution photograph of a three-dimensional object with colorful intricate textures, high contrast, realistic surface details and studio lighting",
        "a blank white image, empty background, washed out, flat gray surface, no texture, no details",
    ),
    (
        "a high quality studio render with attractive lighting and clear surface detail",
        "a poorly lit washed out blurry low quality render",
    ),
    (
        "a beautiful highly detailed 3D model, game asset, PBR textures, masterpiece",
        "a flat gray clay model render",
    ),
)


def preference_scores(logits: np.ndarray) -> np.ndarray:
    """Mean positive-vs-negative evidence (log odds) over fixed quality prompts."""
    values = np.asarray(logits, dtype=np.float64)
    if (
        values.ndim != 2
        or not all(values.shape)
        or values.shape[1] % 2
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite per-view pairs of preference logits")
    delta = (values[:, ::2] - values[:, 1::2]).mean(axis=1)
    return np.exp(-np.logaddexp(0.0, -delta))


@register_op("aesthetic")
class AestheticOp(BaseOp):
    """Score each view against fixed positive/negative render descriptions."""

    def __init__(self, **config):
        super().__init__(**config)
        self.model_path = config.get("model_path", PICKSCORE)
        self.device = config.get("device", "cuda")
        self.threshold = float(config.get("threshold", 0.3))
        if not 0 <= self.threshold <= 1:
            raise ValueError("Aesthetic threshold must be in [0,1]")

    @cached_property
    def _backend(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        model = CLIPModel.from_pretrained(self.model_path, torch_dtype=dtype).eval().to(self.device)
        processor = CLIPProcessor.from_pretrained(self.model_path)
        tokens = processor(
            text=[p for pair in PROMPTS for p in pair],
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            encoded = model.get_text_features(**tokens)
            features = getattr(encoded, "pooler_output", encoded)
            text = torch.nn.functional.normalize(features.float(), dim=-1)
        return model, processor, text

    def score_views(self, images) -> np.ndarray:
        import torch

        model, processor, text = self._backend
        batch = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            encoded = model.get_image_features(
                pixel_values=batch.pixel_values.to(device=self.device, dtype=model.dtype)
            )
            features = getattr(encoded, "pooler_output", encoded)
            views = torch.nn.functional.normalize(features.float(), dim=-1)
            logits = (views @ text.T) * model.logit_scale.float().exp()
        scores = preference_scores(logits.cpu().numpy())
        # A uniform frame carries no object evidence even when CLIP gives a
        # nonzero preference. Avoid making its score depend on background color.
        for i, image in enumerate(images):
            if all(low == high for low, high in image.convert("RGB").getextrema()):
                scores[i] = 0.0
        return scores

    def process(self, record: AssetRecord) -> AssetRecord:
        scores = self.score_views(render_images(record))
        record.extra["aesthetic_score"] = {
            "model": PICKSCORE,
            "mean_score": float(scores.mean()),
            "min_score": float(scores.min()),
            "view_scores": scores.tolist(),
            "normalized_0_1": float(scores.mean()),
            "flagged_views": np.flatnonzero(scores < self.threshold).tolist(),
        }
        record.aesthetic_score = float(scores.mean())
        return record
