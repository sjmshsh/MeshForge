"""Downstream ablations. Use `python -m meshforge.eval.run_ablation --help`.

Training requires PyTorch. Pretrained backbones also require torchvision
(ResNet-18) and transformers with SentencePiece (SigLIP).
"""

from dataclasses import dataclass
from pathlib import Path

from meshforge.contracts import RenderBundle

GROUPS = ("raw", "drop_only", "curated_salvaged", "meshforge_full")


@dataclass(frozen=True)
class Example:
    """One asset version with aligned render passes and a retrieval caption."""

    asset_id: str
    render: RenderBundle
    caption: str

    @property
    def cache_key(self) -> tuple:
        render = self.render
        return (
            tuple(render.rgb_paths),
            tuple(render.depth_paths),
            tuple(render.normal_paths),
            tuple(render.mask_paths),
            render.cameras_json_path,
        )


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    steps: int = 500
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size) < 1:
            raise ValueError("Steps and batch size must be positive")
        if not (0 < self.learning_rate < float("inf") and 0 <= self.weight_decay < float("inf")):
            raise ValueError("Learning rate and weight decay must be finite and valid")


def view_indices(total: int, limit: int) -> list[int]:
    count = min(total, limit)
    return [i * total // count for i in range(count)]


def load_rgb(path: str | Path):
    from PIL import Image

    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
