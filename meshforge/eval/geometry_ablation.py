"""Single-image metric-depth and signed camera-space normal prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F

from . import Example, TrainConfig, load_rgb, view_indices


@dataclass
class GeometryMetrics:
    """Accumulate equally weighted valid pixels across images and batches."""

    totals: list[float] = field(default_factory=lambda: [0.0] * 4)
    depth_pixels: int = 0
    normal_pixels: int = 0

    def update(
        self,
        depth: Tensor,
        normal: Tensor,
        target_depth: Tensor,
        target_normal: Tensor,
    ) -> None:
        valid_depth = torch.isfinite(target_depth) & (target_depth > 0)
        observed = target_depth[valid_depth].double()
        predicted = depth[valid_depth].double()
        if not (torch.isfinite(predicted) & (predicted > 0)).all():
            raise ValueError("Predicted depth must be finite and positive on valid pixels")
        self.depth_pixels += observed.numel()
        self.totals[0] += ((predicted - observed).abs() / observed).sum().item()
        ratio = torch.maximum(predicted / observed, observed / predicted)
        self.totals[1] += (ratio < 1.25).sum().item()

        target = target_normal.movedim(1, -1).double()
        valid_normal = torch.isfinite(target).all(dim=-1) & (target.norm(dim=-1) > 0)
        observed = F.normalize(target[valid_normal], dim=-1)
        predicted = normal.movedim(1, -1)[valid_normal].double()
        if not torch.isfinite(predicted).all():
            raise ValueError("Predicted normals must be finite on valid pixels")
        predicted = F.normalize(predicted, dim=-1)
        dot = (predicted * observed).sum(dim=-1)
        cross = torch.linalg.cross(predicted, observed).norm(dim=-1)
        angles = torch.rad2deg(torch.atan2(cross, dot))
        # A zero prediction has no direction.
        angles = torch.where(predicted.norm(dim=-1) > 0, angles, 90.0)
        self.normal_pixels += angles.numel()
        self.totals[2] += angles.sum().item()
        self.totals[3] += (angles < 11.25).sum().item()

    def compute(self) -> dict[str, float | int | None]:
        return {
            "depth_absrel": self.totals[0] / self.depth_pixels if self.depth_pixels else None,
            "depth_delta_1_25": self.totals[1] / self.depth_pixels if self.depth_pixels else None,
            "normal_mean_angular_error_deg": (
                self.totals[2] / self.normal_pixels if self.normal_pixels else None
            ),
            "normal_below_11_25_deg": (
                self.totals[3] / self.normal_pixels if self.normal_pixels else None
            ),
            "depth_pixels": self.depth_pixels,
            "normal_pixels": self.normal_pixels,
        }


class ResNetPyramid(nn.Module):
    channels = (64, 128, 256, 512)

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        network = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.stages = nn.ModuleList(
            [network.layer1, network.layer2, network.layer3, network.layer4]
        )

    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        features = []
        image = self.stem(image)
        for stage in self.stages:
            image = stage(image)
            features.append(image)
        return tuple(features)


class DinoPyramid(nn.Module):
    def __init__(self, model_id: str, *, local_files_only: bool) -> None:
        super().__init__()
        from transformers import Dinov2Backbone, Dinov2Config

        config = Dinov2Config.from_pretrained(model_id, local_files_only=local_files_only)
        layers = config.num_hidden_layers
        config.out_indices = sorted({layers // 4, layers // 2, layers})
        self.patch_size = config.patch_size
        self.encoder = Dinov2Backbone.from_pretrained(
            model_id,
            config=config,
            local_files_only=local_files_only,
        )
        self.channels = tuple(self.encoder.channels)

    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        return self.encoder(pixel_values=image).feature_maps


class DenseDecoder(nn.Module):
    def __init__(self, channels: tuple[int, ...], width: int = 64) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.output = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, 4, 1)
        )

    def forward(self, features: list[Tensor], size: tuple[int, int]) -> tuple[Tensor, Tensor]:
        fused = self.lateral[-1](features[-1])
        for lateral, feature in zip(reversed(self.lateral[:-1]), reversed(features[:-1])):
            fused = lateral(feature) + F.interpolate(
                fused,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        output = F.interpolate(self.output(fused), size=size, mode="bilinear", align_corners=False)
        return F.softplus(output[:, 0]) + 1e-6, F.normalize(output[:, 1:], dim=1)


def _camera_rotations(path: str | None, rgb_paths: list[str]) -> list[np.ndarray] | None:
    if path is None:
        # External dense render bundles without camera metadata supply camera-space normals.
        return None
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise TypeError("Dense render camera metadata must specify a normal convention")
    convention = data.get("normal_convention", "").casefold()
    if "camera" in convention:
        return None
    if "world" not in convention:
        raise ValueError("Dense render normals must declare their world or camera coordinate frame")
    views = data["views"]
    if len(views) != len(rgb_paths):
        raise ValueError("Camera metadata must cover every RGB view")
    rotations = []
    for view, rgb_path in zip(views, rgb_paths, strict=True):
        if view.get("rgb") and Path(view["rgb"]).name != Path(rgb_path).name:
            raise ValueError("Camera metadata RGB order does not match the render bundle")
        rotation = np.asarray(view["R"], dtype=np.float32)
        if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
            raise ValueError("World-to-camera rotations must be orthonormal 3x3 matrices")
        rotations.append(rotation)
    return rotations


def _read_view(
    example: Example,
    index: int,
    size: int,
    target_size: int,
    rotation: np.ndarray | None,
) -> tuple[Tensor, Tensor, Tensor]:
    bundle = example.render
    image = load_rgb(bundle.rgb_paths[index])
    width, height = image.size
    depth = np.load(bundle.depth_paths[index], allow_pickle=False).astype(np.float32)
    normal = np.load(bundle.normal_paths[index], allow_pickle=False).astype(np.float32)
    if depth.shape != (height, width) or normal.shape != (height, width, 3):
        raise ValueError(f"Misaligned RGB, depth or normal dimensions for {example.asset_id!r}")
    if bundle.mask_paths:
        with Image.open(bundle.mask_paths[index]) as mask_image:
            mask = np.asarray(mask_image.convert("L")) > 0
        if mask.shape != depth.shape:
            raise ValueError(f"Misaligned mask dimensions for {example.asset_id!r}")
    else:
        mask = np.ones_like(depth, dtype=bool)
    depth = np.where(mask & np.isfinite(depth) & (depth > 0), depth, 0)
    normal = np.where((mask & np.isfinite(normal).all(axis=2))[:, :, None], normal, 0)
    if rotation is not None:
        normal = normal @ rotation.T
    pixels = np.array(image.resize((size, size), Image.Resampling.BILINEAR))
    rgb = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
    rgb = (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / rgb.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    # Resize labels and invalid pixels together without blending across depth discontinuities.
    targets = torch.from_numpy(np.concatenate((depth[:, :, None], normal), axis=2))
    targets = F.interpolate(
        targets.permute(2, 0, 1)[None],
        size=(target_size, target_size),
        mode="nearest-exact",
    )[0]
    return rgb, targets[0], targets[1:]


@dataclass(frozen=True)
class DenseView:
    features: tuple[Tensor, ...]
    depth: Tensor
    normal: Tensor


class GeometryAblation:
    """Cache frozen feature pyramids on CPU and fit a fresh FPN per training arm."""

    def __init__(
        self,
        device: torch.device,
        *,
        image_size: int = 224,
        target_size: int = 112,
        views: int = 2,
        feature_batch_size: int = 16,
        encoder: nn.Module | None = None,
        dinov2_model: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if image_size < 32 or min(target_size, views, feature_batch_size) < 1:
            raise ValueError(
                "Geometry requires image size >= 32 and positive target/view/batch sizes"
            )
        self.device = device
        self.image_size = image_size
        self.target_size = target_size
        self.views = views
        self.feature_batch_size = feature_batch_size
        if encoder is None:
            encoder = (
                DinoPyramid(dinov2_model, local_files_only=local_files_only)
                if dinov2_model
                else ResNetPyramid()
            )
        if image_size % getattr(encoder, "patch_size", 1):
            raise ValueError("DINOv2 input size must be a multiple of the patch size")
        self.encoder = encoder.to(device)
        self.encoder.requires_grad_(False).eval()
        self.cache: dict[tuple, list[DenseView]] = {}

    @torch.no_grad()
    def prepare(self, examples: list[Example]) -> set[tuple]:
        pending = []
        seen = set(self.cache)
        empty = set()
        for example in examples:
            key, bundle = example.cache_key, example.render
            if key in seen:
                continue
            seen.add(key)
            rotations = _camera_rotations(bundle.cameras_json_path, bundle.rgb_paths)
            preferred = view_indices(len(bundle.rgb_paths), self.views)
            remaining = [index for index in range(len(bundle.rgb_paths)) if index not in preferred]
            count = 0
            for index in [*preferred, *remaining]:
                rotation = rotations[index] if rotations else None
                image, depth, normal = _read_view(
                    example,
                    index,
                    self.image_size,
                    self.target_size,
                    rotation,
                )
                if not ((depth > 0).any() and (normal.norm(dim=0) > 0).any()):
                    continue
                pending.append((key, image, depth, normal))
                count += 1
                if len(pending) == self.feature_batch_size:
                    self._encode(pending)
                    pending.clear()
                if count == len(preferred):
                    break
            if not count:
                empty.add(key)
        if pending:
            self._encode(pending)
        return empty

    def _encode(self, pending: list) -> None:
        image = torch.stack([row[1] for row in pending]).to(self.device)
        features = [stage.to(device="cpu", dtype=torch.float16) for stage in self.encoder(image)]
        for index, (key, _, depth, normal) in enumerate(pending):
            view = DenseView(tuple(stage[index] for stage in features), depth, normal)
            self.cache.setdefault(key, []).append(view)

    def _batch(self, views: list[DenseView]) -> tuple[list[Tensor], Tensor, Tensor]:
        features = [
            torch.stack(stage).to(device=self.device, dtype=torch.float32)
            for stage in zip(*(view.features for view in views), strict=True)
        ]
        depth = torch.stack([view.depth for view in views]).to(self.device)
        normal = torch.stack([view.normal for view in views]).to(self.device)
        return features, depth, normal

    def run(
        self,
        train: list[Example],
        test: list[Example],
        long_tail: set[str],
        config: TrainConfig,
    ) -> dict:
        torch.manual_seed(config.seed)
        generator = torch.Generator().manual_seed(config.seed)
        decoder = DenseDecoder(self.encoder.channels).to(self.device)
        optimizer = torch.optim.AdamW(
            decoder.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        train_views = [view for example in train for view in self.cache[example.cache_key]]
        for _ in range(config.steps):
            indices = torch.randint(len(train_views), (config.batch_size,), generator=generator)
            features, depth, normal = self._batch([train_views[index] for index in indices])
            predicted_depth, predicted_normal = decoder(features, depth.shape[-2:])
            valid_depth = depth > 0
            depth_loss = F.smooth_l1_loss(
                predicted_depth[valid_depth].log(),
                depth[valid_depth].log(),
            )
            valid_normal = normal.norm(dim=1) > 0
            cosine = (predicted_normal * F.normalize(normal, dim=1)).sum(dim=1)
            loss = depth_loss + (1 - cosine[valid_normal]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite geometry training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        decoder.eval()
        all_metrics, tail_metrics = GeometryMetrics(), GeometryMetrics()
        tagged_views = [
            (example.asset_id in long_tail, view)
            for example in test
            for view in self.cache[example.cache_key]
        ]
        with torch.no_grad():
            for start in range(0, len(tagged_views), config.batch_size):
                batch = tagged_views[start : start + config.batch_size]
                features, depth, normal = self._batch([view for _, view in batch])
                result = (*decoder(features, depth.shape[-2:]), depth, normal)
                all_metrics.update(*result)
                tail_mask = torch.tensor([in_tail for in_tail, _ in batch], device=self.device)
                if tail_mask.any():
                    tail_metrics.update(*(tensor[tail_mask] for tensor in result))
        return {
            "overall": all_metrics.compute(),
            "long_tail": tail_metrics.compute(),
            "train_views": len(train_views),
            "test_views": len(tagged_views),
            "final_train_loss": float(loss.detach()),
        }
