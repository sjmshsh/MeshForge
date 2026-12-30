"""Seeded camera effects for rendered, sRGB-encoded RGB(A) frames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class ISPConfig:
    enabled: bool = True
    exposure_jitter_ev: float = 0.25
    temperature_jitter_kelvin: float = 350.0
    vignette_strength: float = 0.18
    shot_noise: float = 0.009
    read_noise: float = 0.0015
    antialias_radius: float = 0.35
    defocus_radius: float = 0.8
    focus_depth: float = 0.5
    white_point: float = 2.0

    def __post_init__(self) -> None:
        limits = {
            "exposure_jitter_ev": (0, 4),
            "temperature_jitter_kelvin": (0, 2000),
            "vignette_strength": (0, 1),
            "shot_noise": (0, 0.1),
            "read_noise": (0, 0.1),
            "antialias_radius": (0, 4),
            "defocus_radius": (0, 8),
            "focus_depth": (0, 1),
            "white_point": (1, 8),
        }
        for name, (lower, upper) in limits.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must be between {lower} and {upper}")


def _blur(rgb: np.ndarray, radius: float) -> np.ndarray:
    image = Image.fromarray(np.rint(rgb.clip(0, 1) * 255).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255


def apply_isp(
    frame: np.ndarray,
    config: ISPConfig = ISPConfig(),
    *,
    seed: int = 0,
    depth: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the ISP to uint8 or unit-range floating RGB(A), preserving dtype and alpha.

    Supply unit-range depth to tie defocus to the focal plane. Without depth,
    defocus is a weak peripheral blur around the center of the frame.
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4) or min(frame.shape[:2]) == 0:
        raise ValueError("frame must be a nonempty H×W×3 or H×W×4 array")
    if frame.dtype != np.uint8 and not np.issubdtype(frame.dtype, np.floating):
        raise ValueError("frame must contain uint8 or floating point values")
    if not config.enabled:
        return frame.copy()
    if depth is not None:
        depth = np.asarray(depth)
        if depth.shape != frame.shape[:2] or not np.isfinite(depth).all():
            raise ValueError("depth must be finite and match the frame dimensions")

    rng = np.random.default_rng(seed)
    scale = 255.0 if frame.dtype == np.uint8 else 1.0
    rgb = np.nan_to_num(frame[..., :3].clip(0, scale).astype(np.float32), nan=0.0) / scale
    h, w = frame.shape[:2]
    y = (np.arange(h, dtype=np.float32) * 2 + 1) / h - 1
    x = (np.arange(w, dtype=np.float32) * 2 + 1) / w - 1
    radius_sq = (y[:, None] ** 2 + x[None, :] ** 2) * 0.5

    if config.antialias_radius:
        rgb = _blur(rgb, config.antialias_radius)
    if config.defocus_radius:
        if depth is None:
            circle = radius_sq**2 * 0.45
        else:
            circle = np.abs(depth.clip(0, 1) - config.focus_depth).clip(0, 0.75)
        rgb += (_blur(rgb, config.defocus_radius) - rgb) * circle[..., None]

    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    exposure = rng.uniform(-config.exposure_jitter_ev, config.exposure_jitter_ev)
    temperature = rng.uniform(-config.temperature_jitter_kelvin, config.temperature_jitter_kelvin)
    white_balance = np.exp(np.asarray([0.65, 0.08, -1.0]) * temperature / 4000)
    linear *= 2**exposure * white_balance
    linear *= (1 - config.vignette_strength * radius_sq)[..., None]
    variance = config.shot_noise**2 * linear + config.read_noise**2
    linear = (linear + rng.standard_normal(linear.shape) * np.sqrt(variance)).clip(0)

    luminance = linear @ np.asarray([0.2126, 0.7152, 0.0722])
    linear *= ((1 + luminance / config.white_point**2) / (1 + luminance))[..., None]
    rgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    rgb = rgb.clip(0, 1)
    out = frame.copy()
    out[..., :3] = np.rint(rgb * scale) if frame.dtype == np.uint8 else rgb
    return out


def postprocess_file(
    source: str | Path,
    target: str | Path,
    config: ISPConfig,
    *,
    seed: int = 0,
) -> None:
    with Image.open(source) as image:
        mode = "RGBA" if "A" in image.getbands() else "RGB"
        frame = np.asarray(image.convert(mode))
    Image.fromarray(apply_isp(frame, config, seed=seed)).save(target)
