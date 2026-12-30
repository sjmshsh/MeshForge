"""Quality gates and coverage statistics for gap-driven synthesis."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from PIL import Image

from meshforge.contracts import AssetRecord, AuditReport, QualityScore, RenderBundle, SalvageTier
from meshforge.ops.base import BaseOp, register_op

DEFAULT_WEIGHTS = {
    "geometry": 0.30,
    "texture_material": 0.20,
    "aesthetic_render": 0.20,
    "alignment": 0.30,
}
DIFFICULTY_BUCKETS = ("easy", "medium", "hard")


def _unit(value: float) -> float:
    return max(0.0, min(1.0, value)) if math.isfinite(value) else 0.0


def _geometry_score(audit: AuditReport | None) -> float:
    if audit is None or not audit.loadable or audit.face_count <= 0:
        return 0.0
    penalties = (
        3 * _unit(audit.non_manifold_edge_ratio)
        + 5 * _unit(audit.degenerate_face_ratio)
        + 3 * _unit(audit.flipped_normal_ratio)
        + 3 * _unit(audit.self_intersection_ratio)
        + 2 * _unit(audit.tiny_island_ratio)
    )
    return _unit((1.0 if audit.is_watertight else 0.85) - penalties)


def _view_aesthetic(path: str, mask_path: str | None) -> float:
    with Image.open(path) as image:
        image.thumbnail((256, 256), Image.Resampling.LANCZOS)
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
    rgb = rgba[:, :, :3]
    if mask_path:
        with Image.open(mask_path) as mask:
            foreground = (
                np.asarray(
                    mask.convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
                )
                > 0
            )
    elif (rgba[:, :, 3] < 0.5).any():
        foreground = rgba[:, :, 3] >= 0.5
    else:
        background = np.median(rgb[[0, -1]][:, [0, -1]].reshape(4, 3), axis=0)
        foreground = np.max(np.abs(rgb - background), axis=-1) > 0.06

    coverage = float(foreground.mean())
    if coverage < 0.01:
        return 0.0
    framing = min(_unit(coverage / 0.12), _unit((1 - coverage) / 0.15))
    light = rgb[foreground] @ [0.2126, 0.7152, 0.0722]
    exposure = 1 - float(np.mean((light < 0.04) | (light > 0.96)))
    midtones = _unit(float(light.std()) / 0.12)
    has_detail = _unit(float(rgb.std(axis=(0, 1)).mean()) / 0.08)
    return 0.40 * framing + 0.25 * exposure + 0.20 * midtones + 0.15 * has_detail


def _aesthetic_score(render: RenderBundle | None) -> float:
    if render is None or not render.rgb_paths:
        return 0.0
    scores = []
    for index, path in enumerate(render.rgb_paths):
        mask = render.mask_paths[index] if index < len(render.mask_paths) else None
        try:
            score = _view_aesthetic(path, mask)
        except OSError:
            score = 0.0
        scores.append(score)
    return float(np.mean(scores))


def _difficulty(audit: AuditReport | None) -> str:
    if audit is None:
        return "medium"
    if audit.face_count >= 20_000 or audit.component_count >= 12 or audit.material_count >= 6:
        return "hard"
    if audit.face_count >= 1_000 or audit.component_count >= 3 or audit.material_count >= 3:
        return "medium"
    return "easy"


@register_op("quality_score")
class QualityScoreOp(BaseOp):
    """Score each asset and retain explicit reasons when the quality gate fails."""

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        weights = {**DEFAULT_WEIGHTS, **config.get("weights", {})}
        if weights.keys() != DEFAULT_WEIGHTS.keys() or any(
            not math.isfinite(value) or value < 0 for value in weights.values()
        ):
            raise ValueError(
                "Quality weights must use known dimensions and be finite and nonnegative"
            )
        total = sum(weights.values())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Quality weights must have a finite positive sum")
        self.weights = {key: value / total for key, value in weights.items()}
        self.min_overall = float(config.get("min_overall_score", 0.65))
        if not 0 <= self.min_overall <= 1:
            raise ValueError("min_overall_score must be between 0 and 1")

    def process(self, record: AssetRecord) -> AssetRecord:
        audit = (record.repair.post_audit if record.repair else None) or record.audit
        annotation = record.annotation
        alignment = record.alignment
        geometry = _geometry_score(audit)
        texture = 0.0
        if audit:
            texture += 0.25 * bool(audit.material_count)
            texture += 0.65 if audit.has_uv and audit.has_textures else 0.0
        if annotation and annotation.materials:
            texture += 0.10
        aesthetic = _aesthetic_score(record.render)
        aligned = 0.0
        if alignment:
            aligned = (
                0.65 * _unit(alignment.clip_text_image_mean)
                + 0.20 * _unit(alignment.clip_text_image_min)
                + 0.15 * _unit(alignment.dinov2_multiview_consistency)
            )
        scores = {
            "geometry": geometry,
            "texture_material": texture,
            "aesthetic_render": aesthetic,
            "alignment": aligned,
        }
        overall = _unit(sum(self.weights[key] * value for key, value in scores.items()))

        reasons = []
        if audit is None or not audit.loadable or audit.face_count <= 0:
            reasons.append("invalid_geometry")
        if (audit and audit.recommended_tier == SalvageTier.DISCARDED) or (
            record.repair and record.repair.tier_applied == SalvageTier.DISCARDED
        ):
            reasons.append("discarded_geometry")
        if aesthetic <= 0:
            reasons.append("invalid_render")
        if annotation is None:
            reasons.append("missing_annotation")
        else:
            if not annotation.orientation_ok:
                reasons.append("wrong_orientation")
            if annotation.has_clutter_or_floor:
                reasons.append("clutter_floor")
        if alignment is None:
            reasons.append("missing_alignment")
        elif alignment.is_duplicate:
            reasons.append("duplicate")
        if overall < self.min_overall:
            reasons.append("below_min_overall_score")

        record.score = QualityScore(
            geometry_score=geometry,
            texture_material_score=texture,
            aesthetic_render_score=aesthetic,
            alignment_score=aligned,
            overall_score=overall,
            accepted=not reasons,
            reject_reasons=reasons,
            difficulty_bucket=_difficulty(audit),
        )
        return record


def _label(value: str) -> str:
    return " ".join(value.casefold().split())


def _axis(values: Iterable[str]) -> set[str]:
    return {label for value in values if (label := _label(value))}


class DistributionGapAnalyzer:
    """Compare accepted assets against the category, complexity, and material grid.

    Explicit category/material axes can introduce completely absent labels.
    Observed axes otherwise include labels from rejected assets, which can
    reveal classes the quality gates removed entirely. Assets count once per
    distinct material in their category/complexity cell.
    """

    def __init__(
        self,
        min_samples_per_category: int = 50,
        *,
        min_samples_per_cell: int = 1,
        categories: Sequence[str] | None = None,
        complexities: Sequence[str] = DIFFICULTY_BUCKETS,
        materials: Sequence[str] | None = None,
        accepted_only: bool = True,
    ) -> None:
        if min_samples_per_category < 0 or min_samples_per_cell < 0:
            raise ValueError("Gap targets must be nonnegative")
        self.min_samples_per_category = min_samples_per_category
        self.min_samples_per_cell = min_samples_per_cell
        self.categories = None if categories is None else _axis(categories)
        self.complexities = _axis(complexities)
        self.materials = None if materials is None else _axis(materials)
        self.accepted_only = accepted_only

    def analyze(self, records: Iterable[AssetRecord]) -> dict[str, Any]:
        histogram: Counter[tuple[str, str, str]] = Counter()
        library_histogram: Counter[tuple[str, str, str]] = Counter()
        category_counts: Counter[str] = Counter()
        categories: set[str] = set()
        materials: set[str] = set()
        total_assets = 0
        counted_assets = 0
        for record in records:
            total_assets += 1
            if record.annotation is None:
                continue
            annotation = record.annotation
            category = _label(annotation.category) or "unknown"
            labels = _axis(annotation.materials) or {"unknown"}
            if category != "unknown":
                categories.add(category)
            materials.update(labels - {"unknown"})
            audit = (record.repair.post_audit if record.repair else None) or record.audit
            complexity = (
                _label(record.score.difficulty_bucket) if record.score else _difficulty(audit)
            )
            cells = [(category, complexity, material) for material in labels]
            library_histogram.update(cells)
            if self.accepted_only and (record.score is None or not record.score.accepted):
                continue
            counted_assets += 1
            category_counts[category] += 1
            histogram.update(cells)

        target_categories = categories if self.categories is None else self.categories
        target_materials = (materials or {"unknown"}) if self.materials is None else self.materials
        bins_per_category = len(self.complexities) * len(target_materials)
        target_per_cell = self.min_samples_per_cell
        if bins_per_category:
            target_per_cell = max(
                target_per_cell, math.ceil(self.min_samples_per_category / bins_per_category)
            )

        gaps = []
        for category in sorted(target_categories):
            for complexity in sorted(self.complexities):
                for material in sorted(target_materials):
                    count = histogram[category, complexity, material]
                    if count < target_per_cell:
                        gaps.append(
                            {
                                "category": category,
                                "complexity": complexity,
                                "material": material,
                                "count": count,
                                "target": target_per_cell,
                                "deficit": target_per_cell - count,
                            }
                        )
        gaps.sort(
            key=lambda gap: (-gap["deficit"], gap["category"], gap["complexity"], gap["material"])
        )

        def histogram_rows(counts: Counter[tuple[str, str, str]]) -> list[dict[str, Any]]:
            return [
                {
                    "category": category,
                    "complexity": complexity,
                    "material": material,
                    "count": count,
                }
                for (category, complexity, material), count in sorted(counts.items())
            ]

        return {
            "total_assets": total_assets,
            "counted_assets": counted_assets,
            "accepted_only": self.accepted_only,
            "min_samples_per_category": self.min_samples_per_category,
            "target_per_cell": target_per_cell,
            "category_counts": dict(sorted(category_counts.items())),
            "histogram": histogram_rows(histogram),
            "library_histogram": histogram_rows(library_histogram),
            "gaps": gaps,
        }

    def write_report(
        self, records: Iterable[AssetRecord], path: str | Path = "gap_report.json"
    ) -> dict[str, Any]:
        report = self.analyze(records)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as temporary:
            temp_path = Path(temporary.name)
            try:
                json.dump(report, temporary, ensure_ascii=False, indent=2)
                temporary.write("\n")
                temporary.close()
                temp_path.replace(destination)
            finally:
                temp_path.unlink(missing_ok=True)
        return report
