#!/usr/bin/env python3
"""Render release figures from production and downstream ablation metrics.

Throughput bars encode assets per hour and share a zero baseline. Funnel bar
lengths encode cumulative retained assets, with a separate synthetic segment.
The ablation panels compare four recipes with a shared zero baseline per metric.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

INK = "#152637"
MUTED = "#506174"
GRID = "#dbe4ea"
NEUTRAL = "#8b9daf"
ORANGE = "#bd6529"
TEAL = "#147e82"
VIOLET = "#7355a3"
WHITE = "#ffffff"
RECIPE_KEYS = ("raw", "drop_only", "curated_salvaged", "meshforge_full")
RECIPE_LABELS = ("Raw", "Drop-Only", "Curated +\nSalvaged", "MeshForge\nFull")
FIGURES = ("throughput_fusion.png", "salvage_funnel.png", "downstream_ablation.png")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
_ABLATION_BENCHMARK_METRICS = (
    ("3D reconstruction · depth", "AbsRel", False, ("geometry", "overall", "depth_absrel")),
    ("3D reconstruction · normals", "Mean angular error (°)", False,
     ("geometry", "overall", "normal_mean_angular_error_deg")),
    ("Text → 3D retrieval", "Recall@1 (%)", True, ("retrieval", "text_to_3d_r1")),
    ("3D → text retrieval", "Recall@1 (%)", True, ("retrieval", "3d_to_text_r1")),
)


def _number(value: object, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return float(value)


def _count(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _caption(metrics: dict) -> str:
    captions = {
        "measured": "Measured run",
        "smoke": "Smoke run · for pipeline verification",
        "mock": "Illustrative test data",
    }
    status = metrics.get("status", "measured")
    if status not in captions:
        raise ValueError("status must be measured, smoke or mock")
    return captions[status]


def _figure(title: str, subtitle: str, caption: str, *, width=9.0, height=4.5) -> Figure:
    fig = Figure(figsize=(width, height), facecolor=WHITE)
    FigureCanvasAgg(fig)
    fig.text(0.065, 0.925, title, fontsize=22, fontweight="bold", color=INK, va="top")
    fig.text(0.065, 0.829, subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.text(0.5, 0.045, caption, fontsize=9, color=MUTED, ha="center")
    return fig


def _axis(ax, *, dimension: str) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=dimension, color=GRID, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=8)


def _throughput_data(metrics: dict, baseline: dict | None) -> tuple[float | None, float]:
    if "throughput" in metrics:
        if baseline is not None:
            raise ValueError("Separate cold-start report requires native production metrics")
        speeds = metrics["throughput"]
        cold = _number(speeds["cold_start_assets_per_hour"], "cold-start throughput")
        fused = _number(speeds["fused_assets_per_hour"], "fused throughput")
    else:
        stage = metrics["stages"]["a"]
        fused = _number(stage["rendered_per_hour"], "stage A fused throughput")
        if baseline is None:
            return None, fused
        cold_stage = baseline["stages"]["a"]
        for field in ("gpus", "assets"):
            if cold_stage[field] != stage[field]:
                raise ValueError(f"Stage A reports need matching {field} counts")
        cold = _number(cold_stage["rendered_per_hour"], "stage A cold-start throughput")
    if cold == 0:
        raise ValueError("cold-start throughput must be positive to compute speedup")
    return cold, fused


def _throughput(cold: float | None, fused: float, caption: str) -> Figure:
    fig = _figure(
        "Blender throughput with worker reuse",
        "Completed assets per hour for cold-start and fused execution",
        caption,
    )
    ax = fig.add_axes((0.25, 0.23, 0.56, 0.49))
    _axis(ax, dimension="x")
    ax.barh(0, fused, height=0.46, color=TEAL)
    if cold is not None:
        ax.barh(1, cold, height=0.46, color=NEUTRAL)
    ax.set_yticks([1, 0], ["Cold start\nNew Blender process", "Fused\nResident Blender pool"])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for y, value in zip((1, 0), (cold, fused), strict=True):
        label = f"{value:,.6g}" if value is not None else "Awaiting paired measurement"
        ax.annotate(label, (value or 0, y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=11, color=INK)
    ax.set_xlim(0, max(cold or 0, fused) * 1.3 or 1)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("Assets / hour", labelpad=10, color=MUTED)
    if cold is not None:
        fig.text(0.89, 0.51, f"{fused / cold:.2f}×", ha="center", color=TEAL,
                 fontsize=25, fontweight="bold")
        fig.text(0.89, 0.45, "Fused / cold", ha="center", color=MUTED, fontsize=9)
    return fig


def _retained_records(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    seen = set()
    with path.open(encoding="utf-8") as records:
        for line in records:
            if not line.strip():
                continue
            record = json.loads(line)
            key = record["asset_id"]
            if key in seen:
                raise ValueError("Duplicate asset ID in the final production records")
            seen.add(key)
            if not (record.get("score") or {}).get("accepted"):
                continue
            if record.get("source") == "gap_synth":
                counts["gap_synth"] += 1
                continue
            tier = (record.get("repair") or {}).get("tier_applied") or (
                record.get("audit") or {}
            ).get("recommended_tier")
            if tier:
                counts[tier] += 1
    return counts


def _funnel_data(metrics: dict, records: Path) -> tuple[int, tuple[int, int, int, int]]:
    if "salvage" in metrics:
        source = metrics["salvage"]
        audited = _count(source["audited"], "audited")
        keys = ("l0_retained", "l1_salvaged", "l2_salvaged", "gap_synth")
        added = tuple(_count(source[key], key) for key in keys)
    else:
        audited = _count(metrics["l0"]["audited"], "l0.audited")
        counts = _retained_records(records)
        added = tuple(counts[key] for key in ("pass_clean", "l1_fixed", "l2_salvaged", "gap_synth"))
    if audited < 1 or sum(added[:3]) > audited:
        raise ValueError("salvage requires a positive audit count and at most one tier per input")
    return audited, added


def _funnel(audited: int, added: tuple[int, int, int, int], caption: str) -> Figure:
    fig = _figure(
        "Asset retention through salvage",
        "Accepted assets by completed salvage tier, plus accepted synthetic assets",
        caption,
        height=5.3,
    )
    ax = fig.add_axes((0.235, 0.23, 0.68, 0.5))
    _axis(ax, dimension="x")
    colors = (NEUTRAL, TEAL, ORANGE, VIOLET)
    labels = ("L0  Audit pass", "L1  Texture-safe repair", "L2  Agent salvage", "Gap-Synth")
    cumulative = np.cumsum((0, *added))
    for stage in range(len(added)):
        for segment in range(stage + 1):
            ax.barh(stage, added[segment], left=cumulative[segment], height=0.48,
                    color=colors[segment], label=labels[segment] if stage == 3 else None)
        amount = cumulative[stage + 1]
        if stage == 3:
            label = f"{amount:,}  ·  {added[3]:,} synthetic"
        else:
            label = f"{amount:,}  ·  {amount / audited:.1%}"
        ax.annotate(label, (amount, stage), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    ax.axvline(audited, color=MUTED, ls=(0, (2, 3)), lw=1, zorder=0)
    ax.annotate(f"{audited:,} audited", (audited, 1), xycoords=ax.get_xaxis_transform(),
                xytext=(0, 9), textcoords="offset points", color=MUTED, ha="center", fontsize=9)
    ax.set_xlim(0, max(audited, cumulative[-1]) * 1.4)
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Assets included", labelpad=9, color=MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.08, -0.19), ncol=4,
              frameon=False, labelcolor=MUTED, fontsize=8.5, handlelength=1.1)
    return fig


def _ablation_data(results: dict) -> list[tuple[str, str, bool, list[float]]]:
    groups = results["groups"]
    if results.get("schema_version") == 1 and "metrics" not in results:
        columns = []
        for title, label, higher, path in _ABLATION_BENCHMARK_METRICS:
            values = []
            for group in RECIPE_KEYS:
                value = groups[group]
                for step in path:
                    value = value[step]
                value = _number(value, f"{group}.{'.'.join(path)}")
                if higher and value > 1:
                    raise ValueError(f"{group}.{path[-1]} must be in [0, 1]")
                values.append(value * 100 if higher else value)
            columns.append((title, label, higher, values))
        return columns
    columns = []
    for task, title in (("geometry", "3D reconstruction"), ("retrieval", "Cross-modal retrieval")):
        metric = results["metrics"][task]
        label = metric["label"]
        direction = metric["better"]
        if not isinstance(label, str) or not label.strip() or len(label) > 48:
            raise ValueError(f"{task} label must contain 1–48 characters")
        if direction not in {"higher", "lower"}:
            raise ValueError(f"{task} better must be higher or lower")
        values = [_number(groups[key][task], f"{key}.{task}") for key in RECIPE_KEYS]
        columns.append((title, label, direction == "higher", values))
    return columns


def _ablation(columns: list[tuple[str, str, bool, list[float]]], caption: str) -> Figure:
    full = len(columns) == 4
    fig = _figure(
        "Downstream ablation",
        "Four data recipes evaluated on geometry reconstruction and image–text retrieval",
        caption,
        width=10,
        height=8.1 if full else 5.1,
    )
    if full:
        fig.texts[0].set_y(0.958)
        fig.texts[1].set_y(0.896)
    maxima = {}
    for _, metric, _, values in columns:
        maxima[metric] = max(max(values), maxima.get(metric, 0))
    for index, (title, metric, higher, values) in enumerate(columns):
        x = (0.12, 0.59)[index % 2]
        y, height = ((0.52, 0.26), (0.12, 0.26))[index // 2] if full else (0.24, 0.42)
        ax = fig.add_axes((x, y, 0.34, height))
        _axis(ax, dimension="y")
        ax.set_title(title, color=INK, fontweight="bold", fontsize=12, pad=26, loc="left")
        direction = "↑" if higher else "↓"
        ax.set_ylabel(f"{metric} {direction}", color=MUTED, fontsize=10)
        ax.bar(range(4), values, color=(NEUTRAL, NEUTRAL, ORANGE, TEAL), width=0.53)
        ax.set_xticks(range(4), RECIPE_LABELS)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_ylim(0, maxima[metric] * 1.24 or 1)
        for bar, value in enumerate(values):
            ax.annotate(f"{value:.4g}", (bar, value), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
    return fig


def _read_json(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object in each metric file")
    return data


def generate_charts(
    prod_path: Path,
    ablation_path: Path,
    output_dir: Path,
    *,
    cold_start_path: Path | None = None,
    final_records: Path | None = None,
) -> tuple[Path, ...]:
    """Validate both inputs before rendering the three publication PNGs."""
    prod, ablation = _read_json(prod_path), _read_json(ablation_path)
    baseline = _read_json(cold_start_path) if cold_start_path is not None else None
    cold, fused = _throughput_data(prod, baseline)
    records = final_records or Path(prod_path).with_name("final_records.jsonl")
    audited, added = _funnel_data(prod, records)
    columns = _ablation_data(ablation)
    prod_caption, ablation_caption = _caption(prod), _caption(ablation)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True}):
        figures = (
            _throughput(cold, fused, prod_caption),
            _funnel(audited, added, prod_caption),
            _ablation(columns, ablation_caption),
        )
        with TemporaryDirectory(prefix=".charts-", dir=directory) as temp:
            for name, fig in zip(FIGURES, figures, strict=True):
                fig.savefig(Path(temp) / name, dpi=220, facecolor=WHITE)
            for name in FIGURES:
                (Path(temp) / name).replace(directory / name)
    return tuple(directory / name for name in FIGURES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prod-metrics", required=True, type=Path)
    parser.add_argument("--ablation-results", required=True, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--cold-start-metrics", type=Path, help="Matched cold-start production report")
    parser.add_argument("--final-records", type=Path, help="Override the adjacent final_records.jsonl")
    args = parser.parse_args()
    try:
        for path in generate_charts(
            args.prod_metrics, args.ablation_results, args.output_dir,
            cold_start_path=args.cold_start_metrics, final_records=args.final_records,
        ):
            print(path)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Chart generation failed: {error}\n")


if __name__ == "__main__":
    main()
