"""Regenerate the six v1 plates from the portable benchmark extracts.

Each tile is a recorded view or projection. Columns within a comparison use
the same scale. Each downstream mark is one arm's seed mean and sample SD on
the named slice, with a common horizontal scale per metric. Timeline bars use
actual launch offsets and wall times. Each tier series has its own distance
scale and cohort. The layout uses points from the upper left on a 1000 pt page.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import fmean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from PIL.PngImagePlugin import PngInfo

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, LINE, PALE = "#142f43", "#516577", "#ced9df", "#f0f5f7"
TEAL, BLUE, RUST = "#00756d", "#525a9e", "#ac4f24"
WIDTH = 1000


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


class Page:
    def __init__(self, height, topic, title, note):
        self.h = height
        self.fig = Figure(figsize=(WIDTH / 72, height / 72), dpi=144, facecolor="white")
        FigureCanvasAgg(self.fig)
        self.text(30, 29, "MESHFORGE     /     " + topic.upper(), 13, TEAL, bold=True)
        self.text(30, 64, title, 25, bold=True)
        self.rule(89)
        self.text(500, height - 21, note, 13, MUTED, "center")

    def text(self, x, y, value, size=15, color=INK, align="left", bold=False):
        self.fig.text(
            x / WIDTH,
            1 - y / self.h,
            str(value),
            va="center",
            ha=align,
            family="DejaVu Sans",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def rule(self, y, x=30, end=970):
        self.fig.add_artist(
            Line2D([x / WIDTH, end / WIDTH], [1 - y / self.h] * 2, color=LINE, lw=1)
        )

    def area(self, x, y, w, h):
        return [x / WIDTH, 1 - (y + h) / self.h, w / WIDTH, h / self.h]

    def band(self, y, height=33):
        self.fig.add_artist(
            Rectangle(
                (0.03, 1 - (y + height) / self.h),
                0.94,
                height / self.h,
                facecolor=PALE,
                edgecolor="none",
                zorder=-1,
            )
        )

    def tiles(self, folder, name, cols, rows, x, y, width, gap=8, row_gap=8, order=None):
        with Image.open(folder / f"{name}.png") as image:
            w, h = image.width // cols, image.height // rows
            if image.size != (w * cols, h * rows):
                raise ValueError(f"Invalid tile grid for {name}")
            for r in range(rows):
                for c, index in enumerate(order if order is not None else range(cols)):
                    crop = image.crop((index * w, r * h, (index + 1) * w, (r + 1) * h))
                    height = width * h / w
                    ax = self.fig.add_axes(
                        self.area(x + c * (width + gap), y + r * (height + row_gap), width, height)
                    )
                    ax.imshow(crop, interpolation="lanczos")
                    ax.set_axis_off()

    def save(self, folder, name):
        for ax in self.fig.axes:
            if not ax.axison:
                ax.set(xticks=[], yticks=[])
        self.fig.canvas.draw()
        canvas = self.fig.canvas
        labels = self.fig.texts + [
            t
            for ax in self.fig.axes
            if ax.axison
            for t in ax.get_xticklabels() + ax.get_yticklabels()
        ]
        boxes = [
            (t.get_text(), t.get_window_extent(canvas.get_renderer()))
            for t in labels
            if t.get_visible() and t.get_text()
        ]
        for label, box in boxes:
            if not (self.fig.bbox.contains(*box.min) and self.fig.bbox.contains(*box.max)):
                raise ValueError(f"{name} clips {label!r}")
        for (a, left), (b, right) in combinations(boxes, 2):
            if left.overlaps(right):
                raise ValueError(f"{name} overlaps {a!r} and {b!r}")
        image = Image.frombytes("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert(
            "RGB"
        )
        path = folder / f"{name}.png"
        image.save(path, pnginfo=PngInfo(), optimize=True)
        if path.stat().st_size >= 1_500_000:
            raise ValueError(f"{path} exceeds the figure size budget")
        print(path.name, image.size, path.stat().st_size)


def bake(data, out):
    p = Page(
        815,
        "Geometry    /    Objaverse",
        "Watertight remeshing with texture transfer",
        "Selected passing bakes  ·  Four-view mean fidelity  ·  G-buffer shown for the dragon",
    )
    for x, label in zip([153, 407, 661], ["Original", "Blind remesh", "L1B + PBR rebake"]):
        p.text(x, 114, label, 16, TEAL if x == 661 else INK, "center", True)
    p.text(804, 114, "GLB readback", 16, bold=True)
    p.tiles(data, "bakes", 3, 3, 30, 134, 246, row_gap=9)
    for row, (label, obj) in enumerate(
        zip(
            ["Stuffed dragon", "Sneakers", "Forklift"], read(data, "examples")["bakes"], strict=True
        )
    ):
        y = 161 + row * 152
        p.text(804, y, label, 17, bold=True)
        edges = f"{obj['open_edges']} → {obj['export_open_edges']} open edges"
        p.text(804, y + 29, edges, 14, MUTED)
        p.text(804, y + 56, f"{obj['psnr_vs_pre']:.2f} dB PSNR", 15, TEAL, bold=True)
        p.text(804, y + 82, f"{obj['ssim_vs_pre']:.4f} SSIM", 15, TEAL, bold=True)
    p.rule(598)
    for col, name in enumerate(
        ["RGB", "Albedo", "Normal", "Depth", "Roughness", "Metallic", "Mask"]
    ):
        p.text(94 + 135 * col, 623, name, 15, INK, "center", True)
    p.tiles(data, "passes", 7, 1, 30, 643, 128, gap=7)
    p.save(out, "l1b_watertight_bake")


def parts(data, out):
    p = Page(
        894,
        "Annotation    /    Objaverse",
        "From six camera views to one set of face labels",
        "Colors identify regions within an object. Qwen2.5-VL names and materials are predictions.",
    )
    for col, title in enumerate(["RGB", "SAM2 masks", "3D projection", "Part IDs"]):
        p.text(115 + 178 * col, 116, title, 15, INK, "center", True)
    p.tiles(data, "masks", 4, 2, 30, 137, 170, row_gap=13)
    p.text(754, 116, "Part / material", 15, TEAL, bold=True)
    for row, names in enumerate(read(data, "examples")["parts"]):
        y = 151 + 155 * row
        p.text(754, y, ["Office chair", "Hammer"][row], 16, bold=True)
        for n, item in enumerate(names):
            p.text(
                754,
                y + 26 + 22 * n,
                f"{item['part_id']}   {item['label']} / {item['material']}",
                14,
            )
    p.rule(452)
    for col, title in enumerate(["View A", "Projected IDs", "View B", "Projected IDs"]):
        p.text(115 + 178 * col, 476, title, 15, INK, "center", True)
    p.text(754, 476, "Across views", 15, TEAL, bold=True)
    p.tiles(data, "parts", 4, 2, 30, 496, 170)
    for row, label in enumerate(["Microscope", "Parasol"]):
        p.text(754, 563 + row * 178, label, 17, bold=True)
        p.text(754, 592 + row * 178, "Same mesh and IDs", 14, MUTED)
        p.text(754, 616 + row * 178, "Camera 4 → 0", 14, MUTED)
    p.save(out, "sam2_3d_part_seg")


def generation(data, out):
    p = Page(
        920,
        "Synthesis    /    Selected production outputs",
        "Image-conditioned meshes and code-generated geometry",
        "The left branch projects a single reference. The right branch shows both rounds before winner selection.",
    )
    for x, label in [(30, "SDXL-Turbo + Hunyuan3D-2mini"), (516, "Open-vocabulary Blender agent")]:
        p.text(x, 117, label, 18, TEAL if x == 30 else BLUE, bold=True)
    for col, title in enumerate(
        ["Reference", "Raw shape", "Purified", "Round 1", "Round 2", "R2 alternate"]
    ):
        x = (30 if col < 3 else 516) + 73 + (col % 3) * 154
        p.text(x, 148, title, 15, INK, "center", True)
    for x, name, order in [(30, "bootstrap", [0, 1, 2]), (516, "pcg", [0, 2, 3])]:
        p.tiles(data, name, 4, 4, x, 169, 146, row_gap=33, order=order)
    for n, labels in enumerate(
        zip(
            ["Fire hydrant", "Succulent planter", "Bison statuette", "Model train"],
            ["Fountain", "Luggage cart", "Gazebo", "Oil lantern"],
        )
    ):
        for x, label in zip([257, 743], labels):
            p.text(x, 329 + 179 * n, label, 14, INK, "center", True)
    p.save(out, "gen3d_and_agent_pcg")


def simulation(data, out):
    pilot = read(data, "benchmark_w3")["sim2real"]
    production = read(data, "sim2real_v1_metrics")
    p = Page(
        759,
        "Sim2Real    /    Render-to-render distances",
        "The last rendering step moves the two metrics apart",
        "Pilot examples above. Compare tiers within a cohort. Each curve has its own vertical scale.",
    )
    for n, label in enumerate(
        ["Tier 0   /   Unlit", "Tier 1   /   PBR + HDRI", "Tier 2   /   Shadow + ISP"]
    ):
        p.text(180 + 320 * n, 117, label, 16, INK, "center", True)
    # Pair two objects per tier without changing the within-object order.
    with Image.open(data / "tiers.png") as source:
        size = source.width // 3
        for tier in range(3):
            for row in range(2):
                x, y = tier * size, row * size
                ax = p.fig.add_axes(p.area(30 + 320 * tier + 152 * row, 140, 148, 148))
                ax.imshow(source.crop((x, y, x + size, y + size)), interpolation="lanczos")
                ax.set_axis_off()
    for group, (name, run) in enumerate([("Pilot", pilot), ("Production", production)]):
        top = 309 + group * 207
        p.band(top, 35)
        p.text(42, top + 17, name, 16, bold=True)
        p.text(
            956,
            top + 17,
            f"{run['synthetic_count']} synthetic assets  /  {run['real_count']} reference renders",
            15,
            MUTED,
            "right",
        )
        for col, (key, title, color) in enumerate(
            [("cmmd", "SigLIP CMMD ↓", TEAL), ("dinov2_fid", "DINOv2-FID ↓", BLUE)]
        ):
            x = 30 + col * 487
            p.text(x, top + 60, title, 15, color, bold=True)
            axis = p.fig.add_axes(p.area(x + 62, top + 98, 328, 60))
            values = [t[key] for t in run["tiers"]]
            axis.set(xlim=(0, 2))
            axis.set_ylim(min(values), max(values))
            axis.plot([0, 1, 2], values, "o-", color=color, lw=2.4, ms=8, clip_on=False)
            axis.set_axis_off()
            for tier, val in enumerate(values):
                y = top + 158 - 60 * (val - min(values)) / (max(values) - min(values))
                text = f"{val:.6f}" if not col else f"{val:,.2f}"
                p.text(
                    x + 62 + tier * 164,
                    y - (29 if tier == 1 else 18),
                    text,
                    15,
                    color,
                    "center",
                    val == min(values),
                )
                p.text(x + 62 + tier * 164, top + 182, f"Tier {tier}", 14, MUTED, "center")
    p.save(out, "sim2real_tiers_chart")


def check_seeds(study):
    seeds = [str(s) for s in study["protocol"]["seeds"]]
    for arm in study["arms"].values():
        if (
            set(arm["per_seed"]) != set(seeds)
            or arm["n"] != study["protocol"]["training"]["examples"]
        ):
            raise ValueError("Mismatched seeds or budgets")
        for split, entries in arm["summary"].items():
            for key, stats in entries.items():
                values = [arm["per_seed"][s][split][key] for s in seeds]
                for expected, actual in [
                    (stats["mean"], fmean(values)),
                    (stats["std"], stdev(values)),
                ]:
                    if not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-14):
                        raise ValueError(f"Invalid aggregate for {key} on {split}")


def downstream(data, out):
    studies = [read(data, name) for name in ("ablation_5way", "mixture_sweep", "flywheel_2round")]
    for study in studies:
        check_seeds(study)
    proto = studies[0]["protocol"]
    budget = proto["training"]["examples"]
    seed_text = ", ".join(map(str, proto["seeds"]))
    p = Page(
        861,
        "Downstream    /    Frozen encoders",
        "Depth and retrieval favor different training mixtures",
        f"Mean ± sample SD across seeds {seed_text}  ·  {budget} assets per arm  ·  Bold diamonds mark best means per panel",
    )
    metrics = [
        ("depth_absrel", "AbsRel ↓", 1, (0.054, 0.087), [0.06, 0.08], 5),
        ("normal_mean_angular_error_deg", "Normal error (°) ↓", 1, (18.6, 22.5), [19, 22], 2),
        ("text_to_3d_r1", "Text → 3D R@1 (%) ↑", 100, (12, 62), [20, 55], 2),
        ("3d_to_text_r1", "3D → text R@1 (%) ↑", 100, (12, 62), [20, 55], 2),
    ]
    for j, (_, title, *_) in enumerate(metrics):
        p.text(250 + j * 206, 115, title, 14, INK, "center", True)
    panels = [
        ("(a)   Five-way ablation", ["Raw", "Drop only", "L1A", "L1B", "Full (30%)"], "overall"),
        ("(b)   Generated share", ["0%", "15%", "30%", "50%"], "overall"),
        ("(c)   Hard-example mining", ["R1  Real", "R2  Random", "R2  Targeted"], "hard_bucket"),
    ]
    top = 139
    names = ["raw", "drop_only", "l1a_curated", "l1b_watertight_baked", "meshforge_v1_full"]
    orders = [
        names,
        ["mix_0", "mix_15", "mix_30", "mix_50"],
        ["mix_0", "random_add", "targeted_add"],
    ]
    for study, (title, labels, split), order in zip(studies, panels, orders, strict=True):
        rows = [study["arms"][key]["summary"][split] for key in order]
        p.band(top)
        p.text(42, top + 16, title, 16, bold=True)
        scope = "hard-profile" if split == "hard_bucket" else "overall"
        count = study["protocol"]["slice_counts"][split]
        p.text(955, top + 16, f"{count} {scope} queries", 14, MUTED, "right")
        y0 = top + 55
        dy = 36
        for row, label in enumerate(labels):
            p.text(32, y0 + row * dy, label, 14, INK, bold=True)
        for j, (key, _, factor, limits, ticks, precision) in enumerate(metrics):
            x = 160 + j * 206
            axis = p.fig.add_axes(p.area(x, y0 - dy / 2, 112, dy * len(rows)))
            axis.set_xlim(*limits)
            axis.set_ylim(len(rows) - 0.5, -0.5)
            axis.set_yticks([])
            axis.set_xticks(ticks)
            axis.tick_params(axis="x", length=0, colors=MUTED, labelsize=12, pad=1)
            axis.spines[:].set_visible(False)
            axis.grid(axis="x", color=LINE, ls=":", lw=1)
            means = [v[key]["mean"] * factor for v in rows]
            best = (min if factor == 1 else max)(means)
            for row, value in enumerate(means):
                std = rows[row][key]["std"] * factor
                if not limits[0] <= value - std <= value + std <= limits[1]:
                    raise ValueError(f"Range clips {key}")
                win = math.isclose(value, best)
                color = (TEAL if j < 2 else BLUE) if win else MUTED
                axis.errorbar(
                    value,
                    row,
                    xerr=std,
                    color=color,
                    fmt="D" if win else "o",
                    capsize=4,
                    capthick=1.4,
                    lw=2 if win else 1.4,
                    ms=8 if win else 6,
                )
                p.text(x + 190, y0 + row * dy, f"{value:.{precision}f}", 14, color, "right", win)
        top += dy * len(rows) + 85
    p.save(out, "downstream_ablation_mixture_flywheel")


def production(data, out):
    run = read(data, "prod_v1_metrics")
    runtime, real, release = run["runtime"], run["real"], run["release"]
    pipeline = run["timing"]["pipeline"]
    minutes, seconds = divmod(round(pipeline["wall_s"]), 60)
    p = Page(
        873,
        f"Production    /    {runtime['host_count']} nodes    /    {runtime['gpu_count']} GPUs",
        f"{real['input']:,} real inputs + {run['gen3d']['n'] + run['pcg']['attempted']} prompts"
        f" → {release['records']:,} rows in {minutes}m {seconds}s",
        "Bars span first launch to final exit. Concurrent stages overlap. Real and prompt failures are counted separately.",
    )
    cols = [315, 458, 604, 760, 946]
    for x, text in zip(cols, ["Inputs", "Scored", "Unique", "Accepted", "Rejected"]):
        p.text(x, 115, text, 15, MUTED, "right", True)
    inputs = {
        **real["input_datasets"],
        "gen3d_bootstrap": run["gen3d"]["n"],
        "agent_pcg": run["pcg"]["attempted"],
    }
    scored = {
        **real["rendered_datasets"],
        "gen3d_bootstrap": run["gen3d"]["n"],
        "agent_pcg": run["pcg"]["n"],
    }
    rows = []
    for key in ["objaverse", "gso", "gen3d_bootstrap", "agent_pcg"]:
        unique = release["by_dataset"][key]
        accepted = release["passed_by_dataset"][key]
        rows.append([inputs[key], scored[key], unique, accepted, unique - accepted])
    rows.append([sum(col) for col in zip(*rows)])
    if rows[-1][1:4] != [release["all"], release["records"], release["accepted"]]:
        raise ValueError("Production totals do not reconcile")
    p.band(263, 37)
    for idx, label in enumerate(
        ["Objaverse", "Google Scanned Objects", "Gen3D", "Agent PCG", "Total"]
    ):
        y = 145 + 34 * idx
        p.text(41, y, label, 15, bold=idx == 4)
        for j, (x, v) in enumerate(zip(cols, rows[idx])):
            p.text(x, y, f"{v:,}", 16, TEAL if j == 3 else INK, "right", idx == 4 or j == 3)
    p.text(
        32,
        325,
        f"{real['recovered']} recovered on retry   ·   {real['quarantined']} real inputs quarantined"
        f"   ·   {run['pcg']['failed']} failed prompts   ·   {release['duplicates']} duplicates removed",
        15,
        RUST,
        bold=True,
    )
    p.rule(353)
    p.text(32, 381, "Stage timeline", 18, bold=True)
    p.text(535, 381, "Elapsed minutes", 14, MUTED, "center", True)
    p.text(958, 381, "Wall seconds", 14, MUTED, "right", True)
    stages = [
        ("real_including_bake", "Real geometry", TEAL),
        ("generation", "Gen3D + cleanup", BLUE),
        ("surgery", "L2 surgery", TEAL),
        ("bake", "L1B bake", TEAL),
        ("pcg", "Agent PCG", BLUE),
        ("parts", "Parts + labels", TEAL),
        ("raw", "Raw baseline", TEAL),
        ("real_annotation", "Real curation", TEAL),
        ("pcgbake", "PCG bake", BLUE),
        ("benchmark", "Tier benchmark", MUTED),
        ("ann_synth", "Synthetic curation", BLUE),
        ("publication", "Publication", MUTED),
    ]
    start = datetime.fromisoformat(pipeline["start_utc"])
    axis = p.fig.add_axes(p.area(215, 404, 636, 396))
    axis.set_xlim(0, pipeline["wall_s"] / 60)
    axis.set_ylim(len(stages) - 0.5, -0.5)
    axis.set_yticks([])
    axis.set_xticks(range(0, minutes + 1, 5))
    axis.spines[:].set_visible(False)
    axis.tick_params(axis="x", length=0, colors=MUTED, labelsize=13)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=LINE, ls=":")
    bars = []
    for i, (key, label, color) in enumerate(stages):
        stage = run["timing"].get(key) or run["stages"][key]
        launch = datetime.fromisoformat(stage.get("start_utc") or stage["launch_utc"])
        offset = (launch - start).total_seconds()
        bars.append((offset / 60, stage["wall_s"] / 60, color))
        p.text(32, 420.5 + 33 * i, label, 15, color)
        p.text(958, 420.5 + 33 * i, f"{stage['wall_s']:,.3f}", 15, INK, "right")
    starts, widths, colors = zip(*bars)
    axis.barh(range(len(bars)), widths, left=starts, height=0.5, color=colors)
    p.save(out, "prod_16gpu_funnel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DOCS / "benchmarks" / "v1")
    parser.add_argument("--output-dir", type=Path, default=DOCS / "assets" / "v1")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for draw in (bake, parts, generation, simulation, downstream, production):
        draw(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
