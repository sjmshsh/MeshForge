"""Draw the three v1.1 plates from portable, measured CDD replay data.

Reuses the v1 page geometry, text collision checks and metadata-free RGB export.
Coordinates in the layout are points from the top left. Camera crops, masks and
the quality-control wireframe use the original pixel grid. No smoothing is
applied to the 10 Hz samples. Intervals are paired parent-drive percentiles.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from PIL import Image

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
else:
    from generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read

DATA = DOCS / "benchmarks" / "v1_1"
ASSETS = DOCS / "assets" / "v1_1"
EVIDENCE = "61edec5b3c5682ad377d3c54"
CAMERA = "camera_front_wide_120fov"
TICKS = (5, 13, 18)
SIDES = [("A", TEAL, "o", "-"), ("B", RUST, "D", (0, (4, 2)))]
STROKE = [patheffects.withStroke(linewidth=2.3, foreground=INK)]


def axis(page, bounds, grid="x"):
    ax = page.fig.add_axes(page.area(*bounds))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=LINE, lw=0.8)
    return ax


def filmstrip(page, data, track, height, fps):
    rgb, masks = [np.asarray(Image.open(data / f"{name}.png")) for name in ("emergence", "masks")]
    page.text(30, 123, "A    Low roof", 17, TEAL, bold=True)
    page.text(296, 123, f"B    Tall roof  (+{height:.1f} m)", 17, RUST, bold=True)
    for i, tick in enumerate(TICKS):
        for j, (side, color, _, _) in enumerate(SIDES):
            x, y = 30 + 266 * j, 145 + 160 * i
            tile = np.s_[112 * i : 112 * (i + 1), 224 * j : 224 * (j + 1)]
            full, visible = (masks[tile][:, :, k] > 0 for k in (0, 1))
            row = track[tick][side]
            if full.sum() != row["amodal_area_px"] or visible.sum() != row["visible_area_px"]:
                raise ValueError("Figure mask disagrees with recorded pixel counts")
            ax = page.fig.add_axes(page.area(x, y, 254, 127))
            ax.set_axis_off()
            ax.imshow(rgb[tile], interpolation="bilinear")
            overlay = np.zeros((*visible.shape, 4))
            overlay[visible] = to_rgba("#ffcc38", 0.7)
            ax.imshow(overlay, interpolation="nearest")
            edge = ax.contour(full.astype(float), levels=[0.5], colors="white", linewidths=1.1)
            edge.set_path_effects(STROKE)
            page.text(x, y + 141, f"{tick / fps:.1f} s", 13, INK, bold=True)
            page.text(x + 252, y + 141, f"{row['visibility_ratio']:.2%}", 14, color, "right", True)


def timeline(page, track, result):
    page.text(581, 123, "Target visibility  v(t)", 17, bold=True)
    page.text(970, 123, "Time (s)", 13, MUTED, "right")
    ax = axis(page, (625, 151, 335, 152), "y")
    times = np.array([r["timestamp_ns"] for r in track]) * 1e-9
    ax.set_xlim(-0.04, times[-1] + 0.04)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.3], ["0", "0.5", "1", "1.5", "2", "2.3"])
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.axhline(0.5, lw=1.1, color=MUTED, ls=":")
    hits = page.fig.add_axes(page.area(625, 346, 335, 50))
    hits.set_xlim(ax.get_xlim())
    hits.set_ylim(-0.5, 1.5)
    hits.set_axis_off()
    for j, (side, color, marker, style) in enumerate(SIDES):
        events = result[side]
        values = [r[side]["visibility_ratio"] if r[side]["valid"] else np.nan for r in track]
        onset = events["t_vis"]
        k = np.flatnonzero(np.isclose(times, onset)).item()
        ax.plot(times, values, color=color, lw=2.7, ls=style)
        ax.vlines(onset, 0, values[k], colors=color, lw=1.3, ls=":")
        ax.plot(onset, values[k], marker=marker, ms=10, color=color, mec="white", zorder=4)
        page.text(605, 358 + j * 25, side, 14, color, "center", True)
        hits.vlines(times, 1 - j - 0.25, 1 - j + 0.25, colors=LINE, lw=2)
        hits.vlines(events["hit_times_s"], 1 - j - 0.32, 1 - j + 0.32, colors=color, lw=5)
        hits.plot(events["t_det"], 1 - j, marker=marker, ms=10, color=INK, mec="white")
    page.text(581, 417, "Ticks show FCOS hits. Dark markers show the first", 13, MUTED)
    page.text(581, 436, "of two consecutive hits at or after emergence.", 13, MUTED)
    page.rule(456, 581, 970)
    for x, name, color in [(787, "A", TEAL), (854, "B", RUST), (970, "B − A", INK)]:
        page.text(x, 479, name, 14, color, "right", True)
    for i, (key, label) in enumerate(
        [
            ("t_vis", r"Visibility  $t_{\rm vis}$"),
            ("t_det", r"Detection  $t_{\rm det}$"),
            ("lag", "Lag"),
        ]
    ):
        y = 512 + 39 * i
        page.text(581, y, label, 14)
        a, b = (result[side][key] for side in "AB")
        for x, v in [(787, a), (854, b)]:
            page.text(x, y, f"{v:.1f} s", 14, INK, "right")
        diff = round(1000 * (b - a))
        page.text(970, y, f"{diff:+d} ms" if diff else "0 ms", 15, INK, "right", True)


def control(page, data, fault):
    if (
        not fault["baseline_pass"]
        or fault["corrupted_pass"]
        or fault["corrupted_gates"]["projection"]
    ):
        raise ValueError("Expected an isolated projection failure")
    ax = page.fig.add_axes(page.area(30, 665, 300, 110))
    ax.imshow(Image.open(data / "control.png"), extent=(380, 680, 431, 321))
    ax.set_axis_off()
    for name, color, ls in [("reference", "white", "-"), ("corrupted", "#ff7657", "--")]:
        points = np.array(fault[name])
        for i in range(8):
            for bit in (1, 2, 4):
                if not i & bit:
                    ax.plot(
                        *points[[i, i + bit]].T, color=color, ls=ls, lw=1.35, path_effects=STROKE
                    )
    page.text(
        354, 680, "REJECTED    /    Projection control on a separate drive", 16, RUST, bold=True
    )
    offset, n = fault["injected_horizontal_offset_px"], fault["modified_views"]
    page.text(
        354, 711, f"The measured corners shifted {offset} px right in {n} left-camera views.", 14
    )
    page.text(354, 736, "White shows the reference. Dashes show the injected shift.", 14)
    before, after = (fault[f"{k}_pair_projection_p95_px"] for k in ("original", "corrupted"))
    page.text(
        354, 765, f"P95 error    {before:.4f} → {after:.4f} px       Limit    1 px", 15, bold=True
    )


def showcase(data, out):
    qc = read(data, "cdd_visibility_qc")
    pair = next(p for p in qc["pairs"] if p["pair_id"] == EVIDENCE)
    track = pair["tracks"][CAMERA]
    frozen = read(data, "frozen_detector_causal")
    result = next(p for p in frozen["pairs"] if p["pair_id"] == f"{EVIDENCE}.{CAMERA}")
    delay = round(1000 * result["delta_t_vis"])
    fps = qc["settings"]["fps"]
    p = Page(
        826,
        f"4D replay    /    Drive {pair['parent'][:8]}    /    Front wide    /    {fps} Hz",
        f"A taller roof delays emergence by {delay} ms in this view",
        "NVIDIA CDD geometry  ·  CC BY 4.0     /     MeshForge procedural vehicles and road"
        "     /     Poly Haven lighting  ·  CC0",
    )
    filmstrip(p, data, track, pair["height_delta_m"], fps)
    timeline(p, track, result)
    p.text(30, 630, "Gold marks visible pixels. White outlines the isolated target.", 13, MUTED)
    p.text(970, 630, "A solid, B dashed  ·  50% visibility threshold", 13, MUTED, "right")
    p.rule(649)
    control(p, data, qc["injected_control"])
    p.save(out, "counterfactual_4d_showcase")


def scaling_panel(page, scale):
    runs = scale["measurements"]
    gpus = [1, 4, 12, 16]
    series = [runs[f"persistent_{n}"] for n in gpus]
    page.text(30, 118, "(a)   Fixed workload on persistent workers", 18, bold=True)
    page.text(
        970,
        118,
        f"{series[0]['pairs']} pairs  ·  {series[0]['views']:,} bundles per run",
        14,
        MUTED,
        "right",
    )
    for j, (title, key, mult, limit, ticks, color) in enumerate(
        [
            ("Throughput  (bundles/s)", "bundles_per_second", 1, 20, [0, 5, 10, 15, 20], TEAL),
            ("Parallel efficiency  (%)", "efficiency", 100, 120, [0, 25, 50, 75, 100], BLUE),
        ]
    ):
        left = 30 + 330 * j
        page.text(left, 157, title, 15, color, bold=True)
        vals = [x[key] * mult for x in series]
        ax = axis(page, (left + 39, 180, 247, 143), "y")
        ax.set(xticks=gpus, yticks=ticks, xlim=(0, 17), ylim=(0, limit))
        ax.plot(gpus, vals, color=color, lw=2.5, marker="o" if not j else "D", ms=8, mec="white")
        for gpu, value in zip(gpus, vals, strict=True):
            x = left + 39 + 247 * gpu / 17
            text = f"{value:.2f}" + ("%" if j else "")
            page.text(
                x,
                323 - 143 * value / limit + (18 if j and gpu in (4, 16) else -20),
                text,
                12,
                color,
                "center",
                True,
            )
            page.fig.texts[-1].set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        page.text(left + 162, 365, "GPUs", 13, MUTED, "center")

    page.text(690, 157, "Persistent / cold throughput", 15, bold=True)
    for x, s in zip([745, 840, 965], ["GPUs", "Cold¹", "Ratio"]):
        page.text(x, 194, s, 13, MUTED, "right")
    page.rule(210, 690, 970)
    for j, (n, ratio) in enumerate(scale["persistent_speedup"].items()):
        cold = runs[f"cold_{n}"]["bundles_per_second"]
        for x, s in [(745, n), (840, f"{cold:.2f}"), (965, f"{ratio:.4f}×")]:
            page.text(x, 234 + j * 36, s, 16, INK, "right", x == 965)
    page.rule(291, 690, 970)
    page.text(690, 315, "¹ Bundles/s with a fresh process", 13, MUTED)
    page.text(690, 335, "for each pair. One run per setting", 13, MUTED)
    page.text(690, 355, "on separate hosts.", 13, MUTED)


def interval(ax, row, metric, factor, color, marker="o"):
    lo, hi = np.array(metric["ci95"]) * factor
    mid = metric["estimate"] * factor
    ax.plot([lo, hi], [row] * 2, color=color, lw=2.4, marker="|", ms=10, mew=1.6)
    ax.plot(mid, row, marker, ms=10, mec="white", color=color)
    return mid, lo, hi


def causal_panel(page, frozen):
    timing = frozen["timing_on_paired_emergence"]
    n, drives = timing["joint"], frozen["overall"]["parents"]
    page.rule(389)
    page.text(30, 420, "(b)   Frozen FCOS-ResNet50-FPN", 18, bold=True)
    page.text(
        970, 420, f"{n} paired onsets  ·  {drives} drives  ·  50% visibility", 14, MUTED, "right"
    )
    page.text(30, 461, "Raised minus original roof  (ms)", 15, bold=True)
    page.text(627, 461, "Mean  [95% CI]", 14, MUTED, "right")
    ax = axis(page, (168, 483, 277, 135))
    ax.set(xlim=(-8, 202), ylim=(2.5, -0.5), xticks=[0, 50, 100, 150, 200], yticks=[])
    ax.axvline(0, lw=1.1, color=MUTED)
    for j, (key, name, color, mark) in enumerate(
        [
            ("t_vis", r"Visibility  $\Delta t_{\rm vis}$", TEAL, "o"),
            ("lag", "Extra lag  Δlag", RUST, "D"),
            ("t_det", r"Detection  $\Delta t_{\rm det}$", BLUE, "s"),
        ]
    ):
        mid, lo, hi = interval(ax, j, timing[f"joint_delta_{key}_s"], 1000, color, mark)
        y = 505.5 + j * 45
        page.text(30, y, name, 14, color, bold=True)
        page.text(627, y, f"{mid:+.1f}  [{lo:.0f}, {hi:.1f}]", 14, INK, "right", True)
    page.text(690, 461, "Individual events  (ms)", 15, bold=True)
    for x, label in zip([759, 866, 963], [r"$\Delta t_{\rm vis}$", "Δlag", "Count"]):
        page.text(x, 491, label, 13, MUTED, "right")
    page.rule(506, 690, 970)
    counts = Counter(
        (round(1000 * row["delta_t_vis"]), round(1000 * row["delta_lag"]))
        for row in frozen["pairs"]
    )
    for i, ((vis, lag), count) in enumerate(sorted(counts.items())):
        y = 525 + i * 32
        page.text(759, y, vis, 15, TEAL, "right")
        page.text(866, y, lag, 15, RUST, "right", bool(lag))
        page.text(963, y, count, 15, INK, "right", True)
    page.band(664, 40)
    page.text(
        500,
        684,
        "Only one event added detector lag. Nine events had no change in either timing measure.",
        15,
        INK,
        "center",
        True,
    )


def scaling(data, out):
    p = Page(
        751,
        "4D replay    /    NVIDIA CDD    /    Cycles OptiX",
        "Rendering throughput and paired detection delay",
        "Timing intervals use 1,000 paired bootstrap draws by drive. Lag is detection time minus visibility onset.",
    )
    scaling_panel(p, read(data, "scaling_4d_16gpu"))
    causal_panel(p, read(data, "frozen_detector_causal"))
    p.save(out, "scaling_and_causal_lag_4d")


def four_arm(data, out):
    study = read(data, "four_arm_eval")
    budget = study["budget"]
    seeds = ", ".join(map(str, study["seeds"]))
    p = Page(
        664,
        "4D replay    /    FCOS head training    /    NVIDIA CDD",
        "All four arms tie on recall within 0.5 seconds",
        "Whiskers and brackets show paired 95% bootstrap intervals by drive. Percentage-point differences use unrounded rates.",
    )
    trials = study["runs"][study["arm_names"][0]]
    steps = trials[0]["training"]["steps"]
    test = study["split"]
    p.text(30, 117, f"{budget['frames']} frames  ·  {steps} updates  ·  Seeds {seeds}", 14)
    p.text(
        970,
        117,
        f"{test['counts']['test']} test drives  ·  {len(test['subsets']['test'])} pairs  ·  3 cameras",
        14,
        MUTED,
        "right",
    )
    p.rule(142)
    p.text(30, 173, "Training arm", 15, bold=True)
    for x, title, note, color in [
        (382, "0.5 s recall", "Overall   /   Hard", INK),
        (601, "Visible-frame recall", "Target hits (%)", TEAL),
        (861, "False positives", "Per test frame", RUST),
    ]:
        p.text(x, 162, title, 15, color, "center", True)
        p.text(x, 184, note, 13, MUTED, "center")

    visible = axis(p, (499, 203, 149, 196))
    fp = axis(p, (756, 203, 129, 196))
    visible.set(xlim=(60, 100), xticks=[60, 70, 80, 90, 100], ylim=(3.5, -0.5), yticks=[])
    fp.set(xlim=(0, 0.8), xticks=[0, 0.4, 0.8], ylim=(3.5, -0.5), yticks=[])
    for i, arm in enumerate(study["arm_names"]):
        row = study["aggregate"][arm]["all_tracks"]["both_sides"]
        y = 227.5 + 49 * i
        p.text(30, y, "ABCD"[i], 16, bold=True)
        p.text(56, y, arm, 13.2)
        overall = row["recall_05s_paired_onsets"]["estimate"]
        hard = row["hard_recall_05s_paired_onsets"]["estimate"]
        p.text(382, y, f"{overall:.0%}   /   {hard:.0%}", 14, INK, "center")
        recall, _, _ = interval(visible, i, row["visible_target_frame_recall"], 100, TEAL)
        rate, _, _ = interval(fp, i, row["fp_per_frame"], 1, RUST, "D")
        p.text(716, y, f"{recall:.2f}", 14, TEAL, "right", True)
        p.text(970, y, f"{rate:.5f}", 14, RUST, "right", True)
    p.rule(437)
    p.text(30, 467, "Targeted minus diverse random swaps  (D − C)", 17, bold=True)
    delta = study["contrasts"]["D-C"]
    metrics = delta["all_tracks"]["both_sides"]
    for x, name, metric, factor, fmt, unit, color in [
        (
            30,
            "Visible-frame recall",
            metrics["visible_target_frame_recall"],
            100,
            ".2f",
            " pp",
            TEAL,
        ),
        (366, "False positives per frame", metrics["fp_per_frame"], 1, ".5f", "", RUST),
        (
            754,
            "Change in paired lag",
            delta["effect"]["overall"]["delta_lag"],
            1000,
            ".1f",
            " ms",
            BLUE,
        ),
    ]:
        p.text(x, 501, name, 14, MUTED)
        v = metric["estimate"] * factor
        lo, hi = np.array(metric["ci95"]) * factor
        label = f"{v:+{fmt}}{unit}  [{lo:{fmt}}, {hi:{fmt}}]".replace("-", "−")
        p.text(x, 531, label, 16, color, bold=True)

    p.band(563, 59)
    p.text(
        500,
        581,
        "Only three test drives had paired onsets. Just one qualified for the hard slice.",
        15,
        INK,
        "center",
        True,
    )
    p.text(
        500,
        604,
        "The interval for visible-frame recall gain includes zero. Targeting also raised false positives.",
        14,
        INK,
        "center",
    )
    p.save(out, "four_arm_4d_eval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for draw in (showcase, scaling, four_arm):
        draw(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
