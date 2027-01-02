"""Build the four driving plates offline from aggregate JSON and RGB panel strips.

The strips preserve the measured side projections and synchronized camera crops.
No detector, renderer, external fonts or source dataset is needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
    from .generate_v12_figures import block, interval, interval_axis
    from .generate_v13_figures import labels
else:
    from generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
    from generate_v12_figures import block, interval, interval_axis
    from generate_v13_figures import labels

DATA = DOCS / "benchmarks" / "v1_5"
ASSETS = DOCS / "assets" / "v1_5"
CREDIT = "NVIDIA CDD  ·  b405b5de  ·  CC BY 4.0"


def gaussians():
    data = read(DATA, "3dgs_curation")
    summary, gate = data["summary"], data["method"]["gate"]
    p = Page(
        660,
        "01    /    Gaussian repair    /    Procedural assets",
        f"{summary['delivered_grounded']} clouds grounded, "
        f"{summary['delivered_at_target']} resized to target",
        f"{summary['unchanged_controls']} unchanged controls    ·    "
        f"All {summary['rejected_shrink_probes']} shrink probes rejected    ·    "
        f"At least {gate['minimum_volume_ratio']:.0%} box volume required",
    )
    p.text(30, 117, "Before repair", 17, RUST, bold=True)
    p.text(490, 117, "Side projection", 14, MUTED, "right")
    p.text(510, 117, "After pruning, resizing and grounding", 17, TEAL, bold=True)
    p.tiles(DATA, "car_projection", 2, 1, 30, 139, 460, gap=20)
    p.rule(384)
    p.text(30, 412, "First resize proposal", 17, bold=True)
    cutoff = gate["minimum_per_view_iou"]
    p.text(478, 412, f"Weakest of three views    /    IoU ≥ {cutoff}", 14, MUTED, "center")
    p.text(833, 412, "Accepted", 14, MUTED, "right", True)
    p.text(970, 412, "Retried", 14, MUTED, "right", True)
    ax = p.fig.add_axes(p.area(160, 435, 605, 149))
    ax.set(xlim=(0.835, 1.005), xticks=np.arange(0.84, 1.01, 0.04), yticks=[], ylim=(4, 0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=13, colors=MUTED, pad=5)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.axvline(cutoff, color=INK, lw=1.5)
    for i, (name, family) in enumerate(data["by_family"].items()):
        scores = np.array(family["minimum_iou_by_seed"])
        accepted, n = family["first_pass_accepted"], family["defect_cases"]
        y = 435 + (i + 0.5) * 149 / 4
        color = TEAL if accepted == n else RUST
        p.text(30, y, name.title(), 16, bold=True)
        p.text(833, y, f"{accepted} / {n}", 16, color, "right", True)
        p.text(970, y, family["prune_and_ground_retries"], 16, color, "right", True)
        # Rank within each family spreads nearby points without changing the IoU axis.
        ax.hlines(i + 0.5, 0.84, 1, color=LINE, lw=0.8)
        ax.scatter(
            np.sort(scores),
            i + 0.5 + np.linspace(-0.35, 0.35, n),
            s=33,
            c=color,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
    p.rule(618)
    return p


def hazards():
    data = read(DATA, "cornercase_conditioning")
    detector = data["detector"]
    a, b = detector["hazard_pooled"], detector["control_pooled"]
    p = Page(
        805,
        f"02    /    Road hazards    /    {data['clip_count']} clips    /    Frozen FCOS",
        f"FCOS missed {a['misses']} hazards and {b['misses']} cars in {a['eligible']} paired views",
        f"{CREDIT}    ·    MeshForge geometry and renders    ·    Poly Haven light, CC0",
    )
    width, gap, x0, row_gap = 144, 6, 226, 10
    h = width * 236 / 390
    p.text(30, 115, "Misses per family", 15, bold=True)
    for i, label in enumerate(("RGB", "Depth", "Map + boxes", "Visible mask", "Occupancy")):
        p.text(x0 + (width + gap) * i + width / 2, 115, label, 15, INK, "center", True)
    p.tiles(DATA, "hazard_views", 5, 6, x0, 139, width, gap=gap, row_gap=row_gap)
    names = (
        "Fallen tire",
        "Cargo box",
        "Work zone",
        "Open door",
        "Flatbed truck",
        "Cargo tricycle",
    )
    for i, (tile, name) in enumerate(zip(data["tiles"], names, strict=True)):
        row = detector["by_family"][tile["family"]]
        y = 139 + (h + row_gap) * i
        p.text(30, y + 16, name, 16, bold=True)
        for j, (key, label, color) in enumerate(
            (("hazard", "Hazard", RUST), ("paired_car", "Car", TEAL))
        ):
            info = row[key]
            p.text(30, y + 45 + 24 * j, label, 14, color)
            p.text(
                204,
                y + 45 + 24 * j,
                f"{info['misses']} / {info['eligible']}",
                14,
                color,
                "right",
                True,
            )
        if i < 5:
            p.rule(y + h + row_gap / 2, 30, 204)
    p.rule(728)
    p.text(30, 752, "Aligned crops at 0.2 s", 14, bold=True)
    p.text(500, 752, "Depth from 2 m (yellow) to 40 m (navy)", 14, MUTED, "center")
    p.text(970, 752, "Orange voxels mark the hazard", 14, MUTED, "right")
    return p


def replay():
    data = read(DATA, "closedloop_eval")
    frozen, train = data["frozen"], data["training"]
    p = Page(
        659,
        "03    /    Kinematic replay    /    Fixed camera inputs",
        "A taller roof delayed detection and narrowed the gap",
        f"{CREDIT}    ·    MeshForge roof intervention    ·    95% intervals resample drives",
    )
    p.text(30, 118, "Frozen FCOS", 18, bold=True)
    p.text(970, 118, "Change in time, raised roof minus original roof", 15, MUTED, "right")
    labels(p, 150, [30, 320, 560, 795, 970], ["Event", "Drives", "Change (ms)", "Mean", "95% CI"])
    ax = interval_axis(p, 360, 170, 345, 161, [-100, -50, 0, 50, 100])
    for i, (label, key) in enumerate(
        (
            ("Visibility onset", "t_vis_ms"),
            ("Capped detection lag", "truncated_lag_ms"),
            ("First emergency brake", "t_brake_ms"),
            ("Brake time with cap", "restricted_brake_ms"),
        )
    ):
        metric = frozen["overall"]["metrics"][key]
        y = 190 + 40 * i
        p.text(30, y, label, 15, bold=True)
        p.text(320, y, metric["drives"], 15, MUTED, "right")
        interval(p, ax, y, metric["delta"]["estimate"], metric["delta"]["ci95"], TEAL, 1)
    p.rule(370)
    p.text(30, 398, "Held-out drives", 18, bold=True)
    p.text(970, 398, "Minimum gap loss, original roof minus raised roof", 15, MUTED, "right")
    labels(
        p, 430, [30, 320, 570, 795, 970], ["Training", "Drives", "Gap loss (cm)", "Mean", "95% CI"]
    )
    ax = interval_axis(p, 360, 447, 345, 147, [-20, 0, 20, 40, 60])
    test = frozen["test"]["metrics"]
    rows = [test, *(train["arms"][arm]["test"] for arm in train["arm_names"])]
    names = [
        "Frozen FCOS",
        "Original replay",
        "Clean random swaps",
        "Diverse random swaps",
        "Gap-targeted swaps",
    ]
    for i, (name, metrics) in enumerate(zip(names, rows, strict=True)):
        gap = metrics["min_headway_m"]
        loss = -100 * gap["delta"]["estimate"]
        bounds = [-100 * x for x in reversed(gap["delta"]["ci95"])]
        y = 461 + 29 * i
        p.text(30, y, name, 15, bold=True)
        p.text(320, y, gap["drives"], 15, MUTED, "right")
        interval(p, ax, y, loss, bounds, RUST if i == 0 else BLUE, 1)
    p.rule(623)
    return p


def quality():
    data = read(DATA, "worldmodel_qc")
    cal, recipe = data["calibration"], data["recipe"]
    diag, mode = cal["diagnostics"], cal["modes"]
    n = cal["negative_controls"]
    p = Page(
        638,
        f"04    /    Multi-view clip quality    /    {n} calibration drives",
        "Clock and overlap checks catch what similarity misses",
        f"{CREDIT}    ·    Procedural daylight views    ·    Calibration reuses the same drives",
    )
    p.text(30, 118, "Injected faults", 18, bold=True)
    p.text(970, 118, f"Each colored square counts one detection out of {n}", 14, MUTED, "right")
    rows = [
        ("One-frame skew", "Reprojection alone", diag["geometric_hits_1frame"], RUST),
        ("", "Timestamp check", cal["variants"]["timestamp_desync_1"]["tp"], TEAL),
        ("50% overlap", "Whole clip only", diag["whole_clip_only_hits"], RUST),
        ("", "With half windows", diag["ann_only_hits"], BLUE),
        ("", "Drive and time", mode["sliding_window_duplicate"]["tp"], TEAL),
    ]
    for i, (fault, method, hits, color) in enumerate(rows):
        y = 162 + i * 36 + (15 if i > 1 else 0)
        p.text(30, y, fault, 15, bold=True)
        p.text(207, y, method, 15)
        for j in range(n):
            block(p, 378 + j * (497 / n), y - 6, 497 / n - 2, 12, color if j < hits else LINE)
        p.text(970, y, f"{hits} / {n}", 15, color, "right", True)
    p.rule(223)
    p.band(351, 41)
    p.text(
        44,
        372,
        f"{cal['mode_hits']} / {cal['mode_decisions']} clip–fault pairs detected",
        16,
        TEAL,
        bold=True,
    )
    p.text(
        954,
        372,
        f"Flicker flagged {diag['clean_any_qc_count']} / {n} controls across all checks",
        15,
        INK,
        "right",
    )
    f, split = recipe["funnel"], recipe["split"]
    p.text(30, 429, f"{f['input']} clips from distinct drives", 18, bold=True)
    p.text(
        970,
        429,
        f"{recipe['selected_drives']} selected    ·    {recipe['drive_leaks']} shared drives",
        15,
        TEAL,
        "right",
        True,
    )
    outcomes = [
        ("Training", split["train"], TEAL),
        ("Validation", split["validation"], BLUE),
        ("Over budget", f["rejected_budget"], MUTED),
        ("Flicker", f["rejected_visual"], RUST),
    ]
    x = 30
    for i, (label, count, color) in enumerate(outcomes):
        w = 940 * count / f["input"]
        block(p, x, 457, w - 1, 27, color)
        x += w
        left = 30 + 241 * i
        block(p, left, 510, 13, 13, color)
        p.text(left + 21, 517, label, 15, bold=True)
        p.text(left + 203, 517, count, 17, color, "right", True)
    p.rule(547)
    p.text(30, 575, f"{data['baseline']['camera_samples']:,} camera samples", 15, MUTED)
    p.text(500, 575, f"{data['baseline']['passed']} clips passed QC", 15, MUTED, "center")
    p.text(970, 575, f"{len(recipe['strata'])} occupied strata", 15, MUTED, "right")
    p.rule(599)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in (
        ("3dgs_curation", gaussians),
        ("cornercase_conditioning", hazards),
        ("closedloop_eval", replay),
        ("worldmodel_qc", quality),
    ):
        draw().save(out, name)


if __name__ == "__main__":
    main()
