"""Rebuild three v1.3 RGB plates from released aggregate measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, PALE, RUST, TEAL, Page, read
    from .generate_v12_figures import block, interval, interval_axis
else:
    from generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, PALE, RUST, TEAL, Page, read
    from generate_v12_figures import block, interval, interval_axis

DATA = DOCS / "benchmarks" / "v1_3"
ASSETS = DOCS / "assets" / "v1_3"


def labels(page, y, xs, names):
    for x, name in zip(xs, names, strict=True):
        page.text(x, y, name, 14, MUTED, "left" if x == 30 else "right", True)


def share(page, x, y, width, value, color):
    block(page, x, y - 5, width, 10, PALE)
    block(page, x, y - 5, width * value, 10, color)


def surfaces():
    pbr = read(DATA, "pbr_complete_v13")["summary"]
    remesh = read(DATA, "retopo_uv_v13")
    mixed = remesh["mixed_directory"]
    p = Page(
        612,
        "01    /    Material and geometry gates",
        "Keep the source when a candidate fails",
        "The remesh rows include rejected attempts. A single source can pass both profiles.",
    )
    p.text(30, 118, "Hunyuan Paint    /    24 untextured assets", 18, bold=True)
    xs = [30, 360, 542, 733, 970]
    labels(
        p,
        154,
        xs,
        ["Material", "Global pass", "Direct texels", "Rear UV conflict", "Relight MAE ↓"],
    )
    rows = [
        ("Original", "raw", "clay"),
        ("One view", "old", "old"),
        ("Six views", "result", "result"),
    ]
    for i, (name, key, paired) in enumerate(rows):
        y = 190 + 36 * i
        color = [MUTED, BLUE, TEAL][i]
        row = pbr["rescue"][key]
        p.text(30, y, name, 15, color, bold=True)
        share(p, 160, y, 123, row["pass_rate"], color)
        values = [
            f"{row['passes']} / {row['n']}",
            f"{row['direct_coverage']:.1%}",
            "—" if row["ghost_fraction"] is None else f"{row['ghost_fraction']:.1%}",
            f"{pbr['masked'][paired]['relight_mae']:.4f}",
        ]
        for x, value in zip(xs[1:], values, strict=True):
            p.text(x, y, value, 16, color, "right", True)
    p.text(
        30,
        300,
        "Relighting uses 12 different masked objects. The first row uses clay for that test.",
        14,
        MUTED,
    )
    p.rule(326)
    p.text(30, 356, "Retopology    /    40 meshes per profile", 18, bold=True)
    p.text(
        970,
        356,
        f"{mixed['summary']['ready']} formats loaded   ·   {mixed['load_error_count']} load errors",
        15,
        TEAL,
        "right",
        True,
    )
    xs = [30, 360, 542, 733, 970]
    labels(p, 393, xs, ["Profile", "Accepted", "Slivers ↓", "Sharp retention", "Atlas utilization"])
    for i, (key, name) in enumerate(
        [
            ("original", "Source"),
            ("legacy", "Old L1B"),
            ("quad_flow", "QuadriFlow"),
            ("native_lowpoly", "Native low-poly"),
        ]
    ):
        row = remesh["summary"]["all"][key]
        y = 429 + i * 35
        color = [MUTED, MUTED, BLUE, TEAL][i]
        p.text(30, y, name, 15, color, bold=True)
        if i:
            share(p, 177, y, 108, row["accepted_count"] / row["assets"], color)
        count = f"{row['accepted_count']} / {row['assets']}" if i else "—"
        p.text(xs[1], y, count, 15, color, "right", True)
        for x, metric in zip(
            xs[2:], ("sliver_face_ratio", "sharp_retention", "uv_atlas_utilization"), strict=True
        ):
            p.text(x, y, f"{row['metrics'][metric]['mean']:.2%}", 15, color, "right", True)
    p.rule(564)
    return p


def scaling():
    data = read(DATA, "streaming_10k_v13")
    io, ann = data["streaming"]["series"], data["ann"]["paired"]
    p = Page(
        596,
        "02    /    Streaming and paired DINOv2 + Uni3D search",
        "Manifest memory stays flat as the index grows",
        "Repeated records and perturbed embeddings. Each candidate edge is verified at cosine ≥ 0.96.",
    )
    for i, (title, rows, old, new, legend, top) in enumerate(
        [
            (
                "Manifest peak RSS   /   MiB",
                io,
                [r["legacy"]["rss_mib"] for r in io],
                [r["streaming"]["rss_mib"] for r in io],
                ("Full table", "Streaming"),
                1000,
            ),
            (
                "Duplicate search   /   seconds",
                ann,
                [r["pairwise_s"] for r in ann],
                [r["ann_s"] for r in ann],
                ("Exhaustive", "ANN"),
                50,
            ),
        ]
    ):
        x = 30 + 485 * i
        p.text(x, 119, title, 17, bold=True)
        ax = p.fig.add_axes(p.area(x + 51, 178, 373, 160))
        n = [r["n"] / 1000 for r in rows]
        for j, (values, color) in enumerate([(old, BLUE), (new, TEAL)]):
            p.text(x + 150 * j, 149, "●   " + legend[j], 14, color, bold=True)
            ax.plot(n, values, color=color, lw=2.8, marker="o", ms=7, mec="white")
        ax.set(
            xlim=(0, 104),
            ylim=(-0.04 * top, top),
            xticks=[10, 50, 100],
            xticklabels=["10k", "50k", "100k"],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=13, colors=MUTED, pad=6)
        ax.grid(axis="y", color=LINE)
    xs = [30, 260, 415, 577, 724, 970]
    labels(
        p, 394, xs, ["Rows", "Stream MiB", "ANN MiB", "Speedup", "Edge recall", "Matching labels"]
    )
    for i, (batch, run) in enumerate(zip(io, ann, strict=True)):
        assert batch["n"] == run["n"]
        y = 427 + i * 34
        if i == len(io) - 1:
            p.band(y - 16)
        values = [
            f"{run['n']:,}",
            f"{batch['streaming']['rss_mib']:.2f}",
            f"{run['ann_rss_mib']:.2f}",
            f"{run['speedup']:.2f}×",
            f"{run['strict_edge_recall']:.5%}",
            f"{run['labels_matched']:,}",
        ]
        for x, value in zip(xs, values, strict=True):
            p.text(x, y, value, 15, TEAL if i == 3 else INK, "left" if x == 30 else "right", i == 3)
    return p


def transfer():
    data = read(DATA, "trellis2_synth_recipe_v13")
    key = data["protocol"]["contrast"]
    mixed, control = key.split("-")
    scores = data["primary"]["f2_intervals"]
    effect = data["primary"]["comparisons"][key]
    p = Page(
        554,
        "03    /    TRELLIS.2-4B    /    128 held-out GSO scans",
        "Ten percent synthetic draws miss both adoption bars",
        "Whiskers show paired 95% scan intervals. Adoption also requires a positive lower bound and ≤1 pp more failures.",
    )
    for i, arm in enumerate(("Base", "R", "S", control, mixed)):
        x = 30 + i * 189
        p.text(x, 119, "G + 10% Synth" if arm == mixed else arm, 15, MUTED, bold=True)
        p.text(
            x,
            155,
            f"{scores[arm]['mean_pct']:.3f}%",
            22,
            [MUTED, MUTED, MUTED, BLUE, TEAL][i],
            bold=True,
        )
    p.text(
        30,
        191,
        "Native F@2% counts failed exports as zero. G uses the final geometry for the same 180 curated IDs as S.",
        14,
        MUTED,
    )
    p.rule(214)
    labels(
        p, 245, [30, 677, 795, 970], ["Mix − G", "Native F@2% change (pp)", "Mean", "95% interval"]
    )
    ax = interval_axis(p, 216, 270, 468, 155, [-3, -2, -1, 0, 1, 2, 3])
    for target in data["protocol"]["thresholds_pp"]:
        ax.axvline(target, color=RUST, ls="--", lw=1.5)
    rows = [(f"Seed {k}", v) for k, v in effect["by_seed"].items()] + [("Equal-seed mean", effect)]
    for i, (title, row) in enumerate(rows):
        y = 286 + i * 40
        p.text(30, y, title, 15, bold=i == 3)
        stat = row["f2"]
        interval(p, ax, y, stat["delta_pp"], stat["ci95_pp"], BLUE if i < 3 else TEAL, digits=3)
    p.text(30, 482, "Dashed lines mark the +0.5 and +1.0 pp gain thresholds.", 15, RUST, bold=True)
    p.text(
        970,
        482,
        f"{data['primary']['mixed_failures']} mixed export failures",
        15,
        TEAL,
        "right",
        True,
    )
    p.rule(506)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in (
        ("surface_gates", surfaces),
        ("streaming_ann", scaling),
        ("trellis2_synth", transfer),
    ):
        draw().save(out, name)


if __name__ == "__main__":
    main()
