"""Redraw the 4D benchmark plates from four score files and three RGB strips.

The images preserve measured correspondences and rendered views. Labels, counts,
recommendations and intervals are drawn from the public JSON on every build.
"""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, MUTED, PALE, RUST, TEAL, Page, read
    from .generate_v12_figures import block, interval, interval_axis
else:
    from generate_v1_figures import BLUE, DOCS, INK, MUTED, PALE, RUST, TEAL, Page, read
    from generate_v12_figures import block, interval, interval_axis

DATA = DOCS / "benchmarks" / "v2_0"
ASSETS = DOCS / "assets" / "v2_0"
CREDIT = "NVIDIA CDD  ·  b405b5de  ·  CC BY 4.0  ·  Derived views"


def tracks():
    data = read(DATA, "dynamic4d_tracks")
    s, protocol = data["summary"], data["protocol"]
    assets = {a["title"]: a for a in data["assets"]}
    p = Page(
        830,
        f"01    /    Dynamic assets    /    {s['assets']} clips    /    {s['rgb_depth_views']:,} camera views",
        f"Following {s['unique_surface_points']:,} surface points through motion",
        "Objaverse works by Yanez Designs and hzsuywvbjndfrv  ·  CC BY 4.0  ·  Pinwheel by MeshForge  ·  CC0",
    )
    p.text(30, 113, "Cyan trails stop at occlusion", 15, bold=True)
    p.text(
        970, 113, "Yellow arrows show projected displacement to the next frame", 15, MUTED, "right"
    )
    p.text(30, 147, f"{protocol['fps']} Hz", 15, MUTED, bold=True)
    for j, frame in enumerate((1, 5, 9, 13)):
        p.text(
            298 + 193 * j,
            147,
            f"Frame {frame:02d}   /   {frame / protocol['fps']:.2f} s",
            14,
            INK,
            "center",
            True,
        )
    p.tiles(DATA, "track_views", 4, 3, 205, 165, 186, gap=7, row_gap=7)
    for i, (title, label, view) in enumerate(
        (
            ("Low Poly Rigged Paper Dragon", "Paper dragon", 2),
            ("Rusty Toolbox", "Toolbox", 1),
            ("Pinwheel", "Pinwheel", 1),
        )
    ):
        asset = assets[title]
        y = 215 + 193 * i
        p.text(30, y, f"CAMERA  {view:02d}", 13, TEAL, bold=True)
        p.text(30, y + 27, label, 18, bold=True)
        p.text(
            30, y + 53, f"{asset['bones']} bones" if asset["bones"] else "Rigid parts", 15, MUTED
        )
        p.text(30, y + 82, f"{asset['visible_fraction']:.1%} visible¹", 14, MUTED)
    p.text(30, 762, "¹ Across all times and views", 13, MUTED)
    p.text(
        970,
        762,
        f"{s['visibility_ray_disagreements']} disagreements on {s['visibility_ray_checks']:,} independent visibility checks",
        15,
        TEAL,
        "right",
        True,
    )
    p.rule(786)
    return p


def calibration():
    data = read(DATA, "meta_eval_4d")
    counts = data["protocol"]["counts"]
    n = counts["bases"]
    p = Page(
        708,
        f"02    /    4D judge calibration    /    {n} sequences    /    {counts['perturbed']} interventions",
        "Five targeted checks caught the physical and visual faults",
        f"{CREDIT}    ·    18 road tracks and 18 articulated objects    ·    Two views at 10 Hz",
    )
    judges = (
        ("temporal_flicker_score", "Luma"),
        ("reproj_4d_px", "Projection"),
        ("kinematic_jerk", "Jerk"),
        ("gravity_residual_m", "Support"),
        ("skinning_stretch_p99", "Stretch"),
        ("flow_cycle_err", "Flow"),
        ("dinov2_smoothness", "DINOv2"),
        ("siglip_alignment", "SigLIP"),
        ("qwen_defect", "Qwen"),
    )
    defects = (
        ("temporal_flicker", "Flicker", "±35% gain"),
        ("cross_cam_desync", "Camera lag", "4 frames late"),
        ("teleport_penetration", "Jump", "1.5 m jump"),
        ("gravity_violation_hover", "Hover", "0.8 m hover"),
        ("skinning_tear_spike", "Edge spike", "6× stretch"),
        ("action_text_mismatch", "Caption", "Wrong category"),
    )
    colors = {"KEEP": (TEAL, "white"), "DEMOTE": ("#e1e3fa", BLUE), "DROP": (PALE, MUTED)}
    p.text(30, 115, f"Alerts per {n} severe cases", 17, bold=True)
    for x, (policy, label) in zip(
        (498, 640, 815), zip(colors, ("Hard gate", "Review only", "Drop for row")), strict=True
    ):
        block(p, x, 108, 14, 14, colors[policy][0])
        p.text(x + 21, 115, label, 14)
    for i, (defect, label, _) in enumerate(defects):
        y = 185 + 39 * i
        p.text(30, y, label, 15, bold=True)
        for j, (judge, name) in enumerate(judges):
            x = 203 + 90 * j
            row = data["matrix"][defect][judge]
            bg, fg = colors[row["recommendation"]]
            stats = row["statistics"]
            block(p, x - 43, y - 17.5, 86, 35, bg)
            p.text(x, y, round(n * stats["tier3_alert"]["estimate"]), 16, fg, "center", True)
            if i == 0:
                p.text(x, 151, name, 13, INK, "center", True)
                false = round(counts["benign"] * stats["benign_fpr"]["estimate"])
                p.text(
                    x,
                    427,
                    f"{false}/{counts['benign']}",
                    14,
                    RUST if false else MUTED,
                    "center",
                    bool(false),
                )
    p.rule(403)
    p.text(30, 427, "False alarms", 15, bold=True)
    p.rule(451)
    swap = data["qwen_swap"]["overall"]["flip_rate"]
    flips = round(swap["n"] * swap["estimate"])
    p.text(30, 480, "Severe examples", 17, bold=True)
    p.text(
        970,
        480,
        f"Qwen changed its choice on {flips}/{swap['n']} order swaps.",
        15,
        RUST,
        "right",
        True,
    )
    p.tiles(DATA, "fault_pairs", 6, 1, 30, 509, 150, gap=8)
    for i, (_, _, caption) in enumerate(defects):
        p.text(105 + 158 * i, 607, caption, 14, INK, "center", True)
    p.text(
        500,
        642,
        "A correct category can still describe the wrong action. Review speed and phase separately.",
        15,
        MUTED,
        "center",
    )
    p.rule(665)
    return p


def scenes():
    data = read(DATA, "coding_4d_scenes")
    p = Page(
        859,
        f"03    /    Physics scenes    /    {data['embodied']} embodied clips    /    {data['driving']} driving clips",
        f"Six interactions across {data['views']:,} synchronized camera views",
        "Original geometry  ·  Poly Haven lighting, CC0  ·  Contacts use sampled collision hulls, including initial supports",
    )
    p.text(30, 114, "One camera per row", 16, bold=True)
    p.text(970, 114, "Sun elevation falls from 58° to 7° as haze increases", 15, MUTED, "right")
    for j, time in enumerate((0, 0.4, 1, 1.6, 3)):
        p.text(261 + 158 * j, 148, f"{time:.1f} s", 15, INK, "center", True)
    p.tiles(DATA, "scene_views", 5, 6, 185, 166, 152, gap=6, row_gap=8)
    for i, (label, seed) in enumerate(
        (
            ("Stack collapse", 0),
            ("Cabinet door", 0),
            ("Drop and settle", 2),
            ("Crosswalk", 0),
            ("Work zone", 1),
            ("Door and tire", 2),
        )
    ):
        y = 190 + i * 93
        p.text(30, y, "EMBODIED" if i < 3 else "DRIVING", 12, TEAL if i < 3 else RUST, bold=True)
        p.text(30, y + 21, label, 15, bold=True)
        p.text(30, y + 43, f"Seed {seed}", 13, MUTED)
    p.rule(731)
    for x, number, label in (
        (30, data["tracks"], "Surface tracks"),
        (282, data["contacts"], "Contact transitions"),
        (545, data["protocol"]["dense_flow_pairs"], "Dense flow maps"),
        (797, data["protocol"]["occupancy_grids"], "Occupancy grids"),
    ):
        p.text(x, 761, f"{number:,}", 21, TEAL, bold=True)
        p.text(x, 790, label, 15, INK)
    p.rule(816)
    return p


def recipes():
    d = read(DATA, "recipe_4d")
    study, protocol = d["summary"], d["protocol"]
    effect = -study["paired"]["curated_minus_raw"]["delta"]["EPE3D_m"]
    ratio = effect / study["means"]["raw_dirty_4d"]["EPE3D_m"]
    p = Page(
        839,
        f"04    /    4D recipes    /    {len(d['test'])} held-out drives    /    {len(protocol['seeds'])} training seeds",
        f"Restoring {len(d['repairs'])} training clips cut mean flow error by {ratio:.1%}",
        f"{CREDIT}    ·    {protocol['bootstrap']:,} paired drive resamples    ·    {protocol['steps']} updates per fit",
    )
    p.text(30, 115, "First pool minus second", 15, bold=True)
    p.text(492, 115, "Lower error favors the first pool", 15, MUTED, "center")
    p.text(795, 115, "Change", 14, MUTED, "right", True)
    p.text(970, 115, "95% interval", 14, MUTED, "right", True)
    for i, (metric, title, scale, ticks) in enumerate(
        (
            (
                "EPE3D_m",
                "3D scene flow   /   mean endpoint error, m",
                1,
                [-0.3, -0.15, 0, 0.15, 0.3],
            ),
            (
                "actor_EPE3D_m",
                "Vehicle pixels   /   mean endpoint error, m",
                1,
                [-0.5, -0.25, 0, 0.25, 0.5],
            ),
            (
                "ATE_3d_m",
                "Track drift   /   five-step position error, m",
                1,
                [-1.2, -0.6, 0, 0.6, 1.2],
            ),
            (
                "AbsRel",
                "Depth   /   mean absolute relative error × 100",
                100,
                [-1, -0.5, 0, 0.5, 1],
            ),
        )
    ):
        top = 138 + 165 * i
        p.band(top)
        p.text(41, top + 16, title, 15, bold=True)
        ax = interval_axis(p, 277, top + 38, 425, 93, ticks)
        for j, (key, label) in enumerate(
            (
                ("curated_minus_raw", "Restored − raw"),
                ("plus_10pct_minus_curated", "Add 10% − restored"),
                ("replace_30pct_minus_curated", "Replace 30% − restored"),
            )
        ):
            y = top + 53 + j * 31
            p.text(30, y, label, 15)
            row = study["paired"][key]
            change, low, high = (scale * row[k][metric] for k in ("delta", "lo", "hi"))
            color = TEAL if high < 0 else RUST if low > 0 else MUTED
            interval(p, ax, y, change, (low, high), color, digits=3)
    p.rule(796)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    out = parser.parse_args().output_dir
    out.mkdir(exist_ok=True, parents=True)
    for name, plot in (
        ("dynamic4d_tracks", tracks),
        ("meta_eval_4d", calibration),
        ("coding_4d_scenes", scenes),
        ("recipe_4d", recipes),
    ):
        plot().save(out, name)


if __name__ == "__main__":
    main()
