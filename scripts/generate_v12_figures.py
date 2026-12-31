"""Rebuild the v1.2 plates from the released aggregates and two public render rows.

Coordinates are points from the upper left on the v1 series' 1000 pt page.
Calibration cells encode alert counts among the same 80 objects at each tier.
Style bars count new rejects among original passes, while order flips use pairs.
Recall contrasts keep the gallery fixed. Surface contrasts pair scans. Each dot
and whisker is an aggregate and its paired percentile interval in percentage
points. The two rows of clay renders share camera and scale within each row.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from subprocess import check_output

from matplotlib.patches import Rectangle
from PIL import Image

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
else:
    from generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read

DATA = DOCS / "benchmarks" / "v1_2"
ASSETS = DOCS / "assets" / "v1_2"
MESH = "trellis2_lora_attribution_v12"
STRIP = (60, 264, 1940, 828)
PIXEL_HASH = "0be7bb5d91270cdc53a86de142523592646ebe9054e2f91093bb6854454890a2"


def fmt(value, digits=2):
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{digits}f}".replace("-", "−")


def block(page, x, y, width, height, color, alpha=1):
    left, bottom, w, h = page.area(x, y, width, height)
    page.fig.add_artist(
        Rectangle((left, bottom), w, h, facecolor=color, alpha=alpha, edgecolor="none", zorder=-1)
    )


def calibration():
    data = read(DATA, "calibration_v12")
    cal = data["calibration"]
    sealed, anchor, dist = cal["sealed"], cal["anchor"], cal["distribution"]
    n = sealed["objects"]
    p = Page(
        742,
        f"01     /     Judge calibration     /     {data['counts']['items']:,} records",
        "Which checks can decide whether to keep a mesh?",
        "Controls can have existing defects. RGB and relighting need a reference. Pose needs verified matches.",
    )
    p.text(30, 114, f"Alerts per {n} held-out objects", 18, bold=True)
    p.text(970, 114, "Darker cells indicate more alerts", 14, MUTED, "right")
    p.text(30, 149, "Defect", 14, MUTED, bold=True)
    p.text(230, 149, "Trigger for review or rejection", 14, MUTED, bold=True)
    for j, label in enumerate(("Control", "Mild", "Medium", "Severe")):
        p.text(571 + j * 112, 149, label, 14, MUTED, "center", True)
    rules = (
        ("topology_holes", "Holes", "Open edges > 0"),
        ("topology_flipped_normals", "Winding", "Flipped normal ratio > 0"),
        ("topology_self_intersection", "Intersections", "Intersection estimate > 0"),
        ("texture_uv_shift", "UV translation", "Masked RGB MAE > 1/255"),
        ("texture_blur", "Albedo blur", "Masked RGB MAE > 1/255"),
        ("material_baked_shadow", "Baked shadow", "Two-light MAE > 1/255"),
        ("pose_extrinsic_error", "Camera pose", "Reprojection > 1 px at 256 px"),
    )
    for i, (key, label, test) in enumerate(rules):
        y = 182 + i * 33
        p.text(30, y, label, 15, bold=True)
        p.text(230, y, test, 15)
        for j in range(4):
            rate = sealed["operating_points"][key]["alerts"][f"tier{j}"]["estimate"]
            x = 571 + j * 112
            block(p, x - 54, y - 15, 108, 30, TEAL, 0.05 + 0.95 * rate)
            p.text(x, y, round(n * rate), 15, "white" if rate >= 0.65 else INK, "center", True)
    flat = sealed["matrix"]["topology_self_intersection"]["is_watertight"]["constants"]
    p.text(
        30,
        418,
        f"Test intersections separately. Watertightness stayed flat on {flat}/{n} series.",
        15,
        TEAL,
        bold=True,
    )
    p.rule(442)
    p.text(30, 468, "PickScore < 0.30", 18, bold=True)
    p.text(30, 496, "New rejects after a style change alone", 14, MUTED)
    for i, name in enumerate(("clay", "monochrome", "transparent")):
        y = 529 + 30 * i
        rec = sealed["controls"][f"{name}_new_reject"]
        p.text(30, y, name.capitalize())
        block(p, 154, y - 6, 200, 12, LINE, 0.45)
        block(p, 154, y - 6, 200 * rec["estimate"], 12, RUST)
        p.text(438, y, f"{round(rec['estimate'] * rec['n'])}/{rec['n']}", 15, RUST, "right", True)

    p.text(483, 468, f"DB-3DME  ·  {anchor['prompts']} human-rated pairs", 18, bold=True)
    p.text(483, 496, "Order swaps", 14, MUTED)
    p.text(809, 496, "Geometry flips", 14, MUTED, "right")
    p.text(970, 496, "Alignment flips", 14, MUTED, "right")
    for i, name in enumerate(("Qwen2.5-VL-7B", "InternVL3-8B", "PickScore")):
        y = 529 + 30 * i
        p.text(483, y, name + (" (fixed scores)" if i == 2 else ""))
        for axis, x in (("geometry", 809), ("alignment", 970)):
            result = anchor["judges"][name][axis]
            flip = result["statistics"]["flip"]["estimate"]
            p.text(x, y, f"{flip:.0%}", 15, RUST if flip else MUTED, "right", True)
    p.rule(615)
    p.text(30, 641, "Keep distribution metrics at cohort level", 17, bold=True)
    p.text(
        970, 641, f"DINOv2 Fréchet distance  ·  {dist['n']} objects per group", 14, MUTED, "right"
    )
    blank = dist["blank"]["fid"]["estimate"]
    p.text(30, 674, f"Independent clean control   {blank:.2f}", 15, bold=True)
    for x, key, label in (
        (377, "material_baked_shadow", "shadow"),
        (594, "texture_blur", "blur"),
        (765, "texture_uv_shift", "UV shift"),
    ):
        value = dist["curves"][key]["fid"]["curve"][-1]["estimate"]
        p.text(x, 674, f"100% {label}   {value:.2f}", 14)
    return p


def interval_axis(page, x, y, w, h, ticks):
    ax = page.fig.add_axes(page.area(x, y, w, h))
    pad = 0.03 * (ticks[-1] - ticks[0])
    ax.set(xlim=(ticks[0] - pad, ticks[-1] + pad), ylim=(h, 0), xticks=ticks, yticks=[])
    ax.set_facecolor("none")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=13, colors=MUTED, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.axvline(0, color=MUTED, lw=1.3)
    return ax


def interval(page, ax, y, value, bounds, color, digits=2, marker="o"):
    low, high = bounds
    start, end = ax.get_xlim()
    if not start <= low <= value <= high <= end:
        raise ValueError("Invalid or clipped interval")
    offset = page.h * (1 - ax.get_position().y1)
    ax.errorbar(
        value,
        y - offset,
        xerr=[[value - low], [high - value]],
        capsize=4,
        marker=marker,
        ms=9,
        color=color,
        mec="white",
        mew=1.3,
        lw=2.3,
    )
    page.text(795, y, fmt(value, digits), 15, color, "right", True)
    ci = f"[{fmt(low, digits)}, {fmt(high, digits)}]"
    page.text(970, y, ci, 14, INK, "right")


RECIPES = (
    ("replacement_random_vs_real", "Replace 40 real assets"),
    ("low_dose_random_vs_real", "Add 40 at low dose"),
    ("equal_step_random_vs_real", "Add 40 uniformly"),
    ("primary", "Targeted − random"),
)


def recipes():
    data = read(DATA, "round2_diagnosis_v12")
    p = Page(
        755,
        f"02     /     Synthetic data     /     {data['probes']} probes     /     Three disjoint galleries",
        "Keep the real assets and add random examples",
        "Three seeds per gallery  ·  100 candidates per query  ·  Paired 95% intervals resample queries within gallery",
    )
    p.text(30, 115, "Text → 3D recall at rank 1", 18, bold=True)
    p.text(
        970,
        115,
        "First three rows compare random sampling with real-only at equal steps.",
        14,
        MUTED,
        "right",
    )
    p.text(30, 150, "Recipe", 14, MUTED, bold=True)
    p.text(295, 150, "Queries", 14, MUTED, bold=True)
    p.text(542, 150, "Recall difference (pp)", 14, MUTED, "center", True)
    p.text(795, 150, "Mean", 14, MUTED, "right", True)
    p.text(970, 150, "95% CI", 14, MUTED, "right", True)
    ax = interval_axis(p, 394, 170, 317, 296, [-6, -3, 0, 3, 6, 9, 12])
    for i, (key, label) in enumerate(RECIPES):
        y = 205 + 75 * i
        if i == 3:
            p.band(y - 37, 73)
        if i:
            p.rule(y - 37, 30, 375)
            p.rule(y - 37, 730, 970)
        budget = data["budgets"][data["pairs"][key][0]]
        shares = f"{budget['synthetic_fraction']:.2%}".replace(".00%", "%")
        p.text(30, y - 13, label, 16, bold=True)
        p.text(30, y + 14, f"{shares} synthetic  ·  {budget['steps']} steps", 14, MUTED)
        for dy, group, color, marker in [(-14, "overall", BLUE, "o"), (14, "hard", TEAL, "D")]:
            rec = data["contrasts"][key][group + "_text_to_3d_r1_pct"]
            p.text(295, y + dy, group.capitalize(), 14, color, bold=True)
            interval(p, ax, y + dy, rec["mean"], rec["ci95"], color, marker=marker)

    p.rule(509)
    p.text(30, 537, "Hard-query recall by gallery", 18, bold=True)
    p.text(970, 537, "Percentage points relative to the same controls as above", 14, MUTED, "right")
    for j, (gallery, count) in enumerate(data["hard_sizes"].items()):
        p.text(
            468 + j * 200, 570, f"{gallery.upper()}  ·  {count} queries", 14, MUTED, "center", True
        )
    for i, (key, label) in enumerate(RECIPES):
        y = 600 + i * 30
        p.text(30, y, label, 15, bold=True)
        rows = data["contrasts"][key]["hard_text_to_3d_r1_pct"]["per_gallery"]
        for j, gallery in enumerate(data["hard_sizes"]):
            value = rows[gallery]["mean"]
            x = 468 + j * 200
            block(p, x - 97, y - 14, 194, 27, TEAL if value > 0 else RUST, abs(value) / 24)
            p.text(x, y, fmt(value), 15, INK, "center", True)
    return p


def render_strip(source):
    """Use only the two rows of render pixels, never the original labels or measurements."""
    if source:
        with Image.open(source) as original:
            if original.size != (2640, 3289):
                raise ValueError("Expected the six-row study montage")
            strip = Image.new("RGB", (1880, 564))
            for i, y in enumerate((422, 2235)):
                row = original.crop((90, y, 2550, y + 369))
                strip.paste(row.resize((1880, 282), Image.Resampling.LANCZOS), (0, 282 * i))
    else:
        # The plate doubles as a lossless carrier for its two photographic rows.
        # A Git checkout also works if the output directory was removed.
        plate = ASSETS / f"{MESH}.png"
        if plate.is_file():
            raw = plate.read_bytes()
        else:
            entry = plate.relative_to(DOCS.parent).as_posix()
            raw = check_output(["git", "show", f"HEAD:{entry}"], cwd=DOCS.parent)
        with Image.open(BytesIO(raw)) as image:
            strip = image.crop(STRIP)
    if hashlib.sha256(strip.tobytes()).hexdigest() != PIXEL_HASH:
        raise ValueError("Render pixels differ from the verified study rows")
    return strip


def attribution(source):
    data = read(DATA, "trellis2_full_2560")
    sensitivity = read(DATA, "trellis2_tiled_sensitivity")
    counts, protocol = data["counts"], data["protocol"]
    display, gate = protocol["display"], protocol["recipe_gate"]
    target = gate["min_g_minus_r_pp"]
    p = Page(
        867,
        f"03     /     TRELLIS.2-4B     /     16 GPUs     /     {counts['scans']} held-out GSO scans",
        "G leads on average. Its gain over R remains uncertain.",
        "Clay renders from Google Scanned Objects (Google LLC, CC BY 4.0) and native outputs  ·  Fixed camera per row",
    )
    labels = ("GSO scan", "Frozen Base", "R · Random raw", "S · Curated raw", "G · Same-ID repair")
    for j, label in enumerate(labels):
        p.text(124 + j * 188, 114, label, 15, INK, "center", True)
    strip = render_strip(source)
    p.fig.figimage(strip, xo=STRIP[0], yo=p.h * 2 - STRIP[3])
    p.text(
        30,
        436,
        f"Examples above use seed {display['seed']} and noise {display['noise']}.",
        14,
        MUTED,
    )
    p.text(
        970,
        436,
        f"Primary analysis counts {counts['failed']} failed exports as zero in {counts['items']:,} trials.",
        14,
        MUTED,
        "right",
    )
    p.band(459, 41)
    p.text(124, 479, "Mean F@2%", 15, INK, "center", True)
    for j, arm in enumerate(("Base", "R", "S", "G")):
        p.text(312 + j * 188, 479, f"{data['arms'][arm]['f2']:.3%}", 17, INK, "center", True)
    p.text(30, 530, "Contrast", 14, MUTED, bold=True)
    p.text(152, 530, "What changes", 14, MUTED, bold=True)
    p.text(530, 530, "Paired F@2% difference (pp)", 14, MUTED, "center", True)
    p.text(795, 530, "Mean", 14, MUTED, "right", True)
    p.text(970, 530, "95% CI", 14, MUTED, "right", True)
    ax = interval_axis(p, 353, 550, 349, 184, [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7])
    ax.axvline(target, ymin=0, ymax=0.40, color=RUST, linestyle="--", lw=1.8)
    rows = (
        ("G-Base", "Adaptation", BLUE),
        ("S-R", "Filtering", TEAL),
        ("G-S", "Same-ID repair", TEAL),
        ("G-R", "Full recipe", TEAL),
        ("G-R", "Tiled recovery", MUTED),
    )
    for i, (key, label, color) in enumerate(rows):
        row = (sensitivity if i == 4 else data)["comparisons"][key]["f2"]
        y = 568 + i * 37
        p.text(30, y, key.replace("-", " − "), 15, color, bold=True)
        p.text(152, y, label, 15)
        interval(p, ax, y, row["delta_pp"], row["ci95_pp"], color, 3, "D" if i == 3 else "o")
    p.text(
        30,
        782,
        f"G − R missed both pre-registered criteria for gain (≥ +{target:.1f} pp) and a positive lower bound.",
        16,
        RUST,
        bold=True,
    )
    p.text(
        30,
        811,
        f"Recovery restores all {sensitivity['counts']['ok']:,} meshes. Intervals resample scans with both noises and all three seeds together.",
        14,
        MUTED,
    )
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    parser.add_argument(
        "--comparison",
        type=Path,
        help="Optional original six-row comparison PNG instead of the public render strip",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, page in (
        ("judge_calibration_v12", calibration()),
        ("round2_data_recipe_v12", recipes()),
        (MESH, attribution(args.comparison)),
    ):
        page.save(args.output_dir, name)


if __name__ == "__main__":
    main()
