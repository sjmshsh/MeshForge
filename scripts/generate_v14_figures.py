"""Render v1.4 results from public aggregates and the measured blueprint seeds.

Poses are CPU class-color projections from the recorded orthographic rigs.
The paired differences come directly from the experiment, before rounding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
    from .generate_v12_figures import fmt, interval, interval_axis
    from .generate_v13_figures import labels, share
else:
    from generate_v1_figures import BLUE, DOCS, INK, LINE, MUTED, RUST, TEAL, Page, read
    from generate_v12_figures import fmt, interval, interval_axis
    from generate_v13_figures import labels, share

DATA = DOCS / "benchmarks" / "v1_4"
ASSETS = DOCS / "assets" / "v1_4"


def operators():
    data = read(DATA, "coding_to_operator_v14")["summary"]
    wild, matched = data["natural"], data["matched"]
    p = Page(
        562,
        "01    /    Coding to operator    /    Indexed GLB repair",
        "No shadow candidate passes strict reimport",
        "Paired 95% bounds use all sampled rejections. The production L2 comparison uses a separate matched subset.",
    )
    labels(
        p,
        122,
        [30, 415, 678, 970],
        ["Operator", "Exact restoration", "Matched exact", "Control edits"],
    )
    for i, arm in enumerate(("agent", "expert")):
        y = 162 + 37 * i
        controlled, negative = data["controlled"][arm], data["negative"][arm]
        p.text(30, y, ["Qwen2.5-Coder", "Expert"][i], 16, bold=True)
        for x, sample, field in [
            (415, controlled, "exact"),
            (678, matched[arm], "exact"),
            (970, negative, "changed"),
        ]:
            p.text(x, y, f"{sample[field]} / {sample['assets']}", 16, TEAL, "right", True)
    l2 = matched["production"]
    p.text(30, 239, "Per-asset L2", 16, bold=True)
    p.text(415, 239, "—", 16, MUTED, "right")
    p.text(678, 239, f"{l2['restored']} / {l2['n']}", 16, RUST, "right", True)
    p.text(970, 239, "—", 16, MUTED, "right")
    p.rule(269)
    effect = data["paired"]["natural_576_vs_l1"]
    p.text(30, 300, f"Shadow evaluation    /    {effect['n']} rejected meshes", 18, bold=True)
    lo, hi = effect["ci95_pp"]
    p.text(
        970,
        300,
        f"vs L1    {fmt(effect['gain_pp'], 3)} pp    [{fmt(lo, 3)}, {fmt(hi, 3)}]",
        15,
        BLUE,
        "right",
        True,
    )
    observed = data["audit"]["surviving"]
    stages = [
        (
            "Potential index defects",
            observed["zero"] + observed["dup"],
            "Zero area or repeated index triples",
        ),
        ("Eligible edits", wild["agent"]["changed"], "All passed four paired render checks"),
        ("Geometry after L1", wild["post_l1_salvaged"], "In-memory audit"),
        (
            "Unique after scoring",
            wild["agent"]["accepted_unique_after_l1"],
            "Six views and duplicate search",
        ),
        (
            "Clean after reimport",
            wild["strict_reimport_accepted"],
            "No candidate qualified for promotion",
        ),
    ]
    for i, (label, n, note) in enumerate(stages):
        y = 345 + 36 * i
        color = RUST if i == 4 else TEAL if i == 3 else BLUE
        p.text(30, y, label, 15, bold=True)
        share(p, 260, y, 226, n / stages[0][1], color)
        p.text(535, y, n, 16, color, "right", True)
        p.text(574, y, note, 14, MUTED)
    p.rule(516)
    return p


def projection(rig, pose, size=340):
    """Rasterize the actual mesh, using the first camera at every joint fraction."""
    from meshforge.geometry.pbr_complete import _fragments

    camera = rig["cameras"][0]
    frame = np.array(camera["camera_to_world"])
    depth = np.full(size * size, np.inf)
    rgb = np.full((size * size, 3), [244, 248, 249], dtype=np.uint8)
    palette = np.array([[99, 136, 175], [232, 137, 74], [29, 156, 133]])
    for part, transform in zip(rig["parts"], pose["transforms"], strict=True):
        matrix = np.linalg.inv(frame) @ transform
        xyz = np.array(part["vertices"]) @ matrix[:3, :3].T + matrix[:3, 3]
        xy = (xyz[:, :2] * [1, -1] / camera["ortho_scale"] + 0.5) * size
        faces = np.asarray(part["faces"])
        triangles = xyz[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        shade = 0.68 + 0.44 * (normals @ [-0.36, 0.62, 0.69]).clip(0, 1)
        colors = (shade[:, None] * palette[part["class_id"]]).clip(0, 255).astype(np.uint8)
        for pixel, face, weight in _fragments(xy[faces], size):
            distance = np.einsum("ij,ij->i", weight, -triangles[face, :, 2])
            np.minimum.at(depth, pixel, distance)
            visible = depth[pixel] == distance
            rgb[pixel[visible]] = colors[face[visible]]
    return rgb.reshape(size, size, 3)


def families():
    from meshforge.parametric import BLUEPRINTS
    from meshforge.parametric.articulated_family import counterfactual_render_spec

    data = read(DATA, "parametric_family_v14")
    render, cost, local = data["render"], data["llm"], data["local"]["holdout"]
    p = Page(
        736,
        "02    /    Coding to parametric family    /    Part supervision",
        "Exact labels gain on templates and lose on real depth",
        "Paired 95% intervals resample six template groups or five physical objects. Physical labels are approximate.",
    )
    for j, fraction in enumerate(render["fractions"]):
        p.text(112 + 175 * j, 116, f"{fraction:.0%} travel", 14, MUTED, "center", True)
    for i, name in enumerate(("floor_cabinet", "tool_chest")):
        seed = render["seeds_by_template"][name][0]
        bp = BLUEPRINTS[name]
        rig = counterfactual_render_spec(bp.build(bp.sample_params(seed), seed))
        for j, pose in enumerate(rig["poses"]):
            ax = p.fig.add_axes(p.area(30 + 175 * j, 137 + 174 * i, 164, 164))
            ax.imshow(projection(rig, pose), interpolation="lanczos")
            ax.set_axis_off()
    p.text(578, 119, "Matched joint states", 17, bold=True)
    for i, (label, color) in enumerate([("Body", BLUE), ("Moving panel", RUST), ("Handle", TEAL)]):
        p.text([578, 674, 866][i], 158, "●  " + label, 14, color, bold=True)
    p.text(578, 196, "CPU projections of two measured rigs", 14, MUTED)
    p.text(578, 223, "One camera and scale per row", 14, MUTED)
    p.rule(250, 578)
    values = [
        (f"{local['passed']} / {local['attempted']}", "admitted from 12 blueprints"),
        (f"{cost['valid']} / {cost['attempts']}", "guided Qwen variants"),
        (f"{cost['including_pilot_s_per_valid']:.3f} s", "model time per valid variant"),
        (render["frames"], "synchronized OptiX frames"),
        (data["transfer"]["replayed_identical_checkpoints"], "matched segmentation fits"),
    ]
    for i, (n, caption) in enumerate(values):
        p.text(578, 282 + 41 * i, n, 17, TEAL, bold=True)
        p.text(700, 282 + 41 * i, caption, 14)
    p.rule(495)
    labels(
        p,
        526,
        [30, 345, 675, 795, 970],
        ["Test set", "SAM2  /  exact", "Exact − SAM2 (pp)", "Mean", "95% interval"],
    )
    ax = interval_axis(p, 382, 546, 308, 92, [-20, -10, 0, 10, 20, 30])
    for i, key in enumerate(("template", "rbo")):
        result = data["transfer"][key]
        y = 570 + i * 44
        label = ["New templates", "Real depth"][i]
        p.text(30, y, f"{label} ({result['items']})", 15, bold=True)
        pair = [result["arms"][k]["mean"] for k in ("family_sam", "family_exact")]
        p.text(345, y, f"{pair[0]:.2%} / {pair[1]:.2%}", 14, INK, "right")
        diff = result["contrasts"]["family_sam"]
        interval(
            p,
            ax,
            y,
            diff["delta"] * 100,
            [v * 100 for v in diff["paired_ci95"]],
            TEAL if i == 0 else RUST,
        )
    p.text(
        30,
        680,
        "Macro point IoU on the same 192 training shapes per arm, with three fixed training seeds.",
        14,
        MUTED,
    )
    return p


def recipes():
    data = read(DATA, "recipe_search_v14")
    dev, locked = data["dev_trajectory"], data["locked_statistics"]["arms"]
    agent, random = "agent_recipe_search", "random_recipe_search"
    p = Page(
        629,
        "03    /    Coding to data recipe    /    Text-to-3D retrieval",
        "Neither search earns promotion over fixed 10%",
        "Paired intervals resample queries within each gallery. Promotion requires no hard-slice decline in any gallery.",
    )
    p.text(30, 117, "Development R@1 (%)", 17, bold=True)
    p.text(
        970, 117, "12 trials per search   ·   circles mark the selected recipes", 14, MUTED, "right"
    )
    ax = p.fig.add_axes(p.area(68, 152, 874, 160))
    ax.set(xlim=(0.7, 12.3), ylim=(33, 55), xticks=range(1, 13), yticks=[35, 40, 45, 50, 55])
    ax.tick_params(length=0, labelsize=13, colors=MUTED, pad=7)
    ax.grid(axis="y", color=LINE)
    ax.spines[:].set_visible(False)
    fixed = dev[data["reference"]][0]["r1_pct"]
    ax.axhline(fixed, ls="--", color=RUST, lw=2)
    for key, color, marker in [(random, BLUE, "s"), (agent, TEAL, "D")]:
        trials = dev[key]
        ax.plot(
            [t["trial"] for t in trials],
            [t["r1_pct"] for t in trials],
            marker=marker,
            lw=2.2,
            color=color,
            ms=7,
            mec="white",
        )
        (winner,) = (t for t in trials if t["selected"])
        ax.scatter(
            winner["trial"], winner["r1_pct"], s=285, edgecolors=color, facecolors="none", lw=2
        )
    p.text(30, 364, "◆  Agent", 15, TEAL, bold=True)
    p.text(176, 364, "■  Random", 15, BLUE, bold=True)
    p.text(338, 364, "– –  Fixed 10%", 15, RUST, bold=True)
    p.text(970, 364, "Agent trial 1 used a blind fallback.", 14, MUTED, "right")
    p.rule(388)
    labels(
        p,
        415,
        [30, 309, 484, 659, 970],
        ["Locked galleries", "R@1 ± SD", "Hard R@1", "G2 hard Δ", "Overall Δ vs fixed [95% CI]"],
    )
    keys = [
        ("pure_real_baseline", "Pure real"),
        (data["reference"], "Fixed 10%"),
        (random, "Random"),
        (agent, "Agent"),
    ]
    for i, (key, name) in enumerate(keys):
        y = 452 + i * 35
        if key == data["selected_arm"]:
            p.band(y - 16)
        row, effect = locked[key], data["paired"][key]
        col = [MUTED, RUST, BLUE, TEAL][i]
        p.text(30, y, name, 16, col, bold=True)
        overall = row["overall"]
        p.text(
            309, y, f"{overall['r1_pct']:.2f} ± {overall['sd_pct']:.2f}%", 15, col, "right", True
        )
        p.text(484, y, f"{row['hard']['r1_pct']:.2f}%", 15, INK, "right")
        g2 = effect["hard"]["gallery_delta_pp"]["g2"]
        p.text(659, y, fmt(g2) + " pp" if i != 1 else "—", 15, RUST if i == 3 else MUTED, "right")
        lo, hi = effect["overall"]["ci95_pp"]
        value = f"{fmt(effect['overall']['delta_pp'])} [{fmt(lo)}, {fmt(hi)}] pp"
        p.text(970, y, value if i != 1 else "Reference", 15, INK, "right")
    p.rule(582)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in (
        ("operator_shadow", operators),
        ("family_transfer", families),
        ("recipe_search", recipes),
    ):
        draw().save(out, name)


if __name__ == "__main__":
    main()
