"""Cross-check the four public studies and verify every 4D plate and input strip."""

import struct
from collections import Counter

from PIL import Image

from meshforge.dynamic4d import scene_factory
from meshforge.sequence.cdd_adapter import CDD_REVISION
from scripts.generate_v20_figures import ASSETS, DATA, read


def test_surface_coverage_and_warnings():
    study = read(DATA, "dynamic4d_tracks")
    s, protocol, assets = study["summary"], study["protocol"], study["assets"]
    assert len({a["id"] for a in assets}) == len(assets) == s["assets"] == 30
    assert sum(a["source"] == "Objaverse" for a in assets) == s["objaverse"] == 24
    assert s["unique_surface_points"] == len(assets) * protocol["points"]
    assert s["world_track_samples"] == s["unique_surface_points"] * protocol["frames"]
    assert s["world_flow_samples"] == s["unique_surface_points"] * (protocol["frames"] - 1)
    assert s["projected_samples"] == s["world_track_samples"] * protocol["fixed_views"]
    assert sum(a["dense_flow_samples"] for a in assets) == s["dense_flow_samples"]
    assert sum(a["ray_checks"] for a in assets) == s["visibility_ray_checks"] == 15360
    assert sum(a["ray_disagreements"] for a in assets) == s["visibility_ray_disagreements"] == 0
    assert max(a["reprojection_p95_px"] for a in assets) == s["max_asset_reprojection_p95_px"]
    for level in ("l0", "l1"):
        counts = Counter(flag for a in assets for flag in a[level]["flags"])
        assert counts == s[level + "_flags"]
    assert sum(not a["l1"]["flags"] for a in assets) == s["l1_unflagged"] == 13


def test_calibrated_union_on_all_interventions():
    data = read(DATA, "meta_eval_4d")
    assert data["protocol"]["cdd"]["upstream_revision"] == CDD_REVISION
    gates = {
        name: data["thresholds"][name]["cutoff"]
        for judges in data["matrix"].values()
        for name, cell in judges.items()
        if cell["recommendation"] == "KEEP"
    }
    assert len(gates) == 5
    outcomes = Counter()
    for record in data["evidence"]["records"]:
        for row in record["rows"]:
            alert = any(row["scores"][key] > threshold for key, threshold in gates.items())
            physical_or_visual = row["tier"] > 0 and row["condition"] != "action_text_mismatch"
            assert alert == physical_or_visual
            outcomes[alert] += 1
    assert outcomes == {True: 540, False: 252}
    swap = data["qwen_swap"]["overall"]["flip_rate"]
    assert swap["n"] == 216 and round(swap["estimate"] * swap["n"]) == 173


def test_both_scene_domains_and_labels():
    data = read(DATA, "coding_4d_scenes")
    clips = data["clips"]
    assert {(c["archetype"], c["seed"]) for c in clips} == {
        (kind, seed) for kind in scene_factory.ARCHETYPES for seed in data["seeds"]
    }
    assert sum(c["physics_pass"] for c in clips) == len(clips) == data["scenes"] == 24
    assert Counter(c["domain"] for c in clips) == {"driving": 12, "embodied": 12}
    for key in ("views", "contacts", "projection_corners", "tracks"):
        assert sum(c[key] for c in clips) == data[key]
    assert sum(c["visible_samples"] for c in clips) == data["visible_observations"]
    assert data["views"] == data["scenes"] * data["frames_per_scene"] * data["views_per_frame"]
    terminal = data["scenes"] * data["views_per_frame"]
    assert data["views"] - terminal == data["protocol"]["dense_flow_pairs"] == 1080


def test_recipe_pool_sizes_and_primary_intervals():
    data = read(DATA, "recipe_4d")
    assert data["rights"]["upstream_revision"] == CDD_REVISION
    assert len(set(data["test"])) == 26 and len(data["repairs"]) == 10
    base, add, replace = (
        set(data["plan"][arm])
        for arm in (
            "curated_clean_4d",
            "curated_plus_10pct_4d_synth",
            "replace_30pct_4d_synth",
        )
    )
    assert len(base) == len(replace) == 40 and len(add) == 44
    assert base < add and len(base & replace) == 28
    assert not (base | add | replace).intersection(data["test"])
    paired = data["summary"]["paired"]
    assert paired["curated_minus_raw"]["hi"]["EPE3D_m"] < 0
    for key in ("plus_10pct_minus_curated", "replace_30pct_minus_curated"):
        assert paired[key]["lo"]["EPE3D_m"] < 0 < paired[key]["hi"]["EPE3D_m"]
        assert paired[key]["lo"]["actor_EPE3D_m"] > 0


def test_rgb_plates_and_strips():
    plots = list(ASSETS.glob("*.png"))
    assert len(plots) == 4
    assert {p.stem for p in plots} == {p.stem for p in DATA.glob("*.json")}
    strips = list(DATA.glob("*.png"))
    assert len(strips) == 3
    for path in plots + strips:
        with Image.open(path) as image:
            assert image.mode == "RGB" and not image.info
            assert path not in plots or image.width == 2000
            image.verify()
        buf = path.read_bytes()
        assert len(buf) < 1_500_000
        offset, chunks = 8, []
        while offset < len(buf):
            size, tag = struct.unpack_from(">I4s", buf, offset)
            chunks.append(tag)
            offset += size + 12
        assert offset == len(buf) and set(chunks) == {b"IHDR", b"IDAT", b"IEND"}
