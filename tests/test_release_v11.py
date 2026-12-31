"""Cross-check the v1.1 portable measurements, matched plans and publication plates."""

import struct
import subprocess
import sys
from collections import Counter
from statistics import fmean

import pytest
from PIL import Image

from meshforge.sequence import ARMS, build_arm_plan, gap_bucket
from scripts.generate_v11_figures import ASSETS, CAMERA, DATA, DOCS, EVIDENCE, TICKS, read


def test_fixed_workload_rates():
    scale = read(DATA, "scaling_4d_16gpu")
    runs = scale["measurements"]
    for run in runs.values():
        assert run["views"] == 1152
        rate = run["views"] / run["wall_seconds"]
        assert rate == pytest.approx(run["bundles_per_second"])
        base = runs[run["mode"] + "_1"]["bundles_per_second"]
        assert run["efficiency"] == pytest.approx(rate / (base * run["gpus"]))
    for n, ratio in scale["persistent_speedup"].items():
        assert ratio == pytest.approx(
            runs[f"cold_{n}"]["wall_seconds"] / runs[f"persistent_{n}"]["wall_seconds"]
        )


def test_onsets_and_timing():
    qc = read(DATA, "cdd_visibility_qc")
    frozen = read(DATA, "frozen_detector_causal")
    pairs = frozen["pairs"]
    assert len(qc["selection"]["selected_order"]) == qc["summary"]["funnel"]["verified"] == 124
    assert sum(frozen["status_counts"].values()) == frozen["all_tracks"]["camera_pairs"] == 372
    assert len(pairs) == frozen["timing_on_paired_emergence"]["joint"] == 12
    assert len({r["parent_clip_id"] for r in pairs}) == 11
    hist = Counter(str(round(1000 * r["delta_t_vis"])) for r in pairs)
    assert hist == qc["summary"]["all_camera_tracks"]["0.5"]["histogram_ms"]
    for name in ("t_vis", "t_det", "lag"):
        delta = fmean(p["B"][name] - p["A"][name] for p in pairs)
        result = frozen["timing_on_paired_emergence"][f"joint_delta_{name}_s"]
        assert result["estimate"] == pytest.approx(delta)
    event = next(r for r in pairs if r["pair_id"] == f"{EVIDENCE}.{CAMERA}")
    pair = next(r for r in qc["pairs"] if r["pair_id"] == EVIDENCE)
    with Image.open(DATA / "masks.png") as masks:
        for i, tick in enumerate(TICKS):
            for j, side in enumerate("AB"):
                row = pair["tracks"][CAMERA][tick][side]
                bounds = (224 * j, 112 * i, 224 * (j + 1), 112 * (i + 1))
                rgb = masks.crop(bounds).split()
                assert rgb[0].histogram()[255] == row["amodal_area_px"]
                assert rgb[1].histogram()[255] == row["visible_area_px"]
                assert event[side]["t_vis"] == pair["emergence_s"][CAMERA]["0.5"][side]["t_vis"]


def test_exact_training_plans_and_aggregates():
    study = read(DATA, "four_arm_eval")
    split = study["split"]["splits"]
    frames = read(DATA, "frame_index")
    assert all(split[r["parent_clip_id"]] == "train" for r in frames)
    assert all(list(gap_bucket(r)) == r["gap_bucket"] for r in frames)
    rows = [dict(r, split="train") for r in frames]
    rows.extend({"parent_clip_id": k, "split": v} for k, v in split.items() if v != "train")
    for seed in study["seeds"]:
        plans = build_arm_plan(rows, study["budget"]["frames"], seed)
        expected = {p["arm"]: p["indices"] for p in study["plans"] if p["seed"] == seed}
        assert plans == expected
        assert all(len(set(plan)) == 512 for plan in plans.values())
    for arm in ARMS:
        summary = study["aggregate"][arm]["all_tracks"]["both_sides"]
        n = summary["counts"]
        assert summary["visible_target_frame_recall"]["estimate"] == pytest.approx(
            n["hits"] / n["visible_target_frames"]
        )
        assert summary["fp_per_frame"]["estimate"] == pytest.approx(n["fp"] / n["frames"])
    for name, contrast in study["contrasts"].items():
        hi, lo = (
            study["aggregate"][ARMS[ord(c) - ord("A")]]["all_tracks"]["both_sides"]
            for c in name.split("-")
        )
        for key in ("visible_target_frame_recall", "fp_per_frame", "recall_05s_paired_onsets"):
            measured = contrast["all_tracks"]["both_sides"][key]["estimate"]
            assert measured == pytest.approx(hi[key]["estimate"] - lo[key]["estimate"])


def test_release_plates():
    images = sorted(ASSETS.glob("*.png"))
    assert len(images) == 3
    for page in [
        DOCS.parent / "README.md",
        DOCS.parent / "README_CN.md",
        DOCS / "TECHNICAL_REPORT_V1_1.md",
    ]:
        text = page.read_text(encoding="utf-8")
        assert all(f"assets/v1_1/{p.name}" in text for p in images)
    for path in images:
        data = path.read_bytes()
        assert len(data) < 1_500_000
        with Image.open(path) as image:
            assert image.mode == "RGB" and image.width == 2000 and not image.info
            image.verify()
        pos = 8
        chunks = []
        while pos < len(data):
            length, tag = struct.unpack_from(">I4s", data, pos)
            chunks.append(tag)
            pos += length + 12
        assert pos == len(data) and set(chunks) == {b"IHDR", b"IDAT", b"IEND"}


def test_history_scope_is_explicit(tmp_path):
    check = [
        sys.executable,
        str(DOCS.parent / "scripts/sanitize_check.py"),
        "--root",
        str(tmp_path),
    ]

    def run(*args):
        return subprocess.run(check + list(args), check=False, capture_output=True, text=True)

    assert run("--history").returncode == 2
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert run("--history", "--since", "HEAD").returncode == 2
    assert run("--history").returncode == 0
    assert run("--history").stdout == run("--deep").stdout
