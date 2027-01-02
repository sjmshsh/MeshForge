"""CPU regressions for the controlled collapse pilot. No weights or network required."""

import json
from collections import Counter

import numpy as np
import pytest
import trimesh

from meshforge.collapse import bootstrap_collapse as suite


def _rows(n=6):
    ref, out = [], []
    for i, vector in enumerate(np.eye(n)):
        features = {"uni3d": 3 * vector, "dinov2": 7 * vector, "family": str(i)}
        ref.append({**features, "tails": ["thin_rod", "hollow"] if i < 2 else []})
        out.append(
            {
                **features,
                "success": True,
                "f2": 0.8,
                "f1": 0.6,
                "recall2": 0.75,
                "chamfer_diag": 0.03,
                "has_floaters": i == 1,
            }
        )
    return ref, out


def test_vendi_dedup_and_real_neighbourhoods_are_separate():
    ref, out = _rows()
    for row in out:
        row["dinov2"] = ref[0]["dinov2"]
    result = suite.compute_collapse_metrics(out[::-1], ref, ["x", "x", "y", "y"], k=1)
    assert result["embeddings"]["uni3d"] == pytest.approx(
        {
            "vendi": 6,
            "coverage": 1,
            "density": 1,
            "near_duplicate_rate": 0,
        }
    )
    assert result["embeddings"]["dinov2"] == pytest.approx(
        {
            "vendi": 1,
            "coverage": 1 / 6,
            "density": 1,
            "near_duplicate_rate": 1,
        }
    )
    assert result["effective_ancestors"] == pytest.approx(2)
    assert result["f2"] == pytest.approx(0.8)
    assert result["floater_rate"] == pytest.approx(1 / 6)
    assert result["tails"]["any"]["count"] == 2
    assert result["tails"]["high_genus"]["pass_rate"] is None
    json.dumps(result, allow_nan=False)


def test_orthogonal_noise_has_large_vendi_but_no_coverage():
    ref, out = _rows()
    for r, o in zip(ref, out, strict=True):
        r["uni3d"] = np.r_[1.0, r["uni3d"] * 0.01]
        o["uni3d"] = np.r_[0.0, o["uni3d"]]
    stats = suite.compute_collapse_metrics(out, ref, ["f"], k=2)
    space = stats["embeddings"]["uni3d"]
    assert space["coverage"] == space["density"] == 0
    assert space["vendi"] == pytest.approx(6)


def test_failures_do_not_create_distance_rewards_or_change_quality_denominators():
    ref, out = _rows()
    out[0] = {"family": "0", "success": False, "f2": 1.0}
    with pytest.raises(ValueError, match="common matched"):
        suite.compute_collapse_metrics(out, ref, ["f"], k=1)
    common = [r["family"] for r in ref[1:5]]
    result = suite.compute_collapse_metrics(out, ref, ["f"], k=1, matched_families=common)
    assert result["export_failure_rate"] == pytest.approx(1 / 6)
    assert result["matched_count"] == 4
    assert result["embeddings"]["uni3d"]["vendi"] == pytest.approx(4)
    assert result["chamfer_diag"] == pytest.approx(0.03)
    assert result["floater_rate"] == pytest.approx(1 / 5)
    assert result["f2"] == pytest.approx(0.8 * 5 / 6)
    assert result["f1"] == pytest.approx(0.5)
    assert result["tails"]["thin_rod"] == pytest.approx(
        {
            "count": 2,
            "f2": 0.4,
            "recall2": 0.375,
            "pass_rate": 0.5,
        }
    )
    failed = [{"family": r["family"], "success": False} for r in ref]
    result = suite.compute_collapse_metrics(failed, ref, ["f"], matched_families=[])
    assert result["f2"] == 0 and result["chamfer_diag"] is None
    assert result["embeddings"]["uni3d"] is None


@pytest.mark.parametrize(
    "column,value",
    [
        ("f2", np.nan),
        ("f1", 1.1),
        ("chamfer_diag", -1),
        ("uni3d", np.zeros(6)),
        ("dinov2", np.full(6, np.inf)),
        ("family", "1"),
        ("success", "false"),
    ],
)
def test_reject_invalid_observations(column, value):
    refs, outputs = _rows()
    outputs[0][column] = value
    with pytest.raises(ValueError):
        suite.compute_collapse_metrics(outputs, refs, ["original"])


def test_bootstrap_pairs_by_family_and_carries_export_failures():
    _, first = _rows()
    other = [{**r, "f2": 0.7} for r in first]
    result = suite.paired_intervals(first[::-1], other)
    assert result["f2"]["delta_pp"] == pytest.approx(10.0)
    assert result["f2"]["ci95_pp"] == pytest.approx([10.0, 10.0])
    first[0]["success"] = False
    rerun = suite.paired_intervals(first, other[::-1])
    assert rerun == suite.paired_intervals(first[::-1], other)
    assert rerun["f2"]["delta_pp"] == pytest.approx(10 - 80 / 6)
    with pytest.raises(ValueError, match="paired"):
        suite.paired_intervals(first, other[1:])


def test_equal_draws_prefixes_and_exact_parent_assignments():
    ids = [i for i, _ in suite.schedule("mix0")]
    assert len(ids) == 300 and len(set(ids)) == 180
    for percent in suite.RATIOS:
        plan = suite.schedule(f"mix{percent}", steps=1000)
        assert plan[:300] == suite.schedule(f"mix{percent}")
        assert plan[:100] == suite.schedule(f"mix{percent}", steps=100)
        assert [i for i, _ in plan[:300]] == ids
        for end in (100, 300, 1000):
            assert sum(src != "real" for _, src in plan[:end]) == percent * end // 100
    names = [[suite.checkpoint(p, i) for i in range(4)] for p in suite.PATHS]
    assert names == [
        ["mix0", "mix100", "full2", "full3"],
        ["mix0", "mix30", "mix30", "mix30"],
        ["mix0", "mix30", "recursive2", "recursive3"],
        ["mix0", "mix30", "history2", "history3"],
    ]
    expected = {
        "full2": {"mix100": 300},
        "full3": {"full2": 300},
        "mix30": {"mix0": 90},
        "recursive2": {"mix30": 90},
        "recursive3": {"recursive2": 90},
        "history2": {"mix0": 45, "mix30": 45},
        "history3": {"mix0": 30, "mix30": 30, "history2": 30},
    }
    slots = [j for j, (_, s) in enumerate(suite.schedule("mix30")) if s != "real"]
    for name, counts in expected.items():
        plan = suite.schedule(name)
        assert [i for i, _ in plan] == ids
        assert Counter(s for _, s in plan if s != "real") == counts
        if not name.startswith("full"):
            assert [j for j, (_, s) in enumerate(plan) if s != "real"] == slots
    with pytest.raises(ValueError):
        suite.schedule("mix40")


def _scores():
    return [
        {"seed": seed, "steps": step, "ratio": r, "f2": 0.5 + 0.01 * j}
        for seed in (17, 42, 73)
        for step in (100, 300, 1000)
        for j, r in enumerate(suite.RATIOS)
    ]


def test_forecast_keeps_each_horizon_and_enforces_regret_even_with_high_rho():
    records = _scores()
    assert suite.forecast_recipes(records)["valid"]
    for row in records:
        if row["seed"] == 17 and row["steps"] == 100 and row["ratio"] == 50:
            row["f2"] = 0.55
    result = suite.forecast_recipes(records)
    hundred = result["horizons"]["100"]
    assert hundred["median_spearman"] == 1
    assert hundred["per_seed"][0]["selected_percent"] == 50
    assert hundred["max_regret_pp"] == pytest.approx(1)
    assert not result["valid"] and result["horizons"]["300"]["passes"]


def test_reject_partial_forecasts_and_undefined_ranks():
    records = _scores()
    for sample in (records[1:], records + [records[0]], []):
        with pytest.raises(ValueError):
            suite.forecast_recipes(sample)
    for row in records:
        if row["steps"] == 300:
            row["f2"] = 0.3
    result = suite.forecast_recipes(records)
    assert result["horizons"]["300"]["median_spearman"] is None
    assert not result["valid"]
    json.dumps(result, allow_nan=False)


def test_low_spearman_fails_even_if_selection_is_correct():
    scores = _scores()
    for row in scores:
        if row["steps"] == 300 and row["ratio"] != 100:
            row["f2"] = 1 - row["f2"]
    result = suite.forecast_recipes(scores)["horizons"]["300"]
    assert result["max_regret_pp"] == 0
    assert result["median_spearman"] < 0.7
    assert not result["passes"]


def test_locked_frame_scoring_and_geometry_curation(tmp_path):
    gt = trimesh.creation.box(extents=[1.0, 0.4, 0.2])
    path = tmp_path / "target.ply"
    gt.export(path)
    fleck = trimesh.creation.box(extents=[0.01] * 3)
    fleck.apply_translation([0, 0, 1])
    out = tmp_path / "prediction.ply"
    (gt + fleck).export(out)
    trial = {"path": str(out), "sha256": suite.bench._digest(out)}
    row = {"asset_id": "one", "family": "a", "mesh_path": str(path)}
    scored = suite._measure(trial, row, np.eye(3))
    assert scored["raw"]["has_floaters"]
    assert not scored["curated"]["has_floaters"]
    assert scored["curated"]["f2"] > 0.99 > scored["raw"]["f2"]
    rotated = suite._measure(trial, row, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert rotated["curated"]["f2"] < 0.7
    failed = suite._measure({"failure": "export"}, row, np.eye(3))
    assert not failed["raw"]["success"] and not failed["curated"]["success"]


def test_short_forecast_lock_detects_changes_and_late_registration(tmp_path):
    run = tmp_path
    row = {"asset_id": "scan", "family": "object"}
    suite.bench._write(run / "manifests/GSO.jsonl", [row])
    suite.recipe._save(run / "gso_lock.json", {"panel_sha256": "digest"})
    sample = {"family": "object", "success": False}
    failure = {
        "trial": {"asset_id": "scan", "seed": 17, "noise": 0, "failure": "failed"},
        "raw": sample,
        "curated": sample,
    }
    for n in (100, 300):
        for ratio in suite.RATIOS:
            folder = run / "outputs" / f"mix{ratio}_{n}_17"
            folder.mkdir(parents=True)
            suite.recipe._save(folder / "object.json", failure)
    locked = suite._seal_short(run, 17)
    assert locked["rankings"]["100"] == list(suite.RATIOS)
    assert locked == suite._seal_short(run, 17)
    suite.recipe._save(run / "gso_lock.json", {"panel_sha256": "swapped"})
    with pytest.raises(ValueError, match="forecast changed"):
        suite._seal_short(run, 17)
    (run / "forecast_lock.json").unlink()
    (run / "outputs/mix0_1000_17").mkdir()
    with pytest.raises(ValueError, match="long scores"):
        suite._seal_short(run, 17)


def test_feedback_is_bound_to_teacher_and_target_bytes(tmp_path):
    run = tmp_path
    for stage in ("ss", "shape"):
        adapter = suite._adapter(run, "mix0", 300, 17, stage)
        adapter.parent.mkdir(exist_ok=True)
        adapter.write_bytes(stage.encode())
    target = suite._target(run, "mix0", 0)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"latent")
    record = {
        "index": 0,
        "seed": 17,
        "parent_sha256": suite._parent_digest(run, "mix0", 17),
        "target_sha256": suite.bench._digest(target),
    }
    suite.bench._write(target.parent / "attempts.jsonl", [record])
    suite._verify_parent(run, "mix0", {0}, 17)
    with pytest.raises(ValueError, match="incompatible"):
        suite._verify_parent(run, "mix0", {1}, 17)
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        suite._verify_parent(run, "mix0", {0}, 17)
    adapter.write_bytes(b"other teacher")
    with pytest.raises(ValueError, match="incompatible"):
        suite._verify_parent(run, "mix0", {0}, 17)


def test_zero_regret_does_not_rescue_negative_rank_and_threshold_is_inclusive():
    scores = _scores()
    for row in scores:
        if row["steps"] == 1000 and row["ratio"] == 100:
            row["f2"] = 0.545
        if row["steps"] == 100 and row["ratio"] == 50:
            row["f2"] = 0.56
    data = suite.forecast_recipes(scores)
    assert data["horizons"]["100"]["max_regret_pp"] == pytest.approx(0.5)
    assert data["valid"]


def test_health_totals_include_restarts_and_do_not_hide_idle_gpu_activity(tmp_path):
    rows = [
        {
            "seconds": t,
            "vram_bytes": [10 * 2**20, 0],
            "load_ratio": 0.02,
            "utilization": [41, int(i == 1)],
            "temp_c": [53 + i, 40],
            "cpu_count": 16,
            "peak_rss_gib": 10 - i,
            "free_gib": [130 + i, 300 - i],
        }
        for i, t in enumerate((0, 1, 2.25))
    ]
    suite.bench._write(tmp_path / "health.jsonl", rows)
    readings = suite.summarize_health(tmp_path)
    assert readings["samples"] == 3
    assert readings["charged_seconds"] == 2.25
    assert readings["max_sample_interval_seconds"] == 1.25
    assert readings["peak_active_gpus"] == 2
    assert readings["peak_vram_mib"] == [10, 0]
    assert readings["peak_process_rss_gib"] == 10
    assert readings["min_free_tmp_workspace_gib"] == [130, 298]
    suite.bench._write(tmp_path / "health.jsonl", rows[::-1])
    with pytest.raises(ValueError, match="charges"):
        suite.summarize_health(tmp_path)


def test_tail_proxies_use_only_reference_geometry():
    rod = trimesh.creation.cylinder(radius=0.01, height=1)
    assert "thin_rod" in suite.tail_buckets(rod)
    annulus = trimesh.creation.annulus(r_min=0.3, r_max=0.5, height=0.35)
    assert "hollow" in suite.tail_buckets(annulus)
    assert "hollow" not in suite.tail_buckets(trimesh.creation.box())


def test_paired_secondary_endpoints_use_success_pairs_and_fixed_buckets():
    ref, first = _rows()
    other = [{**r, "f2": 0.7, "has_floaters": False} for r in first]
    first[0]["success"] = False
    paired = suite.paired_intervals(first, other, references=ref[::-1])
    assert paired["complete_pairs"] == 5
    assert paired["floater_rate"]["delta_pp"] == pytest.approx(20)
    assert paired["tails"]["any"]["f2"]["delta_pp"] == pytest.approx(-30)
    assert paired["tails"]["high_genus"] is None
    with pytest.raises(ValueError, match="tail references"):
        suite.paired_intervals(first, other, references=ref[:-1])
