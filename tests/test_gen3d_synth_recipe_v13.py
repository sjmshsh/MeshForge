"""CPU regressions for the fixed-budget TRELLIS.2 synthetic recipe."""

import json
from itertools import product

import numpy as np
import pytest

from meshforge.eval import gen3d_synth_recipe as recipe
from meshforge.eval import replay
from meshforge.eval.gen3d_replay import GeometryManifest, GeometryPrediction


@pytest.mark.parametrize("seed,stage", list(product((17, 42, 73), ("ss", "shape"))))
def test_schedule_matches_real_trainer_streams(seed, stage):
    order, times, drop = recipe.schedule(seed, stage)
    assert order.shape == times.shape == drop.shape == (16_000,)
    assert np.bincount(order).tolist() == [80] * 180 + [40] * 40
    assert (order >= 180).sum() == 1600
    rng = np.random.default_rng(seed)
    # This includes the 20 unused draws in the v1.2 trainer.
    real = []
    while len(real) < 16_000:
        real.extend(rng.permutation(180).tolist())
    assert order[order < 180].tolist() == real[:14_400]
    synthetic = order[order >= 180].reshape(40, 40)
    assert (np.sort(synthetic, axis=1) == np.arange(180, 220)).all()
    expected = (
        rng.random(len(real))
        if stage == "shape"
        else 1 / (1 + np.exp(-rng.normal(1.0, 1.0, len(real))))
    )
    np.testing.assert_array_equal(times, expected[:16_000])
    np.testing.assert_array_equal(drop, (rng.random(len(real)) < 0.1)[:16_000])
    np.testing.assert_array_equal(order, recipe.schedule(seed, "ss")[0])
    assert not np.array_equal(
        order >= 180, recipe.schedule(42 if seed == 17 else 17, stage)[0] >= 180
    )


def test_unknown_schedule_rejected():
    for seed, stage in [(13, "ss"), (17, "texture")]:
        with pytest.raises(ValueError):
            recipe.schedule(seed, stage)


def test_clean_global_bootstrap_only():
    row = {
        "source": "gen3d_bootstrap",
        "dataset_source": "gen3d_bootstrap",
        "sha256": "ab",
        "mesh_path": "final.glb",
        "extra": {
            "shape_model": "Hunyuan3D-2mini",
            "decision": "accepted",
            "effective_sha256": "ab",
            "effective_mesh_path": "final.glb",
            "stages": {"after": {"accepted": True}},
        },
        "alignment": {"is_duplicate": False, "duplicate_of": None},
        "score": {"accepted": True, "reject_reasons": []},
        "audit": {
            "loadable": True,
            "recommended_tier": "pass_clean",
            "defects": [],
            "is_watertight": True,
            "component_count": 1,
            "non_manifold_edge_ratio": 0,
            "degenerate_face_ratio": 0,
            "self_intersection_ratio": 0,
        },
    }
    assert recipe.eligible(row)
    for section, key, value in [
        ("score", "accepted", False),
        ("alignment", "is_duplicate", True),
        ("extra", "decision", "rejected"),
        ("extra", "shape_model", "other"),
        ("extra", "effective_sha256", "cd"),
        ("audit", "defects", ["floater"]),
        ("audit", "is_watertight", False),
        ("audit", "self_intersection_ratio", 0.01),
    ]:
        changed = {**row, section: {**row[section], key: value}}
        assert not recipe.eligible(changed)
    assert not recipe.eligible({**row, "source": "agent_pcg"})


def test_excludes_geometry_images_and_transitive_aliases():
    ref = {
        "asset_id": "test",
        "sha256": "aaa",
        "image_sha256": "bbb",
        "extra": {"geometry_sha256": "ccc"},
    }
    rows = [
        {"asset_id": "linked", "lineage_parent_id": "parent"},
        {"asset_id": "family"},
        {"asset_id": "child", "raw_sha256": "AAA"},
        {"asset_id": "copy", "extra": {"geometry_sha256": "ccc"}},
        {"asset_id": "image", "reference_sha256": "bbb"},
        {"asset_id": "x", "sha256": "111"},
        {"asset_id": "y", "sha256": "111"},
        {"asset_id": "z"},
    ]
    opts = {
        "references": [ref],
        "lineages": {"test": "a", "family": "a"},
        "context": [{"asset_id": "parent", "extra": {"source_uid": "test"}}],
    }
    result = recipe.select_synthetic(rows, **opts, count=2)
    assert result == recipe.select_synthetic(reversed(rows), **opts, count=2)
    assert {r["asset_id"] for r in result} in ({"x", "z"}, {"y", "z"})
    with pytest.raises(ValueError, match="insufficient"):
        recipe.select_synthetic(rows, **opts, count=3)
    with pytest.raises(ValueError, match="duplicate"):
        recipe.select_synthetic(rows + [rows[0]], **opts, count=1)


def test_workspace_guard_precedes_gpu_allocation():
    assert recipe.tile_rows(8192, 27, 64, 64, 2, 6 * recipe.GIB) == 8192
    assert recipe.tile_rows(12_000_000, 27, 64, 64, 2, 9 * recipe.GIB) == 262_144
    assert recipe.tile_rows(1_000_000, 27, 64, 64, 2, 5 * recipe.GIB, recovery=True) == 262_144
    with pytest.raises(MemoryError):
        recipe.tile_rows(1_000_000, 27, 64, 64, 2, 30 * recipe.GIB)
    with pytest.raises(MemoryError):
        recipe.tile_rows(31_000_000, 27, 64, 64, 2, 5 * recipe.GIB)


@pytest.mark.parametrize(
    "gain,lower,failures,expected",
    [
        (1, 0.01, 1, (True, True)),
        (0.5, 0.2, 0, (False, True)),
        (1.5, 0, 1, (False, False)),
        (1.5, -0.2, -1, (False, False)),
        (1, 0.2, 1.00001, (False, False)),
        (0.49999, 0.2, 0, (False, False)),
    ],
)
def test_gates_are_inclusive_except_lower_ci(gain, lower, failures, expected):
    result = recipe.adoption(
        {"f2": {"delta_pp": gain, "ci95_pp": [lower, 3]}, "failure_rate": {"delta_pp": failures}}
    )
    assert (result["passes_1pp"], result["passes_0.5pp"]) == expected


def _surface(score):
    return {
        **{k: score for k in ("f1", "f2", "precision1", "precision2", "recall1", "recall2")},
        "chamfer_diag": 0.01,
        "normal_consistency": 0.8,
        "front_fraction": 0.5,
        "back_fraction": 0.5,
        "front_recall2": score,
        "back_recall2": score,
        "thin_fraction": 0,
        "detail_fraction": 0,
        "thin_recall2": None,
        "detail_recall2": None,
        "faces": 10,
        "components": 1,
        "floaters": 0,
        "has_floaters": False,
        "floater_area_fraction": 0,
        "edge_manifold": True,
        "vertex_manifold": True,
        "watertight": True,
        "intersecting_faces": 0,
        "self_intersecting": False,
        "self_intersection_ratio": 0,
    }


def _row(arm, scan, seed, noise, score):
    args = (
        {"failure": "Guard"}
        if score is None
        else {
            "mesh_sha256": "b" * 64,
            "native": _surface(score),
            "post": _surface(score),
            "auxiliary": {"uni3d_i": 0.2, "uni3d_t": 0.15},
        }
    )
    return GeometryPrediction(
        arm=arm, scan=scan, seed=seed, noise=noise, seconds=1, peak_gib=2, reserved_gib=3, **args
    )


def test_offline_replay_pairing_and_failure_sensitivity(tmp_path, monkeypatch):
    # Three independent scans are enough to distinguish per-scan vs per-export resampling.
    manifest = GeometryManifest(
        run_id="fixture",
        dataset_version="fixture",
        model_versions={"generator": "fixture"},
        prompt_version="raw",
        camera_config={"yaw": -90},
        seeds=list(recipe.SEEDS),
        arms=list(recipe.SLOTS),
        noises=list(recipe.NOISES),
        scans=3,
        bootstrap_seed=42,
        provenance={
            "protocol": {
                "weights_revision": "w",
                "source_revision": "v",
                "train": {},
                "inference": {},
                "bootstrap": {},
                "primary": "native",
            }
        },
    )
    base = [_row("Base", i, None, j, 0.30) for i, j in product(range(1, 4), recipe.NOISES)]
    adapted = [
        _row(a, i, s, j, {"R": 0.35, "S": 0.37, "G": 0.40}[a])
        for a, i, s, j in product("RSG", range(1, 4), recipe.SEEDS, recipe.NOISES)
    ]
    for phase, (ref, mixed) in recipe.STREAMS.items():
        replay.write_items(tmp_path / ref, manifest, base + adapted)
        digest = recipe.bench._digest(tmp_path / ref)
        monkeypatch.setitem(recipe.LOCK, ref, digest)
        meta = {
            "reference_sha256": digest,
            "slots": recipe.SLOTS,
            "recipe": {},
            "training": [],
            "telemetry": {},
        }
        header = manifest.model_copy(update={"provenance": meta})
        projected = [*base, *(r for r in adapted if r.arm == "R")]
        projected.extend(r.model_copy(update={"arm": "S"}) for r in adapted if r.arm == "G")
        for i, s, j in product(range(1, 4), recipe.SEEDS, recipe.NOISES):
            missing = phase == "primary" and (i, s, j) == (1, 17, 0)
            projected.append(_row("G", i, s, j, None if missing else 0.43))
        replay.write_items(tmp_path / mixed, header, projected)
    result = recipe.replay_recipe(tmp_path, tmp_path)
    assert json.dumps(result, sort_keys=True) == json.dumps(
        recipe.replay_recipe(tmp_path, tmp_path), sort_keys=True
    )
    primary = result["primary"]
    assert primary["arms"]["Base"]["n"] == 6
    assert primary["arms"]["S"]["f2"] == pytest.approx(0.37)
    assert primary["mixed_failures"] == 1
    contrast = primary["comparisons"][f"{recipe.ARM}-G"]
    assert contrast["scans"] == 3 and contrast["draws"] == 1000
    assert contrast["failure_rate"]["delta_pp"] == pytest.approx(100 / 18)
    scan_deltas = np.array([3 - 43 / 6, 3, 3])
    draws = np.random.default_rng(42).integers(3, size=(1000, 3))
    assert contrast["f2"]["delta_pp"] == pytest.approx(scan_deltas.mean())
    np.testing.assert_allclose(
        contrast["f2"]["ci95_pp"], np.quantile(scan_deltas[draws].mean(1), [0.025, 0.975])
    )
    assert contrast["conditional"]["native_f1_pp"]["scans"] == 2
    assert not result["adoption"]["passes_0.5pp"]
    sensitivity = result["tiled_sensitivity"]["comparisons"]
    for arm, delta in [("G", 3), ("R", 8), ("Base", 13)]:
        assert sensitivity[f"{recipe.ARM}-{arm}"]["f2"]["delta_pp"] == pytest.approx(delta)
    # Re-sealing cannot legitimize a substituted original control.
    changed = [projected[0].model_copy(update={"seconds": 99}), *projected[1:]]
    replay.write_items(tmp_path / mixed, header, changed)
    with pytest.raises(ValueError, match="reference prediction"):
        recipe.replay_recipe(tmp_path, tmp_path)


def test_guarded_control_only_changes_the_paired_sensitivity():
    baseline = [_row("G", 1, 17, n, 0.5) for n in (0, 1)]
    mixed = [_row("G", 1, 17, n, 0.4) for n in (0, 1)]
    check = {
        "scan": 1,
        "seed": 17,
        "noise": 1,
        "reference_sha256": "b" * 64,
        "reference_f2": 0.5,
        "f2": 0.2,
    }
    result = recipe._guarded_contrast(baseline, mixed, [check])
    assert result["f2"]["delta_pp"] == pytest.approx(5.0)
    assert [r.native.f2 for r in baseline] == [0.5, 0.5]
    with pytest.raises(ValueError, match="duplicate"):
        recipe._guarded_contrast(baseline, mixed, [check, check])
    with pytest.raises(ValueError, match="reference changed"):
        recipe._guarded_contrast(baseline, mixed, [{**check, "reference_f2": 0.2}])
