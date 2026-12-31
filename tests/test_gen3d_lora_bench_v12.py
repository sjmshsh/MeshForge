"""CPU protocol checks. No model downloads, GPU or external datasets."""

import json
from collections import Counter

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshforge.eval import gen3d_lora_bench as bench


def raw(uid, category="chair", **kwargs):
    return {
        "asset_id": uid,
        "dataset_source": "objaverse",
        "category_hint": category,
        "mesh_path": f"{uid}.glb",
        "sha256": f"mesh-{uid}",
        "audit": {"loadable": True, "face_count": 8},
        "render": {"rgb_paths": [f"{uid}.png"], "cameras_json_path": f"camera-{uid}.json"},
        **kwargs,
    }


def accepted(row):
    uid = row["asset_id"]
    return {
        **row,
        "score": {"accepted": True},
        "extra": {"effective_mesh_path": f"baked-{uid}.glb", "effective_sha256": f"new-{uid}"},
        "repair": {"actions": ["watertight_bake"]},
        "render": {"rgb_paths": ["must-not-use.png"]},
    }


def scan(uid, **kwargs):
    return {"asset_id": "gso-" + uid, "dataset_source": "gso", "sha256": uid, **kwargs}


def test_order_quota_identity_and_leakage():
    rows = [
        raw("a"),
        raw("b", "apple"),
        raw("c", "bench"),
        raw("d", "pizza"),
        raw("sibling"),
        raw("bad", audit={"loadable": False}),
        raw("blocked", lineage_parent_id="parent"),
    ]
    past = [raw("val", lineage_parent_id="parent"), scan("boot"), scan("old", sha256="same")]
    scans = [scan("boot_x123456789a"), scan("copy", sha256="same"), scan("new")]
    eligible = [accepted(r) for r in rows[:2]]
    opts = {
        "excluded": past,
        "lineages": {"a": "family", "sibling": "family"},
        "n_train": 2,
        "n_test": 1,
    }
    arms = bench.build_splits(rows, eligible, scans, **opts)
    assert arms == bench.build_splits(reversed(rows), reversed(eligible), reversed(scans), **opts)
    assert {r["asset_id"] for r in arms["R"]} == {"c", "d"}
    assert {r["asset_id"] for r in arms["S"]} == {"a", "b"}
    assert arms["GSO"][0]["asset_id"] == "gso-new"
    assert Counter(r["category"] for r in arms["S"]) == Counter(r["category"] for r in arms["R"])
    for s, g in zip(arms["S"], arms["G"], strict=True):
        for field in (
            "asset_id",
            "camera",
            "image",
            "normalization",
            "family",
            "view",
            "raw_sha256",
        ):
            assert s[field] == g[field]
        assert g["baked"] and s["mesh_path"] != g["mesh_path"]
        assert g["image"] != "must-not-use.png"
        assert g["sha256"] != s["sha256"] == g["raw_sha256"]


def test_invalid_control_or_heldout_shortage_is_not_silently_relaxed():
    a, b = raw("a"), raw("b", "apple")
    with pytest.raises(ValueError, match="quota"):
        bench.build_splits(
            [a, b], [accepted(a)], [scan("x")], lineages={}, excluded=[], n_train=1, n_test=1
        )
    with pytest.raises(ValueError, match="independent"):
        bench.build_splits(
            [a, raw("b")],
            [accepted(a)],
            [scan("x")],
            lineages={},
            excluded=[scan("x")],
            n_train=1,
            n_test=1,
        )
    with pytest.raises(ValueError, match="digest"):
        bench.build_splits(
            [a, raw("b")],
            [accepted({**a, "sha256": "wrong"})],
            [scan("x")],
            lineages={},
            excluded=[],
            n_train=1,
            n_test=1,
        )


def test_surface_sampling_normalization_rotation_and_fscore():
    gt = trimesh.creation.box(extents=[4, 1, 0.5])
    pred = gt.copy().apply_scale(10).apply_translation([5, 4, 7])
    perfect = bench.surface_metrics(pred, gt)
    assert perfect["f2"] > 0.999 and perfect["f1"] > 0.99
    assert 0 < perfect["chamfer_diag"] < 0.01
    assert 0.95 < perfect["normal_consistency"] <= 1
    assert perfect == bench.surface_metrics(pred, gt)
    wrong = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    misaligned = bench.surface_metrics(pred, gt, rotation=wrong, count=4096)
    assert misaligned["f2"] < 0.5
    p, r = misaligned["precision2"], misaligned["recall2"]
    assert misaligned["f2"] == pytest.approx(2 * p * r / (p + r))
    assert misaligned["f2"] >= misaligned["f1"]
    with pytest.raises(ValueError, match="rotation"):
        bench.surface_metrics(pred, gt, rotation=-np.eye(3))


def test_unsigned_normals_and_non_squared_distances(monkeypatch):
    # Isolate the symmetric reduction from Monte Carlo noise.
    gt = bench._canonical(trimesh.creation.box())
    diag = np.linalg.norm(gt.extents)
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def sample(mesh, count, seed):
        return (
            (points, normals)
            if seed == 42
            else (points + np.array([[0, 0, 0.015 * diag], [0, 0, 0.03 * diag]]), -normals)
        )

    monkeypatch.setattr(bench, "_samples", sample)
    out = bench.surface_metrics(gt, gt)
    assert out["f2"] == 0.5 and out["f1"] == 0
    assert out["normal_consistency"] == 1
    assert out["chamfer_diag"] == pytest.approx(0.0225)


def test_topology_fans_boundary_and_standard_filter():
    box = trimesh.creation.box()
    open_mesh = box.submesh([[0]], append=True)
    assert bench._manifold(open_mesh) == (True, True, False)
    touching = trimesh.util.concatenate([box, box.copy().apply_translation([1, 1, 1])])
    touching.merge_vertices()
    assert bench._manifold(touching) == (True, False, True)
    shared_edge = trimesh.util.concatenate([box, box.copy().apply_translation([1, 1, 0])])
    shared_edge.merge_vertices()
    assert bench._manifold(shared_edge) == (False, False, False)
    floater = box.copy().apply_scale(0.02).apply_translation([2, 0, 0])
    both = trimesh.util.concatenate([box, floater])
    before = bench.topology(both)
    after = bench.topology(bench.postprocess(both))
    assert before["floaters"] == 1 and before["faces"] == 24
    assert before["watertight"] and before["vertex_manifold"]
    assert after["floaters"] == 0 and after["faces"] == 12
    assert len(both.faces) == 24


def test_preprocessing_compares_support_and_feature_values_separately():
    coords = np.array([[0, 0, 0], [1, 1, 1]])
    grid = {
        "keys": np.array([0, 1]),
        "features": np.eye(2),
        "area": 3.0,
        "vertices": 4,
        "faces": 2,
        "fingerprint": "x",
    }
    latent = {"shape": np.eye(2), "occupancy": coords, "coords": coords, "ss": np.ones((2,))}
    perm = {**latent, "shape": np.eye(2)[::-1], "coords": coords[::-1]}
    diff = bench.compare_targets(grid, grid, latent, perm)
    assert diff["shape_rmse_union"] == 0 and diff["ss_changed"] == 0
    assert diff["tokens"]["xor"] == 0
    changed = {**latent, "coords": np.array([[0, 0, 0], [2, 2, 2]]), "ss": np.zeros((2,))}
    diff = bench.compare_targets(grid, grid, latent, changed)
    assert diff["shape_rmse_common"] == 0 and diff["shape_rmse_union"] == pytest.approx(
        np.sqrt(1 / 3)
    )
    assert diff["tokens"]["xor"] == 2 and diff["tokens"]["iou"] == pytest.approx(1 / 3)
    assert diff["ss_rmse"] == 1 and diff["voxels"]["xor"] == 0


def test_failures_paired_scans_and_noise_balance():
    rows = [
        {"asset_id": scan_id, "seed": seed, "noise": noise, "success": True, "f2": 0.6}
        for scan_id in ("a", "b")
        for noise in (0, 1)
        for seed in (17, 42)
    ]
    alt = [{**r, "f2": 0.8, "success": r["asset_id"] == "a"} for r in rows]
    summary = bench.summarize(alt)
    assert summary["f2"] == pytest.approx(0.4)
    assert summary["f2_success"] == pytest.approx(0.8)
    assert summary["failure_rate"] == 0.5
    paired = bench.paired_bootstrap(alt, rows)
    assert paired["f2"]["delta_pp"] == pytest.approx(-20)
    assert paired["f2"]["ci95_pp"] == pytest.approx([-60, 20])
    assert paired["scans"] == 2 and paired["by_seed"]["17"]["failure_rate"]["delta_pp"] == 50
    assert paired == bench.paired_bootstrap(alt[::-1], rows)
    with pytest.raises(ValueError, match="duplicate"):
        bench.paired_bootstrap(alt + [alt[0]], rows)
    with pytest.raises(ValueError, match="missing"):
        bench.paired_bootstrap(alt[:-1], rows)
    with pytest.raises(ValueError, match="incomplete"):
        bench.paired_bootstrap(alt[:-1], rows[:-1])
    assert bench.summarize([{"success": False}])["f2_success"] is None


def test_file_evaluation_keeps_export_failure_and_rejects_dev_leak(tmp_path):
    mesh = tmp_path / "shape.ply"
    trimesh.creation.box().export(mesh)
    scan_row = {**scan("test"), "mesh_path": str(mesh)}
    bench._write(tmp_path / "manifests/GSO.jsonl", [scan_row])
    exports = [
        {"asset_id": "gso-test", "arm": "Base", "seed": 17, "noise": n, "path": str(path)}
        for n, path in enumerate([mesh, tmp_path / "missing.ply"])
    ]
    folder = tmp_path / "outputs/GSO/Base-17"
    bench._write(folder / "exports.jsonl", exports)
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps({"dev_ids": ["dev"], "rotation": np.eye(3).tolist()}))
    measured = bench.evaluate(tmp_path, "Base", limit=1, noises=(0, 1))
    assert measured[0]["success"] and measured[0]["native"]["f2"] > 0.99
    assert measured[0]["post"]["faces"] == 12
    assert not measured[1]["success"] and measured[1]["f2"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        bench.evaluate(tmp_path, "Base", limit=1)
    with pytest.raises(ValueError, match="development"):
        bench.lock_alignment(tmp_path, [scan_row], exports)


def test_auxiliary_never_substitutes_a_caption():
    def ulip(points, image, caption):
        assert points.shape == (10_000, 6)
        np.testing.assert_allclose(np.linalg.norm(points[:, :3], axis=1).max(), 1, atol=1e-6)
        return [1, 0], [0.5, 0.5], [0, 1]

    mesh = trimesh.creation.box()
    im = Image.new("RGB", (8, 8))
    result = bench.auxiliary_alignment(mesh, im, ulip=ulip)
    assert result == {"ulip_i": pytest.approx(np.sqrt(0.5))}
    assert bench.auxiliary_alignment(mesh, im, ulip=ulip, caption="box")["ulip_t"] == 0


def test_calibration_family_aliases_block_development_scan():
    rows = [{**scan(k), "mesh_path": k + ".obj"} for k in ("a", "b", "c", "d")]
    validation = {r["asset_id"] for r in rows}
    exclusions = [scan("alias", sha256="A"), scan("sibling")]
    lineages = {"gso-b": "family", "gso-sibling": "family"}
    dev = bench.development_scans(rows, validation, exclusions, lineages, count=2)
    assert {r["asset_id"] for r in dev} == {"gso-c", "gso-d"}
    with pytest.raises(ValueError, match="validation"):
        bench.development_scans(rows, validation, exclusions, lineages, count=3)


def test_global_acceptance_is_explicit():
    a, b = raw("a"), raw("b")
    kwargs = {"lineages": {}, "excluded": [], "n_train": 1, "n_test": 1}
    for score in (None, {}, {"accepted": False}, {"accepted": True, "reject_reasons": ["x"]}):
        with pytest.raises(ValueError, match="quota"):
            bench.build_splits([a, b], [{**accepted(a), "score": score}], [scan("x")], **kwargs)
    with pytest.raises(ValueError, match="duplicate accepted"):
        bench.build_splits([a, b], [accepted(a)] * 2, [scan("x")], **kwargs)


def test_project_cost_counts_frozen_base_once():
    stages = [
        {"arm": a, "stage": s, "seconds_per_step": 2.0} for a in "RSG" for s in ["ss", "shape"]
    ]
    exports = [{"arm": a, "seconds": 3.0} for a in ("R", "S", "G", "Base")]
    cost = bench.project_gpu_hours(stages, exports)
    assert cost["stage_updates"] == 18000 and cost["exports"] == 2560
    assert cost["training_gpu_h"] == pytest.approx(10)
    assert cost["inference_gpu_h"] == pytest.approx(2560 * 3 / 3600)
    with pytest.raises(ValueError):
        bench.project_gpu_hours(stages[:-1], exports)
    with pytest.raises(ValueError):
        bench.project_gpu_hours(stages, exports[:-1])


def test_aggregate_reuses_frozen_outputs_across_seeds(tmp_path):
    for arm, seed, f2 in (("Base", 17, 0.5), ("G", 17, 0.6), ("G", 42, 0.8)):
        folder = tmp_path / f"outputs/GSO/{arm}-{seed}"
        bench._write(
            folder / "scores.jsonl",
            [
                {"asset_id": "a", "noise": i, "seed": seed, "arm": arm, "f2": f2, "success": True}
                for i in (0, 1)
            ],
        )
    result = bench.aggregate(tmp_path, seeds=(17, 42), arms=("G", "Base"))
    assert result["arms"]["Base"]["n"] == 2
    assert result["arms"]["G"]["n"] == 4
    diff = result["comparisons"]["G-Base"]
    assert diff["f2"]["delta_pp"] == pytest.approx(20)
    assert diff["by_seed"]["42"]["f2"]["delta_pp"] == pytest.approx(30)
