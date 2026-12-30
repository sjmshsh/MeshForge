"""Regression coverage for the sealed-gallery and equal-budget protocols."""

import math
from collections import Counter

import numpy as np
import pytest

from meshforge.contracts import (
    AlignmentMetrics,
    AnnotationRecord,
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
    RepairResult,
)
from meshforge.eval import TrainConfig
from meshforge.eval.mixture_flywheel import (
    FIVE_WAY,
    SWEEP,
    gallery_slices,
    in_plan,
    joint_lineages,
    profile,
    round_two_arms,
    slice_metrics,
    study_arms,
    summarize,
    validation_plan,
)


def asset(uid, *, source="real_raw", split="train", category="bowl", **kwargs):
    return AssetRecord(
        asset_id=uid,
        mesh_path=uid + ".glb",
        source=source,
        audit=AuditReport(face_count=300),
        annotation=AnnotationRecord(category=category, materials=["plastic"]),
        score=QualityScore(accepted=True, overall_score=0.85),
        extra={"split": split},
        **kwargs,
    )


def identity(rows):
    return {r.asset_id: r.asset_id for r in rows}


def test_global_embedding_and_effective_digest_chain(tmp_path):
    rows = [asset(k) for k in "abcd"]
    for i, row in enumerate(rows):
        angle = 0.34 * i
        dino = tmp_path / f"dino-{i}.npy"
        shape = tmp_path / f"shape-{i}.npy"
        np.save(dino, np.array([math.cos(angle), math.sin(angle)]))
        np.save(shape, np.array([1.0, 0.0] if i < 3 else [0.0, 1.0]))
        row.alignment = AlignmentMetrics(embedding_path=str(dino))
        row.trimodal_scores = {"embedding_dino_path": str(dino), "embedding_3d_path": str(shape)}
    groups = joint_lineages(rows)
    # Two adjacent joint-cosine edges cross the cutoff despite DINO alone missing both.
    assert groups["a"] == groups["c"] != groups["d"]
    rows[-1].extra["effective_sha256"] = "abc"
    side = asset("a", sha256="ABC")
    groups = joint_lineages(rows, [side])
    assert len(set(groups.values())) == 1
    with pytest.raises(ValueError, match="missing parent"):
        joint_lineages(rows, [asset("missing")])


def study_inputs():
    raw = [asset(f"raw{i}") for i in range(22)]
    raw[0].audit.recommended_tier = "l1_fixed"
    baked = [
        asset(f"b{i}", watertight_bake={"success": True, "is_watertight": True}) for i in range(20)
    ]
    synth = [asset(f"s{i}", source="gen3d_bootstrap") for i in range(10)]
    train = raw + baked + synth
    return train, raw, baked, identity(train)


def test_equal_budgets_and_nested_mixtures():
    train, raw, baked, groups = study_inputs()
    groups["raw2"] = groups["raw1"]
    arms = study_arms(train, raw, baked, groups, [], budget=20)
    assert set(arms) == set(FIVE_WAY + SWEEP)
    for rows in arms.values():
        assert len(rows) == len({groups[r.asset_id] for r in rows}) == 20
    assert all(not r.watertight_bake for r in arms["l1a_curated"])
    assert raw[0] not in arms["drop_only"]
    assert arms["meshforge_v1_full"] == arms["mix_30"]
    generated = [
        {r.asset_id for r in arms[k] if r.source == AssetSource.GEN3D_BOOTSTRAP} for k in SWEEP
    ]
    assert list(map(len, generated)) == [0, 3, 6, 10]
    assert generated[0] < generated[1] < generated[2] < generated[3]


def test_refuse_bad_budgets_versions_and_leaks():
    train, raw, baked, groups = study_inputs()
    with pytest.raises(ValueError, match="multiple"):
        study_arms(train, raw, baked, groups, [], budget=19)
    groups["held"] = groups["b3"]
    with pytest.raises(ValueError, match="held-out"):
        study_arms(train, raw, baked, groups, ["held"], budget=20)
    raw[2].repair = RepairResult()
    with pytest.raises(ValueError, match="unedited"):
        study_arms(train, raw, baked, groups, [], budget=20)
    raw[2].repair = None
    baked[0].watertight_bake["is_watertight"] = False
    with pytest.raises(ValueError, match="watertight"):
        study_arms(train, raw, baked, groups, [], budget=20)


def scores(uid, rank=1, error=0.15, pixels=10):
    return dict(
        asset_id=uid,
        depth_absrel=error,
        depth_delta_1_25=0.8,
        normal_mean_angular_error_deg=30.0,
        normal_below_11_25_deg=0.2,
        depth_pixels=pixels,
        normal_pixels=5,
        text_to_3d_rank=rank,
        **{"3d_to_text_rank": 1},
    )


def diagnostics():
    val = [asset(i, split="val") for i in "xyz"]
    val[-1].audit.aspect_ratio_max = 2.5
    val[-1].audit.face_count = 10000
    val[-1].annotation.materials = ["METALLIC"]
    tables = {s: [scores("x", r), scores("y"), scores("z")] for s, r in enumerate([3, 1, 2])}
    return val, tables


def test_diagnose_then_freeze_profiles_and_tail():
    val, tables = diagnostics()
    plan, diag = validation_plan(val, tables, top_k=1, min_support=2, budget=2)
    assert diag[0]["retrieval_rank"] == 2
    assert plan["diagnostics"] == 3 and plan["buckets"][0]["support"] == 2
    assert profile(val[-1]) == {
        "category": "elongated or flat object",
        "complexity_bin": "detailed",
        "material_tags": ["metal"],
    }
    assert not in_plan(val[-1], plan)
    test = [asset("a", split="test"), asset("b", split="test", category="shoe")]
    test[1].audit.aspect_ratio_max = 3
    train = [asset("t1"), asset("t2"), asset("t3", category="shoe")]
    assert gallery_slices(test, train, plan) == {
        "overall": ["a", "b"],
        "long_tail": ["b"],
        "hard_bucket": ["a"],
    }


@pytest.mark.parametrize(
    "bad", ["missing", "split", "duplicate", "foreign", "invalid_rank", "bad_seed"]
)
def test_validation_must_be_complete_and_isolated(bad):
    val, tables = diagnostics()
    if bad == "missing":
        tables[0].pop()
    elif bad == "split":
        val[0].extra["split"] = "test"
    elif bad == "duplicate":
        tables[0].append(tables[0][0])
    elif bad == "foreign":
        tables[1][0]["asset_id"] = "held"
    elif bad == "invalid_rank":
        tables[2][0]["text_to_3d_rank"] = 99
    else:
        tables[0][0]["depth_absrel"] = float("nan")
    with pytest.raises(ValueError):
        validation_plan(val, tables, min_support=1)


def test_matched_round_two_requires_realized_profiles_and_shared_slots():
    val, tables = diagnostics()
    plan, _ = validation_plan(val, tables, top_k=1, min_support=2, budget=2)
    baseline = [asset(i) for i in "abcd"]
    methods = ["gen3d_bootstrap", "agent_pcg"]
    controls = [asset("c" + i, source=i) for i in methods]
    targets = [asset("t" + i, source=i, mining_round=2) for i in methods]
    groups = identity(baseline + controls + targets)

    def build():
        return round_two_arms(baseline, controls, targets, plan, groups, [])

    arms = build()
    assert len(arms["targeted_add"]) == len(arms["random_add"]) == 4
    for a, b, c in zip(baseline, arms["random_add"], arms["targeted_add"], strict=True):
        assert (a == b == c) or (b in controls and c in targets and b.source == c.source)
    assert sum(r in targets for r in arms["targeted_add"]) == 2
    targets[-1].audit.aspect_ratio_max = 3
    with pytest.raises(ValueError, match="measured target"):
        build()
    groups["a"] = "b"
    with pytest.raises(ValueError, match="lineage"):
        build()


def test_pool_pixels_and_keep_full_gallery_distractors():
    table = [scores(str(i), pixels=1) for i in range(6)]
    table[-1] = scores("5", rank=6, error=0.75, pixels=5)
    slices = {"overall": list("012345"), "hard_bucket": ["5"]}
    result = slice_metrics(table, slices)
    assert result["overall"]["depth_absrel"] == pytest.approx(0.45)
    assert result["hard_bucket"]["text_to_3d_r5"] == 0
    assert result["hard_bucket"]["3d_to_text_r1"] == 1
    with pytest.raises(ValueError, match="empty"):
        slice_metrics(table, dict(slices, long_tail=[]))


def test_sample_std_and_budget_guards():
    runs = [
        {
            "arm": "a",
            "train_N": 20,
            "train_views": 80,
            "train_sha256": "f",
            "config": {"steps": 8, "seed": i},
            "test": [scores("x", error=i / 10)],
        }
        for i in (1, 2, 3)
    ]
    slices = {"overall": ["x"]}
    metric = summarize(runs, slices, [1, 2, 3])["a"]["summary"]["overall"]["depth_absrel"]
    assert metric == pytest.approx({"mean": 0.2, "std": 0.1})
    with pytest.raises(ValueError, match="missing"):
        summarize(runs[1:], slices, [1, 2, 3])
    runs[0]["config"]["steps"] = 9
    with pytest.raises(ValueError, match="budgets"):
        summarize(runs, slices, [1, 2, 3])


def test_calibrated_scale_and_epoch_coverage():
    torch = pytest.importorskip("torch")
    from meshforge.eval.flywheel_v1 import _batches, orbit_radius

    views = [{"R": np.diag([d, 1, d]), "T": [0, 0, 6.8]} for d in (1, -1)]
    assert orbit_radius(views) == pytest.approx(2)
    with pytest.raises(ValueError, match="degenerate"):
        orbit_radius([views[0]] * 2)
    cfg = TrainConfig(seed=17, steps=360, batch_size=16)
    for size, n in [(180, 32), (720, 8)]:
        draws = torch.cat(list(_batches(size, cfg))).tolist()
        assert Counter(draws) == dict.fromkeys(range(size), n)


def test_frozen_features_train_and_score_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from meshforge.eval.flywheel_v1 import FrozenPool, evaluate_probes, fit_probes

    rows = []
    for i in range(4):
        key = str(i)
        caption = f"caption {i // 2}"
        rows.append({"asset_id": key, "caption": caption, "key": key})
        torch.save(
            {
                "key": key,
                "caption": caption,
                "image": torch.randn(6),
                "text": torch.randn(8),
                "depth": torch.ones(2, 4, 4),
                "normal": torch.ones(2, 3, 4, 4),
                "features": [torch.randn(2, 3, 2, 2)],
            },
            tmp_path / f"{key}.pt",
        )
    pool = FrozenPool(rows, tmp_path, torch.device("cpu"))
    decoder, adapter, loss = fit_probes(pool, TrainConfig(steps=2, batch_size=2))
    assert all(map(math.isfinite, loss.values()))
    table = evaluate_probes(decoder, adapter, pool)
    assert [r["asset_id"] for r in table] == list("0123")
    assert all(1 <= r["text_to_3d_rank"] <= 3 and r["normal_pixels"] == 32 for r in table)
    rows[0]["caption"] = "other"
    with pytest.raises(ValueError, match="mismatched"):
        FrozenPool(rows, tmp_path, torch.device("cpu"))
