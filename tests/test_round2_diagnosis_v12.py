"""Round-2 controls, data isolation, actual sampling and CPU-only replay."""

from copy import deepcopy

import numpy as np
import pytest

from meshforge.contracts import (
    AnnotationRecord,
    AssetRecord,
    AuditReport,
    QualityScore,
    RenderBundle,
)
from meshforge.eval import round2_diagnosis as study


def asset(i, *, synth=False):
    uid = f"{'s' if synth else 'r'}{i:04d}"
    extra = {}
    if synth:
        extra = {
            "shape_model": "Hunyuan3D-2mini",
            "studio_model": "sdxl-turbo",
            "steps": 30,
            "octree_resolution": 192,
            "stages": {"after": {"accepted": True, "audit": {"face_count": 35000}}},
            "generation": {
                "batch": "one",
                "face_budget": 35000,
                "sampler": "flow",
                "prompt_template": "studio {object}",
                "render": "studio",
                "gates": {"quality": 0.65},
            },
        }
    return AssetRecord(
        asset_id=uid,
        source="gen3d_bootstrap" if synth else "real_salvaged",
        dataset_source="gen3d_bootstrap" if synth else "objaverse",
        mesh_path=f"{uid}.glb",
        render=RenderBundle(output_dir=uid, num_views=6),
        audit=AuditReport(face_count=11000, aspect_ratio_max=1 if i % 2 else 3),
        annotation=AnnotationRecord(
            detailed_caption=f"caption {uid}", materials=["metal" if i % 4 < 2 else "glass"]
        ),
        score=QualityScore(accepted=True, overall_score=0.8),
        extra=extra,
    )


@pytest.fixture(scope="module")
def pools():
    real = [asset(i) for i in range(700)]
    generated = [asset(i, synth=True) for i in range(144)]
    groups = {r.asset_id: r.asset_id for r in real + generated}
    groups.update(previous="r0000", calibrated="r0001")
    return real, generated, groups


def plan(real, generated, groups):
    return study.plan_study(
        real, generated, groups, exclude=["previous"], exclude_from_test=["calibrated"]
    )


def validation(design):
    digest = study._digest(design)
    return [
        {
            "asset_id": uid,
            "gallery": g,
            "seed": seed,
            "plan_sha256": digest,
            "train_sha256": study._digest(s["train"]),
            "arm": study.BASELINE,
            "split": "val",
            "text_to_3d_rank": 2 if "metal" in design["buckets"][uid] else 1,
        }
        for g, s in design["splits"].items()
        for seed in study.SEEDS
        for uid in s["val"]
    ]


@pytest.fixture(scope="module")
def lock(pools):
    design = plan(*pools)
    return study.seal_study(design, validation(design))


def test_joint_holdout_and_slot_matching(pools, lock):
    real, generated, groups = pools
    design = plan(real[::-1], generated[::-1], groups)
    assert lock == study.seal_study(design, validation(design))
    splits = lock["study"]["splits"].values()
    test = {i for split in splits for i in split["test"]}
    assert len(test) == 300
    assert not test & {"r0000", "r0001"}
    assert len({tuple(s["train"]) for s in splits}) == 3
    assert len({tuple(s["val"]) for s in splits}) == 3
    for split in splits:
        assert len(set(split["train"] + split["val"])) == 280
        assert not set(split["train"] + split["val"]) & (test | {"r0000"})
        assert len(split["test"]) == len(split["val"]) == 100
        assert 0 < split["random_hits"] < 40
        assert set(split["hard"]) == {i for i in split["test"] if "metal" in design["buckets"][i]}
        assert all("metal" in design["buckets"][i] for i in split["targeted"])
        assert len(study.ARMS) == 8
        for name, arm in study.ARMS.items():
            roster = study.training_ids(split, arm)
            real_n = 140 if name.startswith("replace") else 180
            assert len(roster) == len(set(roster))
            assert roster[:real_n] == split["train"][:real_n]
            assert len(roster[real_n:]) == (0 if name.startswith("real") else 40)
            if arm.selection != "real":
                assert roster[real_n:] == split[arm.selection]
            assert arm.steps == (440 if name.endswith("440") else 360)
            assert arm.low_dose == ("w10" in name)
            slots = study.budget(arm)
            assert slots["synthetic_slots_per_head"] == (
                0 if arm.selection == "real" else (576 if arm.low_dose else 1280)
            )
            assert (
                slots["real_slots_per_head"] + slots["synthetic_slots_per_head"] == arm.steps * 16
            )


def test_bad_inventory_and_cross_gallery_leakage(pools):
    real, synth, groups = pools
    with pytest.raises(ValueError, match="lineage"):
        plan(real, synth, {**groups, "s0000": "r0002"})
    with pytest.raises(ValueError, match="incomplete"):
        plan(real, synth, {})
    with pytest.raises(ValueError, match="exclusive"):
        plan(real[:580], synth, groups)
    rejected = deepcopy(real[0])
    rejected.score.reject_reasons.append("invalid_surface")
    with pytest.raises(ValueError, match="quality"):
        plan([rejected, *real[1:]], synth, groups)
    gso = real[0].model_copy(update={"dataset_source": "gso"})
    with pytest.raises(ValueError, match="Objaverse"):
        plan([gso, *real[1:]], synth, groups)
    design = plan(*pools)
    design["splits"]["g1"]["train"][0] = design["splits"]["g2"]["test"][0]
    with pytest.raises(ValueError, match="leakage"):
        study.seal_study(design, validation(design))


def test_exclusive_validation_reserves_every_gallery_before_training(pools):
    real, synth, groups = pools
    extra = [asset(i) for i in range(len(real), 881)]
    exclusive = study.plan_study(
        real + extra,
        synth,
        {**groups, **{r.asset_id: r.asset_id for r in extra}},
        exclude=["previous"],
        exclude_from_test=["calibrated"],
        exclusive_validation=True,
    )
    splits = exclusive["splits"].values()
    held = {uid for s in splits for uid in s["test"] + s["val"]}
    assert len(held) == 600
    assert not held.intersection(uid for s in splits for uid in s["train"])
    study.seal_study(exclusive, validation(exclusive))


@pytest.mark.parametrize(
    "field", ["batch", "sampler", "prompt_template", "render", "gates", "face_budget"]
)
def test_reject_mixed_generation(pools, field):
    real, synth, groups = pools
    changed = deepcopy(synth[0])
    changed.extra["generation"][field] = "other"
    with pytest.raises(ValueError, match="generation"):
        plan(real, [changed, *synth[1:]], groups)


def test_provenance_must_agree_with_observed_mesh_and_render(pools):
    real, synth, groups = pools
    changed = deepcopy(synth[0])
    changed.render.num_views = 4
    with pytest.raises(ValueError, match="generation"):
        plan(real, [changed, *synth[1:]], groups)
    changed = deepcopy(synth[0])
    changed.extra["stages"]["after"]["audit"]["face_count"] = 35001
    with pytest.raises(ValueError, match="generation"):
        plan(real, [changed, *synth[1:]], groups)


def test_shortage_and_wrong_baseline_do_not_fall_back_to_random(pools):
    real, synth, groups = pools
    design = plan(real, synth[:60], groups)
    rows = validation(design)
    with pytest.raises(ValueError, match="30 measured matches"):
        study.seal_study(design, rows)
    rows[0]["train_sha256"] = "changed"
    with pytest.raises(ValueError, match="roster"):
        study.seal_study(design, rows)


def test_only_validation_misses_count():
    labels = dict(enumerate(["too small"] * 9 + ["hard"] * 10 + ["easy"] * 81))
    rows = [
        {
            "asset_id": i,
            "arm": study.BASELINE,
            "split": "val",
            "seed": seed,
            "text_to_3d_rank": 2 if i < 19 else (100 if seed == 17 else 1),
            "depth_absrel": 0 if i < 19 else 1000,
        }
        for i in labels
        for seed in study.SEEDS
    ]
    result = study.mine_buckets(labels, rows)
    assert [r["bucket"] for r in result] == ["hard", "easy"]
    assert result[0]["support"] == 10
    assert result[0]["error_rate"] == 1
    assert result[1]["error_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="support"):
        study.mine_buckets(labels, rows, min_support=9)
    for change in ({"split": "test"}, {"arm": study.PRIMARY}, {"text_to_3d_rank": 101}):
        with pytest.raises(ValueError, match="contaminated"):
            study.mine_buckets(labels, [dict(rows[0], **change), *rows[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        study.mine_buckets(labels, rows[1:])
    with pytest.raises(ValueError, match="contaminated"):
        study.mine_buckets(labels, rows + rows[:1])


@pytest.mark.parametrize("views", [1, 4])
def test_ten_percent_coverage_and_paired_streams(views):
    torch = pytest.importorskip("torch")
    batches = torch.stack(list(study.low_dose_batches(17, views)))
    assert batches.shape == (360, 16)
    assert torch.equal(batches, torch.stack(list(study.low_dose_batches(17, views))))
    assert not torch.equal(batches, torch.stack(list(study.low_dose_batches(42, views))))
    counts = (batches >= 180 * views).sum(dim=1)
    assert set(counts.tolist()) == {1, 2}
    assert counts.sum().item() == 576
    assert (counts.view(-1, 5).sum(dim=1) == 8).all()
    assert set(batches.flatten().tolist()) == set(range(220 * views))


def predictions(lock):
    for g, split in lock["study"]["splits"].items():
        for arm, spec in study.ARMS.items():
            train_hash = study._digest(study.training_ids(split, spec))
            for seed in study.SEEDS:
                for i, uid in enumerate(split["test"]):
                    yield {
                        "asset_id": uid,
                        "arm": arm,
                        "gallery": g,
                        "split": "test",
                        "lock_sha256": lock["sha256"],
                        "train_sha256": train_hash,
                        "seed": seed,
                        "text_to_3d_rank": 1 if arm == study.PRIMARY and seed == 17 else 2,
                        "depth_pixels": 99 if i == 0 else 1,
                        "depth_absrel": 0.1 if i == 0 else 0.3,
                    }


def test_replay_matches_hand_calculation_and_pairs_seeds(lock):
    items = list(predictions(lock))
    assert len(items) == 7200
    result = study.replay(lock, reversed(items), resamples=200)
    assert result == study.replay(lock, items, resamples=200)
    assert result["probes"] == 72
    delta = result["contrasts"]["primary"]
    r1 = delta["hard_text_to_3d_r1_pct"]
    assert r1["mean"] == pytest.approx(100 / 3)
    assert r1["sd"] == pytest.approx(np.std([100, 0, 0] * 3, ddof=1))
    assert r1["ci95"] == pytest.approx([100 / 3, 100 / 3])
    assert r1["per_gallery"]["g3"]["per_seed"] == {"17": 100, "42": 0, "73": 0}
    assert result["arms"][study.BASELINE]["overall_depth_absrel"]["mean"] == pytest.approx(0.2)
    assert delta["overall_depth_absrel"]["ci95"] == [0, 0]


def test_replay_refuses_missing_mismatched_or_repeated_data(lock):
    items = list(predictions(lock))
    with pytest.raises(ValueError, match="incomplete"):
        study.replay(lock, items[:-1])
    with pytest.raises(ValueError, match="repeated"):
        study.replay(lock, items + items[:1])
    with pytest.raises(ValueError, match="pixel"):
        study.replay(lock, [dict(items[0], depth_pixels=1), *items[1:]])
    with pytest.raises(ValueError, match="invalid test"):
        study.replay(lock, [dict(items[0], depth_absrel=float("nan"))])
    altered = deepcopy(lock)
    altered["study"]["splits"]["g1"]["hard"].pop()
    with pytest.raises(ValueError, match="lock changed"):
        study.replay(altered, items)
    altered["sha256"] = study._digest(altered["study"])
    with pytest.raises(ValueError, match="selection differs"):
        study.replay(altered, items)


def test_sealed_baseline_weights_reused_on_test(tmp_path, pools, monkeypatch):
    torch = pytest.importorskip("torch")
    from meshforge.eval import flywheel_v1

    design = plan(*pools)
    split = design["splits"]["g1"]
    requested = []
    rows = {
        r.asset_id: {
            "asset_id": r.asset_id,
            "key": r.asset_id,
            "caption": r.annotation.detailed_caption,
        }
        for r in pools[0]
    }

    class TinyPool:
        def __init__(self, examples, directory, device):
            self.ids = [row["asset_id"] for row in examples]
            requested.append(self.ids)
            self.pyramid = [torch.empty(1, 8)]
            self.images = self.texts = torch.empty(len(examples), 8)
            self.views = 4

    def fit(pool, cfg):
        assert pool.ids == split["train"]
        assert (cfg.seed, cfg.steps, cfg.batch_size) == (17, 360, 16)
        return flywheel_v1.DenseDecoder((8,)), flywheel_v1.DualAdapter(8, 8), {}

    def score(decoder, adapter, pool):
        assert not decoder.training and not adapter.training
        return [{"asset_id": uid, "text_to_3d_rank": 1} for uid in pool.ids]

    monkeypatch.setattr(flywheel_v1, "FrozenPool", TinyPool)
    monkeypatch.setattr(flywheel_v1, "fit_probes", fit)
    monkeypatch.setattr(flywheel_v1, "evaluate_probes", score)
    kwargs = {"rank": 0, "world_size": 72, "device": "cpu"}
    val = study.run_shard(design, rows, tmp_path, validation=True, **kwargs)
    assert requested == [split["val"], split["train"]]
    other = [r for r in validation(design) if (r["gallery"], r["seed"]) != ("g1", 17)]
    sealed = study.seal_study(design, val + other)
    monkeypatch.setattr(flywheel_v1, "fit_probes", lambda *_: pytest.fail("refitted baseline"))
    result = study.run_shard(sealed, rows, tmp_path, validation=False, **kwargs)
    assert requested[-1] == split["test"]
    assert [r["asset_id"] for r in result] == split["test"]
    (tmp_path / "probes" / "g1-17.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        study.run_shard(sealed, rows, tmp_path, validation=False, **kwargs)
