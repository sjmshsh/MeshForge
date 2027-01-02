"""CPU invariants for the equal-budget 4D recipe and its offline evidence."""

import json
from dataclasses import replace

import numpy as np
import pytest

from meshforge.dynamic4d import downstream_recipe_4d as recipe


@pytest.fixture(scope="module")
def example():
    return recipe.procedural_clip(3)


@pytest.mark.parametrize(
    "fault,offset", [("desync", 1), ("desync", 2), ("flicker", 1), ("pose_jump", 1)]
)
def test_gate_is_observation_based_and_master_is_unchanged(example, fault, offset):
    raw = recipe.corrupt(example, fault, offset)
    assert recipe.temporal_gate(raw) == (fault,)
    assert recipe.temporal_gate(example) == ()
    if fault == "pose_jump":
        assert np.array_equal(raw.rgb, example.rgb)
        assert not np.array_equal(recipe.scene_flow(raw), recipe.scene_flow(example))
    else:
        assert not np.array_equal(raw.rgb, example.rgb)
        assert np.array_equal(raw.depth, example.depth)


def test_analytic_translation_ego_and_object_motion(example):
    flow = recipe.scene_flow(example)
    assert flow.shape == (23, 108, 192, 3)
    for t in (0, 10, 22):
        valid = (example.depth[t] >= 0.5) & (example.depth[t] <= 80)
        assert (flow[t, ~valid] == 0).all()
        for label in (0, 1, 2):
            mask = valid & (example.ids[t] == label)
            assert mask.any()
            delta = example.cameras[t, :3, 3] - example.cameras[t + 1, :3, 3]
            if label:
                p = example.poses[:, label - 1, :3, 3]
                delta += p[t + 1] - p[t]
            assert np.allclose(flow[t, mask], delta, atol=1e-6)


def test_rotating_body_and_camera_frames(example):
    poses = np.tile(np.eye(4), (2, 2, 1, 1))
    poses[1, 0, :2, :2] = [[0, -1], [1, 0]]
    cameras = np.tile(np.eye(4), (2, 1, 1))
    cameras[1, :3, 3] = [0, 0, 1]
    clip = replace(
        example,
        depth=np.full((2, 1, 1), 2.0),
        ids=np.ones((2, 1, 1), int),
        k=np.eye(3),
        poses=poses,
        cameras=cameras,
    )
    # The ray hits (1, 1, 2). Rotation moves it to (-1, 1, 2) in the world.
    np.testing.assert_allclose(recipe.scene_flow(clip)[0, 0, 0], [-2, 0, -1])


def test_ate_samples_predicted_paths_and_keeps_off_screen_estimates():
    reference = np.tile([0.5, 0.5, 1.0], (6, 1, 1))
    flow = np.zeros((5, 1, 2, 3))
    flow[:, 0, 0, 0] = 1.0
    flow[:, 0, 1, 0] = 2.0
    expected = np.sqrt(np.mean(np.square([1, 3, 5, 7, 9])))
    assert recipe.track_ate(flow, np.eye(3), {0: reference}) == pytest.approx(expected)


def test_sequence_metrics_ignore_sky_and_respect_metric_thresholds(example):
    depth = example.depth[:-1].copy()
    flow = recipe.scene_flow(example)
    tracks = recipe.visible_tracks(example)
    assert set(tracks) == {0, 5, 10, 15}
    pred = flow.copy()
    pred[..., 0] += 0.15
    pred[depth == 0] = 900
    z = depth.copy()
    z[depth == 0] = 9
    results = recipe.sequence_metrics(z, pred, example, flow, tracks)
    assert results["AbsRel"] == 0
    assert results["delta_1.25"] == 1
    assert results["Acc_0.10m"] == 0
    assert results["Acc_0.25m"] == 1
    assert results["EPE3D_m"] == pytest.approx(0.15)
    assert results["actor_EPE3D_m"] == pytest.approx(0.15)
    assert results["ATE_3d_m"] > 0


def test_group_split_and_full_coverage_schedules():
    shapes = {f"drive-{i}": {f"body-{i}"} for i in range(66)}
    fit, test = recipe.split_drives(shapes)
    assert len(test) == 26 and not set(fit) & set(test)
    assert (fit, test) == recipe.split_drives(dict(reversed(list(shapes.items()))))
    shapes[test[0]] = shapes[fit[0]]
    with pytest.raises(ValueError, match="family"):
        recipe.split_drives(shapes)
    synth = [f"analytic-{i:02d}" for i in range(12)]
    plan = recipe.recipe_plan(fit, synth)
    raw, clean, additive, replacement = plan.values()
    assert raw == clean == fit
    assert additive == clean + synth[:4]
    assert len(set(replacement) & set(fit)) == 28
    assert set(replacement) - set(fit) == set(synth)
    for seed in (17, 42, 73):
        for count in (40, 44):
            schedule = recipe.sample_schedule(seed, count)
            assert schedule.shape == (400, 8, 2)
            assert np.array_equal(schedule, recipe.sample_schedule(seed, count))
            assert set(map(tuple, schedule.reshape(-1, 2))) == set(np.ndindex(count, 23))
    assert not np.array_equal(recipe.sample_schedule(17, 40), recipe.sample_schedule(42, 40))


def test_dual_head_learns_from_both_frames():
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        net = recipe.make_decoder(channels=12)
        first, second = [torch.randn(2, 12, 3, 4, requires_grad=True) for _ in range(2)]
        z, flow = net(first, second)
        assert z.shape == (2, 1, 18, 24) and (z > 0).all()
        assert flow.shape == (2, 3, 18, 24)
        target = torch.full_like(z, 10.0)
        target[:, :, :2] = 0
        ids = torch.zeros_like(z)
        ids[:, :, -6:] = 1
        loss = recipe.joint_loss(z, flow, target, torch.zeros_like(flow), ids)
        loss.backward()
        for x in (first, second, net.depth[1].weight, net.flow[1].weight):
            assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        assert (recipe.joint_loss(z, flow, target * 0, flow, ids) == 0).item()


def _scores():
    test = ["aa", "bb", "cc"]
    scores = {}
    for seed in recipe.SEEDS:
        arms = {}
        for i, arm in enumerate(recipe.ARMS):
            # The large common drive / seed effect must cancel before resampling.
            arms[arm] = {
                k: dict.fromkeys(recipe.METRICS, seed + j * 10.0 + i) for j, k in enumerate(test)
            }
        scores[str(seed)] = arms
    return test, scores


def test_bootstrap_pairs_by_drive_and_seed_before_resampling():
    test, scores = _scores()
    for by_arm in scores.values():
        rows = by_arm[recipe.ARMS[1]]
        by_arm[recipe.ARMS[1]] = dict(reversed(list(rows.items())))
    summary = recipe.summarize(scores, test)
    assert recipe.BOOTSTRAPS == 1000
    for label, size in (
        ("curated_minus_raw", 1),
        ("plus_10pct_minus_curated", 1),
        ("replace_30pct_minus_curated", 2),
    ):
        for key in ("delta", "lo", "hi"):
            assert summary["paired"][label][key]["EPE3D_m"] == size
    del scores["17"][recipe.ARMS[0]]["bb"]
    with pytest.raises(ValueError, match="Unpaired"):
        recipe.summarize(scores, test)


def test_canonical_replay_validates_pairing_and_coverage(tmp_path):
    test, scores = _scores()
    real = [f"r{i}" for i in range(40)]
    synth = [f"analytic-{i:02d}" for i in range(12)]
    plan = recipe.recipe_plan(real, synth)
    ledger = {
        "scores": scores,
        "plan": plan,
        "test": test,
        "evidence": {k: {"pair": k, "families": [k]} for k in real + test},
        "repairs": sorted(real, key=lambda k: recipe._digest("fault/" + k))[:10],
        "training": {
            str(seed): {
                arm: recipe._exposures(members, recipe.sample_schedule(seed, len(members)))
                for arm, members in plan.items()
            }
            for seed in recipe.SEEDS
        },
        "protocol": {
            "bootstrap": 1000,
            "bootstrap_seed": 2020,
            "steps": 400,
            "batch": 8,
            "seeds": [17, 42, 73],
        },
    }
    expected = recipe.replay(ledger)
    assert recipe.replay(json.loads(expected)) == expected
    path, dest = tmp_path / "input.json", tmp_path / "copy.json"
    path.write_bytes(expected)
    recipe.main(["replay", str(path), "--output", str(dest)])
    assert path.read_bytes() == dest.read_bytes()
    altered = json.loads(expected)
    altered["summary"]["paired"]["curated_minus_raw"]["lo"]["AbsRel"] = -1
    path.write_bytes(recipe._canonical(altered))
    with pytest.raises(ValueError, match="differs"):
        recipe.main(["replay", str(path)])
    altered = json.loads(expected)
    altered["evidence"]["aa"]["families"] = ["r1"]
    with pytest.raises(ValueError, match="shared object"):
        recipe.replay(altered)
    altered = json.loads(expected)
    altered["training"]["42"][recipe.ARMS[2]]["synthetic_pairs"] = 0
    with pytest.raises(ValueError, match="exposure"):
        recipe.replay(altered)
    plan[recipe.ARMS[2]][0] = "aa"
    with pytest.raises(ValueError, match="crosses split"):
        recipe.replay(ledger)


def test_ingestion_fails_closed_without_provenance(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"repo_id": "unverified"}))
    with pytest.raises(ValueError, match="pinned"):
        recipe._candidates(tmp_path, tmp_path, None)
