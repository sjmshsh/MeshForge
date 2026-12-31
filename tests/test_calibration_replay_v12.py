"""CPU checks for perturbation geometry, blind votes and item-level replay."""

import json

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from scipy.stats import kendalltau, spearmanr

from meshforge.eval import calibration as cal
from meshforge.eval.replay import (
    AssetEvalRecord,
    DriveEvalRecord,
    EvalRunManifest,
    Metric,
    TrackPrediction,
    cluster_means,
    read_items,
    recompute_summary_from_items,
    write_items,
)
from meshforge.geometry.audit_v1 import uv_quality
from meshforge.synth.sim2real import cmmd, dinov2_fid


def manifest(**kwargs):
    return EvalRunManifest(
        run_id="cpu",
        dataset_version="example-v1",
        model_versions={"judge": "v2"},
        prompt_version="blind-v1",
        camera_config={"views": 6, "size": [256, 256]},
        seeds=[11, 12],
        arms=["A", "B"],
        replicates=60,
        **kwargs,
    )


def test_uv_translation_seam_shear_and_collapsed_faces():
    tri = np.array([[[1, 0, 0], [2, 0, 0], [1, 1, 0]], [[2, 0, 0], [2, 1, 0], [1, 1, 0]]], float)
    uv = tri[:, :, :2].copy()
    np.testing.assert_allclose(cal.uv_jacobian_ratio(tri, uv + 1 / 16), 1)
    # Per-corner coordinates are unchanged by a lossless seam split.
    split = tri.reshape(-1, 3)[np.arange(6).reshape(2, 3)]
    np.testing.assert_allclose(cal.uv_jacobian_ratio(split, uv), 1)
    stretch = uv * [2, 0.5]
    np.testing.assert_allclose(cal.uv_jacobian_ratio(tri, stretch), 4)
    assert uv_quality([0.5, 0.5], stretch)[0] == 0
    assert np.isinf(cal.uv_jacobian_ratio(tri, uv * 0)).all()
    assert np.isnan(cal.uv_jacobian_ratio(tri * 0, uv)).all()
    with pytest.raises(ValueError):
        cal.uv_jacobian_ratio(tri, uv[:1])


def test_single_factor_surface_changes_preserve_source_and_uv():
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    f = np.array([[0, 1, 2], [2, 1, 3]])
    uv = v[f][:, :, :2]
    original = f.copy()
    assert cal.surface_patch(v[f], 0.005, [0, 0, 0]) is None
    mask, fraction = cal.surface_patch(v[f], 0.5, [0, 0, 0])
    assert fraction == 0.5
    np.testing.assert_array_equal(mask, [True, False])
    _, holes, u = cal.topology_perturbation(v, f, uv, mask, "topology_holes")
    np.testing.assert_array_equal(holes, f[1:])
    np.testing.assert_array_equal(u, uv[1:])
    _, flips, u = cal.topology_perturbation(v, f, uv, mask, "topology_flipped_normals")
    np.testing.assert_array_equal(flips[0], f[0, ::-1])
    np.testing.assert_allclose(u, v[flips][:, :, :2])
    vertices, faces, _ = cal.topology_perturbation(v, f, uv, mask, "topology_self_intersection")
    extra = vertices[faces[2:]]
    area = (
        np.linalg.norm(np.cross(extra[:, 1] - extra[:, 0], extra[:, 2] - extra[:, 0]), axis=1) / 2
    )
    assert area.sum() == pytest.approx(0.5)
    assert extra[:, :, 2].min() < 0 < extra[:, :, 2].max()
    np.testing.assert_array_equal(f, original)
    assert len(vertices) == 8 and len(faces) == 6


def test_all_three_patch_targets_have_measured_support():
    points = np.tile(np.eye(3), (200, 1, 1))
    for fraction in cal.DEFECTS["topology_holes"]:
        mask, measured = cal.surface_patch(points, fraction, np.ones(3) / 3)
        assert measured == pytest.approx(fraction)
        assert mask.mean() == pytest.approx(measured)


def test_reprojection_masks_occluded_pixels_and_uses_extrinsics():
    cam = {"K": [[100, 0, 50], [0, 100, 50], [0, 0, 1]], "R": np.eye(3).tolist(), "T": [0, 0, 4]}
    xyz = np.array([[1.0, 0, 0], [2, 3, 0]])
    xy = cal.project(xyz, cam)
    xy[1] = 1000
    assert cal.reprojection_residual(xyz, xy, cam, [True, False]) == 0
    assert cal.reprojection_residual(xyz, xy, cam, [False, False]) is None
    errors = []
    for angle in cal.DEFECTS["pose_extrinsic_error"]:
        pose = cal.corrupt_extrinsic(cam, np.zeros(3), angle)
        errors.append(cal.reprojection_residual(xyz, xy, pose, [True, False]))
    assert 0 < errors[0] < errors[1] < errors[2]
    applied = cal.intervention_magnitudes(np.ones((3, 3, 2)), 512, [cam, cam], np.zeros(3))
    assert applied["pose_extrinsic_error"] == pytest.approx([5, 15, 45])
    assert applied["texture_blur"] == pytest.approx([1, 2, 4], rel=0.001)
    assert applied["texture_uv_shift"] == pytest.approx([1, 4, 16])


def test_atlas_blur_and_caption_contradictions(tmp_path):
    pixels = np.zeros((64, 64, 3), np.uint8)
    pixels[16:48, 16:48, 0] = 255
    cal.prepare_atlas(Image.fromarray(pixels), tmp_path)
    images = [np.asarray(Image.open(tmp_path / f"blur{tier}.png")) for tier in (1, 2, 3)]
    assert all(not im[:, :, 1:].any() for im in images)
    assert images[0].std() > images[1].std() > images[2].std()
    caps = cal.caption_variants("red", "mug", "a handle", "green", "car")
    assert caps == [
        "red mug with a handle",
        "green mug with a handle",
        "red mug without a handle",
        "red car",
    ]


@pytest.mark.parametrize("scores", [[1, 2, 3, 4], [4, 3, 1, 1], [1, 1, 1, 2], [1, 3, 2, 1]])
def test_rank_ties_and_direction_match_scipy(scores):
    d = cal.rank_diagnostics(scores, higher_is_better=True)
    assert d["spearman"] == pytest.approx(-spearmanr(range(4), scores).statistic)
    assert d["kendall_b"] == pytest.approx(-kendalltau(range(4), scores).statistic)
    assert d["adjacent_inversion"] == pytest.approx(np.mean(np.diff(scores) > 0))
    assert d["severe_miss"] == int(scores[-1] >= scores[0])


def test_constant_judge_never_gets_credit():
    d = cal.rank_diagnostics([0.5] * 4)
    assert d["constant"] == d["severe_miss"] == d["adjacent_tie"] == 1
    assert d["spearman"] is None and d["kendall_b"] is None
    with pytest.raises(ValueError):
        cal.rank_diagnostics([0, np.nan, 2, 3])


def test_asset_jsonl_exact_per_seed_pairs_unavailable_and_tampering(tmp_path):
    m = manifest()
    rows = []
    for seed in m.seeds:
        for arm in m.arms:
            for i in range(4):
                kw = {"metrics": {"score": Metric(value=i + seed * (arm == "B"))}}
                if i == 1 and arm == "A":
                    kw = {"metrics": {"score": Metric(status="not_applicable", reason="no_uv")}}
                if i == 3 and arm == "B":
                    kw = {"status": "failed", "reason": "timeout"}
                rows.append(
                    AssetEvalRecord(
                        item_id=f"asset-{i}",
                        source_id=f"cluster-{i // 2}",
                        seed=seed,
                        arm=arm,
                        **kw,
                    )
                )
    path = tmp_path / "cases.jsonl"
    header = write_items(path, m, reversed(rows))
    out = recompute_summary_from_items(path)
    assert out == recompute_summary_from_items(rows, header)
    assert out["counts"]["metric_not_applicable"] == 2
    assert out["counts"]["failed"] == 2
    assert out["metric_reasons"] == {"no_uv": 2}
    for seed in m.seeds:
        pair = out["asset"]["test"]["by_seed"][str(seed)]["paired_deltas"]["B-A"]
        score = pair["metrics"]["score"]
        assert score["n"] == 2 and score["estimate"] == seed
        assert score["ci95"] == [seed, seed] and pair["excluded"] == 1
    pooled = out["asset"]["test"]["pooled"]["paired_deltas"]["B-A"]
    assert pooled["metrics"]["score"]["estimate"] == 11.5
    lines = path.read_text().splitlines()
    data = json.loads(lines[0])
    data["expected_counts"]["failed"] = 0
    path.write_text("\n".join([json.dumps(data), *lines[1:]]))
    with pytest.raises(ValueError, match="mismatch"):
        read_items(path)
    with pytest.raises(ValueError, match="Duplicate"):
        write_items(path, m, rows + rows[:1])
    with pytest.raises(ValueError, match="Incomplete design"):
        write_items(path, m, rows[:-1])
    with pytest.raises(ValueError, match="crosses splits"):
        write_items(path, m, [rows[0].model_copy(update={"split": "dev"}), *rows[1:]])


def test_clustered_resampling_keeps_correlated_views_together():
    units = [("x", {"score": 0})] * 100 + [("y", {"score": 1})] * 100
    result = cluster_means(units, replicates=300, seed=3)["score"]
    assert result["estimate"] == 0.5 and result["ci95"] == [0, 1]
    assert result == cluster_means(units[::-1], replicates=300, seed=3)["score"]


def test_disjoint_denominators_drive_replay_and_window_check(tmp_path):
    def track(frames, fp, t_vis, t_det):
        return TrackPrediction(frames=frames, fp=fp, t_vis=t_vis, t_det=t_det)

    rows = []
    m = manifest()
    for seed in m.seeds:
        for arm in m.arms:
            for i in range(3):
                rows.append(
                    DriveEvalRecord(
                        item_id=f"target-{i}",
                        source_id=f"parent-{i // 2}",
                        arm=arm,
                        seed=seed,
                        hard_occlusion=i == 0,
                        A=track(10, 1, 0, 0.1),
                        B=track(
                            20,
                            4,
                            None if i == 2 else 0,
                            None
                            if i == 2 or (i == 1 and arm == "A")
                            else (0.2 if arm == "A" else 0.7),
                        ),
                    )
                )
    path = tmp_path / "drive.jsonl"
    write_items(path, m, rows)
    out = recompute_summary_from_items(path)
    c = out["counts"]
    assert (c["full_frame"], c["paired_emergence"], c["difference_in_differences"]) == (360, 8, 4)
    assert c["four_detections"] == 2 and c["joint_detections"] == 6
    group = out["drive"]["test"]["pooled"]
    a = group["arms"]["A"]["overall"]
    assert a["full_frame"]["delta"]["estimate"] == pytest.approx(0.1)
    assert a["full_frame"]["right_frames"] == 120
    assert a["paired_emergence"]["pairs"] == 4
    contrast = group["paired_deltas"]["B-A"]["overall"]
    did = contrast["difference_in_differences"]
    assert did["pairs"] == 4 and did["joint"] == 2
    assert did["delta_lag"]["estimate"] == pytest.approx(0.5)
    assert contrast["A"]["delta"]["lag"]["estimate"] == 0
    assert contrast["full_frame"]["delta"]["estimate"] == 0
    rows[-1].B.frames = 8
    with pytest.raises(ValueError, match="windows"):
        recompute_summary_from_items(rows, m)


def test_reject_ambiguous_status_nonfinite_and_identifiers():
    for fields in (
        {"value": float("nan")},
        {"status": "missing"},
        {"status": "failed", "reason": "absent", "value": 0},
        {"value": 1, "reason": "extra"},
    ):
        with pytest.raises(ValidationError):
            Metric(**fields)
    with pytest.raises(ValidationError):
        AssetEvalRecord(
            item_id="a/path", source_id="s", seed=1, arm="A", metrics={"m": Metric(value=0)}
        )
    with pytest.raises(ValidationError):
        TrackPrediction(frames=2, fp=0, t_vis=None, t_det=1)
    with pytest.raises(ValidationError):
        TrackPrediction(frames=2, fp=0, t_vis=2, t_det=1)


def test_swap_voting_label_remap_refusal_and_strict_tie():
    labels = [{"geometry": 3, "alignment": 1}, {"geometry": 1, "alignment": 1}]
    q, i = cal.VLMS
    responses = {q: ["3 U", "1 U", "A T", "B T"], i: ["2 2", "2 0", "A A", "A B"]}
    rows = list(cal.anchor_records("p", labels, responses, [0.4, 0.8], seed=1, arm="v"))
    data = cal.human_anchor(rows, replicates=10)["judges"]
    assert data[q]["geometry"]["statistics"]["flip"]["estimate"] == 0
    assert data[q]["geometry"]["statistics"]["pair_accuracy"]["estimate"] == 1
    assert data[i]["geometry"]["statistics"]["flip"]["estimate"] == 1
    assert data[i]["geometry"]["statistics"]["pair_accuracy"]["estimate"] == 0.5
    assert data[i]["geometry"]["tau_b"]["estimate"] is None
    assert data[q]["alignment"]["statistics"]["ordinal_refusal"]["estimate"] == 1
    assert data[i]["alignment"]["statistics"]["ordinal_invalid"]["estimate"] == 0.5
    assert data[q]["alignment"]["strict_human_pairs"] == 0
    assert not data[q]["alignment"]["passes_gate"]
    assert data["PickScore"]["geometry"]["statistics"]["pair_accuracy"]["estimate"] == 0
    with pytest.raises(ValueError, match="orders"):
        cal.human_anchor(rows[:1])


def test_distances_match_reference_and_exclude_cross_source_reuse():
    rng = np.random.default_rng(9)

    def item(i):
        v = rng.normal(size=6)
        return AssetEvalRecord(
            item_id=f"i{i}",
            source_id=f"o{i}",
            seed=2,
            arm="v",
            category=str(i % 2),
            metrics={"m": Metric(value=1)},
            features={
                "siglip": (v / np.linalg.norm(v)).tolist(),
                "dino": rng.normal(size=7).tolist(),
            },
        )

    items = [item(i) for i in range(16)]
    dev, ref, blank = items[:4], items[4:8], items[8:12]
    test = [
        {"clean": x, "noise": x.model_copy(update={"features": item(99).features})}
        for x in items[12:]
    ]
    result = cal.distribution_curves(dev, ref, blank, test, replicates=12)

    def vectors(rows, k):
        return np.array([x.features[k] for x in rows])

    for key, sigma in [("default", 10), ("tuned", result["sigma"])]:
        point = cmmd(vectors(blank, "siglip"), vectors(ref, "siglip"), sigma=sigma)
        assert result["blank"][key]["estimate"] == pytest.approx(point, abs=1e-10)
    expected = dinov2_fid(vectors(blank, "dino"), vectors(ref, "dino"))
    assert result["blank"]["fid"]["estimate"] == pytest.approx(expected)
    assert result["curves"]["noise"]["default"]["rank_flip"] is not None
    with pytest.raises(ValueError, match="reused"):
        cal.distribution_curves(dev, ref, ref, test)
    with pytest.raises(ValueError, match="composition"):
        cal.distribution_curves(
            dev, ref, [blank[0].model_copy(update={"category": "other"}), *blank[1:]], test
        )


def test_complete_controlled_jsonl_fails_closed_on_partial_design(tmp_path):
    m = EvalRunManifest(
        run_id="mini",
        dataset_version="v1",
        model_versions={"DINOv2": "v1"},
        camera_config={"views": 6},
        prompt_version="test",
        arms=["unit"],
        seeds=[0],
        replicates=10,
    )

    def observation(condition, tier):
        common = {
            "source_id": "one",
            "study": "controlled",
            "seed": 0,
            "arm": "unit",
            "item_id": f"one-{condition}-{tier}",
            "condition": condition,
            "tier": tier,
        }
        if condition == "topology_holes" and tier == 1:
            return AssetEvalRecord(**common, status="not_applicable", reason="insufficient_area")
        return AssetEvalRecord(**common, metrics={"DINOv2": Metric(value=0.7)})

    rows = [observation("clean", 0), *[observation(k, t) for k in cal.DEFECTS for t in (1, 2, 3)]]
    path = tmp_path / "controlled.jsonl"
    header = write_items(path, m, rows)
    summary = recompute_summary_from_items(path)
    assert summary == recompute_summary_from_items(reversed(rows), header)
    assert summary["counts"]["not_applicable"] == 1
    table = summary["calibration"]["test"]["matrix"]
    assert table["topology_holes"]["DINOv2"]["complete"] == 0
    assert table["topology_holes"]["DINOv2"]["statistics"]["spearman"]["estimate"] is None
    assert table["pose_extrinsic_error"]["DINOv2"]["sensitivity"] == "constant"
    with pytest.raises(ValueError, match="Incomplete design"):
        recompute_summary_from_items(rows[:-1], m)


def test_equal_frame_sampling_and_blind_order(tmp_path):
    frames = [Image.new("RGB", (16, 16), (30 * i, 0, 0)) for i in range(8)]
    path = tmp_path / "demo.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50)
    sheet = cal.gif_sheet(path)
    assert [sheet.getpixel((x, y))[0] for y in (10, 234) for x in (10, 234)] == [0, 60, 120, 180]
    first, second, ab, ba = cal.anchor_questions("a red object", [sheet, frames[0]])
    assert ab[0] == ba[0][::-1] and ab[1] == ba[1]
    assert first[1] == second[1] and "a red object" in first[1]


def test_bad_input_cannot_become_zero_or_disappear(tmp_path):
    bad = AssetEvalRecord(
        item_id="i", source_id="group", seed=11, arm="A", status="missing", reason="no_file"
    )
    with pytest.raises(ValidationError):
        AssetEvalRecord.model_validate({**bad.model_dump(), "metrics": {"m": {"value": 0}}})
    path = tmp_path / "duplicate.jsonl"
    path.write_text('{"kind":"manifest","kind":"manifest"}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        read_items(path)
    bad_header = manifest().model_copy(update={"expected_counts": {}})
    path.write_text(bad_header.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="Unsealed"):
        read_items(path)
