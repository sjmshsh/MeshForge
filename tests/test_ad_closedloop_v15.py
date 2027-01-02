"""Deterministic CPU checks for emergence mining, paired inference and replay."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from meshforge.ad_closedloop import (
    compare_training_arms,
    detection_metrics,
    emergence_event,
    episode_metrics,
    evaluate_rendered_pair,
    mine_emergence_windows,
    paired_bootstrap,
    plan_longitudinal,
    project_ground,
    rgb_range,
    score_plan,
    stratified_split,
)
from meshforge.sequence import fixture_straight_overtake
from meshforge.sequence.cdd_adapter import CDD_REVISION, cdd_rights
from meshforge.sequence.replay import PROCEDURAL


def _track(n=11):
    return [
        {
            "timestamp_ns": 9_000_000_000 + i * 100_000_000,
            "A": {"visibility_ratio": 0.5 if i >= 3 else 0.1, "valid": True},
            "B": {"visibility_ratio": 0.5 if i >= 4 else 0.1, "valid": True},
        }
        for i in range(n)
    ]


def test_pinned_miner_preserves_actor_pose_and_times():
    seq, _ = fixture_straight_overtake()
    with pytest.raises(ValueError, match="pinned"):
        list(mine_emergence_windows(seq))
    # Exercise the CDD input schema on synthetic geometry only.
    fixture = replace(
        seq,
        rights=cdd_rights(CDD_REVISION),
        sequence_id="fixture_window",
        parent_group="fixture",
        tracks=tuple(replace(s, category="automobile") for s in seq.tracks),
    )
    windows = list(mine_emergence_windows(fixture))
    assert len(windows) >= 2
    window, pair = windows[-1]
    assert window.start_ns > 0
    assert len(window.tracks) == 36 and all(t in fixture.tracks for t in window.tracks)
    assert pair.window_timestamps_ns == tuple(c.timestamp_ns for c in window.cameras)
    assert pair.target_track_id == "target" and pair.height_delta_m == 0.8
    assert pair.parent_group == fixture.parent_group
    with pytest.raises(ValueError):
        list(mine_emergence_windows(replace(fixture, parent_group="other")))


def test_dual_followup_inclusive_and_contiguous():
    assert emergence_event(_track(10)) is None  # A has 600 ms, B only 500 ms
    event = emergence_event(_track())
    assert event == {"onset": {"A": 3, "B": 4}, "delta_t_vis_ms": 100, "common": list(range(4, 11))}
    broken = _track()
    broken[-1]["B"]["valid"] = False
    assert emergence_event(broken) is None
    with pytest.raises(ValueError, match="10 Hz"):
        emergence_event(_track()[:5] + _track()[6:])
    visible = _track()
    visible[0]["A"]["visibility_ratio"] = 0.9
    assert emergence_event(visible) is None
    broken[2]["B"]["visibility_ratio"] = float("nan")
    with pytest.raises(ValueError, match="visibility"):
        emergence_event(broken)


@pytest.mark.parametrize(
    "indices,lag,recall,miss",
    [
        ([], 500, 0, 1),
        ([3, 4], 500, 0, 1),
        ([4, 5], 0, 1, 0),
        ([8, 9], 400, 1, 0),
        ([9, 10], 500, 1, 0),
        ([10, 11], 500, 0, 0),
        ([5, 7, 9], 500, 0, 1),
    ],
)
def test_detection_deadline_and_misses(indices, lag, recall, miss):
    event = emergence_event(_track(12))
    out = detection_metrics(event, "B", [i in indices for i in range(12)])
    assert (out["truncated_lag_ms"], out["recall_05s"], out["miss"]) == (lag, recall, miss)
    assert out["common_visible_recall"] == len(set(indices) & set(range(4, 12))) / 8
    with pytest.raises(ValueError):
        detection_metrics(event, "B", [True] * 10)


def test_holdout_is_by_parent_across_views():
    rows = [{"parent_clip_id": k, "delta_t_vis_ms": 0} for k in "abcdefgh"]
    rows += [{"parent_clip_id": k, "delta_t_vis_ms": 100} for k in "ab"]
    split = stratified_split(rows)
    assert split["a"] == split["b"] == "test"
    assert set(split.values()) == {"train", "val", "test"}
    assert split == stratified_split(reversed(rows))
    with pytest.raises(ValueError):
        stratified_split(rows[:8])


def _row(parent, a, b):
    return {
        "parent_clip_id": parent,
        "A": {"truncated_lag_ms": a, "t_brake_ms": None},
        "B": {"truncated_lag_ms": b, "t_brake_ms": 500},
    }


def test_paired_bootstrap_balances_drives_and_never_drops_misses():
    rows = [_row("short", 0, 500)] + [_row("long", 200, 100)] * 6
    metrics = ("truncated_lag_ms", "t_brake_ms")
    summary = paired_bootstrap(rows, metrics=metrics)
    assert summary == paired_bootstrap(reversed(rows), metrics=metrics)
    assert summary["drives"] == 2
    lag = summary["metrics"]["truncated_lag_ms"]
    assert lag["pairs"] == 7 and lag["valid_replicates"] == 1000
    assert lag["delta"] == {"estimate": 200, "ci95": [-100, 500]}
    assert summary["metrics"]["t_brake_ms"]["delta"]["estimate"] is None
    rows[0]["A"]["t_brake_ms"] = 200
    brake = paired_bootstrap(rows, metrics=metrics)["metrics"]["t_brake_ms"]
    assert brake["drives"] == 1 and 0 < brake["valid_replicates"] < 1000
    assert brake["delta"]["estimate"] == 300
    with pytest.raises(ValueError, match="required"):
        paired_bootstrap([_row("bad", None, 200)], metrics=metrics)


def test_arm_effect_is_a_paired_difference_of_differences():
    key = {
        "camera": "front",
        "onset": {"A": 3, "B": 4},
        "common": [5],
        "seed": 17,
        "pair_id": "trial",
    }
    first = dict(_row("one", 100, 500), **key)
    second = dict(_row("one", 200, 300), **key)
    metrics = ("truncated_lag_ms",)
    out = compare_training_arms([first], [second], metrics=metrics)
    assert out["raised"]["metrics"][metrics[0]]["delta"]["estimate"] == -200
    assert out["effect"]["metrics"][metrics[0]]["delta"]["estimate"] == -300
    with pytest.raises(ValueError, match="unpaired"):
        compare_training_arms([first], [dict(second, seed=18)], metrics=metrics)
    with pytest.raises(ValueError, match="duplicate"):
        compare_training_arms([first, first], [second], metrics=metrics)


CAMERA = {
    "K": [[10, 0, 10], [0, 10, 10], [0, 0, 1]],
    "T_world_sensor": [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 2], [0, 0, 0, 1]],
}
ROAD = {"kind": "road", "vertices": [[-50, 0, 0], [50, 0, 0]]}
PRED = {"bbox": [8, 8, 12, 12], "label": "car", "score": 0.9}


def test_calibrated_contact_and_rgb_only_designation():
    np.testing.assert_allclose(project_ground(PRED["bbox"], CAMERA, ROAD), [10, 0, 0])
    inclined = dict(ROAD, vertices=[[-50, 0, -5], [50, 0, 5]])
    np.testing.assert_allclose(project_ground(PRED["bbox"], CAMERA, inclined), [20 / 3, 0, 2 / 3])
    assert project_ground([8, 8, 12, 10], CAMERA, ROAD) is None
    rgb = np.zeros((20, 20, 3), np.uint8)
    assert rgb_range(rgb, [PRED], CAMERA, ROAD, [0, 0]) is None
    rgb[8:12, 8:12] = (192, 80, 40)
    assert rgb_range(rgb, [PRED], CAMERA, ROAD, [0, 0]) == 10
    assert rgb_range(rgb, [dict(PRED, score=0.34)], CAMERA, ROAD, [0, 0]) is None


def test_brake_delay_propagates_causally_to_gap_and_jerk():
    early = plan_longitudinal([20] * 18)
    late = plan_longitudinal([None] * 3 + [20] * 15)
    assert early["t_brake_ms"] == 100 and late["t_brake_ms"] == 400
    assert early["trace"][1]["x_m"] == 1.5
    assert early["trace"][1]["jerk_mps3"] == -80
    a, b = [score_plan(p, [17] * 18) for p in (early, late)]
    assert a["min_headway_m"] > b["min_headway_m"]
    assert a["near_miss"] and not a["collision"] and b["collision"]
    assert a["peak_deceleration_mps2"] == 8
    far = plan_longitudinal([50] * 18)
    assert far["t_brake_ms"] is None and -4 <= far["trace"][1]["a_ego_mps2"] < 0
    miss = plan_longitudinal([None] * 18)
    assert miss["trace"][:4] == late["trace"][:4]
    assert score_plan(miss, [100] * 18)["restricted_brake_ms"] == 1800
    assert all(r["v_ego_mps"] >= 0 for r in plan_longitudinal([1] * 40)["trace"])
    with pytest.raises(ValueError):
        plan_longitudinal([None, float("nan")])


def test_post_step_adapter_uses_actual_collision_and_max_progress():
    rows = [
        {"timestamp_s": t, "route_completion": progress, "acceleration_mps2": a, "collision": c}
        for t, progress, a, c in [
            (0.25, 0.1, 0, False),
            (0.5, 0.3, -2, False),
            (0.75, 0.2, 0, True),
        ]
    ]
    assert episode_metrics(rows) == {
        "route_completion": 0.3,
        "collision": True,
        "first_collision_s": 0.75,
        "first_brake_s": 0.5,
    }
    assert episode_metrics(rows[:1])["first_brake_s"] is None
    with pytest.raises(ValueError):
        episode_metrics(reversed(rows))
    with pytest.raises(ValueError):
        episode_metrics([dict(rows[0], collision="false")])


def test_both_views_count_for_fp_and_ade_but_only_rgb_enters_detector(tmp_path):
    track = _track()
    views = ("front", "left")
    frames = []
    for i, row in enumerate(track):
        frames.append(
            {
                "timestamp_ns": row["timestamp_ns"],
                "cameras": dict.fromkeys(views, CAMERA),
                "poses": {"target": [[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
            }
        )
        for side in ("A", "B"):
            for cam in views:
                directory = tmp_path / side / f"{i:06d}" / cam
                directory.mkdir(parents=True)
                ids = np.zeros((20, 20), np.uint32)
                pixels = np.zeros((20, 20, 3), np.uint8)
                if row[side]["visibility_ratio"] == 0.5:
                    ids[8:12, 8:12] = 1
                    pixels[8:12, 8:12] = (192, 80, 40)
                np.save(directory / "instance_id.npy", ids)
                Image.fromarray(pixels).save(directory / "rgb.png")
    manifest = {
        "pair_id": "p",
        "frames": frames,
        "target_id": "target",
        "actors": {"target": {"instance_id": 1}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    replay = {
        "intervention": {"pair_id": "p", "parent_group": "one", "height_delta_m": 0.8},
        "lineage": {"rights": PROCEDURAL.to_dict()},
        "mined_camera": "front",
        "sequence": {"map_elements": [ROAD], "tracks": [{"track_id": "target", "category": "car"}]},
    }
    qc = {
        "pair_id": "p",
        "passed": True,
        "gates": {"projection": True},
        "tracks": dict.fromkeys(views, track),
        "emergence_s": {v: {"0.5": {"A": {}, "B": {}}} for v in views},
    }

    class Detector:
        def predict(self, images):
            assert all(im.shape == (20, 20, 3) and im.dtype == np.uint8 for im in images)
            return [[PRED, PRED] if img.any() else [PRED] for img in images]

    result = evaluate_rendered_pair(tmp_path, replay, qc, Detector())
    assert result["A"]["frames"] == 22 and result["A"]["fp_per_frame"] == 1
    assert result["A"]["projected_hits"] == {"front": 8, "left": 8}
    assert result["B"]["ADE_3d_m"] == 0
    assert result["A"]["truncated_lag_ms"] == 0
    assert result["B"]["t_brake_ms"] - result["A"]["t_brake_ms"] == 100
    assert result["delta_t_brake_ms"] == result["delta_restricted_brake_ms"] == 100
    assert result["delta_min_headway_m"] == -result["headway_loss_m"] < 0
    with pytest.raises(ValueError, match="audited"):
        evaluate_rendered_pair(tmp_path, replay, dict(qc, passed=False), Detector())
