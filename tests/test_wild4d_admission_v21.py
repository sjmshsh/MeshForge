"""Independent calibrated-pinhole fixtures for wild video admission."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from meshforge.wild4d import AdmissionTier as Tier
from meshforge.wild4d import (
    ClipEvidence,
    ScaleAnchor,
    Thresholds,
    assess_clip,
    cross_fitted_risk,
    selective_refinement,
)


def scene(travel=0.48, yaw=0.08):
    t, n = 12, 48
    time = np.linspace(0, 1, t)
    camera = np.tile(np.eye(4), (t, 1, 1))
    camera[:, :3, :3] = Rotation.from_euler("y", yaw * time[:, None] ** 2).as_matrix()
    camera[:, 0, 3] = travel * time
    k = np.tile([[360.0, 0, 320], [0, 360, 240], [0, 0, 1]], (t, 1, 1))
    rng = np.random.default_rng(321)
    xyz = rng.uniform([-1.5, -1, 2.8], [1.5, 1, 4.2], (n, 3))
    points = np.tile(xyz, (t, 1, 1))
    uv = (points - camera[:, None, :3, 3]) @ camera[:, :3, :3] @ k.transpose(0, 2, 1)
    xy = uv[:, :, :2] / uv[:, :, 2:]
    return ClipEvidence(
        "source",
        camera,
        k,
        points,
        xy,
        np.tile(xy[:1], (t, 1, 1)),
        np.ones((t, n), bool),
        np.zeros((t, n), bool),
        np.arange(n) % 2 == 0,
        ScaleAnchor("calibrated stereo", 0.01, True),
        time,
    )


def test_anchor_and_drift_are_independent_requirements():
    c = scene()
    a = assess_clip(c)
    assert a.clip.tier == Tier.METRIC_3D_ADMITTED
    assert all(t.metric_allowed for t in a.tracks)
    assert a.diagnostics.background_rigid_px < 1e-8
    assert a.diagnostics.triangulation_deg > 4
    assert a.diagnostics.baseline_to_depth > 0.1
    for anchor in (None, ScaleAnchor("two models", 0.01), ScaleAnchor("baseline", 0.2, True)):
        b = assess_clip(replace(c, anchor=anchor))
        assert b.clip.tier.value == "relative_geometry_only"
        assert b.clip.uncertainty > a.clip.uncertainty
        assert all(not t.metric_allowed for t in b.tracks)
    scaled = replace(c, window_scales=np.array([1.0, 1.12]))
    assert assess_clip(scaled).clip.tier == Tier.RELATIVE_GEOMETRY_ONLY
    c.world_points[6:] = (
        c.world_points[6:] - c.camera_to_world[6:, None, :3, 3]
    ) * 1.2 + c.camera_to_world[6:, None, :3, 3]
    drift = assess_clip(c)
    assert drift.diagnostics.scale_drift == pytest.approx(0.2)
    assert drift.clip.tier == Tier.RELATIVE_GEOMETRY_ONLY
    assert "scale_drift" in drift.clip.reasons
    assert (
        assess_clip(replace(c, window_scales=np.array([1.0, 2.0]))).clip.tier == Tier.TRACKS_2D_ONLY
    )


def test_pure_rotation_and_camera_collapse_preserve_tracks():
    p = assess_clip(scene(0, 0.26))
    assert p.clip.tier.value == "2d_tracks_only"
    assert p.diagnostics.rotation_deg > 14
    assert p.diagnostics.triangulation_deg < 1e-6
    assert p.diagnostics.baseline_to_depth == 0
    assert "pure_rotation" in p.clip.reasons
    assert all(t.tier == Tier.TRACKS_2D_ONLY for t in p.tracks)
    assert "low_parallax" in assess_clip(scene(0, 0)).clip.reasons


def test_dominant_subject_needs_a_conflict_or_weak_background():
    c = scene()
    c.foreground[:, :32] = True
    assert "foreground_hijack" not in assess_clip(c).clip.reasons
    c.xy[1:, 32:, 0] += 9
    a = assess_clip(c)
    assert a.diagnostics.foreground_rigid_px < a.diagnostics.background_rigid_px
    assert a.diagnostics.static_support == 8
    assert "foreground_hijack" in a.clip.reasons
    assert a.clip.tier == Tier.TRACKS_2D_ONLY
    c.foreground[:] = True
    assert "insufficient_static_support" in assess_clip(c).clip.reasons


def test_held_out_reprojection_and_missing_scale_evidence():
    c = scene()
    c.xy[1:, ~c.held_out] += 8
    a = assess_clip(c)
    assert a.clip.metric_allowed
    assert all(a.tracks[i].tier == Tier.TRACKS_2D_ONLY for i in range(1, 48, 2))
    c.held_out[:] = False
    assert assess_clip(c).clip.tier == Tier.TRACKS_2D_ONLY


@pytest.mark.parametrize("axis", ["zoom", "row", "column"])
def test_lens_diagnosis_uses_residual_magnitude_and_structure(axis):
    c = scene()
    shift = c.xy - [320, 240]
    if axis == "zoom":
        c.xy[1:] += 0.22 * shift[1:]
    else:
        j = int(axis == "column")
        c.xy[1:, :, j] += shift[1:, :, 1 - j] * np.linspace(0.25, 0.7, 11)[:, None]
    a = assess_clip(c)
    assert a.clip.tier == Tier.QUARANTINED
    if axis == "zoom":
        assert a.diagnostics.radius_correlation > 0.95
        assert "zoom_focal_break" in a.clip.reasons
    else:
        assert getattr(a.diagnostics, axis + "_correlation") > 0.95
        assert abs(a.diagnostics.angular_speed_correlation) > 0.5
        assert "rolling_shutter_suspected" in a.clip.reasons


def test_swap_is_local_until_widespread_and_checks_the_first_reappearance():
    c = scene()
    c.visible[3:7, 0:2] = False
    c.returned_xy[7, 0, 0] += 17
    c.xy[7, 1, 1] += 20
    a = assess_clip(c)
    assert a.clip.metric_allowed
    assert a.tracks[0].tier == a.tracks[1].tier == Tier.QUARANTINED
    assert "occlusion_id_swap" in a.tracks[1].reasons
    assert a.tracks[2].metric_allowed
    assert a.diagnostics.reappearance_cycle_px[0] == pytest.approx(17)
    c.visible[3:7, :] = False
    c.returned_xy[7, :, 0] += 24
    b = assess_clip(c)
    assert b.clip.tier == Tier.QUARANTINED
    assert "occlusion_id_swap" in b.clip.reasons


def test_invalid_solver_and_missing_cycles_fail_closed():
    c = scene()
    c.camera_to_world[3, 1, 1] = np.nan
    a = assess_clip(c)
    assert "solver_collapse" in a.clip.reasons
    assert a.clip.tier == Tier.QUARANTINED
    assert np.isfinite(a.features).all()
    c = scene()
    c.world_points[:] = np.nan
    assert assess_clip(c).clip.tier == Tier.QUARANTINED
    c = scene()
    c.returned_xy[4, 1, :] = np.nan
    assert assess_clip(c).tracks[1].tier == Tier.QUARANTINED
    c.visible[:] = False
    assert assess_clip(c).clip.tier == Tier.QUARANTINED


def test_grouped_nested_calibration_and_unlabelled_domain():
    groups = np.repeat(np.arange(15), 20)
    x = np.random.default_rng(19).normal(size=(300, 4))
    y = (x[:, 0] + x[:, 1] > 0.05).astype(float)
    a = cross_fitted_risk(x, groups, y)
    assert a.brier == pytest.approx(np.mean((y - a.probability) ** 2))
    assert a.brier < 0.06
    for i in np.unique(groups):
        assert len(np.unique(a.fold[groups == i])) == 1
    change = y.copy()
    change[groups == 3] = 1 - change[groups == 3]
    b = cross_fitted_risk(x, groups, change)
    np.testing.assert_allclose(a.score[groups == 3], b.score[groups == 3])
    y[groups > 10] = np.nan
    d = cross_fitted_risk(x, groups, y, domains=groups > 10)
    assert np.isnan(d.probability[groups > 10]).all()
    assert np.isfinite(d.score).all() and d.brier is not None
    for labels in (None, np.zeros(len(x))):
        rank = cross_fitted_risk(abs(x), groups, labels)
        assert rank.brier is None and np.isnan(rank.probability).all()
        assert np.ptp(rank.score) > 0


def candidates(count):
    c = scene()
    c.camera_to_world[1:, 0, 3] += 0.04
    return [replace(c, clip_id=f"clip-{j:02d}") for j in range(count)]


def test_selective_budget_counts_attempts_and_snapshots_cannot_be_mutated():
    batch = candidates(20)
    clean = scene()
    assert not selective_refinement(batch[:6])
    assert not selective_refinement([clean] + batch, fraction=0)
    results = selective_refinement([clean] + batch)
    assert list(results) == ["clip-00", "clip-01", "clip-02"]
    r = results["clip-00"]
    assert r.accepted and r.after_px < r.before_px * 0.1
    assert r.result is r.candidate
    assert set(r.fit_tracks).isdisjoint(r.check_tracks)
    assert len(r.check_tracks) == 24
    with pytest.raises(ValueError):
        r.before.world_points[0, 0, 0] = 0
    batch[0].world_points[:] = 0
    assert np.any(r.before.world_points)


def test_validation_tracks_and_frames_do_not_drive_the_fit_and_can_veto_it():
    batch = candidates(7)
    check = np.arange(12) % 2 == 0
    check[0] = False
    batch = [replace(c, check_frames=check) for c in batch]
    good = selective_refinement(batch)["clip-00"]
    assert good.accepted
    c = batch[0]
    c.xy[check, :] -= [8, 0]
    rejected = selective_refinement(batch)["clip-00"]
    assert not rejected.accepted and rejected.result is rejected.before
    np.testing.assert_allclose(good.candidate.camera_to_world, rejected.candidate.camera_to_world)


def test_reject_bad_contracts_and_overbudget_requests():
    c = scene()
    with pytest.raises(ValueError):
        replace(c, visible=c.visible.T)
    with pytest.raises(ValueError):
        replace(c, timestamps=np.zeros(12))
    with pytest.raises(ValueError):
        replace(c, window_scales=np.array([0.5, np.nan]))
    with pytest.raises(ValueError):
        ScaleAnchor("", 0.01)
    with pytest.raises(ValueError):
        Thresholds(angle_deg=-1)
    with pytest.raises(ValueError):
        selective_refinement([c], fraction=0.16)
    with pytest.raises(ValueError):
        selective_refinement([c, c])
    with pytest.raises(ValueError):
        cross_fitted_risk([[1]], ["a"], [2])


def test_solver_needs_non_query_geometry_and_temporal_consistency():
    c = scene()
    c.world_points[1:, :, 0] += 0.15
    a = assess_clip(c)
    assert "held_out_track_inconsistency" in a.clip.reasons
    assert a.clip.tier == Tier.TRACKS_2D_ONLY
    c.world_points[1:] = np.nan
    assert "solver_collapse" in assess_clip(c).clip.reasons


def test_motion_only_fit_cannot_see_validation_tracks_and_ignores_dynamic_tracks():
    batch = candidates(7)
    c = batch[0]
    c.foreground[:, 1:9] = True
    original = selective_refinement(batch)["clip-00"]
    c.xy[1:, c.held_out, 0] -= 8
    vetoed = selective_refinement(batch)["clip-00"]
    assert original.accepted and not vetoed.accepted
    assert all(i >= 9 for i in original.fit_tracks)
    np.testing.assert_allclose(original.candidate.camera_to_world, vetoed.candidate.camera_to_world)


def test_routing_takes_best_salvage_score_and_skips_unfixable_cases():
    batch = candidates(7)
    changed = batch[-1].camera_to_world.copy()
    changed[1:, 0, 3] += 0.045
    batch[-1] = replace(batch[-1], camera_to_world=changed)
    best = max(batch, key=lambda c: assess_clip(c).salvage_potential)
    assert best.clip_id == "clip-06"
    assert list(selective_refinement([scene(0, 0)] + batch)) == [best.clip_id]


def test_broken_correspondences_cannot_create_lens_evidence():
    c = scene()
    c.xy[1:, :12] += (c.xy[1:, :12] - [320, 240]) * 0.5
    c.returned_xy[1:, :12] += 30
    a = assess_clip(c)
    assert a.diagnostics.static_support == 18
    assert a.diagnostics.background_rigid_px < 1e-8
    assert "zoom_focal_break" not in a.clip.reasons
    assert all(t.tier == Tier.QUARANTINED for t in a.tracks[:12])
    assert all(t.metric_allowed for t in a.tracks[12:])
