"""Calibrate the clip audit on procedural metric scenes only."""

from collections import Counter
from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from meshforge.ad_worldmodel import (
    LandmarkFrame,
    MotionEntropyProfiler,
    audit_multiview_clip,
    audit_visual_frames,
    build_worldmodel_recipe,
    clip_signature,
    cluster_near_duplicates,
    stream_clip_audits,
)
from meshforge.sequence import (
    fixture_adjacent_lane_merge,
    fixture_gentle_curve,
    inject_axis_flip,
    inject_scale_error,
    inject_timestamp_shift,
    project_box_corners_opencv,
)


@pytest.fixture(scope="module")
def scene():
    return fixture_gentle_curve()[0]


def _bad_cameras(scene, cameras):
    # The normal constructor already rejects invalid timelines.
    result = copy(scene)
    object.__setattr__(result, "cameras", tuple(cameras))
    return result


def _rotate(scene, degrees, start=0):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    yaw = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    cameras = []
    for camera in scene.cameras:
        if camera.sensor_id == scene.cameras[0].sensor_id and camera.timestamp_ns >= start:
            mount = yaw @ camera.T_ego_sensor
            camera = replace(camera, T_ego_sensor=mount, T_world_sensor=camera.T_world_ego @ mount)
        cameras.append(camera)
    return replace(scene, cameras=cameras)


@pytest.mark.parametrize("degrees", [2, 5])
def test_pose_consistent_drift_has_independent_overlap_residual(scene, degrees):
    clean = audit_multiview_clip(scene)
    assert clean.passed and clean.calibration.overlap_points > 0
    assert clean.calibration.max_pair_p95_px < 1e-5
    changed = _rotate(scene, degrees, start=scene.end_ns)
    audit = audit_multiview_clip(changed)
    assert {"extrinsic_drift", "reprojection"} <= set(audit.issues)
    assert audit.calibration.max_rotation_deg == pytest.approx(degrees)
    assert audit.calibration.max_pair_p95_px > 2

    # A consistently mis-mounted camera needs independent information.
    constant = _rotate(scene, degrees)
    assert audit_multiview_clip(constant).passed
    rig = {s.sensor_id: s.T_ego_sensor for s in scene.cameras}
    assert "reprojection" in audit_multiview_clip(constant, reference_rig=rig).issues


def test_independent_landmark_pixels_and_missing_coverage(scene):
    track = scene.tracks[0]
    xyz = np.asarray(track.T_world_object)[:3, 3][None, :]
    pixels = {}
    # A single known corner as measured by the existing projection utility.
    offset = -np.array(track.lwh_m) / 2
    xyz = xyz + offset @ np.asarray(track.T_world_object)[:3, :3].T
    for camera in scene.cameras[:3]:
        pixels[camera.sensor_id] = project_box_corners_opencv(track, camera)[0][:1].copy()
    reference = {0: LandmarkFrame(xyz, pixels)}
    assert audit_multiview_clip(scene, observations=reference).passed
    pixels[scene.cameras[0].sensor_id] += (7, 0)
    result = audit_multiview_clip(scene, observations=reference)
    assert result.issues == ("reprojection",)
    assert result.calibration.max_pair_p95_px == pytest.approx(7)
    assert audit_multiview_clip(scene, observations={}).calibration.max_pair_p95_px is None
    assert "no_overlap" in audit_multiview_clip(replace(scene, tracks=(), map_elements=())).issues


@pytest.mark.parametrize("offset", [1, 3])
def test_one_camera_desync_and_drops(scene, offset):
    cameras = [
        replace(s, timestamp_ns=s.timestamp_ns + offset * 100_000_000)
        if s.sensor_id == scene.cameras[1].sensor_id
        else s
        for s in scene.cameras
    ]
    report = audit_multiview_clip(_bad_cameras(scene, cameras)).calibration
    assert "timestamp_desync" in report.issues
    assert report.max_skew_ns == offset * 100_000_000
    assert report.missing_frames == offset
    assert report.dropped_frame_ratio == pytest.approx(offset / len(cameras))
    # Incorrect pose with timestamps relabelled onto the original grid.
    stale = list(scene.cameras)
    stale[0] = replace(stale[3 * offset], timestamp_ns=0)
    issues = audit_multiview_clip(replace(scene, cameras=stale)).issues
    assert {"inconsistent_ego", "reprojection"} <= set(issues)


def test_corrupt_rigid_transforms_and_timeline(scene):
    assert "non_se3" in audit_multiview_clip(inject_axis_flip(scene)).issues
    assert "extrinsic_drift" in audit_multiview_clip(inject_scale_error(scene)).issues
    assert "timestamp_desync" in audit_multiview_clip(inject_timestamp_shift(scene)).issues
    cameras = list(scene.cameras)
    cameras[0], cameras[3] = cameras[3], cameras[0]
    assert "timestamp_desync" in audit_multiview_clip(_bad_cameras(scene, cameras)).issues
    cameras = list(scene.cameras)
    del cameras[6:9]
    dropped = audit_multiview_clip(_bad_cameras(scene, cameras))
    assert dropped.calibration.missing_frames == 3
    assert dropped.calibration.dropped_frame_ratio == pytest.approx(1 / 24)
    no_rate = replace(scene, lineage={})
    assert audit_multiview_clip(_bad_cameras(no_rate, cameras)).calibration.missing_frames == 3


def _stationary(scene, actors_frozen):
    cameras = [
        replace(c, T_world_ego=np.eye(4), T_world_sensor=c.T_ego_sensor) for c in scene.cameras
    ]
    poses = {}
    tracks = [
        replace(t, T_world_object=poses.setdefault(t.track_id, t.T_world_object))
        if actors_frozen
        else t
        for t in scene.tracks
    ]
    return replace(scene, cameras=cameras, tracks=tracks)


def test_stationary_ego_and_active_traffic_are_distinct(scene):
    stopped = audit_multiview_clip(_stationary(scene, True))
    assert stopped.issues == ("static_stop_freeze",)
    assert stopped.motion.static_stop_ratio == 1
    assert stopped.motion.dynamic_actor_count == 0
    assert stopped.motion.motion_entropy_tier == "low"
    busy = MotionEntropyProfiler().profile(_stationary(scene, False))
    assert busy.static_stop_ratio == 1 and not busy.frozen
    assert busy.dynamic_actor_count == 2 and busy.interaction_score > 0
    assert busy.motion_entropy_tier != "low"
    moving = MotionEntropyProfiler().profile(scene)
    assert moving.mean_speed_mps == pytest.approx(10, rel=1e-5)
    assert moving.displacement_m < moving.distance_m
    assert moving.road_curvature == "curve" and moving.mean_abs_curvature == pytest.approx(
        1 / 185, rel=1e-5
    )
    assert moving.motion_entropy_tier == "high" and moving.cut_ins == 1


def test_passing_actor_counted_once():
    seq = fixture_adjacent_lane_merge()[0]
    tracks = []
    for track in seq.tracks:
        if track.track_id == "left_lane":
            pose = np.array(track.T_world_object)
            pose[0, 3] -= 19
            tracks.append(replace(track, T_world_object=pose))
    profile = MotionEntropyProfiler().profile(replace(seq, tracks=tracks))
    assert profile.overtakes == 1
    assert profile.mean_relative_speed_mps == pytest.approx(1)


def _texture():
    x, y = np.indices((32, 32))
    return np.repeat((50 + ((x + y) % 2) * 100).astype(np.uint8)[:, :, None], 3, axis=2)


def test_visual_thresholds_temporal_order_and_no_view_crosstalk():
    rgb = _texture()
    black = np.zeros_like(rgb)
    white = np.full_like(rgb, 255)
    frames = [("a", 0, rgb), ("b", 0, white), ("a", 1, rgb), ("b", 1, black)]
    quality = audit_visual_frames(iter(frames))
    assert quality.sharpness > 100 and quality.black_frames == quality.frozen_frames == 1
    assert quality.overexposed_ratio == quality.underexposed_ratio == 0.25
    assert quality.max_luminance_jump == 255 and quality.flicker_ratio == 0.5
    assert {"overexposure", "black", "flicker", "frozen"} <= set(quality.issues)
    boundary = audit_visual_frames(
        [("a", 0, np.full_like(rgb, 10)), ("b", 0, np.full_like(rgb, 245))]
    )
    assert boundary.overexposed_ratio == boundary.underexposed_ratio == 0
    assert boundary.max_luminance_jump == 0 and boundary.issues == ("blur",)
    with pytest.raises(ValueError, match="increase"):
        audit_visual_frames([frames[0], frames[0]])
    with pytest.raises(ValueError, match="uint8"):
        audit_visual_frames([("a", 0, rgb.astype(float))])
    with pytest.raises(ValueError, match="empty"):
        audit_visual_frames([])


def test_streaming_encoder_and_lazy_guard(scene):
    seen = []

    class Guard:
        def poll(self):
            seen.append("poll")

    def clips():
        for i in range(2):
            seen.append(i)
            yield scene

    stream = stream_clip_audits(
        clips(),
        guard=Guard(),
        rgb_loader=lambda s: [(s.cameras[0].sensor_id, 0, _texture())],
        embed_rgb=lambda rgb: np.array([3, 4]),
    )
    assert not seen
    a = next(stream)
    assert seen == ["poll", 0]
    assert a.passed and a.visual.embedding == pytest.approx((0.6, 0.8))
    assert a.stratum[-1] == "day"
    assert np.linalg.norm(clip_signature(a)) == pytest.approx(1)
    assert len(list(stream)) == 1
    with pytest.raises(ValueError, match="invalid visual"):
        audit_visual_frames([("a", 0, _texture())], embed_rgb=lambda x: [np.nan])


def test_flicker_rejects_global_jumps_but_ignores_local_occlusion():
    image = _texture()
    shifted = image + 60
    local = image.copy()
    local[:10] = 255
    exposure = audit_visual_frames([("a", 0, image), ("a", 1, shifted)])
    occlusion = audit_visual_frames([("a", 0, image), ("a", 1, local)])
    assert exposure.flicker_ratio == 1 and exposure.issues == ("flicker",)
    assert occlusion.max_luminance_jump > 35 and occlusion.flicker_ratio == 0


def test_half_window_matching_after_rebasing_and_renaming(scene):
    from meshforge.sequence import normalize_sequence

    def window(start):
        part = replace(
            scene,
            parent_group=f"drive-{start}",
            sequence_id=f"part-{start}",
            cameras=scene.cameras[3 * start : 3 * (start + 16)],
            tracks=scene.tracks[2 * start : 2 * (start + 16)],
            start_ns=start * 100_000_000,
            end_ns=(start + 15) * 100_000_000,
            lineage={"sample_hz": 10, "frame_count": 16, "start_frame": 3 * start, "source_hz": 30},
        )
        return audit_multiview_clip(normalize_sequence(part))

    first, shifted = window(0), window(8)
    assert first.end_ns == 2 * shifted.start_ns
    assert clip_signature(first) @ clip_signature(shifted) < 0.99
    assert cluster_near_duplicates([first, shifted]) == (0, 0)
    recipe = build_worldmodel_recipe([first, shifted], max_per_drive=2)
    assert recipe.funnel["rejected_duplicate"] == 1


def test_exact_window_sweep_and_approximate_cross_drive_matches(scene):
    a = audit_multiview_clip(scene)
    b = audit_multiview_clip(
        fixture_adjacent_lane_merge()[0], drive_start_ns=a.end_ns // 2, clip_id="shift"
    )
    b = replace(b, parent_group=a.parent_group)
    assert clip_signature(a) @ clip_signature(b) < 0.99
    assert cluster_near_duplicates([b, a]) == (0, 0)
    assert cluster_near_duplicates([a, replace(b, start_ns=a.end_ns)]) == (0, 1)
    # Exact identical signatures in a large hot LSH bucket, across drives.
    copies = [replace(a, clip_id=str(i), parent_group=str(i)) for i in range(100)]
    assert set(cluster_near_duplicates(copies)) == {0}
    alias = replace(b, clip_id="alias", parent_group="elsewhere")
    assert cluster_near_duplicates([a, alias, b]) == (0, 0, 0)
    near = replace(
        a,
        motion=replace(a.motion, mean_speed_mps=a.motion.mean_speed_mps + 0.01),
        parent_group="other",
    )
    assert cluster_near_duplicates([a, near]) == (0, 0)


def test_recipe_reconciles_every_rejection_and_isolates_drives(scene):
    a = audit_multiview_clip(scene)
    b = audit_multiview_clip(fixture_adjacent_lane_merge()[0])
    c = replace(
        a,
        clip_id="other",
        motion=replace(a.motion, mean_speed_mps=5),
        half_signatures=(),
        start_ns=a.end_ns,
        end_ns=2 * a.end_ns,
    )
    duplicate = replace(a, clip_id="z-alias", parent_group="alias")
    bad = audit_multiview_clip(inject_axis_flip(scene), clip_id="bad")
    static = audit_multiview_clip(_stationary(scene, True), clip_id="frozen")
    blurred = audit_multiview_clip(
        scene, clip_id="blur", rgb_frames=[("a", 0, np.full((4, 4, 3), 127, np.uint8))]
    )
    restricted = replace(a, export_allowed=False, clip_id="denied")
    audits = [a, a, c, duplicate, restricted, bad, static, blurred]
    recipe = build_worldmodel_recipe(iter(audits), max_per_drive=1)
    assert recipe.funnel == {
        "input": 8,
        "accepted": 1,
        "rejected_rights": 1,
        "rejected_repeated_id": 1,
        "rejected_calibration": 1,
        "rejected_static_stop_freeze": 1,
        "rejected_visual": 1,
        "rejected_duplicate": 1,
        "rejected_drive_cap": 1,
        "rejected_budget": 0,
    }
    assert recipe.entries[0].clip_id == a.clip_id
    assert recipe.entries[0].stratum[-1] == "unknown"
    assert {e.split for e in build_worldmodel_recipe([a, c], max_per_drive=2).entries} == {"train"}
    other = build_worldmodel_recipe([b, a], max_per_drive=1)
    assert {e.split for e in other.entries} == {"train", "validation"}
    assert other == build_worldmodel_recipe([a, b], max_per_drive=1)
    assert sum(other.strata.values()) == 2


def test_stratification_budget_and_drive_cap(scene):
    a = audit_multiview_clip(scene)
    b = audit_multiview_clip(fixture_adjacent_lane_merge()[0])
    many = []
    for i in range(6):
        for audit in (a, b):
            many.append(
                replace(
                    audit,
                    clip_id=audit.clip_id + str(i),
                    parent_group=str(i),
                    start_ns=0 if audit is a else a.end_ns,
                    end_ns=a.end_ns if audit is a else 2 * a.end_ns,
                    motion=replace(audit.motion, mean_speed_mps=4 * i),
                    half_signatures=(),
                )
            )
    recipe = build_worldmodel_recipe(many, max_per_drive=2, budget=6, cosine_threshold=1)
    assert recipe.funnel["accepted"] == recipe.funnel["rejected_budget"] == 6
    assert sorted(recipe.strata.values()) == [3, 3]
    assert max(Counter(e.parent_group for e in recipe.entries).values()) == 2
    assert {e.parent_group for e in recipe.entries if e.split == "train"}.isdisjoint(
        e.parent_group for e in recipe.entries if e.split == "validation"
    )
    assert not build_worldmodel_recipe([], max_per_drive=1).entries
    with pytest.raises(ValueError):
        build_worldmodel_recipe(many, max_per_drive=0)
    with pytest.raises(ValueError):
        build_worldmodel_recipe(many, max_per_drive=1, budget=-1)
