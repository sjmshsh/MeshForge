"""Independent projection examples and clean-room sensor replays."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from meshforge.calibration import (
    CameraCalibration,
    CameraModel,
    EgoTrajectory,
    RadarTargets,
    Readout,
    StaticFrame,
    deskew_lidar,
    diagnose_and_revise_calibration,
    extract_static_edges,
    match_static_edges,
)


def test_ftheta_both_directions_affine_and_off_axis():
    # Hand-evaluated angle-to-radius and radius-to-angle, including the fifth term.
    for backward in (False, True):
        poly = (0, 0.001, 0, 0, 0, 1e-17) if backward else (0, 980, 0, 0, 0, 30)
        lens = CameraModel.from_cdd_ftheta([480, 270, 960, 540, *poly, backward, 1.02, 0.04, -0.02])
        x = 420 if backward else 0.42
        y = poly[1] * x + poly[5] * x**5
        theta, r = (y, x) if backward else (x, y)
        ray = [0.6 * np.sin(theta), 0.8 * np.sin(theta), np.cos(theta)]
        uv = [480 + r * (1.02 * 0.6 + 0.04 * 0.8), 270 + r * (0.8 - 0.02 * 0.6)]
        np.testing.assert_allclose(lens.project(ray), uv, atol=1e-10)
        np.testing.assert_allclose(lens.unproject(uv), ray, atol=1e-12)
        assert lens.edge_round_trip().max_pixel_error < 1e-8
        assert lens.edge_round_trip().max_angle_rad < 1e-10
    wide = CameraModel.from_cdd_ftheta([800, 400, 1600, 800, 0, 0.0025, 0, 0, 0, 0, 1])
    assert wide.unproject([0, 400])[2] < 0
    np.testing.assert_allclose(wide.project([0, 0, 2]), [800, 400])
    np.testing.assert_allclose(wide.project(wide.unproject([0, 400])), [0, 400], atol=1e-10)


def test_opencv_models_and_chained_crop():
    x, y = 0.3, -0.1
    k = (0.12, -0.03, 0.003, -0.004, 0.005, 0.004, 0.003, -0.002)
    pin = CameraModel("pinhole", 1280, 800, 640, 400, 800, 780, k)
    s = (1 + 0.12 * 0.1 - 0.03 * 0.01 + 0.005 * 0.001) / (
        1 + 0.004 * 0.1 + 0.003 * 0.01 - 0.002 * 0.001
    )
    uv = [
        640 + 800 * (x * s + 2 * 0.003 * x * y - 0.004 * (0.1 + 2 * x * x)),
        400 + 780 * (y * s + 0.003 * (0.1 + 2 * y * y) - 2 * 0.004 * x * y),
    ]
    np.testing.assert_allclose(pin.project([x, y, 1]), uv)
    fish = CameraModel("fisheye", 1280, 800, 640, 400, 800, 780, (0.04, 0.02, -0.01, 0.006))
    theta = 0.7
    r = theta + 0.04 * theta**3 + 0.02 * theta**5 - 0.01 * theta**7 + 0.006 * theta**9
    np.testing.assert_allclose(fish.project([np.tan(theta), 0, 1]), [640 + 800 * r, 400])
    for cam in (pin, fish):
        assert cam.edge_round_trip().max_pixel_error < 1e-8
        c = cam.crop_resize((40, 30, 1200, 700), (600, 350)).crop_resize(
            (10, 20, 500, 300), (400, 300)
        )
        expected = ((cam.project([x, y, 1]) - [40, 30]) / 2 - [10, 20]) * [0.8, 1.0]
        np.testing.assert_allclose(c.project([x, y, 1]), expected)
        np.testing.assert_allclose(c.unproject(expected), np.array([x, y, 1]) / np.sqrt(1.1))
        assert c.edge_round_trip().max_pixel_error < 1e-8


def test_incompatible_ambiguous_and_invalid_lens_rejection():
    pin = CameraModel.from_cdd_pinhole([500, 500, 200, 150, 400, 300])
    with pytest.raises(ValueError):
        replace(pin, model="ftheta")
    with pytest.raises(ValueError):
        replace(pin, model="fisheye", distortion=(0,) * 5)
    with pytest.raises(ValueError):
        CameraModel.from_cdd_ftheta([200, 150, 400, 300, 0, 500, 0, 0, 0, 0, 2])
    with pytest.raises(ValueError):
        CameraModel.from_cdd_ftheta([200, 150, 400, 300, 0, 500, 0, 0, 0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        CameraModel.from_cdd_ftheta([200, 150, 400, 300, 0, 5, -5, 0, 0, 0, 0]).edge_round_trip()
    with pytest.raises(ValueError):
        pin.project([1, 0, -1])
    with pytest.raises(ValueError):
        pin.unproject([0, np.nan])


@pytest.mark.parametrize(
    "direction,index,size",
    [
        ("top_to_bottom", 130, 800),
        ("bottom_to_top", 669, 800),
        ("left_to_right", 320, 1280),
        ("right_to_left", 959, 1280),
    ],
)
def test_native_readout(direction, index, size):
    cam = CameraModel("pinhole", 1280, 800, 640, 400, 800, 780)
    crop = cam.crop_resize((120, 30, 800, 600), (400, 300))
    readout = Readout(0.004, 0.020, direction)
    assert readout.midpoint(1, [100, 50], crop) == pytest.approx(1.002 + 0.020 * index / size)
    assert readout.midpoint(1, [100, 50], crop, reverse=True) == pytest.approx(
        1.002 + 0.020 * (size - 1 - index) / size
    )


def test_continuous_pose_lidar_deskew_and_radar_lever_arm():
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, 2, 4]
    poses[:, :3, :3] = Rotation.from_euler("z", [[0], [0.2], [0.4]]).as_matrix()
    traj = EgoTrajectory([0, 1, 2], poses)
    mount = np.eye(4)
    mount[0, 3] = 1
    p = deskew_lidar([[1, 0, 0], [1, 0, 0]], [0, 0.5], mount, traj, reference_s=0)
    np.testing.assert_allclose(p, [[2, 0, 0], [1 + 2 * np.cos(0.1), 2 * np.sin(0.1), 0]])
    with pytest.raises(ValueError):
        traj.at(-0.01)
    group = RadarTargets(
        [0, 0, 1],
        [[1, 0, 0], [0, 1, 0], [1, 0, 0]],
        [-2, -0.2, 123],
        mount,
        unambiguous=np.array([True, True, False]),
    )
    assert group.p95_mps(traj) < 1e-9
    assert replace(group, compensated=True, radial_mps=[0, 0, 0]).p95_mps(traj) == 0


def test_static_features_preserve_semantics_and_reciprocity():
    xyz, kinds = extract_static_edges(
        {"pole": [[[0, 0, 0], [0, 0, 1]]], "car": [[[3, 1, 0], [3, 2, 0]]]}
    )
    np.testing.assert_allclose(xyz[:, 2], [0, 0.5, 1])
    indices, px = match_static_edges(
        [[1, 1], [2, 1], [3, 4]], kinds, {"pole": [[1.2, 1]], "curb": [[3, 4]]}
    )
    np.testing.assert_array_equal(indices, [0])
    np.testing.assert_allclose(px, [[1.2, 1]])


def _replay(dt=0.02, yaw=-0.5, *, reverse=False, constant=False, roll=0.0, pitch=0.0):
    rng = np.random.default_rng(79)
    knots = np.linspace(0, 4, 81)
    poses = np.tile(np.eye(4), (len(knots), 1, 1))
    poses[:, 0, 3] = 10 * knots if constant else 14 * knots - knots**2
    poses[:, :3, :3] = Rotation.from_euler(
        "z", (0 * knots if constant else 0.04 * knots**2)[:, None]
    ).as_matrix()
    traj = EgoTrajectory(knots, poses)
    pin = CameraModel("pinhole", 1600, 1000, 800, 500, 760, 760)
    native = CameraModel.from_cdd_ftheta([800, 500, 1600, 1000, 0, 1 / 760, 0, 0, 0, 0, 1])
    cameras = {}
    frames = []
    lidar = np.eye(4)
    lidar[2, 3] = 2.0
    correction = Rotation.from_rotvec(np.deg2rad([roll, pitch, yaw])).as_matrix()
    for name, angle in (("front", 0), ("left", 0.55)):
        e = np.eye(4)
        e[:3, :3] = Rotation.from_euler("z", angle).as_matrix() @ np.array(
            [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        )
        e[:3, 3] = [1, angle, 1.5]
        cameras[name] = CameraCalibration(native, e, pin, Readout(0.004, 0.024))
        for t in np.arange(0.3, 3.8, 0.4):
            rays = rng.uniform([-0.8, -0.45, 1], [0.8, 0.45, 1], (30, 3))
            anchor = traj.at(t)
            p = (rays * rng.uniform(8, 44, (30, 1))) @ e[:3, :3].T + e[:3, 3]
            world = p @ anchor[:3, :3].T + anchor[:3, 3]
            times = t + rng.uniform(-0.04, 0.04, len(p))
            scan = traj.at(times)
            raw = np.einsum("ni,nij->nj", world - scan[:, :3, 3], scan[:, :3, :3]) - lidar[:3, 3]
            uv = np.full((30, 2), 500.0)
            for _ in range(7):
                row = 999 - uv[:, 1] if reverse else uv[:, 1]
                at = traj.at(t + dt + 0.002 + 0.024 * row / 1000)
                ego = np.einsum("ni,nij->nj", world - at[:, :3, 3], at[:, :3, :3])
                q = (ego - e[:3, 3]) @ correction @ e[:3, :3]
                r = np.linalg.norm(q[:, :2], axis=1)
                uv = [800, 500] + 760 * (np.arctan2(r, q[:, 2]) / r)[:, None] * q[:, :2]
            frames.append(
                StaticFrame(
                    name,
                    t,
                    raw,
                    uv,
                    30,
                    point_times_s=times,
                    ego_from_lidar=lidar,
                    scan_time_s=t,
                    holdout=t > 3,
                )
            )
    return frames, cameras, traj


def _audit(data, **kwargs):
    return diagnose_and_revise_calibration(*data, holdout_camera="left", **kwargs)


@pytest.mark.parametrize(
    "dt,yaw,reverse",
    [
        (0.005, 0, False),
        (-0.05, 0, False),
        (0, 0.1, False),
        (0, 0, True),
        (0.02, -0.5, False),
        (-0.02, 0.5, True),
    ],
)
def test_joint_recovery_and_holdouts(dt, yaw, reverse):
    result = _audit(_replay(dt, yaw, reverse=reverse))
    assert result.status == "revise", result
    delta = result.revision
    assert abs(delta.clock_s - dt) < 1e-6
    np.testing.assert_allclose(delta.rotation_rad, [0, 0, np.deg2rad(yaw)], atol=1e-7)
    assert delta.reverse_readout is reverse
    assert list(result.scores) == ["rectified_pinhole", "native", "time_compensated", "joint"]
    for key in ("heldout_frames", "heldout_camera"):
        assert result.scores["joint"][key] < 1e-4
        assert result.scores["time_compensated"][key] > 0.1
    assert result.diagnostics["jacobian_condition"] < 150


def test_retain_good_and_refuse_low_excitation_without_mutation():
    assert _audit(_replay(0, 0)).status == "retain"
    data = _replay(constant=True)
    original = data[0][0].points.copy()
    bad = _audit(data)
    assert "low_excitation" in bad.reasons
    assert bad.status == "retract_or_quarantine" and not bad.offline_calibration_valid
    assert bad.revision is None and "jacobian_condition" in bad.diagnostics
    np.testing.assert_array_equal(original, data[0][0].points)


def test_never_train_on_holdout_or_release_failed_fit():
    frames, cameras, traj = _replay()
    good = _audit((frames, cameras, traj))
    for fn in (lambda f: f.camera == "left", lambda f: f.holdout):
        corrupted = [replace(f, pixels=f.pixels + [18, 0]) if fn(f) else f for f in frames]
        bad = _audit((corrupted, cameras, traj))
        assert bad.status == "retract_or_quarantine" and bad.revision is None
        assert bad.scores["joint"]["train"] == good.scores["joint"]["train"]
    for quality in ({"snr_db": 4}, {"glare_fraction": 0.7}):
        assert _audit(([replace(f, **quality) for f in frames], cameras, traj)).reasons == (
            "low_snr_or_glare",
        )
    false_radar = RadarTargets([0.5], [[1, 0, 0]], [10], np.eye(4))
    assert _audit((frames, cameras, traj), radar=[false_radar]).reasons == (
        "radar_ego_inconsistent",
    )
    assert _audit(([f for f in frames if f.camera == "front"], cameras, traj)).revision is None


def test_lidar_to_image_extraction_rejects_foreground_and_unknown_classes():
    identity = np.eye(4)
    trajectory = EgoTrajectory([0, 1], [identity, identity])
    calibration = CameraCalibration(CameraModel("pinhole", 640, 480, 320, 240, 400, 400), identity)
    points = np.array([[0, 0, 10], [0, 0, 4], [1, 0, 10], [2, 0, 10], [0, 0, -1]])
    frame = StaticFrame.from_lidar_edges(
        "front",
        0.4,
        calibration,
        trajectory,
        points=points,
        point_times_s=np.arange(5) * 0.1,
        ego_from_lidar=identity,
        scan_time_s=0.2,
        snr_db=20,
        map_lines={
            "building_edge": [[[0, 0, 10], [1, 0, 10]]],
            "truck": [[[2, 0, 10], [3, 0, 10]]],
        },
        image_edges={"building_edge": [[320, 240], [361, 239]], "truck": [[400, 240]]},
    )
    np.testing.assert_array_equal(frame.points, [[1, 0, 10]])
    np.testing.assert_array_equal(frame.pixels, [[361, 239]])
    np.testing.assert_allclose(frame.point_times_s, [0.2])


def test_rank_deficient_scene_rejected_even_when_vehicle_brakes():
    t = np.linspace(0, 4, 33)
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, 0, 3] = 12 * t - t * t
    path = EgoTrajectory(t, poses)
    e = np.eye(4)
    e[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    cam = CameraCalibration(CameraModel("pinhole", 640, 480, 320, 240, 400, 400), e)
    world = np.array([[x, 0, 0] for x in range(50, 62)])
    frames = [
        StaticFrame(name, stamp, world, np.tile([320, 240], (len(world), 1)), 20)
        for name in ("main", "other")
        for stamp in np.arange(0.5, 3.6, 0.5)
    ]
    result = diagnose_and_revise_calibration(
        frames, {"main": cam, "other": cam}, path, holdout_camera="other"
    )
    assert result.revision is None
    assert result.reasons == ("unidentifiable_clock_rotation",)
    assert result.diagnostics["clock_independent_fraction"] == pytest.approx(0)


def test_full_rotation_and_noise_suppression():
    fixed = _audit(_replay(0.02, -0.25, roll=0.2, pitch=-0.1))
    assert fixed.status == "revise"
    np.testing.assert_allclose(
        fixed.revision.rotation_rad, np.deg2rad([0.2, -0.1, -0.25]), atol=1e-7
    )
    rng = np.random.default_rng(501)
    for dt, yaw in ((0.02, 0), (0, 0.5)):
        frames, cams, path = _replay(dt, yaw)
        noisy = [replace(f, pixels=f.pixels + rng.normal(0, 0.15, f.pixels.shape)) for f in frames]
        fixed = _audit((noisy, cams, path))
        assert fixed.status == "revise"
        if dt:
            assert fixed.revision.rotation_rad == (0, 0, 0)
        else:
            assert fixed.revision.clock_s == 0


def test_coverage_and_readout_ambiguity_fail_closed():
    frames, cams, path = _replay()
    bad = replace(frames[0], point_times_s=frames[0].point_times_s - 2)
    result = _audit(([bad, *frames[1:]], cams, path))
    assert result.status == "retract_or_quarantine" and result.revision is None
    # One line on a horizontal plane has a constant row, so reversing the
    # readout and adding an opposite trigger offset give identical pictures.
    pin = CameraModel("pinhole", 1600, 1000, 800, 500, 760, 760)
    rigs = {k: replace(v, lens=pin) for k, v in cams.items()}
    same_row = []
    for f in frames:
        m = cams[f.camera].ego_from_camera
        pose = path.at(f.trigger_s + 0.025)
        uv = np.c_[np.linspace(300, 1300, 30), np.full(30, 340.0)]
        rays = pin.unproject(uv)
        local = rays * np.linspace(12, 38, 30)[:, None]
        world = (local @ m[:3, :3].T + m[:3, 3]) @ pose[:3, :3].T + pose[:3, 3]
        same_row.append(StaticFrame(f.camera, f.trigger_s, world, uv, 30, holdout=f.holdout))
    result = _audit((same_row, rigs, path))
    assert result.reasons == ("ambiguous_readout_direction",)
    assert result.revision is None
