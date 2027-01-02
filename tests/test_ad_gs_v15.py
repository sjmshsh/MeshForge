"""Original procedural shells, bicycle frames and adversarial schema cases."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from meshforge.ad_gs import (
    GaussianAsset,
    GaussianConventions,
    GaussianThresholds,
    audit_dynamic_gs_track,
    audit_gaussian_asset,
    multiview_alpha_iou,
    read_gaussian_asset,
    repair_gaussian_asset,
    write_gaussian_asset,
)

LINEAR = GaussianConventions("linear", "linear", "wxyz", 0, "object_z_up")
LOG = GaussianConventions("exp", "sigmoid", "xyzw", 0, "x_forward_y_left_z_up")
FAMILIES = {
    "car": (4.5, 1.8, 1.5),
    "van": (5.2, 2.1, 2.3),
    "truck": (7.5, 2.5, 3.5),
    "cyclist": (1.8, 0.54, 1.85),
}


def _asset(xyz, sigma=0.05):
    n = len(xyz)
    return GaussianAsset(
        xyz, np.full((n, 3), sigma), np.full(n, 0.8), np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), LINEAR
    )


def _box():
    return _asset(np.indices((17, 9, 5)).reshape(3, -1).T / 10)


def procedural_asset(family, seed):
    """Build a new metric shell or rider per seed. No external inputs."""
    rng = np.random.default_rng(seed)
    target = np.array(FAMILIES[family]) * rng.uniform(0.94, 1.06, 3)
    spacing = 0.048 if family == "cyclist" else 0.105
    parts, colors = [], []
    tire, paint, glass, accent = (29, 46, 66), (36, 151, 170), (62, 89, 126), (233, 147, 53)

    def add(p, color):
        parts.append(p)
        colors.extend([color] * len(p))

    def shell(lo, hi, color, slope=0):
        grid = [
            np.linspace(a, b, max(2, int(np.ceil((b - a) / spacing)) + 1)) for a, b in zip(lo, hi)
        ]
        p = np.array(np.meshgrid(*grid)).reshape(3, -1).T
        p = p[((p == lo) | (p == hi)).any(1)]
        z = (p[:, 2] - lo[2]) / (hi[2] - lo[2])
        p[:, 0] -= np.sign(p[:, 0]) * z * slope
        p[:, 1] *= 1 - z * slope * 0.18
        add(p, color)

    def line(start, end, color):
        n = 1 + int(np.ceil(np.linalg.norm(np.subtract(start, end)) / spacing))
        add(np.linspace(start, end, n), color)

    def wheel(x, y, r):
        a = np.linspace(0, 2 * np.pi, int(2 * np.pi * r / spacing) + 1)
        add(np.column_stack((x + r * np.cos(a), np.full_like(a, y), r + r * np.sin(a))), tire)

    if family == "cyclist":
        for x in (-0.55, 0.55):
            wheel(x, 0, 0.34)
            line([x, 0, 0.34], [0, 0, 0.34], paint)
            line([x, 0, 0.34], [0, 0, 0.83], paint)
        line([0.55, 0, 0.34], [0.35, 0, 1.04], paint)
        line([0.35, -0.24, 1.04], [0.35, 0.24, 1.04], tire)
        for side in (-1, 1):
            line([0, 0, 0.34], [0.18 * side, 0.11 * side, 0.62], tire)
            line([0.18 * side, 0.11 * side, 0.62], [0, 0, 0.92], tire)
            line([0.12, 0.13 * side, 1.34], [0.35, 0.24 * side, 1.04], accent)
        shell([-0.09, -0.13, 0.86], [0.15, 0.13, 1.38], accent)
        shell([-0.02, -0.1, 1.39], [0.19, 0.1, 1.61], glass)
    else:
        length, width, height = FAMILIES[family]
        a, b = length / 2, width / 2
        r = 0.44 if family == "truck" else 0.33
        for x in (-0.67 * a, 0.67 * a):
            for y in (-b, b):
                wheel(x, y, r)
                wheel(x, y * 0.93, r)
        shell([-a, -b, r], [a, b, height * 0.53], paint, 0.04)
        if family == "truck":
            shell([-a, -b, height * 0.53], [0.28 * a, b, height], glass)
            shell([0.29 * a, -b, height * 0.53], [a, b, height * 0.83], accent, 0.12)
        else:
            car = family == "car"
            slope = rng.uniform(0.32, 0.51) if car else 0.14
            shell(
                [(-0.76 if car else -0.98) * a, -b, height * 0.53],
                [(0.61 if car else 0.82) * a, b, height],
                glass,
                slope,
            )
    xyz = np.concatenate(parts)
    lo, hi = np.percentile(xyz, [1, 99], axis=0)
    xyz = (xyz - lo) * target / (hi - lo) - target * [0.5, 0.5, 0]
    asset = _asset(xyz, spacing * 0.54)
    sh = (np.asarray(colors)[:, None, :] / 255 - 0.5) * np.sqrt(4 * np.pi)
    return replace(asset, sh=sh), target


def inject_defects(asset, seed):
    """All appended rows are contaminants. The original prefix is the oracle."""
    rng = np.random.default_rng(seed)
    n = len(asset.xyz)
    factors = np.full(3, 1.015) if seed % 2 else np.array([1.02, 0.99, 1.01])
    shift = 0.4 if seed % 2 else -0.3
    nf, nd = max(5, n // 40), max(2, n // 80)
    extra = 4 + nd + nf
    xyz = np.vstack((asset.xyz * factors + [0, 0, shift], np.zeros((extra, 3))))
    xyz[n, 0], xyz[n + 1, 1] = np.nan, np.inf
    xyz[-nf:] = rng.normal([0, 2.6, asset.xyz[:, 2].max() + 1.5], 0.07, (nf, 3))
    scales = np.vstack((asset.scales * factors, np.full((extra, 3), 0.05)))
    scales[n + 2] = [1.4, 0.09, 0.02]
    scales[n + 3] = [0.001, 0.21, 0.03]
    opacity = np.r_[asset.opacity, np.full(extra, 0.9)]
    opacity[n + 4 : n + 4 + nd] = 0.005
    q = np.vstack((asset.quaternions, np.tile([1.0, 0.0, 0.0, 0.0], (extra, 1))))
    sh = np.concatenate((asset.sh, np.zeros((extra, 1, 3))))
    return GaussianAsset(xyz, scales, opacity, q, LINEAR, sh), nf, nd


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", [0, 1])
def test_known_masks_grounding_and_undo(family, seed):
    clean, target = procedural_asset(family, seed)
    baseline = audit_gaussian_asset(clean)
    assert not baseline.flags
    np.testing.assert_allclose(baseline.lwh_m, target)
    assert repair_gaussian_asset(clean).asset is clean
    bad, nf, nd = inject_defects(clean, seed)
    report = audit_gaussian_asset(bad)
    assert report.gaussian_count == len(bad.xyz)
    assert report.nan_inf_ratio == report.giant_scale_ratio == 2 / len(bad.xyz)
    assert report.low_opacity_ratio == nd / len(bad.xyz)
    assert report.floater_count == nf
    assert report.floater_ratio == nf / len(bad.xyz)
    assert report.ground_residual_m == pytest.approx(0.4 if seed else -0.3)
    result = repair_gaussian_asset(
        bad, target_lwh_m=target, scale_mode="isotropic" if seed else "anisotropic"
    )
    if family == "cyclist":
        # Even a small resize can displace thin frame tubes by a large fraction
        # of their diameter. First verify rejection, then retry without scaling.
        assert "silhouette" in result.rollback_reasons and min(result.alpha_iou) < 0.92
        assert result.asset is bad
        result = repair_gaussian_asset(bad)
        clean = replace(
            clean,
            xyz=bad.xyz[: len(clean.xyz)] - [0, 0, report.ground_residual_m],
            scales=bad.scales[: len(clean.xyz)],
        )
    assert not result.rolled_back, result.rollback_reasons
    assert result.before == report
    assert result.after.floater_count == 0 and abs(result.after.ground_residual_m) < 1e-10
    assert result.volume_ratio >= 0.9 and min(result.alpha_iou) >= 0.92
    np.testing.assert_array_equal(result.kept_indices, np.arange(len(clean.xyz)))
    np.testing.assert_allclose(result.asset.xyz, clean.xyz, atol=1e-12)
    np.testing.assert_allclose(result.asset.covariance(), clean.covariance(), atol=1e-12)
    np.testing.assert_allclose(result.inverse_transform @ result.transform, np.eye(4), atol=1e-12)
    assert result.undo() is bad and np.isnan(result.undo().xyz).any()
    assert min(multiview_alpha_iou(clean, result.asset)) > 0.999
    assert repair_gaussian_asset(result.asset).asset is result.asset


def test_anisotropic_full_covariance_and_extra_fields():
    obj = _box()
    rotation = Rotation.from_euler("xyz", [0.4, -0.53, 0.83])
    n = len(obj.xyz)
    obj = replace(
        obj,
        quaternions=np.tile(rotation.as_quat(), (n, 1)),
        opacity=np.full(n, 1.3),
        conventions=LOG,
        scales=np.tile(np.log([0.025, 0.048, 0.081]), (n, 1)),
        extras={k: np.full(n, 1 / np.sqrt(3)) for k in ("nx", "ny", "nz")},
    )
    factors = np.array([1.01, 0.99, 1.015])
    target = np.array(audit_gaussian_asset(obj).lwh_m) * factors
    r = repair_gaussian_asset(obj, target_lwh_m=target)
    assert not r.rolled_back
    m = np.diag(factors)
    np.testing.assert_allclose(r.asset.covariance(), m @ obj.covariance() @ m, atol=1e-12)
    normal = 1 / factors
    np.testing.assert_allclose(r.asset.extras["nx"], normal[0] / np.linalg.norm(normal))
    np.testing.assert_allclose(r.asset.alpha, 1 / (1 + np.exp(-1.3)))
    assert repair_gaussian_asset(obj, target_lwh_m=target, scale_mode="isotropic").rolled_back


def test_reject_shrink_and_reject_silhouette_loss_even_with_full_volume():
    obj = _box()
    dims = np.asarray(audit_gaussian_asset(obj).lwh_m)
    failed = repair_gaussian_asset(obj, target_lwh_m=dims * 0.76)
    assert {"volume", "silhouette"} <= set(failed.rollback_reasons)
    assert failed.asset is obj and failed.after == failed.before
    np.testing.assert_array_equal(failed.kept_indices, np.arange(len(obj.xyz)))
    np.testing.assert_array_equal(failed.transform, np.eye(4))
    obj.opacity[(obj.xyz[:, 0] > 0.4) & (obj.xyz[:, 0] < 1.2)] = 0.3
    # Keep a connected strip below the missing roof.
    obj.opacity[obj.xyz[:, 2] == 0] = 0.8
    lost = repair_gaussian_asset(obj, thresholds=GaussianThresholds(tau_alpha=0.5))
    assert lost.volume_ratio == 1 and min(lost.alpha_iou) < 0.92
    assert "silhouette" in lost.rollback_reasons and lost.asset is obj


def test_ambiguous_components_and_degenerate_core_fail_closed():
    xyz = _box().xyz
    obj = _asset(np.concatenate((xyz, xyz + [5, 0, 0])))
    r = repair_gaussian_asset(obj)
    assert r.rolled_back and r.asset is obj
    assert r.before.floater_ratio == 0.5
    for xyz in (np.zeros((0, 3)), np.zeros((4, 3)), np.full((5, 3), np.nan)):
        obj = _asset(xyz)
        r = repair_gaussian_asset(obj)
        assert r.rolled_back and r.asset is obj
        assert r.rollback_reasons == ("insufficient_core",)


def test_activation_boundaries_and_invalid_rows():
    obj = _box()
    obj.opacity[:3] = [0.02, 0.019, 1.1]
    obj.scales[3, 1] = 0
    obj.quaternions[4] = 0
    obj.sh[5] = np.nan
    with pytest.raises(ValueError, match="quaternion"):
        obj.validate()
    a = audit_gaussian_asset(obj)
    assert (
        a.invalid_scale_ratio
        == a.invalid_quaternion_ratio
        == a.invalid_opacity_ratio
        == 1 / len(obj.xyz)
    )
    assert a.low_opacity_ratio == 1 / len(obj.xyz)
    r = repair_gaussian_asset(obj)
    assert not r.rolled_back and 0 in r.kept_indices
    assert not set(range(1, 6)).intersection(r.kept_indices)
    r.asset.validate()
    obj = replace(_box(), conventions=LOG)
    obj.scales[0] = 1000
    obj.scales[1] = -1000
    with pytest.raises(ValueError, match="scale"):
        obj.validate()
    with pytest.raises(ValueError):
        repair_gaussian_asset(obj, target_lwh_m=[0, 1, 1])


@pytest.mark.parametrize(
    "key,value",
    [
        ("sh_degree", -1),
        ("sh_degree", 1.1),
        ("coord_frame", ""),
        ("scale_activation", "auto"),
        ("opacity_activation", "exp"),
        ("quat_order", "auto"),
    ],
)
def test_no_guessing(key, value):
    with pytest.raises(ValueError):
        replace(LINEAR, **{key: value})


def test_shape_and_frame_contract():
    with pytest.raises(ValueError):
        audit_gaussian_asset(replace(_box(), conventions=replace(LINEAR, coord_frame="camera")))
    with pytest.raises(ValueError):
        replace(_box(), scales=np.ones(3))
    with pytest.raises(ValueError):
        replace(_box(), conventions=replace(LINEAR, sh_degree=1))


def test_extreme_target_and_unrepresentable_export_fail_closed(tmp_path):
    obj = _box()
    with np.errstate(all="raise"):
        rejected = repair_gaussian_asset(obj, target_lwh_m=[1e160] * 3)
    assert rejected.rolled_back and rejected.asset is obj
    obj.scales[0, 0] = 1e-60
    path = tmp_path / "model.ply"
    with pytest.raises(ValueError, match="float32"):
        write_gaussian_asset(path, obj)
    assert not path.exists()


def test_sparse_grid_and_repeatability():
    obj = _box()
    xyz = np.vstack([obj.xyz, [1e6, 2e6, 3e6]])
    bad = _asset(xyz)
    one = repair_gaussian_asset(bad)
    two = repair_gaussian_asset(bad)
    assert not one.rolled_back and one.before.floater_count == 1
    assert one.alpha_iou == two.alpha_iou
    np.testing.assert_array_equal(one.asset.xyz, obj.xyz)
    np.testing.assert_array_equal(two.asset.xyz, one.asset.xyz)
    with pytest.raises(ValueError):
        repair_gaussian_asset(obj, resolution=0)
    with pytest.raises(ValueError):
        GaussianThresholds(tau_s=np.nan)


@pytest.mark.parametrize("binary", [True, False])
def test_ply_roundtrip_and_degree_contract(tmp_path, binary):
    obj = _box()
    n = len(obj.xyz)
    obj = replace(
        obj,
        conventions=replace(LOG, sh_degree=2),
        scales=np.log(obj.scales),
        sh=np.arange(n * 27).reshape(n, 9, 3) / 1000,
        extras={"nx": np.ones(n)},
    )
    p = tmp_path / "model.ply"
    write_gaussian_asset(p, obj, binary=binary)
    back = read_gaussian_asset(p, obj.conventions)
    for name in ("xyz", "scales", "quaternions", "opacity", "sh"):
        np.testing.assert_allclose(getattr(back, name), getattr(obj, name), rtol=1e-6)
    np.testing.assert_array_equal(back.extras["nx"], 1)
    with pytest.raises(ValueError, match="f_rest"):
        read_gaussian_asset(p, LOG)
    with pytest.raises(ValueError, match="count"):
        read_gaussian_asset(p, obj.conventions, max_gaussians=10)
    with pytest.raises(TypeError):
        read_gaussian_asset(p)
    p.write_bytes(p.read_bytes()[:-512])
    with pytest.raises(ValueError):
        read_gaussian_asset(p, obj.conventions)


def test_big_endian_reordered_fields_and_corrupt_input(tmp_path):
    p = tmp_path / "test.ply"
    names = [
        "rot_2",
        "rot_1",
        "rot_0",
        "rot_3",
        "scale_1",
        "scale_2",
        "scale_0",
        "opacity",
        "f_dc_1",
        "f_dc_0",
        "f_dc_2",
        "z",
        "y",
        "x",
    ]
    header = "ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    values = np.array([0, 0, 1, 0, 0.1, 0.2, 0.3, 0.5, 8, 9, 7, 3, 2, 1], dtype=">f4")
    p.write_bytes(header.encode() + values.tobytes())
    obj = read_gaussian_asset(p, LINEAR)
    np.testing.assert_allclose(obj.scales, [[0.3, 0.1, 0.2]])
    np.testing.assert_array_equal(obj.sh, [[[9, 8, 7]]])
    np.testing.assert_array_equal(obj.xyz, [[1, 2, 3]])
    values[2] = np.nan
    p.write_bytes(header.encode() + values.tobytes())
    with pytest.raises(ValueError):
        read_gaussian_asset(p, LINEAR)
    damaged = read_gaussian_asset(p, LINEAR, strict=False)
    assert audit_gaussian_asset(damaged).nan_inf_ratio == 1
    with pytest.raises(ValueError):
        write_gaussian_asset(p, damaged)
    p.write_bytes(
        b"ply\nformat ascii 1.0\nelement vertex 5\nproperty list uchar int item\nend_header\n"
    )
    with pytest.raises(ValueError):
        read_gaussian_asset(p, LINEAR)


def test_splat_32_byte_layout_and_contract(tmp_path):
    obj = _box()
    p = tmp_path / "cloud.splat"
    write_gaussian_asset(p, obj)
    raw = p.read_bytes()
    assert len(raw) == len(obj.xyz) * 32
    assert raw[24:32] == bytes([128, 128, 128, 204, 255, 128, 128, 128])
    back = read_gaussian_asset(p, LINEAR)
    np.testing.assert_allclose(back.xyz, obj.xyz)
    np.testing.assert_allclose(back.alpha, obj.alpha)
    np.testing.assert_allclose(back.covariance(), obj.covariance(), atol=1e-8)
    with pytest.raises(ValueError):
        read_gaussian_asset(p, LOG)
    with pytest.raises(ValueError):
        write_gaussian_asset(p, replace(obj, conventions=LOG))
    p.write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        read_gaussian_asset(p, LINEAR)


def test_heading_and_trajectory_checks_preserve_input_order(tmp_path):
    obj = _box()
    assert audit_gaussian_asset(obj, velocity_xy=(-3, 0)).velocity_error_deg == 180
    side = replace(obj, xyz=obj.xyz[:, [1, 0, 2]])
    assert "heading_axis" in audit_gaussian_asset(side).flags
    states = [
        {
            "timestamp": i / 10,
            "x": i / 2,
            "y": 0,
            "z": 0,
            "heading": 0,
            "l": 1.6,
            "w": 0.8,
            "h": 0.4,
        }
        for i in range(10)
    ]
    a = audit_dynamic_gs_track(obj, states)
    assert not a.flags and a.velocity_error_deg == 0
    states[2]["timestamp"] = 0
    states[4]["l"] = 3.5
    states[5]["heading"] = 1.5
    states[6]["x"] = 100
    states[7]["asset_path"] = tmp_path / "missing.ply"
    states[9]["timestamp"] = 2
    b = audit_dynamic_gs_track(audit_gaussian_asset(obj), states)
    assert {
        "timestamp_order",
        "timestamp_gap",
        "pose_jitter",
        "scale_jitter",
        "dimension_mismatch",
        "broken_path",
    } <= set(b.flags)
    assert b.gap_count == 1 and b.nonmonotonic_count == 1
    assert b.dimension_mismatch_count == 1 and b.scale_jitter_count == 2


def test_track_wrap_direction_and_missing_frames():
    obj = _box()
    states = [
        {
            "timestamp": i / 10,
            "x": -i,
            "y": 0,
            "z": 0,
            "heading": (-1) ** i * (np.pi - 0.01),
            "lwh_m": (1.6, 0.8, 0.4),
        }
        for i in range(4)
    ]
    assert not audit_dynamic_gs_track(obj, states).flags
    for state in states:
        state["heading"] = 0
    assert "velocity_alignment" in audit_dynamic_gs_track(obj, states).flags
    states[1]["z"] = np.nan
    states.append({})
    a = audit_dynamic_gs_track(obj, states, check_velocity=False)
    assert a.invalid_frame_count == 2 and a.flags == ("invalid_frame",)
    assert audit_dynamic_gs_track(obj, []).flags == ("empty_track",)
