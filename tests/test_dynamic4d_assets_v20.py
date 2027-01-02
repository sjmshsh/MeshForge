"""Analytic motion, adversarial clips, and original articulated GLB fixtures."""

import json
import shutil
import struct
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from meshforge.ad_gs import GaussianAsset, GaussianConventions
from meshforge.dynamic4d import (
    Dynamic4DAsset,
    audit_dynamic_4d_asset,
    clean_dynamic_4d_asset,
    export_dynamic_4d_bundle,
    load_animated_glb,
)
from meshforge.dynamic4d import asset_pipeline as pipeline
from meshforge.sequence import RightsRecord

RIGHTS = RightsRecord(
    source_dataset="Original kinetic sculptures",
    upstream_url="https://github.com/sjmshsh/MeshForge",
    upstream_revision="2.0",
    license_id="CC0-1.0",
    attribution="MeshForge contributors",
    allowed_uses=("render", "redistribute"),
    domain="procedural_original",
    export_allowed=True,
)
SCULPTURES = ("pinwheel", "pendulum", "seesaw", "clock", "crane", "signal")


def rigged_glb(path, sculpture):
    """Write a self-contained two-joint GLB. Dimensions are metres, Y up."""
    binary = bytearray()
    views, accessors, primitives = [], [], []
    palette = [
        [0.055, 0.14, 0.20],
        [0.9, 0.2, 0.05],
        [0.02, 0.64, 0.57],
        [1.0, 0.65, 0.07],
        [0.8, 0.87, 0.9],
    ]

    def pack(array, kind, dtype="<f4"):
        data = np.array(array, dtype=dtype)
        offset = len(binary)
        binary.extend(data.tobytes())
        binary.extend(bytes(-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": data.nbytes})
        entry = {
            "bufferView": len(views) - 1,
            "count": len(data),
            "type": kind,
            "componentType": {"<f4": 5126, "<u4": 5125, "<u2": 5123}[dtype],
        }
        if kind in ("VEC3", "SCALAR"):
            entry.update(
                min=np.atleast_1d(data.min(0)).tolist(), max=np.atleast_1d(data.max(0)).tolist()
            )
        accessors.append(entry)
        return len(accessors) - 1

    def add(mesh, colour, moving=0):
        joint = pack(np.tile([moving, 0, 0, 0], (len(mesh.vertices), 1)), "VEC4", "<u2")
        weight = pack(np.tile([1, 0, 0, 0], (len(mesh.vertices), 1)), "VEC4")
        attrs = {"POSITION": pack(mesh.vertices, "VEC3"), "JOINTS_0": joint, "WEIGHTS_0": weight}
        primitives.append(
            {
                "attributes": attrs,
                "material": colour,
                "indices": pack(mesh.faces.ravel(), "SCALAR", "<u4"),
            }
        )

    def bar(size, centre, colour, moving=0, angle=0):
        m = trimesh.creation.box(size)
        m.apply_translation(centre)
        m.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        add(m, colour, moving)

    def disk(radius, depth, centre, colour, moving=0):
        m = trimesh.creation.cylinder(radius, depth, sections=32)
        add(m.apply_translation(centre), colour, moving)

    assert sculpture in SCULPTURES
    bar([0.84, 0.12, 0.52], [0, -1.19, -0.14], 0)
    bar([0.16, 1.13, 0.14], [0, -0.565, -0.17], 2)
    disk(0.155, 0.16, [0, 0, -0.02], 0)
    disk(0.104, 0.04, [0, 0, 0.19], 3, 1)
    t = np.arange(16) / 12
    angle = 0.7 * np.sin(t * 4.8)
    if sculpture == "pinwheel":
        for j in range(6):
            bar([0.21, 0.76, 0.1], [0.07, 0.61, 0.115], 1 + j % 3, 1, j * np.pi / 3)
        angle = 3.2 * t
    elif sculpture == "pendulum":
        bar([0.043, 0.64, 0.07], [0, -0.4, 0.115], 4, 1)
        disk(0.2, 0.11, [0, -0.92, 0.115], 1, 1)
    elif sculpture == "seesaw":
        bar([1.94, 0.13, 0.1], [0, 0, 0.115], 3, 1)
        for sign in (-1, 1):
            disk(0.155, 0.1, [sign * 0.77, 0.22, 0.115], 2 + sign, 1)
    elif sculpture == "clock":
        disk(0.91, 0.14, [0, 0, -0.03], 4)
        for j in range(12):
            bar([0.03, 0.09, 0.02], [0, 0.8, 0.052], 0, 0, j * np.pi / 6)
        bar([0.075, 0.85, 0.066], [0, 0.27, 0.108], 1, 1)
        angle = -4 * t
    elif sculpture == "crane":
        bar([1.52, 0.115, 0.12], [0.42, 0, 0.125], 3, 1)
        bar([0.3, 0.36, 0.19], [-0.49, 0, 0.125], 0, 1)
        disk(0.12, 0.105, [1.3, 0, 0.125], 2, 1)
        angle = 0.25 + 0.56 * np.sin(t * 4.8)
    else:
        bar([0.12, 0.8, 0.085], [0, 0.4, 0.115], 4, 1)
        bar([0.67, 0.39, 0.08], [0.395, 0.6, 0.115], 1, 1)
        angle = -0.7 + angle
    keys = pack(t, "SCALAR")
    q = pack([[0, 0, np.sin(a / 2), np.cos(a / 2)] for a in angle], "VEC4")
    bind = pack(np.tile(np.eye(4).reshape(1, 16), (2, 1)), "MAT4")
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [{"name": "Stand", "children": [1]}, {"name": "Pivot"}, {"mesh": 0, "skin": 0}],
        "skins": [{"joints": [0, 1], "skeleton": 0, "inverseBindMatrices": bind}],
        "meshes": [{"primitives": primitives}],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": c + [1.0], "metallicFactor": 0.1}}
            for c in palette
        ],
        "animations": [
            {
                "samplers": [{"input": keys, "output": q}],
                "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
            }
        ],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def triangle(n=9):
    p = np.array([[1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [1.0, 1.0, 2.0]])
    v = p + np.arange(n)[:, None, None] * [0.02, 0, 0]
    return Dynamic4DAsset(v, np.array([[0, 1, 2]]), fps=10, rights=RIGHTS)


def test_constant_rest_transform_preserves_translation_and_growth():
    a = triangle()
    a.vertices[:, 1, 0] += np.arange(a.T) * 0.1
    original = a.vertices.copy()
    b = clean_dynamic_4d_asset(a)
    assert b.T == 9 and b.duration_s == pytest.approx(0.8)
    assert b.topology_constant and not b.has_skeleton
    np.testing.assert_allclose(b.vertices[0].min(0), [-0.5, -0.5, 0])
    np.testing.assert_allclose(np.diff(b.vertices, axis=0), np.diff(original, axis=0) / 2)
    np.testing.assert_allclose(original, a.vertices)
    np.testing.assert_allclose(b.vertices, original @ b.transform[:3, :3].T + b.transform[:3, 3])
    metric = clean_dynamic_4d_asset(a, target_size_m=None)
    np.testing.assert_allclose(np.diff(metric.vertices, axis=0), np.diff(original, axis=0))


def test_kinematics_from_irregular_timestamps_and_loop():
    t = np.array([1, 1.05, 1.15, 1.3, 1.42, 1.6, 1.7, 1.8, 2.0])
    v = triangle().vertices[0] + t[:, None, None] * [1, 2, 2]
    a = replace(triangle(), vertices=v, timestamps=t, loop=True)
    r = audit_dynamic_4d_asset(a)
    assert r.velocity_p95 == pytest.approx(3)
    assert r.centroid_velocity_p95 == pytest.approx(3)
    assert r.acceleration_p95 < 1e-10 and r.centroid_jerk_p95 < 1e-9
    assert r.loop_seam_snap and not r.static_animation_flag
    assert not r.teleport_frames
    assert not audit_dynamic_4d_asset(replace(a, loop=False)).loop_seam_snap


def test_tear_collapse_teleport_ground_and_static():
    a = triangle()
    a.vertices[1, 1, 0] += 4
    a.vertices[2, 1] = a.vertices[2, 0] + [0.01, 0, 0]
    a.vertices[4:, :, 0] += 12
    a.vertices[-1, :, 2] -= 2.5
    r = audit_dynamic_4d_asset(a)
    assert r.max_edge_ratio == pytest.approx(3) and r.min_edge_ratio == pytest.approx(0.005)
    assert r.torn_edges[1] > 0 and r.torn_edges[2] > 0 and 4 in r.teleport_frames
    assert r.penetration_m[-1] == pytest.approx(0.5)
    assert {"skinning_tear", "teleport", "ground_penetration"} <= set(r.flags)
    a.vertices[:] = a.vertices[0]
    assert audit_dynamic_4d_asset(a).static_animation_flag


@pytest.mark.parametrize("coplanar", [True, False])
def test_real_triangle_crossings_not_just_overlapping_boxes(coplanar):
    a = np.array([[0, 0, 1], [2, 0, 1], [0, 2, 1]], float)
    b = np.array([[1.4, 1.4, 1], [1.9, 1.4, 1], [1.4, 1.9, 1]])
    if not coplanar:
        b[:, 2] += [-0.5, 0.5, 0.0]
    width = np.vstack([a, b])
    inside = np.vstack([a, b - [1.0, 1.0, 0]])
    clip = Dynamic4DAsset([width, inside, width], [[0, 1, 2], [3, 4, 5]])
    r = audit_dynamic_4d_asset(clip)
    assert r.self_intersections == (0, 1, 0)
    assert r.intersection_spikes == (1,)


def test_topology_and_correspondence_fail_closed(tmp_path):
    a = triangle(2)
    variants = [
        replace(a, faces=[a.faces, a.faces[:, ::-1]]),
        replace(a, vertices=(a.vertices[0], np.vstack([a.vertices[1], np.zeros((1, 3))]))),
        replace(a, point_ids=np.array([[0, 1, 2], [0, 2, 1]])),
    ]
    for bad in variants:
        audit = audit_dynamic_4d_asset(bad)
        assert not audit.topology_constant and audit.velocity_p95 is None
        assert "topology_change" in audit.flags and not audit.static_animation_flag
        with pytest.raises(ValueError, match="topology"):
            clean_dynamic_4d_asset(bad)
        with pytest.raises(ValueError, match="topology"):
            export_dynamic_4d_bundle(bad, tmp_path / "broken")


def test_bounded_isolated_repair_and_rollback():
    a = triangle()
    a.vertices[4, :, 1] += 0.09
    assert audit_dynamic_4d_asset(a).jitter_frames == (4,)
    clean = clean_dynamic_4d_asset(a)
    assert clean.smoothed_frames == (4,)
    np.testing.assert_allclose(clean.vertices, clean_dynamic_4d_asset(triangle()).vertices)
    # A single pulse may be intentional. Removing all evidence of motion fails L1.
    a.vertices[:] = a.vertices[0]
    a.vertices[4, :, 1] += 0.09
    restored = clean_dynamic_4d_asset(a)
    assert restored.rolled_back and not restored.smoothed_frames
    assert not audit_dynamic_4d_asset(restored).static_animation_flag
    # Don't soften a step, or replace a large excursion.
    for selection in (4, slice(4, None)):
        step = triangle()
        step.vertices[selection, :, 1] += 1.0
        unchanged = clean_dynamic_4d_asset(step)
        assert not unchanged.smoothed_frames
        np.testing.assert_allclose(
            np.diff(unchanged.vertices, axis=0), np.diff(step.vertices, axis=0) / 2
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"fps": 0},
        {"fps": np.inf},
        {"timestamps": [0, 0]},
        {"timestamps": [1, np.nan]},
        {"vertices": np.full((2, 3, 3), np.nan)},
        {"faces": [[-1, 0, 1]]},
        {"faces": [[0, 1, 3]]},
        {"faces": [[0.0, 1.0, 2.0]]},
        {"faces": None},
        {"bone_ids": np.array([1])},
    ],
)
def test_contract_rejects_corruption(fields):
    with pytest.raises(ValueError):
        replace(triangle(2), **fields)


def test_gaussian_trajectory_rotation_grounding_and_support():
    splats = GaussianAsset(
        np.array([[1, 0, 0], [2, 0, 0]]),
        np.array([[0.3, 0.2, 0.1], [0.1, 0.1, 0.1]]),
        np.ones(2),
        np.tile([1.0, 0, 0, 0], (2, 1)),
        GaussianConventions("linear", "linear", "wxyz", 0, "object_z_up"),
    )
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    poses[1, :3, 3] = [0.2, 0, 0]
    a = Dynamic4DAsset.from_gaussians(splats, poses, [0.0, 0.5])
    assert a.kind == "4dgs" and a.fps == 2
    np.testing.assert_allclose(a.vertices[1, 0], [0.2, 1, 0])
    np.testing.assert_allclose(a.gaussian_axes[1, 0, :, 0], [0, 0.3, 0])
    r = audit_dynamic_4d_asset(a)
    assert r.torn_edges == () and r.min_edge_ratio is None and not r.static_animation_flag
    assert r.penetration_m == pytest.approx([0.1, 0.1])
    b = clean_dynamic_4d_asset(a, target_size_m=2)
    assert max(audit_dynamic_4d_asset(b).penetration_m) == 0
    vertices, faces = pipeline._surface(a)
    np.testing.assert_allclose(
        vertices[1], vertices[0] @ poses[1, :3, :3].T + [0.2, 0, 0], atol=1e-12
    )
    assert faces.shape == (40, 3)
    poses[0, 0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        Dynamic4DAsset.from_gaussians(splats, poses, [0, 0.5])


def test_subpixel_occlusion_and_perspective_depth():
    # Both samples project to pixel (0,0). A small front triangle covers
    # only the first. The slanted back triangle needs reciprocal depth.
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.05, 0.05], [0.35, 0.05], [0.05, 0.35]])
    z = np.array([2.0, 4.0, 4.0, 1.0, 1.0, 1.0])
    f = np.array([[0, 1, 2], [3, 4, 5]])
    q = np.array([[0.1, 0.1], [0.6, 0.6], [3.0, 2.0], [-0.01, 0.1]])
    depth, face, bary, near = pipeline._zbuffer(uv, z, f, q, 3)
    assert near[0] == pytest.approx(1.0)
    assert near[1] == pytest.approx(1 / (0.4 / 2 + 0.6 / 4))
    assert np.isinf(near[2:]).all()
    assert face[0, 0] == 0 and depth[0, 0] == pytest.approx(8 / 3)
    np.testing.assert_allclose(bary[0, 0], [2 / 3, 1 / 6, 1 / 6])
    assert depth[2, 2] == 0 and face[2, 2] == -1


def test_dense_camera_flow_nonrigid_and_mask_alignment(tmp_path):
    v = np.array([[0.0, 0.0, 2.0], [8.0, 0.0, 4.0], [0.0, 8.0, 4.0]])
    dest = v.copy()
    dest[2] += [1, 0, 0]
    K = np.eye(3)
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [0.1, 1.0, -0.4]
    mask = pipeline._pixel_pass(
        tmp_path,
        v @ pose[:3, :3].T + pose[:3, 3],
        dest @ pose[:3, :3].T + pose[:3, 3],
        np.array([[0, 1, 2]]),
        np.array([9]),
        np.array([2]),
        K,
        pose,
        np.array([[0.5, 0.5], [0.5, 0.5]]),
        np.array([8 / 3, 3.0]),
        3,
    )
    assert mask.tolist() == [True, False]
    depth = np.load(tmp_path / "z_depth_m.npy")
    for channel, label in [("bone", 2), ("part", 9)]:
        np.testing.assert_array_equal(
            np.load(tmp_path / f"{channel}_mask.npy"), (depth > 0) * label
        )
    with np.load(tmp_path / "scene_flow_3d.npz") as f:
        np.testing.assert_allclose(f["pixel_xy"][0], [0.5, 0.5])
        np.testing.assert_allclose(f["world"][0], [0, 1 / 6, 0])
        np.testing.assert_allclose(f["camera"][0], [1 / 6, 0, 0])
        np.testing.assert_allclose(f["optical_flow"][0], [1 / 16, 0], atol=1e-7)


def test_export_requires_rights_and_cleans_failed_staging(tmp_path):
    for rights in [
        None,
        replace(RIGHTS, domain="private_restricted"),
        replace(RIGHTS, export_allowed=False),
    ]:
        with pytest.raises(PermissionError):
            export_dynamic_4d_bundle(replace(triangle(), rights=rights), tmp_path / "denied")
    with pytest.raises(FileNotFoundError):
        export_dynamic_4d_bundle(triangle(), tmp_path / "missing", blender_path=tmp_path / "absent")
    assert not list(tmp_path.iterdir())


def test_glb_external_resources_rejected_before_launch(tmp_path):
    path = tmp_path / "external.glb"
    doc = b'{"buffers":[{"uri":"other.bin"}]}'
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, len(doc) + 20, len(doc), b"JSON") + doc)
    with pytest.raises(ValueError, match="external"):
        load_animated_glb(path)


@pytest.mark.skipif(
    not shutil.which("blender"), reason="Blender required for the render round trip"
)
def test_skinned_blender_roundtrip(tmp_path):
    path = tmp_path / "fixture.glb"
    rigged_glb(path, "pinwheel")
    a = load_animated_glb(path, frame_count=5, rights=RIGHTS)
    assert a.has_skeleton and a.bone_count == 2 and a.topology_constant
    assert set(a.bone_ids) == {1, 2}
    assert not audit_dynamic_4d_asset(a).static_animation_flag
    b = export_dynamic_4d_bundle(
        a, tmp_path / "bundle", views=2, resolution=64, samples=1, backend="CPU"
    )
    assert b.reprojection_p95_px < 1e-3
    assert b.optical_flow_max_px < 1e-3
    assert b.conservation_max_m < 1e-6
    with np.load(b.point_tracks_3d) as tracks, np.load(b.scene_flow_3d) as flow:
        assert tracks["world"].shape == (5, 2048, 3)
        assert tracks["visible"].dtype == bool and tracks["visible"].shape == (2, 5, 2048)
        assert tracks["visible"].any() and not tracks["visible"].all()
        np.testing.assert_allclose(
            tracks["world"][:-1] + flow["world"], tracks["world"][1:], atol=1e-12
        )
        np.testing.assert_allclose(np.diff(tracks["xy"], axis=1), flow["optical_flow"])
        for k, pose in enumerate(tracks["T_world_camera"]):
            np.testing.assert_allclose(flow["camera"][k], flow["world"] @ pose[:3, :3])
    assert json.loads(b.manifest.read_text())["rights"] == RIGHTS.to_dict()
    assert not (b.root / "0004" / "01" / "scene_flow_3d.npz").exists()
    with pytest.raises(FileExistsError):
        export_dynamic_4d_bundle(a, b.root)


def test_oscillation_flag_does_not_imply_safe_repair():
    a = triangle()
    a.vertices[1::2, :, 1] += 0.05
    assert "jitter" in audit_dynamic_4d_asset(a).flags
    assert not clean_dynamic_4d_asset(a).smoothed_frames


def test_empty_depth_cannot_pass_by_projecting_only_the_tracks(tmp_path):
    v = np.array([[0.0, 0.0, 1.0], [0.02, 0.0, 1.0], [0.0, 0.02, 1.0]])
    with pytest.raises(ValueError, match="empty depth"):
        pipeline._pixel_pass(
            tmp_path,
            v,
            None,
            np.array([[0, 1, 2]]),
            np.array([1]),
            np.array([0]),
            np.eye(3),
            np.eye(4),
            np.array([[0.01, 0.01]]),
            np.ones(1),
            8,
        )


def test_rotating_anisotropic_gaussian_is_not_static():
    angle = np.arange(6) * np.pi / 12
    axes = np.array(
        [[[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]] for t in angle]
    ) @ np.diag([0.3, 0.1, 0.08])
    a = Dynamic4DAsset(np.zeros((len(angle), 1, 3)), kind="4dgs", gaussian_axes=axes[:, None])
    assert not audit_dynamic_4d_asset(a).static_animation_flag


@pytest.mark.skipif(
    not shutil.which("blender"), reason="Blender required for the render round trip"
)
def test_gaussian_surface_roundtrip(tmp_path):
    centers = np.array([[[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]], [[0.0, 0.1, 0.0], [0.6, -0.1, 0.0]]])
    axes = np.tile(np.diag([0.18, 0.12, 0.15]), (2, 2, 1, 1))
    asset = Dynamic4DAsset(centers, kind="4dgs", gaussian_axes=axes, rights=RIGHTS)
    b = export_dynamic_4d_bundle(
        asset, tmp_path / "shells", views=1, resolution=48, points=128, samples=1, backend="CPU"
    )
    assert json.loads(b.manifest.read_text())["surface"] == "one-sigma icosahedra"
    with np.load(b.point_tracks_3d) as tracks, np.load(b.scene_flow_3d) as flow:
        assert set(tracks["part_id"]) == {1, 2}
        expected = (centers[1] - centers[0])[tracks["part_id"] - 1]
        np.testing.assert_allclose(flow["world"][0], expected, atol=2e-8)
        assert tracks["visible"].any()
