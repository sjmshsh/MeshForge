"""Offline regressions for camera convention, visibility, color space and GLB packing."""

import json
import struct

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshforge.geometry import pbr_complete as pbr
from meshforge.geometry.audit_v1 import uv_quality


def _maps(view, color, rough=0.4, metal=0.8):
    return pbr.MaterialView(
        np.broadcast_to(color, view.normal.shape),
        np.full(view.mask.shape, rough),
        np.full(view.mask.shape, metal),
    )


def _paint(views):
    return [
        _maps(view, {"front": [1, 0, 0], "back": [0, 0, 1]}.get(view.name, [0, 1, 0]))
        for view in views
    ]


def _quad(z):
    return trimesh.Trimesh(
        vertices=[[-1, -1, z], [1, -1, z], [1, 1, z], [-1, 1, z]],
        faces=[[0, 1, 2], [2, 3, 0]],
        process=False,
    )


def test_metric_depth_world_normals_and_silhouette():
    mesh = _quad(4.5)
    mesh.apply_translation([3, -7, 0])
    views = pbr.render_views(mesh, 48)
    assert [v.name for v in views] == ["front", "right", "back", "left", "top", "bottom"]
    front, side, back = views[:3]
    assert not side.mask.any()
    assert not front.mask[0, 0] and front.mask[24, 24]
    assert np.all(front.depth[~front.mask] == 0)
    np.testing.assert_allclose(front.depth[front.mask], 2 * np.sqrt(2))
    np.testing.assert_allclose(front.position[front.mask, 2], 4.5)
    np.testing.assert_allclose(front.position[front.mask].mean(axis=0), [3, -7, 4.5])
    for view in (front, back):
        np.testing.assert_allclose(view.normal[24, 24], [0, 0, 1])
        normal, xyz = map(np.asarray, pbr._controls(view))
        assert (normal[0, 0] == 255).all() and (xyz[0, 0] == 255).all()
        np.testing.assert_array_equal(normal[24, 24], [128, 0, 128])


def test_depth_winner_blocks_hidden_parallel_face_and_opposite_camera():
    # Shell spacing is much smaller than a pixel. A loose depth threshold leaks.
    mesh = trimesh.util.concatenate([_quad(0), _quad(1e-5)])
    front, _, back = pbr.render_views(mesh, 64)[:3]
    assert np.all(front.face[front.mask] >= 2)
    assert np.all(back.face[back.mask] < 2)
    ids = np.arange(4)
    visible, _, _, weights = pbr._project_visible(
        front, mesh.triangles_center, ids, mesh.face_normals
    )
    np.testing.assert_array_equal(visible, [False, False, True, True])
    np.testing.assert_array_equal(weights, [1, 1])
    valid, *_ = pbr._project_visible(back, mesh.triangles_center, ids, mesh.face_normals)
    assert not valid.any()


def test_cosine_fourth_weights_and_linear_light_blend():
    plane = _quad(0)
    plane.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 6, [0, 1, 0]))
    views = pbr.render_views(plane, 96)
    maps = [_maps(v, [1, 0, 0] if v.name == "front" else [0, 0, 1]) for v in views]
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[1, 1], [0, 1], [0, 0]]])
    color, _, stats = pbr._bake_views(plane, pbr._texels(uv, 64), views, maps, 64)
    # 0.75² / (0.75² + 0.25²) = 0.9 linear red, 0.1 linear blue.
    np.testing.assert_allclose(np.asarray(color)[45, 30], [243, 0, 89], atol=1)
    assert stats["direct_coverage"] > 0.97
    assert stats["observations"]["back"] == 0


def test_seam_inpainting_uses_world_neighbors_and_preserves_samples():
    points = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1e-5]])
    normals = np.array([[0, 0, 1], [0, 0, -1], [0, 0, -1]])
    values = np.eye(3)
    pbr._inpaint(values, np.array([True, True, False]), points, normals)
    np.testing.assert_allclose(values, np.eye(3)[[0, 1, 1]])
    with pytest.raises(ValueError, match="No visible"):
        pbr._inpaint(values, np.zeros(3, bool), points, normals)


def test_no_spatial_transfer_to_fully_hidden_reverse_side():
    points = np.array([[0, 0, 1], [0, 1, 1], [0, 0, 0.99], [0, 1, 0.99]])
    normals = np.array([[0, 0, 1]] * 2 + [[0, 0, -1]] * 2)
    colors = np.array([[1.0, 0], [0, 1.0], [0, 0], [0, 0]])
    pbr._inpaint(colors, np.array([True, True, False, False]), points, normals)
    np.testing.assert_allclose(colors[2:], 0.5)


def test_large_world_offset_preserves_bake():
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[1, 1], [0, 1], [0, 0]]])
    samples = pbr._texels(uv, 64)
    bakes = []
    for offset in (0, 1e7):
        mesh = _quad(0)
        mesh.apply_translation([offset, 0, 0])
        views = pbr.render_views(mesh, 96)
        color, _, stats = pbr._bake_views(mesh, samples, views, _paint(views), 64)
        bakes.append((color.tobytes(), stats))
    assert bakes[0] == bakes[1]


@pytest.mark.parametrize("inverted", [False, True])
def test_winding_vote_does_not_cull_entire_inside_out_shell(tmp_path, inverted):
    mesh = trimesh.creation.box()
    if inverted:
        mesh.invert()
    source, output = tmp_path / "mesh.glb", tmp_path / "paint.glb"
    mesh.export(source)
    report = pbr.complete_pbr(source, output, _paint, view_size=64, texture_size=96)
    assert report["winding_reversed"] is inverted
    assert report["input_backface_fraction"] == float(inverted)
    assert report["direct_coverage"] > 0.9
    assert trimesh.load(output, force="mesh", process=False).volume == pytest.approx(1)


def test_packed_glb_front_back_no_ghost_or_uv_overlap(tmp_path):
    src, out = tmp_path / "cube.glb", tmp_path / "painted.glb"
    mesh = trimesh.creation.box()
    # An existing folded texture must not leak into the conditioning or output.
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)), image=Image.new("RGB", (2, 2), "white")
    )
    mesh.export(src)
    original = src.read_bytes()
    metrics = pbr.complete_pbr(src, out, _paint, view_size=96, texture_size=128)
    assert src.read_bytes() == original
    assert metrics["direct_coverage"] > 0.9
    assert all(metrics["observations"].values())
    assert metrics["inpainted_texels"] == pytest.approx(
        (1 - metrics["direct_coverage"]) * metrics["atlas_texels"]
    )

    data = out.read_bytes()
    assert data[:4] == b"glTF"
    size = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + size])
    assert len(document["images"]) == 2
    assert all("bufferView" in im and "uri" not in im for im in document["images"])
    result = trimesh.load(out, force="mesh", process=False)
    assert len(result.faces) == 12
    np.testing.assert_allclose(result.bounds, mesh.bounds)
    uv = result.visual.uv[result.faces]
    _, overlap = uv_quality(result.area_faces, uv)
    assert overlap == 0
    assert 0 <= uv.min() <= uv.max() <= 1
    material = result.visual.material
    assert material.roughnessFactor == material.metallicFactor == 1
    np.testing.assert_array_equal(
        np.asarray(material.metallicRoughnessTexture)[0, 0], [255, 102, 204]
    )
    centers = uv.mean(axis=1)
    rgb = np.asarray(material.to_color(centers))[:, :3]
    z = result.face_normals[:, 2]
    assert (rgb[z > 0.9] == [255, 0, 0]).all()
    assert (rgb[z < -0.9] == [0, 0, 255]).all()


def test_small_mesh_without_xatlas_and_transformed_instances(tmp_path, monkeypatch):
    def unavailable(*_):
        raise ImportError

    monkeypatch.setattr(pbr, "_atlas_uv", unavailable)
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box())
    scale = np.diag([-2.0, 1, 1, 1])
    scale[0, 3] = 4
    scene.add_geometry(trimesh.creation.box(), transform=scale)
    src, dst = tmp_path / "two.glb", tmp_path / "done.glb"
    scene.export(src)
    stats = pbr.complete_pbr(src, dst, _paint, view_size=64, texture_size=128)
    assert stats["unwrap"] == "triangle_grid"
    result = trimesh.load(dst, force="mesh", process=False)
    np.testing.assert_allclose(result.bounds, scene.bounds)
    assert result.volume == pytest.approx(3)
    with pytest.raises(ImportError, match="xatlas"):
        pbr._unwrap(trimesh.creation.icosphere(), 32)


def test_uv_overlap_and_range_errors():
    triangle = np.array([[[0, 0], [1, 0], [0, 1]]])
    with pytest.raises(ValueError, match="Overlapping"):
        pbr._texels(np.repeat(triangle, 2, axis=0), 64)
    with pytest.raises(ValueError, match="Invalid UV"):
        pbr._texels(triangle + 1, 64)


def test_repack_coincident_charts_before_inference(monkeypatch):
    mesh = _quad(0)
    original = mesh.triangles.copy()
    calls = []

    def pack(vertices, _, size, padding):
        calls.append(vertices)
        first = np.array([[0, 0], [0.4, 0], [0, 0.4]])
        return np.stack([first, first + (0 if len(calls) == 1 else 0.5)]).ravel()

    monkeypatch.setattr(pbr, "_atlas_uv", pack)
    _, method, (_, face, _) = pbr._prepare_atlas(mesh, 64)
    assert method == "xatlas_isolated"
    assert set(face) == {0, 1}
    np.testing.assert_array_equal(original, mesh.triangles)
    np.testing.assert_allclose(np.diff(calls[1], axis=1), np.diff(original, axis=1) / 2)


@pytest.mark.parametrize("error", ["count", "shape", "nan", "range"])
def test_bad_prediction_never_replaces_output(tmp_path, error):
    src, dst = tmp_path / "a.glb", tmp_path / "out.glb"
    trimesh.creation.box().export(src)
    dst.write_bytes(b"previous")

    def broken(views):
        if error == "count":
            return _paint(views[:-1])
        if error == "shape":
            return [pbr.MaterialView(np.ones((3, 3, 3)), np.ones((3, 3)), np.ones((3, 3)))] * 6
        return [_maps(v, [0, 1, 0], metal=np.nan if error == "nan" else 2) for v in views]

    with pytest.raises(ValueError):
        pbr.complete_pbr(src, dst, broken, view_size=32, texture_size=64)
    assert dst.read_bytes() == b"previous"
    with pytest.raises(ValueError, match="separate"):
        pbr.complete_pbr(src, src, _paint)
