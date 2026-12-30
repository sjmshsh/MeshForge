"""CPU numerical checks and optional end-to-end Blender geometry regression tests."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshforge.contracts import AssetRecord
from meshforge.geometry import AuditV1Op, IngestOp, ReprExportOp, WatertightBakeOp
from meshforge.geometry.audit_v1 import _front_aligned, sliver_face_ratio, uv_quality
from meshforge.geometry.ingest import source_format
from meshforge.geometry.repr_export import (
    _colors,
    _NumpyBVH,
    _Queries,
    _surface,
    export_representations,
)
from meshforge.geometry.watertight_bake import visual_metrics
from meshforge.ops.base import get_op_cls
from meshforge.ops.gbuffer_render import (
    CHANNELS,
    GBufferRenderOp,
    _geometry_passes,
    _masked_uint8,
)
from meshforge.ops.render_pool import BlenderRenderFusedOp


@pytest.mark.parametrize(
    "ext", ["glb", "gltf", "obj", "fbx", "stl", "ply", "usd", "usdc", "usda", "usdz"]
)
def test_format_families(ext):
    assert source_format("model." + ext.upper()) == ("usd" if ext.startswith("usd") else ext)


def test_registry_and_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        source_format("unsupported.blend")
    assert get_op_cls("mesh_ingest") is IngestOp
    assert get_op_cls("mesh_audit_v1") is AuditV1Op
    assert get_op_cls("watertight_bake") is WatertightBakeOp
    assert get_op_cls("repr_export") is ReprExportOp
    assert get_op_cls("gbuffer_render") is GBufferRenderOp


def test_uv_overlap_uses_triangle_interiors_and_separate_atlases():
    first = [[0, 0], [1, 0], [0, 1]]
    second = [[1, 1], [1, 0], [0, 1]]
    assert uv_quality([1, 1], [first, second]) == (0, 0)
    assert uv_quality([1, 1], [first, first]) == (0, 1)
    assert uv_quality([1, 1], [first, first], [0, 1]) == (0, 0)
    assert uv_quality([1, 1], [first, np.asarray(first) * 0.5])[1] == pytest.approx(0.25, abs=0.01)


def test_uv_density_and_collapsed_islands():
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 0], [0.1, 0], [0, 0.1]]])
    assert uv_quality([1, 1], uv)[0] == pytest.approx(0.5)
    assert uv_quality([100, 1], 7 * uv)[0] == 0
    assert uv_quality([2, 1], np.zeros_like(uv)) == (1, 0)
    with pytest.raises(ValueError):
        uv_quality([1, 1], uv[:, 0])


def test_slivers_and_front_orientation():
    triangles = np.array(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 0, 0], [1, 0, 0], [0, 0.02, 0]],
            [[0, 0, 0], [1, 0, 0], [0.5, 0.01, 0]],
        ]
    )
    assert sliver_face_ratio(triangles) == pytest.approx(2 / 3)
    vertices = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 1]])
    assert not _front_aligned(vertices, {})
    assert _front_aligned(vertices, {"front_axis": "-Y"})
    assert not _front_aligned(vertices, {"front_axis": "X"})


def test_local_ssim_and_psnr():
    pixels = np.zeros((20, 24, 3))
    assert visual_metrics(pixels, pixels) == pytest.approx((120, 1))
    psnr, ssim = visual_metrics(pixels, pixels + 0.1)
    assert psnr == pytest.approx(20)
    assert ssim == pytest.approx(0.0001 / 0.0101)
    with pytest.raises(ValueError):
        visual_metrics(pixels, pixels[:, :-1])


def test_gate_keeps_failed_candidate_out_of_pipeline(monkeypatch):
    record = AssetRecord(asset_id="a", mesh_path="input.glb", extra={"source_format": "obj"})
    candidate = {"status": "needs_review", "output_glb": "candidate.glb"}
    with WatertightBakeOp(backend="CPU") as op:
        monkeypatch.setattr(op, "_job", lambda _: candidate)
        rejected = op.process(record)
        assert rejected.mesh_path == record.mesh_path
        assert rejected.extra["watertight_bake"]["output_glb"] == "candidate.glb"
        candidate = {
            **candidate,
            "status": "passed",
            "post_audit": {"is_watertight": True},
            "post_audit_v1": {"face_count": 120},
        }
        accepted = op.process(record)
        assert accepted.mesh_path == "candidate.glb" and accepted.audit.is_watertight
        assert accepted.extra["audit_v1"]["face_count"] == 120
    assert record.extra == {"source_format": "obj"}


def test_fast_render_uses_original_worker(monkeypatch):
    record = AssetRecord(asset_id="x", mesh_path="source.glb")
    monkeypatch.setattr(BlenderRenderFusedOp, "_process", lambda self, item: item)
    with GBufferRenderOp(backend="CPU", gbuffer=False) as op:
        assert op.process(record) is record and not op._workers


def test_camera_z_not_ray_length_and_masked_material():
    p = np.array([[[3, 4, 12], [8, 9, 10]]], np.float32)
    mask = np.array([[True, False]])
    depth, normal = _geometry_passes(p, p, mask, {"R": np.eye(3), "T": [0, 0, 2]})
    np.testing.assert_equal(depth, [[14, 0]])
    np.testing.assert_allclose(normal[0, 0], p[0, 0] / 13)
    assert not normal[0, 1].any()
    np.testing.assert_equal(_masked_uint8(np.full((1, 2), 0.5), mask), [[128, 0]])
    np.testing.assert_equal(_masked_uint8(np.full((1, 2), 0.5), mask, srgb=True), [[188, 0]])


def test_numpy_bvh_signed_distance_and_open_mesh():
    mesh = trimesh.creation.box()
    queries = np.array([[0, 0, 0], [0.1, 0.1, 0.3], [1, 0, 0], [0, 0, -1]], dtype=np.float32)
    tree = _NumpyBVH(mesh)
    np.testing.assert_allclose(tree.distance(queries), [0.5, 0.2, 0.5, 0.5], atol=1e-6)
    np.testing.assert_equal(tree.inside(queries), [True, True, False, False])
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    engine = _Queries(mesh)
    assert not engine.closed and (engine.sdf(queries) >= 0).all()


def test_stratification_and_sharp_edges():
    mesh = trimesh.creation.box()
    rng = np.random.default_rng(93)
    points, faces, _ = _surface(mesh, 1200, rng)
    np.testing.assert_equal(np.bincount(faces), np.full(12, 100))
    assert points.shape == (1200, 3)
    edge, _, bary = _surface(mesh, 200, rng, sharp_fraction=1)
    assert ((np.abs(edge) == 0.5).sum(axis=1) >= 2).all()
    np.testing.assert_allclose(bary.sum(axis=1), 1)


def test_texture_sampling_and_vertex_interpolation():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    mesh.visual.vertex_colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]
    bary = np.array([[0.2, 0.4, 0.4]])
    np.testing.assert_equal(_colors([mesh], np.array([0]), bary), [[51, 102, 102]])
    image = Image.new("RGB", (2, 2), (20, 60, 80))
    image.putpixel((1, 0), (175, 132, 88))
    mesh.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 1], [0, 0]], image=image)
    rgb = _colors([mesh], np.array([0, 0]), np.array([[1, 0, 0], [0, 1, 0]]))
    np.testing.assert_equal(rgb, [[20, 60, 80], [175, 132, 88]])


def test_training_arrays_match_analytic_box(tmp_path):
    box = trimesh.creation.box()
    box.apply_translation([4, -3, 10])
    box.visual.vertex_colors = np.tile([220, 50, 100, 255], (8, 1))
    path = tmp_path / "cube.ply"
    box.export(path)
    result = export_representations(path, tmp_path / "npz", sdf_samples=1024)
    assert result["is_watertight_sdf"] and result["n_points"] == 16384
    half = 1 / np.sqrt(3)
    with np.load(result["pointcloud_npz"], allow_pickle=False) as cloud:
        assert (
            cloud["points"].shape == cloud["colors"].shape == cloud["normals"].shape == (16384, 3)
        )
        assert cloud["points"].dtype == cloud["normals"].dtype == np.float32
        assert cloud["colors"].dtype == np.uint8
        assert (cloud["colors"] == [220, 50, 100]).all()
        np.testing.assert_allclose(np.abs(cloud["points"]).max(axis=1), half, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(cloud["normals"], axis=1), 1)
    with np.load(result["sdf_npz"], allow_pickle=False) as field:
        queries = field["query_points"]
        assert queries.shape == (1024, 3) and field["sdf"].shape == (1024,)
        assert field["sdf"].dtype == queries.dtype == np.float32
        distance = np.abs(queries) - half
        expected = np.linalg.norm(np.maximum(distance, 0), axis=1) + np.minimum(
            distance.max(axis=1), 0
        )
        np.testing.assert_allclose(field["sdf"], expected, atol=1e-5)
        assert (np.abs(queries[768:]) <= 1).all()
        assert np.abs(expected[:512]).mean() < np.abs(expected[512:768]).mean()
    with np.load(result["voxel_npz"], allow_pickle=False) as voxels:
        coords = voxels["coords"]
        assert coords.dtype == np.int16 and coords.shape == (36**3, 3)
        assert int(voxels["resolution"]) == 64 and coords.min() == 14 and coords.max() == 49
        assert voxels["occupancy_ratio"] == pytest.approx((36 / 64) ** 3)
    with pytest.raises(ValueError):
        export_representations(path, tmp_path / "bad", voxel_res=0)


@pytest.fixture
def blender(tmp_path):
    executable = (
        os.getenv("BLENDER_EXECUTABLE")
        or shutil.which("blender-headless")
        or shutil.which("blender")
    )
    if not executable:
        pytest.skip("Set BLENDER_EXECUTABLE for integration tests")
    return {"backend": "CPU", "blender_path": executable, "output_dir": tmp_path}


@pytest.fixture
def textured_box(tmp_path):
    box = trimesh.creation.box()
    box.update_faces(box.face_normals[:, 2] < 0.5)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (4, 4), (192, 47, 70)),
        metallicFactor=0.4,
        roughnessFactor=0.6,
    )
    box.visual = trimesh.visual.TextureVisuals(uv=box.vertices[:, :2] + 0.5, material=material)
    path = tmp_path / "open.glb"
    box.export(path)
    return AssetRecord(asset_id="open", mesh_path=str(path))


def test_blender_ingest_audit_and_errors(blender, textured_box):
    with IngestOp(**blender) as ingest:
        failed, success = ingest.process_batch(
            [AssetRecord(asset_id="bad", mesh_path="missing.obj"), textured_box]
        )
        assert failed.extra["ingest"]["errors"] and failed.mesh_path == "missing.obj"
        assert success.extra["source_format"] == "glb"
        assert success.extra["ingest"]["textures_packed"] == 1
        assert Path(success.mesh_path).is_file()
    with AuditV1Op(**blender) as audit:
        bad = audit.process(failed)
        assert not bad.audit.loadable and bad.extra["audit_v1"]["severity_score"] == 1.0
        measured = audit.process(success).extra["audit_v1"]
        assert measured["bounds_canonical"] and measured["texture_present"]
        assert measured["uv_present"] and not measured["is_watertight"]
        assert measured["open_boundary_edges"] == 4 and measured["non_manifold_edges"] == 0
        assert measured["face_count"] == 10 and 0 < measured["severity_score"] <= 1


def test_blender_round_trip_and_visual_fallback(blender, textured_box):
    with WatertightBakeOp(
        **blender,
        target_faces=2000,
        voxel_size=0.04,
        bake_resolution=128,
        bake_samples=1,
        comparison_resolution=64,
        comparison_samples=1,
        min_psnr=121,
    ) as bake:
        asset = bake.process(textured_box)
    result = asset.extra["watertight_bake"]
    assert result["post_watertight"] and result["post_audit_v1"]["non_manifold_edges"] == 0
    assert len(result["comparison_views"]["rebaked"]) == 4 and result["psnr_vs_pre"] is not None
    assert result["status"] == "needs_review" and asset.mesh_path == textured_box.mesh_path
    assert set(result["baked_maps"]) == {"albedo", "roughness", "metallic", "normal"}
    assert all(Path(p).is_file() for p in result["baked_maps"].values())
    assert np.asarray(Image.open(result["baked_maps"]["metallic"])).max() > 0
    assert Path(result["output_glb"]).stat().st_size > 0


def test_blender_seven_passes_persistent(blender, textured_box):
    with GBufferRenderOp(**blender, num_views=2, resolution=[72, 64], samples=2) as op:
        one, two = op.process_batch([textured_box, textured_box])
        assert len(op._workers) == 1 and one.render.output_dir != two.render.output_dir
    paths = two.extra["gbuffer_bundle"]
    assert all(len(paths[k]) == 2 for k in CHANNELS)
    assert len(json.loads(Path(paths["camera_meta"]).read_text())["views"]) == 2
    mask = np.asarray(Image.open(paths["mask"][0])) > 0
    assert mask.shape == (64, 72) and mask.any()
    assert ((np.load(paths["depth"][0]) > 0) == mask).all()
    assert np.load(paths["normal"][0]).shape == (64, 72, 3)
    for name in ("albedo", "roughness", "metallic"):
        data = np.asarray(Image.open(paths[name][0]))
        assert data[mask].any() and not data[~mask].any()
