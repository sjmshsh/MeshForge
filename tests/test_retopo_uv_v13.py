"""Numerical and dispatch regressions plus optional headless Blender smoke tests."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshforge.contracts import AssetRecord, AuditReport
from meshforge.geometry import IngestOp, retopo_v13
from meshforge.geometry.auto_ingest import auto_ingest, auto_ingest_directory
from meshforge.geometry.retopo_v13 import (
    _gate,
    audit_asset,
    mesh_deviation,
    retopologize_asset,
    self_intersection_pass,
    uv_metrics,
    wireframe_metrics,
)
from meshforge.ops.audit import MeshAuditOp


@pytest.fixture
def conversions(monkeypatch):
    calls = []

    def convert(self, record):
        source = Path(record.mesh_path)
        calls.append(source)
        target = Path(self.config["output_dir"]) / "canonical.glb"
        if source.name == "bad.obj":
            return {"errors": ["missing material"], "output_glb": None, "input_format": "obj"}
        target.write_bytes(b"glTF" + source.read_bytes())
        return {"output_glb": str(target), "errors": [], "input_format": source.suffix[1:]}

    monkeypatch.setattr(IngestOp, "_job", convert)
    return calls


def test_dispatch_mixed_input_cache_and_isolated_failure(tmp_path, conversions):
    cache = tmp_path / "cache"
    formats = ["glb", "gltf", "obj", "fbx", "ply", "stl", "usd", "usda", "usdc", "usdz"]
    for ext in formats:
        (tmp_path / f"shared.{ext.upper()}").write_text(ext)
    (tmp_path / "bad.obj").touch()
    (tmp_path / "shared.mtl").touch()
    records, counts = auto_ingest_directory(tmp_path, cache)
    assert (counts["total"], counts["ready"], counts["failed"]) == (11, 10, 1)
    assert counts["converted"] == 8 and counts["passthrough"] == 2
    assert counts["format_counts"] == {**dict.fromkeys(formats, 1), "obj": 2}
    assert counts["errors"][0]["original_path"].endswith("bad.obj")
    assert len({r.asset_id for r in records}) == len({r.mesh_path for r in records}) == 10
    assert all(Path(r.mesh_path).suffix.lower() in {".glb", ".gltf"} for r in records)
    assert all(r.extra["source_mesh"].endswith(r.asset_id) for r in records)
    assert sum(r.source_format == "usd" for r in records) == 4
    _, replay = auto_ingest_directory(tmp_path, cache)
    assert replay["cached"] == 8 and replay["total"] == 11
    assert len(conversions) == 10  # failed conversions never cached


def test_obj_provenance_content_cache_and_sidecars(tmp_path, conversions):
    cache = tmp_path / "cache"
    path = tmp_path / "asset.obj"
    path.write_text("mtllib colors.mtl")
    mtl = tmp_path / "colors.mtl"
    mtl.write_text('map_Kd -o 0 0 0 "base color.png"')
    texture = tmp_path / "base color.png"
    texture.write_bytes(b"red")
    record = AssetRecord(
        asset_id="kept",
        mesh_path=str(path),
        file_bytes=3,
        sha256="old",
        audit=AuditReport(loadable=False),
        extra={"key": "value"},
    )
    prepared = auto_ingest(record, cache)
    assert prepared.source_format == "obj" and prepared.asset_id == "kept"
    assert prepared.extra["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert prepared.extra["source_mesh"] == str(path) and prepared.extra["key"] == "value"
    assert prepared.sha256 is prepared.file_bytes is prepared.audit is None
    assert record.audit is not None and record.sha256 == "old"
    assert auto_ingest(prepared, cache) == prepared
    assert auto_ingest(record, cache).extra["ingest"]["cache_hit"]
    Path(prepared.mesh_path).write_bytes(b"truncated")
    assert not auto_ingest(record, cache).extra["ingest"]["cache_hit"]
    texture.write_bytes(b"tan")
    assert auto_ingest(record, cache).mesh_path != prepared.mesh_path
    mtl.write_text("Kd 0 1 0")
    auto_ingest(record, cache)
    auto_ingest(record, cache, up_axis="Z")
    path.write_text("mtllib changed.mtl")
    auto_ingest(record, cache)
    assert len(conversions) == 6
    with pytest.raises(ValueError, match="Unsupported"):
        auto_ingest(mtl, cache)
    with pytest.raises(FileNotFoundError):
        auto_ingest(tmp_path / "absent.stl", cache)


TRIANGLE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
UV = TRIANGLE[:, :2]


def test_uv_area_preserving_anisotropy_and_exact_threshold():
    uv = np.array([UV, UV * [2, 0.5], UV * [5, 0.2]])
    stats = uv_metrics([TRIANGLE] * 3, uv)
    assert stats["uv_jacobian_p50"] == pytest.approx(4)
    assert stats["uv_jacobian_p95"] == pytest.approx(25)
    assert stats["uv_bad_face_ratio"] == pytest.approx(1 / 3)
    assert stats["uv_out_of_bounds_ratio"] == pytest.approx(2 / 9)
    assert uv_metrics([TRIANGLE], [UV[:, ::-1] * 0.03])["uv_jacobian_p95"] == pytest.approx(1)


def test_uv_atlas_clips_unions_and_separates_materials():
    def atlas(second, materials=None):
        return uv_metrics([TRIANGLE] * 2, [UV, second], materials)

    assert atlas(1 - UV)["uv_atlas_utilization"] == pytest.approx(1)
    assert atlas(1 - UV)["uv_overlap_ratio"] == pytest.approx(0)
    assert atlas(UV)["uv_atlas_utilization"] == pytest.approx(0.5)
    assert atlas(UV)["uv_overlap_ratio"] == pytest.approx(1)
    assert atlas(UV * 0.5)["uv_overlap_ratio"] == pytest.approx(0.25)
    assert atlas(UV, [0, 1])["uv_overlap_ratio"] == 0
    assert atlas(UV + 3)["uv_atlas_utilization"] == pytest.approx(0.5)
    clipped = uv_metrics([TRIANGLE], [UV + [-0.5, 0]])
    assert clipped["uv_atlas_utilization"] == pytest.approx(0.125)
    assert clipped["uv_out_of_bounds_ratio"] == pytest.approx(2 / 3)


def test_uv_degeneracies_are_json_safe_and_never_reported_as_ideal():
    stats = uv_metrics([TRIANGLE, TRIANGLE * 0], [UV * 0, UV])
    assert stats["uv_jacobian_p95"] is None and stats["uv_bad_face_ratio"] == 1
    assert stats["uv_collapsed_faces"] == 1
    json.dumps(stats, allow_nan=False)
    with pytest.raises(ValueError):
        uv_metrics([TRIANGLE], [UV * np.nan])
    with pytest.raises(ValueError):
        uv_metrics([TRIANGLE], [UV], materials=[0, 1])


def test_quad_edges_no_triangulation_diagonals_and_seam_welding():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )
    faces = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    metrics = wireframe_metrics(vertices, faces)
    assert metrics["is_watertight"] and metrics["quad_face_ratio"] == 1
    assert metrics["sharp_edge_count"] == metrics["edge_count"] == 12
    assert metrics["edge_length_cv"] == 0 and metrics["estimated_tokens"] == 110
    split = vertices[np.ravel(faces)]
    assert wireframe_metrics(split, np.arange(24).reshape(6, 4)) == metrics
    cube = trimesh.creation.box()
    tris = wireframe_metrics(cube.vertices, cube.faces)
    assert tris["sharp_edge_count"] == 12 and tris["quad_face_ratio"] == 0
    assert tris["edge_length_cv"] > 0
    with pytest.raises(ValueError):
        wireframe_metrics(vertices, [[0, 1, 10]])


def test_exact_bidirectional_distances_and_different_tessellation():
    tri = [[0, 1, 2]]
    offset = mesh_deviation(TRIANGLE, tri, TRIANGLE + [0, 0, 0.5], tri)
    assert offset["hausdorff"] == offset["chamfer"] == 0.5
    assert offset["surface_hausdorff_ratio"] == pytest.approx(0.5 / np.sqrt(2))
    subdivided = np.vstack([TRIANGLE, [0.5, 0, 0]])
    deviation = mesh_deviation(TRIANGLE, tri, subdivided, [[0, 3, 2], [3, 1, 2]])
    assert deviation["hausdorff"] == 0.5 and deviation["chamfer"] == pytest.approx(0.5 / 8)
    assert deviation["surface_hausdorff_ratio"] == deviation["surface_chamfer_ratio"] == 0
    with pytest.raises(ValueError):
        mesh_deviation(TRIANGLE * 0, tri, TRIANGLE, tri)


def test_gate_checks_limits_regression_and_budget():
    assert self_intersection_pass(0.001) and not self_intersection_pass(0.001001)
    assert self_intersection_pass(0, 0) and not self_intersection_pass(1e-8, 0)
    for ratio in (None, np.nan, -1):
        assert not self_intersection_pass(ratio)
    options = {"profile": "native_lowpoly", "target_faces": 800}
    pre = {"is_watertight": True, "self_intersection_ratio": 0}
    post = dict(
        pre, triangle_count=800, degenerate_faces=0, uv_atlas_utilization=0.4, uv_overlap_ratio=0
    )
    assert not _gate(pre, post, {"surface_hausdorff_ratio": 0.05}, options)
    post.update(triangle_count=801, self_intersection_ratio=0.0005)
    assert set(_gate(pre, post, {"surface_hausdorff_ratio": 0.051}, options)) == {
        "face_budget",
        "new_self_intersections",
        "hausdorff_limit",
    }
    post.update(self_intersection_ratio=0.01)
    assert "self_intersection_limit" in _gate(pre, post, {}, options)


def test_worker_failure_and_gate_keep_input_path(tmp_path, monkeypatch):
    original = tmp_path / "in.glb"
    original.write_bytes(b"source")
    for config in ({"target_faces": 0}, {"profile": "old"}, {"max_hausdorff_ratio": np.nan}):
        with pytest.raises(ValueError):
            retopologize_asset(original, tmp_path, **config)
    missing = retopologize_asset(original, tmp_path, blender_path=tmp_path / "missing")
    assert missing["status"] == "rolled_back" and missing["review_reasons"]
    monkeypatch.setattr(
        retopo_v13,
        "_headless",
        lambda *a: {
            "status": "rolled_back",
            "mesh_path": "cache.glb",
            "output_glb": "rejected.glb",
        },
    )
    result = retopologize_asset(original, tmp_path)
    assert result["mesh_path"] == str(original) and result["output_glb"] is None
    assert original.read_bytes() == b"source"


def test_watchdog_reaps_a_timed_out_worker():
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as process:
        with pytest.raises(subprocess.TimeoutExpired):
            retopo_v13._wait_for_blender(process, 0.01, 4096)
        assert process.poll() is not None


@pytest.fixture
def blender():
    executable = (
        os.getenv("BLENDER_EXECUTABLE")
        or shutil.which("blender-headless")
        or shutil.which("blender")
    )
    if not executable:
        pytest.skip("Set BLENDER_EXECUTABLE for the headless test")
    return executable


def test_blender_dispatch_to_gltf_only_audit(tmp_path, blender):
    generate = """
import bpy
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_torus_add(major_segments=32, minor_segments=16)
bpy.context.active_object.data.materials.append(bpy.data.materials.new("Copper"))
for ext, export in [
    ("glb", bpy.ops.export_scene.gltf), ("obj", bpy.ops.wm.obj_export),
    ("fbx", bpy.ops.export_scene.fbx), ("ply", bpy.ops.wm.ply_export),
    ("stl", bpy.ops.wm.stl_export), ("usd", bpy.ops.wm.usd_export),
]:
    assert "FINISHED" in export(filepath=str(Path.cwd() / ("torus." + ext)))
"""
    subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "8",
            "--python-exit-code",
            "1",
            "--python-expr",
            generate,
        ],
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
    assert (tmp_path / "torus.mtl").is_file()
    config = {"blender_path": blender, "blender_threads": 8}
    records, counts = auto_ingest_directory(tmp_path, tmp_path / "cache", **config)
    assert counts["ready"] == 6 and counts["failed"] == 0
    audit = MeshAuditOp(**config)
    for record in records:
        report = audit.process(record).audit
        assert report.loadable and "load_error" not in report.defects
        assert report.face_count == 1024


def test_blender_intersection_and_sliver_audit(tmp_path, blender):
    triangles = np.array(
        [
            TRIANGLE,
            [[0.2, 0.2, -1], [0.2, 0.2, 1], [0.4, 0.4, 0]],
            [[2, 0, 0], [3, 0, 0], [2, 0.01, 0]],
        ]
    )
    path = tmp_path / "crossed.glb"
    trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(9).reshape(-1, 3), process=False).export(
        path
    )
    stats = audit_asset(path, blender_path=blender, max_self_intersection_ratio=0)
    assert not stats["self_intersection_pass"]
    assert stats["self_intersection_ratio"] == pytest.approx(2 / 3)
    assert stats["sliver_face_ratio"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("profile", ["quad_flow", "native_lowpoly"])
def test_blender_retopology_roundtrip(tmp_path, profile, blender):
    path = tmp_path / "ball.ply"
    trimesh.creation.icosphere(subdivisions=3).export(path)
    config = {
        "blender_path": blender,
        "blender_threads": 8,
        "cache_dir": tmp_path / "cache",
        "backend": "CPU",
    }
    stats = audit_asset(path, **config)
    assert stats["self_intersection_pass"] and stats["triangle_count"] == 1280
    result = retopologize_asset(
        path,
        tmp_path,
        profile=profile,
        target_faces=400,
        bake_resolution=128,
        bake_samples=1,
        comparison_resolution=64,
        comparison_samples=1,
        min_psnr=0,
        min_ssim=-1,
        **config,
    )
    assert result["status"] == "passed", result
    assert Path(result["output_glb"]).is_file() and result["roundtrip"]["uv_present"]
    assert len(result["baked_maps"]) == 4
    if profile == "quad_flow":
        assert (
            result["post"]["quad_face_ratio"] > 0.9 and result["roundtrip"]["quad_face_ratio"] == 0
        )
        assert Path(result["output_blend"]).is_file()
    else:
        assert result["roundtrip"]["triangle_count"] <= 400
