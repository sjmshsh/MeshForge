"""Synthetic glTF regression meshes and integration tests for Blender operators."""

from __future__ import annotations

import io
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meshforge.contracts import AssetRecord, SalvageTier
from meshforge.ops.audit import MeshAuditOp
from meshforge.ops.base import get_op_cls
from meshforge.ops.render_pool import BlenderRenderFusedOp
from meshforge.ops.repair import MeshRepairL1Op

BOX_VERTICES = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float32,
)
BOX_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ],
    dtype=np.uint32,
)


def _write_asset(
    path: Path,
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    textured: bool = True,
    uv: bool = True,
    material: bool = True,
    normals: np.ndarray | None = None,
) -> Path:
    """Write a self-contained glTF test asset in Blender world coordinates."""
    data = bytearray()
    views, accessors = [], []

    def append(raw: bytes) -> int:
        data.extend(b"\x00" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        return len(views) - 1

    def accessor(values: np.ndarray, kind: str, component: int) -> int:
        accessors.append(
            {
                "bufferView": append(values.tobytes()),
                "componentType": component,
                "count": len(values),
                "type": kind,
                "min": np.min(values, axis=0).reshape(-1).tolist(),
                "max": np.max(values, axis=0).reshape(-1).tolist(),
            }
        )
        return len(accessors) - 1

    # glTF is Y-up. The Blender importer converts [x,y,z] to [x,-z,y].
    points = vertices[:, [0, 2, 1]].copy().astype("<f4")
    points[:, 2] *= -1
    attributes = {"POSITION": accessor(points, "VEC3", 5126)}
    if normals is not None:
        directions = normals[:, [0, 2, 1]].copy().astype("<f4")
        directions[:, 2] *= -1
        attributes["NORMAL"] = accessor(directions, "VEC3", 5126)
    if uv:
        uv_points = (np.arange(len(points) * 2).reshape(-1, 2) % 17).astype("<f4") / 16
        attributes["TEXCOORD_0"] = accessor(uv_points, "VEC2", 5126)
    primitive = {
        "attributes": attributes,
        "indices": accessor(indices.reshape(-1).astype("<u4"), "SCALAR", 5125),
    }
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if material:
        primitive["material"] = 0
        gltf["materials"] = [
            {
                "name": "Checker",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.65, 0.4, 0.17, 1],
                    "metallicFactor": 0,
                    "roughnessFactor": 0.6,
                },
            }
        ]
    if textured:
        assert material
        checker = np.indices((16, 16)).sum(axis=0) % 2
        image = np.where(checker[:, :, None], [218, 92, 30], [26, 105, 230]).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        gltf["images"] = [
            {"bufferView": append(buffer.getvalue()), "mimeType": "image/png", "name": "Checker"}
        ]
        gltf["textures"] = [{"source": 0}]
        gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    data.extend(b"\x00" * (-len(data) % 4))
    gltf["buffers"] = [{"byteLength": len(data)}]
    document = json.dumps(gltf).encode()
    document += b" " * (-len(document) % 4)
    size = 12 + 8 + len(document) + 8 + len(data)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, size, len(document), b"JSON")
        + document
        + struct.pack("<I4s", len(data), b"BIN\x00")
        + data
    )
    return path


def _glb_image_and_uv(path: Path) -> tuple[bytes, set]:
    with path.open("rb") as stream:
        stream.read(12)
        size, _ = struct.unpack("<II", stream.read(8))
        gltf = json.loads(stream.read(size))
        stream.read(8)
        data = stream.read()

    def view_bytes(index: int) -> bytes:
        view = gltf["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return data[start : start + view["byteLength"]]

    image = view_bytes(gltf["images"][0]["bufferView"])
    uv_range = set()
    for primitive in gltf["meshes"][0]["primitives"]:
        uv = gltf["accessors"][primitive["attributes"]["TEXCOORD_0"]]
        values = np.frombuffer(view_bytes(uv["bufferView"]), dtype="<f4").reshape(-1, 2)
        uv_range.update(map(tuple, values))
    return image, uv_range


def dirty_box(path: Path, *, uv: bool = True, textured: bool = True) -> Path:
    vertices = np.r_[BOX_VERTICES, [[0, 0, 6], [0.015, 0, 6], [0, 0.015, 6]]]
    vertices = vertices * 54 + [100, -220, 245]
    faces = np.r_[BOX_FACES[:, ::-1], [[8, 9, 10]]]
    return _write_asset(path, vertices, faces, uv=uv, textured=textured)


@pytest.fixture
def blender(tmp_path: Path) -> dict:
    executable = os.environ.get("BLENDER_EXECUTABLE") or shutil.which("blender")
    if not executable:
        pytest.skip("Set BLENDER_EXECUTABLE to run the Blender integration tests")
    return {"blender_path": executable, "backend": "CPU", "output_dir": str(tmp_path)}


def test_registry() -> None:
    assert get_op_cls("mesh_audit") is MeshAuditOp
    assert get_op_cls("mesh_repair_l1") is MeshRepairL1Op
    assert get_op_cls("blender_render_fused") is BlenderRenderFusedOp


def test_audit_and_texture_preserving_repair(blender: dict, tmp_path: Path) -> None:
    path = dirty_box(tmp_path / "dirty.glb")
    record = AssetRecord(asset_id="dirty", mesh_path=str(path))
    audited = MeshAuditOp(**blender).process(record)
    pre = audited.audit
    assert pre and pre.loadable and pre.has_uv and pre.has_textures
    assert pre.recommended_tier == SalvageTier.L1_FIXED
    assert pre.component_count == 2 and 0 < pre.tiny_island_ratio < 0.01
    assert pre.flipped_normal_ratio == pytest.approx(12 / 13)
    assert pre.ground_offset_z > 100
    fixed = MeshRepairL1Op(**blender).process(audited).repair
    assert fixed and fixed.pre_audit and fixed.post_audit
    assert fixed.tier_applied == SalvageTier.L1_FIXED
    assert fixed.salvage_success and fixed.textures_preserved and fixed.repaired_mesh_path
    assert fixed.post_audit.recommended_tier == SalvageTier.PASS_CLEAN
    assert fixed.post_audit.is_watertight and fixed.post_audit.component_count == 1
    assert fixed.post_audit.flipped_normal_ratio == 0
    assert fixed.post_audit.ground_offset_z == pytest.approx(0, abs=1e-6)
    assert {"remove_tiny_islands", "recalculate_normals", "center_scale_and_ground"} <= set(
        fixed.actions
    )
    original_image, original_uv = _glb_image_and_uv(path)
    exported_image, exported_uv = _glb_image_and_uv(Path(fixed.repaired_mesh_path))
    assert original_image == exported_image
    expected_uv = (np.arange(16).reshape(8, 2) % 17).astype(np.float32) / 16
    assert exported_uv == set(map(tuple, expected_uv)) <= original_uv


def test_routing_missing_uv_nonmanifold_orientation_and_corrupt(
    blender: dict, tmp_path: Path
) -> None:
    op = MeshAuditOp(**blender)
    no_uv = dirty_box(tmp_path / "no_uv.glb", uv=False, textured=False)
    fresh = AssetRecord(asset_id="no_uv", mesh_path=str(no_uv))
    audit = op.process(fresh).audit
    assert audit and audit.recommended_tier == SalvageTier.L1_FIXED and not audit.has_uv
    repaired = MeshRepairL1Op(**blender).process(fresh).repair
    assert repaired and repaired.post_audit and repaired.post_audit.has_uv
    assert "smart_uv_project" in repaired.actions
    vertices = np.r_[BOX_VERTICES, [[0, -2.0, -1]]]
    faces = np.r_[BOX_FACES, [[0, 1, 8]]]
    bad = _write_asset(tmp_path / "nonmanifold.glb", vertices, faces)
    bad_record = AssetRecord(asset_id="bad", mesh_path=str(bad), extra={"expected_up_axis": "X"})
    report = op.process(bad_record).audit
    assert report and report.non_manifold_edge_ratio > 0.02
    assert report.recommended_tier == SalvageTier.L2_AGENT_QUEUE
    assert "wrong_orientation" in report.defects and "non_manifold_edges" in report.defects
    stretched = _write_asset(tmp_path / "stretched.glb", BOX_VERTICES * [100, 1, 1], BOX_FACES)
    report = op.process(AssetRecord(asset_id="stretched", mesh_path=str(stretched))).audit
    assert report and report.aspect_ratio_max == pytest.approx(100)
    assert "extreme_aspect_ratio" in report.defects
    missing = AssetRecord(asset_id="missing", mesh_path=str(tmp_path / "unreadable.glb"))
    report = op.process(missing).audit
    assert report and not report.loadable and report.recommended_tier == SalvageTier.DISCARDED


def test_weld_cracked_box_preserves_uv_seam(blender: dict, tmp_path: Path) -> None:
    points = (BOX_VERTICES + [0, 0, 1]) / np.sqrt(3)
    points = np.r_[points, [points[0] + [1e-7, 0, 0]]]
    faces = BOX_FACES.copy()
    faces[0, 0] = 8
    path = _write_asset(tmp_path / "crack.glb", points, faces)
    record = AssetRecord(asset_id="crack", mesh_path=str(path))
    opt = MeshRepairL1Op(**blender)
    repair = opt.process(record).repair
    assert repair and repair.pre_audit and repair.post_audit
    assert repair.pre_audit.recommended_tier == SalvageTier.L1_FIXED
    assert repair.tier_applied == SalvageTier.L1_FIXED
    assert "weld_coincident_vertices" in repair.actions
    assert not repair.pre_audit.is_watertight and repair.post_audit.is_watertight
    assert repair.textures_preserved and repair.repaired_mesh_path
    assert _glb_image_and_uv(path) == _glb_image_and_uv(Path(repair.repaired_mesh_path))
    exported = AssetRecord(asset_id="clean", mesh_path=repair.repaired_mesh_path)
    report = MeshAuditOp(**blender).process(exported).audit
    assert report and report.recommended_tier == SalvageTier.PASS_CLEAN


def test_inverted_custom_normals_and_self_intersections(blender: dict, tmp_path: Path) -> None:
    path = _write_asset(
        tmp_path / "inverted_custom_normals.glb",
        BOX_VERTICES,
        BOX_FACES,
        normals=-BOX_VERTICES / np.sqrt(3),
    )
    record = AssetRecord(asset_id="custom_normals", mesh_path=str(path))
    repaired = MeshRepairL1Op(**blender).process(record).repair
    assert repaired and repaired.pre_audit and repaired.post_audit
    assert repaired.pre_audit.flipped_normal_ratio == 1
    assert repaired.post_audit.flipped_normal_ratio == 0
    assert repaired.textures_preserved
    crossing = _write_asset(
        tmp_path / "crossing.glb",
        np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, -0.4, -1], [0, -0.4, 1], [0, 0.5, 0]]),
        np.array([[0, 1, 2], [3, 4, 5]]),
    )
    audit = (
        MeshAuditOp(**blender, min_faces=2)
        .process(AssetRecord(asset_id="crossing", mesh_path=str(crossing)))
        .audit
    )
    assert audit and audit.self_intersection_ratio == 1
    assert audit.recommended_tier == SalvageTier.L2_AGENT_QUEUE


def test_optional_voxel_remesh_and_texture_guard(blender: dict, tmp_path: Path) -> None:
    vertices = np.r_[BOX_VERTICES, [[0, -2, -1]]]
    faces = np.r_[BOX_FACES, [[0, 1, 8]]]
    op = MeshRepairL1Op(**blender, watertight_remesh=True, voxel_size=0.15)
    bare = _write_asset(tmp_path / "bare.glb", vertices, faces, textured=False, uv=False)
    repair = op.process(AssetRecord(asset_id="bare", mesh_path=str(bare))).repair
    assert repair and repair.pre_audit and repair.post_audit
    assert "voxel_remesh" in repair.actions and not repair.pre_audit.is_watertight
    assert repair.post_audit.is_watertight and repair.post_audit.has_uv
    textured = _write_asset(tmp_path / "painted.glb", vertices, faces)
    repair = op.process(AssetRecord(asset_id="painted", mesh_path=str(textured))).repair
    assert repair and repair.textures_preserved and repair.post_audit
    assert "skip_voxel_remesh_to_preserve_uvs" in repair.actions
    assert repair.tier_applied == SalvageTier.L2_AGENT_QUEUE


def test_fused_pool_produces_aligned_metric_views(blender: dict, tmp_path: Path) -> None:
    raw = dirty_box(tmp_path / "fused.glb")
    records = [AssetRecord(asset_id=str(index), mesh_path=str(raw)) for index in range(3)]
    with BlenderRenderFusedOp(**blender, workers_per_gpu=2, resolution=[64, 48], samples=2) as op:
        results = op.process_batch(records)
        workers = set(op._workers.values())
        assert len(workers) == 2
        assert op.process(records[0]).render
        assert set(op._workers.values()) == workers
    assert all(worker.process.poll() is not None for worker in workers)
    assert len({result.render.output_dir for result in results if result.render}) == len(records)
    for result in results:
        render = result.render
        assert render and render.fused_in_process and render.backend == "CPU"
        assert result.repair and result.repair.textures_preserved and result.repair.salvage_success
        assert result.repair.pre_audit and result.repair.pre_audit.component_count == 2
        assert result.audit and result.audit.component_count == 1
        assert render.num_views == 6 and render.resolution == [64, 48]
        assert all(
            len(paths) == 6
            for paths in (
                render.rgb_paths,
                render.depth_paths,
                render.normal_paths,
                render.mask_paths,
            )
        )
        cameras = json.loads(Path(render.cameras_json_path).read_text())
        for index, camera in enumerate(cameras["views"]):
            depth = np.load(render.depth_paths[index])
            normals = np.load(render.normal_paths[index])
            mask = np.asarray(Image.open(render.mask_paths[index])) > 0
            rgb = np.asarray(Image.open(render.rgb_paths[index]))
            assert depth.shape == mask.shape == rgb.shape[:2] == (48, 64)
            assert normals.shape == (48, 64, 3) and depth.dtype == normals.dtype == np.float32
            assert 20 < mask.sum() < 48 * 64
            assert np.array_equal(mask, depth > 0)
            assert np.all(rgb[mask, 3] > 0)
            assert np.allclose(np.linalg.norm(normals[mask], axis=1), 1, atol=2e-4)
            assert np.all(normals[~mask] == 0)
            # Unproject pixel centers. Valid samples lie on the ground-normalized box.
            row, col = np.nonzero(mask)
            pixels = np.stack((col + 0.5, row + 0.5, np.ones(len(col))))
            camera_xyz = np.linalg.solve(camera["K"], pixels) * depth[mask]
            world = np.asarray(camera["R"]).T @ (camera_xyz - np.asarray(camera["T"])[:, None])
            center = np.array([[0], [0], [1 / np.sqrt(3)]])
            boundary = np.max(np.abs(world - center), axis=0)
            assert np.quantile(np.abs(boundary - 1 / np.sqrt(3)), 0.9) < 0.035
            assert np.allclose(
                np.asarray(camera["world_to_camera"]) @ camera["camera_to_world"], np.eye(4)
            )
        assert Image.open(render.contact_sheet_path).size == (192, 96)


def test_hdr_environment_can_render_an_already_repaired_asset(
    blender: dict, tmp_path: Path
) -> None:
    raw = dirty_box(tmp_path / "existing.glb")
    hdr = tmp_path / "environment.hdr"
    hdr.write_bytes(
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n" + bytes((157, 128, 96, 129)) * 16
    )
    record = AssetRecord(asset_id="existing", mesh_path=str(raw))
    repaired = MeshRepairL1Op(**blender).process(record)
    assert repaired.repair and repaired.repair.repaired_mesh_path
    with BlenderRenderFusedOp(
        **blender, hdri_path=hdr, num_views=1, resolution=[32, 32], samples=1
    ) as op:
        result = op.process(repaired)
    assert result.audit == repaired.audit and result.repair == repaired.repair
    assert result.render and not result.render.fused_in_process
    metadata = json.loads(Path(result.render.cameras_json_path).read_text())
    assert metadata["lighting"] == "hdri"
