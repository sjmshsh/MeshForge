"""CPU regressions. Neural inference is deliberately kept out of the unit suite."""

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshforge.annotate import (
    AestheticOp,
    HierarchicalVLMOp,
    PartSegmentOp,
    TriModalOp,
    alignment_scores,
    cluster_near_duplicates,
    parse_hierarchical_annotation,
    rasterize_faces,
    sample_colored_points,
)
from meshforge.annotate.aesthetic import preference_scores
from meshforge.annotate.part_segment import (
    _consistency,
    _face_votes,
    _grid,
    _partition,
    _z_buffer,
    contact_sheet,
)
from meshforge.contracts import AnnotationRecord, AssetRecord, RenderBundle, RepairResult
from meshforge.ops import get_op_cls


@pytest.fixture
def record(tmp_path):
    scene = trimesh.Scene()
    for x, color in ((-1, [255, 0, 0, 255]), (1, [0, 255, 0, 255])):
        box = trimesh.creation.box()
        box.visual.vertex_colors = color
        scene.add_geometry(box, transform=trimesh.transformations.translation_matrix([x, 0, 0]))
    path = tmp_path / "two.glb"
    scene.export(path)
    return AssetRecord(asset_id="../example", mesh_path=str(path), extra={"retained": True})


def add_views(record, tmp_path, count=6):
    paths = []
    for i in range(count):
        path = tmp_path / f"{i}.png"
        Image.new("RGBA", (64, 64), (60, i, 60, 255)).save(path)
        paths.append(str(path))
    record.render = RenderBundle(output_dir=str(tmp_path), rgb_paths=paths, num_views=count)
    return record


def test_registration():
    for name, cls in [
        ("part_segment", PartSegmentOp),
        ("aesthetic", AestheticOp),
        ("trimodal", TriModalOp),
        ("hierarchical_vlm", HierarchicalVLMOp),
    ]:
        assert get_op_cls(name) is cls


def test_z_buffer_occlusion_and_camera_conventions():
    xyz = np.array([[0, 0, 1], [6, 0, 1], [0, 6, 1]], dtype=float)
    triangles = np.array([xyz * 3, xyz, -xyz])
    mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(9).reshape(-1, 3), process=False)
    camera = {"R": np.eye(3), "T": np.zeros(3), "K": np.eye(3)}
    z = _z_buffer(triangles, 7, 7)
    assert z[1, 1] == 1 and z[5, 5] == -1
    assert (_z_buffer(triangles[2:], 7, 7) == -1).all()
    out = rasterize_faces(mesh, camera, (7, 7))
    assert out[1, 1] == 1 and out[5, 5] == -1
    world = {"world_to_camera": np.eye(4), "K": np.eye(3)}
    np.testing.assert_array_equal(out, rasterize_faces(mesh, world, (7, 7)))


def test_surface_visibility_and_votes():
    face_map = np.array([[0, 0, 1, 1], [0, -1, -1, 2]])
    masks = np.array([[1, 1, 0, 0], [0, 0, 0, 2]])
    np.testing.assert_array_equal(_face_votes(face_map, masks, 4), [1, 0, 2, -1])
    samples = _grid(face_map >= 0, 4).astype(int)
    assert len(samples) and (face_map[samples[:, 1], samples[:, 0]] >= 0).all()
    parts = np.array([[1, 1, 3, 3], [1, 0, 0, 2]])
    assert _consistency(parts, np.array([[4, 4, 0, 0], [4, 0, 0, 1]])) == pytest.approx(1)
    assert 0 < _consistency(parts, masks) < 1


def test_graph_cuts_repeated_mask_boundaries_and_merges_slivers():
    # Coplanar strip. Two side-by-side quads differ only in SAM mask ownership.
    xyz = [[x, y, 0] for x in (0, 1, 2, 2.001) for y in (0, 1)]
    faces = [[i, i + 2, i + 1] for i in (0, 2, 4)] + [[i + 2, i + 3, i + 1] for i in (0, 2, 4)]
    strip = trimesh.Trimesh(xyz, faces, process=False)
    votes = [np.array([1, 2, 3, 1, 2, 3]), np.array([3, 1, 2, 3, 1, 2])]
    labels = _partition(strip, votes, 8, 48)
    assert len(set(labels)) == 2
    assert labels[0] == labels[3] != labels[1] == labels[2] == labels[4] == labels[5]


def test_geometry_artifacts_and_face_order(record, tmp_path):
    op = PartSegmentOp(device="cpu", max_parts=2, output_dir=tmp_path, angle_deg=100)
    assert op.process(record) is record
    data = record.extra["part_segmentation"]
    assert data["method"] == "geometry" and data["multiview_consistency"] is None
    assert data["num_parts"] == 2
    assert data["part_face_ratios"] == [0.5, 0.5]
    assert Path(data["face_part_ids_path"]).is_relative_to(tmp_path / "layer4")
    ids = np.load(data["face_part_ids_path"], allow_pickle=False)
    assert ids.dtype == np.int32 and ids.shape == (24,)
    assert ids[0] == ids[11] != ids[12] == ids[-1]
    bounds = np.asarray(data["part_bboxes"])
    np.testing.assert_allclose(sorted(bounds.mean(axis=1)[:, 0]), [-1, 1])
    assert Image.open(data["part_preview_png"]).size == (256, 256)
    colored = trimesh.load(data["part_colored_glb"], force="mesh", process=False)
    assert len(np.unique(colored.visual.vertex_colors, axis=0)) == 2
    op.process(record)
    np.testing.assert_array_equal(ids, np.load(data["face_part_ids_path"]))
    assert json.loads(record.model_dump_json())["extra"]["retained"]


def test_gpu_never_falls_back(record):
    with pytest.raises(ValueError, match="CPU only"):
        PartSegmentOp(device="cuda", method="geometry").process(record)
    with pytest.raises(ValueError, match="calibrated RGB"):
        PartSegmentOp(device="cuda").process(record)
    with pytest.raises(ValueError):
        PartSegmentOp(max_parts=15)


def test_calibrated_processing_uses_repaired_mesh_and_validates_order(
    record, tmp_path, monkeypatch
):
    add_views(record, tmp_path, 2)
    record.repair = RepairResult(tier_applied="l1_fixed", repaired_mesh_path=record.mesh_path)
    record.mesh_path = "unused.glb"
    cal = tmp_path / "cameras.json"
    views = [
        {
            "R": np.eye(3).tolist(),
            "T": [0, 0, 4],
            "K": [[60, 0, 32], [0, 60, 32], [0, 0, 1]],
            "rgb": f"{i}.png",
        }
        for i in range(2)
    ]
    cal.write_text(json.dumps({"views": views}))
    record.render.cameras_json_path = str(cal)
    op = PartSegmentOp(method="sam2", device="cpu", angle_deg=100, max_parts=2, save_views=True)

    def split(images, maps):
        assert len(images) == len(maps) == 2
        return [np.where(m >= 12, 2, (m >= 0).astype(int)) for m in maps]

    monkeypatch.setattr(op, "_segment", split)
    data = op.process(record).extra["part_segmentation"]
    assert data["multiview_consistency"] == pytest.approx(1)
    assert Path(data["part_preview_png"]).with_name("view_01.npz").exists()
    record.render.rgb_paths.reverse()
    with pytest.raises(ValueError, match="order"):
        op.process(record)


def test_xyz_rgb_sampling_and_transforms(record):
    points = sample_colored_points(record.mesh_path)
    assert points.shape == (10000, 6) and points.dtype == np.float32
    np.testing.assert_array_equal(points, sample_colored_points(record.mesh_path))
    assert np.linalg.norm(points[:, :3], axis=1).max() == pytest.approx(1)
    np.testing.assert_allclose(points[:, :3].mean(axis=0), 0, atol=1e-6)
    assert np.allclose(points[:, 3:5].sum(axis=1), 1)
    assert np.all(points[points[:, 0] < 0, 3] > 0.99)
    assert np.all(points[points[:, 0] > 0, 4] > 0.99)


def test_uv_texture_sampling(tmp_path):
    box = trimesh.creation.box()
    box.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(box.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (8, 8), "blue")
        ),
    )
    box.export(tmp_path / "uv.glb")
    assert np.allclose(sample_colored_points(tmp_path / "uv.glb", 64)[:, 3:], [0, 0, 1])


def test_real_cosines_and_harmonic():
    scores = alignment_scores([2, 0], [3, 4], [0, 1])
    assert scores["score_3d_text"] == 0 and scores["trimodal_harmonic"] == 0
    assert scores["score_image_text"] == pytest.approx(0.8)
    assert scores["score_3d_image"] == pytest.approx(0.6)
    assert alignment_scores([1, 0], [1, 0], [1, 0])["trimodal_harmonic"] == 1
    with pytest.raises(ValueError):
        alignment_scores([0, 0], [1, 0], [1, 0])


def test_tri_modal_writes_separate_embeddings(record, tmp_path, monkeypatch):
    add_views(record, tmp_path)
    record.annotation = AnnotationRecord(short_caption="two blocks")
    op = TriModalOp(device="cpu")
    monkeypatch.setattr(op, "embeddings", lambda *args: np.array([[1.0, 0], [0.8, 0.6], [1.0, 0]]))
    monkeypatch.setattr(op.aux, "_dino_features", lambda views: np.tile([1.0, 0, 0], (6, 1)))
    monkeypatch.setattr(op.aux, "_clip_scores", lambda *args: np.array([0.5]))
    scores = op.process(record).extra["trimodal_scores"]
    assert scores["multiview_dino_consistency"] == pytest.approx(1)
    assert scores["score_image_text_siglip"] == 0.5
    assert scores["score_image_text"] == pytest.approx(0.8)
    for key in ("img", "text", "dino", "3d"):
        assert np.linalg.norm(np.load(scores[f"embedding_{key}_path"])) == pytest.approx(1)


@pytest.mark.parametrize("block_size", [1, 2, 5, 64])
def test_duplicates_transitive_multimodal_and_dense(block_size):
    theta = np.deg2rad([0, 14, 28, 0])
    dino = np.stack([np.cos(theta), np.sin(theta)], axis=1) * 5
    shape = dino.copy()
    shape[-1] *= -1
    roots = cluster_near_duplicates(dino, shape, threshold=0.95, block_size=block_size)
    np.testing.assert_array_equal(roots, [0, 0, 0, 3])
    dense = np.ones((32, 2))
    assert not cluster_near_duplicates(dense, dense, block_size=block_size).any()
    with pytest.raises(ValueError):
        cluster_near_duplicates(dino, shape[:-1])


def test_pickscore_normalization_and_flags(record, tmp_path, monkeypatch):
    logits = np.array([[1, 1], [1000, 0], [-1000, 0]])
    np.testing.assert_allclose(preference_scores(logits), [0.5, 1, 0])
    with pytest.raises(ValueError):
        preference_scores(np.array([[1.0, np.nan]]))
    add_views(record, tmp_path)
    op = AestheticOp(device="cpu")
    monkeypatch.setattr(op, "score_views", lambda images: np.arange(len(images)) / 5)
    data = op.process(record).extra["aesthetic_score"]
    assert data["min_score"] == 0
    assert data["mean_score"] == data["normalized_0_1"] == 0.5
    assert data["flagged_views"] == [0, 1]


def response():
    return {
        "global_short_caption": "Stool",
        "global_detailed_caption": "A blue wooden stool.",
        "category": "seating",
        "material_tags": ["Painted Wood", "painted_wood"],
        "front_view_index": 2,
        "is_multiview_consistent": True,
        "parts": [
            {"part_id": "#2", "name": "leg", "material": "wood", "finish": "matte"},
            {"part_id": 1, "label": "seat", "material": "wood", "finish": "glossy"},
        ],
    }


BOXES = [[[0, 0, 0], [1, 1, 1]], [[1, 1, 1], [2, 2, 2]]]


def test_schema_repair_and_trusted_boxes():
    raw = "\x60\x60\x60json\n" + json.dumps(response())[:-1] + ",}\n\x60\x60\x60"
    data = parse_hierarchical_annotation(raw, BOXES, 6)
    assert data["material_tags"] == ["painted_wood"]
    assert [p["label"] for p in data["parts"]] == ["seat", "leg"]
    assert data["parts"][1]["bbox_3d"] == BOXES[1]


@pytest.mark.parametrize("error", ["missing", "duplicate", "bbox", "view", "bool", "unexpected"])
def test_schema_rejects_invalid_results(error):
    raw = response()
    if error == "missing":
        raw["parts"].pop()
    if error == "duplicate":
        raw["parts"][0]["part_id"] = 1
    if error == "bbox":
        raw["parts"][1]["bbox_3d"] = BOXES[1]
    if error == "view":
        raw["front_view_index"] = 6
    if error == "bool":
        raw["is_multiview_consistent"] = "yes"
    if error == "unexpected":
        raw["note"] = "x"
    with pytest.raises(ValueError):
        parse_hierarchical_annotation(json.dumps(raw), BOXES, 6)


def test_hierarchical_batch_retries_only_bad_rows(record, tmp_path):
    add_views(record, tmp_path)
    path = tmp_path / "overlay.png"
    contact_sheet([Image.new("RGB", (64, 64)) for _ in range(6)]).save(path)
    record.extra["part_segmentation"] = {
        "num_parts": 2,
        "part_bboxes": BOXES,
        "part_preview_png": str(path),
    }
    op = HierarchicalVLMOp(devices=["cpu", "cpu"], batch_size=2)

    class Fake:
        def __init__(self):
            self.calls = []

        def generate(self, sheets, prompts, max_tokens):
            self.calls.append(len(prompts))
            assert all(len(pair) == 2 for pair in sheets)
            answers = [json.dumps(response())] * len(prompts)
            if len(self.calls) == 1:
                answers[0] = "invalid"
            return answers

    op._replicas = [Fake(), Fake()]
    rows = [record.model_copy(deep=True) for _ in range(3)]
    assert op.process_batch(rows) == rows
    assert [replica.calls for replica in op._replicas] == [[2, 1], [1, 1]]
    assert all(r.extra["hierarchical_annotation"]["front_view_index"] == 2 for r in rows)


def test_hidden_path_does_not_erase_sam_boundary():
    sphere = trimesh.creation.icosphere(subdivisions=1)
    votes = np.full(len(sphere.faces), -1, dtype=np.int32)
    votes[0], votes[-1] = 1, 2
    parts = _partition(sphere, [votes], 4, 160)
    assert parts[0] != parts[-1]
    assert set(parts) == {1, 2}
    with pytest.raises(ValueError, match="distinct SAM2"):
        _partition(sphere, [np.ones_like(votes)], 4, 160)


def test_projected_rgb_crops_use_corresponding_views(record, tmp_path):
    from meshforge.annotate.hierarchical_vlm import _sheets

    add_views(record, tmp_path, 2)
    overlay = tmp_path / "overlay.png"
    contact_sheet([Image.new("RGB", (64, 64))] * 2).save(overlay)
    maps = np.zeros((2, 64, 64), dtype=np.uint8)
    maps[0, 20:40, 20:40] = 1
    maps[1, 20:40, 20:40] = 2
    projected = tmp_path / "part_views.npz"
    np.savez_compressed(projected, parts=maps)
    record.extra["part_segmentation"] = {
        "part_preview_png": str(overlay),
        "part_views_path": str(projected),
        "num_parts": 2,
    }
    rgb, second = _sheets(record, 256)
    assert rgb.size == (128, 64)
    assert second.height > rgb.height
    assert second.getpixel((32, 100)) == (60, 0, 60)
    assert second.getpixel((96, 100)) == (60, 1, 60)
    np.savez_compressed(projected, parts=maps[:1])
    with pytest.raises(ValueError, match="incompatible"):
        _sheets(record, 256)


def test_disconnected_fragment_absorbed(record, tmp_path):
    scene = trimesh.Scene()
    for x, scale in ((-2, 1), (2, 1), (2.6, 0.01)):
        shape = trimesh.creation.icosphere(subdivisions=1, radius=scale)
        shape.apply_translation((x, 0, 0))
        scene.add_geometry(shape)
    path = tmp_path / "detached.glb"
    scene.export(path)
    record.mesh_path = str(path)
    record = PartSegmentOp(device="cpu", angle_deg=100).process(record)
    labels = np.load(record.extra["part_segmentation"]["face_part_ids_path"])
    assert len(np.unique(labels)) == 2
    instances = trimesh.load(path, force="scene", process=False).dump()
    x = np.concatenate([m.triangles_center[:, 0] for m in instances])
    assert len(set(labels[x < 0])) == len(set(labels[x > 0])) == 1
    assert labels[x < 0][0] != labels[x > 0][0]


@pytest.mark.parametrize("label", ["#1", "Part 2", "Segment #2", "region", "1"])
def test_rejects_ids_masquerading_as_component_names(label):
    raw = response()
    raw["parts"][0]["name"] = label
    with pytest.raises(ValueError, match="physical components"):
        parse_hierarchical_annotation(json.dumps(raw), BOXES, 6)
