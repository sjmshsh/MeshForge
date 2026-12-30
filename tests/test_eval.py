import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from meshforge.contracts import (
    AlignmentMetrics,
    AnnotationRecord,
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
    RenderBundle,
    RepairResult,
    SalvageTier,
)
from meshforge.eval import GROUPS, Example
from meshforge.eval.geometry_ablation import (
    GeometryAblation,
    GeometryMetrics,
    _camera_rotations,
    _read_view,
)
from meshforge.eval.retrieval_ablation import retrieval_metrics
from meshforge.eval.run_ablation import (
    _load_originals,
    parser,
    prepare_cohorts,
    run_ablation,
    split_records,
)
from meshforge.recipe import write_manifest


class SmokeGeometry(nn.Module):
    channels = (8, 8)

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)

    def forward(self, image):
        feature = self.conv(image)
        return F.avg_pool2d(feature, 4), F.avg_pool2d(feature, 8)


class SmokeRetrieval:
    def __init__(self, device):
        self.device = device

    def encode_images(self, images):
        pixels = np.stack([np.asarray(image, dtype=np.float32) / 255 for image in images])
        tensor = torch.from_numpy(pixels).to(self.device)
        return F.adaptive_avg_pool2d(tensor.permute(0, 3, 1, 2), (2, 2)).flatten(1)

    def encode_texts(self, texts):
        tokens = [[ord(char) % 16 for char in text] for text in texts]
        return torch.tensor(
            [[token.count(index) for index in range(16)] for token in tokens],
            dtype=torch.float32,
            device=self.device,
        )


def _bundle(root: Path, name: str, index: int, dirty: bool = False) -> RenderBundle:
    directory = root / name
    directory.mkdir(parents=True)
    bundle = RenderBundle(output_dir=str(directory), resolution=[32, 32], num_views=3)
    row, col = np.indices((32, 32))
    for view in range(bundle.num_views):
        mask = (row - 16) ** 2 + (col - 16) ** 2 < (8 + index % 5) ** 2
        if dirty:
            mask |= row > 24
        rgb = np.stack(
            (
                (col * (index + 2)) % 255,
                (row * (view + 1)) % 255,
                np.full_like(row, (index + 1) * 17 % 255),
                255 * mask,
            ),
            axis=-1,
        )
        rgb_path, mask_path = directory / f"{view}.png", directory / f"{view}-mask.png"
        Image.fromarray(rgb.astype(np.uint8)).save(rgb_path)
        Image.fromarray((255 * mask).astype(np.uint8)).save(mask_path)
        depth = (1 + 0.04 * index + col * 0.01 + view * 0.05) * mask * (3 if dirty else 1)
        normal = np.stack((np.zeros_like(row), np.zeros_like(row), -mask.astype(np.float32)), -1)
        if dirty:
            normal[::3] *= -1
        depth_path, normal_path = directory / f"{view}-depth.npy", directory / f"{view}-normal.npy"
        np.save(depth_path, depth.astype(np.float32))
        np.save(normal_path, normal)
        bundle.rgb_paths.append(str(rgb_path))
        bundle.depth_paths.append(str(depth_path))
        bundle.normal_paths.append(str(normal_path))
        bundle.mask_paths.append(str(mask_path))
    return bundle


def make_records(root: Path) -> Path:
    clean = AuditReport(face_count=200)
    records = []
    sources = (
        [AssetSource.REAL_RAW] * 10
        + [AssetSource.REAL_SALVAGED] * 2
        + [
            AssetSource.REAL_RAW,
            AssetSource.GAP_SYNTH,
            AssetSource.GAP_SYNTH,
        ]
    )
    for index, source in enumerate(sources):
        asset_id = f"asset-{index:02d}"
        accepted = index != 12
        annotation = AnnotationRecord(
            short_caption=f"Object with pattern {index}",
            category="vase" if index < 5 else "lamp",
        )
        record = AssetRecord(
            asset_id=asset_id,
            mesh_path=str(root / f"{asset_id}.glb"),
            source=source,
            annotation=annotation,
            audit=clean,
            score=QualityScore(accepted=accepted, overall_score=0.94 if accepted else 0.4),
            render=_bundle(root, asset_id, index, dirty=not accepted),
        )
        if index in {8, 9, 10, 11}:
            tier = SalvageTier.L1_FIXED if index < 10 else SalvageTier.L2_SALVAGED
            pre = AuditReport(
                face_count=200,
                flipped_normal_ratio=0.3,
                defects=["flipped_normals"],
                recommended_tier=tier,
            )
            record.repair = RepairResult(
                tier_applied=tier,
                pre_audit=pre,
                post_audit=clean,
                salvage_success=True,
                actions=["repair_geometry"],
            )
            record.extra["raw_render"] = _bundle(
                root, f"{asset_id}-raw", index, dirty=True
            ).model_dump()
        if source == AssetSource.GAP_SYNTH:
            record.annotation.short_caption = ""
            record.annotation.materials = ["wood" if index == 13 else "glass"]
        records.append(record)
    manifest = root / "final_records.jsonl"
    write_manifest(manifest, records)
    return manifest


def test_geometry_metrics_masking_thresholds_and_aggregation():
    depth = torch.tensor([[[1.0, 2.5, 5.0, 101.0]]])
    actual_depth = torch.tensor([[[1.0, 2.0, 10.0, float("nan")]]])
    actual_normals = torch.tensor([[[[0.0] * 4], [[0.0] * 4], [[1.0, 1.0, 1.0, 0.0]]]])
    angle = math.radians(10)
    normal = torch.tensor(
        [[[[0.0, math.sin(angle), 0.0, 0.0]], [[0.0] * 4], [[3.0, math.cos(angle), -1.0, 1.0]]]],
    )
    metrics = GeometryMetrics()
    for index in (slice(0, 1), slice(1, None)):
        metrics.update(
            depth[..., index],
            normal[..., index],
            actual_depth[..., index],
            actual_normals[..., index],
        )
    assert metrics.compute() == pytest.approx(
        {
            "depth_absrel": 0.25,
            "depth_delta_1_25": 1 / 3,
            "normal_mean_angular_error_deg": 190 / 3,
            "normal_below_11_25_deg": 2 / 3,
            "depth_pixels": 3,
            "normal_pixels": 3,
        },
    )
    assert GeometryMetrics().compute()["normal_mean_angular_error_deg"] is None


def test_camera_conversion_preserves_metric_depth(tmp_path):
    render = _bundle(tmp_path, "asset", 0)
    rotation = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    cameras = tmp_path / "cameras.json"
    cameras.write_text(
        json.dumps(
            {
                "normal_convention": "unit normals in Blender world space",
                "views": [{"rgb": Path(path).name, "R": rotation} for path in render.rgb_paths],
            }
        )
    )
    rotations = _camera_rotations(str(cameras), render.rgb_paths)
    _, depth, normal = _read_view(Example("a", render, ""), 0, 32, 32, rotations[0])
    assert depth[16, 16].item() == pytest.approx(1.16)
    assert normal[:, 16, 16].tolist() == pytest.approx([0, 1, 0])
    assert depth[0, 0] == 0 and not normal[:, 0, 0].any()


def test_geometry_uses_another_view_before_excluding_empty_supervision(tmp_path):
    partial = _bundle(tmp_path, "partial", 0)
    empty = _bundle(tmp_path, "empty", 1)
    for path in [partial.depth_paths[0], *empty.depth_paths]:
        np.save(path, np.zeros((32, 32), dtype=np.float32))
    partial_example = Example("partial", partial, "")
    empty_example = Example("empty", empty, "")
    geometry = GeometryAblation(
        torch.device("cpu"), image_size=32, target_size=16, views=1, encoder=SmokeGeometry()
    )
    assert geometry.prepare([partial_example, empty_example]) == {empty_example.cache_key}
    assert len(geometry.cache[partial_example.cache_key]) == 1


def test_retrieval_ranks_and_duplicate_captions():
    scores = torch.eye(6)
    scores[0, 0] = -1
    scores[1, 2] = 2
    result = retrieval_metrics(scores)
    assert result == pytest.approx(
        {
            "text_to_3d_r1": 4 / 6,
            "text_to_3d_r5": 5 / 6,
            "text_to_3d_mean_rank": 2,
            "3d_to_text_r1": 4 / 6,
            "3d_to_text_r5": 5 / 6,
        },
    )
    positives = torch.eye(6, dtype=torch.bool)
    positives[1, 2] = positives[2, 1] = True
    result = retrieval_metrics(scores, positives)
    assert result["text_to_3d_r1"] == pytest.approx(5 / 6)
    assert result["3d_to_text_r1"] == pytest.approx(5 / 6)
    assert result["text_to_3d_mean_rank"] == pytest.approx(11 / 6)


def test_seeded_split_with_rerenders_duplicates_and_originals(tmp_path):
    from meshforge.recipe import read_manifest

    records = read_manifest(make_records(tmp_path))
    initial = split_records(records, tail_max_count=3)
    chosen = initial.test[0]
    original_mesh = Path(chosen.mesh_path)
    original_mesh.write_bytes(b"same mesh data")
    copied_mesh = tmp_path / "renamed-mesh.glb"
    copied_mesh.write_bytes(original_mesh.read_bytes())
    duplicate = chosen.model_copy(
        update={
            "asset_id": "duplicate-geometry",
            "mesh_path": str(copied_mesh),
            "render": None,
            "score": None,
        }
    )
    alias = chosen.model_copy(
        update={
            "asset_id": "alias",
            "source": AssetSource.GAP_SYNTH,
            "render": None,
            "alignment": AlignmentMetrics(is_duplicate=True, duplicate_of=duplicate.asset_id),
        }
    )
    originals = {
        "same-source": AssetRecord(
            asset_id="same-source",
            mesh_path=str(tmp_path / "raw.glb"),
            extra={"original_asset_id": duplicate.asset_id},
        )
    }
    augmented = [*records, duplicate, alias]
    split = split_records(augmented, originals=originals, tail_max_count=3)
    reversed_split = split_records(augmented[::-1], originals=originals, tail_max_count=3)
    assert split == reversed_split
    assert {
        chosen.asset_id,
        alias.asset_id,
        duplicate.asset_id,
        "same-source",
    } <= split.excluded_ids
    assert all(record.source != AssetSource.GAP_SYNTH for record in split.test)
    pools = {name: {record.asset_id for record in rows} for name, rows in split.groups.items()}
    assert all(not split.excluded_ids.intersection(pool) for pool in pools.values())
    assert pools["drop_only"] < pools["raw"]
    assert pools["curated_salvaged"] < pools["meshforge_full"]
    assert 0 < len(initial.long_tail) < len(initial.test)
    assert all(
        initial.real_train_category_counts.get(
            record.annotation.category,
            0,
        )
        <= 3
        for record in initial.test
        if record.asset_id in initial.long_tail
    )


def test_uses_stage_a_original_mesh_without_reusing_repaired_render(tmp_path):
    from meshforge.recipe import read_manifest

    path = make_records(tmp_path)
    records = read_manifest(path)
    repaired = next(record for record in records if record.repair)
    write_manifest(tmp_path / "stage_a_records.jsonl", [repaired])
    originals, provenance = _load_originals(path, None)
    assert provenance == "stage_a_records.jsonl"
    assert originals[repaired.asset_id].mesh_path == repaired.mesh_path
    assert originals[repaired.asset_id].render is None


def test_all_four_arms_train_and_export(tmp_path):
    from meshforge.recipe import read_manifest

    manifest = make_records(tmp_path)
    records = read_manifest(manifest)
    split = split_records(records)

    def unexpected_render(*args):
        pytest.fail(f"Fixture already supplies dense and RGB data: {args[0]}")

    groups, _ = prepare_cohorts(split, {}, unexpected_render)
    raw = {example.asset_id: example for example in groups["raw"].geometry}
    repaired = next(
        record for record in split.groups["curated_salvaged"] if record.extra.get("raw_render")
    )
    clean = {example.asset_id: example for example in groups["curated_salvaged"].geometry}
    assert raw[repaired.asset_id].render.depth_paths == repaired.extra["raw_render"]["depth_paths"]
    assert clean[repaired.asset_id].render.depth_paths == repaired.render.depth_paths
    output = tmp_path / "results"
    args = parser().parse_args(
        [
            str(manifest),
            "--output-dir",
            str(output),
            "--steps",
            "2",
            "--batch-size",
            "3",
            "--image-size",
            "32",
            "--target-size",
            "16",
            "--tail-max-count",
            "10",
            "--device",
            "cpu",
            "--render-workers",
            "2",
        ]
    )
    torch.manual_seed(42)
    encoder = SmokeGeometry()
    initial = copy.deepcopy(encoder.state_dict())
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = run_ablation(
            args,
            geometry_encoder=encoder,
            retrieval_encoder=SmokeRetrieval(torch.device("cpu")),
        )
    finally:
        torch.set_num_threads(threads)

    assert result == json.loads((output / "ablation_results.json").read_text())
    assert tuple(result["groups"]) == GROUPS
    assert result["training"]["steps"] == 2
    assert all(torch.equal(value, initial[name]) for name, value in encoder.state_dict().items())
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    assert not encoder.training
    assert result["split"]["long_tail_asset_ids"]
    assert result["groups"]["meshforge_full"]["gap_synth_train_assets"] == 2
    assert (
        result["groups"]["raw"]["geometry_train_assets"]
        > result["groups"]["drop_only"]["geometry_train_assets"]
    )
    for arm in result["groups"].values():
        assert arm["geometry"]["overall"]["depth_absrel"] > 0
        assert arm["geometry"]["long_tail"]["depth_pixels"] > 0
        assert arm["retrieval"]["test_assets"] == len(result["split"]["test_asset_ids"])
        assert 0 <= arm["retrieval"]["text_to_3d_r1"] <= arm["retrieval"]["text_to_3d_r5"] <= 1
        for task in ("geometry", "retrieval"):
            assert not set(arm[f"{task}_train_asset_ids"]).intersection(
                result["split"]["test_lineage_excluded_ids"],
            )
    report = (output / "ablation_results.md").read_text()
    assert all(report.count(f"| {group} |") == 3 for group in GROUPS)
