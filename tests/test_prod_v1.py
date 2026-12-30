"""CPU checks for the v1 public entry points and production data boundaries."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from meshforge.annotate import sample_colored_points
from meshforge.cli import app
from meshforge.contracts import (
    AlignmentMetrics,
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
    RenderBundle,
    RepairResult,
)
from meshforge.recipe import read_manifest, write_manifest
from meshforge.runners.annotation import AnnotationProcessor, enforce_repair_gate, score_record
from meshforge.runners.cohorts import select_cohort
from meshforge.runners.prod_v1 import dimensions, execute
from meshforge.runners.release import branch_records, publish, verified_union


def item(key, **options):
    return AssetRecord(asset_id=key, mesh_path=f"{key}.glb", **options)


def test_lazy_operators_and_help():
    code = """
import sys, json
from meshforge.geometry import AuditV1Op
from meshforge.ops import get_op_cls, list_ops
assert get_op_cls("mesh_audit_v1") is AuditV1Op
assert not {"torch","diffusers","sam2","pyarrow"} & sys.modules.keys()
print(json.dumps(list_ops()))
"""
    ops = json.loads(subprocess.check_output([sys.executable, "-c", code], text=True))
    assert {"trimodal", "aesthetic", "part_segment", "hierarchical_vlm", "gbuffer_render"} <= set(
        ops
    )
    for name in (
        "ingest",
        "watertight-bake",
        "annotate-v1",
        "synth-agent",
        "bootstrap-3d",
        "lakehouse",
        "sim2real",
        "prod-v1",
        "publish-v1",
    ):
        result = CliRunner().invoke(app, [name, "--help"])
        assert result.exit_code == 0, result.output


def test_plan_and_invalid_mode(tmp_path):
    cfg = {"nodes": ["node-a", "node-b"], "gpu_ids": [1, 3], "real": {"workers_per_gpu": 2}}
    assert dimensions(cfg, "real") == (2, ["1", "3", "1", "3"])
    path = tmp_path / "run.yaml"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        execute(path, "../escape", node=0)
    with pytest.raises(ValueError):
        execute(path, "real", node=2)
    with pytest.raises(ValueError):
        execute(path, "real", rank=-1)
    with pytest.raises(ValueError):
        dimensions({**cfg, "gpu_ids": [0, "0"]}, "real")
    for extra in ([], ["--merge", "--node-rank", "0"]):
        assert CliRunner().invoke(app, ["prod-v1", str(path), "real", *extra]).exit_code == 1


def test_sample_instanced_geometry_without_atlas_copies(tmp_path, monkeypatch):
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.box(), geom_name="box", node_name="small")
    s.graph.update(
        frame_to="wide",
        geometry="box",
        matrix=np.array([[1, 0, 0, 10], [0, 3, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]),
    )
    path = tmp_path / "instances.glb"
    s.export(path)
    monkeypatch.setattr(trimesh.Scene, "dump", lambda *_: pytest.fail("copied every texture"))
    points = sample_colored_points(path)
    # The faces of the second box have total area 22, versus 6 on the unit cube.
    assert np.mean(points[:, 0] > 0) == pytest.approx(22 / 28, abs=0.02)


def test_rollback_and_partition(tmp_path):
    records = [
        item(
            str(i),
            audit=AuditReport(face_count=1200, component_count=2),
            repair=RepairResult(
                repaired_mesh_path="a.glb", pre_audit=AuditReport(material_count=1)
            ),
            render=RenderBundle(output_dir="out"),
            extra={
                "audit_v1": {
                    "face_count": 1200,
                    "texture_present": True,
                    "uv_present": True,
                    "is_watertight": False,
                    "non_manifold_edges": i % 2,
                }
            },
        )
        for i in range(4)
    ]
    choices = select_cohort(records, "bake", 2)
    assert choices == select_cohort(list(reversed(records)), "bake", 2)
    assert len(select_cohort(records, "parts", 3)) == 3
    with pytest.raises(ValueError):
        select_cohort(records, "bake", 5)
    for record in records:
        record.mesh_path = str((tmp_path / record.mesh_path).resolve())
    for i, subset in enumerate((records[:3], records[3:])):
        root = tmp_path / str(i)
        write_manifest(root / "report.jsonl", subset)
        (root / "quarantine.jsonl").write_text('{"asset_id":"3"}\n' if not i else "")
    result, dead = verified_union(tmp_path, ["0", "1"], records)
    assert result == records and not dead
    with pytest.raises(ValueError):
        verified_union(tmp_path, ["0", "1", "1"], records)
    undo = item("0", extra={"l2_surgery": {"accepted": False}})
    assert branch_records(result, [], [undo])[0].repair.repaired_mesh_path == "a.glb"


def test_batch_reuses_caption_and_keeps_existing_rejections(monkeypatch):
    rows = [item(str(i)) for i in range(3)]
    processor = AnnotationProcessor(
        rows, {"batch_size": 2, "labels_only": True, "output_dir": "."}, parts=True
    )
    processor._load()
    calls = []
    monkeypatch.setattr(processor.caption, "process_batch", lambda group: calls.append(len(group)))
    assert [processor(row).asset_id for row in rows] == ["0", "1", "2"]
    assert calls == [2, 1]
    row = item(
        "gen",
        source=AssetSource.GEN3D_BOOTSTRAP,
        extra={"stages": {"after": {"accepted": False, "reasons": ["disconnected_surface"]}}},
        aesthetic_score=0.5,
        trimodal_scores={
            "score_image_text_siglip": 0.9,
            "min_image_text_siglip": 0.8,
            "multiview_dino_consistency": 0.9,
            "embedding_dino_path": "somewhere",
            "trimodal_harmonic": 0.6,
        },
    )
    score_record(row, {})
    assert not row.score.accepted and "disconnected_surface" in row.score.reject_reasons


def test_lakehouse_dedup_keeps_best_verified_row(tmp_path):
    mesh = tmp_path / "m.glb"
    mesh.write_bytes(b"sample")
    rows = []
    for name, quality, vector in (("b", 0.6, [1, 0]), ("a", 0.8, [1, 0]), ("c", 0.7, [0, 1])):
        path = tmp_path / f"{name}.npy"
        np.save(path, vector)
        row = item(
            name,
            score=QualityScore(overall_score=quality, accepted=True),
            alignment=AlignmentMetrics(embedding_path=str(path)),
            trimodal_scores={"embedding_dino_path": str(path), "embedding_3d_path": str(path)},
        )
        row.mesh_path = str(mesh)
        rows.append(row)
    stat = publish(tmp_path, rows)
    assert stat["records"] == 2 and stat["duplicates"] == 1
    assert Path(stat["snapshot"], "assets.parquet").is_file()
    assert read_manifest(tmp_path / "duplicates_v1.jsonl")[0].alignment.duplicate_of == "a"
    result = CliRunner().invoke(app, ["lakehouse", str(tmp_path / "lakehouse"), "--verify-content"])
    assert result.exit_code == 0 and json.loads(result.output)["rows"] == 2


def test_recheck_unresolved_post_audit_on_older_stage_output():
    row = item(
        "baked",
        score=QualityScore(accepted=True),
        repair=RepairResult(
            tier_applied="l1_fixed",
            post_audit=AuditReport(recommended_tier="l2_agent_queue"),
        ),
    )
    enforce_repair_gate(enforce_repair_gate(row))
    assert not row.score.accepted
    assert row.score.reject_reasons == ["unresolved_repair"]


def test_digest_seed_is_valid_for_cycles_and_isp(tmp_path, monkeypatch):
    from PIL import Image

    from meshforge.synth import sim2real

    lights = [tmp_path / f"{n}.hdr" for n in range(2)]
    for light in lights:
        light.touch()
    seeds = []

    def fake_render(argv, **kwargs):
        job = json.loads(Path(argv[-1]).read_text())
        seeds.append(job["seed"])
        for name in ("tier0", "tier1", "shadow"):
            Image.new("RGBA", (8, 8)).save(Path(job["output"]) / f"{name}.png")
        return subprocess.CompletedProcess(argv, 0)

    def fake_isp(image, seed, **kwargs):
        assert seed == seeds[-1]
        return image

    monkeypatch.setattr(subprocess, "run", fake_render)
    monkeypatch.setattr(sim2real, "camera_isp", fake_isp)
    sim2real.render_tiers([tmp_path / "a", tmp_path / "b"], lights, tmp_path, seed=0xFFFFFFFF)
    assert seeds == [0x7FFFFFFF, 0]
