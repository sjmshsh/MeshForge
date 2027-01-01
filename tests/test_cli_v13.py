"""Exercise the release commands without model weights or a Blender installation."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from meshforge.cli import app
from meshforge.contracts import AssetRecord, AuditReport
from meshforge.geometry import AuditV1Op, IngestOp, pbr_complete, retopo_v13
from meshforge.ops.audit import MeshAuditOp
from meshforge.recipe import read_manifest, write_manifest


@pytest.fixture
def converter(monkeypatch):
    def ingest(self, record):
        assert self.config["blender_path"] == "fixture"
        source = Path(record.mesh_path)
        if source.stem == "invalid":
            return {"output_glb": None, "input_format": "obj", "errors": ["no faces"]}
        target = Path(self.config["output_dir"]) / "canonical.glb"
        target.write_bytes(b"glTF" + source.read_bytes())
        return {"output_glb": str(target), "input_format": source.suffix[1:], "errors": []}

    def inspect(self, record):
        assert Path(record.mesh_path).suffix.lower() == ".glb"
        assert Path(record.mesh_path).read_bytes().startswith(b"glTF")
        return record.model_copy(update={"audit": AuditReport(loadable=True)})

    monkeypatch.setattr(IngestOp, "_job", ingest)
    monkeypatch.setattr(MeshAuditOp, "process", inspect)


def test_mixed_directory_audit_and_resume(tmp_path, converter):
    formats = ("OBJ", "fbx", "ply", "stl", "usd", "glb")
    for ext in formats:
        (tmp_path / f"same.{ext}").write_bytes(b"glTF" if ext == "glb" else ext.encode())
    out = tmp_path / "audit"
    args = ["audit", str(tmp_path), "-o", str(out), "--blender-bin", "fixture"]
    for counter in ("converted", "cached"):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        summary = json.loads(result.stdout)["ingest"]
        assert summary[counter] == 5 and summary["passthrough"] == 1
        rows = read_manifest(out / "report.jsonl")
        assert {r.asset_id for r in rows} == {f"same.{ext}" for ext in formats}
        assert all(r.audit.loadable and "load_error" not in r.audit.defects for r in rows)
    (tmp_path / "invalid.obj").touch()
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert report["assets"] == 6 and report["ingest"]["failed"] == 1
    assert "no faces" in report["ingest"]["errors"][0]["error"]


def test_extended_manifest_audit_preserves_id_and_provenance(tmp_path, converter, monkeypatch):
    def inspect(self, record):
        assert self.config["blender_path"] == "fixture"
        assert record.mesh_path.endswith(".glb")
        return {"audit": {"loadable": True}, "audit_v1": {"uv_jacobian_p95": 1.0}}

    monkeypatch.setattr(AuditV1Op, "_job", inspect)
    source = tmp_path / "chair.usda"
    source.touch()
    manifest = tmp_path / "inputs.jsonl"
    write_manifest(manifest, [AssetRecord(asset_id="id-42", mesh_path=str(source))])
    out = tmp_path / "result"
    result = CliRunner().invoke(
        app, ["audit", str(manifest), "-o", str(out), "--extended", "--blender-bin", "fixture"]
    )
    assert result.exit_code == 0, result.output
    (row,) = read_manifest(out / "report.jsonl")
    assert row.asset_id == "id-42" and row.extra["source_mesh"] == str(source)
    assert row.extra["audit_v1"]["uv_jacobian_p95"] == 1.0


def test_dedup_labels_and_input_safety(tmp_path):
    src, dst = tmp_path / "features.npy", tmp_path / "components.npy"
    np.save(src, np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32))
    args = ["stream-dedup", str(src), "--shapes", str(src), "-o"]
    result = CliRunner().invoke(app, [*args, str(dst)])
    assert result.exit_code == 0, result.output
    assert np.load(dst).tolist() == [0, 1, 0]
    assert json.loads(result.stdout)["verified_edges"] == 1
    assert CliRunner().invoke(app, [*args, str(src)]).exit_code == 1


def test_pbr_and_rollback(tmp_path, monkeypatch):
    image = tmp_path / "style.png"
    Image.new("RGB", (8, 8)).save(image)

    def fake_paint(views, *, reference, seed, steps):
        return {"steps": steps, "size": reference.size}

    monkeypatch.setattr(pbr_complete, "HunyuanPaint", lambda *args: fake_paint)
    monkeypatch.setattr(pbr_complete, "complete_pbr", lambda src, dst, paint, **kw: paint([]))
    result = CliRunner().invoke(
        app,
        [
            "pbr-complete",
            "chair.glb",
            "-o",
            "painted.glb",
            "--weights",
            "paint",
            "--dino",
            "dino",
            "--reference",
            str(image),
            "--steps",
            "8",
        ],
    )
    assert result.exit_code == 0 and json.loads(result.stdout) == {"steps": 8, "size": [8, 8]}
    monkeypatch.setattr(retopo_v13, "_headless", lambda *args: {"status": "rolled_back"})
    result = CliRunner().invoke(app, ["retopo", "chair.obj", "-o", str(tmp_path)])
    assert result.exit_code == 1 and json.loads(result.stdout)["mesh_path"] == "chair.obj"


def test_synthetic_recipe_phase_help():
    result = CliRunner().invoke(app, ["eval-gen3d-synth", "replay", "--help"])
    assert result.exit_code == 0 and "--baseline" in result.stdout
