"""Exercise the public 4D entry points with CPU fixtures and sealed study scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import meshforge
from meshforge.cli import app
from meshforge.dynamic4d import asset_pipeline, scene_factory
from meshforge.sequence import RightsRecord

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "v2_0"
RIGHTS = RightsRecord(
    source_dataset="Test triangle",
    upstream_url="https://github.com/sjmshsh/MeshForge",
    upstream_revision="2.0",
    license_id="CC0-1.0",
    attribution="MeshForge contributors",
    allowed_uses=("render", "redistribute"),
    domain="procedural_original",
    export_allowed=True,
)


def invoke(*args, code=0):
    result = CliRunner().invoke(app, list(map(str, args)))
    assert result.exit_code == code, (result.output, result.exception)
    assert "Traceback" not in result.output
    return result.output


def test_package_and_commands():
    for module in ("asset_pipeline", "meta_eval_4d", "scene_factory", "downstream_recipe_4d"):
        assert module in meshforge.dynamic4d.__all__
        assert getattr(meshforge.dynamic4d, module).__name__ == f"meshforge.dynamic4d.{module}"
    for command in ("dynamic4d-export", "meta-eval-4d", "scene4d-gen", "recipe4d-eval"):
        assert command in invoke(command, "--help")


def test_export_grounding_and_flags(monkeypatch, tmp_path):
    source = tmp_path / "mesh.glb"
    source.touch()
    rights = tmp_path / "rights.json"
    rights.write_text(RIGHTS.to_jsonl())
    out = tmp_path / "clip"

    def load(path, **options):
        assert path == source and options["rights"] == RIGHTS
        assert options["frame_count"] == 5 and options["fps"] == 10
        vertices = np.array([[0, 0, -1], [2, 0, -1], [0, 2, -1]])
        motion = np.arange(5)[:, None, None] * [0.03, 0, 0]
        return asset_pipeline.Dynamic4DAsset(
            vertices + motion, np.array([[0, 1, 2]]), fps=10, rights=options["rights"]
        )

    def export(asset, root, **options):
        assert root == out and asset.rights == RIGHTS
        assert options["backend"] == "CPU" and options["points"] == 32
        np.testing.assert_allclose(asset.vertices[0].min(0), [-0.5, -0.5, 0])
        return asset_pipeline.Dynamic4DBundle(
            root, root / "points", root / "flow", root / "manifest.json", 0.001, 0.0, 0.001
        )

    monkeypatch.setattr(asset_pipeline, "load_animated_glb", load)
    monkeypatch.setattr(asset_pipeline, "export_dynamic_4d_bundle", export)
    result = json.loads(
        invoke(
            "dynamic4d-export",
            source,
            "--rights",
            rights,
            "-o",
            out,
            "--frames",
            5,
            "--fps",
            10,
            "--points",
            32,
        )
    )
    assert result["source_flags"] == ["ground_penetration"]
    assert not result["cleaned_flags"] and not result["rolled_back"]
    assert result["manifest"] == str(out / "manifest.json")


def test_glb_rejections_before_launch(tmp_path):
    source = tmp_path / "broken.glb"
    source.write_bytes(b"glTF")
    rights = tmp_path / "rights.json"
    out = tmp_path / "clip"
    args = ["dynamic4d-export", source, "--rights", rights, "-o", out]
    for changes in ({"export_allowed": False}, {"license_id": "unsupported"}):
        rights.write_text(json.dumps({**RIGHTS.to_dict(), **changes}))
        assert "export rights" in invoke(*args, code=1)
    rights.write_text(RIGHTS.to_jsonl())
    assert "truncated GLB" in invoke(*args, code=1)
    assert "CPU or OPTIX" in invoke(*args, "--backend", "unknown", code=1)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["tabletop_stack_collapse", "ad_pedestrian_crosswalk_cutin"])
def test_blueprint_is_a_replayable_unsimulated_graph(kind, tmp_path):
    path = tmp_path / "plans" / "scene.json"
    args = ["scene4d-gen", kind, "--seed", 3, "--blueprint", "-o", path]
    summary = json.loads(invoke(*args))
    plan = json.loads(path.read_bytes())
    scene = scene_factory.Scene4DSpec.from_dict(plan)
    assert scene.to_dict() == scene_factory.build_scene(kind, 3, resolution=(512, 288)).to_dict()
    assert not scene.simulated and not summary["simulated"] and summary["domain"] == scene.domain
    invoke(*args, code=1)
    assert json.loads(path.read_bytes()) == plan


def test_scene_export_options(monkeypatch, tmp_path):
    def export(scene, output, **kwargs):
        assert scene.archetype == "object_drop_and_settle"
        assert kwargs["samples"] == 2 and kwargs["gpu"] is None
        assert output == tmp_path / "clip"
        return {"views": scene.frames * len(scene.cameras)}

    monkeypatch.setattr(scene_factory, "export_scene", export)
    args = ["scene4d-gen", "object_drop_and_settle", "-o", tmp_path / "clip"]
    assert json.loads(invoke(*args, "--samples", 2)) == {"views": 48}
    invoke(*args, "--fps", 17, code=1)
    invoke(*args, "--blueprint", "--gpu", 0, code=1)


@pytest.mark.parametrize(
    "command,name",
    [
        ("meta-eval-4d", "meta_eval_4d"),
        ("recipe4d-eval", "recipe_4d"),
    ],
)
def test_public_replay_and_tampering(command, name, tmp_path):
    ledger = DATA / f"{name}.json"
    output = tmp_path / "recomputed.json"
    args = [command, "--replay", ledger]
    summary = json.loads(invoke(*args, "-o", output))
    assert output.read_bytes() == ledger.read_bytes()
    assert summary["sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    invoke(*args, "-o", ledger, code=1)
    invoke(*args, "--models" if name == "meta_eval_4d" else "--model", tmp_path, code=1)
    invoke(command, code=1)
    doc = json.loads(output.read_bytes())
    if name == "meta_eval_4d":
        assert summary["summary"]["bases"] == 36
        doc["evidence"]["records"][0]["map_lines"] += 1
    else:
        assert summary["summary"]["curated_minus_raw"]["hi"]["EPE3D_m"] < 0
        doc["test"][0] = doc["plan"]["curated_clean_4d"][0]
    output.write_text(json.dumps(doc))
    destination = tmp_path / "bad.json"
    invoke(command, "--replay", output, "-o", destination, code=1)
    assert not destination.exists()
