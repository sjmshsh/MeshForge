"""End-to-end CPU checks for the driving tools, with no model or dataset downloads."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from meshforge.ad_gs import (
    GaussianAsset,
    GaussianConventions,
    read_gaussian_asset,
    write_gaussian_asset,
)
from meshforge.cli import app
from meshforge.sequence import fixture_gentle_curve

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "v1_5"


def invoke(*args, code=0):
    result = CliRunner().invoke(app, list(map(str, args)))
    assert result.exit_code == code, (result.output, result.exception)
    if code:
        assert "Traceback" not in result.output
    return result.stdout


def test_gaussian_audit_repair_and_rejection(tmp_path):
    conventions = GaussianConventions("linear", "linear", "wxyz", 0, "object_z_up")
    spec = tmp_path / "conventions.json"
    spec.write_text(json.dumps(asdict(conventions)))
    xyz = np.indices((17, 9, 5)).reshape(3, -1).T / 10 + [0, 0, 0.4]
    n = len(xyz)
    cloud = GaussianAsset(
        xyz, np.full((n, 3), 0.05), np.full(n, 0.8), np.tile([1, 0, 0, 0], (n, 1)), conventions
    )
    source, out = tmp_path / "input.ply", tmp_path / "output.ply"
    write_gaussian_asset(source, cloud)
    original = source.read_bytes()
    track = tmp_path / "states.jsonl"
    state = {"x": 0, "y": 0, "z": 0, "heading": 0, "lwh_m": [1.6, 0.8, 0.4]}
    track.write_text("".join(json.dumps(dict(state, timestamp=t)) + "\n" for t in (1, 0)))
    args = ["ad-gs-audit", source, "--conventions", spec, "--track", track]
    result = json.loads(invoke(*args))
    assert result["audit"]["ground_residual_m"] == pytest.approx(0.4)
    assert "timestamp_order" in result["track"]["flags"]
    assert "repair" not in result
    invoke(*args, "--repair-output", source, code=1)
    proposal = [*args, "--repair-output", out]
    rejected = json.loads(invoke(*proposal, "--target-lwh-m", 1.2, 0.6, 0.3, code=1))
    assert "volume" in rejected["repair"]["rollback_reasons"] and not out.exists()
    accepted = json.loads(invoke(*proposal))
    assert accepted["repair"]["rollback_reasons"] == []
    assert read_gaussian_asset(out, conventions).xyz[:, 2].min() == pytest.approx(0)
    assert source.read_bytes() == original
    spec.write_text("{}")
    invoke(*args, code=1)


def test_hazard_cpu_layout_occupancy_and_lineage(tmp_path):
    scene = replace(fixture_gentle_curve()[0], tracks=())
    source = tmp_path / "sequence.json"
    source.write_text(scene.to_jsonl())
    args = ["ad-cornercase", source, "open_door_parked_car", "--distance-m", 18, "--frames", 3]
    out = tmp_path / "shot"
    result = json.loads(invoke(*args, "-o", out))
    assert result["frames"] == 3 and result["views"] == 9
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert manifest["parents"][0] == scene.rights.to_dict()
    last = out / "000002"
    with np.load(last / "occupancy_3d.npz") as data:
        assert (data["semantic"] == 4).any()
    for name in manifest["frames"][2]["views"]:
        assert json.loads((last / name / "labels.json").read_text())["door_angle_deg"] == 75
        with Image.open(last / name / "layout.png") as image:
            assert image.mode == "RGB" and image.getbbox()
    invoke(*args, "-o", out, code=1)
    assert source.read_text() == scene.to_jsonl()
    denied = replace(scene.rights, export_allowed=False)
    source.write_text(replace(scene, rights=denied).to_jsonl())
    invoke(*args, "-o", tmp_path / "denied", code=1)
    assert not (tmp_path / "denied").exists()


@pytest.mark.parametrize("cohort,options", [("overall", []), ("delayed", ["--delayed-only"])])
def test_published_drive_intervals_replay_offline(cohort, options):
    source = DATA / "closedloop_eval.json"
    expected = json.loads(source.read_text())["frozen"][cohort]
    replay = json.loads(invoke("ad-closedloop", source, *options))
    assert replay["drives"] == expected["drives"]
    for name, metric in expected["metrics"].items():
        actual = replay["metrics"][name]
        assert actual["pairs"] == metric["pairs"]
        for key in ("estimate", "ci95"):
            assert actual["delta"][key] == pytest.approx(metric["delta"][key])


def test_realized_steps_and_invalid_input(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text(
        '{"timestamp_s":0,"route_completion":0.3,"acceleration_mps2":0,"collision":false}\n'
        '{"timestamp_s":0.1,"route_completion":0.2,"acceleration_mps2":-3,"collision":true}\n'
    )
    result = json.loads(invoke("ad-closedloop", path, "--steps"))
    assert result["first_brake_s"] == result["first_collision_s"] == 0.1
    assert result["route_completion"] == 0.3
    invoke("ad-closedloop", path, code=1)
    invoke("ad-closedloop", path, "--steps", "--delayed-only", code=1)


def test_worldmodel_recipe_and_optional_rgb(tmp_path):
    scene = fixture_gentle_curve()[0]
    source = tmp_path / "clips.jsonl"
    source.write_text(scene.to_jsonl() * 2)
    args = ["ad-worldmodel-qc", source]
    result = json.loads(invoke(*args, "--budget", 1))
    assert result["funnel"]["rejected_repeated_id"] == 1
    assert result["entries"][0]["clip_id"] == scene.sequence_id
    assert result["audits"][0]["visual"] is None
    assert result["audits"][0]["calibration"]["overlap_points"] > 0
    assert json.loads(invoke(*args, "--budget", 0))["funnel"]["rejected_budget"] == 1
    source.write_text(scene.to_jsonl())
    Image.new("RGB", (18, 18), "white").save(tmp_path / "frame.png")
    index = tmp_path / "rgb.jsonl"
    sample = {
        "clip_id": scene.sequence_id,
        "sensor_id": scene.cameras[0].sensor_id,
        "timestamp_ns": 0,
        "path": "frame.png",
    }
    index.write_text(json.dumps(sample))
    result = json.loads(invoke(*args, "--rgb-index", index))
    assert "overexposure" in result["audits"][0]["issues"]
    assert result["funnel"]["rejected_visual"] == 1 and not result["entries"]
    index.write_text(json.dumps(dict(sample, timestamp_ns=1)))
    invoke(*args, "--rgb-index", index, code=1)
