"""Exercise the CPU governance commands with local observations and aggregate scores."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import meshforge
from meshforge.cli import app

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "v2_1"


def run(command, source, code=0):
    original = source.read_bytes()
    result = CliRunner().invoke(app, [command, str(source)])
    assert result.exit_code == code, (result.output, result.exception)
    assert source.read_bytes() == original
    if code:
        assert "Error:" in result.output and "Traceback" not in result.output
        return
    return json.loads(result.output)


@pytest.mark.parametrize(
    "module,command",
    [
        ("wild4d", "wild4d-admit"),
        ("calibration", "calib-revise"),
        ("governance", "lineage-guard"),
        ("collapse", "collapse-forecast"),
    ],
)
def test_exports_and_input_errors(module, command, tmp_path):
    assert module in meshforge.__all__
    assert getattr(meshforge, module).__name__ == f"meshforge.{module}"
    assert CliRunner().invoke(app, [command, "--help"]).exit_code == 0
    source = tmp_path / "empty.json"
    source.write_text("{}")
    run(command, source, code=1)


def test_unanchored_clip_retains_each_track(tmp_path):
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, 0, 3] = np.arange(4) / 10
    points = np.tile([[x, y, 3.0] for x in (-1, 0, 1) for y in (-1, 1)], (4, 1, 1))
    xy = 100 + 50 * (points[:, :, :2] - poses[:, None, :2, 3])
    source = tmp_path / "clip.json"
    doc = {
        "clip_id": "pan",
        "camera_to_world": poses.tolist(),
        "intrinsics": [[[150, 0, 100], [0, 150, 100], [0, 0, 1]]] * 4,
        "world_points": points.tolist(),
        "xy": xy.tolist(),
        "returned_xy": [xy[0].tolist()] * 4,
        "visible": [[True] * 6] * 4,
        "foreground": [[False] * 6] * 4,
        "held_out": [False] * 2 + [True] * 4,
        "window_scales": [1, 1],
    }
    source.write_text(json.dumps(doc))
    result = run("wild4d-admit", source)
    assert result["clip"]["tier"] == "relative_geometry_only"
    assert "unverified_scale" in result["clip"]["reasons"]
    assert len(result["tracks"]) == 6
    doc["anchor"] = {"source": "stereo", "relative_uncertainty": 0.01, "verified": True}
    source.write_text(json.dumps(doc))
    assert run("wild4d-admit", source)["clip"]["tier"] == "metric_3d_admitted"


def test_low_snr_never_proposes_a_fix(tmp_path):
    source = tmp_path / "rig.json"
    pose = np.eye(4).tolist()
    lens = {
        "model": "pinhole",
        "width": 400,
        "height": 200,
        "cx": 200,
        "cy": 100,
        "fx": 250,
        "fy": 250,
    }
    rig = {
        "trajectory": {"times_s": [0, 1], "world_from_ego": [pose, pose]},
        "cameras": {
            "left": {"lens": lens, "ego_from_camera": pose, "readout": {"readout_s": 0.01}}
        },
        "holdout_camera": "left",
        "frames": [
            {
                "camera": "left",
                "trigger_s": 0.5,
                "points": [[0, 0, 5]],
                "pixels": [[200, 100]],
                "snr_db": 5,
            }
        ],
    }
    source.write_text(json.dumps(rig))
    result = run("calib-revise", source)
    assert result["status"] == "retract_or_quarantine" and result["revision"] is None
    assert result["reasons"] == ["low_snr_or_glare"]


def test_identity_and_text_only_candidates(tmp_path):
    source = tmp_path / "split.json"
    records = {
        "train": [{"asset_id": "a", "source_id": "catalog/1", "siglip_text": [1, 0]}],
        "evaluation": [
            {"asset_id": "b", "source_id": "catalog/1"},
            {"asset_id": "c", "siglip_text": [1, 0]},
        ],
    }
    source.write_text(json.dumps(records))
    result = run("lineage-guard", source)
    assert result["counts"] == {"merge": 1, "quarantine": 1}
    assert [d["eval_id"] for d in result["candidates"]] == ["b", "c"]


def test_recompute_both_forecasts_and_reject_incomplete_grid(tmp_path):
    source = DATA / "collapse_curves_v21.json"
    result = run("collapse-forecast", source)
    assert not result["valid"]
    for step, rho, regret in (("100", -0.486, 5.388), ("300", -0.771, 5.653)):
        outcome = result["horizons"][step]
        assert not outcome["passes"]
        assert round(outcome["median_spearman"], 3) == rho
        assert round(outcome["max_regret_pp"], 3) == regret
    doc = json.loads(source.read_bytes())
    doc["cells"].pop()
    broken = tmp_path / "partial.json"
    broken.write_text(json.dumps(doc))
    run("collapse-forecast", broken, code=1)
