"""Exercise the sequence pipeline with tiny deterministic CPU passes in place of Cycles."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from meshforge.cli import app
from meshforge.runners import prod_4d
from meshforge.sequence import (
    FrameBundle,
    MockDetector,
    audit_pair,
    checked_light,
    evaluate_pairs,
    export_lineage,
    fixture_straight_overtake,
    frame_bundles,
    generate_fixtures,
    prepare_pair,
    procedural_replay,
    project_corners_opencv,
    public_record_allowed,
    render_4d,
)


def _inputs(root):
    seq, pair = fixture_straight_overtake()
    (root / "sequences").mkdir()
    (root / "sequences" / f"{seq.sequence_id}.json").write_text(seq.to_jsonl())
    (root / "pairs.jsonl").write_text(pair.to_jsonl())
    (root / "light.hdr").write_bytes(b"fixture")
    manifest = root / "lights.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "asset_id": "sky",
                "hdri_path": "light.hdr",
                "license": "CC0-1.0",
                "sha256": hashlib.sha256(b"fixture").hexdigest(),
                "dataset_source": "fixture",
                "source_url": "example.org",
            }
        )
    )
    return seq, pair, manifest


def _passes(worker, job):
    target, occluder = job["target_id"], job["occluder_id"]
    views = []
    for frame in job["frames"]:
        i = frame["index"]
        name, sensor = next(iter(frame["cameras"].items()))
        sensor["width"], sensor["height"] = 240, 135
        sensor["K"] = (np.diag([0.25, 0.25, 1]) @ sensor["K"]).tolist()
        for variant in job["variants"]:
            location = f"{variant}/{i:06d}/{name}"
            path = Path(job["output"]) / location
            path.mkdir(parents=True)
            visible = i >= (8 if variant == "B" else 6)
            ids = np.zeros((135, 240), np.uint32)
            ids[20:30, 40:50] = job["actors"][target if visible else occluder]["instance_id"]
            full = ids > 0
            np.save(path / "instance_id.npy", ids)
            np.save(
                path / "z_depth_m.npy", np.full_like(ids, 20 if visible else 10, dtype=np.float32)
            )
            Image.new("RGB", (240, 135)).save(path / "rgb.png")
            for mask, array in (("amodal", full), ("visible", full & visible), ("reference", full)):
                Image.fromarray(array.astype(np.uint8) * 255).save(path / f"{mask}_mask.png")
            corners = {}
            for key, pose in frame["poses"].items():
                dims = list(job["actors"][key]["lwh_m"])
                if key == occluder and variant == "B":
                    dims[2] += job["height_delta_m"]
                corners[key] = project_corners_opencv(
                    sensor["K"], sensor["T_world_sensor"], pose, dims
                ).tolist()
            views.append(
                {
                    "index": i,
                    "timestamp_ns": frame["timestamp_ns"],
                    "camera": name,
                    "variant": variant,
                    "path": location,
                    "blender_corners": corners,
                    "contact_residuals_m": [0.0] * 8,
                    "outside_pixels": 0,
                    "unoccluded_reference": variant == "A" and i == 0,
                }
            )
    return {"views": views}


def test_ranked_fixture_to_rgb_and_release(tmp_path, monkeypatch):
    seq, pair, _ = _inputs(tmp_path)
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "nodes": ["first", "second"],
                "gpu_ids": [0],
                "sequences": "sequences",
                "pairs": "pairs.jsonl",
                "output": "out",
                "hdri_manifest": "lights.jsonl",
                "hdri_id": "sky",
                "render": {"backend": "CPU"},
            }
        )
    )
    monkeypatch.setattr(render_4d._Worker, "run", _passes)
    runner = CliRunner()
    for rank in ("0", "1"):
        result = runner.invoke(app, ["sequence-render", str(config), "--node-rank", rank])
        assert result.exit_code == 0, result.output
    report = prod_4d.render(config, merge=True)
    assert report["views"] == 48 and report["passed"] == 1
    dest = tmp_path / "out" / pair.pair_id
    with pytest.raises(ValueError, match="control"):
        audit_pair(dest)
    qc = audit_pair(dest, require_controls=False)
    assert qc["passed"] and qc["aa_diff_px"] is None and qc["changed_px"] == 200
    bundles = [FrameBundle.from_dict(row) for row in frame_bundles(dest)]
    assert len(bundles) == 48 and all(f.sequence_id == seq.sequence_id for f in bundles)
    assert public_record_allowed(json.loads((dest / "manifest.json").read_text()))
    rows = list(prod_4d.load_evaluation(tmp_path / "out"))
    predictions = [[{"score": 0.95, "label": "car", "bbox": [40, 20, 50, 30]}]] * 48
    results = evaluate_pairs(rows, MockDetector(predictions))
    assert results["overall"]["counts"]["joint"] == 1
    assert results["pairs"][0]["delta_t_vis"] == pytest.approx(0.2)
    assert results["pairs"][0]["delta_lag"] == 0
    result_path = tmp_path / "evaluation.json"
    monkeypatch.setattr(prod_4d, "FCOSDetector", lambda *args: MockDetector(predictions))
    invocation = runner.invoke(
        app, ["sequence-eval", str(tmp_path / "out"), "weights", str(result_path)]
    )
    assert invocation.exit_code == 0, invocation.output
    assert json.loads(result_path.read_text()) == results
    rows[0]["B"]["t_vis"] = None
    results = evaluate_pairs(rows, MockDetector(predictions))
    assert results["overall"] is None and not results["pairs"]
    right = results["without_paired_onset"][0]["B"]
    assert right["t_det"] is right["lag"] is right["recall_05s"] is None
    assert len(right["hit_times_s"]) == 16
    path = dest / "tracks.json"
    data = json.loads(path.read_text())
    data[0]["parent_clip_id"] = "different"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="parent"):
        list(prod_4d.load_evaluation(tmp_path / "out"))
    path = dest / "qc.json"
    path.write_text(json.dumps({**qc, "passed": False}))
    with pytest.raises(ValueError, match="rank output"):
        prod_4d.render(config, merge=True)


def test_rights_and_digest_gate(tmp_path):
    seq, pair, manifest = _inputs(tmp_path)
    _, light = checked_light(manifest, "sky")
    for sequence, intervention in generate_fixtures():
        spec = procedural_replay(sequence, intervention, light)
        assert public_record_allowed(spec["lineage"])
        assert len(prepare_pair(spec["sequence"], spec["intervention"])["frames"]) == 24
    with pytest.raises(ValueError, match="denied"):
        export_lineage(seq, pair, replace(light, domain="private_restricted"))
    with pytest.raises(ValueError, match="denied"):
        export_lineage(replace(seq, lineage={"ancestor": {"export_allowed": False}}), pair, light)
    with pytest.raises(ValueError, match="frozen"):
        export_lineage(seq, replace(pair, frozen_digest="0" * 64), light)
    (tmp_path / "light.hdr").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        checked_light(manifest, "sky")


def test_cost_balanced_disjoint_slots():
    pairs = [replace(fixture_straight_overtake()[1], pair_id=str(i)) for i in range(7)]
    slots = prod_4d.assign(pairs, 4, {"0"})
    assert [len(group) for group in slots] == [1, 2, 2, 2]
    assert sorted(p.pair_id for slot in slots for p in slot) == list(map(str, range(7)))
    with pytest.raises(ValueError):
        prod_4d.assign(pairs + pairs, 4, set())


@pytest.mark.parametrize("command", ["sequence-ingest", "sequence-render", "sequence-eval"])
def test_cli_sequence_help(command):
    assert CliRunner().invoke(app, [command, "--help"]).exit_code == 0
