"""CPU-only paired geometry, export and CLI integration checks."""

import json
import subprocess
import sys
from itertools import product

import numpy as np
import pytest
from typer.testing import CliRunner

from meshforge.cli import app
from meshforge.eval import gen3d_lora_bench as bench
from meshforge.eval import round2_diagnosis
from meshforge.eval.gen3d_replay import ARMS, CONTRASTS
from meshforge.eval.replay import read_items, recompute_summary_from_items, write_items


@pytest.mark.parametrize(
    "command", ["eval-calibrate", "eval-gen3d-lora", "eval-round2", "eval-replay"]
)
def test_commands_have_help(command):
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    if command == "eval-gen3d-lora":
        assert all(key in result.output for key in ("--noises", "--seeds", "--shards", "seal"))


def test_calibration_cli_rejects_unsealed_data(tmp_path):
    items = tmp_path / "empty.jsonl"
    items.write_text("{}\n")
    for command in ("eval-calibrate", "eval-replay"):
        bad = CliRunner().invoke(app, [command, str(items)])
        assert bad.exit_code == 1
        assert "Error" in bad.output
        assert CliRunner().invoke(app, [command, str(items), "--output", str(items)]).exit_code == 1
    assert items.read_text() == "{}\n"


def test_round2_cli_keeps_lock_and_records_separate(tmp_path, monkeypatch):
    lock, data, output = [tmp_path / k for k in ("lock.json", "items.jsonl", "summary.json")]
    lock.write_text('{"study": 123}')
    data.write_text('{"scan":1}\n{"scan":2}\n')
    monkeypatch.setattr(
        round2_diagnosis, "replay", lambda design, items: {"design": design, "items": list(items)}
    )
    result = CliRunner().invoke(app, ["eval-round2", str(lock), str(data), "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text()) == {
        "design": {"study": 123},
        "items": [{"scan": 1}, {"scan": 2}],
    }


def test_sparse_shards_checked_before_replacing_log(tmp_path):
    ids = ["z", "a", "c", "b", "e"]
    bench._write(tmp_path / "manifests/GSO.jsonl", [{"asset_id": k} for k in ids])
    d = tmp_path / "outputs/GSO/Base-17"
    args = {"seed": 17, "noises": [0, 1], "limit": 5, "shards": 3}
    for i in range(3):
        bench._write(
            bench._export_log(d, i, 3),
            [
                {"asset_id": s, "seed": 17, "arm": "Base", "noise": n}
                for s in reversed(ids[i::3])
                for n in (1, 0)
            ],
        )
    assert bench.merge_exports(tmp_path, "Base", **args) == 10
    target = d / "exports.jsonl"
    expected = list(product(ids, [0, 1]))
    assert [(x["asset_id"], x["noise"]) for x in bench._jsonl(target)] == expected
    original = target.read_bytes()
    bench._write(bench._export_log(d, 0, 3), bench._jsonl(bench._export_log(d, 1, 3)))
    with pytest.raises(ValueError, match="incomplete"):
        bench.merge_exports(tmp_path, "Base", **args)
    assert target.read_bytes() == original
    with pytest.raises(ValueError, match="shard"):
        bench._export_log(d, 3, 3)


def test_detail_proxy_separates_normal_variation_from_winding():
    points = np.arange(30).reshape(10, 3) * 1e-5
    normals = np.tile([0.0, 0.0, 1.0], (10, 1))
    normals[::2] *= -1
    assert not bench._detail_mask(points, normals, 1).any()
    normals[:5] = [1, 0, 0]
    assert bench._detail_mask(points, normals, 1).all()
    assert not bench._detail_mask(points * 1000, normals, 1).any()


def _surface(f, thin):
    return {
        "f2": f,
        "f1": f / 2,
        "precision2": f,
        "recall2": f,
        "precision1": f / 2,
        "recall1": f / 2,
        "chamfer_diag": 1 - f,
        "normal_consistency": 0.7,
        "back_fraction": 0.4,
        "front_fraction": 0.6,
        "back_recall2": f,
        "front_recall2": f,
        "thin_fraction": thin,
        "thin_recall2": f if thin else None,
        "detail_fraction": 0.3,
        "detail_recall2": f,
        "faces": 50,
        "components": 2,
        "floaters": 1,
        "has_floaters": True,
        "floater_area_fraction": 0.005,
        "edge_manifold": False,
        "vertex_manifold": False,
        "watertight": False,
        "intersecting_faces": 2,
        "self_intersecting": True,
        "self_intersection_ratio": 0.04,
    }


@pytest.fixture
def sealed(tmp_path):
    ids = ["secret-scan-z", "secret-scan-a", "secret-scan-m"]
    bench._write(tmp_path / "manifests/GSO.jsonl", [{"asset_id": k} for k in ids])
    (tmp_path / "alignment.json").write_text(
        json.dumps({"dev_ids": ["dev"], "rotation": np.eye(3).tolist()})
    )
    for a in ARMS:
        for seed in [17] if a == "Base" else [17, 42, 73]:
            exports, scores, aux = [], [], []
            for i, noise in product(range(len(ids)), (0, 1)):
                common = {"asset_id": ids[i], "arm": a, "seed": seed, "noise": noise}
                timing = {"seconds": 2.0, "peak_gib": 4.0, "reserved_gib": 6.0}
                if a == "S" and i == 0 and seed == 17 and noise == 1:
                    exports.append({**common, **timing, "failure": "Empty"})
                    scores.append({**common, "success": False, "failure": "Empty", "f2": 0.0})
                    continue
                f = 0.4 + 0.01 * noise + 0.02 * i + 0.001 * seed + 0.05 * ARMS.index(a)
                exports.append({**common, **timing, "sha256": "e" * 64, "path": "private-mesh.ply"})
                native = _surface(f, i / 4)
                scores.append(
                    {**common, "success": True, "native": native, "post": native, "f2": f}
                )
                aux.append({**common, "auxiliary": {"uni3d_i": 0.3}})
            folder = tmp_path / "outputs/GSO" / f"{a}-{seed}"
            for name, data in (("scores", scores), ("exports", exports), ("auxiliary", aux)):
                bench._write(folder / f"{name}.jsonl", reversed(data))
    items = tmp_path / "predictions.jsonl"
    args = [
        "eval-gen3d-lora",
        "seal",
        "--run",
        str(tmp_path),
        "--items",
        str(items),
        "--limit",
        "3",
        "--noises",
        "0",
        "1",
        "--seeds",
        "17",
        "42",
        "73",
        "--draws",
        "1000",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    return items


def test_geometry_replays_raw_logs_with_single_frozen_base(sealed):
    assert "secret-scan" not in sealed.read_text() and "private-mesh" not in sealed.read_text()
    manifest, rows = read_items(sealed)
    assert len(rows) == 60 and manifest.expected_counts["failed"] == 1
    assert sum(r.seed is None for r in rows) == 6
    result = recompute_summary_from_items(sealed)
    assert result == recompute_summary_from_items(reversed(rows), manifest)
    assert result["counts"]["uni3d_i"] == 59
    assert result["counts"]["uni3d_t"] == 0
    assert result["arms"]["Base"]["n"] == 6
    assert result["arms"]["S"]["n"] == 18
    assert result["arms"]["S"]["f2"] == pytest.approx(result["arms"]["S"]["f2_success"] * 17 / 18)
    expected = bench.aggregate(sealed.parent, seeds=[17, 42, 73], draws=1000)
    assert tuple(result["comparisons"]) == CONTRASTS
    for name, diff in result["comparisons"].items():
        other = expected["comparisons"][name]
        assert diff["draws"] == 1000 and diff["scans"] == 3
        for metric in ("f2", "failure_rate"):
            assert diff[metric] == other[metric]
            for seed in ("17", "42", "73"):
                assert diff["by_seed"][seed][metric] == other["by_seed"][seed][metric]
    assert result["comparisons"]["S-R"]["conditional"]["native_f2_success_pp"]["scans"] == 2
    assert result["comparisons"]["S-R"]["conditional"]["native_thin_recall2_pp"]["scans"] == 2
    summary = sealed.with_suffix(".json")
    call = CliRunner().invoke(app, ["eval-replay", str(sealed), "--output", str(summary)])
    assert call.exit_code == 0
    assert (
        summary.read_text() == json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    assert CliRunner().invoke(app, ["eval-calibrate", str(sealed)]).exit_code == 1


def test_geometry_module_replay_matches_cli_bytes(sealed):
    output = sealed.with_suffix(".json")
    result = CliRunner().invoke(app, ["eval-replay", str(sealed), "--output", str(output)])
    assert result.exit_code == 0, result.output
    module = subprocess.run(
        [sys.executable, "-m", "meshforge.eval.replay", str(sealed)],
        check=True,
        capture_output=True,
    )
    assert module.stdout == output.read_bytes()


def test_geometry_rejects_crossed_masks_and_unpaired_schedules(sealed):
    manifest, rows = read_items(sealed)
    with pytest.raises(ValueError, match="incomplete"):
        write_items(sealed, manifest, rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        write_items(sealed, manifest, [*rows, rows[0]])
    lines = sealed.read_text().splitlines()
    changed = json.loads(lines[1])
    for key in ("native", "post"):
        changed[key]["detail_fraction"] = 0.8
    lines[1] = json.dumps(changed)
    sealed.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="GT mask"):
        read_items(sealed)


def test_resume_verifies_export_prefix_and_keeps_failed_trials(tmp_path):
    rows = [{"asset_id": "x", "sha256": "input"}]
    log = tmp_path / "exports.jsonl"
    assert not bench._export_prefix(log, rows, "Base", 17, [0, 1])
    path = tmp_path / "input-0.ply"
    path.write_bytes(b"mesh")
    key = {"asset_id": "x", "arm": "Base", "seed": 17}
    records = [
        {**key, "noise": 0, "path": str(path), "sha256": bench._digest(path)},
        {**key, "noise": 1, "failure": "OutOfMemoryError"},
    ]
    bench._write(log, records)
    assert bench._export_prefix(log, rows, "Base", 17, [0, 1]) == records
    with pytest.raises(ValueError, match="prefix"):
        bench._export_prefix(log, rows, "S", 17, [0, 1])
    with pytest.raises(ValueError, match="prefix"):
        bench._export_prefix(log, rows, "Base", 17, [1, 0])
    with pytest.raises(ValueError, match="exceeds"):
        bench._export_prefix(log, rows, "Base", 17, [0])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        bench._export_prefix(log, rows, "Base", 17, [0, 1])
