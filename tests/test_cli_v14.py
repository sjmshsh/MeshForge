"""Local end-to-end checks for the three coding workflows."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from meshforge.cli import app
from meshforge.coding_ops import reference_operator
from meshforge.coding_ops.cluster_miner import REPEATED
from meshforge.curation.recipe_search import METRICS, REAL, SYNTHETIC


def test_shadow_command_saves_only_a_verified_branch(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.faces = np.vstack([mesh.faces, mesh.faces[0]])
    source = tmp_path / "input.glb"
    original = mesh.export(file_type="glb")
    source.write_bytes(original)
    args = ["coding-op", str(source), "-o", str(tmp_path / "branches")]
    rule = tmp_path / "spec.json"
    rule.write_text(json.dumps(asdict(reference_operator(REPEATED))))
    result = CliRunner().invoke(app, [*args, "--spec", str(rule)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["mode"] == "shadow" and report["decision"]["changed"], report
    assert report["decision"]["metrics"]["removed_faces"] == 1
    assert source.read_bytes() == original and Path(report["candidate"]).is_file()
    result = CliRunner().invoke(app, [*args, "--rule", "repeated", "--negative-control"])
    report = json.loads(result.stdout)
    assert report["candidate"] is None and report["decision"]["rolled_back"]


def test_parametric_command_exports_linked_poses(tmp_path):
    args = ["parametric-family", "floor_cabinet", "--seed", "17", "-o", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["validation"]["passed"] and Path(report["manifest"]).exists()
    assert len(json.loads(Path(report["rig"]).read_text())["cameras"]) == 2
    assert set(report["poses"]) == {"closed", "half_open", "full_open"}
    for path in report["poses"].values():
        assert Path(path).read_bytes().startswith(b"glTF")
        assert Path(path).with_name("face_part_ids.npy").exists()
    assert CliRunner().invoke(app, args).exit_code == 1


def test_recipe_command_trains_freezes_and_replays_without_tensors(tmp_path):
    torch = pytest.importorskip("torch")
    cache = tmp_path / "features"
    cache.mkdir()
    rng = torch.Generator().manual_seed(88)
    features = {}

    def rows(prefix, split):
        result = []
        for i in range(4):
            uid = f"{prefix}{i}"
            bundle = {
                "key": uid,
                "caption": uid,
                "image": torch.rand(8, generator=rng),
                "text": torch.rand(8, generator=rng),
                "depth": torch.ones(4, 6, 6),
                "normal": torch.ones(4, 3, 6, 6),
                "features": [torch.rand(4, 3, 4, 4, generator=rng)],
            }
            path = cache / f"{uid}.pt"
            torch.save(bundle, path)
            features[uid] = {
                "key": uid,
                "caption": uid,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            row = {"asset_id": uid, "family_id": uid, "lineage_id": uid, "split": split}
            if split == "dev_train":
                row.update(category="cabinet", source=REAL if i < 2 else SYNTHETIC[i - 2])
                row.update(dict.fromkeys(METRICS, 0.8))
            else:
                row["hard"] = i == 0
            result.append(row)
        return result

    study = {
        "dev_train": rows("train", "dev_train"),
        "dev_val": rows("val", "dev_val"),
        "locked_test_galleries": {g: rows(g, "locked_test") for g in ("one", "two")},
        "features": features,
        "steps": 1,
        "batch_size": 10,
        "trials": 1,
    }
    spec = tmp_path / "study.json"
    spec.write_text(json.dumps(study))
    args = ["recipe-search", str(spec), "-o", str(tmp_path / "out")]
    result = CliRunner().invoke(app, [*args, "--cache", str(cache)])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert len(report["winners"]) == 4
    again = CliRunner().invoke(app, [*args, "--replay", report["history_sha256"]])
    assert again.exit_code == 0 and json.loads(again.stdout) == report, again.output
    assert CliRunner().invoke(app, [*args, "--replay", "0" * 64]).exit_code == 1
    features["one0"]["asset_id"] = "train0"
    spec.write_text(json.dumps(study))
    assert CliRunner().invoke(app, [*args, "--replay", report["history_sha256"]]).exit_code == 1
