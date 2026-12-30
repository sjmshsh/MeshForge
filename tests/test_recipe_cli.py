from __future__ import annotations

import gzip
import json
import struct
import subprocess
from pathlib import Path
from threading import Barrier

import pytest
import yaml
from typer.testing import CliRunner

from meshforge import cli, cluster
from meshforge.cluster import ClusterConfig, aggregate_reports, load_cluster_config, split_shards
from meshforge.contracts import AssetRecord, AuditReport
from meshforge.data import objaverse_fetch
from meshforge.ops import BaseOp, base, register_op
from meshforge.recipe import (
    FusionPlanner,
    Recipe,
    load_builtin_operators,
    load_recipe,
    read_manifest,
    run_recipe,
    write_manifest,
)


@pytest.fixture()
def registry(monkeypatch):
    load_builtin_operators()
    monkeypatch.setattr(base, "_OP_REGISTRY", base._OP_REGISTRY.copy())
    return register_op


@pytest.fixture()
def runner():
    return CliRunner()


def _yaml(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _records(count):
    return [AssetRecord(asset_id=str(i), mesh_path=f"/meshes/{i}.glb") for i in range(count)]


def test_load_yaml_forms_and_topology(tmp_path):
    path = _yaml(
        tmp_path / "recipe.yaml",
        {
            "project": "demo",
            "num_gpus": 2,
            "workers_per_gpu": 3,
            "pipeline": [
                {"mock_load": {"bounds": [1, 2]}},
                {"op": "mock_load", "id": "reload", "depends_on": ["mock_load"]},
            ],
            "gap_synthesis": {"enabled": False, "min_samples_per_category": 9},
        },
    )
    recipe = load_recipe(path)
    assert Recipe.from_yaml(path) == recipe
    assert [step.key for step in recipe.pipeline] == ["mock_load", "reload"]
    assert recipe.pipeline[0].config == {"bounds": [1, 2]}
    assert recipe.gap_synthesis.min_samples_per_category == 9
    assert recipe.num_gpus == 2 and recipe.workers_per_gpu == 3


@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ([], "at least 1 item"),
        ([{"op": "first", "enabled": False}], "enabled step"),
        ([{"op": "first"}, {"op": "first"}], "duplicate pipeline step IDs"),
        ([{"op": "first", "depends_on": ["later"]}, {"op": "later"}], "earlier enabled steps"),
        ([{"op": "off", "enabled": False}, {"op": "on", "depends_on": ["off"]}], "earlier enabled"),
        ([{"op": "first", "depends_on": ["first"]}], "earlier enabled"),
    ],
)
def test_rejects_invalid_topology(pipeline, message):
    with pytest.raises(ValueError, match=message):
        Recipe.model_validate({"pipeline": pipeline})


def test_unknown_operator_fails_plan():
    recipe = Recipe.model_validate({"pipeline": [{"op": "unregistered_test_op"}]})
    with pytest.raises(KeyError, match="unregistered_test_op"):
        FusionPlanner(recipe).plan()


def test_fuses_only_consecutive_enabled_blender_operations(registry):
    @registry("test_blender")
    class Blender(BaseOp):
        supports_blender_fusion = True

        def process(self, record):
            return record

    @registry("test_plain")
    class Plain(Blender):
        supports_blender_fusion = False

    recipe = Recipe.model_validate(
        {
            "pipeline": [
                {"op": "test_blender", "id": "one"},
                {"op": "test_plain", "id": "off", "enabled": False},
                {"op": "test_blender", "id": "two"},
                {"op": "test_plain"},
                {"op": "test_blender", "id": "three"},
            ]
        }
    )
    groups = FusionPlanner(recipe).plan()
    assert [[step.key for step in group.steps] for group in groups] == [
        ["one", "two"],
        ["test_plain"],
        ["three"],
    ]
    assert [(group.blender, group.fused) for group in groups] == [
        (True, True),
        (False, False),
        (True, False),
    ]
    disabled = recipe.model_copy(update={"blender_op_fusion": False})
    assert all(not group.fused for group in FusionPlanner(disabled).plan())


def test_fusion_protocol_and_cleanup(registry, tmp_path):
    events = []

    @registry("test_fusion")
    class Fused(BaseOp):
        supports_blender_fusion = True

        def process(self, record):
            raise AssertionError("fused calls should go through the batch protocol")

        def process_fused(self, records, following):
            events.append((self.config["step"], [op.config["step"] for op in following]))
            events.append(self.config["gpu_ids"])
            return records

        def close(self):
            events.append(f"closed-{self.config['step']}")

    recipe = Recipe.model_validate(
        {
            "pipeline": [
                {"op": "test_fusion", "id": "one", "config": {"step": 1}},
                {"op": "test_fusion", "id": "two", "config": {"step": 2}},
            ]
        }
    )
    assert run_recipe(recipe, _records(1), output_dir=tmp_path, gpu_ids=[3]) == _records(1)
    assert events == [(1, [2]), [3], "closed-2", "closed-1"]


def test_builtin_fusion_executes_the_combined_operator(registry, tmp_path):
    calls = []

    class Blender(BaseOp):
        supports_blender_fusion = True

        def process(self, record):
            calls.append((self.op_name, self.config))
            return record

    for name, module in (
        ("mesh_audit", "audit"),
        ("mesh_repair_l1", "repair"),
        ("blender_render_fused", "render_pool"),
    ):
        registry(name)(type(module, (Blender,), {"__module__": f"meshforge.ops.{module}"}))
    recipe = Recipe.model_validate(
        {
            "pipeline": [
                {"mesh_audit": {"min_faces": 75}},
                {"mesh_repair_l1": {"preserve_textures": True}},
                {"blender_render_fused": {"num_views": 4}},
            ]
        }
    )
    run_recipe(recipe, _records(1), output_dir=tmp_path, gpu_ids=[])
    assert [name for name, _ in calls] == ["blender_render_fused"]
    config = calls[0][1]
    assert (config["min_faces"], config["preserve_textures"], config["num_views"]) == (75, True, 4)
    assert config["backend"] == "CPU"


def test_resume_failed_stage_and_reject_changed_inputs(registry, tmp_path):
    calls = []

    @registry("test_checkpoint_first")
    class First(BaseOp):
        def process(self, record):
            calls.append(self.op_name)
            record.tags.append("first")
            return record

    @registry("test_checkpoint_second")
    class Second(BaseOp):
        failing = True

        def process(self, record):
            calls.append(self.op_name)
            record.tags.append("second")
            if self.failing:
                raise RuntimeError("test interruption")
            return record

    recipe = Recipe.model_validate(
        {
            "pipeline": [
                {"op": "test_checkpoint_first"},
                {"op": "test_checkpoint_second"},
            ]
        }
    )
    with pytest.raises(RuntimeError, match="test interruption"):
        run_recipe(recipe, _records(1), output_dir=tmp_path)
    assert not (tmp_path / "report.jsonl").exists()
    checkpoint = json.loads((tmp_path / "checkpoint.json").read_text())
    assert checkpoint["next_stage"] == 1 and checkpoint["records"][0]["tags"] == ["first"]
    Second.failing = False
    assert run_recipe(recipe, _records(1), output_dir=tmp_path)[0].tags == ["first", "second"]
    assert run_recipe(recipe, _records(1), output_dir=tmp_path)[0].tags == ["first", "second"]
    assert calls == ["test_checkpoint_first", "test_checkpoint_second", "test_checkpoint_second"]
    with pytest.raises(ValueError, match="--no-resume"):
        run_recipe(recipe, _records(2), output_dir=tmp_path)
    assert len(run_recipe(recipe, _records(2), output_dir=tmp_path, resume=False)) == 2


def test_manifest_paths_and_validation(tmp_path):
    path = tmp_path / "manifest.jsonl"
    path.write_text('{"asset_id":"mesh","mesh_path":"raw/mesh.glb"}\n\n', encoding="utf-8")
    assert read_manifest(path)[0].mesh_path == str(tmp_path / "raw" / "mesh.glb")
    path.write_text('{"asset_id":"mesh","mesh_path":"a"}\ninvalid\n', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest.jsonl:2"):
        read_manifest(path)
    write_manifest(path, _records(1) * 2)
    with pytest.raises(ValueError, match="duplicate asset ID"):
        read_manifest(path)


def test_cluster_config_and_balanced_split(tmp_path):
    config = load_cluster_config(
        _yaml(
            tmp_path / "cluster.yaml",
            {
                "shared_root": "/shared/meshes",
                "ssh_options": '-o "ProxyCommand=proxy --host %h"',
                "nodes": [{"host": "render-a", "gpus": [1, 3]}, {"host": "render-b", "gpus": [0]}],
            },
        )
    )
    assert config.ssh_options == ["-o", "ProxyCommand=proxy --host %h"]
    shards = split_shards(_records(7), 3)
    assert [len(shard) for shard in shards] == [3, 2, 2]
    assert [record for shard in shards for record in shard] == _records(7)
    assert [len(shard) for shard in split_shards(_records(1), 3)] == [1, 0, 0]
    with pytest.raises(ValueError, match="positive"):
        split_shards([], 0)
    with pytest.raises(ValueError, match="distinct hosts"):
        ClusterConfig(shared_root="/shared", nodes=[{"host": "same"}, {"host": "same"}])
    with pytest.raises(ValueError, match="GPU IDs must be unique"):
        ClusterConfig(shared_root="/shared", nodes=[{"host": "node", "gpus": [0, 0]}])


def test_aggregate_jsonl_and_parquet(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    records = _records(3)
    records[1].extra = {"heterogeneous": [True, {"x": 1}]}
    records[2].extra = {"heterogeneous": "string"}
    records[2].audit = AuditReport(face_count=17)
    shards = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    write_manifest(shards[0], records[:2])
    write_manifest(shards[1], records[2:])
    jsonl, parquet = aggregate_reports(shards, tmp_path / "merged")
    assert read_manifest(jsonl) == records
    rows = pq.read_table(parquet).to_pylist()
    assert [row["asset_id"] for row in rows] == ["0", "1", "2"]
    assert rows[2]["audit"]["face_count"] == 17
    assert json.loads(rows[1]["extra"]) == records[1].extra


def test_concurrent_shard_launch_and_failure(tmp_path, monkeypatch):
    config = ClusterConfig(
        shared_root=tmp_path,
        blender_bin="/tools/blender tool",
        nodes=[
            {"host": "one", "gpus": [1, 2], "workers_per_gpu": 3},
            {"host": "two", "gpus": [0], "vlm_port": 8120},
        ],
    )
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, _records(3))
    recipe = Recipe.model_validate({"project": "demo", "pipeline": [{"op": "test_mock"}]})
    barrier = Barrier(2)
    seen = {}
    failing = set()

    def ssh(config, node, args, *, data=None):
        barrier.wait(timeout=5)
        seen[node.host] = args
        if node.host in failing:
            raise RuntimeError("expected worker failure")
        source = Path(args[args.index("--manifest") + 1])
        destination = Path(args[args.index("--output-dir") + 1])
        write_manifest(destination / "report.jsonl", read_manifest(source))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cluster, "_ssh", ssh)
    jsonl, parquet = cluster.launch_shards(config, recipe, manifest, parquet=False, resume=False)
    assert read_manifest(jsonl) == _records(3) and parquet is None
    assert "CUDA_VISIBLE_DEVICES=1,2" in seen["one"]
    assert seen["one"].count("--gpu") == 2
    assert "--no-resume" in seen["one"]
    assert "/tools/blender tool" in seen["one"]
    assert "8120" in seen["two"]
    failing.add("two")
    with pytest.raises(RuntimeError, match="expected worker failure"):
        cluster.launch_shards(config, recipe, manifest, parquet=False)


def test_shard_launch_with_unmounted_storage(tmp_path, monkeypatch):
    remote = tmp_path / "remote-only"
    config = ClusterConfig(shared_root=remote, nodes=[{"host": "worker"}])
    recipe = Recipe.model_validate({"pipeline": [{"op": "mock"}]})
    source = remote / "assets" / "manifest.jsonl"
    calls = []
    staged = {}

    def ssh(config, node, args, *, data=None):
        calls.append(args)
        output = ""
        if args[0] == "cat":
            assert args[-1] == str(source)
            output = AssetRecord(asset_id="asset-0", mesh_path="raw.glb").model_dump_json()
        elif args[0] == config.python_bin:
            staged[Path(args[-1]).suffix] = data
        elif "--manifest" in args:
            assert "--cpu" in args
        else:
            assert args[args.index("-c", 3) + 1] == cluster._AGGREGATE
            assert args[-1].endswith("/shard-0000/report.jsonl")
        return subprocess.CompletedProcess(args, 0, output, "")

    monkeypatch.setattr(cluster, "_ssh", ssh)
    jsonl, parquet = cluster.launch_shards(config, recipe, source)
    assert jsonl == remote / "runs" / "meshforge" / "report.jsonl"
    assert parquet == jsonl.with_suffix(".parquet")
    assert len(calls) == 5
    assert json.loads(staged[".jsonl"])["mesh_path"] == str(source.parent / "raw.glb")
    assert yaml.safe_load(staged[".yaml"])["pipeline"][0]["op"] == "mock"


def test_cli_plan_run_audit_and_stats(tmp_path, registry, runner):
    @registry("mesh_audit")
    class MockAudit(BaseOp):
        def process(self, record):
            record.audit = AuditReport(defects=["non_manifold"])
            return record

    recipe = _yaml(tmp_path / "recipe.yaml", {"pipeline": [{"op": "mesh_audit"}]})
    manifest = tmp_path / "input.jsonl"
    write_manifest(manifest, _records(2))
    result = runner.invoke(cli.app, ["plan", "--recipe", str(recipe)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["stages"][0]["steps"] == ["mesh_audit"]
    root = tmp_path / "report"
    result = runner.invoke(
        cli.app,
        [
            "run",
            "-r",
            str(recipe),
            "-m",
            str(manifest),
            "-o",
            str(root),
            "--cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(cli.app, ["stats", str(root / "report.jsonl")])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["defects"] == {"non_manifold": 2}
    mesh = tmp_path / "sample.glb"
    mesh.touch()
    result = runner.invoke(cli.app, ["audit", str(mesh), "-o", str(tmp_path / "audit")])
    assert result.exit_code == 0, result.output
    assert read_manifest(tmp_path / "audit" / "report.jsonl")[0].asset_id == "sample.glb"


def test_cli_doctor_and_bad_recipe(tmp_path, runner, monkeypatch):
    monkeypatch.setattr(
        cli, "_probe", lambda args: "Blender 4.5.18" if "--version" in args else None
    )
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda package: "1")
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["blender"] == "Blender 4.5.18"
    monkeypatch.setattr(cli, "_probe", lambda args: None)
    assert runner.invoke(cli.app, ["doctor"]).exit_code == 1
    recipe = _yaml(tmp_path / "unknown.yaml", {"pipeline": [{"op": "unknown_demo_op"}]})
    result = runner.invoke(cli.app, ["plan", "-r", str(recipe)])
    assert result.exit_code == 1 and "unknown_demo_op" in result.output


def test_cli_shard_launch_defaults(tmp_path, runner, monkeypatch):
    recipe = _yaml(tmp_path / "recipe.yaml", {"pipeline": [{"op": "mock_op"}]})
    config = _yaml(
        tmp_path / "cluster.local.yaml",
        {
            "shared_root": str(tmp_path),
            "nodes": [{"host": "worker-node"}],
        },
    )

    def launch(spec, recipe, manifest, **kwargs):
        assert spec.nodes[0].host == "worker-node"
        assert kwargs["role"] == "render" and not kwargs["parquet"]
        return tmp_path / "report.jsonl", None

    monkeypatch.setattr(cli, "launch_shards", launch)
    result = runner.invoke(
        cli.app,
        [
            "shard-launch",
            "-r",
            str(recipe),
            "-m",
            "manifest.jsonl",
            "-c",
            str(config),
            "--role",
            "render",
            "--no-parquet",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["parquet"] is None


def test_objaverse_license_filter_attribution_and_resume(tmp_path, monkeypatch):
    uids = [character * 32 for character in "012"]
    paths = {uid: f"glbs/000-000/{uid}.glb" for uid in uids}
    metadata = {
        uid: {"license": code, "name": "Sample", "user": {"displayName": "Creator"}}
        for uid, code in zip(uids, ("by", "by-nc", "cc0"), strict=True)
    }
    glb = struct.pack("<4sIIII", b"glTF", 2, 20, 0, 0x4E4F534A)
    requests = []

    def download(url, destination, check, max_bytes=None):
        path = url.split("/resolve/main/")[-1]
        requests.append(path)
        if path.endswith(".gz"):
            body = paths if path.startswith("object-paths") else metadata
            destination.write_bytes(gzip.compress(json.dumps(body).encode()))
        else:
            destination.write_bytes(glb)
        check(destination)

    monkeypatch.setattr(objaverse_fetch, "_download", download)
    manifest = objaverse_fetch.fetch_objaverse(tmp_path, 2, workers=2)
    records = read_manifest(manifest)
    assert {record.asset_id for record in records} == {uids[0], uids[2]}
    assert {record.license for record in records} == {"CC-BY-4.0", "CC0-1.0"}
    assert all(record.extra["creator"] == "Creator" for record in records)
    assert paths[uids[1]] not in requests
    requests.clear()
    assert objaverse_fetch.fetch_objaverse(tmp_path, 2) == manifest
    assert not requests
    damaged = records[0]
    Path(damaged.mesh_path).write_bytes(b"partial")
    objaverse_fetch.fetch_objaverse(tmp_path, 2)
    assert requests == [paths[damaged.asset_id]]
