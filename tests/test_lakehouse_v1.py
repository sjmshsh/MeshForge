"""Offline regression tests for v1 ingestion, fault isolation and curation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meshforge import lakehouse
from meshforge.contracts import (
    AlignmentMetrics,
    AnnotationRecord,
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
)
from meshforge.curation import build_lineage_splits, plan_hard_mining, plan_mixture_sweep
from meshforge.curation.mixture import SYNTHETIC
from meshforge.data import multisource_fetch as fetch
from meshforge.lakehouse import FaultTolerantShardRunner, MeshForgeLakehouse, balanced_shards
from meshforge.recipe import read_manifest, write_manifest


def _record(key, **values):
    return AssetRecord(asset_id=str(key), mesh_path=f"{key}.glb", **values)


def _process(record):
    if record.asset_id == "timeout":
        time.sleep(60)
    if record.asset_id == "oom":
        raise MemoryError("out of memory")
    if record.asset_id == "exit":
        os._exit(9)
    if record.asset_id == "broken":
        raise ValueError("invalid GLB")
    record.extra["processed"] = True
    return record


def _never_process(record):
    raise AssertionError("resume dispatched a finished asset")


def test_old_and_new_records_are_roundtrippable():
    old = {"asset_id": "x", "mesh_path": "item.glb", "extra": {"nested": [1, False]}}
    record = AssetRecord.from_dict(old)
    assert record.source_format == "glb" and record.dataset_source == "unknown"
    assert record.mining_round == 0 and record.aesthetic_score is None
    assert record.watertight_bake == {} and record.repr_paths == {}
    assert AssetRecord.from_dict(record.to_dict()) == record
    record.repr_paths["sdf"] = "grid.npz"
    assert not AssetRecord.from_dict(old).repr_paths
    for source in AssetSource:
        full = dict(
            old,
            source=source.value,
            source_format="obj",
            dataset_source="gso",
            watertight_bake={"success": True},
            part_segmentation={"parts": [1, 2]},
            trimodal_scores={"a": {"b": 1.2}},
            aesthetic_score=0.7,
            repr_paths={"mesh": "mesh.obj"},
            sim2real_tier="real",
            mining_round=2,
            lineage_parent_id="parent",
        )
        new = AssetRecord.from_dict(full)
        assert new.to_dict().items() >= full.items()
        assert AssetRecord.model_validate_json(json.dumps(new.to_dict())) == new


def test_lakehouse_upserts_query_and_integrity(tmp_path):
    path = tmp_path / "v1.glb"
    path.write_bytes(b"first")
    record = AssetRecord(
        asset_id="a",
        mesh_path=str(path),
        dataset_source="gso",
        mining_round=2,
        source="real_salvaged",
        category_hint="other",
        annotation=AnnotationRecord(category="vase"),
        score=QualityScore(overall_score=0.87, accepted=True),
        extra={"key": [1, False]},
        part_segmentation={"parts": [2]},
    )
    other = _record("b", sha256="b" * 64, extra={"key": "str", "decision": "drop"})
    lake = MeshForgeLakehouse(tmp_path / "lake")
    old = lake.write([record, record, other])
    assert lake.verify() == 2
    assert lake.query(
        dataset_source="gso",
        mining_round=2,
        decision="accepted",
        category="vase",
        source=AssetSource.REAL_SALVAGED,
        min_quality_score=0.8,
        max_quality_score=0.9,
    ) == [record]
    assert lake.query(quality_score=0.87) == [record]
    assert lake.query(decision="drop", mining_round=0) == [other]
    assert not lake.query(min_quality_score=0.9)
    assert lake.summary()["mean_quality_score"] == 0.87
    assert lake.summary(dataset_source="gso")["total_bytes"] == 5
    assert lake.query_table().schema.metadata[b"schema_version"] == b"1.0.0"
    second = tmp_path / "v2.glb"
    second.write_bytes(b"second")
    revision = record.model_copy(update={"mesh_path": str(second)})
    record.part_segmentation = {"parts": "heterogeneous"}
    lake.write([record, revision])
    assert lake.verify() == 3
    assert len(lake.query(category="vase")) == 2
    assert (old / "index.jsonl").exists() and old != lake.snapshot
    lake.write([revision], replace=True)
    assert lake.verify(verify_content=True) == 1
    second.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        lake.verify(verify_content=True)
    lake.index_path.write_text("")
    with pytest.raises(ValueError):
        lake.verify()


def test_snapshot_survives_failed_index_publication(tmp_path, monkeypatch):
    lake = MeshForgeLakehouse(tmp_path)
    lake.write([])
    assert lake.summary()["total"] == 0
    before = lake.snapshot

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(lakehouse, "_lines", fail)
    with pytest.raises(OSError):
        lake.write([_record(1, sha256="c" * 64)])
    assert lake.snapshot == before and lake.verify() == 0


def test_balanced_plan_is_deterministic_and_validates_inputs():
    rows = [_record(i, file_bytes=size) for i, size in enumerate([10, 9, 8, 3, 2, 1])]
    plan = balanced_shards(rows, 3)
    assert plan == balanced_shards(reversed(rows), 3)
    assert [sum(r.file_bytes for r in s) for s in plan] == [11, 11, 11]
    with pytest.raises(ValueError, match="duplicate"):
        balanced_shards(rows + rows, 2)
    with pytest.raises(ValueError, match="finite"):
        balanced_shards(rows, 2, cost=lambda r: float("nan"))


def test_quarantine_oom_crash_timeout_resume_and_merge(tmp_path):
    rows = [
        _record(key, file_bytes=10 - i)
        for i, key in enumerate(["good", "broken", "oom", "exit", "timeout", "next"])
    ]
    runner = FaultTolerantShardRunner(tmp_path, 2, timeout_s=3, heartbeat_s=0.1)
    for rank in range(2):
        assert runner.run(rows, _process, shard_id=rank)["skipped"] == 0
    merged = runner.merge(rows)
    assert merged == {"total_in": 6, "succeeded": 2, "quarantined": 4}
    assert runner.run(rows, _never_process) == {**merged, "skipped": 6}
    assert [r.asset_id for r in read_manifest(tmp_path / "report.jsonl")] == ["good", "next"]
    errors = [json.loads(x) for x in (tmp_path / "quarantine.jsonl").read_text().splitlines()]
    assert [e["error_type"] for e in errors] == [
        "ValueError",
        "MemoryError",
        "WorkerExit",
        "TimeoutError",
    ]
    assert len(list(tmp_path.glob("shard-*/heartbeat.json"))) == 2
    with pytest.raises(ValueError, match="stale"):
        runner.run(rows[:-1], _process)
    path = tmp_path / "shard-0000" / "report.jsonl"
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ValueError, match="modified"):
        runner.merge(rows)


def test_interrupt_after_first_ticket_then_resume(tmp_path, monkeypatch):
    runner = FaultTolerantShardRunner(tmp_path)
    rows = [_record(i) for i in range(3)]
    write = lakehouse._dump

    def interrupted(path, data):
        if path.name == "heartbeat.json" and data["asset_id"] == "1":
            raise OSError("lost connection")
        write(path, data)

    with monkeypatch.context() as m:
        m.setattr(lakehouse, "_dump", interrupted)
        with pytest.raises(OSError, match="connection"):
            runner.run(rows, _process)
    with pytest.raises(ValueError, match="incomplete"):
        runner.merge(rows)
    assert runner.run(rows, _process) == {
        "total_in": 3,
        "succeeded": 3,
        "quarantined": 0,
        "skipped": 1,
    }


def _glb(number=0, mode=4):
    doc = {"meshes": [{"primitives": [{"mode": mode, "attributes": {"POSITION": 0}}]}]}
    data = json.dumps(doc).encode()
    data += b" " * (-len(data) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 32 + len(data), len(data), b"JSON")
        + data
        + struct.pack("<I4sI", 4, b"BIN\0", number)
    )


def test_ingest_objaverse_lvis_license_corruption_and_resume(tmp_path, monkeypatch):
    ids = [str(i) * 32 for i in range(1, 7)]
    paths = {uid: f"glbs/000-001/{uid}.glb" for uid in ids}
    labels = {"table": ids[:3], "hat": ids[3:]}
    metadata = {uid: {"uid": uid, "license": "by"} for uid in ids}
    metadata[ids[1]]["license"] = "by-nc"
    metadata[ids[4]]["license"] = "cc0"
    catalogs = {
        "object-paths.json.gz": paths,
        "lvis-annotations.json.gz": labels,
        "metadata/000-001.json.gz": metadata,
    }
    monkeypatch.setattr(fetch, "_catalog", lambda endpoint, cache, name: catalogs[name])
    calls = []

    def download(url, dest, verify, max_bytes):
        assert max_bytes == 64 * 1024**2
        calls.append(dest.stem)
        i = ids.index(dest.stem)
        dest.write_bytes(b"not-glb" if i == 2 else _glb(i, 0 if i == 5 else 4))
        verify(dest)

    monkeypatch.setattr(fetch, "_download", download)
    existing = tmp_path / f"{ids[0]}.glb"
    existing.write_bytes(_glb())
    manifest = tmp_path / "old.jsonl"
    write_manifest(
        manifest, [AssetRecord(asset_id=ids[0], mesh_path=existing.name, license="CC-BY-4.0")]
    )
    rows = fetch.fetch_objaverse(tmp_path, 3, reuse_manifest=manifest, workers=2)
    assert {row["asset_id"] for row in rows} == {ids[0], ids[3], ids[4]}
    assert ids[1] not in calls and ids[0] not in calls
    assert {row["license"] for row in rows} == {"CC-BY-4.0", "CC0-1.0"}
    assert {row["category_hint"] for row in rows} == {"table", "hat"}
    assert rows == fetch.fetch_objaverse(tmp_path, 3, reuse_manifest=manifest, workers=3)
    assert calls.count(ids[3]) == calls.count(ids[4]) == 1
    assert [r.sha256 for r in read_manifest(fetch._manifest(tmp_path / "out.jsonl", rows))] == [
        row["sha256"] for row in rows
    ]
    with pytest.raises(RuntimeError, match="Verified 3"):
        fetch.fetch_objaverse(tmp_path, 4, reuse_manifest=manifest, workers=1)
    with pytest.raises(ValueError, match="oversized"):
        fetch.verify_glb(existing, max_bytes=20)


def test_gso_only_allowed_named_files_and_real_license(tmp_path, monkeypatch):
    metadata = {
        "name": "Coffee_Mug",
        "owner": "GoogleResearch",
        "license_name": "Creative Commons Attribution 4.0 International",
        "license_url": "http://creativecommons.org/licenses/by/4.0/",
    }
    monkeypatch.setattr(
        fetch,
        "_json_cache",
        lambda *args: [
            {**metadata, "name": "unlicensed", "license_url": "https://example.org/"},
            {**metadata, "name": "../bad"},
            metadata,
        ],
    )
    image = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(image, format="PNG")
    mesh = b"# https://creativecommons.org/licenses/by/4.0/\nmtllib model.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"

    def download(url, dest, check, max_bytes):
        assert url.endswith("/Coffee_Mug.zip")
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("meshes/model.obj", mesh)
            z.writestr("meshes/model.mtl", b"map_Kd texture.png\n")
            z.writestr("materials/textures/texture.png", image.getvalue())
            z.writestr("../bad", b"ignored")
        check(dest)

    monkeypatch.setattr(fetch, "_download", download)
    rows = fetch.fetch_gso(tmp_path, 1)
    row = rows[0]
    assert row["license"] == "CC-BY-4.0" and row["source_format"] == "obj"
    assert row["sha256"] == hashlib.sha256(mesh).hexdigest()
    assert Path(row["mesh_path"]).with_name("texture.png").exists()
    assert not (tmp_path / "gso" / "bad").exists()
    with pytest.raises(RuntimeError, match="Verified 1"):
        fetch.fetch_gso(tmp_path, 2)


def test_hdri_stratified_checksum_and_atomic_manifest(tmp_path, monkeypatch):
    environments = {"a": "indoor", "b": "studio", "c": "outdoor"}
    data = {name: b"#?RADIANCE\n" + name.encode() for name in environments}

    def catalog(path, url):
        if "assets?" in url:
            return {
                k: {
                    "type": 0,
                    "category": "Studio/Photo" if v == "studio" else "Other",
                    "attributes": {"environment": v},
                }
                for k, v in environments.items()
            }
        key = url.split("/")[-1]
        return {
            "hdri": {
                "1k": {
                    "hdr": {
                        "url": "https://dl.polyhaven.org/" + key,
                        "md5": hashlib.md5(data[key]).hexdigest(),
                        "size": len(data[key]),
                    }
                }
            }
        }

    def download(url, dest, verify, limit):
        dest.write_bytes(data[url[-1]])
        verify(dest)

    monkeypatch.setattr(fetch, "_json_cache", catalog)
    monkeypatch.setattr(fetch, "_download", download)
    path = fetch.fetch_hdris(tmp_path, 3)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert {r["category_hint"] for r in rows} == set(environments.values())
    assert all(r["license"] == "CC0-1.0" for r in rows)
    before = path.read_bytes()
    data["a"] = b"not a radiance image"
    with pytest.raises(RuntimeError, match="Verified 2"):
        fetch.fetch_hdris(tmp_path, 3)
    assert path.read_bytes() == before


def _quality(key, category="head", **kw):
    return _record(
        key, category_hint=category, score=QualityScore(accepted=True, overall_score=0.9), **kw
    )


def test_lineage_splits_transitive_parents_hashes_and_cross_shard_embeddings(tmp_path):
    rows = [_quality(i, "head" if i < 140 else f"tail-{i}") for i in range(250)]
    rows[1].lineage_parent_id = "0"
    rows[2].alignment = AlignmentMetrics(duplicate_of="1", is_duplicate=True)
    rows[3].sha256 = rows[2].sha256 = "c" * 64
    rows[4].lineage_parent_id = rows[5].lineage_parent_id = "external"
    rows[5].source = AssetSource.AGENT_PCG
    rows[6].extra["duplicate_cluster_id"] = rows[7].extra["duplicate_cluster_id"] = "cluster"
    for i in (7, 8):
        dest = tmp_path / f"{i}.npy"
        np.save(dest, [1.0, 0.0, 0.0])
        rows[i].alignment = AlignmentMetrics(embedding_path=str(dest))
    rows[9].score.accepted = False
    kwargs = {"test_size": 100, "val_size": 20, "near_duplicate_pairs": [("3", "4")]}
    parts = build_lineage_splits(rows, output_dir=tmp_path, **kwargs)
    assert parts == build_lineage_splits(reversed(rows), **kwargs)
    assert len(parts["test"]) == 100 and len(parts["val"]) == 20
    assert "head" in {r.category_hint for r in parts["test"]}
    assert any(r.category_hint.startswith("tail") for r in parts["test"])
    membership = {r.asset_id: split for split, group in parts.items() for r in group}
    for family in (range(6), range(6, 9)):
        assert len({membership[str(i)] for i in family if str(i) in membership}) == 1
    assert rows[8].alignment.duplicate_of is None
    assert all(r.score.accepted and r.source not in SYNTHETIC for r in parts["test"] + parts["val"])
    assert len(read_manifest(tmp_path / "held_out_relatives.jsonl")) + len(membership) == len(rows)
    with pytest.raises(ValueError, match="independent"):
        build_lineage_splits(rows, test_size=240, val_size=10)


def test_equal_budget_sweep_and_validation_selected_ratio(tmp_path):
    rows = [
        _quality(i, watertight_bake={"success": True, "mesh_path": f"baked/{i}.glb"})
        for i in range(405)
    ]
    for i in range(200):
        source = sorted(SYNTHETIC, key=lambda s: s.value)[i % 3]
        rows.append(_quality(f"s{i}", source=source))
    arms = plan_mixture_sweep(
        rows, 400, output_dir=tmp_path, validation_errors={0: 0.4, 15: 0.1, 30: 0.2, 50: 0.3}
    )
    assert set(arms) == {
        "mix_0",
        "mix_15",
        "mix_30",
        "mix_50",
        "raw",
        "drop_only",
        "l1b_watertight_baked",
        "curated_salvaged",
        "meshforge_v1_full",
    }
    assert arms["meshforge_v1_full"] == arms["mix_15"]
    assert all(len({r.asset_id for r in arm}) == 400 for arm in arms.values())
    assert all(r.mesh_path.startswith("baked/") for r in arms["l1b_watertight_baked"])
    for pct in (0, 15, 30, 50):
        arm = read_manifest(tmp_path / f"mix_{pct}.jsonl")
        assert sum(r.source in SYNTHETIC for r in arm) == 4 * pct
    with pytest.raises(ValueError, match="multiple"):
        plan_mixture_sweep(rows, 101)
    with pytest.raises(ValueError, match="synthetic"):
        plan_mixture_sweep(rows[:-1], 400)
    with pytest.raises(ValueError, match="held-out"):
        plan_mixture_sweep(rows, 400, held_out=[_quality("test", lineage_parent_id="1")])
    with pytest.raises(ValueError, match="l1b"):
        plan_mixture_sweep(rows, 400, baked_records=[])


def test_round_two_plan_budget_ranking_and_no_test_or_val_parents(tmp_path):
    hard = {
        "abs_rel": 0.8,
        "delta1": 0.12,
        "retrieval_rank": 10,
        "category": "chair",
        "complexity_bin": "thin",
        "material_tags": ["Steel", "glass", "steel"],
    }
    easy = {
        "abs_rel": 0.01,
        "delta1": 0.99,
        "retrieval_rank": 1,
        "category": "box",
        "complexity_bin": "simple",
    }
    rows = [
        dict(hard, asset_id="a", split="val"),
        dict(hard, asset_id="b", split="train"),
        dict(easy, asset_id="c", split="train"),
    ]
    plan = plan_hard_mining(rows, top_k=2, budget=20, output_dir=tmp_path)
    assert json.loads((tmp_path / "hard_mining_plan.json").read_text()) == plan
    assert plan == plan_hard_mining(reversed(rows), top_k=2, budget=20)
    assert plan["mining_round"] == 2 and sum(b["budget"] for b in plan["buckets"]) == 20
    first = plan["buckets"][0]
    assert first["category"] == "chair" and first["material_tags"] == ["glass", "steel"]
    assert first["targets"]["l2_salvage"]["asset_ids"] == ["b"]
    assert "thin" in first["targets"]["agent_pcg"]["prompt"]
    assert sum(x["count"] for b in plan["buckets"] for x in b["targets"].values()) == 20
    with pytest.raises(ValueError, match="training"):
        plan_hard_mining(rows, test_ids={"b"})
    with pytest.raises(ValueError, match="training"):
        plan_hard_mining([dict(rows[0], split="test")])
    with pytest.raises(ValueError, match="invalid metrics"):
        plan_hard_mining([dict(rows[0], delta1=float("nan"))])


def test_clean_gate_rejects_queued_repairs_even_above_score_cutoff():
    pending = _quality("queue", audit=AuditReport(face_count=30, recommended_tier="l2_agent_queue"))
    empty = _quality("empty", audit=AuditReport(face_count=0))
    clutter = _quality("clutter", annotation=AnnotationRecord(has_clutter_or_floor=True))
    clean = [_quality("clean1"), _quality("clean2")]
    result = build_lineage_splits([pending, empty, clutter, *clean], test_size=1, val_size=1)
    assert {r.asset_id for r in result["train"]} == {"queue", "empty", "clutter"}
    assert all(r.extra["split"] == name for name, rows in result.items() for r in rows)
    with pytest.raises(ValueError, match="training-only"):
        plan_mixture_sweep(result["test"], 20)


def test_repacked_oversized_source_is_preserved(tmp_path, monkeypatch):
    source = tmp_path / "source.glb"
    smaller = _glb(1)
    data = bytearray(smaller + bytes(4))
    struct.pack_into("<I", data, 8, len(data))
    struct.pack_into("<I", data, len(smaller) - 12, 8)
    source.write_bytes(data)
    cap = len(smaller)
    monkeypatch.setattr(fetch, "MAX_BYTES", cap)
    calls = []

    def repack(argv, **kwargs):
        calls.append(argv)
        Path(argv[-1]).write_bytes(data if "-noq" in argv else smaller)

    monkeypatch.setattr(fetch.subprocess, "run", repack)
    record = AssetRecord(asset_id="copy", mesh_path=str(source))
    fetch._pack_reused(record, tmp_path, Path("gltfpack"))
    assert len(calls) == 2 and record.source == AssetSource.REAL_SALVAGED
    assert source.read_bytes() == data and Path(record.mesh_path) != source
    assert Path(record.mesh_path).stat().st_size <= cap
    assert record.extra["original_sha256"] == hashlib.sha256(data).hexdigest()
