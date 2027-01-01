"""Faults, resource limits and exact checks for the streaming primitives."""

import json
import sqlite3
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Barrier, Lock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from meshforge import AssetRecord
from meshforge.streaming import (
    ANNVectorDeduplicator,
    GPUHealth,
    HealthState,
    HealthTrip,
    HealthTripReport,
    NodeHealth,
    NodeHealthGuard,
    StreamingManifestReader,
    StreamingParquetLakehouse,
    StreamResult,
    engine,
)

HEALTHY = NodeHealth(1.0, 16, 20.0, {"input": 300.0, "output": 200.0})


def healthy():
    return NodeHealthGuard(telemetry=lambda: HEALTHY)


def records(n):
    return ({"asset_id": str(i), "mesh_path": f"{i}.glb", "extra": {"i": i}} for i in range(n))


def test_sample_platforms_and_devices(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(engine.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        engine,
        "open",
        lambda *_a, **_k: StringIO("MemTotal: 100 kB\nMemAvailable: 75 kB\n"),
        raising=False,
    )
    linux = engine._sample([tmp_path])
    assert linux.ram_pct == 25 and not linux.gpus
    assert linux.free_disk_gb[str(tmp_path)] > 0
    assert linux.load_ratio == linux.load1 / linux.cpu_count
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(engine.shutil, "which", lambda _: "nvidia-smi")
    output = {
        "sysctl": "409600",
        "vm_stat": "Statistics: (page size of 4096 bytes)\nPages free: 30.\nPages inactive: 45.",
        "nvidia-smi": "31, 4, 8\n44, 1, 4\n",
    }
    monkeypatch.setattr(engine, "_command", lambda *cmd: output[cmd[0]])
    mac = engine._sample([tmp_path])
    assert mac.ram_pct == 25 and mac.gpus == (GPUHealth(31, 50), GPUHealth(44, 25))


def test_backoff_is_reversible_until_a_latched_trip(tmp_path):
    samples = iter([HEALTHY, replace(HEALTHY, ram_pct=44), HEALTHY, replace(HEALTHY, load1=5)])
    sleeps = []
    path = tmp_path / "health.json"
    path.write_text("old")
    guard = NodeHealthGuard(
        telemetry=lambda: next(samples),
        max_workers=8,
        backoff_seconds=0.5,
        sleep=sleeps.append,
        checkpoint_path=path,
    )
    assert guard.check() == HealthState.OK and guard.active_workers == 8
    assert guard.check() == HealthState.THROTTLE and guard.active_workers == 4
    assert sleeps == [0.5]
    assert guard.check() == HealthState.OK and guard.active_workers == 8
    assert path.read_text() == "old"
    with pytest.raises(HealthTrip) as caught:
        guard.check({"committed": 8})
    assert guard.state == HealthState.TRIPPED and guard.active_workers == 0
    assert isinstance(caught.value.report, HealthTripReport)
    saved = json.loads(path.read_text())
    assert saved["state"] == "TRIPPED"
    assert saved["progress"] == {"committed": 8}
    assert saved["reasons"] == ["load_ratio"]
    with pytest.raises(HealthTrip) as again:
        guard.poll()
    assert again.value.report is caught.value.report
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"free_disk_gb": {"input": 500, "output": 0}}, "disk:output"),
        ({"ram_pct": 50}, "ram_pct"),
        ({"peak_rss_gb": 4}, "peak_rss_gb"),
        ({"load1": 3}, "load1"),
        ({"gpus": (GPUHealth(40, 10), GPUHealth(81, 20))}, "gpu:1:temperature"),
        ({"gpus": (GPUHealth(40, 78),)}, "gpu:0:vram"),
        ({"ram_pct": float("nan")}, "telemetry failure"),
        ({"cpu_count": 0}, "telemetry failure"),
    ],
)
def test_sensor_trips(fields, reason):
    guard = NodeHealthGuard(
        telemetry=lambda: replace(HEALTHY, **fields), max_process_gb=4, max_load1=3
    )
    with pytest.raises(HealthTrip, match=reason):
        guard.check()


def test_failed_sensor_and_failed_checkpoint_never_allow_more_work(monkeypatch, tmp_path):
    def unavailable(*args):
        raise OSError("unavailable")

    path = tmp_path / "health.json"
    path.write_text("previous checkpoint")
    monkeypatch.setattr(engine.os, "replace", unavailable)
    guard = NodeHealthGuard(telemetry=unavailable, checkpoint_path=path)
    with pytest.raises(HealthTrip, match="telemetry failure") as exc:
        guard.check()
    assert isinstance(exc.value.__cause__, OSError)
    assert path.read_text() == "previous checkpoint"
    assert list(tmp_path.iterdir()) == [path]


def test_guard_controls_actual_processor_concurrency(tmp_path):
    lock = Lock()
    sync = Barrier(2, timeout=5)
    workers = []
    active = 0

    def process(row):
        nonlocal active
        with lock:
            active += 1
            workers.append(active)
        sync.wait()
        with lock:
            active -= 1
        return row

    guard = NodeHealthGuard(
        max_workers=4, telemetry=lambda: replace(HEALTHY, ram_pct=45), sleep=lambda _: None
    )
    result = StreamingParquetLakehouse(tmp_path).write(records(8), guard=guard, processor=process)
    assert result.written == 8 and max(workers) == 2


def test_trip_mid_chunk_rolls_back_then_replays_only_uncommitted(tmp_path):
    lake = StreamingParquetLakehouse(tmp_path, 3)
    seen = []

    def process(row):
        seen.append(row["asset_id"])
        return row

    guard = NodeHealthGuard(
        telemetry=lambda: HEALTHY if len(seen) < 4 else replace(HEALTHY, load1=9), poll_seconds=0
    )
    with pytest.raises(HealthTrip):
        lake.write(records(8), guard=guard, processor=process)
    assert seen == ["0", "1", "2", "3"]
    assert json.loads((tmp_path / "trip.json").read_text())["progress"] == {
        "partitions": 1,
        "committed": 3,
    }
    assert list(lake.records()) == list(records(3))
    result = lake.write(records(8), guard=healthy(), processor=process)
    assert result == StreamResult(5, 0, 3, 8, 3)
    assert seen[4:] == ["3", "4", "5", "6", "7"]
    assert list(lake.records()) == list(records(8))


def test_uncommitted_files_invisible_after_writer_interruption(monkeypatch, tmp_path):
    lake = StreamingParquetLakehouse(tmp_path, 2)
    publish = lake._publish

    def interrupt(number, *args):
        publish(number, *args)
        if number == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(lake, "_publish", interrupt)
    with pytest.raises(KeyboardInterrupt):
        lake.write(records(6), guard=healthy())
    assert list(lake.records()) == list(records(2))
    with sqlite3.connect(lake.manifest) as db:
        assert db.execute("select count(*) from ids").fetchone() == (2,)
    resumed = StreamingParquetLakehouse(tmp_path, 2)
    assert resumed.write(records(6), guard=healthy()) == StreamResult(4, 0, 2, 6, 3)
    assert list(resumed.records()) == list(records(6))


def test_bounded_read_ahead_and_row_groups(tmp_path):
    processed = 0

    def source():
        for index, row in enumerate(records(1001)):
            assert index - processed < 16
            yield row

    def process(row):
        nonlocal processed
        processed += 1
        return AssetRecord.model_validate(row)

    lake = StreamingParquetLakehouse(tmp_path, 16)
    assert lake.write(source(), processor=process, guard=healthy()).written == 1001
    assert [len(chunk) for chunk in StreamingManifestReader(tmp_path, 256)] == [256, 256, 256, 233]
    for part in tmp_path.glob("part-*/*.parquet"):
        with pq.ParquetFile(part) as file:
            assert file.num_row_groups == 1 and file.metadata.num_rows <= 16


def test_manifest_roundtrip_quarantine_and_exact_skip(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_bytes(
        b'\nnot-json\n{"no":"id"}\n'
        + b"".join(json.dumps(row).encode() + b"\n" for row in records(6))
        + b'{"asset_id":"0"}\n'
    )
    reader = StreamingManifestReader(path, chunk_size=2, resolve_paths=True)
    lake = StreamingParquetLakehouse(tmp_path / "out", chunk_size=3)

    def validate(row):
        if row["asset_id"] == "1":
            raise ValueError("corrupted mesh")
        if row["asset_id"] == "2":
            raise FileNotFoundError("gone")
        if row["asset_id"] == "3":
            return {"asset_id": "another"}
        return row

    result = lake.write(reader, processor=validate, guard=healthy())
    assert result == StreamResult(3, 5, 1, 8, 3)
    assert lake.write(reader, guard=healthy()) == StreamResult(0, 0, 9, 8, 3)
    good = list(lake.records())
    assert [r["asset_id"] for r in good] == ["0", "4", "5"]
    assert Path(good[0]["mesh_path"]) == tmp_path / "0.glb"
    bad = list(lake.records(quarantine=True))
    assert len(bad) == 5 and all(row["error"] for row in bad)
    assert "not-json" in bad[0]["record_json"]
    assert bad[2]["error"] == "corrupted mesh"
    path = tmp_path / "plain.parquet"
    pq.write_table(pa.Table.from_pylist(list(records(7))), path, row_group_size=3)
    chunks = list(StreamingManifestReader(path, 2))
    assert list(map(len, chunks)) == [2, 2, 2, 1]
    assert [row for chunk in chunks for row in chunk] == list(records(7))
    assert list(StreamingManifestReader(next(lake.root.glob("part-*/assets.parquet"))).records())


def test_duplicate_ids_do_not_schedule_concurrent_work_twice(tmp_path):
    rows = list(records(3))
    lake = StreamingParquetLakehouse(tmp_path)
    assert lake.write(rows * 10, guard=healthy()) == StreamResult(3, 0, 27, 3, 1)

    def fail(_):
        raise OSError("storage unavailable")

    with pytest.raises(OSError, match="storage"):
        lake.write(records(7), processor=fail, guard=healthy())
    assert list(lake.records()) == rows


@pytest.mark.parametrize("backend", ["lsh", "faiss"])
def test_cosine_threshold_and_transitive_union(backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    phi = np.deg2rad([0, 12, 24, 180, 180])
    x = np.stack((np.cos(phi), np.sin(phi)), axis=1)
    d = ANNVectorDeduplicator(threshold=0.96, backend=backend, batch_size=2)
    np.testing.assert_array_equal(d.cluster(x), [0, 0, 0, 3, 3])
    assert d.verified_edges == 3
    assert d.backend_used == backend
    d = ANNVectorDeduplicator(backend=backend, threshold=1)
    np.testing.assert_array_equal(d.cluster(x), [0, 1, 2, 3, 3])


def test_modality_weighting_and_invalid_embeddings():
    dino = np.array([[1, 0], [2, 0]])
    shapes = np.array([[0, 1, 0], [0, 0, 1]])
    d = ANNVectorDeduplicator(backend="lsh", shape_weight=0.02)
    np.testing.assert_array_equal(d.cluster(dino, shapes), [0, 0])
    np.testing.assert_array_equal(
        ANNVectorDeduplicator(backend="lsh").cluster(dino, shapes), [0, 1]
    )
    for invalid in (np.zeros((2, 3)), np.array([[1, np.nan]]), np.ones(3), np.empty((2, 0))):
        with pytest.raises(ValueError):
            d.cluster(invalid)
    assert d.cluster(np.empty((0, 4))).size == 0
    with pytest.raises(ValueError):
        d.cluster(dino, shapes[:1])


def test_lsh_bounded_dense_bucket_and_auto_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", None)
    d = ANNVectorDeduplicator(tables=3, max_neighbors=4, batch_size=32, threshold=1)
    labels = d.cluster(np.ones((1024, 16)))
    assert d.backend_used == "lsh"
    assert not labels.any()
    assert d.candidates == d.verified_edges <= 4 * len(labels)
    with pytest.raises(ImportError):
        ANNVectorDeduplicator(backend="faiss").cluster(np.ones((2, 2)))


def test_faiss_restores_thread_budget_on_trip(monkeypatch):
    faiss = pytest.importorskip("faiss")
    initial = faiss.omp_get_max_threads()
    limits = []
    set_limit = faiss.omp_set_num_threads

    def record_limit(limit):
        limits.append(limit)
        set_limit(limit)

    monkeypatch.setattr(faiss, "omp_set_num_threads", record_limit)
    guard = NodeHealthGuard(
        telemetry=lambda: replace(HEALTHY, ram_pct=55 if limits else 45),
        max_workers=2,
        poll_seconds=0,
        sleep=lambda _: None,
    )
    with pytest.raises(HealthTrip):
        ANNVectorDeduplicator(backend="faiss", batch_size=8).cluster(np.eye(16), guard=guard)
    assert limits == [1, initial]
    assert faiss.omp_get_max_threads() == initial


def test_invalid_configuration_is_rejected(tmp_path):
    for options in ({"poll_seconds": -1}, {"max_ram_pct": float("nan")}, {"max_workers": 0}):
        with pytest.raises(ValueError):
            NodeHealthGuard(**options)
    for options in ({"threshold": 0}, {"shape_weight": 2}, {"bits": 33}, {"tables": 0}):
        with pytest.raises(ValueError):
            ANNVectorDeduplicator(**options)
    for cls in (StreamingManifestReader, StreamingParquetLakehouse):
        with pytest.raises(ValueError):
            cls(tmp_path, chunk_size=0)


def test_lsh_recall_against_exact_neighbors_and_no_false_merges():
    rng = np.random.default_rng(91)
    x = rng.standard_normal((512, 64))
    data = np.vstack([x, x + 0.02 * rng.standard_normal(x.shape)])
    unit = data / np.linalg.norm(data, axis=1, keepdims=True)
    exact = int(np.tril(unit @ unit.T >= 0.96, k=-1).sum())
    d = ANNVectorDeduplicator(backend="lsh", batch_size=64)
    assert np.array_equal(d.cluster(data), np.tile(np.arange(512), 2))
    assert d.verified_edges == exact == 512 and d.candidates < 100000
    with pytest.raises(HealthTrip):
        d.cluster(data, guard=NodeHealthGuard(telemetry=lambda: replace(HEALTHY, ram_pct=80)))
