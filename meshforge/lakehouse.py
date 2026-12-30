"""Versioned Parquet snapshots and resumable processing on a shared POSIX filesystem.

Each node launches one runner per assigned GPU, with a unique global shard_id
and the same input list and run directory. The caller sets CUDA_VISIBLE_DEVICES.
Use a new run directory for a different input snapshot or processor revision.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord, AssetSource
from meshforge.recipe import atomic_output, validate_asset_ids, write_manifest

SCHEMA_VERSION = "1.0.0"
_SCHEMA = pa.schema(
    [
        ("asset_id", pa.string()),
        ("content_sha256", pa.string()),
        ("mesh_path", pa.string()),
        ("file_bytes", pa.int64()),
        ("source_format", pa.string()),
        ("dataset_source", pa.string()),
        ("source", pa.string()),
        ("license", pa.string()),
        ("decision", pa.string()),
        ("quality_score", pa.float64()),
        ("category", pa.string()),
        ("mining_round", pa.int64()),
        ("lineage_parent_id", pa.string()),
        ("record_json", pa.large_string()),
    ],
    metadata={b"schema_version": SCHEMA_VERSION.encode()},
)
_DIMENSIONS = (
    "dataset_source",
    "source",
    "source_format",
    "license",
    "decision",
    "category",
    "mining_round",
)


def _json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def _dump(path: Path, value: Any) -> None:
    with atomic_output(path) as stream:
        stream.write(_json(value) + "\n")


def _lines(path: Path, rows: Iterable[dict]) -> None:
    with atomic_output(path) as stream:
        for row in rows:
            stream.write(_json(row) + "\n")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_hexdigest(stream)


@contextmanager
def _lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _project(record: AssetRecord) -> dict:
    """Project filter columns while preserving arbitrary operator metadata losslessly."""
    extra, score = record.extra, record.score
    digest = record.sha256 or extra.get("content_sha256") or extra.get("sha256")
    size = record.file_bytes
    if not digest:
        path = Path(record.mesh_path)
        digest, size = _digest(path), path.stat().st_size
    if (
        not record.asset_id
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in digest)
    ):
        raise ValueError(f"invalid asset_id or SHA-256 for {record.asset_id!r}")
    decision = extra.get("decision")
    if decision is None and score:
        decision = "accepted" if score.accepted else "rejected"
    category = record.annotation.category if record.annotation else None
    if not category or category == "unknown":
        category = (
            record.category_hint or extra.get("category") or extra.get("category_hint") or "unknown"
        )
    return {
        "asset_id": record.asset_id,
        "content_sha256": digest.lower(),
        "mesh_path": record.mesh_path,
        "file_bytes": size,
        "source_format": record.source_format,
        "dataset_source": record.dataset_source,
        "source": record.source.value,
        "license": record.license,
        "decision": decision,
        "quality_score": score.overall_score if score else extra.get("quality_score"),
        "category": category,
        "mining_round": record.mining_round,
        "lineage_parent_id": record.lineage_parent_id,
        "record_json": _json(record.to_dict()),
    }


def _index_row(row: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        **{k: v for k, v in row.items() if k != "record_json"},
    }


class MeshForgeLakehouse:
    """Atomic copy-on-write snapshots. Upserts preserve distinct content revisions.

    Readers resolve CURRENT once per operation. Both files are immutable after
    publication so a crash cannot expose mismatched Parquet and JSONL generations.
    Metadata-only ingestion trusts supplied SHA-256 digests. Missing digests
    are computed from the mesh, and verify_content can check them all.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.current = self.root / "CURRENT"

    @property
    def snapshot(self) -> Path:
        pointer = json.loads(self.current.read_text(encoding="utf-8"))
        if pointer["schema_version"] != SCHEMA_VERSION:
            raise ValueError("incompatible lakehouse schema")
        return self.root / "snapshots" / pointer["snapshot"]

    @property
    def parquet_path(self) -> Path:
        return self.snapshot / "assets.parquet"

    @property
    def index_path(self) -> Path:
        return self.snapshot / "index.jsonl"

    def write(self, records: Iterable[AssetRecord], *, replace: bool = False) -> Path:
        """Upsert by (asset_id, content_sha256), keeping the last metadata update."""
        with _lock(self.root):
            rows = {}
            if not replace and self.current.exists():
                for row in pq.ParquetFile(self.parquet_path).read().to_pylist():
                    rows[row["asset_id"], row["content_sha256"]] = row
            for record in records:
                row = _project(record)
                rows[row["asset_id"], row["content_sha256"]] = row
            ordered = sorted(
                rows.values(),
                key=lambda r: (
                    r["dataset_source"],
                    r["mining_round"],
                    r["category"],
                    r["asset_id"],
                    r["content_sha256"],
                ),
            )
            snapshots = self.root / "snapshots"
            snapshots.mkdir(exist_ok=True)
            path = Path(tempfile.mkdtemp(prefix="snapshot-", dir=snapshots))
            table = pa.Table.from_pylist(ordered, schema=_SCHEMA)
            pq.write_table(table, path / "assets.parquet", compression="zstd", row_group_size=512)
            _lines(path / "index.jsonl", map(_index_row, ordered))
            _dump(self.current, {"schema_version": SCHEMA_VERSION, "snapshot": path.name})
            return path

    def query_table(
        self,
        *,
        dataset_source: str | None = None,
        source: AssetSource | str | None = None,
        decision: str | None = None,
        quality_score: float | None = None,
        min_quality_score: float | None = None,
        max_quality_score: float | None = None,
        category: str | None = None,
        mining_round: int | None = None,
        columns: list[str] | None = None,
    ) -> pa.Table:
        """Use exact matches and optional inclusive quality bounds via Arrow pushdown."""
        criteria = [
            ("dataset_source", "=", dataset_source),
            ("source", "=", source.value if isinstance(source, AssetSource) else source),
            ("decision", "=", decision),
            ("category", "=", category),
            ("mining_round", "=", mining_round),
            ("quality_score", "=", quality_score),
            ("quality_score", ">=", min_quality_score),
            ("quality_score", "<=", max_quality_score),
        ]
        filters = [term for term in criteria if term[2] is not None]
        return pq.read_table(
            self.parquet_path, columns=columns, filters=filters or None, partitioning=None
        )

    def query(self, **filters) -> list[AssetRecord]:
        table = self.query_table(columns=["record_json"], **filters)
        return [AssetRecord.model_validate_json(row) for row in table["record_json"].to_pylist()]

    def summary(self, **filters) -> dict:
        columns = [*_DIMENSIONS, "quality_score", "file_bytes"]
        table = self.query_table(columns=columns, **filters)
        scores = table["quality_score"].drop_null().to_pylist()
        return {
            "schema_version": SCHEMA_VERSION,
            "total": len(table),
            "total_bytes": sum(table["file_bytes"].drop_null().to_pylist()),
            "mean_quality_score": sum(scores) / len(scores) if scores else None,
            **{f"by_{name}": dict(Counter(table[name].to_pylist())) for name in _DIMENSIONS},
        }

    def verify(self, *, verify_content: bool = False) -> int:
        """Validate a single consistent snapshot, optionally rehashing the mesh bytes."""
        path = self.snapshot
        table = pq.ParquetFile(path / "assets.parquet").read()
        if not table.schema.equals(_SCHEMA, check_metadata=True):
            raise ValueError("unexpected Parquet schema")
        keys = set()
        with (path / "index.jsonl").open(encoding="utf-8") as stream:
            for row, line in zip(table.to_pylist(), stream, strict=True):
                key = (row["asset_id"], row["content_sha256"])
                if key in keys or _index_row(row) != json.loads(line):
                    raise ValueError(f"duplicate key or inconsistent index for {key}")
                record = AssetRecord.model_validate_json(row["record_json"])
                if record.asset_id != key[0] or (record.sha256 and record.sha256.lower() != key[1]):
                    raise ValueError(f"inconsistent record for {key}")
                if verify_content and _digest(Path(row["mesh_path"])) != key[1]:
                    raise ValueError(f"content digest mismatch for {key}")
                keys.add(key)
        return len(keys)


Processor = Callable[[AssetRecord], AssetRecord]
Cost = Callable[[AssetRecord], float]


def _cost(record: AssetRecord) -> float:
    if record.extra.get("estimated_complexity") is not None:
        return float(record.extra["estimated_complexity"])
    if record.file_bytes:
        return float(record.file_bytes)
    try:
        return max(1, Path(record.mesh_path).stat().st_size)
    except OSError:
        # Missing meshes still need an assignment and a dead-letter entry.
        return 1


def balanced_shards(
    records: Iterable[AssetRecord],
    shard_count: int,
    *,
    cost: Cost = _cost,
) -> list[list[AssetRecord]]:
    """Deterministic longest-processing-time-first bin packing for global GPU ranks."""
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    items = list(records)
    validate_asset_ids(items)
    weighted = [(cost(record), record) for record in items]
    if any(not math.isfinite(weight) or weight < 0 for weight, _ in weighted):
        raise ValueError("estimated costs must be finite and nonnegative")
    shards = [[] for _ in range(shard_count)]
    loads = [0.0] * shard_count
    for weight, record in sorted(weighted, key=lambda item: (-item[0], item[1].asset_id)):
        rank = min(range(shard_count), key=lambda i: (loads[i], len(shards[i]), i))
        shards[rank].append(record)
        loads[rank] += weight
    return shards


def _process_loop(pipe, processor: Processor):
    """Keep loaded models hot, but isolate native crashes and OOMs from the coordinator."""
    with pipe:
        while True:
            try:
                payload = pipe.recv()
            except EOFError:
                return
            if payload is None:
                return
            try:
                record = AssetRecord.model_validate_json(payload)
                key = record.asset_id
                result = processor(record)
                if not isinstance(result, AssetRecord) or result.asset_id != key:
                    raise ValueError("processor must return the same asset_id")
                if result.audit and not result.audit.loadable:
                    raise ValueError(result.audit.error or "mesh failed to load")
                data = _json(result.to_dict())
                AssetRecord.model_validate_json(data)
            except Exception as exc:  # noqa: BLE001 - quarantine arbitrary processor failures
                pipe.send((False, {"error_type": type(exc).__name__, "error": str(exc)[:2000]}))
                return  # Drop potentially poisoned native state before processing another asset.
            pipe.send((True, data))


class _IsolatedProcessor:
    def __init__(self, processor, context, timeout_s, heartbeat_s):
        self.processor = processor
        self.context = context
        self.timeout_s = timeout_s
        self.heartbeat_s = heartbeat_s
        self.process = None

    def close(self, *, graceful=False):
        if self.process is None:
            return
        if graceful and self.process.is_alive():
            try:
                self.pipe.send(None)
                self.process.join(timeout=1)
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.pipe.close()
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.process.close()
        self.process = None

    def apply(self, record: AssetRecord, heartbeat: Callable[[], None]) -> dict:
        if self.process is None:
            self.pipe, child = self.context.Pipe()
            process = self.context.Process(target=_process_loop, args=(child, self.processor))
            process.start()
            child.close()
            self.process = process

        deadline = time.monotonic() + self.timeout_s
        try:
            self.pipe.send(record.model_dump_json())
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"asset exceeded {self.timeout_s:g}s")
                if self.pipe.poll(min(remaining, self.heartbeat_s)):
                    ok, output = self.pipe.recv()
                    if ok:
                        return {"record": json.loads(output)}
                    error = output
                    break
                heartbeat()
        except (EOFError, BrokenPipeError, ConnectionResetError):
            self.process.join(timeout=0.5)
            error = {"error_type": "WorkerExit", "error": f"worker exit {self.process.exitcode}"}
        except TimeoutError as exc:
            error = {"error_type": "TimeoutError", "error": str(exc)}
        self.close()
        return {"failure": {"asset_id": record.asset_id, "mesh_path": record.mesh_path, **error}}


def _fingerprint(records: list[AssetRecord]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(_json(record.to_dict()).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _account(records, succeeded, quarantined) -> dict:
    expected = {record.asset_id for record in records}
    keys = [record.asset_id for record in succeeded] + [row["asset_id"] for row in quarantined]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("duplicate, missing or unexpected asset_id in shard results")
    return {"total_in": len(records), "succeeded": len(succeeded), "quarantined": len(quarantined)}


class FaultTolerantShardRunner:
    """Run a shard locally per GPU rank and merge independently on the shared volume.

    run(all_records, processor, shard_id=rank) executes only the selected shard.
    Without a rank it runs all shards sequentially for local testing. Pass an
    importable processor (spawn is the CUDA-safe default). Process startup is
    included in the first asset's timeout. Each completed or quarantined input
    has one atomic checkpoint so restart cost is linear, even after node loss.
    """

    def __init__(
        self,
        root: str | Path,
        shard_count: int = 1,
        *,
        timeout_s: float = 300,
        heartbeat_s: float = 5,
        cost: Cost = _cost,
        start_method: str = "spawn",
    ):
        if shard_count < 1 or not all(math.isfinite(t) and t > 0 for t in (timeout_s, heartbeat_s)):
            raise ValueError("shard_count, timeout_s and heartbeat_s must be positive")
        self.root = Path(root)
        self.shard_count = shard_count
        self.timeout_s = timeout_s
        self.heartbeat_s = heartbeat_s
        self.cost = cost
        self.context = mp.get_context(start_method)

    def plan(self, records: Iterable[AssetRecord]) -> list[list[AssetRecord]]:
        return balanced_shards(records, self.shard_count, cost=self.cost)

    def _folder(self, shard_id: int) -> Path:
        if not 0 <= shard_id < self.shard_count:
            raise ValueError("shard_id outside the plan")
        return self.root / f"shard-{shard_id:04d}"

    def run_shard(
        self,
        shard_id: int,
        records: list[AssetRecord],
        processor: Processor,
    ) -> dict:
        """Execute an already assigned shard. Checkpoints include failures on resume."""
        validate_asset_ids(records)
        folder = self._folder(shard_id)
        state = folder / "checkpoint.json"
        fingerprint = _fingerprint(records)
        completed, failures = [], []
        skipped = 0

        def heartbeat(asset_id=None):
            _dump(
                folder / "heartbeat.json",
                {
                    "shard_id": shard_id,
                    "asset_id": asset_id,
                    "timestamp": time.time(),
                    "pid": os.getpid(),
                    "succeeded": len(completed),
                    "quarantined": len(failures),
                    "state": "running" if asset_id is not None else "complete",
                },
            )

        with _lock(folder):
            if state.exists():
                if json.loads(state.read_text())["inputs"] != fingerprint:
                    raise ValueError(f"stale checkpoint for shard {shard_id}")
            else:
                _dump(state, {"inputs": fingerprint, "state": "running"})
            isolated = _IsolatedProcessor(processor, self.context, self.timeout_s, self.heartbeat_s)
            try:
                for record in records:
                    name = hashlib.sha256(record.asset_id.encode()).hexdigest()
                    ticket = folder / "completed" / f"{name}.json"
                    if ticket.exists():
                        result = json.loads(ticket.read_text(encoding="utf-8"))
                        skipped += 1
                    else:
                        heartbeat(record.asset_id)
                        result = isolated.apply(record, lambda key=record.asset_id: heartbeat(key))
                        _dump(ticket, result)
                    if "record" in result:
                        completed.append(AssetRecord.from_dict(result["record"]))
                        output_id = completed[-1].asset_id
                    else:
                        failures.append(result["failure"])
                        output_id = failures[-1]["asset_id"]
                    if output_id != record.asset_id:
                        raise ValueError("checkpoint asset_id mismatch")
            finally:
                isolated.close(graceful=True)
            counts = _account(records, completed, failures)
            write_manifest(folder / "report.jsonl", completed)
            _lines(folder / "quarantine.jsonl", failures)
            _dump(
                state,
                {
                    "inputs": fingerprint,
                    "state": "complete",
                    **counts,
                    "report": _digest(folder / "report.jsonl"),
                    "quarantine": _digest(folder / "quarantine.jsonl"),
                },
            )
            heartbeat()
        return {**counts, "skipped": skipped}

    def run(
        self,
        records: Iterable[AssetRecord],
        processor: Processor,
        *,
        shard_id: int | None = None,
    ) -> dict:
        items = list(records)
        shards = self.plan(items)
        if shard_id is not None:
            self._folder(shard_id)
            return self.run_shard(shard_id, shards[shard_id], processor)
        skipped = sum(
            self.run_shard(i, shard, processor)["skipped"] for i, shard in enumerate(shards)
        )
        return {**self.merge(items), "skipped": skipped}

    def merge(self, records: Iterable[AssetRecord]) -> dict:
        """Verify exact plan membership and all shard checksums before publishing results."""
        items = list(records)
        completed, failures = [], []
        with _lock(self.root):
            for rank, shard in enumerate(self.plan(items)):
                folder = self._folder(rank)
                with _lock(folder):
                    state = json.loads((folder / "checkpoint.json").read_text())
                    report = folder / "report.jsonl"
                    dead = folder / "quarantine.jsonl"
                    if (
                        state["state"] != "complete"
                        or state["inputs"] != _fingerprint(shard)
                        or state["report"] != _digest(report)
                        or state["quarantine"] != _digest(dead)
                    ):
                        raise ValueError(f"incomplete, stale or modified shard {rank}")
                    successes = [
                        AssetRecord.model_validate_json(line)
                        for line in report.read_bytes().splitlines()
                    ]
                    errors = [json.loads(line) for line in dead.read_bytes().splitlines()]
                    counts = _account(shard, successes, errors)
                    if any(state[key] != value for key, value in counts.items()):
                        raise ValueError(f"incorrect accounting for shard {rank}")
                    completed.extend(successes)
                    failures.extend(errors)
            counts = _account(items, completed, failures)
            order = {record.asset_id: i for i, record in enumerate(items)}
            completed.sort(key=lambda record: order[record.asset_id])
            failures.sort(key=lambda row: order[row["asset_id"]])
            write_manifest(self.root / "report.jsonl", completed)
            _lines(self.root / "quarantine.jsonl", failures)
            _dump(self.root / "summary.json", counts)
            return counts
