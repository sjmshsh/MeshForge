"""Bounded manifest I/O, host pressure checks and approximate duplicate search.

The SQLite manifest is the commit point. Only partitions it references are
visible. Use one lake per immutable input/processor revision: a committed ID
(including a quarantined one) is never processed twice on replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from meshforge.contracts import AssetRecord

Row = dict[str, Any]


class HealthState(str, Enum):
    OK = "OK"
    THROTTLE = "THROTTLE"
    TRIPPED = "TRIPPED"


@dataclass(frozen=True)
class GPUHealth:
    temperature_c: float
    vram_pct: float


@dataclass(frozen=True)
class NodeHealth:
    load1: float
    cpu_count: int
    ram_pct: float
    free_disk_gb: dict[str, float]
    gpus: tuple[GPUHealth, ...] = ()
    peak_rss_gb: float = 0.0

    @property
    def load_ratio(self) -> float:
        return self.load1 / self.cpu_count


@dataclass(frozen=True)
class HealthTripReport:
    reasons: tuple[str, ...]
    sample: NodeHealth | None
    progress: Row
    timestamp: float
    state: HealthState = HealthState.TRIPPED


class HealthTrip(RuntimeError):
    """The batch stopped at a safe boundary. Resume with a fresh guard."""

    def __init__(self, report: HealthTripReport):
        self.report = report
        super().__init__(", ".join(report.reasons))


def _command(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=3, stderr=subprocess.PIPE)


def _ram_pct() -> float:
    if sys.platform == "darwin":
        total = int(_command("sysctl", "-n", "hw.memsize"))
        pages = _command("vm_stat").splitlines()
        page_size = int(pages[0].split("page size of ")[1].split()[0])
        stats = dict(line.split(":", 1) for line in pages[1:] if ":" in line)
        available = sum(int(stats[k].strip(" .")) for k in ("Pages free", "Pages inactive"))
        return 100 * (1 - available * page_size / total)
    with open("/proc/meminfo", encoding="ascii") as stream:
        ram = {k: int(v) for k, v, *_ in map(str.split, stream)}
    return 100 * (1 - ram["MemAvailable:"] / ram["MemTotal:"])


def _sample(paths: Sequence[Path]) -> NodeHealth:
    gpus = []
    if executable := shutil.which("nvidia-smi"):
        csv = _command(
            executable,
            "--query-gpu=temperature.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        )
        for line in csv.splitlines():
            temp, used, total = map(float, line.split(","))
            gpus.append(GPUHealth(temp, 100 * used / total))
        if not gpus:
            raise ValueError("no GPU telemetry returned")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return NodeHealth(
        os.getloadavg()[0],
        os.cpu_count() or 1,
        _ram_pct(),
        {str(p): shutil.disk_usage(p).free / 2**30 for p in paths},
        tuple(gpus),
        rss / (2**30 if sys.platform == "darwin" else 2**20),
    )


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _checkpoint(path: Path, report: HealthTripReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(asdict(report), stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
            _sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


class NodeHealthGuard:
    """Cooperative circuit breaker. Call check before work and poll between units.

    Limits are hard stops. At 85% of a limit (or below minimum free space
    divided by 0.85) check sleeps and halves the worker budget. A trip latches.
    Disk and process memory are measured in GiB. An unreadable sensor fails
    closed. A missing nvidia-smi is normal on CPU-only hosts.
    """

    def __init__(
        self,
        *,
        disk_paths: Sequence[str | Path] = (".",),
        max_workers: int = 1,
        max_load_ratio: float = 0.25,
        max_ram_pct: float = 50.0,
        min_free_disk_gb: float = 100.0,
        max_gpu_temp_c: float = 80.0,
        max_gpu_vram_pct: float = 78.0,
        max_load1: float | None = None,
        max_process_gb: float | None = None,
        throttle_at: float = 0.85,
        backoff_seconds: float = 1.0,
        poll_seconds: float = 1.0,
        checkpoint_path: str | Path | None = None,
        telemetry: Callable[[], NodeHealth] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        limits = (
            max_load_ratio,
            max_ram_pct,
            min_free_disk_gb,
            max_gpu_temp_c,
            max_gpu_vram_pct,
            max_load1,
            max_process_gb,
        )
        if any(v is not None and (not math.isfinite(v) or v <= 0) for v in limits):
            raise ValueError("limits must be positive and finite")
        if not 0 < throttle_at < 1 or max_workers < 1 or not disk_paths:
            raise ValueError("invalid throttle ratio, worker count or disk paths")
        if not all(math.isfinite(s) and s >= 0 for s in (backoff_seconds, poll_seconds)):
            raise ValueError("invalid backoff or poll interval")
        paths = tuple(Path(p) for p in disk_paths)
        self.telemetry = telemetry or (lambda: _sample(paths))
        self.max_workers = self.active_workers = max_workers
        self.max_load_ratio = max_load_ratio
        self.max_load1 = max_load1
        self.max_ram_pct = max_ram_pct
        self.min_free_disk_gb = min_free_disk_gb
        self.max_gpu_temp_c = max_gpu_temp_c
        self.max_gpu_vram_pct = max_gpu_vram_pct
        self.max_process_gb = max_process_gb
        self.throttle_at = throttle_at
        self.backoff_seconds = backoff_seconds
        self.poll_seconds = poll_seconds
        self.sleep = sleep
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.state = HealthState.OK
        self.last_sample: NodeHealth | None = None
        self.report: HealthTripReport | None = None
        self._next_poll = 0.0

    def _pressure(self, sample: NodeHealth) -> dict[str, float]:
        if sample.cpu_count < 1 or not sample.free_disk_gb:
            raise ValueError("missing CPU or disk telemetry")
        ratios = {
            "load_ratio": sample.load_ratio / self.max_load_ratio,
            "ram_pct": sample.ram_pct / self.max_ram_pct,
        }
        if self.max_load1 is not None:
            ratios["load1"] = sample.load1 / self.max_load1
        if self.max_process_gb is not None:
            ratios["peak_rss_gb"] = sample.peak_rss_gb / self.max_process_gb
        for path, free in sample.free_disk_gb.items():
            if not math.isfinite(free) or free < 0:
                raise ValueError("invalid free space")
            ratios[f"disk:{path}"] = self.min_free_disk_gb / free if free else 1.0
        for index, gpu in enumerate(sample.gpus):
            ratios[f"gpu:{index}:temperature"] = gpu.temperature_c / self.max_gpu_temp_c
            ratios[f"gpu:{index}:vram"] = gpu.vram_pct / self.max_gpu_vram_pct
        if any(not math.isfinite(v) or v < 0 for v in ratios.values()):
            raise ValueError("invalid telemetry")
        return ratios

    def poll(self, progress: Row | None = None, *, checkpoint: Path | None = None) -> HealthState:
        if self.report or time.monotonic() >= self._next_poll:
            return self.check(progress, checkpoint=checkpoint)
        return self.state

    def check(self, progress: Row | None = None, *, checkpoint: Path | None = None) -> HealthState:
        if self.report:
            raise HealthTrip(self.report)
        try:
            self.last_sample = self.telemetry()
            ratios = self._pressure(self.last_sample)
            reasons = tuple(k for k, v in ratios.items() if v >= 1)
        except Exception as error:  # noqa: BLE001 - third-party telemetry must fail closed
            self.last_sample = None
            reasons = (f"telemetry failure ({type(error).__name__})",)
        if reasons:
            self.state = HealthState.TRIPPED
            self.active_workers = 0
            self.report = HealthTripReport(
                reasons, self.last_sample, dict(progress or {}), time.time()
            )
            destination = self.checkpoint_path or checkpoint
            if destination:
                try:
                    _checkpoint(destination, self.report)
                except (OSError, TypeError, ValueError) as error:
                    raise HealthTrip(self.report) from error
            raise HealthTrip(self.report)
        if max(ratios.values()) >= self.throttle_at:
            self.state = HealthState.THROTTLE
            self.active_workers = max(1, self.max_workers // 2)
            self.sleep(self.backoff_seconds)
        else:
            self.state = HealthState.OK
            self.active_workers = self.max_workers
        self._next_poll = time.monotonic() + self.poll_seconds
        return self.state


def _chunks(rows: Iterable[Row], size: int) -> Iterator[list[Row]]:
    it = iter(rows)
    while batch := list(islice(it, size)):
        yield batch


class _InvalidRow(dict):
    """Preserve parse failures for the same transactional dead letter queue."""


class StreamingManifestReader:
    """Iterate chunks of dictionaries from JSONL, Parquet or a streaming lake.

    Use records() for a flat iterator. Resolve JSONL mesh paths relative to the
    manifest when requested. Parquet readers also unpack MeshForge record_json.
    """

    def __init__(self, path: str | Path, chunk_size: int = 512, *, resolve_paths: bool = False):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.path = Path(path)
        self.chunk_size = chunk_size
        self.resolve_paths = resolve_paths

    def __iter__(self) -> Iterator[list[Row]]:
        return self.iter_chunks()

    def iter_chunks(self) -> Iterator[list[Row]]:
        """Yield at most chunk_size rows, even across Parquet row groups."""
        return _chunks(self.records(), self.chunk_size)

    def _source(self) -> Iterator[Row | bytes]:
        if self.path.is_dir():
            yield from StreamingParquetLakehouse(self.path, self.chunk_size).records()
        elif self.path.suffix.lower() in {".parquet", ".pq"}:
            import pyarrow.parquet as pq

            with pq.ParquetFile(self.path) as file:
                for batch in file.iter_batches(batch_size=self.chunk_size, use_threads=False):
                    for row in batch.to_pylist():
                        if isinstance(row.get("record_json"), str):
                            yield row["record_json"].encode()
                        else:
                            yield row
        else:
            with self.path.open("rb") as stream:
                for line in stream:
                    if line.strip():
                        yield line

    def records(self) -> Iterator[Row]:
        for ordinal, raw in enumerate(self._source(), 1):
            if isinstance(raw, bytes):
                try:
                    value = json.loads(raw)
                    if not isinstance(value, dict):
                        raise TypeError("manifest row must be an object")
                except (ValueError, TypeError) as error:
                    yield _InvalidRow(
                        ordinal=ordinal, raw=raw.decode(errors="replace"), error=str(error)
                    )
                    continue
            else:
                value = raw
            mesh = value.get("mesh_path")
            if (
                self.resolve_paths
                and isinstance(mesh, str)
                and mesh
                and not Path(mesh).is_absolute()
            ):
                value["mesh_path"] = str((self.path.parent / mesh).resolve())
            yield value


@dataclass(frozen=True)
class StreamResult:
    written: int
    quarantined: int
    skipped: int
    committed: int
    partitions: int


def _as_row(value: AssetRecord | Mapping[str, Any]) -> Row:
    if isinstance(value, AssetRecord):
        return value.model_dump(mode="json")
    if not isinstance(value, Mapping):
        raise TypeError("expected an asset record or mapping")
    return dict(value)


def _process(row: Row, processor: Callable | None) -> tuple[str, str, str | None]:
    asset_id = row.get("asset_id")
    if isinstance(row, _InvalidRow):
        return asset_id, row["raw"], row["error"]
    try:
        result = _as_row(processor(dict(row))) if processor else row
        if result.get("asset_id") != asset_id:
            raise ValueError("processor changed asset_id")
        return asset_id, json.dumps(result, allow_nan=False, separators=(",", ":")), None
    except (ValueError, FileNotFoundError) as error:
        return asset_id, json.dumps(row, default=str), str(error) or type(error).__name__


def _write_group(path: Path, rows: list[tuple[str, str, str | None]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_arrays(
        [pa.array(values, type=pa.string()) for values in zip(*rows, strict=True)],
        names=["asset_id", "record_json", "error"],
    )
    with path.open("wb") as stream:
        pq.write_table(table, stream, row_group_size=len(rows), compression="zstd")
        stream.flush()
        os.fsync(stream.fileno())


class StreamingParquetLakehouse:
    """Append one immutable partition per chunk with an exact on-disk ID set.

    The SQLite write lock serializes publishers. Files are synced before the
    transaction commits the ID set and partition counts together. A hard kill
    can leave only the next, unreferenced directory, reused on the next write.
    RAM is bounded by the batch, individual record sizes and a fixed DB cache.
    Use a filesystem with POSIX locking and durable SQLite transactions.
    """

    def __init__(self, root: str | Path, chunk_size: int = 512):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.root = Path(root)
        self.chunk_size = chunk_size
        self.manifest = self.root / "manifest.sqlite3"

    def _open(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.manifest)
        db.executescript("""
            PRAGMA synchronous=FULL;
            PRAGMA cache_size=-1024;
            PRAGMA mmap_size=0;
            CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS parts (
                id INTEGER PRIMARY KEY, written INTEGER NOT NULL,
                quarantined INTEGER NOT NULL, committed INTEGER NOT NULL
            );
        """)
        return db

    def _partition(self, number: int) -> Path:
        return self.root / f"part-{number:012d}"

    def _publish(self, number: int, good: list, bad: list) -> None:
        folder = self._partition(number)
        folder.mkdir(exist_ok=True)
        for name, group in (("assets", good), ("quarantine", bad)):
            path = folder / f"{name}.parquet"
            if group:
                _write_group(path, group)
            else:
                path.unlink(missing_ok=True)
        _sync_dir(folder)
        _sync_dir(self.root)

    def write(
        self,
        records: StreamingManifestReader | Iterable[Row | AssetRecord],
        *,
        processor: Callable[[Row], Row | AssetRecord] | None = None,
        guard: NodeHealthGuard | None = None,
    ) -> StreamResult:
        """Skip committed IDs before processing, including within a chunk.

        A processor should raise ValueError for bad assets. Missing files are
        also quarantined. Unexpected errors abort the chunk for safe replay.
        Supply an idempotent processor: uncommitted work may run again.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        guard = guard or NodeHealthGuard(disk_paths=[self.root])
        checkpoint = self.root / "trip.json"
        stream = records.records() if isinstance(records, StreamingManifestReader) else records
        it = iter(stream)
        written = quarantined = skipped = 0
        with closing(self._open()) as db, ThreadPoolExecutor(guard.max_workers) as pool:
            while True:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    number, committed = db.execute(
                        "SELECT id,committed FROM parts ORDER BY id DESC LIMIT 1"
                    ).fetchone() or (0, 0)
                    progress = {"partitions": number, "committed": committed}
                    guard.poll(progress, checkpoint=checkpoint)
                    chunk = list(islice(it, self.chunk_size))
                    if not chunk:
                        return StreamResult(written, quarantined, skipped, committed, number)
                    fresh = []
                    for value in chunk:
                        row = value if isinstance(value, _InvalidRow) else _as_row(value)
                        key = row.get("asset_id")
                        if not isinstance(key, str) or not key.strip():
                            raw = json.dumps(row, sort_keys=True, default=str)
                            key = "invalid-" + hashlib.sha256(raw.encode()).hexdigest()
                            if isinstance(row, _InvalidRow):
                                row = _InvalidRow(row, asset_id=key)
                            else:
                                row = _InvalidRow(asset_id=key, raw=raw, error="invalid asset_id")
                            index = "bad:" + key
                        else:
                            index = "id:" + key
                        inserted = db.execute("INSERT OR IGNORE INTO ids VALUES (?)", (index,))
                        if inserted.rowcount:
                            fresh.append(row)
                        else:
                            skipped += 1
                    if not fresh:
                        continue
                    good, bad = [], []
                    pending = iter(fresh)
                    while True:
                        guard.poll(progress, checkpoint=checkpoint)
                        wave = list(islice(pending, guard.active_workers))
                        if not wave:
                            break
                        if len(wave) == 1 or processor is None:
                            results = (_process(row, processor) for row in wave)
                        else:
                            results = pool.map(lambda row: _process(row, processor), wave)
                        for result in results:
                            (good if result[2] is None else bad).append(result)
                    guard.poll(progress, checkpoint=checkpoint)
                    self._publish(number + 1, good, bad)
                    db.execute(
                        "INSERT INTO parts VALUES (?,?,?,?)",
                        (number + 1, len(good), len(bad), committed + len(fresh)),
                    )
                written += len(good)
                quarantined += len(bad)

    def records(self, *, quarantine: bool = False) -> Iterator[Row]:
        """Read a snapshot, skipping any files outside the committed manifest."""
        import pyarrow.parquet as pq

        if not self.manifest.is_file():
            raise FileNotFoundError(self.manifest)
        with closing(self._open()) as db:
            cursor = db.execute("SELECT id,written,quarantined FROM parts ORDER BY id")
            for number, good, bad in cursor:
                if not (bad if quarantine else good):
                    continue
                name = "quarantine.parquet" if quarantine else "assets.parquet"
                with pq.ParquetFile(self._partition(number) / name) as file:
                    for batch in file.iter_batches(batch_size=self.chunk_size, use_threads=False):
                        for row in batch.to_pylist():
                            yield row if quarantine else json.loads(row["record_json"])


def _unit_vectors(
    dino: np.ndarray, shapes: np.ndarray | None, weight: float, poll: Callable
) -> np.ndarray:
    sources = [(dino, 1.0)] if shapes is None else [(dino, 1 - weight), (shapes, weight)]
    arrays = [(np.asarray(x), w) for x, w in sources]
    if any(x.ndim != 2 or x.shape[1] == 0 for x, _ in arrays):
        raise ValueError("expected two-dimensional embedding matrices")
    n = len(arrays[0][0])
    if any(len(x) != n for x, _ in arrays):
        raise ValueError("expected paired embeddings")
    vectors = np.empty((n, sum(x.shape[1] for x, _ in arrays)), dtype=np.float32)
    col = 0
    for x, w in arrays:
        view = vectors[:, col : col + x.shape[1]]
        for first in range(0, n, 1024):
            poll()
            rows = np.asarray(x[first : first + 1024], dtype=np.float32)
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError("embedding norms must be finite and positive")
            view[first : first + 1024] = (rows / norms) * np.float32(math.sqrt(w))
        col += x.shape[1]
    return vectors


class _UnionFind:
    def __init__(self, n: int):
        self.parents = list(range(n))

    def root(self, i: int) -> int:
        p = self.parents
        while i != p[i]:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def join(self, rows: np.ndarray, cols: np.ndarray) -> None:
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            a, b = self.root(i), self.root(j)
            if a != b:
                self.parents[max(a, b)] = min(a, b)


def _matches(vectors: np.ndarray, i: np.ndarray, j: np.ndarray, threshold: float) -> np.ndarray:
    left, right = vectors[i], vectors[j]
    cosine = np.einsum("ij,ij->i", left, right)
    keep = cosine >= threshold
    # Resolve float32 roundoff at the boundary without relaxing the threshold.
    near = np.abs(cosine - threshold) < 1e-5
    if near.any():
        a, b = left[near].astype(np.float64), right[near].astype(np.float64)
        scale = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        keep[near] = (a * b).sum(axis=1) >= scale * threshold
    return keep


class ANNVectorDeduplicator:
    """Find approximate neighbors and union only cosine-verified edges.

    Input can be one matrix or two paired modalities of different widths.
    As in trimodal clustering, weights apply to separately normalized cosines.
    Output labels are the smallest row in each connected component. Candidate
    search is approximate, so a true threshold edge may be missed. Counters
    refer to distinct unordered pairs from the most recent successful call.

    With fixed table count, embedding width and neighbor cap, sorted LSH
    takes O(N log N) time even for a single hot bucket. The vectors and
    indices require linear space, separate from the bounded manifest stream.
    """

    def __init__(
        self,
        threshold: float = 0.96,
        *,
        shape_weight: float = 0.5,
        backend: str = "auto",
        max_neighbors: int = 64,
        tables: int = 24,
        bits: int | None = None,
        seed: int = 42,
        batch_size: int = 512,
    ):
        if backend not in {"auto", "faiss", "lsh"}:
            raise ValueError("expected auto, faiss or lsh")
        if not 0 < threshold <= 1 or not 0 <= shape_weight <= 1:
            raise ValueError("invalid threshold or modality weight")
        if min(tables, max_neighbors, batch_size) < 1 or (bits is not None and not 1 <= bits <= 32):
            raise ValueError("invalid index parameters")
        self.threshold = threshold
        self.shape_weight = shape_weight
        self.backend = backend
        self.max_neighbors = max_neighbors
        self.tables = tables
        self.bits = bits
        self.seed = seed
        self.batch_size = batch_size
        self.backend_used = ""
        self.candidates = self.verified_edges = 0

    def _lsh(self, x: np.ndarray, poll: Callable) -> Iterator[np.ndarray]:
        n, width = x.shape
        # Centering two rows puts them on opposite sides of every hyperplane.
        # A tiny corpus that fits the neighbor budget needs no pruning.
        if n <= min(64, self.max_neighbors + 1):
            i, j = np.tril_indices(n, k=-1)
            yield i * n + j
            return
        bits = self.bits or min(32, max(8, math.ceil(math.log2(n)) + 2))
        rng = np.random.default_rng(self.seed)
        planes = rng.standard_normal((width, self.tables * bits), dtype=np.float32)
        # Center only the signatures. Verify on the original unit vectors.
        center = x.mean(axis=0)
        offsets = center @ planes if np.linalg.norm(center) < 0.9 else 0.0
        powers = 1 << np.arange(bits, dtype=np.uint32)
        codes = np.empty((n, self.tables), dtype=np.uint32)
        for start in range(0, n, self.batch_size):
            poll()
            signs = (x[start : start + self.batch_size] @ planes) >= offsets
            codes[start : start + self.batch_size] = signs.reshape(-1, self.tables, bits) @ powers

        # Stable order gives each row a bounded range of *earlier* IDs per
        # bucket. Repeated signatures across tables cannot double-count edges.
        order = np.empty((self.tables, n), dtype=np.int64)
        ends = np.empty((n, self.tables), dtype=np.int64)
        counts = np.empty_like(ends)
        rank = np.arange(n)
        for k, column in enumerate(codes.T):
            poll()
            ids = np.argsort(column, kind="stable")
            keys = column[ids]
            starts = np.maximum.accumulate(np.where(np.r_[True, keys[1:] != keys[:-1]], rank, 0))
            order[k] = ids
            ends[ids, k] = rank + k * n
            counts[ids, k] = np.minimum(rank - starts, self.max_neighbors)

        for start in range(0, n, self.batch_size):
            poll()
            # Expand ragged ranges for this batch only, then unique the pair
            # keys before gathering any full-dimensional vectors.
            lengths = counts[start : start + self.batch_size].ravel()
            stop = ends[start : start + self.batch_size].ravel()
            cumulative = lengths.cumsum()
            offsets = np.repeat(stop - cumulative, lengths) + np.arange(cumulative[-1])
            rows = start + np.repeat(np.arange(len(lengths)), lengths) // self.tables
            yield np.unique(rows * n + order.ravel()[offsets])

    def _hnsw(self, x: np.ndarray, faiss: Any, poll: Callable) -> np.ndarray:
        n, width = x.shape
        index = faiss.IndexHNSWFlat(width, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 96
        index.hnsw.efSearch = max(128, self.max_neighbors)
        for start in range(0, n, self.batch_size):
            poll()
            index.add(x[start : start + self.batch_size])
        pairs = []
        for start in range(0, n, self.batch_size):
            poll()
            _, neighbors = index.search(
                x[start : start + self.batch_size], min(n, self.max_neighbors + 1)
            )
            rows = np.arange(start, start + len(neighbors))[:, None]
            valid = (neighbors >= 0) & (neighbors != rows)
            keys = np.maximum(rows, neighbors) * n + np.minimum(rows, neighbors)
            pairs.append(keys[valid])
        return np.unique(np.concatenate(pairs))

    def cluster(
        self,
        dino: np.ndarray,
        shapes: np.ndarray | None = None,
        *,
        guard: NodeHealthGuard | None = None,
    ) -> np.ndarray:
        def poll():
            if guard is not None:
                guard.poll({"verified_edges": self.verified_edges, "candidates": self.candidates})

        self.candidates = self.verified_edges = 0
        poll()
        x = _unit_vectors(dino, shapes, self.shape_weight, poll)
        n = len(x)
        if not n:
            return np.empty(0, dtype=np.int64)
        self.backend_used = "lsh"
        if self.backend != "lsh":
            try:
                import faiss
            except ImportError:
                if self.backend == "faiss":
                    raise
            else:
                self.backend_used = "faiss"
        groups = _UnionFind(n)
        if self.backend_used == "faiss":
            initial_threads = faiss.omp_get_max_threads()

            def limit_threads():
                poll()
                if guard is not None:
                    faiss.omp_set_num_threads(min(initial_threads, guard.active_workers))

            try:
                batches = (self._hnsw(x, faiss, limit_threads),)
            finally:
                if guard is not None:
                    faiss.omp_set_num_threads(initial_threads)
        else:
            batches = self._lsh(x, poll)
        for pairs in batches:
            for start in range(0, len(pairs), self.batch_size):
                poll()
                i, j = np.divmod(pairs[start : start + self.batch_size], n)
                keep = _matches(x, i, j, self.threshold)
                groups.join(i[keep], j[keep])
                self.candidates += len(i)
                self.verified_edges += int(keep.sum())
        return np.fromiter((groups.root(i) for i in range(n)), dtype=np.int64, count=n)
