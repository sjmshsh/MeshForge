"""Evidence-based split protection and a transactional, column-level cache."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord


@dataclass(frozen=True)
class CrossModalRecord:
    """One independently identified asset. Missing modalities must be left absent.

    Supply comparable features from a single model revision per space. Each row
    of dino, siglip_image and views describes the same view. Store video frames
    in playback order in clip (DINO features) and frames (grayscale thumbnails).
    Only use source_id for a trusted, namespaced identity, never a class name.
    """

    asset_id: str
    source_id: str | None = None
    content_sha256: str | None = None
    drive_id: str | None = None
    interval: tuple[float, float] | None = None
    points: np.ndarray | None = None
    uni3d: np.ndarray | None = None
    dino: np.ndarray | None = None
    siglip_image: np.ndarray | None = None
    siglip_text: np.ndarray | None = None
    views: np.ndarray | None = None
    clip: np.ndarray | None = None
    frames: np.ndarray | None = None

    def __post_init__(self):
        if not self.asset_id.strip():
            raise ValueError("Missing asset ID")
        if self.content_sha256 is not None:
            _check_digest(self.content_sha256)
        if self.interval is not None:
            start, end = self.interval
            if not self.drive_id or not np.isfinite([start, end]).all() or not start < end:
                raise ValueError("Expected a drive and finite half-open time interval")
        for features, thumbnails in ((self.dino, self.views), (self.clip, self.frames)):
            if thumbnails is not None and (
                features is None or len(_unit_rows(features)) != len(thumbnails)
            ):
                raise ValueError("Each thumbnail needs its own DINO feature")

    @cached_property
    def geometry(self):
        return None if self.points is None else _Geometry(self.points)

    @cached_property
    def vectors(self) -> dict[str, np.ndarray]:
        signals = {}
        for name in ("uni3d", "dino", "siglip_image", "siglip_text", "clip"):
            value = getattr(self, name)
            if value is not None:
                signals[name] = _unit_rows(_unit_rows(value).mean(0))[0]
        if self.geometry is not None:
            signals["shape"] = self.geometry.signature
        return signals


class CrossModalEncoder:
    """Optional annotation stack. Load each model lazily, including for image-only input."""

    def __init__(self, *, device="cuda", uni3d_path=None, dino_path=None, siglip_path=None):
        from meshforge.ops.align_dedup import AlignDedupOp

        self.device = device
        self.uni3d_path = uni3d_path
        self.visual = AlignDedupOp(
            device=device, dinov2_model_path=dino_path, clip_model_path=siglip_path
        )

    @cached_property
    def _point(self):
        from meshforge.annotate.trimodal import _load_uni3d

        return _load_uni3d(self.uni3d_path, self.device)

    def encode_mesh(self, asset_id, path, *, images=(), caption=None, **metadata):
        """Use the same renders as the annotation stack to bridge 3D to image and text."""
        from meshforge.annotate.trimodal import sample_colored_points

        return self.encode(
            asset_id, xyzrgb=sample_colored_points(path), images=images, caption=caption, **metadata
        )

    def encode(self, asset_id, *, xyzrgb=None, images=(), caption=None, video=False, **metadata):
        """Encode normalized XYZRGB surface samples, RGB PIL views and/or text."""
        import torch
        from PIL import Image

        features = {}
        with torch.inference_mode():
            if xyzrgb is not None:
                points = torch.as_tensor(xyzrgb, device=self.device, dtype=torch.float32)
                if points.ndim != 2 or points.shape[1] != 6 or len(points) < 512:
                    raise ValueError("Uni3D requires at least 512 XYZRGB samples")
                features["points"] = np.asarray(xyzrgb)[:, :3]
                features["uni3d"] = self._point(points)[0].float().cpu().numpy()
            if caption or images:
                model, processor = self.visual._clip

                def project(method, **inputs):
                    batch = processor(**inputs, return_tensors="pt").to(self.device)
                    output = method(**batch)
                    return getattr(output, "pooler_output", output).float().cpu().numpy()

                if caption:
                    features["siglip_text"] = project(
                        model.get_text_features,
                        text=[caption],
                        padding="max_length",
                        truncation=True,
                    )[0]
                if images:
                    thumbnails = np.stack(
                        [
                            np.asarray(im.convert("L").resize((48, 48), Image.Resampling.BILINEAR))
                            for im in images
                        ]
                    )
                    features["frames" if video else "views"] = thumbnails
                    features["clip" if video else "dino"] = self.visual._dino_features(images)
                    features["siglip_image"] = np.concatenate(
                        [
                            project(model.get_image_features, images=images[i : i + 8])
                            for i in range(0, len(images), 8)
                        ]
                    )
        return CrossModalRecord(asset_id, **features, **metadata)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def column_digest(value) -> str:
    """SHA-256 of raw bytes or deterministic JSON data, independent of dict ordering."""
    return sha256(value if isinstance(value, bytes) else _canonical(value)).hexdigest()


def _file_sha(source: bytes | str | Path) -> str:
    if isinstance(source, bytes):
        return column_digest(source)
    with Path(source).open("rb") as stream:
        return file_hexdigest(stream)


def _check_digest(value):
    if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("Expected a SHA-256 hex digest")


@dataclass(frozen=True)
class ColumnOperator:
    """Immutable per-run snapshot. Refresh from files on each run, even for identical paths.

    Declare only relevant inputs, including runtime and model configuration in
    params. A calibration-independent operator should keep calib_version empty.
    rights_state is the version of an active grant. Withdraw grants with revoke_assets.
    """

    operator_code_sha: str
    weights_sha: str
    params_sha: str
    seed: int = 0
    calib_version: str = ""
    rights_state: str = "granted"

    def __post_init__(self):
        for value in (self.operator_code_sha, self.weights_sha, self.params_sha):
            _check_digest(value)
        if not self.rights_state.strip() or self.rights_state.strip().casefold() in {
            "revoked",
            "denied",
            "unknown",
        }:
            raise PermissionError("An active grant is required")

    @classmethod
    def from_files(cls, code, *, weights=b"", params=None, **versions) -> ColumnOperator:
        """Read actual file contents or accept immutable bytes for embedded operators."""
        return cls(_file_sha(code), _file_sha(weights), column_digest(params), **versions)

    @cached_property
    def _revision(self) -> bytes:
        return _canonical(
            [
                self.operator_code_sha,
                self.weights_sha,
                self.params_sha,
                self.seed,
                self.calib_version,
                self.rights_state,
            ]
        )

    def cache_key(self, input_col_digest: str, parent_artifact_hashes: Sequence[str] = ()) -> str:
        """Ordered parents matter. Fixed-width input digests precede the revision tuple."""
        _check_digest(input_col_digest)
        parent_artifact_hashes = tuple(parent_artifact_hashes)
        for parent in parent_artifact_hashes:
            _check_digest(parent)
        prefix = bytes.fromhex(input_col_digest + "".join(parent_artifact_hashes))
        return sha256(len(prefix).to_bytes(8, "big") + prefix + self._revision).hexdigest()


@dataclass(frozen=True)
class ColumnArtifact:
    """Receipt, not a bearer token. Recheck liveness with graph.read before use."""

    asset_id: str
    column: str
    cache_key: str
    artifact_hash: str
    hit: bool

    @staticmethod
    def digest(asset_id: str, column: str, kind: str, key: str, value: bytes) -> str:
        # Identical pixels with different owners must retain distinct revocation paths.
        return sha256(_canonical([asset_id, column, kind, key]) + value).hexdigest()


class ColumnLineageGraph:
    """One live revision per (asset, column), with transactional reverse dependencies.

    Store *all* managed payloads (including manifests, indexes and exports) here.
    A receipt alone cannot publish an artifact. Reads resolve against the live
    graph. Revocation removes payloads and edges atomically and keeps only deny
    records and historical model impact. Outside copies and trained parameters
    cannot be recalled by a cache. Use a local SQLite file, one connection per
    writer, and bounded batches. Replaying committed work is idempotent.
    """

    def __init__(self, path: str | Path = ":memory:"):
        self._db = sqlite3.connect(path, isolation_level=None, timeout=30)
        self._db.executescript("""
            PRAGMA foreign_keys=ON;
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            PRAGMA secure_delete=ON;
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-32768;
            CREATE TABLE IF NOT EXISTS artifact(
                id INTEGER PRIMARY KEY, asset TEXT NOT NULL, col TEXT NOT NULL,
                kind TEXT NOT NULL, key BLOB NOT NULL, digest BLOB NOT NULL,
                payload BLOB NOT NULL, UNIQUE(asset,col)
            );
            CREATE TABLE IF NOT EXISTS edge(
                parent INTEGER REFERENCES artifact ON DELETE CASCADE,
                child INTEGER REFERENCES artifact ON DELETE CASCADE,
                PRIMARY KEY(parent,child)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS upstream ON edge(child,parent);
            CREATE TABLE IF NOT EXISTS revoked(asset TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS family(
                asset TEXT PRIMARY KEY, root TEXT NOT NULL, stamp TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS members ON family(root);
            CREATE TABLE IF NOT EXISTS impact(
                asset TEXT, run TEXT, PRIMARY KEY(asset,run)
            ) WITHOUT ROWID;
            CREATE TEMP TABLE targets(asset TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TEMP TABLE inputs(id INTEGER PRIMARY KEY);
            CREATE TEMP TABLE changed_families(root TEXT PRIMARY KEY) WITHOUT ROWID;
        """)

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def batch(self):
        """Commit one checkpoint. Propagate errors to roll back the entire batch."""
        if self._db.in_transaction:
            yield
            return
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    def _allowed(self, asset):
        if not isinstance(asset, str) or not asset.strip():
            raise ValueError("Expected a non-empty asset ID")
        if self._db.execute("SELECT 1 FROM revoked WHERE asset=?", (asset,)).fetchone():
            raise PermissionError("Asset revoked")

    def _resolve(self, ref: ColumnArtifact, *, payload=False):
        result = self._db.execute(
            "SELECT "
            + ("payload" if payload else "id")
            + " FROM artifact WHERE asset=? AND col=? AND digest=? AND key=?",
            (
                ref.asset_id,
                ref.column,
                bytes.fromhex(ref.artifact_hash),
                bytes.fromhex(ref.cache_key),
            ),
        ).fetchone()
        if result is None:
            raise PermissionError("Missing, stale or revoked artifact")
        return result[0]

    def read(self, ref: ColumnArtifact) -> bytes:
        return self._resolve(ref, payload=True)

    def lookup(self, asset_id: str, column: str) -> ColumnArtifact | None:
        """Locate a current dependency. Use materialize to validate a new input revision."""
        row = self._db.execute(
            "SELECT key,digest FROM artifact WHERE asset=? AND col=?", (asset_id, column)
        ).fetchone()
        if row:
            return ColumnArtifact(asset_id, column, row[0].hex(), row[1].hex(), True)
        return None

    def _invalidate(self, roots, args=()):
        # Compute the closure before FK cascades remove any links. UNION also
        # deduplicates shared descendants in a diamond-shaped dependency graph.
        self._db.execute(
            f"""
            WITH RECURSIVE doomed(id) AS (
                {roots}
                UNION SELECT e.child FROM edge e JOIN doomed d ON e.parent=d.id
            ) DELETE FROM artifact WHERE id IN (SELECT id FROM doomed)
        """,
            args,
        )
        return self._db.execute("SELECT changes()").fetchone()[0]

    def family(self, asset_id: str) -> str:
        self._allowed(asset_id)
        row = self._db.execute("SELECT root FROM family WHERE asset=?", (asset_id,)).fetchone()
        return row[0] if row else asset_id

    def _refresh_family(self, root: str) -> int:
        # Hash the ordered JSON member list incrementally. Neither large families
        # nor the invalidated dependency closure need a Python set of all IDs.
        digest = sha256(b"[")
        first = None
        count = 0
        for (member,) in self._db.execute(
            "SELECT asset FROM family WHERE root=? ORDER BY asset", (root,)
        ):
            if count:
                digest.update(b",")
            else:
                first = member
            digest.update(_canonical(member))
            count += 1
        if not count:
            return 0
        digest.update(b"]")
        removed = self._invalidate(
            """
            SELECT id FROM artifact WHERE asset IN (SELECT asset FROM family WHERE root=?)
            AND kind IN ('split','sampler','eval_report')
        """,
            (root,),
        )
        if count == 1:
            self._db.execute("DELETE FROM family WHERE root=?", (root,))
        else:
            self._db.execute(
                "UPDATE family SET root=?,stamp=? WHERE root=?", (first, digest.hexdigest(), root)
            )
        return removed

    def merge_families(self, left: str, right: str) -> int:
        """Invalidate both sides, even when the old canonical representative survives."""
        with self.batch():
            a, b = self.family(left), self.family(right)
            if a == b:
                return 0
            self._db.executemany("INSERT OR IGNORE INTO family VALUES(?,?,'')", ((a, a), (b, b)))
            self._db.execute("UPDATE family SET root=? WHERE root=?", (a, b))
            return self._refresh_family(a)

    def materialize(
        self,
        asset_id: str,
        column: str,
        operator: ColumnOperator,
        input_col_digest: str,
        compute: Callable[[], bytes],
        *,
        parents: Sequence[ColumnArtifact] = (),
        kind: str = "cache",
    ) -> ColumnArtifact:
        """Compute only on a miss. Declare every parent, including cross-asset inputs.

        Attach split decisions to their source asset using kind="split". Global
        samplers and reports must depend on these decisions. Callbacks are pure,
        returning payload bytes without publishing external side effects.
        """
        if not column or not kind:
            raise ValueError("Missing column name or artifact kind")
        with self.batch():
            self._allowed(asset_id)
            parents = tuple(parents)
            parent_ids = [self._resolve(p) for p in parents]
            hashes = [p.artifact_hash for p in parents]
            if kind in {"split", "sampler", "eval_report"}:
                family = self._db.execute(
                    "SELECT stamp FROM family WHERE asset=?", (asset_id,)
                ).fetchone()
                if family:
                    hashes.append(family[0])
            key = operator.cache_key(input_col_digest, hashes)
            old = self._db.execute(
                "SELECT id,kind,key,digest FROM artifact WHERE asset=? AND col=?",
                (asset_id, column),
            ).fetchone()
            if old and old[1] == kind and old[2].hex() == key:
                return ColumnArtifact(asset_id, column, key, old[3].hex(), True)
            value = compute()
            if not isinstance(value, bytes):
                raise TypeError("Expected bytes from column operator")
            if old:
                self._invalidate("SELECT ?", (old[0],))
                # A candidate parent downstream of this column would form a cycle.
                for p in parents:
                    self._resolve(p)
            digest = ColumnArtifact.digest(asset_id, column, kind, key, value)
            row = self._db.execute(
                "INSERT INTO artifact(asset,col,kind,key,digest,payload) VALUES(?,?,?,?,?,?)",
                (asset_id, column, kind, bytes.fromhex(key), bytes.fromhex(digest), value),
            ).lastrowid
            if parent_ids:
                self._db.executemany(
                    "INSERT INTO edge VALUES(?,?)", ((p, row) for p in set(parent_ids))
                )
            return ColumnArtifact(asset_id, column, key, digest, False)

    def process_record(
        self,
        record: AssetRecord,
        operator: ColumnOperator,
        processor: Callable,
        *,
        column: str = "record",
    ) -> AssetRecord:
        """Per-record alternative to the shard runner's asset-ID completion ticket.

        Rehash the mesh and validate the processor revision on every replay.
        Use materialize for narrower projections and extra file dependencies.
        """
        asset_id = record.asset_id
        self._allowed(asset_id)

        def process():
            result = processor(record.model_copy(deep=True))
            if not isinstance(result, AssetRecord) or result.asset_id != asset_id:
                raise ValueError("Processor changed record identity")
            if result.audit and not result.audit.loadable:
                raise ValueError("Processor returned an unloadable mesh")
            return _canonical(result.to_dict())

        source = column_digest([record.to_dict(), _file_sha(record.mesh_path)])
        receipt = self.materialize(asset_id, column, operator, source, process)
        return AssetRecord.model_validate_json(self.read(receipt))

    def record_run(self, run_id: str, inputs: Iterable[ColumnArtifact]) -> None:
        """Snapshot consumption before invalidation can remove intermediate edges."""
        with self.batch():
            self._db.execute("DELETE FROM inputs")
            self._db.executemany(
                "INSERT OR IGNORE INTO inputs VALUES(?)", ((self._resolve(ref),) for ref in inputs)
            )
            if not run_id or not self._db.execute("SELECT 1 FROM inputs LIMIT 1").fetchone():
                raise ValueError("A named model run must consume at least one artifact")
            self._db.execute(
                """
                WITH RECURSIVE used(id) AS (
                    SELECT id FROM inputs
                    UNION SELECT e.parent FROM edge e JOIN used u ON e.child=u.id
                ) INSERT OR IGNORE INTO impact
                SELECT asset,? FROM artifact JOIN used USING(id)
                UNION ALL
                SELECT sibling.asset,? FROM used
                JOIN artifact a USING(id)
                JOIN family f ON f.asset=a.asset
                JOIN family sibling ON sibling.root=f.root
                WHERE a.kind IN ('split','sampler','eval_report')
            """,
                (run_id, run_id),
            )

    def revoke_assets(self, asset_ids: Iterable[str]) -> list[str]:
        """Atomically deny re-ingestion and remove every reachable live artifact.

        The returned model run IDs include historical consumers of old revisions.
        Repeat revocations are idempotent, including after a process restart.
        """
        if isinstance(asset_ids, str):
            asset_ids = (asset_ids,)

        def targets():
            for asset in asset_ids:
                if not isinstance(asset, str) or not asset.strip():
                    raise ValueError("Expected a non-empty asset ID")
                yield (asset,)

        with self.batch():
            self._db.execute("DELETE FROM targets")
            self._db.executemany("INSERT OR IGNORE INTO targets VALUES(?)", targets())
            self._db.execute("INSERT OR IGNORE INTO revoked SELECT asset FROM targets")
            self._invalidate("SELECT id FROM artifact WHERE asset IN (SELECT asset FROM targets)")
            # A revoked representative must not leak back into a survivor's split.
            self._db.execute("DELETE FROM changed_families")
            self._db.execute("""
                INSERT OR IGNORE INTO changed_families
                SELECT root FROM family WHERE asset IN (SELECT asset FROM targets)
            """)
            self._db.execute("DELETE FROM family WHERE asset IN (SELECT asset FROM targets)")
            for (root,) in self._db.execute("SELECT root FROM changed_families"):
                self._refresh_family(root)
            return [
                r[0]
                for r in self._db.execute("""
                SELECT DISTINCT run FROM impact WHERE asset IN (SELECT asset FROM targets)
                ORDER BY run
            """)
            ]


def _unit_rows(features) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(features, dtype=np.float64))
    if rows.ndim != 2 or min(rows.shape) == 0:
        raise ValueError("Expected nonempty vectors")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or norms.min() <= 0:
        raise ValueError("Invalid embedding")
    return rows / norms


class _Geometry:
    def __init__(self, points):
        points = np.asarray(points, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 4
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected at least four finite 3D points")
        centered = points - points.mean(0)
        radii = np.linalg.norm(centered, axis=1)
        rms = np.sqrt(np.mean(radii**2))
        if rms <= 0 or np.linalg.matrix_rank(centered) < 2:
            raise ValueError("Degenerate geometry")
        radii = np.sort(radii / rms)
        values, axes = np.linalg.eigh(centered.T @ centered)
        axes[:, 0] *= np.linalg.det(axes)
        self.xyz = (centered / rms) @ axes
        self.axes = np.sqrt(np.maximum(0, values / values.sum()))
        self.signature = _unit_rows(
            np.r_[self.axes * 4, np.quantile(radii, np.linspace(0.05, 0.95, 12))]
        )[0]
        # Deliberately a recall hint. A reflection or a different arrangement
        # of samples on the same sphere can have the same radial histogram.
        self.fingerprint = column_digest(np.round(radii, 5).astype("<f8").tobytes())

    @cached_property
    def tree(self):
        from scipy.spatial import cKDTree

        return cKDTree(self.xyz)

    def _anchor_rotations(self, other):
        """Extra rigid frames for repeated PCA eigenvalues, e.g. the corners of a cube."""

        def basis(u, v):
            normal = np.cross(u, v)
            normal = normal / np.linalg.norm(normal)
            axis = u / np.linalg.norm(u)
            return np.stack([axis, np.cross(normal, axis), normal])

        radii = np.linalg.norm(self.xyz, axis=1)
        first = self.xyz[radii.argmax()]
        second = self.xyz[np.linalg.norm(np.cross(self.xyz, first), axis=1).argmax()]
        if np.linalg.norm(np.cross(first, second)) < 1e-10:
            return
        frame = basis(first, second)
        lengths = np.linalg.norm(other.xyz, axis=1)
        # Bound the number of hypotheses even for a densely sampled sphere.
        for a in other.xyz[np.isclose(lengths, radii.max())][:8]:
            candidates = np.isclose(lengths, np.linalg.norm(second)) & np.isclose(
                other.xyz @ a, first @ second
            )
            for b in other.xyz[candidates][:8]:
                if np.linalg.norm(np.cross(a, b)) > 1e-10:
                    yield frame.T @ basis(a, b)

    def align(self, other):
        """Symmetric Chamfer in units of object RMS radius and a proper rotation."""
        # Search only proper rotations. Near-equal eigenvalues can swap axes.
        sample = self.xyz[np.linspace(0, len(self.xyz) - 1, min(512, len(self.xyz)), dtype=int)]
        best = np.inf
        for order in permutations(range(3)):
            if order != (0, 1, 2) and np.max(abs(self.axes[list(order)] - other.axes)) > 0.10:
                continue
            basis = np.eye(3)[:, order]
            parity = np.linalg.det(basis)
            for a, b in product((-1, 1), repeat=2):
                rotation = basis * [a, b, a * b * parity]
                error = other.tree.query(sample @ rotation)[0].mean()
                if error < best:
                    best, aligned = error, rotation
        if best > 1e-8 and self.fingerprint == other.fingerprint:
            for rotation in self._anchor_rotations(other):
                error = other.tree.query(sample @ rotation)[0].mean()
                if error < best:
                    best, aligned = error, rotation
                if best < 1e-8:
                    break
        # A few point-to-point ICP steps refine the PCA initialization.
        probe = self.xyz[:: max(1, len(self.xyz) // 2048)]
        for _ in range(6):
            if best < 1e-9:
                break
            target = other.xyz[other.tree.query(probe @ aligned)[1]]
            u, _, vt = np.linalg.svd(probe.T @ target)
            u[:, -1] *= np.linalg.det(u @ vt)
            aligned = u @ vt
        forward = other.tree.query(self.xyz @ aligned)[0]
        reverse = self.tree.query(other.xyz @ aligned.T)[0]
        return float((forward.mean() + reverse.mean()) * 0.5), aligned

    def _surface(self, probes):
        neighbors = self.xyz[self.tree.query(probes, k=8)[1]]
        center = neighbors.mean(axis=1)
        offsets = neighbors - center[:, None]
        normals = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)[1][:, :, 0]
        return normals, ((probes - center) * normals).sum(axis=1)

    def refine(self, other, rotation):
        """Point-to-plane ICP handles independent resampling of the same surface."""
        from scipy.spatial.transform import Rotation

        translation = np.zeros(3)
        probes = self.xyz[:: max(1, len(self.xyz) // 1024)]
        for _ in range(5):
            current = probes @ rotation + translation
            normals, residual = other._surface(current)
            system = np.column_stack((np.cross(current, normals), normals))
            delta = np.linalg.lstsq(system, -residual, rcond=1e-6)[0]
            update = Rotation.from_rotvec(delta[:3]).as_matrix().T
            rotation = rotation @ update
            translation = translation @ update + delta[3:]
        forward = self.xyz @ rotation + translation
        reverse = (other.xyz - translation) @ rotation.T
        distance = (other.tree.query(forward)[0].mean() + self.tree.query(reverse)[0].mean()) / 2
        errors = [
            np.quantile(abs(target._surface(p[:: max(1, len(p) // 1024)])[1]), 0.9)
            for target, p in ((other, forward), (self, reverse))
        ]
        return float(distance), float(max(errors))


def canonical_geometry_fingerprint(points: np.ndarray) -> str:
    """Order-, translation-, scale- and rotation-invariant candidate fingerprint."""
    return _Geometry(points).fingerprint


def _crop_descriptors(image):
    """Contrast-normalized spatial detail for full frames and nested central crops."""
    from PIL import Image

    pixels = np.asarray(image)
    if pixels.ndim != 2 or min(pixels.shape) < 12 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite grayscale thumbnail of at least 12x12")
    frame = Image.fromarray(pixels.astype(np.float32))
    w, h = frame.size
    crops = []
    for frac in np.linspace(0, 0.16, 13):
        box = (frac * w, frac * h, (1 - frac) * w, (1 - frac) * h)
        crops.append(np.asarray(frame.resize((32, 32), Image.Resampling.BILINEAR, box=box)))
    stack = np.asarray(crops)
    # Limit the influence of strong silhouette edges. Same-shaped packaging
    # can otherwise dominate completely different detail on the front panel.
    detail = np.stack(np.gradient(stack, axis=(1, 2)), axis=-1)
    detail /= np.sqrt(
        (detail**2).sum(axis=-1, keepdims=True) + (0.02 * np.ptp(pixels)) ** 2 + 1e-12
    )
    detail = detail.reshape(len(stack), -1)
    return detail / np.maximum(np.linalg.norm(detail, axis=1, keepdims=True), 1e-8)


def _matches_views(a, b, *, temporal=False):
    """Confirm multiple independent views or an ordered, contiguous temporal span."""
    from scipy.optimize import linear_sum_assignment

    left, images = (a.clip, a.frames) if temporal and a.clip is not None else (a.dino, a.views)
    right, other = (b.clip, b.frames) if temporal and b.clip is not None else (b.dino, b.views)
    if images is None or other is None:
        return False
    x, y = _unit_rows(left), _unit_rows(right)
    sim = x @ y.T
    if temporal:
        if len(x) > len(y):
            return _matches_views(b, a, temporal=True)
        if len(x) < 3:
            return False
        # Enforce one common offset and stride. Isolated frame hits are insufficient.
        i = np.arange(len(x))
        paths = (
            i * step + offset for step in (1, 2) for offset in range(len(y) - step * (len(x) - 1))
        )
        j = max(paths, key=lambda path: sim[i, path].mean())
    else:
        i, j = linear_sum_assignment(sim, maximize=True)
    verified = []
    matched = 0
    for u, v in zip(i, j, strict=True):
        if sim[u, v] < 0.72:
            if temporal:
                return False
            continue
        p, q = _crop_descriptors(images[u]), _crop_descriptors(other[v])
        score = max((p @ q[0]).max(), (q @ p[0]).max())
        if score < 0.95:
            if temporal:
                return False
            continue
        matched += 1
        if all(x[u] @ x[k] < 0.998 for k in verified):
            verified.append(u)
        if not temporal and len(verified) >= 2 and matched > len(i) // 2:
            return True
    return temporal and len(verified) >= 2


@dataclass(frozen=True)
class ContaminationDecision:
    train_id: str
    eval_id: str
    action: str
    evidence: str
    scores: dict[str, float]


def _exact(a, b):
    if a.asset_id == b.asset_id or (a.source_id and a.source_id == b.source_id):
        return "identity"
    if (
        a.content_sha256
        and b.content_sha256
        and a.content_sha256.lower() == b.content_sha256.lower()
    ):
        return "sha256"
    if (
        a.interval
        and b.interval
        and a.drive_id == b.drive_id
        and max(a.interval[0], b.interval[0]) < min(a.interval[1], b.interval[1])
    ):
        return "overlapping_drive_time"
    return None


# Only compare modalities known to share coordinates. Image/text share SigLIP,
# whereas Uni3D and DINO require a reference asset that provides both spaces.
_SPACES = (
    ("uni3d", "uni3d"),
    ("shape", "shape"),
    ("dino", "dino"),
    ("siglip_image", "siglip_image"),
    ("siglip_text", "siglip_text"),
    ("siglip_image", "siglip_text"),
    ("siglip_text", "siglip_image"),
    ("clip", "clip"),
    ("clip", "dino"),
    ("dino", "clip"),
)


class CrossModalContaminationGuard:
    """Recall candidates across splits, then separate proof from semantic similarity.

    Quarantine is a hold for human review. Do not union these pairs or publish
    them as clean. Attach a graph to cascade confirmed merges to split consumers.
    Use exact retrieval for small evaluation pools. ANN uses a bounded relative
    Euclidean distance error on unit vectors, followed by exact verification.
    """

    def __init__(
        self,
        *,
        top_k: int = 5,
        max_chamfer: float = 0.022,
        lineage: ColumnLineageGraph | None = None,
    ):
        if top_k < 1 or not 0 < max_chamfer < 1:
            raise ValueError("Invalid recall depth or geometry threshold")
        self.top_k = top_k
        self.max_chamfer = max_chamfer
        self.lineage = lineage

    def candidates(
        self,
        train: Iterable[CrossModalRecord],
        evaluation: Sequence[CrossModalRecord],
        *,
        search="exact",
    ):
        """Yield (training record, evaluation record) once per candidate pair."""
        from scipy.spatial import cKDTree

        if search not in {"exact", "ann"}:
            raise ValueError("Expected exact or ann search")

        def signatures(item, name):
            yield item.vectors[name]
            if name == "clip":
                # A short copied passage can disappear in the full-video mean.
                yield from _unit_rows(item.clip)

        lookups = {}
        for j, e in enumerate(evaluation):
            for tag, value in self._keys(e):
                lookups.setdefault((tag, value), set()).add(j)
        indexes = {}
        for name in sorted({name for _, name in _SPACES}):
            ids, vectors = [], []
            for j, e in enumerate(evaluation):
                if name in e.vectors:
                    for vector in signatures(e, name):
                        ids.append(j)
                        vectors.append(vector)
            if ids:
                data = np.stack(vectors)
                indexes[name] = (np.array(ids), data, cKDTree(data) if search == "ann" else None)
        for t in train:
            hits = set()
            for tag, value in self._keys(t):
                hits.update(lookups.get((tag, value), ()))
            for left, right in _SPACES:
                if left not in t.vectors or right not in indexes:
                    continue
                ids, bank, tree = indexes[right]
                k = min(len(ids), self.top_k)
                for query in signatures(t, left):
                    if tree is None:
                        nearest = np.argsort(-(bank @ query), kind="stable")[:k]
                    else:
                        nearest = np.atleast_1d(tree.query(query, k=k, eps=0.2)[1])
                    hits.update(ids[nearest])
            for j in sorted(hits):
                yield t, evaluation[j]

    @staticmethod
    def _keys(item):
        yield "asset", item.asset_id
        if item.source_id:
            yield "source", item.source_id
        if item.content_sha256:
            yield "content", item.content_sha256.lower()
        if item.geometry is not None:
            yield "geometry", item.geometry.fingerprint
        if item.interval:
            yield "drive", item.drive_id

    def compare(self, a: CrossModalRecord, b: CrossModalRecord) -> ContaminationDecision:
        scores = {}

        def verdict(action, reason):
            if action == "merge" and self.lineage is not None:
                self.lineage.merge_families(a.asset_id, b.asset_id)
            return ContaminationDecision(a.asset_id, b.asset_id, action, reason, scores)

        if exact := _exact(a, b):
            return verdict("merge", exact)
        for left, right in _SPACES:
            if left in a.vectors and right in b.vectors:
                score = float(np.clip(a.vectors[left] @ b.vectors[right], -1, 1))
                scores[left if left == right else left + "_" + right] = score
        strong = None
        if scores.get("dino", 0) >= 0.70 and _matches_views(a, b):
            strong = "verified_views"
        if (a.clip is not None or b.clip is not None) and _matches_views(a, b, temporal=True):
            strong = "aligned_clip"
        if "shape" in scores:
            x, y = a.geometry, b.geometry
            equal = x.fingerprint == y.fingerprint
            if equal or scores["shape"] > 0.992:
                distance, rotation = x.align(y)
                scores["chamfer"] = distance
                if distance < 1e-6 and equal:
                    return verdict("merge", "canonical_geometry")
                if distance <= self.max_chamfer and strong:
                    return verdict("merge", "aligned_geometry")
                if "dino" not in scores and scores.get("uni3d", 1) >= 0.50:
                    if distance <= min(self.max_chamfer, 0.003):
                        return verdict("merge", "aligned_geometry")
                    if distance <= self.max_chamfer * 2 and min(len(x.xyz), len(y.xyz)) >= 512:
                        refined, p90 = x.refine(y, rotation)
                        scores.update(refined_chamfer=refined, surface_p90=p90)
                        if refined <= self.max_chamfer and p90 <= 0.005:
                            return verdict("merge", "aligned_surface")
                if strong and distance > 0.12:
                    return verdict("quarantine", "conflicting_geometry")
            elif strong:
                return verdict("quarantine", "conflicting_geometry")
        if strong:
            return verdict("merge", strong)
        if (
            scores.get("chamfer", 1) <= 2 * self.max_chamfer
            or any(
                scores.get(k, 0) >= 0.82
                for k in ("uni3d", "dino", "siglip_image", "clip", "clip_dino", "dino_clip")
            )
            or scores.get("siglip_text", 0) >= 0.55
            or max(
                scores.get("siglip_image_siglip_text", 0), scores.get("siglip_text_siglip_image", 0)
            )
            >= 0.18
        ):
            return verdict("quarantine", "weak_or_ambiguous")
        if not scores and not (a.interval and b.interval):
            return verdict("quarantine", "no_shared_modality")
        return verdict("distinct", "insufficient_similarity")

    def scan(self, train, evaluation, *, search="exact"):
        """Stream evidentiary decisions for the retrieved cross-split candidates."""
        for a, b in self.candidates(train, evaluation, search=search):
            yield self.compare(a, b)


@dataclass(frozen=True)
class PixelFinding:
    """A detector-supplied opaque track identifier, never recognized text."""

    kind: str
    track_id: int

    def __post_init__(self):
        if self.kind not in {"face", "plate", "text", "watermark", "coordinates"}:
            raise ValueError("Unknown privacy finding")
        if not isinstance(self.track_id, int):
            raise TypeError("Expected an opaque integer track ID")


@dataclass(frozen=True)
class PixelEvent:
    kind: str
    first_frame: int
    last_frame: int
    observed_frames: int
    both_detectors: bool


@dataclass(frozen=True)
class PixelAudit:
    frame_count: int
    events: tuple[PixelEvent, ...]

    @property
    def allowed(self) -> bool:
        return self.frame_count > 0 and not self.events


def audit_pixels(
    frames: Iterable[np.ndarray], detector: Callable, verifier: Callable
) -> PixelAudit:
    """Run independent detectors on final decoded RGB frames, including after redaction.

    Each callback takes (frame_index, RGB array) and yields PixelFinding values
    using common track IDs. Any hit, even single-frame or unconfirmed, blocks
    release. Errors propagate. The report retains no pixels or recognized text.
    """
    if detector is verifier:
        raise ValueError("Use an independent verification detector")
    tracks = {}
    count = 0
    for count, frame in enumerate(frames, 1):
        pixels = np.asarray(frame)
        if pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size or pixels.dtype != np.uint8:
            raise ValueError("Expected decoded RGB bytes")
        index = count - 1
        for source, detect in enumerate((detector, verifier)):
            for hit in detect(index, pixels.copy()):
                if not isinstance(hit, PixelFinding):
                    raise TypeError("Expected a pixel finding")
                first, last, seen, mask = tracks.get(hit, (index, -1, 0, 0))
                tracks[hit] = first, index, seen + int(last != index), mask | (1 << source)
    events = tuple(
        PixelEvent(hit.kind, first, last, seen, mask == 3)
        for hit, (first, last, seen, mask) in tracks.items()
    )
    return PixelAudit(count, events)
