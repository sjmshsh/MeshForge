"""Mine surviving branches, keeping measured symptoms separate from proven causes.

The temporary SQLite index grows on disk. RAM is bounded by a Parquet batch,
a fixed page cache and the requested split, independent of the number of rows.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from meshforge.contracts import AssetRecord

NORMALS = "inverted_closed_shell_normals"
UV = "uv_texture_slot_mismatch"
DUPLICATE = "duplicate_offset_shells"
AXIS = "bad_axis_transform"
DEBRIS = "orphan_loose_floaters"
ZERO_AREA = "exact_zero_area_triangles"
REPEATED = "repeated_oriented_index_triangles"
INDEX_COUNTS = {ZERO_AREA: "zero_area_count", REPEATED: "repeated_count"}
INDEX_LIMIT = 0.01
FAMILIES = (NORMALS, UV, DUPLICATE, AXIS, DEBRIS, ZERO_AREA, REPEATED)
TINY = 1e-4
COUNTEREXAMPLES = {
    NORMALS: ("open_boundary", "thin_sheet", "cloth", "double_sided", "nested_cavity"),
    UV: ("tiled_uv", "mirrored_uv", "shared_uv", "ambiguous_binding"),
    DUPLICATE: ("symmetric_parts", "cabinet_doors", "functional_part"),
    AXIS: ("pca_guess", "ambiguous_axis", "symmetric_parts"),
    DEBRIS: ("functional_part", "symmetric_parts", "cabinet_doors"),
    ZERO_AREA: ("empty_primitive", "unsafe_compaction", "dynamic_geometry"),
    REPEATED: ("empty_primitive", "blended_material", "dynamic_geometry"),
}


class ClusterKey(NamedTuple):
    source_format: str
    defect_signature: str
    failure_stage: str
    material_state: str


@dataclass(frozen=True)
class Cluster:
    key: ClusterKey
    population: str
    verified: bool
    records: int
    lineages: int


@dataclass(frozen=True)
class Sample:
    asset_id: str
    lineage: str
    telemetry: dict
    source_sha256: str | None = None


@dataclass(frozen=True)
class ClusterSplit:
    cluster: Cluster
    examples: tuple[Sample, ...]
    dev: tuple[Sample, ...]
    locked_test: tuple[Sample, ...]
    negative_controls: tuple[Sample, ...]

    def __post_init__(self):
        parts = self.examples, self.dev, self.locked_test, self.negative_controls
        if tuple(map(len, parts)) != (5, 15, 80, 300):
            raise ValueError("need 5 examples, 15 dev, 80 locked test and 300 controls")
        for attr in ("asset_id", "lineage"):
            identities = {getattr(r, attr) for cohort in parts for r in cohort}
            if len(identities) != 400 or not all(identities):
                raise ValueError(f"missing or overlapping {attr}")


def iter_records(source) -> Iterator[dict]:
    """Read JSONL, plain or lakehouse Parquet, AssetRecords and audit mappings."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".parquet", ".pq"}:
            from pyarrow.parquet import ParquetFile

            with ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=16, use_threads=False):
                    yield from iter_records(batch.to_pylist())
        else:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
    elif isinstance(source, AssetRecord):
        yield source.to_dict()
    elif isinstance(source, Mapping):
        if "record_json" in source:
            yield json.loads(source["record_json"])
        elif "asset_id" in source:
            yield dict(source)
        else:
            for key, audit in source.items():
                yield {"asset_id": key, "audit": audit}
    elif isinstance(source, Iterable):
        for row in source:
            yield from iter_records(row)
    else:
        raise TypeError("expected a path, record or iterable of records")


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def mechanism_allowed(family: str, facts: dict) -> bool:
    """Require positive evidence, even for explicitly labelled rows."""
    if any(facts.get(k) for k in COUNTEREXAMPLES[family]):
        return False
    if family in INDEX_COUNTS:
        n, k = facts.get("face_count"), facts.get(INDEX_COUNTS[family])
        return (
            facts.get("indexed_static") is True
            and all(facts.get(key) is False for key in COUNTEREXAMPLES[family])
            and type(k) is int
            and type(n) is int
            and 0 < k <= n * INDEX_LIMIT
        )
    if family == NORMALS:
        v = facts.get("signed_volume")
        return (
            facts.get("is_watertight") is True
            and facts.get("component_count") == 1
            and facts.get("winding_consistent") is True
            and facts.get("solid_single_sided") is True
            and _number(v)
            and v < 0
            and facts.get("self_intersection_ratio") == 0
        )
    if family == UV:
        return (
            facts.get("unique_source_binding") is True
            and facts.get("binding_mismatch") is True
            and facts.get("texture_digest_match") is True
            and facts.get("has_uv") is True
        )
    if family == AXIS:
        return (
            facts.get("axis_provenance") in ("source", "import", "export")
            and facts.get("axis_mismatch") is True
            and facts.get("axis_mapping_verified") is True
        )
    if family == DUPLICATE:
        return facts.get("duplicate_export") is True and facts.get("translated_match") is True
    return (
        facts.get("nonfunctional_debris") is True
        and facts.get("disconnected") is True
        and all(
            _number(facts.get(k)) and 0 < facts[k] < TINY
            for k in ("volume_fraction", "area_fraction")
        )
    )


def surviving_audit(row: Mapping) -> dict:
    """Pre-repair telemetry cannot authorize changes to a surviving branch."""
    extra = row.get("extra") or {}
    repair = row.get("repair") or {}
    audit = repair.get("post_audit") or row.get("audit") or {}
    if not audit and not repair:
        audit = row.get("audit_v1") or extra.get("audit_v1") or row
    facts = {**audit, **(extra.get("operator_evidence") or {}), **(row.get("evidence") or {})}
    for k in (
        "is_watertight",
        "component_count",
        "self_intersection_ratio",
        "has_uv",
        "has_textures",
    ):
        if k in audit:
            facts[k] = audit[k]
    tags = {str(k).casefold().replace("-", "_").replace(" ", "_") for k in row.get("tags") or ()}
    for flags in COUNTEREXAMPLES.values():
        for key in flags:
            if (
                key in tags
                or key in (audit.get("defects") or ())
                or any(x.get(key) for x in (row, extra, audit))
            ):
                facts[key] = True
    return facts


def _population(row):
    source = row.get("source")
    if source in ("gap_synth", "agent_pcg", "gen3d_bootstrap", "synthetic") or row.get("synthetic"):
        return "synthetic"
    if source in ("real_raw", "real_salvaged", "real") or row.get("stage") == "real":
        return "real"
    return "unknown"


def _labels(row):
    audit = surviving_audit(row)
    extra, score = row.get("extra") or {}, row.get("score") or {}
    reasons = score.get("reject_reasons") or row.get("reject_reasons") or []
    decision = row.get("decision") or extra.get("decision") or row.get("status")
    accepted = score.get("accepted", row.get("accepted"))
    failed = (
        accepted is False
        or decision in ("rejected", "failed", "quarantined")
        or row.get("error")
        or audit.get("loadable") is False
        or reasons
        or audit.get("recommended_tier") in ("discarded", "l2_agent_queue")
    )
    families = [f for f in FAMILIES if mechanism_allowed(f, audit)]
    if not failed:
        if not families and (accepted is True or decision == "accepted"):
            yield None, False, audit
        return
    material = row.get("material_state") or audit.get("material_state")
    if not material:
        uv = audit.get("has_uv", audit.get("uv_present"))
        tex = audit.get("has_textures", audit.get("texture_present"))
        material = ("uv" if uv else "no_uv") + ("+texture" if tex else "+no_texture")
        if uv is None or tex is None:
            material = "unknown"
    fmt = row.get("source_format") or Path(row.get("mesh_path") or "").suffix
    stage = row.get("failure_stage") or extra.get("failure_stage") or row.get("stage")
    if not stage:
        stage = "repair" if "unresolved_repair" in reasons else "score"
    error = str(row.get("error", ""))
    if "No renderable mesh faces" in error:
        symptom = "no_mesh_faces"
    elif "empty_surface" in error and "degenerate_faces" in error:
        symptom = "empty_degenerate_surface"
    else:
        symptom = row.get("defect_signature") or "+".join(sorted(set(audit.get("defects") or [])))
        symptom = symptom or row.get("error_type") or "no_post_defect"
    for name in families or [symptom]:
        yield (
            ClusterKey((fmt or "unknown").lower().lstrip("."), name, stage, material),
            bool(families),
            audit,
        )


def _aliases(row):
    """Include both ends of known links, even through discarded records."""
    for obj in (row, row.get("extra") or {}, row.get("alignment") or {}):
        for name in (
            "asset_id",
            "source_id",
            "source_asset_id",
            "lineage_id",
            "original_asset_id",
            "lineage_parent_id",
            "lineage_root_id",
            "duplicate_of",
            "near_duplicate_of",
        ):
            if obj.get(name):
                yield "id:" + str(obj[name])
        for name in ("sha256", "content_sha256", "original_sha256", "effective_sha256"):
            if obj.get(name):
                yield "sha:" + str(obj[name]).lower()
        for name in (
            "near_duplicate_group",
            "near_duplicate_id",
            "near_duplicate_cluster_id",
            "dedup_cluster",
        ):
            if obj.get(name) is not None and str(obj[name]).strip():
                yield "near:" + str(obj[name])
        if obj.get("mesh_path"):
            yield "path:" + str(obj["mesh_path"])


class FailureClusterMiner:
    """Context-managed, disk-backed union-find over all rows before sampling."""

    def __init__(self):
        self.db = sqlite3.connect("")  # private, automatically deleted temporary database
        self.db.create_function(
            "rank_id", 2, lambda seed, k: hashlib.sha256(f"{seed}/{k}".encode()).hexdigest()
        )
        self.db.executescript("""
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-2048;
            CREATE TABLE links(id TEXT PRIMARY KEY, parent TEXT, size INTEGER);
            CREATE TABLE assets(id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE labels(id TEXT, root TEXT, population TEXT, signature TEXT,
                                verified INTEGER, eligible INTEGER, audit TEXT, digest TEXT);
            CREATE INDEX by_root ON labels(root, signature);
        """)
        self._dirty = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def _root(self, key):
        while True:
            parent, size = self.db.execute(
                "SELECT parent,size FROM links WHERE id=?", (key,)
            ).fetchone()
            if parent == key:
                return key, size
            key = parent

    def _link(self, row):
        root = None
        for k in _aliases(row):
            self.db.execute("INSERT OR IGNORE INTO links VALUES (?,?,1)", (k, k))
            other, n = self._root(k)
            if root is None:
                root, size = other, n
            elif root != other:
                if size < n:
                    root, other, size, n = other, root, n, size
                self.db.execute("UPDATE links SET parent=? WHERE id=?", (root, other))
                size += n
                self.db.execute("UPDATE links SET size=? WHERE id=?", (size, root))

    def ingest(self, records=(), *, audits=(), quarantine=()):
        """Join by asset_id. Final decisions take precedence over stale retry errors."""
        self._dirty = True
        with self.db:
            for kind, source in (("row", records), ("audit", audits), ("failure", quarantine)):
                for row in iter_records(source):
                    key = row.get("asset_id")
                    if not isinstance(key, str) or not key.strip():
                        raise ValueError("asset_id is required for leakage checks")
                    self._link(row)
                    previous = self.db.execute(
                        "SELECT payload FROM assets WHERE id=?", (key,)
                    ).fetchone()
                    old = json.loads(previous[0]) if previous else {}
                    if kind == "audit":
                        supplement = row.get("audit") or row
                        row = {
                            **old,
                            **row,
                            "audit": {**(old.get("audit") or {}), **supplement},
                        }
                        repair = old.get("repair") or {}
                        if repair.get("post_audit"):
                            row["repair"] = {
                                **repair,
                                "post_audit": {**supplement, **repair["post_audit"]},
                            }
                    elif kind == "failure":
                        decision = old.get("decision") or (old.get("extra") or {}).get("decision")
                        if (old.get("score") or {}).get(
                            "accepted", old.get("accepted")
                        ) is not None or decision in ("accepted", "rejected"):
                            continue
                        row = {**old, **row, "decision": "quarantined"}
                    self.db.execute(
                        "INSERT OR REPLACE INTO assets VALUES (?,?)", (key, json.dumps(row))
                    )
        return self

    def _index(self):
        if not self._dirty:
            return
        with self.db:
            self.db.execute("DELETE FROM labels")
            for key, payload in self.db.execute("SELECT id,payload FROM assets"):
                row = json.loads(payload)
                root = self._root("id:" + key)[0]
                aliases = tuple(_aliases(row))
                independent = any(s.startswith("near:") for s in aliases) and (
                    any(s.startswith("sha:") for s in aliases)
                    or any(
                        row.get(k) for k in ("source_id", "lineage_root_id", "lineage_parent_id")
                    )
                )
                for signature, verified, audit in _labels(row):
                    data = (
                        key,
                        root,
                        _population(row),
                        json.dumps(signature) if signature else None,
                        verified,
                        independent,
                        json.dumps(audit),
                        row.get("sha256") or row.get("content_sha256"),
                    )
                    self.db.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?,?)", data)
        self._dirty = False

    def clusters(self, *, minimum=1) -> Iterator[Cluster]:
        self._index()
        for sig, pop, verified, n, roots in self.db.execute(
            """
            SELECT signature,population,verified,count(*),count(DISTINCT root)
            FROM labels WHERE signature IS NOT NULL
            GROUP BY signature,population,verified HAVING count(DISTINCT root)>=?
            ORDER BY count(DISTINCT root) DESC,signature,population,verified""",
            (minimum,),
        ):
            yield Cluster(ClusterKey(*json.loads(sig)), pop, bool(verified), n, roots)

    def split(self, cluster: Cluster, *, seed: str = "v14") -> ClusterSplit:
        """Require explicit near_duplicate_group (including checked singletons)
        and a source identity or digest. Never put a failed lineage in controls.
        """
        if not cluster.verified or cluster.population not in ("real", "synthetic"):
            raise ValueError("only verified clusters of known origin can be split")
        self._index()

        def select(positive):
            # SQLite's single min() selects all bare columns from the same row.
            sql = """
                SELECT id, root, audit, digest, min(rank_id(?,id)) AS rank
                FROM labels l WHERE population=? AND eligible AND
            """
            args = [seed, cluster.population]
            if positive:
                sql += " verified AND signature=?"
                args.append(json.dumps(cluster.key))
            else:
                sql += """ signature IS NULL AND NOT EXISTS (
                    SELECT 1 FROM labels p WHERE p.root=l.root AND p.signature IS NOT NULL)"""
            sql += " GROUP BY root ORDER BY rank LIMIT ?"
            args.append(100 if positive else 300)
            return tuple(
                Sample(k, root, json.loads(a), digest)
                for k, root, a, digest, _ in self.db.execute(sql, args)
            )

        pos, neg = select(True), select(False)
        if len(pos) < 100 or len(neg) < 300:
            raise ValueError(
                f"insufficient independent assets: {len(pos)}/100 positives, {len(neg)}/300 controls"
            )
        # Cover the complexity range using only the development pool. The
        # eighty test identities were already locked by the seeded ranking.
        pool = sorted(pos[:20], key=lambda s: s.telemetry.get("face_count") or 0)
        examples = tuple(pool[2::4])
        dev = tuple(s for i, s in enumerate(pool) if i % 4 != 2)
        return ClusterSplit(cluster, examples, dev, pos[20:], neg)
