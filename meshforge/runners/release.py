"""Merge measured branches by asset identity and publish a verified v1 snapshot."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from meshforge.annotate import cluster_near_duplicates
from meshforge.contracts import AssetRecord, AssetSource
from meshforge.lakehouse import MeshForgeLakehouse
from meshforge.ops.score import DistributionGapAnalyzer
from meshforge.recipe import atomic_output, read_manifest, validate_asset_ids, write_manifest
from meshforge.runners.annotation import enforce_repair_gate


def verified_union(root: Path, stages: list[str], inputs: list[AssetRecord]):
    """Failures may be retried in a new stage. Never double-count a successful row."""
    expected = {r.asset_id: r for r in inputs}
    validate_asset_ids(inputs)
    results, dead = {}, {}
    for stage in stages:
        folder = root / stage
        for item in read_manifest(folder / "report.jsonl"):
            key = item.asset_id
            if key in results or key not in expected:
                raise ValueError(f"duplicate or unexpected output {key}")
            results[key] = item
            dead.pop(key, None)
        for line in (folder / "quarantine.jsonl").read_text().splitlines():
            failure = json.loads(line)
            key = failure["asset_id"]
            if key in results or key not in expected:
                raise ValueError(f"unexpected dead letter {key}")
            dead[key] = {**failure, "stage": stage}
    if results.keys() | dead.keys() != set(expected):
        raise ValueError("incomplete stage inventory")
    return [results[i] for i in expected if i in results], list(dead.values())


def branch_records(real, baked, surgeries):
    """Retain the input content identity. Downstream readers use the surviving repair path."""
    validate_asset_ids(real)
    validate_asset_ids([*baked, *surgeries])
    by_id = {r.asset_id: r for r in real}
    for row in baked:
        if by_id[row.asset_id].mesh_path != row.mesh_path:
            raise ValueError(f"unexpected bake source {row.asset_id}")
        by_id[row.asset_id] = row
    for row in surgeries:
        original = by_id[row.asset_id]
        surgery = row.extra["l2_surgery"]
        original.extra["l2_surgery"] = surgery
        if surgery["accepted"]:
            original.extra["l1a"] = {
                "render": original.render.model_dump(mode="json"),
                "repair": original.repair.model_dump(mode="json"),
            }
            original.render, original.repair, original.audit = row.render, row.repair, row.audit
            original.source = AssetSource.REAL_SALVAGED
    return list(by_id.values())


def dedup(records, threshold=0.96):
    """Keep one representative per connected component, preferring accepted records."""
    validate_asset_ids(records)
    ordered = sorted(
        records,
        key=lambda r: (
            not r.score.accepted,
            -r.score.overall_score,
            r.asset_id,
        ),
    )

    def features(name):
        return np.stack(
            [
                np.load(r.trimodal_scores[f"embedding_{name}_path"], allow_pickle=False)
                for r in ordered
            ]
        )

    roots = cluster_near_duplicates(features("dino"), features("3d"), threshold)
    kept, duplicates = [], []
    for index, (record, root) in enumerate(zip(ordered, roots, strict=True)):
        if index == root:
            kept.append(record)
        else:
            record.alignment.is_duplicate = True
            record.alignment.duplicate_of = ordered[root].asset_id
            record.score.accepted = False
            if "duplicate" not in record.score.reject_reasons:
                record.score.reject_reasons.append("duplicate")
            duplicates.append(record)
    return kept, duplicates


def publish(root: Path, records: list[AssetRecord], *, threshold=0.96):
    """Write the full audit inventory and the deduplicated, queryable release.

    The release keeps rejected singleton records for ablation and hard mining.
    accepted_records_v1.jsonl is the projection through all training gates.
    """
    for row in records:
        enforce_repair_gate(row)
    kept, duplicates = dedup(records, threshold)
    for r in records:
        path = Path(r.mesh_path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if r.sha256 and digest != r.sha256.lower():
            raise ValueError(f"mesh digest changed for {r.asset_id}")
        r.sha256 = digest
        if r.file_bytes is not None and r.file_bytes != path.stat().st_size:
            raise ValueError(f"mesh size changed for {r.asset_id}")
        r.file_bytes = path.stat().st_size
        effective = Path((r.repair and r.repair.repaired_mesh_path) or path)
        r.extra["effective_mesh_path"] = str(effective)
        if effective != path:
            with effective.open("rb") as stream:
                r.extra["effective_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            if r.source == AssetSource.REAL_RAW and r.repair.salvage_success:
                r.extra["input_source"] = r.source.value
                r.source = AssetSource.REAL_SALVAGED
        else:
            r.extra["effective_sha256"] = digest
        r.extra["decision"] = "accepted" if r.score.accepted else "rejected"
    lake = MeshForgeLakehouse(root / "lakehouse")
    snapshot = lake.write(kept, replace=True)
    if lake.verify(verify_content=True) != len(kept):
        raise ValueError("inconsistent snapshot size")
    restored = lake.query()
    if {r.asset_id: r.to_dict() for r in restored} != {r.asset_id: r.to_dict() for r in kept}:
        raise ValueError("Parquet and input records differ")
    write_manifest(root / "all_records_v1.jsonl", records)
    write_manifest(root / "duplicates_v1.jsonl", duplicates)
    accepted = [r for r in kept if r.score.accepted]
    write_manifest(root / "accepted_records_v1.jsonl", accepted)
    # Bound the material axis to avoid a Cartesian product of free-form spellings.
    DistributionGapAnalyzer(
        min_samples_per_category=12,
        materials=["wood", "metal", "plastic", "fabric", "glass", "ceramic"],
    ).write_report(kept, root / "gap_report_v1.json")
    write_manifest(root / "final_records_v1.jsonl", restored)
    return {
        "snapshot": str(snapshot),
        "records": len(kept),
        "duplicates": len(duplicates),
        "accepted": len(accepted),
        "accepted_by_source": dict(Counter(r.source.value for r in accepted)),
        "threshold": threshold,
    }


def write_quarantine(root: Path, errors: list[dict]):
    with atomic_output(root / "quarantine.jsonl") as stream:
        for entry in errors:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def publish_manifests(config):
    """Cross-library deduplication, optional raw/part evidence and atomic snapshot."""
    root = Path(config["root"])
    settings = config["publish"]
    rows = [record for path in settings["manifests"] for record in read_manifest(path)]
    if not rows:
        raise ValueError("no records to publish")
    validate_asset_ids(rows)
    by_id = {row.asset_id: row for row in rows}
    if settings.get("parts"):
        for item in read_manifest(settings["parts"]):
            row = by_id[item.asset_id]
            if item.render != row.render:
                raise ValueError(f"part projection mismatch for {item.asset_id}")
            row.part_segmentation = item.part_segmentation
            row.extra["part_segmentation"] = item.part_segmentation
            if "hierarchical_annotation" in item.extra:
                row.extra["hierarchical_annotation"] = item.extra["hierarchical_annotation"]
    if settings.get("raw"):
        for item in read_manifest(settings["raw"]):
            row = by_id[item.asset_id]
            if item.mesh_path != row.mesh_path or not item.render:
                raise ValueError(f"unpaired raw evidence for {item.asset_id}")
            row.extra["raw_render"] = item.render.model_dump(mode="json")
    for row in rows:
        if not (row.render and row.score and row.alignment and row.annotation):
            raise ValueError(f"incomplete annotation for {row.asset_id}")
        if len(row.render.rgb_paths) != row.render.num_views or not row.render.rgb_paths:
            raise ValueError(f"incomplete views for {row.asset_id}")
        paths = [*row.render.rgb_paths, *row.repr_paths.values()]
        if row.repair and row.repair.repaired_mesh_path:
            paths.append(row.repair.repaired_mesh_path)
        if not all(Path(p).stat().st_size for p in paths):
            raise ValueError(f"empty training artifact for {row.asset_id}")
    return publish(root, rows, threshold=settings.get("threshold", 0.96))
