"""Deterministic cohort selection from audited real inputs."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from meshforge.contracts import AssetRecord


def select_cohort(
    records: list[AssetRecord], kind: str, count: int, *, seed: int = 42
) -> list[AssetRecord]:
    """Round-robin over sources, defect/complexity bands and categories.

    One first pass across the groups avoids allowing large repeated categories
    to consume the entire evaluation budget. No model outcomes enter sampling.
    """
    if count < 1 or kind not in {"bake", "parts"}:
        raise ValueError("expected positive count and bake or parts")
    groups = defaultdict(list)
    for row in records:
        if not row.render or not row.audit:
            continue
        audit = row.extra["audit_v1"]
        faces = audit["face_count"]
        if kind == "bake":
            if not (
                row.repair
                and row.repair.pre_audit
                and 400 <= faces <= 100_000
                and not audit["is_watertight"]
                and audit["texture_present"]
                and audit["uv_present"]
                and 0 < row.repair.pre_audit.material_count <= 10
            ):
                continue
            band = "nonmanifold" if audit["non_manifold_edges"] else "open"
        else:
            if not (
                row.repair
                and row.repair.repaired_mesh_path
                and 500 <= row.audit.face_count <= 85000
                and row.audit.component_count > 1
                and row.audit.aspect_ratio_max < 12
                and row.repair.textures_preserved
            ):
                continue
            band = "assembly" if row.audit.component_count > 5 else "simple"
        key = row.dataset_source, band, faces > 20000, row.category_hint or "unknown"
        groups[key].append(row)

    def order(value):
        return hashlib.sha256(f"{seed}:{value}".encode()).digest()

    buckets = [
        sorted(groups[key], key=lambda row: order(row.asset_id))
        for key in sorted(groups, key=order)
    ]
    selected = []
    while len(selected) < count and buckets:
        selected.extend(bucket.pop() for bucket in buckets)
        buckets = [bucket for bucket in buckets if bucket]
    if len(selected) < count:
        raise ValueError(f"requested {count} {kind} examples, found {len(selected)}")
    return selected[:count]
