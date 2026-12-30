"""Lineage-aware splits, matched training budgets and round-two error mining."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import fmean

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord, AssetSource, SalvageTier
from meshforge.ops.align_dedup import mark_duplicates
from meshforge.recipe import atomic_output, validate_asset_ids, write_manifest

SYNTHETIC = {AssetSource.GAP_SYNTH, AssetSource.AGENT_PCG, AssetSource.GEN3D_BOOTSTRAP}
RATIOS = (0, 15, 30, 50)


def _category(record: AssetRecord) -> str:
    name = record.annotation.category if record.annotation else None
    if not name or name == "unknown":
        name = record.category_hint or record.extra.get("category") or "unknown"
    return " ".join(name.casefold().split())


def _key(seed: int, name: str) -> bytes:
    return hashlib.sha256(f"{seed}:{name}".encode()).digest()


def _lineages(
    records: list[AssetRecord],
    pairs: Iterable[tuple[str, str]],
    threshold: float,
) -> dict[str, str]:
    """Union transitive links, including siblings whose common parent isn't present."""
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def link(a: str, b: str):
        left, right = sorted((root(a), root(b)))
        parents[right] = left

    for a, b in pairs:
        link(f"id:{a}", f"id:{b}")
    embedded = {}
    for record in records:
        key = f"id:{record.asset_id}"
        refs = [record.lineage_parent_id]
        if record.alignment:
            refs.append(record.alignment.duplicate_of)
            if record.alignment.embedding_path:
                path = record.alignment.embedding_path
                if path not in embedded:
                    embedded[path] = record.model_copy(
                        deep=True, update={"asset_id": f"embedding:{path}"}
                    )
                link(key, f"embedding:{path}")
        extra = record.extra
        for field in (
            "parent_asset_id",
            "original_asset_id",
            "source_asset_id",
            "source_uid",
            "duplicate_of",
            "near_duplicate_of",
            "lineage_parent_id",
        ):
            refs.append(extra.get(field))
        for ref in refs:
            if ref:
                link(key, f"id:{ref}")
        for field in ("duplicate_cluster_id", "near_duplicate_cluster_id", "geometry_sha256"):
            if extra.get(field) is not None:
                link(key, f"{field}:{extra[field]}")
        hashes = [
            record.sha256,
            extra.get("sha256"),
            extra.get("content_sha256"),
            extra.get("original_sha256"),
        ]
        for path in (
            record.mesh_path,
            extra.get("original_mesh_path"),
            record.repair.repaired_mesh_path if record.repair else None,
        ):
            if path:
                mesh = Path(path).resolve()
                link(key, f"path:{mesh}")
                if (path != record.mesh_path or not any(hashes[:3])) and mesh.is_file():
                    with mesh.open("rb") as stream:
                        hashes.append(file_hexdigest(stream))
        for digest in filter(None, hashes):
            link(key, f"sha256:{digest.lower()}")
        if record.render:
            for path in record.render.rgb_paths:
                link(key, f"rgb:{Path(path).resolve()}")
    # Recompute globally on copies. Per-shard duplicate flags alone miss cross-shard edges.
    for record in mark_duplicates(list(embedded.values()), threshold=threshold):
        if record.alignment.duplicate_of:
            link(record.asset_id, record.alignment.duplicate_of)
    return {r.asset_id: root(f"id:{r.asset_id}") for r in records}


def _accepted(record: AssetRecord) -> bool:
    audit = (record.repair.post_audit if record.repair else None) or record.audit
    unresolved = {SalvageTier.DISCARDED, SalvageTier.L2_AGENT_QUEUE}
    return not (
        (record.score and (not record.score.accepted or record.score.reject_reasons))
        or (record.alignment and (record.alignment.is_duplicate or record.alignment.duplicate_of))
        or (audit and (not audit.loadable or audit.recommended_tier in unresolved))
        or (record.repair and record.repair.tier_applied in unresolved)
        or record.extra.get("decision")
        in {"drop", "rejected", "reject", "discard", "quarantine", "non_mesh"}
    )


def _clean_real(record: AssetRecord, min_quality_score: float) -> bool:
    if record.source in SYNTHETIC or not _accepted(record):
        return False
    quality = record.score.overall_score if record.score else record.extra.get("quality_score", 0.0)
    if not math.isfinite(quality) or quality < min_quality_score:
        return False
    if record.annotation and (
        not record.annotation.orientation_ok or record.annotation.has_clutter_or_floor
    ):
        return False
    repair = record.repair
    if (
        repair
        and repair.tier_applied != SalvageTier.PASS_CLEAN
        and not (repair.salvage_success and repair.textures_preserved)
    ):
        return False
    audit = (repair.post_audit if repair else None) or record.audit
    return audit is None or (
        audit.face_count > 0
        and audit.recommended_tier in {SalvageTier.PASS_CLEAN, SalvageTier.L2_SALVAGED}
        and audit.flipped_normal_ratio == audit.degenerate_face_ratio == 0
        and audit.non_manifold_edge_ratio <= 0.02
        and audit.self_intersection_ratio <= 0.05
        and not set(audit.defects).intersection(
            {
                "wrong_orientation",
                "clutter_floor",
                "floating_parts",
                "missing_material",
                "empty_surface",
                "deformed_mesh",
                "self_intersection_unchecked",
            }
        )
    )


def _balanced_order(records: Iterable[AssetRecord], seed: int) -> list[AssetRecord]:
    """Interleave high- and low-frequency categories, seeded within each frequency."""
    groups = defaultdict(list)
    for record in sorted(records, key=lambda r: _key(seed, r.asset_id)):
        groups[_category(record)].append(record)
    labels = sorted(groups, key=lambda label: (-len(groups[label]), _key(seed, label)))
    order = []
    for i in range((len(labels) + 1) // 2):
        order.append(labels[i])
        if i < len(labels) - 1 - i:
            order.append(labels[-i - 1])
    candidates = [
        (index, i, record)
        for i, label in enumerate(order)
        for index, record in enumerate(groups[label])
    ]
    return [r for _, _, r in sorted(candidates)]


def build_lineage_splits(
    records: Iterable[AssetRecord],
    *,
    test_size: int = 100,
    val_size: int = 100,
    min_quality_score: float = 0.75,
    seed: int = 42,
    near_duplicate_pairs: Iterable[tuple[str, str]] = (),
    duplicate_threshold: float = 0.96,
    output_dir: Path | None = None,
) -> dict[str, list[AssetRecord]]:
    """Hold out one accepted real representative per independent component.

    Related copies of held-out assets are excluded entirely. Training retains
    raw and rejected candidates for ablations. Set min_quality_score to zero
    only for already curated pools without scores. Missing embeddings leave
    near-duplicate detection to explicit links, cluster IDs and supplied pairs.
    """
    items = list(records)
    validate_asset_ids(items)
    if test_size < 1 or val_size < 0 or not 0 <= min_quality_score <= 1:
        raise ValueError("invalid split sizes or quality threshold")
    groups = _lineages(items, near_duplicate_pairs, duplicate_threshold)
    eligible = {}
    for r in sorted(items, key=lambda r: _key(seed, r.asset_id)):
        if _clean_real(r, min_quality_score):
            eligible.setdefault(groups[r.asset_id], r)
    needed = test_size + val_size
    if len(eligible) < needed:
        raise ValueError(f"need {needed} independent clean real assets, found {len(eligible)}")
    held = _balanced_order(eligible.values(), seed)[:needed]
    # Reserve a head and a tail example for test, then draw validation from
    # the entire remaining pool so it is not confined to the largest category.
    reserved = min(2, test_size)
    candidates = sorted(held[reserved:], key=lambda r: _key(seed + 1, r.asset_id))
    blocked = {groups[r.asset_id] for r in held}
    train = [r for r in items if groups[r.asset_id] not in blocked]
    if not train:
        raise ValueError("split leaves no training assets")
    splits = {
        "train": sorted(train, key=lambda r: r.asset_id),
        "val": candidates[:val_size],
        "test": held[:reserved] + candidates[val_size:],
    }
    for name, subset in splits.items():
        splits[name] = [r.model_copy(update={"extra": {**r.extra, "split": name}}) for r in subset]
    if output_dir is not None:
        chosen = {r.asset_id for r in held}
        relatives = [r for r in items if groups[r.asset_id] in blocked and r.asset_id not in chosen]
        write_manifest(output_dir / "held_out_relatives.jsonl", relatives)
        for name, subset in splits.items():
            write_manifest(output_dir / f"{name}.jsonl", subset)
    return splits


def _baked(record: AssetRecord) -> AssetRecord | None:
    info = record.watertight_bake
    if not info or info.get("success") is False or info.get("is_watertight") is False:
        return None
    path = info.get("baked_mesh_path") or info.get("mesh_path") or info.get("output_path")
    if not path:
        return None
    # Preserve lineage, but never carry the raw file's size or digest onto a baked mesh.
    extra = dict(record.extra)
    extra.setdefault("original_mesh_path", record.mesh_path)
    if record.sha256:
        extra.setdefault("original_sha256", record.sha256)
    for key in ("sha256", "content_sha256"):
        extra.pop(key, None)
    return record.model_copy(
        update={
            "mesh_path": str(path),
            "file_bytes": info.get("file_bytes"),
            "sha256": info.get("sha256"),
            "source_format": Path(path).suffix.lstrip(".").lower() or record.source_format,
            "extra": extra,
        }
    )


def _drop_eligible(r: AssetRecord) -> bool:
    audit = r.repair.pre_audit if r.repair and r.repair.pre_audit else r.audit
    if audit:
        return (
            audit.loadable
            and audit.face_count > 0
            and audit.recommended_tier == SalvageTier.PASS_CLEAN
        )
    return _accepted(r)


def plan_mixture_sweep(
    records: Iterable[AssetRecord],
    budget: int,
    *,
    seed: int = 42,
    raw_records: Iterable[AssetRecord] | None = None,
    baked_records: Iterable[AssetRecord] | None = None,
    validation_errors: Mapping[int, float] | None = None,
    held_out: Iterable[AssetRecord] = (),
    output_dir: Path | None = None,
) -> dict[str, list[AssetRecord]]:
    """Construct nested, equal-size arms from training candidates without replacement.

    Percentages are exact, so the budget must be a multiple of 20. Pass
    training-only raw and baked stage snapshots for independent ablations.
    Otherwise the builder uses original raw records and explicit bake paths.
    Full uses the lowest validation loss, defaulting to 30% before round one.
    """
    if budget <= 0 or any(budget * pct % 100 for pct in RATIOS):
        raise ValueError("exact budgets for 0/15/30/50% require a positive multiple of 20")
    items = list(records)
    validate_asset_ids(items)
    real = [r for r in items if r.source not in SYNTHETIC]
    raw = (
        list(raw_records)
        if raw_records is not None
        else [r for r in real if r.source == AssetSource.REAL_RAW]
    )
    baked = (
        list(baked_records) if baked_records is not None else [b for r in real if (b := _baked(r))]
    )
    reserved = list(held_out)
    for group in (raw, baked):
        validate_asset_ids(group)
        if any(r.source in SYNTHETIC for r in group):
            raise ValueError("expected real assets in ablation pools")
    if any(r.extra.get("split", "train") != "train" for r in [*items, *raw, *baked]):
        raise ValueError("mixture inputs must be training-only")
    if reserved:
        # Raw and processed versions share IDs. Combine all links but evaluate
        # each distinct embedding only once, even across repeated stage records.
        combined = [*items, *raw, *baked, *reserved]
        identities = _lineages(combined, (), 0.96)
        blocked = {identities[r.asset_id] for r in reserved}
        if any(identities[r.asset_id] in blocked for r in [*items, *raw, *baked]):
            raise ValueError("held-out lineage in training candidates")

    def ordered(name, candidates, count):
        pool = _balanced_order(candidates, seed)
        if len(pool) < count:
            raise ValueError(f"{name} requires {count} unique assets, found {len(pool)}")
        return pool[:count]

    real_order = ordered("curated_salvaged", filter(_accepted, real), budget)
    synth = (r for r in items if r.source in SYNTHETIC and _accepted(r))
    synth_order = ordered("synthetic", synth, budget // 2)
    arms = {
        "raw": ordered("raw", raw, budget),
        "drop_only": ordered("drop_only", filter(_drop_eligible, raw), budget),
        "l1b_watertight_baked": ordered("l1b_watertight_baked", baked, budget),
        "curated_salvaged": real_order,
    }
    for ratio in RATIOS:
        count = budget * ratio // 100
        arms[f"mix_{ratio}"] = real_order[: budget - count] + synth_order[:count]
    best = 30
    if validation_errors is not None:
        if set(validation_errors) != set(RATIOS) or not all(
            math.isfinite(loss) and loss >= 0 for loss in validation_errors.values()
        ):
            raise ValueError("provide one finite nonnegative validation loss per ratio")
        best = min(RATIOS, key=lambda pct: (validation_errors[pct], pct))
    arms["meshforge_v1_full"] = list(arms[f"mix_{best}"])
    for subset in arms.values():
        validate_asset_ids(subset)
        subset.sort(key=lambda r: _key(seed, r.asset_id))
    if output_dir is not None:
        for name, subset in arms.items():
            write_manifest(output_dir / f"{name}.jsonl", subset)
        with atomic_output(output_dir / "mixture_plan.json") as stream:
            json.dump(
                {
                    "seed": seed,
                    "budget": budget,
                    "full_ratio_percent": best,
                    "validation_errors": validation_errors,
                    "synthetic_counts": {
                        k: sum(r.source in SYNTHETIC for r in v) for k, v in arms.items()
                    },
                },
                stream,
                indent=2,
            )
    return arms


def plan_hard_mining(
    diagnostics: Iterable[Mapping] | Path,
    *,
    top_k: int = 10,
    budget: int = 100,
    min_support: int = 1,
    test_ids: Iterable[str] = (),
    output_dir: Path | None = None,
) -> dict:
    """Mine joint error buckets and allocate an exact second-round intervention budget.

    Use one row per asset. AbsRel is squashed to [0,1), delta1 is a success
    fraction and retrieval_rank is one-based. All three errors are weighted
    equally. Only explicitly marked training examples can become L2 parents.
    """
    if min(top_k, budget, min_support) < 1:
        raise ValueError("top_k, budget and min_support must be positive")
    if isinstance(diagnostics, Path):
        diagnostics = [json.loads(x) for x in diagnostics.read_text().splitlines() if x.strip()]

    blocked, seen = set(test_ids), set()
    groups = defaultdict(list)
    for row in diagnostics:
        uid = row["asset_id"]
        split = row.get("split", "val")
        if not uid or uid in seen:
            raise ValueError("empty or duplicate diagnostic asset_id")
        if uid in blocked or split not in {"train", "val", "validation"}:
            raise ValueError("only training and validation diagnostics may guide mining")
        if row.get("mining_round", 1) != 1:
            raise ValueError("expected round-one diagnostics")
        seen.add(uid)
        rel, delta, rank = (float(row[k]) for k in ("abs_rel", "delta1", "retrieval_rank"))
        if not (
            math.isfinite(rel) and rel >= 0 and 0 <= delta <= 1 and rank.is_integer() and rank >= 1
        ):
            raise ValueError(f"invalid metrics for {uid}")
        tags = row.get("material_tags") or []
        if isinstance(tags, str):
            tags = [tags]
        materials = tuple(sorted({tag.strip().casefold() for tag in tags if tag.strip()}))
        key = (
            row["category"].strip().casefold(),
            row["complexity_bin"].strip().casefold(),
            materials,
        )
        error = (rel / (1 + rel) + (1 - delta) + (1 - 1 / rank)) / 3
        groups[key].append((error, uid, split, rel, delta, rank))

    ranked = sorted(
        [
            (fmean(x[0] for x in rows), key, rows)
            for key, rows in groups.items()
            if len(rows) >= min_support and any(x[0] for x in rows)
        ],
        key=lambda entry: (-entry[0], -len(entry[2]), entry[1]),
    )[: min(top_k, budget)]
    if not ranked:
        raise ValueError("no positive-error buckets meet min_support")
    # One target per selected bucket, then proportional largest remainders.
    total = sum(score for score, _, _ in ranked)
    quotas = [(budget - len(ranked)) * score / total for score, _, _ in ranked]
    counts = [1 + math.floor(q) for q in quotas]
    for idx in sorted(range(len(quotas)), key=lambda i: -(quotas[i] % 1))[: budget - sum(counts)]:
        counts[idx] += 1

    buckets = []
    for (score, (category, complexity, materials), rows), count in zip(ranked, counts, strict=True):
        evidence = sorted(rows, key=lambda x: (-x[0], x[1]))
        parents = [x[1] for x in evidence if x[2] == "train"][: count // 3]
        remaining = count - len(parents)
        description = (
            f"{category} with {complexity} geometry and {', '.join(materials) or 'realistic'} "
            "materials. Preserve fine structures and inspect occluded surfaces from multiple views."
        )
        targets = {
            "agent_pcg": {
                "count": (remaining + 1) // 2,
                "prompt": "Construct a parametric " + description,
            },
            "gen3d_bootstrap": {
                "count": remaining // 2,
                "prompt": "Generate a textured 3D " + description,
            },
            "l2_salvage": {
                "count": len(parents),
                "asset_ids": parents,
                "prompt": "Repair geometry and preserve UVs for " + description,
            },
        }
        buckets.append(
            {
                "category": category,
                "complexity_bin": complexity,
                "material_tags": list(materials),
                "support": len(rows),
                "error": score,
                "budget": count,
                "targets": targets,
                "mean_metrics": {
                    k: fmean(x[i] for x in rows)
                    for i, k in enumerate(("abs_rel", "delta1", "retrieval_rank"), 3)
                },
            }
        )
    plan = {
        "source_round": 1,
        "mining_round": 2,
        "budget": budget,
        "diagnostics": len(seen),
        "buckets": buckets,
    }
    if output_dir is not None:
        with atomic_output(output_dir / "hard_mining_plan.json") as stream:
            json.dump(plan, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return plan
