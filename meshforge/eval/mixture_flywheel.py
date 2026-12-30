"""Equal-budget downstream experiments on the v1 production snapshot.

Use the same training IDs for all optimization seeds. Keep the test gallery
sealed until the validation plan and both interventions have been committed.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from statistics import fmean, median, stdev

from meshforge.contracts import AssetRecord
from meshforge.curation.mixture import (
    RATIOS,
    SYNTHETIC,
    _accepted,
    _balanced_order,
    _category,
    _drop_eligible,
    _key,
    _lineages,
    plan_hard_mining,
)
from meshforge.recipe import validate_asset_ids

FIVE_WAY = ("raw", "drop_only", "l1a_curated", "l1b_watertight_baked", "meshforge_v1_full")
SWEEP = tuple(f"mix_{ratio}" for ratio in RATIOS)
ROUNDS = ("mix_0", "random_add", "targeted_add")


def _is_bake(record: AssetRecord) -> bool:
    bake = record.watertight_bake or {}
    return bool(bake.get("success") and bake.get("is_watertight"))


def joint_lineages(
    records: Sequence[AssetRecord],
    stage_versions: Sequence[AssetRecord] = (),
    *,
    threshold: float = 0.96,
) -> dict[str, str]:
    """Combine DINO, joint DINO/Uni3D, content and ancestry links globally.

    Include the original inventory (even removed representatives' siblings)
    and any newly annotated generations in records. Raw and bake manifests
    attach by source ID and do not require independent annotation.
    """
    import numpy as np

    from meshforge.annotate import cluster_near_duplicates

    validate_asset_ids(records)
    ids = {r.asset_id for r in records}
    if any(r.asset_id not in ids for r in stage_versions):
        raise ValueError("missing parent in scored inventory")
    if any(not r.alignment or not r.alignment.embedding_path for r in records):
        raise ValueError("need DINO embeddings for every asset")

    def vectors(key):
        return np.stack(
            [
                np.load(r.trimodal_scores[f"embedding_{key}_path"], allow_pickle=False)
                for r in records
            ]
        )

    roots = cluster_near_duplicates(vectors("dino"), vectors("3d"), threshold)
    pairs = [(r.asset_id, records[root].asset_id) for r, root in zip(records, roots, strict=True)]
    by_digest = {}
    items = [*records, *stage_versions]
    for r in items:
        for digest in (r.sha256, r.extra.get("original_sha256"), r.extra.get("effective_sha256")):
            if digest:
                pairs.append((r.asset_id, by_digest.setdefault(digest.lower(), r.asset_id)))
    return _lineages(items, pairs, threshold)


def study_arms(
    train: Sequence[AssetRecord],
    raw: Sequence[AssetRecord],
    baked: Sequence[AssetRecord],
    lineages: Mapping[str, str],
    held_ids: Iterable[str],
    *,
    budget: int = 180,
    seed: int = 42,
) -> dict[str, list[AssetRecord]]:
    """Balance within training-only pools and keep one example per component.

    Pass a shared lineage map computed on the union of all stage manifests.
    Raw and bake eligibility are independent of the final multimodal gate.
    Full is the prespecified 30% arm. L1A excludes successful bake promotions.
    """
    if budget < 20 or budget % 20:
        raise ValueError("exact mixture ratios require a positive multiple of 20")
    ids = {r.asset_id for r in train}
    blocked = {lineages[uid] for uid in held_ids}
    for pool in (train, raw, baked):
        validate_asset_ids(pool)
        if any(
            r.asset_id not in ids
            or lineages[r.asset_id] in blocked
            or r.extra.get("split", "train") != "train"
            for r in pool
        ):
            raise ValueError("non-training or held-out lineage")
    if any(r.source in SYNTHETIC or r.repair for r in raw):
        raise ValueError("raw inputs must be unedited real assets")
    if any(r.source in SYNTHETIC or not _is_bake(r) for r in baked):
        raise ValueError("expected passing real watertight bakes")

    def take(pool, count=budget, exclude=()):
        seen = set(exclude)
        sample = []
        for row in _balanced_order(pool, seed):
            group = lineages[row.asset_id]
            if group not in seen:
                sample.append(row)
                seen.add(group)
            if len(sample) == count:
                return sample
        raise ValueError(f"need {count} independent assets, found {len(sample)}")

    real = [r for r in train if r.source not in SYNTHETIC and r.score and _accepted(r)]
    pure = [
        r for r in real if not _is_bake(r) and not r.extra.get("l2_surgery", {}).get("accepted")
    ]
    ordered = take(real)
    generated = take(
        (r for r in train if r.source in SYNTHETIC and r.score and _accepted(r)),
        budget // 2,
        (lineages[r.asset_id] for r in ordered),
    )
    arms = {
        "raw": take(raw),
        "drop_only": take(filter(_drop_eligible, raw)),
        "l1a_curated": take(pure),
        "l1b_watertight_baked": take(baked),
    }
    for ratio in RATIOS:
        count = budget * ratio // 100
        arms[f"mix_{ratio}"] = ordered[: budget - count] + generated[:count]
    for group in arms.values():
        group.sort(key=lambda r: _key(seed, r.asset_id))
    arms["meshforge_v1_full"] = list(arms["mix_30"])
    return arms


def profile(record: AssetRecord) -> dict:
    """Use shared, reproducible geometry/material families for sparse labels."""
    audit = (record.repair.post_audit if record.repair else None) or record.audit
    if not audit or not record.annotation or audit.face_count <= 0:
        raise ValueError("bucket assignment requires geometry and materials")
    metal = any("metal" in name.casefold() for name in record.annotation.materials)
    thin = audit.aspect_ratio_max >= 2.5
    return {
        "category": "elongated or flat object" if thin else "compact object",
        "complexity_bin": "detailed" if audit.face_count >= 10000 else "simple",
        "material_tags": ["metal" if metal else "other"],
    }


def in_plan(row: AssetRecord, plan: dict) -> bool:
    traits = profile(row)
    return any(all(bucket[k] == v for k, v in traits.items()) for bucket in plan["buckets"])


def validation_plan(
    validation: Sequence[AssetRecord],
    evaluations: Mapping[int, Sequence[dict]],
    *,
    top_k: int = 3,
    min_support: int = 5,
    budget: int = 40,
) -> tuple[dict, list[dict]]:
    """Aggregate per-asset errors before mining. Never require a test table."""
    validate_asset_ids(validation)
    if not evaluations or len(evaluations) % 2 == 0:
        raise ValueError("an odd number of optimization seeds is required")
    if any(r.extra.get("split") != "val" or r.source in SYNTHETIC for r in validation):
        raise ValueError("expected real validation examples only")
    expected = {r.asset_id for r in validation}
    by_seed = []
    for table in evaluations.values():
        indexed = {row["asset_id"]: row for row in table}
        if set(indexed) != expected or len(indexed) != len(table):
            raise ValueError("incomplete or contaminated validation table")
        for row in table:
            if (
                row.get("split", "val") != "val"
                or row.get("mining_round", 1) != 1
                or not 0 <= row["depth_delta_1_25"] <= 1
                or not 0 <= row["depth_absrel"] < math.inf
                or not isinstance(row["text_to_3d_rank"], int)
                or not 1 <= row["text_to_3d_rank"] <= len(table)
            ):
                raise ValueError("invalid round-one validation row")
        by_seed.append(indexed)
    diagnostics = []
    for r in validation:
        rows = [table[r.asset_id] for table in by_seed]
        diagnostics.append(
            {
                "asset_id": r.asset_id,
                "split": "val",
                "mining_round": 1,
                **profile(r),
                "abs_rel": fmean(x["depth_absrel"] for x in rows),
                "delta1": fmean(x["depth_delta_1_25"] for x in rows),
                "retrieval_rank": median(x["text_to_3d_rank"] for x in rows),
            }
        )
    plan = plan_hard_mining(diagnostics, top_k=top_k, min_support=min_support, budget=budget)
    plan.update(
        optimization_seeds=sorted(evaluations),
        baseline="mix_0",
        min_support=min_support,
        top_k=top_k,
        aggregation="Mean AbsRel and delta1, median full-gallery text-to-3D rank per asset",
        profile="AABB aspect >= 2.5, faces >= 10000, material substring metal (casefolded)",
    )
    return plan, diagnostics


def round_two_arms(
    baseline: Sequence[AssetRecord],
    controls: Sequence[AssetRecord],
    generated: Sequence[AssetRecord],
    plan: dict,
    lineages: Mapping[str, str],
    held_ids: Iterable[str],
    *,
    seed: int = 2026,
) -> dict[str, list[AssetRecord]]:
    """Replace the same slots, matching generator and example count per slot.

    Both pools must already be quality gated and globally deduplicated. Accept
    only measured matches to the validation plan. Honor its per-cell quotas
    when possible, filling shortfalls only from other matching candidates.
    """
    all_rows = [*baseline, *controls, *generated]
    validate_asset_ids(all_rows)
    blocked = {lineages[uid] for uid in held_ids}
    groups = [lineages[r.asset_id] for r in all_rows]
    if len(groups) != len(set(groups)) or blocked.intersection(groups):
        raise ValueError("shared lineage in intervention pools")
    if any(
        not r.score or not _accepted(r) or r.extra.get("split", "train") != "train"
        for r in all_rows
    ):
        raise ValueError("expected gated training data only")
    if any(r.source in SYNTHETIC for r in baseline) or any(
        r.source not in SYNTHETIC for r in [*controls, *generated]
    ):
        raise ValueError("expected a real baseline and synthetic additions")
    if any(r.mining_round != 2 for r in generated) or any(r.mining_round == 2 for r in controls):
        raise ValueError("expected new targets and independent control data")
    count = plan["budget"]
    if not 0 < count < len(baseline) or sum(b["budget"] for b in plan["buckets"]) != count:
        raise ValueError("invalid replacement budget")
    candidates = sorted(
        (r for r in generated if in_plan(r, plan)), key=lambda r: _key(seed, r.asset_id)
    )
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} measured target matches for {count} slots")
    selected = []
    surplus = []
    for bucket in plan["buckets"]:
        matches = [r for r in candidates if in_plan(r, {"buckets": [bucket]})]
        quotas = {s: v["count"] for s, v in bucket["targets"].items()}
        chosen, remaining = [], []
        for row in matches:
            if quotas.get(row.source.value, 0) > 0:
                chosen.append(row)
                quotas[row.source.value] -= 1
            else:
                remaining.append(row)
        n = bucket["budget"] - len(chosen)
        selected.extend(chosen + remaining[:n])
        surplus.extend(remaining[n:])
    selected.extend(sorted(surplus, key=lambda r: _key(seed, r.asset_id))[: count - len(selected)])
    validate_asset_ids(selected)
    random_by_source = {}
    for row in sorted(controls, key=lambda r: _key(seed, r.asset_id)):
        random_by_source.setdefault(row.source, []).append(row)
    slots = sorted(range(len(baseline)), key=lambda i: _key(seed, baseline[i].asset_id))[:count]
    randomized = list(baseline)
    targeted = list(baseline)
    for index, target in zip(
        slots, sorted(selected, key=lambda r: _key(seed, r.asset_id)), strict=True
    ):
        if not random_by_source.get(target.source):
            raise ValueError("not enough matched controls")
        randomized[index] = random_by_source[target.source].pop()
        targeted[index] = target
    return {"random_add": randomized, "targeted_add": targeted}


def gallery_slices(
    test: Sequence[AssetRecord], train: Sequence[AssetRecord], plan: dict, *, tail_count: int = 1
) -> dict[str, list[str]]:
    """Freeze masks once, counting labels only in the preselection real training pool."""
    validate_asset_ids([*test, *train])
    if any(r.extra.get("split") != "train" for r in train) or any(
        r.source in SYNTHETIC or r.extra.get("split") != "test" for r in test
    ):
        raise ValueError("incorrect split in slice construction")
    counts = Counter(_category(r) for r in train if r.source not in SYNTHETIC)
    return {
        "overall": [r.asset_id for r in test],
        "long_tail": [r.asset_id for r in test if counts[_category(r)] <= tail_count],
        "hard_bucket": [r.asset_id for r in test if in_plan(r, plan)],
    }


def slice_metrics(table: Sequence[dict], slices: Mapping[str, Sequence[str]]) -> dict:
    """Aggregate pixels identically to GeometryMetrics, queries against the full gallery."""
    by_id = {row["asset_id"]: row for row in table}
    if len(by_id) != len(table) or set(slices["overall"]) != set(by_id):
        raise ValueError("incomplete or repeated gallery")
    for row in table:
        for key in ("text_to_3d_rank", "3d_to_text_rank"):
            if not isinstance(row[key], int) or not 1 <= row[key] <= len(table):
                raise ValueError("invalid full-gallery rank")
        if min(row["depth_pixels"], row["normal_pixels"]) < 1:
            raise ValueError("empty supervision")

    result = {}
    for name, ids in slices.items():
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
            raise ValueError(f"empty, repeated or unknown IDs in {name}")
        rows = [by_id[i] for i in ids]
        metrics = {}
        for field, weight in (
            ("depth_absrel", "depth_pixels"),
            ("depth_delta_1_25", "depth_pixels"),
            ("normal_mean_angular_error_deg", "normal_pixels"),
            ("normal_below_11_25_deg", "normal_pixels"),
        ):
            weighted = math.fsum(r[field] * r[weight] for r in rows)
            metrics[field] = weighted / math.fsum(r[weight] for r in rows)
        for direction in ("text_to_3d", "3d_to_text"):
            ranks = [r[f"{direction}_rank"] for r in rows]
            metrics[f"{direction}_mean_rank"] = fmean(ranks)
            for k in (1, 5):
                metrics[f"{direction}_r{k}"] = fmean(rank <= k for rank in ranks)
        result[name] = metrics
    return result


def summarize(
    scores: Sequence[dict], slices: Mapping[str, Sequence[str]], seeds: Sequence[int]
) -> dict:
    """Guard equal budgets before computing per-seed tables and sample SD."""
    if len(set(seeds)) != len(seeds) or len(seeds) < 2 or not scores:
        raise ValueError("need repeated independent runs")
    reference = scores[0]

    def budget(row):
        config = {k: v for k, v in row["config"].items() if k != "seed"}
        return row["train_N"], row["train_views"], config

    grouped = {}
    for run in scores:
        if budget(run) != budget(reference):
            raise ValueError("inconsistent optimization or data budgets")
        group = grouped.setdefault(
            run["arm"], {"train_sha256": run["train_sha256"], "per_seed": {}}
        )
        seed = run["config"]["seed"]
        if seed in group["per_seed"] or group["train_sha256"] != run["train_sha256"]:
            raise ValueError("repeated seed or changed training set")
        group["per_seed"][seed] = slice_metrics(run["test"], slices)
    for group in grouped.values():
        if set(group["per_seed"]) != set(seeds):
            raise ValueError("missing or unexpected seeds")
        summary = {}
        for name in slices:
            summary[name] = {}
            for key in group["per_seed"][seeds[0]][name]:
                values = [group["per_seed"][s][name][key] for s in seeds]
                if not all(map(math.isfinite, values)):
                    raise ValueError("non-finite metric")
                summary[name][key] = {"mean": fmean(values), "std": stdev(values)}
        group["summary"] = summary
    return grouped
