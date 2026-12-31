"""Controlled same-generation hard-example mining with a sealed 72-fit protocol.

Call plan_study on globally deduplicated, scored records and the output of
mixture_flywheel.joint_lineages (include previous releases and all stages).
Pass the plan and a mapping of ID to FrozenPool row to run_shard. Run every
validation shard first, then seal_study once, then the test shards.
Run python -m meshforge.eval.round2_diagnosis LOCK ITEMS for CPU replay.
Only fitting requires torch. No model or original asset is needed for replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord, AssetSource
from meshforge.curation.mixture import SYNTHETIC, _accepted, _key
from meshforge.recipe import atomic_output, validate_asset_ids

from . import TrainConfig
from .mixture_flywheel import profile

SEEDS = (17, 42, 73)
GALLERIES = ("g1", "g2", "g3")
BASELINE = "real_180_s360"
PRIMARY = "additive_targeted_w10_s360"
CONTROL = "additive_random_w10_s360"
N_SYNTH = 40
MIN_SUPPORT = 10
BATCH_SIZE = 16


@dataclass(frozen=True)
class Arm:
    selection: Literal["real", "random", "targeted"]
    steps: int
    real: int = 180
    low_dose: bool = False


ARMS = {
    BASELINE: Arm("real", 360),
    "replace_random_40_s360": Arm("random", 360, 140),
    "replace_targeted_40_s360": Arm("targeted", 360, 140),
    CONTROL: Arm("random", 360, low_dose=True),
    PRIMARY: Arm("targeted", 360, low_dose=True),
    "real_180_oversampled_s440": Arm("real", 440),
    "additive_random_s440": Arm("random", 440),
    "additive_targeted_s440": Arm("targeted", 440),
}


def _digest(data) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _bucket(record: AssetRecord) -> str:
    # All synthetic meshes share one face budget. Pool the v1 complexity bins
    # so targeting is independent of the decimator setting.
    traits = profile(record)
    return f"{traits['category']} / {traits['material_tags'][0]}"


def _generation(record: AssetRecord) -> dict:
    """Require per-candidate provenance attached by the production run."""
    info = record.extra
    spec = info.get("generation") or {}
    after = info.get("stages", {}).get("after", {})
    audit = after.get("audit", {})
    required = ("batch", "sampler", "face_budget", "prompt_template", "render", "gates")
    if (
        record.source != AssetSource.GEN3D_BOOTSTRAP
        or any(not spec.get(field) for field in required)
        or Path(info.get("shape_model", "")).name != "Hunyuan3D-2mini"
        or Path(info.get("studio_model", "")).name != "sdxl-turbo"
        or not info.get("steps")
        or not info.get("octree_resolution")
        or not after.get("accepted")
        or not record.render
        or record.render.num_views <= 0
        or type(spec["face_budget"]) is not int
        or not 0 < audit.get("face_count", 0) <= spec["face_budget"]
        or info.get("target_faces", spec["face_budget"]) != spec["face_budget"]
    ):
        raise ValueError("missing or incompatible Hunyuan3D-2mini generation evidence")
    return {
        **spec,
        "model": "Hunyuan3D-2mini",
        "studio": "sdxl-turbo",
        "steps": info["steps"],
        "octree_resolution": info["octree_resolution"],
        "min_alignment": info.get("min_alignment"),
        "min_prompt_fidelity": info.get("min_prompt_fidelity"),
        "mining_round": record.mining_round,
        "screening_render": [
            record.render.backend,
            record.render.num_views,
            *record.render.resolution,
        ],
    }


def plan_study(
    real: Sequence[AssetRecord],
    synthetic: Sequence[AssetRecord],
    lineages: Mapping[str, str],
    *,
    exclude: Iterable[str],
    exclude_from_test: Iterable[str],
    seed: int = 1203,
    exclusive_validation: bool = False,
) -> dict:
    """Reserve all three galleries before any development draws.

    Exclude old test components everywhere. Prior mining and calibration
    components can be blocked specifically from the galleries. With at
    least 780 assets, exclusive_validation can reserve three disjoint
    validation sets outside every training draw as well.
    """
    records = [*real, *synthetic]
    validate_asset_ids(records)
    if len(synthetic) <= N_SYNTH:
        raise ValueError("need more than 40 synthetic candidates to compare selection")
    if any(r.dataset_source != "objaverse" or r.source in SYNTHETIC for r in real):
        raise ValueError("expected real Objaverse assets")
    if any(
        not r.score
        or not math.isfinite(r.score.overall_score)
        or not r.annotation
        or not r.annotation.detailed_caption.strip()
        or not r.annotation.orientation_ok
        or r.annotation.has_clutter_or_floor
        or not _accepted(r)
        for r in records
    ):
        raise ValueError("expected quality-gated assets only")
    if any(r.extra.get("split", "train") != "train" for r in synthetic):
        raise ValueError("synthetic candidates must be training data")
    generation = _generation(synthetic[0])
    if any(_generation(r) != generation for r in synthetic):
        raise ValueError("mixed generation settings or batches")
    hold = set(exclude)
    reserve = set(exclude_from_test)
    hold.update(r.asset_id for r in real if r.extra.get("split") == "test")
    reserve.update(r.asset_id for r in real if r.extra.get("split") == "val")
    ids = {r.asset_id for r in records}
    if any(not lineages.get(i) for i in ids | hold | reserve):
        raise ValueError("incomplete joint lineage map")
    if len({lineages[i] for i in ids}) != len(ids):
        raise ValueError("duplicate lineage within the curated pool")
    if len({r.extra.get("feature_key", r.asset_id) for r in records}) != len(ids):
        raise ValueError("shared feature cache key")
    blocked = {lineages[i] for i in hold}
    no_test = blocked | {lineages[i] for i in reserve}
    if any(lineages[r.asset_id] in blocked for r in synthetic):
        raise ValueError("excluded synthetic lineage")
    available = {r.asset_id for r in real if lineages[r.asset_id] not in blocked}
    eligible = sorted(
        (i for i in available if lineages[i] not in no_test), key=lambda i: _key(seed, i)
    )
    if len(eligible) < 300 or len(available) < 580:
        raise ValueError("need 300 exclusive test assets and at least 280 development assets")
    development = available.difference(eligible[:300])
    if exclusive_validation and len(development) < 480:
        raise ValueError("need 780 independent assets for exclusive validation")
    held = (
        sorted(development, key=lambda i: _key(seed + 4, i))[:300] if exclusive_validation else []
    )
    development.difference_update(held)
    splits = {}
    for index, name in enumerate(GALLERIES):
        order = sorted(development, key=lambda i: _key(seed + index + 1, i))
        splits[name] = {
            "train": order[:180],
            "val": held[100 * index : 100 * (index + 1)] if held else order[180:280],
            "test": eligible[100 * index : 100 * (index + 1)],
        }
    return {
        "seed": seed,
        "exclusive_validation": exclusive_validation,
        "generation": generation,
        "protocol": {name: asdict(arm) for name, arm in ARMS.items()},
        "seeds": list(SEEDS),
        "batch_size": BATCH_SIZE,
        "min_support": MIN_SUPPORT,
        "splits": splits,
        "buckets": {r.asset_id: _bucket(r) for r in records},
        "feature_hashes": {
            r.asset_id: _digest(
                [r.extra.get("feature_key", r.asset_id), r.annotation.detailed_caption]
            )
            for r in records
        },
        "candidates": sorted(r.asset_id for r in synthetic),
        # Component roots can include filenames. Keep only opaque tokens.
        "components": {i: _digest(lineages[i]) for i in sorted(ids)},
        "excluded_components": sorted(map(_digest, blocked)),
        "test_excluded_components": sorted(map(_digest, no_test)),
    }


def mine_buckets(
    validation: Mapping[str, str], predictions: Iterable[dict], *, min_support: int = MIN_SUPPORT
) -> list[dict]:
    """Order supported cells by the rate of rank > 1 over queries and seeds."""
    if min_support < MIN_SUPPORT or len(validation) != 100:
        raise ValueError("need a 100-item validation gallery and support of at least 10")
    support = Counter(validation.values())
    errors = Counter()
    seen = set()
    for row in predictions:
        uid, seed, rank = row["asset_id"], row["seed"], row["text_to_3d_rank"]
        if (
            row["split"] != "val"
            or row["arm"] != BASELINE
            or uid not in validation
            or seed not in SEEDS
            or (uid, seed) in seen
            or type(rank) is not int
            or not 1 <= rank <= len(validation)
        ):
            raise ValueError("invalid or contaminated baseline validation predictions")
        seen.add((uid, seed))
        errors[validation[uid]] += rank != 1
    if len(seen) != len(validation) * len(SEEDS):
        raise ValueError("incomplete validation predictions")
    ranked = [
        {
            "bucket": name,
            "support": n,
            "misses": errors[name],
            "error_rate": errors[name] / (n * len(SEEDS)),
        }
        for name, n in support.items()
        if n >= min_support
    ]
    if not ranked:
        raise ValueError("no supported hard buckets")
    return sorted(ranked, key=lambda b: (-b["error_rate"], b["bucket"]))


def seal_study(plan: dict, validation: Sequence[dict]) -> dict:
    """Commit the two worst supported buckets and both interventions before testing."""
    _check_design(plan)
    digest = _digest(plan)
    if any(r["gallery"] not in GALLERIES or r["plan_sha256"] != digest for r in validation):
        raise ValueError("unexpected validation plan or gallery")
    buckets = plan["buckets"]
    splits = {}
    for j, name in enumerate(GALLERIES):
        split = plan["splits"][name]
        rows = [r for r in validation if r["gallery"] == name]
        train_hash = _digest(split["train"])
        if any(r["train_sha256"] != train_hash for r in rows):
            raise ValueError("unexpected validation training roster")
        ranked = mine_buckets({i: buckets[i] for i in split["val"]}, rows)
        hard = {r["bucket"] for r in ranked[:2]}
        mask = [i for i in split["test"] if buckets[i] in hard]
        if not mask:
            raise ValueError("empty hard slice")
        seed = plan["seed"] + 100 * (j + 1)
        pool = plan["candidates"]
        matches = [i for i in pool if buckets[i] in hard]
        if len(matches) < N_SYNTH:
            raise ValueError(f"only {len(matches)} measured matches, expand the same generation")
        random = sorted(pool, key=lambda i: _key(seed, i))[:N_SYNTH]
        targeted = sorted(matches, key=lambda i: _key(seed + 1, i))[:N_SYNTH]
        # Independent draws. Overlap and random hits are part of the estimand.
        splits[name] = {
            **split,
            "validation_ranking": ranked,
            "hard": mask,
            "matches": len(matches),
            "random": random,
            "targeted": targeted,
            "random_hits": len(set(random) & set(matches)),
            "overlap": len(set(random) & set(targeted)),
        }
    locked = {**plan, "splits": splits, "validation": list(validation)}
    return {"study": locked, "sha256": _digest(locked)}


def training_ids(split: dict, arm: Arm) -> list[str]:
    # The real order is a split-specific random permutation. The final 40
    # slots are identical in both replacements and every seed sees the same IDs.
    ids = split["train"][: arm.real]
    if arm.selection != "real":
        ids.extend(split[arm.selection])
    return ids


def budget(arm: Arm) -> dict:
    """Exact slot counts for each head under this protocol's epoch lengths."""
    count = 0 if arm.selection == "real" else N_SYNTH
    total = BATCH_SIZE * arm.steps
    if not count:
        synthetic = 0
    elif arm.low_dose:
        synthetic = total // 10
    else:
        # Both the asset and view schedules end on a full epoch.
        if total % (4 * (arm.real + count)):
            raise ValueError("nonintegral four-view epochs")
        synthetic = total // (arm.real + count) * count
    return {
        "steps": arm.steps,
        "batch_size": BATCH_SIZE,
        "real_assets": arm.real,
        "synthetic_assets": count,
        "real_slots_per_head": total - synthetic,
        "synthetic_slots_per_head": synthetic,
        "synthetic_fraction": synthetic / total,
    }


def _check_design(plan: dict) -> None:
    if (
        plan["protocol"] != {name: asdict(arm) for name, arm in ARMS.items()}
        or plan["seeds"] != list(SEEDS)
        or plan["batch_size"] != BATCH_SIZE
        or plan["min_support"] != MIN_SUPPORT
        or set(plan["splits"]) != set(GALLERIES)
    ):
        raise ValueError("unexpected study design")
    groups = plan["components"]
    candidates = plan["candidates"]
    if len(set(groups.values())) != len(groups) or len(set(candidates)) != len(candidates):
        raise ValueError("repeated lineage or candidate")
    development = set(candidates)
    galleries = set()
    validation, training = set(), set()
    for split in plan["splits"].values():
        train, val, test = split["train"], split["val"], split["test"]
        if (
            [len(train), len(val), len(test)] != [180, 100, 100]
            or len(set(train + val + test)) != 380
            or set(candidates).intersection(train + val)
        ):
            raise ValueError("invalid within-split allocation")
        development.update(train + val)
        validation.update(val)
        training.update(train)
        galleries.update(test)
    if plan["exclusive_validation"] and (len(validation) != 300 or validation & training):
        raise ValueError("exclusive validation leakage")
    if (
        len(galleries) != 300
        or galleries & development
        or {groups[i] for i in galleries}.intersection(plan["test_excluded_components"])
        or {groups[i] for i in galleries | development}.intersection(plan["excluded_components"])
    ):
        raise ValueError("test or excluded lineage leakage")


def _verify_lock(lock: dict) -> tuple[dict, str]:
    study = lock["study"]
    if lock["sha256"] != _digest(study):
        raise ValueError("study lock changed")
    plan = dict(study)
    validation = plan.pop("validation")
    plan["splits"] = {
        name: {k: split[k] for k in ("train", "val", "test")}
        for name, split in study["splits"].items()
    }
    if seal_study(plan, validation) != lock:
        raise ValueError("selection differs from the validation lock")
    return study, _digest(plan)


def low_dose_batches(seed: int, views: int = 1):
    """Interleave shuffled epochs. Exactly 576 of 5,760 slots are synthetic.

    The fractional allocation carries over between batches. Each five steps
    consume eight synthetic items, each batch contains one or two. Apply the
    same schedule to individual views (geometry) and assets (retrieval).
    """
    import torch

    if views not in (1, 4):
        raise ValueError("expected assets or four-view bundles")

    def stream(size, offset, stream_seed):
        rng = torch.Generator().manual_seed(stream_seed)
        while True:
            yield from (torch.randperm(size, generator=rng) + offset).tolist()

    real = stream(180 * views, 0, seed)
    synthetic = stream(N_SYNTH * views, 180 * views, seed + 1)
    for step in range(360):
        n = (step + 1) * BATCH_SIZE // 10 - step * BATCH_SIZE // 10
        yield torch.tensor(
            [next(real) for _ in range(BATCH_SIZE - n)] + [next(synthetic) for _ in range(n)]
        )


def _fit_low_dose(pool, config: TrainConfig):
    """Match v1 fit_probes, with separate real and synthetic epoch streams."""
    import torch
    from torch.nn import functional as F

    from .geometry_ablation import DenseDecoder
    from .retrieval_ablation import DualAdapter, _contrastive_loss

    torch.manual_seed(config.seed)
    device = pool.device
    decoder = DenseDecoder(tuple(x.shape[1] for x in pool.pyramid)).to(device)
    adapter = DualAdapter(pool.images.shape[1], pool.texts.shape[1]).to(device)
    losses = {}
    for name, head, views in (("geometry", decoder, 4), ("retrieval", adapter, 1)):
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for batch in low_dose_batches(config.seed, views):
            idx = batch.to(device)
            if name == "geometry":
                pred, normals = pool.predict(decoder, idx)
                depth, target = pool.depth[idx], pool.normal[idx]
                valid = depth > 0
                cos = (normals * F.normalize(target, dim=1)).sum(dim=1)
                loss = F.smooth_l1_loss(pred[valid].log(), depth[valid].log())
                loss = loss + (1 - cos[target.norm(dim=1) > 0]).mean()
            else:
                logits = adapter(pool.images[idx], pool.texts[idx])
                labels = pool.labels[idx]
                loss = _contrastive_loss(logits / 0.07, labels[:, None] == labels[None, :])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses[name] = float(loss.detach())
    return decoder.eval(), adapter.eval(), losses


def run_shard(
    design: dict,
    rows: Mapping[str, dict],
    directory: Path,
    *,
    validation: bool,
    rank: int,
    world_size: int,
    device: str = "cuda",
) -> list[dict]:
    """Fit nine baselines, then 63 interventions and score all 72 locked fits.

    Each worker receives an independent set of jobs. The caller sets CUDA
    visibility, shares a directory containing features/*.pt, and gathers
    returned item rows across ranks at each of the two barriers.
    """
    import torch

    from .flywheel_v1 import FrozenPool, evaluate_probes, fit_probes
    from .geometry_ablation import DenseDecoder
    from .retrieval_ablation import DualAdapter

    if not 0 <= rank < world_size:
        raise ValueError("invalid shard")
    if validation:
        _check_design(design)
        study, plan_hash = design, _digest(design)
    else:
        study, plan_hash = _verify_lock(design)
    phase = "val" if validation else "test"
    target = torch.device(device)
    folder = directory / "probes"
    folder.mkdir(parents=True, exist_ok=True)

    def pool(ids):
        examples = [rows[i] for i in ids]
        for i, row in zip(ids, examples, strict=True):
            if row["asset_id"] != i or study["feature_hashes"][i] != _digest(
                [row["key"], row["caption"]]
            ):
                raise ValueError("asset version or caption changed")
        result = FrozenPool(examples, directory / "features", target)
        if result.views != 4:
            raise ValueError("expected four views per asset")
        return result

    arms = [BASELINE] if validation else list(ARMS)
    # Partition before grouping by gallery. Baselines stay on their validation
    # ranks and all four ranks train exactly 18 pairs across the two phases.
    jobs = [(g, a, s) for a in arms for g in GALLERIES for s in SEEDS]
    output = []
    current, gallery = None, None
    for name, arm, seed in sorted(jobs[rank::world_size], key=lambda job: job[0]):
        split = study["splits"][name]
        if current != name:
            current, gallery = name, pool(split[phase])
        spec = ARMS[arm]
        cfg = TrainConfig(seed=seed, steps=spec.steps, batch_size=BATCH_SIZE)
        checkpoint = folder / f"{name}-{seed}.pt"
        ids = training_ids(split, spec)
        if not validation and arm == BASELINE:
            expected = {
                r["checkpoint_sha256"]
                for r in study["validation"]
                if r["gallery"] == name and r["seed"] == seed
            }
            with checkpoint.open("rb") as stream:
                if expected != {file_hexdigest(stream)}:
                    raise ValueError("baseline weights changed after validation")
                stream.seek(0)
                state = torch.load(stream, weights_only=True, map_location=target)
            if (state["plan"], state["gallery"], state["config"]) != (plan_hash, name, asdict(cfg)):
                raise ValueError("baseline checkpoint mismatch")
            decoder = DenseDecoder(tuple(x.shape[1] for x in gallery.pyramid)).to(target)
            adapter = DualAdapter(gallery.images.shape[1], gallery.texts.shape[1]).to(target)
            decoder.load_state_dict(state["geometry"])
            adapter.load_state_dict(state["retrieval"])
            losses = state["losses"]
        else:
            train = pool(ids)
            fit = _fit_low_dose if spec.low_dose else fit_probes
            decoder, adapter, losses = fit(train, cfg)
            del train
            if validation:
                with atomic_output(checkpoint, mode="wb") as stream:
                    torch.save(
                        {
                            "plan": plan_hash,
                            "gallery": name,
                            "config": asdict(cfg),
                            "geometry": decoder.state_dict(),
                            "retrieval": adapter.state_dict(),
                            "losses": losses,
                        },
                        stream,
                    )
        table = evaluate_probes(decoder.eval(), adapter.eval(), gallery)
        meta = {
            "gallery": name,
            "arm": arm,
            "seed": seed,
            "split": phase,
            "train_sha256": _digest(ids),
        }
        if validation:
            with checkpoint.open("rb") as stream:
                meta.update(plan_sha256=plan_hash, checkpoint_sha256=file_hexdigest(stream))
        else:
            meta["lock_sha256"] = design["sha256"]
        print(
            json.dumps({**meta, "config": asdict(cfg), "rank": rank, "losses": losses}), flush=True
        )
        output.extend({**meta, **row} for row in table)
    return output


# Each entry lists the minuend first. Low dose vs replacement changes both
# the real coverage and synthetic frequency. It is a recipe comparison.
CONTRASTS = {
    "primary": (PRIMARY, CONTROL),
    "low_dose_targeted_vs_real": (PRIMARY, BASELINE),
    "low_dose_random_vs_real": (CONTROL, BASELINE),
    "replacement_targeted_vs_random": ("replace_targeted_40_s360", "replace_random_40_s360"),
    "replacement_targeted_vs_real": ("replace_targeted_40_s360", BASELINE),
    "replacement_random_vs_real": ("replace_random_40_s360", BASELINE),
    "equal_step_targeted_vs_random": ("additive_targeted_s440", "additive_random_s440"),
    "equal_step_targeted_vs_real": ("additive_targeted_s440", "real_180_oversampled_s440"),
    "equal_step_random_vs_real": ("additive_random_s440", "real_180_oversampled_s440"),
    "targeted_low_dose_vs_replacement": (PRIMARY, "replace_targeted_40_s360"),
    "random_low_dose_vs_replacement": (CONTROL, "replace_random_40_s360"),
    "real_extra_steps": ("real_180_oversampled_s440", BASELINE),
}


def _paired_arrays(study: dict, digest: str, items: Iterable[dict]):
    """Require the complete rectangular grid and identical pixel denominators."""
    offsets = {g: {i: j for j, i in enumerate(s["test"])} for g, s in study["splits"].items()}
    train = {
        (g, a): _digest(training_ids(split, spec))
        for g, split in study["splits"].items()
        for a, spec in ARMS.items()
    }
    shape = (len(GALLERIES), len(ARMS), len(SEEDS), 100)
    hits = np.full(shape, np.nan)
    depth = np.empty(shape)
    pixels = np.zeros((len(GALLERIES), 100))
    for row in items:
        g, a, s = row["gallery"], row["arm"], row["seed"]
        i = offsets.get(g, {}).get(row["asset_id"])
        rank, n, d = row["text_to_3d_rank"], row["depth_pixels"], row["depth_absrel"]
        if (
            row["split"] != "test"
            or i is None
            or a not in ARMS
            or s not in SEEDS
            or row["lock_sha256"] != digest
            or row["train_sha256"] != train[g, a]
            or type(rank) is not int
            or not 1 <= rank <= 100
            or type(n) is not int
            or n <= 0
            or not 0 <= d < math.inf
        ):
            raise ValueError("invalid test prediction or changed study")
        j = GALLERIES.index(g)
        key = j, list(ARMS).index(a), SEEDS.index(s), i
        if pixels[j, i] not in (0, n) or not np.isnan(hits[key]):
            raise ValueError("changed pixel counts or repeated prediction")
        pixels[j, i] = n
        hits[key] = 100.0 * (rank == 1)
        depth[key] = d
    if np.isnan(hits).any():
        raise ValueError("incomplete 72-probe grid")
    return hits, depth, pixels


def _stats(values: np.ndarray, draws: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def replay(
    lock: dict, items: Iterable[dict], *, resamples: int = 10000, bootstrap_seed: int = 12003
) -> dict:
    """Recompute paired estimates, conditioning on the three fixed galleries.

    Resample query IDs within each gallery and slice. Keep all three seeds,
    all arms and all views of a sampled ID together. Ranks always refer to
    the full gallery. Recompute the pixel-weighted ratio on each draw.
    """
    if resamples < 1:
        raise ValueError("expected positive bootstrap count")
    study, _ = _verify_lock(lock)
    hits, depth, pixels = _paired_arrays(study, lock["sha256"], items)
    rng = np.random.default_rng(bootstrap_seed)
    arms = {a: {} for a in ARMS}
    contrasts = {key: {} for key in CONTRASTS}

    def summarize(values, draws):
        return {
            **_stats(values, draws.mean(axis=0)),
            "per_gallery": {
                g: {
                    **_stats(values[j], draws[j]),
                    "per_seed": dict(zip(map(str, SEEDS), values[j].tolist(), strict=True)),
                }
                for j, g in enumerate(GALLERIES)
            },
        }

    for scope in ("hard", "overall"):
        scores, replicates = [], []
        for j, name in enumerate(GALLERIES):
            split = study["splits"][name]
            index = [
                i
                for i, uid in enumerate(split["test"])
                if scope == "overall" or uid in split["hard"]
            ]
            n = len(index)
            h, d, w = hits[j][:, :, index], depth[j][:, :, index], pixels[j, index]
            scores.append((h.mean(axis=-1), np.average(d, axis=-1, weights=w)))
            # A row is one complete bootstrap sample in count form. Averaging
            # seeds first is exact because the paired pixel counts are fixed.
            counts = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
            weighted = counts * w
            replicates.append(
                (
                    h.mean(axis=1) @ counts.T / n,
                    (d.mean(axis=1) @ weighted.T) / weighted.sum(axis=1),
                )
            )
        for idx, endpoint in enumerate(("text_to_3d_r1_pct", "depth_absrel")):
            field = f"{scope}_{endpoint}"
            point = np.stack([s[idx] for s in scores], axis=1)
            draws = np.stack([d[idx] for d in replicates], axis=1)
            for i, arm in enumerate(ARMS):
                arms[arm][field] = summarize(point[i], draws[i])
            for key, (left, right) in CONTRASTS.items():
                a, b = list(ARMS).index(left), list(ARMS).index(right)
                contrasts[key][field] = summarize(point[a] - point[b], draws[a] - draws[b])
    return {
        "study_sha256": lock["sha256"],
        "probes": len(ARMS) * len(SEEDS) * len(GALLERIES),
        "seeds": list(SEEDS),
        "budgets": {name: budget(arm) for name, arm in ARMS.items()},
        "generation": study["generation"],
        "candidate_count": len(study["candidates"]),
        "mining": {
            name: {
                field: split[field]
                for field in ("validation_ranking", "random_hits", "matches", "overlap")
            }
            for name, split in study["splits"].items()
        },
        "bootstrap": {
            "resamples": resamples,
            "seed": bootstrap_seed,
            "method": "paired asset percentile, fixed gallery, seeds together, equal gallery weights",
        },
        "units": "R@1 in percent, differences in percentage points. Lower AbsRel is better.",
        "hard_sizes": {g: len(study["splits"][g]["hard"]) for g in GALLERIES},
        "arms": arms,
        "pairs": {k: list(v) for k, v in CONTRASTS.items()},
        "contrasts": contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("items", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.items.open(encoding="utf-8") as stream:
        result = replay(json.loads(args.lock.read_text()), (json.loads(line) for line in stream))
    if args.output:
        with atomic_output(args.output) as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
