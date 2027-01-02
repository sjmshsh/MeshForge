"""Controlled self-training on geometry and held-out recipe forecasting.

The CPU metric, contrast and forecasting routines need no network or weights.
The GPU pilot requires the v1.2 G cache, locked alignment and local TRELLIS.2
extensions, pynvml, embreex, timm and Transformers. Use a fresh directory
per seed. Set CUDA_VISIBLE_DEVICES=0 and OMP_NUM_THREADS=4 on a dedicated
Linux worker with all other GPUs idle. A trip terminates the worker.

Example with pathlib paths and GSO candidate and prior-exposure records::

    verify_training(baseline, raw_inventory)
    seal_gso(run, candidates, excluded)
    with guarded_run(run):
        fit_panel(run, baseline, weights)
        evaluate_panel(run, baseline, weights, models, dino=conditioning_weights,
                       historical_mix=v13_run)
    public = summarize_panel(run, baseline)

The optional historical adapters are measured separately. All six forecasts
use the same single-draw budget, teacher, image conditions and holdout.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from meshforge.eval import gen3d_lora_bench as bench
from meshforge.eval import gen3d_synth_recipe as recipe

PATHS = ("full_replacement", "fixed_teacher_70_30", "recursive_70_30", "history_replay_70_30")
RATIOS = (0, 10, 20, 30, 50, 100)
TAILS = ("thin_rod", "hollow", "high_genus")
GIB = 2**30


def checkpoint(path, generation):
    """Identical interventions with the same seed share one deterministic trajectory."""
    if path not in PATHS or generation not in range(4):
        raise ValueError("unknown path or generation")
    if not generation:
        return "mix0"
    if path == PATHS[0]:
        return "mix100" if generation == 1 else f"full{generation}"
    if path == PATHS[1] or generation == 1:
        return "mix30"
    return ("recursive" if path == PATHS[2] else "history") + str(generation)


def _sources(name):
    if name in {f"mix{p}" for p in RATIOS}:
        return int(name[3:]), ["mix0"]
    for path in PATHS:
        for generation in (2, 3):
            if name == checkpoint(path, generation):
                ancestors = [checkpoint(path, g) for g in range(generation)]
                return (100 if path == PATHS[0] else 30), (
                    ancestors if path == PATHS[3] else ancestors[-1:]
                )
    raise ValueError("unknown intervention")


def schedule(name, *, steps=300, seed=17, size=180):
    """Return (fixed conditioning index, target source) for each optimizer step.

    Permute real families without replacement each epoch. Nest synthetic
    draws within each ten steps across ratios. Balance replay by count and
    fix all randomness independently of target token count or network state.
    """
    if steps < 1 or steps % 10 or size < 1:
        raise ValueError("need positive size and complete ten-step blocks")
    percent, sources = _sources(name)
    order, mask, history = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    ids = np.concatenate([order.permutation(size) for _ in range(math.ceil(steps / size))])
    picks = np.concatenate([mask.permutation(10) for _ in range(steps // 10)]) < percent // 10
    teachers = []
    while len(teachers) < picks.sum():
        teachers.extend(history.permutation(sources).tolist())
    selected = iter(teachers)
    return [(int(i), next(selected) if pick else "real") for i, pick in zip(ids, picks)]


def _target(run, arm, index):
    return run / "feedback" / arm / f"{index}.npz"


def verify_training(baseline, inventory):
    """Bind all 180 real inputs to checked CC records and the sealed G-arm manifest."""
    recipe._verify(baseline / "manifests/G.jsonl", recipe.LOCK["manifests/G.jsonl"])
    rows = bench._rows(baseline, "G")
    records = {
        r["asset_id"]: r for r in bench._jsonl(inventory) if r["dataset_source"] == "objaverse"
    }
    if len(rows) != 180 or len({r["family"] for r in rows}) != 180:
        raise ValueError("expected 180 independent families")
    licenses = Counter()
    for row in rows:
        raw = records[row["asset_id"]]
        if (
            raw["license"] not in {"CC0-1.0", "CC-BY-4.0"}
            or raw["sha256"] != row["raw_sha256"]
            or row["dataset_source"] != "objaverse"
            or row["view"] != 0
        ):
            raise ValueError("unexpected real data or license")
        for file, key in (
            ("mesh_path", "sha256"),
            ("image", "image_sha256"),
            ("camera", "camera_sha256"),
        ):
            recipe._verify(Path(row[file]), row[key])
        licenses[raw["license"]] += 1
    return dict(licenses)


@contextmanager
def guarded_run(run, *, seconds=12 * 3600):
    """For a dedicated Linux worker process only. Trip terminates the process.

    Poll independently during CUDA calls and fail closed on unreadable sensors.
    Charge elapsed process time including initialization against one cumulative
    budget. The saved ledger is local and contains only numeric telemetry.
    """
    import fcntl
    import subprocess
    import threading

    import pynvml as nv

    from meshforge.streaming import HealthTrip, NodeHealthGuard
    from meshforge.streaming.engine import _sample

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("OMP_NUM_THREADS") != "4":
        raise RuntimeError("set CUDA_VISIBLE_DEVICES=0 and OMP_NUM_THREADS=4")
    if not 0 < seconds <= 43200:
        raise ValueError("invalid run cap")
    run.mkdir(exist_ok=True, parents=True)
    if (run / "trip.json").exists():
        raise RuntimeError("review the previous health trip before resuming")
    lock = (run / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger = run / "health.jsonl"
    start = time.monotonic()
    prior = 0.0
    if ledger.exists():
        with ledger.open("rb") as f:
            f.seek(max(0, ledger.stat().st_size - 4096))
            prior = json.loads(f.readlines()[-1])["seconds"]
    nv.nvmlInit()
    cards = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
    if not cards:
        raise RuntimeError("no GPU")
    totals = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
    )
    capacities = [int(s) * 2**20 for s in totals.splitlines()]

    def sensors():
        sample = _sample([Path("/tmp"), Path("/workspace")])
        memory = [
            round(g.vram_pct * capacity / 100)
            for g, capacity in zip(sample.gpus, capacities, strict=True)
        ]
        busy = [nv.nvmlDeviceGetUtilizationRates(c).gpu for c in cards]
        if len(sample.gpus) != len(cards):
            raise RuntimeError("GPU telemetry unavailable")
        elapsed = prior + time.monotonic() - start
        record = {
            "seconds": elapsed,
            "vram_bytes": memory,
            "utilization": busy,
            "load_ratio": sample.load_ratio,
            "temp_c": [g.temperature_c for g in sample.gpus],
            "peak_rss_gib": sample.peak_rss_gb,
            "free_gib": list(sample.free_disk_gb.values()),
            "cpu_count": sample.cpu_count,
            "host_ram_pct": sample.ram_pct,
        }
        with ledger.open("a") as log:
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
        if elapsed >= seconds - 5 or max(memory) >= 40 * GIB or any(busy[1:]) or any(memory[1:]):
            raise RuntimeError("pilot budget or GPU isolation lost")
        return sample

    guard = NodeHealthGuard(
        telemetry=sensors,
        max_load_ratio=0.20,
        max_process_gb=32,
        max_gpu_temp_c=78,
        min_free_disk_gb=120,
        max_gpu_vram_pct=100 * 40 * GIB / max(capacities),
        throttle_at=0.98,
        backoff_seconds=0.05,
        checkpoint_path=run / "trip.json",
    )
    stop = threading.Event()

    def monitor():
        while not stop.wait(1):
            try:
                guard.check()
            except HealthTrip:
                os._exit(75)

    guard.check()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("isolate one GPU")
        torch.cuda.set_per_process_memory_fraction(
            37 * GIB / torch.cuda.get_device_properties(0).total_memory
        )
        yield guard
        torch.cuda.synchronize()
    finally:
        stop.set()
        thread.join()
        guard.check()
        nv.nvmlShutdown()
        lock.close()


def _adapter(run, name, steps, seed, stage):
    return bench._adapter_file(run, f"{name}_{steps}", seed, stage)


def _train_stage(run, baseline, weights, name, stage, plan, seed, save_steps):
    import torch
    import torch.utils.checkpoint
    from safetensors.torch import save_file

    shape = stage == "shape"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    rank = 16 if shape else 8
    model = bench._model(
        weights, bench._SHAPE_FLOW if shape else bench._SS_FLOW, use_checkpoint=True
    )
    if model.dtype != torch.bfloat16 or not model.use_checkpoint:
        raise RuntimeError("bf16 checkpointing required")
    model.train()
    params = bench._attach(model, rank)
    optimizer = torch.optim.AdamW(
        params.values(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    rows = bench._rows(baseline, "G")
    items = bench._training_items(baseline, rows, weights, stage)
    norm = bench._normalization(weights)
    mean, std = [torch.tensor(norm[k], device="cuda") for k in ("mean", "std")]
    generated = {}
    for i, source in sorted(set(plan)):
        if source == "real":
            continue
        with np.load(_target(run, source, i)) as data:
            if str(data["condition"]) != rows[i]["image_sha256"]:
                raise ValueError("feedback condition mismatch")
            clean = torch.from_numpy(data[stage]).cuda()
            coords = torch.from_numpy(data["coords"]).int().cuda()
            generated[i, source] = (
                (clean - mean) / std if shape else clean,
                torch.nn.functional.pad(coords, (1, 0)),
                items[i][2],
            )
    rng = np.random.default_rng(seed)
    times = rng.random(1000) if shape else 1 / (1 + np.exp(-rng.normal(1, 1, 1000)))
    times = torch.tensor(times, dtype=torch.float32, device="cuda")
    drop = rng.random(1000) < 0.1
    noise = torch.Generator(device="cuda")
    tokens, draws, families = Counter(), Counter(), Counter()
    start = time.monotonic()
    for step, (i, source) in enumerate(plan, 1):
        item = items[i] if source == "real" else generated[i, source]
        tokens[source] += len(item[1]) if shape else 4096
        draws[source] += 1
        families[rows[i]["family"]] += 1
        optimizer.zero_grad(set_to_none=True)
        noise.manual_seed(seed * 1_000_000 + step - 1)
        loss = bench._flow_loss(model, item, stage, times[step - 1 : step], drop[step - 1], noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 50 == 0 or step == 1:
            print(
                name,
                stage,
                step,
                float(loss.detach()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step in save_steps:
            path = _adapter(run, name, step, seed, stage)
            path.parent.mkdir(exist_ok=True)
            save_file({k: v.detach().cpu() for k, v in params.items()}, str(path))
            recipe._save(
                path.with_suffix(".json"),
                {
                    "name": name,
                    "stage": stage,
                    "rank": rank,
                    "steps": step,
                    "seed": seed,
                    "sha256": bench._digest(path),
                    "seconds": time.monotonic() - start,
                    "tokens": tokens,
                    "draws": draws,
                    "families": len(families),
                    "effective_ancestors": _effective(list(families.values())),
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                },
            )


def _effective(counts):
    if not len(counts):
        return 0.0
    p = np.asarray(counts, dtype=float) / sum(counts)
    return float(np.exp(-np.dot(p, np.log(p))))


def train_recipe(run, baseline, weights, name, *, seed=17):
    """One draw/update in each stage. Use the same 300-step G0 teacher at all horizons."""
    marks = (100, 300, 1000) if name.startswith("mix") else (300,)
    plan = schedule(name, steps=max(marks), seed=seed)
    recipe._verify(baseline / "manifests/G.jsonl", recipe.LOCK["manifests/G.jsonl"])
    for source in sorted({src for _, src in plan} - {"real"}):
        _verify_parent(run, source, {i for i, src in plan if src == source}, seed)
    for stage in ("ss", "shape"):
        _train_stage(run, baseline, weights, name, stage, plan, seed, marks)
        gc.collect()


def _verify_parent(run, name, indices, seed):
    attempts = bench._jsonl(run / "feedback" / name / "attempts.jsonl")
    good = {r["index"]: r for r in attempts if "failure" not in r}
    adapters = _parent_digest(run, name, seed)
    for index in indices:
        row = good.get(index)
        if not row or row["seed"] != seed or row["parent_sha256"] != adapters:
            raise ValueError("missing or incompatible synthetic parent")
        recipe._verify(_target(run, name, index), row["target_sha256"])


def _parent_digest(run, name, seed):
    hashes = [bench._digest(_adapter(run, name, 300, seed, stage)) for stage in ("ss", "shape")]
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def _checked_pipe(run, weights, name, steps, seed):
    for stage in ("ss", "shape"):
        file = _adapter(run, name, steps, seed, stage)
        recipe._verify(file, recipe._read(file.with_suffix(".json"))["sha256"])
    return bench._pilot_model(weights, run, f"{name}_{steps}", seed)[0]


def _rotation(baseline):
    rotation = np.array(recipe._read(baseline / "alignment.json")["rotation"])
    if not np.allclose(rotation, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12):
        raise ValueError("unexpected development alignment")
    return rotation


def _export(pipe, directory, condition, row, seed, noise=0):
    import torch

    cond = torch.from_numpy(np.load(condition)).cuda()
    if not torch.isfinite(cond).all():
        raise ValueError("bad image condition")
    with torch.no_grad():
        trial = recipe._attempt(pipe, cond, row, noise, seed, directory, recovery=True, verify=None)
    trial.pop("arm")
    return trial


def _refeed(mesh, mesh_file, grid_file, rotation, encoders):
    """Convert raw native PLY back to the exact G-arm target frame and VAE means."""
    import torch
    import trimesh

    # _voxelize reads Y-up assets. Undo its coordinate change before the write.
    vertices = np.asarray(mesh.vertices) @ rotation.T @ np.asarray(bench._GLTF_TO_Z)
    trimesh.Trimesh(vertices, mesh.faces, process=False).export(mesh_file)
    grid_file.unlink(missing_ok=True)
    bench._voxelize(({"mesh_path": mesh_file, "asset_id": mesh_file.stem}, grid_file))
    torch.cuda.empty_cache()
    with torch.no_grad(), recipe._workspace(recovery=True):
        return bench._encode_grid(grid_file, *encoders)


def feedback(run, baseline, weights, name, indices, *, seed=17):
    """Generate each requested parent once. A failed target never falls back to real data.

    One retry with a second prespecified noise is allowed for training only.
    Preserve failed attempts in the ledger and abort on a missing parent.
    """
    import torch

    rows = bench._rows(baseline, "G")
    rotation = _rotation(baseline)
    out = run / "feedback" / name
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache()
    pipe = _checked_pipe(run, weights, name, 300, seed)
    parent_digest = _parent_digest(run, name, seed)
    encoders = (
        bench._model(weights, "shape_enc_next_dc_f16c32_fp16"),
        bench._model(weights, "ss_enc_conv3d_16l8_fp16"),
    )
    for index in sorted(set(indices)):
        row = rows[index]
        target = _target(run, name, index)
        if target.exists():
            continue
        for noise in (0, 1):
            trial = _export(pipe, out, bench._condition_path(baseline, row), row, seed, noise)
            trial.update(index=index, parent=name, parent_sha256=parent_digest)
            if "failure" not in trial:
                try:
                    pack = _refeed(
                        bench._mesh(trial["path"]),
                        out / "aligned.ply",
                        out / "grid.npz",
                        rotation,
                        encoders,
                    )
                    tmp = target.with_suffix(".tmp.npz")
                    np.savez(tmp, **pack, condition=row["image_sha256"])
                    trial["target_sha256"] = bench._digest(tmp)
                except (MemoryError, ValueError, torch.cuda.OutOfMemoryError) as err:
                    trial.update(failure=type(err).__name__)
            with (out / "attempts.jsonl").open("a") as log:
                print(json.dumps(trial, allow_nan=False), file=log, flush=True)
            if "failure" not in trial:
                tmp.replace(target)
                break
            torch.cuda.empty_cache()
        else:
            raise RuntimeError(f"no usable synthetic target for {name} index {index}")
        if index % 4 == 3:
            gc.collect()
        print("feedback", name, index, trial["tokens"], trial["seconds"], flush=True)


def fit_panel(run, baseline, weights, *, seed=17):
    """Run or resume all unique trajectories, reusing only identical checkpoints."""
    names = [
        "mix0",
        "mix30",
        "recursive2",
        "recursive3",
        "history2",
        "history3",
        "mix100",
        "full2",
        "full3",
        "mix10",
        "mix20",
        "mix50",
    ]
    needed = {name: set() for name in names}
    for name in names:
        steps = 1000 if name.startswith("mix") else 300
        for i, source in schedule(name, steps=steps, seed=seed):
            if source != "real":
                needed[source].add(i)
    for name in names:
        marks = (100, 300, 1000) if name.startswith("mix") else (300,)
        files = [_adapter(run, name, n, seed, s) for n in marks for s in ("ss", "shape")]
        if any(not p.with_suffix(".json").exists() for p in files):
            train_recipe(run, baseline, weights, name, seed=seed)
        for p in files:
            recipe._verify(p, recipe._read(p.with_suffix(".json"))["sha256"])
        if any(not _target(run, name, i).exists() for i in needed[name]):
            feedback(run, baseline, weights, name, needed[name], seed=seed)
            gc.collect()


def _unit(matrix):
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected a finite nonempty matrix")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("invalid embedding norm")
    return x / norm


def _distribution(real, generated, k, threshold):
    """Linear-kernel Vendi and Naeem et al. density/coverage in one feature space."""
    from scipy.spatial.distance import cdist

    x, y = _unit(real), _unit(generated)
    if x.shape != y.shape or not 1 <= k < len(x):
        raise ValueError("equal sample count, matching features and k < n required")
    similarity = y @ y.T
    spectrum = np.linalg.eigvalsh(similarity / len(y))
    spectrum = spectrum[spectrum > 0]
    # The k-th neighbour excludes the diagonal. Strict inequality follows PRDC.
    distances = cdist(x, x)
    np.fill_diagonal(distances, np.inf)
    radii = np.partition(distances, k - 1, axis=1)[:, k - 1]
    hits = cdist(x, y) < radii[:, None]
    np.fill_diagonal(similarity, -np.inf)
    return {
        "vendi": _effective(spectrum),
        "density": float(hits.sum() / (k * len(y))),
        "coverage": float(hits.any(axis=1).mean()),
        "near_duplicate_rate": float((similarity.max(axis=1) >= threshold).mean()),
    }


def _index(rows):
    data = {}
    for row in rows:
        key = row["family"]
        if not key or key in data:
            raise ValueError("expected one observation per family")
        data[key] = row
    if not data:
        raise ValueError("empty cohort")
    return data


def _quality(rows):
    """Score every attempted F/recall. Distance and debris require a mesh."""
    result = []
    for r in rows:
        if r["success"] is False:
            result.append((0.0, 0.0, 0.0))
            continue
        if r["success"] is not True or not isinstance(r["has_floaters"], bool):
            raise ValueError("invalid export or floater indicator")
        metrics = [float(r[m]) for m in ("f2", "f1", "recall2")]
        if (
            not all(0 <= x <= 1 for x in metrics)
            or metrics[1] > metrics[0]
            or not 0 <= r["chamfer_diag"] < np.inf
        ):
            raise ValueError("invalid surface metrics")
        result.append(metrics)
    return np.asarray(result)


def compute_collapse_metrics(
    outputs,
    references,
    ancestors,
    *,
    matched_families=None,
    k=5,
    duplicate_cosine=0.98,
    pass_f2=0.5,
):
    """Report both feature spaces with all-attempt quality and GT-only tail buckets.

    Each family has one reference (tails, uni3d, dinov2) and one output (success,
    the same embedding keys, f2, f1, recall2, chamfer_diag and has_floaters).
    Failed exports need only family and success=False. Pass the same intersection
    of successful family keys to every arm when any exports failed. Ancestors are
    original training family IDs, one per draw, including synthetic descendants.
    Scores are fractions, Chamfer is unsquared and normalized by the GT diagonal.
    """
    pred, refs = _index(outputs), _index(references)
    if pred.keys() != refs.keys():
        raise ValueError("mismatched held-out families")
    if not 0 < pass_f2 <= 1 or not -1 <= duplicate_cosine <= 1 or not isinstance(k, int) or k < 1:
        raise ValueError("invalid metric thresholds")
    ids = sorted(refs)
    valid = {key for key in ids if pred[key]["success"] is True}
    cohort = set(ids) if matched_families is None else set(matched_families)
    if not cohort <= valid:
        raise ValueError("supply common matched_families across arms with failures")
    families = Counter(ancestors)
    if not families or not all(families):
        raise ValueError("missing training ancestry")
    values = _quality([pred[key] for key in ids])
    summary = dict(zip(("f2", "f1", "recall2"), values.mean(axis=0).tolist(), strict=True))
    for column, label in (("has_floaters", "floater_rate"), ("chamfer_diag", "chamfer_diag")):
        summary[label] = float(np.mean([pred[i][column] for i in sorted(valid)])) if valid else None
    summary.update(
        attempts=len(ids),
        successful=len(valid),
        export_failure_rate=(len(ids) - len(valid)) / len(ids),
        effective_ancestors=_effective(list(families.values())),
        unique_ancestors=len(families),
        matched_count=len(cohort),
        tails={},
        embeddings={},
    )
    for key in ids:
        if not set(refs[key]["tails"]) <= set(TAILS):
            raise ValueError("unknown reference bucket")
    for bucket in (*TAILS, "any"):
        selected = [
            bool(refs[key]["tails"]) if bucket == "any" else bucket in refs[key]["tails"]
            for key in ids
        ]
        subset = values[selected]
        summary["tails"][bucket] = {
            "count": len(subset),
            "f2": float(subset[:, 0].mean()) if len(subset) else None,
            "recall2": float(subset[:, 2].mean()) if len(subset) else None,
            "pass_rate": float((subset[:, 0] >= pass_f2).mean()) if len(subset) else None,
        }
    for encoder in ("uni3d", "dinov2"):
        summary["embeddings"][encoder] = (
            _distribution(
                [refs[i][encoder] for i in sorted(cohort)],
                [pred[i][encoder] for i in sorted(cohort)],
                k,
                duplicate_cosine,
            )
            if len(cohort) > k
            else None
        )
    return summary


def paired_intervals(left, right, *, seed=42, draws=10000, references=None):
    """Left minus right, in pp. Reuse the same indices within a paired cohort.

    Geometry-only diagnostics use pairs of successful exports. Chamfer
    differences are in percentage points of the normalized reference diagonal.
    """
    a, b = _index(left), _index(right)
    if a.keys() != b.keys() or draws < 1:
        raise ValueError("paired family panel and positive draws required")
    ids = sorted(a)
    delta = 100 * (_quality([a[i] for i in ids]) - _quality([b[i] for i in ids]))

    def bootstrap(values, keys):
        rng = np.random.default_rng(seed)
        samples = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
        intervals = np.quantile(samples, [0.025, 0.975], axis=0)
        return {
            key: {"delta_pp": float(values[:, j].mean()), "ci95_pp": intervals[:, j].tolist()}
            for j, key in enumerate(keys)
        }

    keys = ("f2", "f1", "recall2")
    result = bootstrap(delta, keys)
    complete = [i for i in ids if a[i]["success"] and b[i]["success"]]
    result["complete_pairs"] = len(complete)
    if complete:
        diagnostics = np.array(
            [[a[i][k] - b[i][k] for k in ("has_floaters", "chamfer_diag")] for i in complete]
        )
        result.update(bootstrap(100 * diagnostics, ("floater_rate", "chamfer_diag")))
    if references is not None:
        refs = _index(references)
        if refs.keys() != a.keys():
            raise ValueError("mismatched tail references")
        result["tails"] = {}
        for label in (*TAILS, "any"):
            subset = delta[
                [
                    bool(refs[i]["tails"]) if label == "any" else label in refs[i]["tails"]
                    for i in ids
                ]
            ]
            result["tails"][label] = bootstrap(subset, keys) if len(subset) >= 2 else None
    return result


def forecast_recipes(scores):
    """Evaluate prespecified short ranks on complete, paired seed × step × ratio scores.

    Input records contain seed, steps, ratio (integer percent) and mean f2
    (fraction). Ties use average ranks and the smallest synthetic share.
    Undefined ranks cannot pass. Require the median rho and every seed's
    selection regret to meet the bar separately at each horizon.
    """
    from scipy.stats import spearmanr

    cells = {}
    for record in scores:
        key = (record["seed"], record["steps"], record["ratio"])
        if (
            key in cells
            or key[1] not in (100, 300, 1000)
            or key[2] not in RATIOS
            or not 0 <= record["f2"] <= 1
        ):
            raise ValueError("invalid or repeated forecast cell")
        cells[key] = float(record["f2"])
    seeds = sorted({key[0] for key in cells})
    if not seeds or len(cells) != 18 * len(seeds):
        raise ValueError("need all six paired ratios at 100, 300 and 1000 steps")
    forecasts = {}
    for step in (100, 300):
        results = []
        for seed in seeds:
            short, long = [
                np.array([cells[seed, n, ratio] for ratio in RATIOS]) for n in (step, 1000)
            ]
            winner = int(short.argmax())
            rho = (
                float(spearmanr(short, long).statistic) if np.ptp(short) and np.ptp(long) else None
            )
            results.append(
                {
                    "seed": seed,
                    "spearman": rho,
                    "selected_percent": RATIOS[winner],
                    "best_percent": RATIOS[int(long.argmax())],
                    "regret_pp": float(100 * (long.max() - long[winner])),
                    "zero_regret_pp": float(100 * (long.max() - long[0])),
                    "ten_regret_pp": float(100 * (long.max() - long[1])),
                }
            )
        rhos = [s["spearman"] for s in results]
        median = float(np.median(rhos)) if None not in rhos else None
        worst = max(s["regret_pp"] for s in results)
        forecasts[str(step)] = {
            "per_seed": results,
            "median_spearman": median,
            "max_regret_pp": worst,
            "passes": median is not None and median >= 0.7 and worst <= 0.5 + 1e-12,
        }
    return {"horizons": forecasts, "valid": all(r["passes"] for r in forecasts.values())}


def tail_buckets(mesh):
    """Fixed GT-only structure proxies, measured before looking at predictions.

    Thin rods have elongated surface neighbourhoods at a 5%-diagonal radius.
    Hollow objects have a substantial closed void in parallel cross sections.
    High genus requires at least two handles on a closed dominant component.
    These are overlapping geometric strata, not author-supplied class labels.
    """
    from scipy.ndimage import binary_fill_holes
    from scipy.spatial import cKDTree

    gt = bench._canonical(mesh)
    points, _ = bench._samples(gt, 10000, 42)
    points = points / np.linalg.norm(gt.extents)
    regions = cKDTree(points).query_ball_point(points[:1000], 0.05)
    rods = 0
    for group in regions:
        if len(group) >= 12:
            a, b, c = np.linalg.eigvalsh(np.cov(points[group].T))
            rods += int(c >= 0.019**2 and a + b <= 0.015**2 and c >= 4 * b)
    gt.merge_vertices()
    labels, areas = bench._components(gt)
    main = gt.submesh([labels == areas.argmax()], append=True, repair=False)
    main.merge_vertices()
    genus = int(1 - main.euler_number / 2) if main.is_watertight else None
    solid = binary_fill_holes(gt.voxelized(pitch=1 / 96).matrix)
    # At least four consecutive slices with a void >= 2% of the projected box.
    hollow = False
    for axis in range(3):
        slices = np.moveaxis(solid, axis, 0)
        holes = np.array([(binary_fill_holes(s) & ~s).mean() >= 0.02 for s in slices])
        if len(holes) >= 4 and np.convolve(holes, np.ones(4), "valid").max() == 4:
            hollow = True
    flags = (rods >= 5, hollow, genus is not None and genus >= 2)
    return [name for name, flag in zip(TAILS, flags, strict=True) if flag]


def seal_gso(run, candidates, excluded, *, count=64):
    """Seal a new panel by source ID, product, GTIN, lineage and normalized vertices.

    Supply CC BY 4.0 records from Google Scanned Objects, and every previous
    exposure including development, prior studies and other tasks. Each record
    includes asset_id, mesh_path and sha256. Never select on generated scores.
    """
    path = run / "manifests/GSO.jsonl"
    if path.exists() or not 64 <= count <= 128:
        raise ValueError("require a fresh 64–128 scan panel")
    candidates, excluded = list(candidates), list(excluded)
    checked = {}
    records = []
    for r in candidates + excluded:
        if r["dataset_source"] != "gso" or r["license"] != "CC-BY-4.0":
            raise ValueError("expected attributed GSO scans")
        if r["sha256"] not in checked:
            recipe._verify(Path(r["mesh_path"]), r["sha256"])
            gt = bench._canonical(bench._mesh(r["mesh_path"]))
            checked[r["sha256"]] = bench._fingerprint(gt)
        extra = {**(r.get("extra") or {}), "geometry_sha256": checked[r["sha256"]]}
        records.append({**r, "extra": extra})
    groups = bench._groups(records, {})
    blocked = {groups[r["asset_id"]] for r in excluded}
    selected = []
    for row in sorted(
        records[: len(candidates)], key=lambda r: bench._key("collapse17", r["asset_id"])
    ):
        family = groups[row["asset_id"]]
        if family in blocked:
            continue
        blocked.add(family)
        image = run / "images" / (row["sha256"] + ".png")
        image.parent.mkdir(exist_ok=True, parents=True)
        bench._image(bench._mesh(row["mesh_path"], texture=True)).save(image)
        selected.append(
            {
                **row,
                "image": str(image),
                "image_sha256": bench._digest(image),
                "family": bench._key("collapse-family", family),
                "tails": tail_buckets(bench._mesh(row["mesh_path"])),
            }
        )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} unexposed GSO families")
    bench._write(path, selected)
    recipe._save(
        run / "gso_lock.json",
        {
            "sha256": bench._digest(path),
            "count": count,
            "panel_sha256": _panel_digest(selected),
        },
    )
    return selected


def _panel_digest(rows):
    matrix = [[r[k] for k in ("asset_id", "sha256", "image_sha256", "tails")] for r in rows]
    return hashlib.sha256(json.dumps(matrix, sort_keys=True).encode()).hexdigest()


def _encoders(models):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from meshforge.annotate.trimodal import _load_uni3d

    point = _load_uni3d(models / "BAAI/Uni3D", "cuda")
    root = models / "facebook/dinov2-base"
    dino = AutoModel.from_pretrained(root, local_files_only=True).eval().cuda()
    processor = AutoImageProcessor.from_pretrained(root, local_files_only=True, use_fast=False)

    @torch.inference_mode()
    def encode(mesh):
        xyz, _ = bench._samples(mesh, 10000, 0)
        xyz -= xyz.mean(axis=0)
        xyz /= np.linalg.norm(xyz, axis=1).max()
        cloud = np.column_stack((xyz, np.full_like(xyz, 0.4))).astype(np.float32)
        uni = point(torch.from_numpy(cloud).cuda()).float().cpu().numpy()
        views = []
        for degree in (0, 90, 180, 270):
            a = math.radians(degree)
            c, s = math.cos(a), math.sin(a)
            m = bench._canonical(mesh, [[c, -s, 0], [s, c, 0], [0, 0, 1]])
            views.append(bench._image(m, 256, rgb=(210, 210, 210)).convert("RGB"))
        batch = processor(images=views, return_tensors="pt").pixel_values.cuda()
        features = dino(pixel_values=batch).last_hidden_state[:, 0].float().cpu().numpy()
        return {
            "uni3d": _unit(uni)[0].tolist(),
            "dinov2": _unit(_unit(features).mean(axis=0, keepdims=True))[0].tolist(),
        }

    return encode


def _measure(trial, row, rotation, encode=None):
    common = {"family": row["family"], "success": "failure" not in trial}
    if not common["success"]:
        return {"raw": common, "curated": common}
    recipe._verify(Path(trial["path"]), trial["sha256"])
    raw = bench._mesh(trial["path"])
    ref = bench._mesh(row["mesh_path"])
    groups = bench._components(raw)
    curated = bench.postprocess(raw, components=groups)
    seed = int(bench._key("surface", row["asset_id"])[:8], 16)

    def measure(mesh, components):
        _, areas = components
        floating = (areas > 0) & (areas < areas.sum() * 0.01)
        floating[areas.argmax()] = False
        scores = bench.surface_metrics(mesh, ref, rotation=rotation, count=50000, seed=seed)
        features = encode(bench._canonical(mesh, rotation)) if encode is not None else {}
        return {**common, **scores, "has_floaters": bool(floating.any()), **features}

    scores = measure(raw, groups)
    cleaned = scores if curated is raw else measure(curated, bench._components(curated))
    return {"raw": scores, "curated": cleaned}


def evaluate(run, baseline, weights, name, steps=300, *, seed=17, encode=None):
    """One paired inference noise. Failures are terminal attempts and score zero."""
    import torch

    recipe._verify(run / "manifests/GSO.jsonl", recipe._read(run / "gso_lock.json")["sha256"])
    rows = bench._rows(run, "GSO")
    rotation = _rotation(baseline)
    folder = run / "outputs" / f"{name}_{steps}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache()
    pipe = _checked_pipe(run, weights, name, steps, seed)
    for i, row in enumerate(rows):
        key = row["family"]
        output = folder / f"{key}.json"
        if output.exists():
            continue
        recipe._verify(Path(row["mesh_path"]), row["sha256"])
        trial = _export(pipe, folder, bench._condition_path(run, row), row, seed)
        scores = _measure(trial, row, rotation, encode)
        recipe._save(output, {"trial": trial, **scores})
        # Trimesh visual caches can hold cycles of million-face meshes.
        gc.collect()
        print("held out", name, steps, i, trial.get("failure", "ok"), flush=True)


def _rows_for(run, name, steps, seed):
    refs = bench._rows(run, "GSO")
    folder = run / "outputs" / f"{name}_{steps}_{seed}"
    rows = [recipe._read(folder / (r["family"] + ".json")) for r in refs]
    for ref, row in zip(refs, rows, strict=True):
        if (
            row["trial"]["asset_id"] != ref["asset_id"]
            or row["trial"]["seed"] != seed
            or row["trial"]["noise"] != 0
        ):
            raise ValueError("unpaired prediction")
        for mode in ("raw", "curated"):
            if row[mode]["family"] != ref["family"] or row[mode]["success"] != (
                "failure" not in row["trial"]
            ):
                raise ValueError("inconsistent export or family")
    return rows


def _forecast_cells(run, steps, seed):
    cells = []
    for n in steps:
        for ratio in RATIOS:
            records = [r["raw"] for r in _rows_for(run, f"mix{ratio}", n, seed)]
            cells.append(
                {
                    "steps": n,
                    "seed": seed,
                    "ratio": ratio,
                    "f2": float(_quality(records)[:, 0].mean()),
                    "failures": sum(not r["success"] for r in records),
                }
            )
    return cells


def _seal_short(run, seed):
    cells = _forecast_cells(run, (100, 300), seed)
    short = {
        "panel_sha256": recipe._read(run / "gso_lock.json")["panel_sha256"],
        "cells": cells,
        "rankings": {
            str(n): [
                r["ratio"]
                for r in sorted(
                    (r for r in cells if r["steps"] == n), key=lambda r: (-r["f2"], r["ratio"])
                )
            ]
            for n in (100, 300)
        },
        "min_median_spearman": 0.7,
        "max_regret_pp": 0.5,
    }
    path = run / "forecast_lock.json"
    if path.exists():
        if recipe._read(path) != short:
            raise ValueError("sealed forecast changed")
    else:
        if any((run / "outputs").glob("*_1000_*")):
            raise ValueError("long scores visible before forecast seal")
        recipe._save(path, short)
    print("forecast lock", bench._digest(path), flush=True)
    return short


def _historical(run, source, arm, name, seed):
    """Link already measured adapters for a separate, unmatched sensitivity check."""
    for stage in ("ss", "shape"):
        src = bench._adapter_file(source, arm, seed, stage)
        info = recipe._read(src.with_suffix(".json"))
        if info["steps"] != 1000 or info["accumulation"] != 16:
            raise ValueError("unexpected historical training protocol")
        recipe._verify(src, info["sha256"])
        link = _adapter(run, name, 1000, seed, stage)
        if not link.exists():
            link.symlink_to(src.resolve())
        recipe._verify(link, info["sha256"])
        recipe._save(link.with_suffix(".json"), info)


def evaluate_panel(run, baseline, weights, models, *, dino, seed=17, historical_mix=None):
    """Score locked GSO. Freeze short rankings before decoding any long checkpoint."""
    import torch

    recipe._verify(run / "manifests/GSO.jsonl", recipe._read(run / "gso_lock.json")["sha256"])
    rows = bench._rows(run, "GSO")
    for r in rows:
        recipe._verify(Path(r["image"]), r["image_sha256"])
    bench.condition(run, dino, rows)
    gc.collect()
    torch.cuda.empty_cache()
    encode = _encoders(models)
    features = run / "references.jsonl"
    if not features.exists():
        refs = [
            {
                "family": r["family"],
                "tails": r["tails"],
                **encode(bench._canonical(bench._mesh(r["mesh_path"]))),
            }
            for r in rows
        ]
        bench._write(features, refs)
    for name in dict.fromkeys(checkpoint(p, g) for p in PATHS for g in range(4)):
        evaluate(run, baseline, weights, name, seed=seed, encode=encode)
        gc.collect()
    del encode
    for steps in (100, 300):
        for ratio in RATIOS:
            if steps == 300 and ratio in (0, 30, 100):
                continue
            evaluate(run, baseline, weights, f"mix{ratio}", steps, seed=seed)
            gc.collect()
    _seal_short(run, seed)
    for ratio in RATIOS:
        evaluate(run, baseline, weights, f"mix{ratio}", 1000, seed=seed)
        gc.collect()
    if historical_mix is not None:
        for source, arm, name in (
            (baseline, "G", "legacy0"),
            (historical_mix, recipe.ARM, "legacy10"),
        ):
            _historical(run, source, arm, name, seed)
            evaluate(run, baseline, weights, name, 1000, seed=seed)
            gc.collect()


def summarize_panel(run, baseline, *, seed=17):
    """Reduce private per-scan outputs to an aggregate suitable for public auditing."""
    lock = recipe._read(run / "gso_lock.json")
    recipe._verify(run / "manifests/GSO.jsonl", lock["sha256"])
    short = _seal_short(run, seed)
    cells = short["cells"] + _forecast_cells(run, (1000,), seed)
    panel = {
        name: _rows_for(run, name, 300, seed)
        for name in dict.fromkeys(checkpoint(p, g) for p in PATHS for g in range(4))
    }
    refs = bench._jsonl(run / "references.jsonl")
    common = {r["family"] for r in refs}
    for rows in panel.values():
        common.intersection_update(r["raw"]["family"] for r in rows if r["raw"]["success"])
    families = [r["family"] for r in bench._rows(baseline, "G")]
    metrics = {}
    contrasts = {}
    for mode in ("raw", "curated"):
        observations = {name: [row[mode] for row in rows] for name, rows in panel.items()}
        metrics[mode] = {
            name: compute_collapse_metrics(
                data,
                refs,
                [families[i] for i, _ in schedule(name, seed=seed)],
                matched_families=common,
            )
            for name, data in observations.items()
        }
        contrasts[mode] = {
            a + "_minus_" + b: paired_intervals(observations[a], observations[b], references=refs)
            for a, b in (("recursive3", "mix30"), ("full3", "mix0"), ("history3", "recursive3"))
        }
    feedback_counts = {}
    for log in sorted((run / "feedback").glob("*/attempts.jsonl")):
        records = bench._jsonl(log)
        feedback_counts[log.parent.name] = {
            "attempts": len(records),
            "failures": sum("failure" in r for r in records),
            "successful_targets": len({r["index"] for r in records if "failure" not in r}),
            "tiled_ops": sum(r["tiled_ops"] for r in records),
        }
    historical = {}
    for name in ("legacy0", "legacy10"):
        if (run / "outputs" / f"{name}_1000_{seed}").is_dir():
            attempts = [r["raw"] for r in _rows_for(run, name, 1000, seed)]
            historical[name] = {
                "f2": float(_quality(attempts)[:, 0].mean()),
                "failures": sum(not r["success"] for r in attempts),
            }
    return {
        "seed": seed,
        "count": lock["count"],
        "panel_sha256": lock["panel_sha256"],
        "matched_count": len(common),
        "training": _training_ledger(run, seed),
        "health": summarize_health(run),
        "feedback": feedback_counts,
        "trajectories": {p: [checkpoint(p, i) for i in range(4)] for p in PATHS},
        "generation_metrics": metrics,
        "paired_intervals": contrasts,
        "forecast": {
            **forecast_recipes(cells),
            "cells": cells,
            "short_ranks": short["rankings"],
            "lock_sha256": bench._digest(run / "forecast_lock.json"),
        },
        "historical_sensitivity": historical,
    }


def _training_ledger(run, seed):
    ledger = {}
    names = {checkpoint(p, g) for p in PATHS for g in range(4)} | {f"mix{r}" for r in RATIOS}
    for name in sorted(names):
        marks = (100, 300, 1000) if name.startswith("mix") else (300,)
        ledger[name] = {}
        for n in marks:
            ids, sources = zip(*schedule(name, steps=n, seed=seed), strict=True)
            info = {}
            for stage in ("shape", "ss"):
                path = _adapter(run, name, n, seed, stage)
                record = recipe._read(path.with_suffix(".json"))
                recipe._verify(path, record["sha256"])
                if (
                    record["seed"] != seed
                    or record["steps"] != n
                    or record["name"] != name
                    or record["stage"] != stage
                    or record["draws"] != Counter(sources)
                    or record["families"] != len(set(ids))
                ):
                    raise ValueError("incompatible training ledger")
                info[stage] = record
            tokens = info["shape"]["tokens"]
            ledger[name][str(n)] = {
                "draws": info["shape"]["draws"],
                "families": info["shape"]["families"],
                "effective_ancestors": info["shape"]["effective_ancestors"],
                "shape_tokens": tokens,
                "synthetic_token_fraction": 1 - tokens.get("real", 0) / sum(tokens.values()),
                "adapter_sha256": {k: r["sha256"] for k, r in info.items()},
            }
    return ledger


def summarize_health(run):
    """Summarize every health sample, including failed/restarted worker invocations."""
    data = bench._jsonl(run / "health.jsonl")
    if not data:
        raise ValueError("no hardware observations")
    mem = np.asarray([r["vram_bytes"] for r in data])
    util = np.asarray([r["utilization"] for r in data])
    active = (mem > 0) | (util > 0)
    timepoints = np.array([r["seconds"] for r in data])
    if not np.all(np.isfinite(timepoints)) or np.any(np.diff(timepoints) < 0):
        raise ValueError("invalid cumulative charges")
    return {
        "samples": len(data),
        "charged_seconds": float(timepoints[-1]),
        "charged_gpu_hours": float(timepoints[-1] / 3600),
        "max_sample_interval_seconds": float(np.diff(timepoints).max(initial=0)),
        "peak_active_gpus": int(active.sum(axis=1).max()),
        "distinct_active_gpus": int(active.any(axis=0).sum()),
        "peak_vram_mib": (mem.max(axis=0) // 2**20).tolist(),
        "peak_gpu_utilization_pct": util.max(axis=0).tolist(),
        "peak_gpu_temperature_c": np.max([r["temp_c"] for r in data], axis=0).tolist(),
        "peak_process_rss_gib": max(r["peak_rss_gib"] for r in data),
        "max_load_ratio": max(r["load_ratio"] for r in data),
        "logical_cpu_count": data[0]["cpu_count"],
        "min_free_tmp_workspace_gib": np.min([r["free_gib"] for r in data], axis=0).tolist(),
        "guard_tripped": (run / "trip.json").is_file(),
    }
