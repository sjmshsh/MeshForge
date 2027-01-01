"""Fixed-budget synthetic geometry experiment on the frozen v1.2 split.

The mix changes only the training draw. All real and evaluation inputs are
read directly from the verified geometry study. Use a new run directory.
See the individual commands in main(). GPU dependencies are loaded lazily.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from meshforge.eval import gen3d_lora_bench as bench

ARM = "G_plus_10pct_synth"
SEEDS = (17, 42, 73)
NOISES = (0, 1)
RANK = {"ss": 8, "shape": 16}
REAL, SYNTH = 180, 40
STEPS, ACCUMULATION = 1000, 16
DRAWS = STEPS * ACCUMULATION
SYNTH_DRAWS = DRAWS // 10
GIB = 2**30
PRIMARY = "item_predictions_2560.jsonl"
TILED = "item_predictions_tiled_sensitivity.jsonl"
# Published study checksums. Do not accept an altered reference under the same protocol.
LOCK = {
    PRIMARY: "9853be1a4e657834391effa5681cf015d0aee7e7efeb37e628cb4f5bb03d935f",
    TILED: "89d8390c5ea7b9a0b3fb7e03a25f0817f361985cf83524f44332547d564dca21",
    "protocol.json": "6ea738e39fa102d62e61faff5e6b1b6196230029bbb7c86d18e25b6fef521d91",
    "manifests/G.jsonl": "24f9e81e040105ab1c2fe3240991cafb6657523239f2abbde70c05c4f4a93b3b",
    "manifests/GSO.jsonl": "0af61e35ca7382fc4a53fb59732ff7e497a4ffc867c27304cf630c507b52a7ca",
}


def _read(path):
    return json.loads(path.read_text())


def _save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _verify(path, expected):
    if bench._digest(path) != expected:
        raise ValueError(f"source checksum changed: {Path(path).name}")


def _digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def schedule(seed, stage):
    """Exact quota with two independent random streams in addition to the G stream.

    Consume all 89 real permutations, including the unused tail, *before*
    drawing times and dropout, just as train_stage does. Retain 80 complete
    real permutations in their original order and interleave 40 synthetic
    permutations. Noise seeds continue to depend on the absolute draw index.
    """
    if seed not in SEEDS or stage not in RANK:
        raise ValueError("unknown seed or stage")
    rng = np.random.default_rng(seed)
    cycles = (DRAWS + REAL - 1) // REAL
    real = np.concatenate([rng.permutation(REAL) for _ in range(cycles)])
    if stage == "ss":
        times = 1 / (1 + np.exp(-rng.normal(1.0, 1.0, len(real))))
    else:
        times = rng.random(len(real))
    drop = rng.random(len(real)) < 0.1
    slots = np.random.default_rng([seed, 1])
    assets = np.random.default_rng([seed, 2])
    mask = np.zeros(DRAWS, dtype=bool)
    mask[slots.choice(DRAWS, SYNTH_DRAWS, replace=False)] = True
    indices = np.empty(DRAWS, dtype=np.int64)
    indices[~mask] = real[: DRAWS - SYNTH_DRAWS]
    indices[mask] = REAL + np.concatenate(
        [assets.permutation(SYNTH) for _ in range(SYNTH_DRAWS // SYNTH)]
    )
    expected = [80] * REAL + [40] * SYNTH
    if np.bincount(indices, minlength=REAL + SYNTH).tolist() != expected:
        raise RuntimeError("draw budget or asset coverage changed")
    return indices, times[:DRAWS], drop[:DRAWS]


def eligible(row):
    """Require both purification and global acceptance of a clean bootstrap."""
    if row.get("source") != "gen3d_bootstrap" or row.get("dataset_source") != row["source"]:
        return False
    extra = row["extra"]
    audit = row["audit"]
    return (
        Path(extra["shape_model"]).name == "Hunyuan3D-2mini"
        and extra["decision"] == "accepted"
        and extra["stages"]["after"]["accepted"] is True
        and row["score"]["accepted"] is True
        and not row["score"]["reject_reasons"]
        and row["alignment"]["is_duplicate"] is False
        and not row["alignment"]["duplicate_of"]
        and audit["loadable"] is True
        and audit["recommended_tier"] == "pass_clean"
        and not audit["defects"]
        and audit["is_watertight"] is True
        and audit["component_count"] == 1
        and audit["non_manifold_edge_ratio"] == audit["degenerate_face_ratio"] == 0
        and audit["self_intersection_ratio"] == 0
        and row["sha256"] == extra["effective_sha256"]
        and row["mesh_path"] == extra["effective_mesh_path"]
    )


def _candidate(row):
    uid, extra = row["asset_id"], row["extra"]
    render = extra["stages"]["before"]["render"]
    image, camera = render["rgb_paths"][0], render["cameras_json_path"]
    _verify(row["mesh_path"], row["sha256"])
    mesh = bench._mesh(row["mesh_path"])
    if len(mesh.faces) != row["audit"]["face_count"]:
        raise ValueError("stale geometry audit")
    with Image.open(image) as rgba:
        alpha = np.asarray(rgba.getchannel("A"))
        if alpha.min() == 255 or (alpha > 25).sum() < 256:
            raise ValueError("unusable conditioning view")
    if _read(Path(camera))["views"][0]["view"] != 0:
        raise ValueError("unexpected camera")
    geometry = bench._fingerprint(bench._canonical(mesh, bench._GLTF_TO_Z))
    return {
        "asset_id": uid,
        "arm": ARM,
        "dataset_source": row["source"],
        "mesh_path": row["mesh_path"],
        "sha256": row["sha256"],
        "image": image,
        "image_sha256": bench._digest(image),
        "camera": camera,
        "camera_sha256": bench._digest(camera),
        "view": 0,
        "raw_sha256": bench._digest(extra["raw_mesh"]),
        "reference_sha256": bench._digest(extra["reference"]),
        "extra": {"geometry_sha256": geometry},
    }


def select_synthetic(candidates, references, lineages, *, context=(), count=SYNTH):
    """Exclude held families transitively and sample without looking at outcomes."""
    rows, references = list(candidates), list(references)
    if not references or count <= 0:
        raise ValueError("reference inventory and positive sample count required")
    if len({r["asset_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate candidate ID")
    groups = bench._groups([*references, *context, *rows], lineages)
    families = {groups[r["asset_id"]] for r in references}

    def digests(row):
        values = {row.get(k) for k in ("sha256", "image_sha256", "raw_sha256", "reference_sha256")}
        values.add((row.get("extra") or {}).get("geometry_sha256"))
        return {value.lower() for value in values if value}

    blocked = set().union(*(digests(r) for r in references))
    selected = []
    for row in sorted(rows, key=lambda r: bench._key(42, r["asset_id"])):
        family = groups[row["asset_id"]]
        if family in families or blocked.intersection(digests(row)):
            continue
        families.add(family)
        blocked.update(digests(row))
        selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError("insufficient distinct, unexposed bootstrap families")


def prepare(run, baseline, production):
    for name, digest in LOCK.items():
        _verify(baseline / name, digest)
    with (baseline / PRIMARY).open() as stream:
        source = json.loads(next(stream))["provenance"]
    for name, key in (("alignment", "alignment_sha256"), ("captions", "caption_input_sha256")):
        _verify(baseline / f"{name}.json", source[key])
    refs = bench._rows(baseline, "GSO")
    real = bench._rows(baseline, "G")
    diagnostic = bench._jsonl(baseline / "diagnostic.jsonl")
    if [r["asset_id"] for r in real] != [r["asset_id"] for r in diagnostic]:
        raise ValueError("training diagnostic order changed")
    accepted = production / "accepted_records_v1.jsonl"
    context = bench._jsonl(accepted)
    lineage_path = production / "eval_v1" / "joint_lineages.json"
    lineages = _read(lineage_path)
    train = {x["asset_id"] for x in bench._jsonl(production / "eval_v1/split/train.jsonl")}
    prompts = {
        x["asset_id"]: x["extra"] for x in bench._jsonl(production / "bootstrap_input.jsonl")
    }
    pool = []
    for row in context:
        uid = row["asset_id"]
        if uid not in train or uid not in lineages or not eligible(row):
            continue
        if any(prompts[uid][k] != row["extra"][k] for k in ("seed", "prompt")):
            raise ValueError("bootstrap prompt lineage changed")
        pool.append(_candidate(row))
    for ref in refs:
        _verify(ref["mesh_path"], ref["sha256"])
        fingerprint = bench._fingerprint(bench._canonical(bench._mesh(ref["mesh_path"])))
        if fingerprint != ref["extra"]["geometry_sha256"]:
            raise ValueError("stale reference fingerprint")
    synth = select_synthetic(pool, refs + real, lineages, context=context)
    folder = run / "manifests"
    bench._write(folder / "synth.jsonl", synth)
    bench._write(folder / f"{ARM}.jsonl", real + synth)
    for sub in ("latents", "condition", "grids"):
        (run / sub).mkdir(exist_ok=True)
    for item in [*real, *refs]:
        paths = [bench._condition_path(run, item)]
        if item["dataset_source"] != "gso":
            paths.append(bench._latent(run, item))
        for path in paths:
            original = baseline / path.relative_to(run)
            if not path.exists():
                path.symlink_to(original.resolve(strict=True))
            if not path.samefile(original):
                raise ValueError("real or scan cache substitution")
    lock = {
        "arm": ARM,
        "real": len(real),
        "scans": len(refs),
        "eligible": len(pool),
        "selected": len(synth),
        "accepted_sha256": bench._digest(accepted),
        "lineage_sha256": bench._digest(lineage_path),
        "synth_sha256": bench._digest(folder / "synth.jsonl"),
        "mixed_sha256": bench._digest(folder / f"{ARM}.jsonl"),
        "reference_sha256": LOCK[PRIMARY],
        "draws_per_stage": DRAWS,
        "synthetic_draws": SYNTH_DRAWS,
        "order_sha256": {str(s): _digest_array(schedule(s, "ss")[0]) for s in SEEDS},
    }
    _save(run / "recipe.json", lock)
    print(lock, flush=True)


def _limit_gpu():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("isolate one GPU per process")
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.9, 46 * GIB / capacity))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def encode(run, weights, dino):
    import torch

    _limit_gpu()
    synth = bench._rows(run, "synth")
    for index, row in enumerate(synth):
        bench._voxelize((row, run / "grids" / (row["sha256"] + ".npz")))
        print("voxelized", index + 1, flush=True)
    bench.encode(run, weights, arms=("synth",))
    torch.cuda.empty_cache()
    bench.condition(run, dino, synth)
    torch.cuda.empty_cache()
    print("peak reserved GiB", torch.cuda.max_memory_reserved() / GIB, flush=True)


def train_stage(run, weights, baseline, seed, stage):
    """Fit only attention residuals, using the frozen trainer's single-item loss."""
    import torch
    import torch.utils.checkpoint
    from safetensors.torch import save_file

    _limit_gpu()
    recipe = _read(run / "recipe.json")
    _verify(run / "manifests" / f"{ARM}.jsonl", recipe["mixed_sha256"])
    _verify(baseline / "manifests/G.jsonl", LOCK["manifests/G.jsonl"])
    rows = bench._rows(run, ARM)
    if rows[:REAL] != bench._rows(baseline, "G") or len(rows) != REAL + SYNTH:
        raise ValueError("incompatible training split")
    for row in rows[:REAL]:
        for path in (bench._latent, bench._condition_path):
            if not path(run, row).samefile(path(baseline, row)):
                raise ValueError("mismatched real cache")
    order, flow_times, drop = schedule(seed, stage)
    if _digest_array(order) != recipe["order_sha256"][str(seed)]:
        raise ValueError("draw order mismatch")
    target = bench._adapter_file(run, ARM, seed, stage)
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError("refusing to replace adapter")
    torch.manual_seed(seed)
    shape = stage == "shape"
    model = bench._model(
        weights, bench._SHAPE_FLOW if shape else bench._SS_FLOW, use_checkpoint=True
    )
    model.train()
    params = bench._attach(model, RANK[stage])
    optimizer = torch.optim.AdamW(
        params.values(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    items = bench._training_items(run, rows, weights, stage)
    times = torch.tensor(flow_times, dtype=torch.float32, device="cuda")
    noise_rng = torch.Generator(device="cuda")

    def gradients(start, indices):
        total = torch.zeros((), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        tokens = []
        for index, pos in enumerate(indices, start):
            item = items[pos]
            tokens.append(len(item[1]) if shape else 4096)
            noise_rng.manual_seed(seed * 1_000_000 + index)
            loss = bench._flow_loss(
                model, item, stage, times[index : index + 1], drop[index], noise_rng
            )
            (loss / ACCUMULATION).backward()
            total += loss.detach() / ACCUMULATION
        grad = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        return total, grad, tokens

    # Check the original arm before any update. This extra gradient is discarded.
    # Explicit noise generators and the restored RNG isolate it from the fit.
    with torch.random.fork_rng(devices=[0]):
        total, norm, tokens = gradients(0, order[order < REAL][:ACCUMULATION])
        control = {"loss": total.item(), "grad_norm": norm.item(), "tokens": sum(tokens)}
    expected = bench._jsonl(bench._adapter_file(baseline, "G", seed, stage).with_suffix(".jsonl"))[
        0
    ]
    print("G check", control, {k: expected[k] for k in control}, flush=True)
    # Repeated bf16 backward passes on the same inputs can give different
    # gradient norms. Require exact forward loss and token count. Record
    # the norm separately and reject nonfinite or grossly different values.
    if (
        control["loss"] != expected["loss"]
        or control["tokens"] != expected["tokens"]
        or not np.isclose(control["grad_norm"], expected["grad_norm"], rtol=0.02, atol=0)
    ):
        raise ValueError("first G batch check failed")
    control["reference_grad_norm"] = expected["grad_norm"]
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    history = []
    with target.with_suffix(".jsonl").open("x") as log:
        for step in range(STEPS):
            start = step * ACCUMULATION
            indices = order[start : start + ACCUMULATION]
            begin = time.perf_counter()
            total, grad, tokens = gradients(start, indices)
            optimizer.step()
            torch.cuda.synchronize()
            record = {
                "step": step + 1,
                "seconds": time.perf_counter() - begin,
                "loss": total.item(),
                "grad_norm": grad.item(),
                "tokens": sum(tokens),
                "max_tokens": max(tokens),
                "synthetic_draws": int(np.count_nonzero(indices >= REAL)),
                "peak_gib": torch.cuda.max_memory_allocated() / GIB,
                "reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            }
            if record["reserved_gib"] >= 44 or not np.isfinite(record["loss"]):
                raise RuntimeError("training safety limit reached")
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            history.append(record)
            if step % 10 == 0 or step + 1 == STEPS:
                print(record, flush=True)
    if sum(r["synthetic_draws"] for r in history) != SYNTH_DRAWS:
        raise RuntimeError("unexpected dose")
    originals = {k: v.detach().cpu() for k, v in params.items()}
    save_file(originals, str(target))
    with torch.no_grad():
        for param in params.values():
            param.zero_()
        bench._restore(params, target)
        if any(not torch.equal(v.cpu(), originals[k]) for k, v in params.items()):
            raise RuntimeError("adapter reload failed")
    summary = {
        "arm": ARM,
        "seed": seed,
        "stage": stage,
        "rank": RANK[stage],
        "lr": 1e-4,
        "steps": STEPS,
        "accumulation": ACCUMULATION,
        "parameters": sum(p.numel() for p in params.values()),
        "order_sha256": _digest_array(order),
        "times_sha256": _digest_array(flow_times),
        "dropout_sha256": _digest_array(drop),
        "g_control": control,
        "synthetic_draws": SYNTH_DRAWS,
        "total_tokens": sum(r["tokens"] for r in history),
        "seconds_per_step": float(np.mean([r["seconds"] for r in history])),
        "first_50_loss": float(np.mean([r["loss"] for r in history[:50]])),
        "last_50_loss": float(np.mean([r["loss"] for r in history[-50:]])),
        "peak_gib": history[-1]["peak_gib"],
        "reserved_gib": history[-1]["reserved_gib"],
        "reload_max_abs": 0.0,
        "sha256": bench._digest(target),
        "history_sha256": bench._digest(target.with_suffix(".jsonl")),
    }
    _save(target.with_suffix(".json"), summary)
    return summary


def tile_rows(n, neighbours, channels, outputs, element_bytes, live, *, recovery=False):
    """Bound the im2col + indexed gather before either workspace is allocated.

    The native kernel materializes a dense column and may also gather every
    neighbour. Reserve space for the boolean mask, long indices, destination
    and the live model. Leave slack below the separate allocator limit.
    """
    if min(n, neighbours, channels, outputs, element_bytes) <= 0 or live < 0:
        raise ValueError("invalid convolution shape")
    room = 30 * GIB - live - n * outputs * element_bytes
    per_row = neighbours * (2 * channels * element_bytes + 32)
    if room < per_row or n > 30_000_000:
        raise MemoryError("sparse output exceeds safe workspace")
    if not recovery and n * per_row <= room:
        return n
    size = min(n, 262_144, room // per_row, (3 * GIB) // per_row)
    if size < 1:
        raise MemoryError("one convolution row exceeds tile budget")
    return size


@contextmanager
def _workspace(*, recovery=False):
    """Temporarily tile explicit GEMM in one isolated inference process."""
    import torch
    from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction

    original = SubMConv3dFunction._sparse_submanifold_conv_forward
    stats = {"tiled_ops": 0, "max_rows": 0}

    def bounded(feats, cache, weight, bias=None):
        n, channels = feats.shape
        neighbours = cache["neighbor_map"].view(n, -1)
        size = tile_rows(
            n,
            neighbours.shape[1],
            channels,
            len(weight),
            feats.element_size(),
            torch.cuda.memory_allocated(),
            recovery=recovery,
        )
        stats["max_rows"] = max(stats["max_rows"], n)
        if size == n:
            return original(feats, cache, weight, bias)
        stats["tiled_ops"] += 1
        matrix = weight.reshape(len(weight), -1).T
        output = feats.new_empty((n, len(weight)))
        for start in range(0, n, size):
            indices = neighbours[start : start + size]
            ids = indices.reshape(-1)
            valid = ids != 0xFFFFFFFF
            col = feats.new_zeros((len(ids), channels))
            col[valid] = feats[ids.long()[valid]]
            x = col.view(len(indices), -1)
            output[start : start + len(indices)] = (
                torch.mm(x, matrix) if bias is None else torch.addmm(bias, x, matrix)
            )
            del col, x, ids, valid
        return output

    SubMConv3dFunction._sparse_submanifold_conv_forward = staticmethod(bounded)
    try:
        yield stats
    finally:
        SubMConv3dFunction._sparse_submanifold_conv_forward = staticmethod(original)


def _attempt(pipe, cond, row, noise, seed, folder, *, recovery, verify):
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    entry = {"asset_id": row["asset_id"], "arm": ARM, "seed": seed, "noise": noise}
    path = folder / f"{row['sha256']}-{noise}.ply"
    with _workspace(recovery=recovery) as stats:
        try:
            mesh, tokens = bench._generate(pipe, cond, noise)
            mesh.export(path)
            bench._mesh(path)
            entry.update(
                path=str(path), sha256=bench._digest(path), tokens=tokens, faces=len(mesh.faces)
            )
        except (MemoryError, OSError, RuntimeError, ValueError, IndexError, OverflowError) as exc:
            entry.update(failure=type(exc).__name__, detail=str(exc)[:300])
    torch.cuda.synchronize()
    entry.update(stats, seconds=time.perf_counter() - start)
    if verify and "path" in entry:
        for params, source in verify:
            for param in params.values():
                param.zero_()
            bench._restore(params, source)
        torch.cuda.empty_cache()
        with _workspace(recovery=recovery):
            repeat, _ = bench._generate(pipe, cond, noise)
        entry["replay_identical"] = bool(
            np.array_equal(mesh.vertices, repeat.vertices)
            and np.array_equal(mesh.faces, repeat.faces)
        )
    entry.update(
        peak_gib=torch.cuda.max_memory_allocated() / GIB,
        reserved_gib=torch.cuda.max_memory_reserved() / GIB,
    )
    return entry


def _folder(run, seed):
    return run / "outputs" / "GSO" / f"{ARM}-{seed}"


def generate(run, weights, baseline, seed):
    """Resume a verified primary prefix. Preserve every failure before recovery."""
    import torch

    _limit_gpu()
    for stage in RANK:
        target = bench._adapter_file(run, ARM, seed, stage)
        _verify(target, _read(target.with_suffix(".json"))["sha256"])
    _verify(baseline / "manifests/GSO.jsonl", LOCK["manifests/GSO.jsonl"])
    rows = bench._rows(baseline, "GSO")
    folder = _folder(run, seed)
    recovery = folder / "recovery"
    recovery.mkdir(exist_ok=True, parents=True)
    log = folder / "exports.jsonl"
    prefix = bench._export_prefix(log, rows, ARM, seed, NOISES)
    done = {(r["asset_id"], r["noise"]): r for r in prefix}
    retry = recovery / "exports.jsonl"
    recovered = bench._jsonl(retry) if retry.exists() else []
    seen = {(r["asset_id"], r["noise"]) for r in recovered}
    for item in recovered:
        if "failure" not in done[item["asset_id"], item["noise"]]:
            raise ValueError("cannot replace a primary success")
        if "failure" not in item:
            _verify(item["path"], item["sha256"])
    pipe, adapters = bench._pilot_model(weights, run, ARM, seed)
    verified = any("replay_identical" in r for r in prefix)
    with torch.no_grad(), log.open("a") as primary, retry.open("a") as tiled:
        for row in rows:
            cond = torch.from_numpy(np.load(bench._condition_path(run, row))).cuda()
            for noise in NOISES:
                key = row["asset_id"], noise
                if key not in done:
                    entry = _attempt(
                        pipe,
                        cond,
                        row,
                        noise,
                        seed,
                        folder,
                        recovery=False,
                        verify=adapters if not verified else None,
                    )
                    print(json.dumps(entry, allow_nan=False), file=primary, flush=True)
                    done[key] = entry
                    verified |= "replay_identical" in entry
                    print(len(done), entry.get("failure", "ok"), entry["peak_gib"], flush=True)
                if "failure" in done[key] and key not in seen:
                    entry = _attempt(
                        pipe, cond, row, noise, seed, recovery, recovery=True, verify=None
                    )
                    print(json.dumps(entry, allow_nan=False), file=tiled, flush=True)
                    seen.add(key)
                torch.cuda.empty_cache()
                if torch.cuda.memory_reserved() >= 35 * GIB:
                    raise RuntimeError("excessive residual reservation")
    bench._validated_exports({r["asset_id"] for r in rows}, list(done.values()), ARM, seed, NOISES)


def auxiliary(run, baseline, models, seed):
    import torch

    from meshforge.annotate.trimodal import TriModalOp

    _limit_gpu()
    folder = _folder(run, seed)
    with (baseline / PRIMARY).open() as stream:
        _verify(
            baseline / "captions.json",
            json.loads(next(stream))["provenance"]["caption_input_sha256"],
        )
    captions = _read(baseline / "captions.json")
    refs = {r["asset_id"]: r for r in bench._rows(baseline, "GSO")}
    encoder = TriModalOp(
        uni3d_model_path=models / "BAAI/Uni3D",
        eva_model_path=models / "timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k",
    )
    for source in (folder, folder / "recovery"):
        results = []
        for e in bench._jsonl(source / "exports.jsonl"):
            if "failure" in e:
                continue
            uid = e["asset_id"]
            if not captions.get(uid):
                raise ValueError("missing publisher description")
            with Image.open(refs[uid]["image"]) as rgba:
                image = Image.new("RGB", rgba.size)
                image.paste(rgba, mask=rgba.getchannel("A"))
            scores = bench.auxiliary_alignment(
                bench._mesh(e["path"]), image, uni3d=encoder, caption=captions[uid], seed=0
            )
            results.append({"asset_id": uid, "noise": e["noise"], "auxiliary": scores})
            if len(results) % 20 == 0:
                print("auxiliary", len(results), flush=True)
        bench._write(source / "auxiliary.jsonl", results)
    print("peak reserved GiB", torch.cuda.max_memory_reserved() / GIB, flush=True)


def score(run, baseline, *, workers=8, stream=False):
    """Score the frozen surface/region/topology protocol as exports arrive.

    Admit at most one dense surface at a time. A readback error after export
    validation stops the analysis instead of silently changing the denominator.
    """
    import multiprocessing as mp
    from collections import deque

    if not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 scoring processes")
    _verify(baseline / "manifests/GSO.jsonl", LOCK["manifests/GSO.jsonl"])
    refs = {r["asset_id"]: r for r in bench._rows(baseline, "GSO")}
    rotation = _read(baseline / "alignment.json")["rotation"]
    folders = [_folder(run, seed) for seed in SEEDS]
    sources = [path for root in folders for path in (root, root / "recovery")]
    logs = {p: [] for p in sources}
    scored = {p: [] for p in sources}
    queue, active = deque(), []
    last = time.monotonic()
    target = len(refs) * len(SEEDS) * len(NOISES)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=16) as pool:
        complete = False
        while not complete or active or queue:
            if not complete:
                for p in sources:
                    log = p / "exports.jsonl"
                    if not log.exists():
                        continue
                    lines = log.read_text().splitlines(keepends=True)
                    for line in lines[len(logs[p]) :]:
                        if not line.endswith("\n"):
                            break
                        entry = json.loads(line)
                        logs[p].append(entry)
                        queue.append((p, entry))
                        last = time.monotonic()
                count = sum(len(logs[p]) for p in folders)
                missing = sum("failure" in r for p in folders for r in logs[p])
                retries = sum(len(logs[p / "recovery"]) for p in folders)
                complete = count == target and missing == retries
                if not complete and (not stream or time.monotonic() - last > 1200):
                    raise ValueError("incomplete export logs")
            for job in active.copy():
                p, entry, dense, task = job
                if task.ready():
                    row = task.get()
                    if row["success"] != ("failure" not in entry):
                        raise ValueError("post-export integrity failure")
                    scored[p].append(row)
                    active.remove(job)
                    if len(scored[p]) % 16 == 0:
                        print(p.name, "scored", len(scored[p]), flush=True)
            for _ in range(len(queue)):
                if len(active) >= workers or os.getloadavg()[0] >= 31:
                    break
                p, entry = queue.popleft()
                dense = entry.get("faces", 0) > 8_000_000
                if dense and any(job[2] for job in active):
                    queue.append((p, entry))
                    continue
                args = refs[entry["asset_id"]], entry, rotation, 50_000, True
                active.append((p, entry, dense, pool.apply_async(bench._evaluate, (args,))))
            if active or queue or not complete:
                time.sleep(0.5)
    for seed, p in zip(SEEDS, folders, strict=True):
        bench._validated_exports(refs, logs[p], ARM, seed, NOISES)
        bench._validated_exports(refs, scored[p], ARM, seed, NOISES)
    for p, rows in scored.items():
        bench._write(p / "scores.jsonl", sorted(rows, key=lambda r: (r["asset_id"], r["noise"])))


def _predictions(run, refs, seed, *, tiled):
    """Join one trial per scan and noise. Only replace failed primary exports."""
    from meshforge.eval.gen3d_replay import GeometryPrediction, _index

    ids = sorted(refs)
    expected = {(uid, noise) for uid in ids for noise in NOISES}
    folder = _folder(run, seed)

    def joined(path, keys):
        options = {"arm": ARM, "seed": seed, "expected": keys}
        exports = _index(bench._jsonl(path / "exports.jsonl"), **options)
        scores = _index(bench._jsonl(path / "scores.jsonl"), **options)
        valid = {k for k in keys if "failure" not in exports[k]}
        aux = _index(bench._jsonl(path / "auxiliary.jsonl"), **{**options, "expected": valid})
        for key in keys:
            item, result = exports[key], scores[key]
            if (
                result["success"] != (key in valid)
                or item.get("failure") != result.get("failure")
                or result["f2"] != (result["native"]["f2"] if key in valid else 0.0)
            ):
                raise ValueError("export and score mismatch")
            if key in valid:
                if set(aux[key]["auxiliary"]) != {"uni3d_i", "uni3d_t"}:
                    raise ValueError("missing Uni3D scores")
                if item["faces"] != result["native"]["faces"]:
                    raise ValueError("native mesh changed")
        return {k: (exports[k], scores[k], aux.get(k, {}).get("auxiliary", {})) for k in keys}

    records = joined(folder, expected)
    if tiled:
        failed = {k for k, (entry, _, _) in records.items() if "failure" in entry}
        records.update(joined(folder / "recovery", failed))
    for scan, uid in enumerate(ids, 1):
        for noise in NOISES:
            export, scores, aux = records[(uid, noise)]
            yield GeometryPrediction(
                scan=scan,
                arm="G",
                seed=seed,
                noise=noise,
                failure=export.get("failure"),
                mesh_sha256=export.get("sha256"),
                native=scores.get("native"),
                post=scores.get("post"),
                auxiliary=aux,
                seconds=export["seconds"],
                peak_gib=export["peak_gib"],
                reserved_gib=export["reserved_gib"],
                replay_identical=export.get("replay_identical"),
            )


# replay.py has four fixed generator slots. Use two additional item streams
# alongside the locked originals, labeling slots explicitly in each header.
# The original S measurements stay in the original stream. All three required
# contrasts are thus computed directly by the unmodified geometry evaluator.
SLOTS = {"Base": "Base", "R": "R", "S": "G", "G": ARM}
STREAMS = {
    "primary": (PRIMARY, "synth_primary.jsonl"),
    "tiled_sensitivity": (TILED, "synth_tiled.jsonl"),
}


def _stage_ledger(run):
    ledger = []
    for seed in SEEDS:
        for stage, rank in RANK.items():
            target = bench._adapter_file(run, ARM, seed, stage)
            meta = _read(target.with_suffix(".json"))
            _verify(target, meta["sha256"])
            _verify(target.with_suffix(".jsonl"), meta["history_sha256"])
            steps = bench._jsonl(target.with_suffix(".jsonl"))
            order, times, drop = schedule(seed, stage)
            counts = (order >= REAL).reshape(STEPS, ACCUMULATION).sum(axis=1)
            if (
                (meta["arm"], meta["seed"], meta["stage"], meta["rank"]) != (ARM, seed, stage, rank)
                or meta["steps"] != STEPS
                or meta["accumulation"] != ACCUMULATION
                or meta["reload_max_abs"] != 0
                or meta["lr"] != 1e-4
                or meta["order_sha256"] != _digest_array(order)
                or meta["times_sha256"] != _digest_array(times)
                or meta["dropout_sha256"] != _digest_array(drop)
                or [r["step"] for r in steps] != list(range(1, STEPS + 1))
                or [r["synthetic_draws"] for r in steps] != counts.tolist()
            ):
                raise ValueError("incomplete or incompatible fit")
            ledger.append(meta)
    if len({r["sha256"] for r in ledger}) != len(ledger):
        raise ValueError("duplicate checkpoint")
    return ledger


def seal(run, baseline, *, telemetry=None):
    from meshforge.eval import replay
    from meshforge.eval.gen3d_replay import GeometryManifest

    _verify(baseline / "manifests/GSO.jsonl", LOCK["manifests/GSO.jsonl"])
    refs = {r["asset_id"] for r in bench._rows(baseline, "GSO")}
    ledger = _stage_ledger(run)
    exports = [r for seed in SEEDS for r in bench._jsonl(_folder(run, seed) / "exports.jsonl")]
    for study, (ref, output) in STREAMS.items():
        _verify(baseline / ref, LOCK[ref])
        manifest, rows = replay.read_items(baseline / ref)
        data = manifest.model_dump(exclude={"provenance", "run_id", "expected_counts"})
        metadata = {
            "slots": SLOTS,
            "reference_sha256": LOCK[ref],
            "protocol_sha256": LOCK["protocol.json"],
            "recipe": _read(run / "recipe.json"),
            "training": ledger,
            "telemetry": telemetry or {},
            "primary_tiled": sum(e["tiled_ops"] > 0 for e in exports),
            "attempts": len(exports),
        }
        header = GeometryManifest(run_id=f"trellis2-synth-{study}", provenance=metadata, **data)
        comparison = [r for r in rows if r.arm in ("Base", "R")]
        comparison.extend(r.model_copy(update={"arm": "S"}) for r in rows if r.arm == "G")
        for seed in SEEDS:
            comparison.extend(_predictions(run, refs, seed, tiled=ref == TILED))
        replay.write_items(run / output, header, comparison)


def adoption(contrast):
    """Apply both prespecified decision bars to unrounded paired estimates."""
    delta = contrast["f2"]["delta_pp"]
    positive = contrast["f2"]["ci95_pp"][0] > 0
    safe = contrast["failure_rate"]["delta_pp"] <= 1.0
    return {
        "positive_lower_bound": positive,
        "failure_increase_at_most_1pp": safe,
        "passes_1pp": positive and safe and delta >= 1.0,
        "passes_0.5pp": positive and safe and delta >= 0.5,
    }


def absolute_intervals(rows, *, replicates=1000, seed=42):
    """Absolute F@2% on identical resampled scans, separately by model and arm."""
    by_seed = {}
    for row in sorted(rows, key=lambda r: (r.scan, r.noise)):
        by_seed.setdefault(str(row.seed), []).append(row.native.f2 if row.native else 0.0)
    values = np.asarray(list(by_seed.values())).reshape(len(by_seed), -1, len(NOISES)).mean(axis=2)
    n = values.shape[1]
    indices = np.random.default_rng(seed).integers(n, size=(replicates, n))

    def estimate(v):
        return {
            "mean_pct": float(100 * v.mean()),
            "ci95_pct": (100 * np.quantile(v[indices].mean(axis=1), [0.025, 0.975])).tolist(),
        }

    return {
        **estimate(values.mean(axis=0)),
        "by_seed": {}
        if "None" in by_seed
        else {k: estimate(v) for k, v in zip(by_seed, values, strict=True)},
    }


def _check_slots(header, reference, original, projected, digest):
    if (
        header.provenance.get("slots") != SLOTS
        or header.provenance.get("reference_sha256") != digest
        or header.camera_config != reference.camera_config
        or header.seeds != list(SEEDS)
        or header.noises != list(NOISES)
        or header.scans != reference.scans
        or header.replicates != 1000
        or header.bootstrap_seed != 42
        or header.samples_per_surface != 50_000
    ):
        raise ValueError("wrong reference or protocol")
    lookup = {(r.arm, r.scan, r.seed, r.noise): r for r in original}
    for row in projected:
        if row.arm == "G":
            if row.native is not None and set(row.auxiliary) != {"uni3d_i", "uni3d_t"}:
                raise ValueError("incomplete auxiliary coverage")
            continue
        source = SLOTS[row.arm]
        if row.model_copy(update={"arm": source}) != lookup[source, row.scan, row.seed, row.noise]:
            raise ValueError("reference prediction changed")


def _guarded_contrast(original, mixed, checks):
    """Additional F@2% sensitivity on the prespecified high-memory G repeats."""
    base = {(r.scan, r.seed, r.noise): r for r in original if r.arm == "G"}
    repeats = {}
    for item in checks:
        key = item["scan"], item["seed"], item["noise"]
        if key in repeats or key not in base:
            raise ValueError("duplicate or unknown guard control")
        row = base[key]
        if (
            not row.native
            or item["reference_sha256"] != row.mesh_sha256
            or item["reference_f2"] != row.native.f2
        ):
            raise ValueError("guard control reference changed")
        repeats[key] = item["f2"]
    right = [dict(r.observation(), f2=repeats.get(key, r.native.f2)) for key, r in base.items()]
    return bench.paired_bootstrap([r.observation() for r in mixed], right, seed=42, draws=1000)


def replay_recipe(run, baseline):
    """Rebuild the five-arm report entirely from sealed, offline replay streams."""
    from meshforge.eval import replay

    result = {}
    prior = {}
    for study, (ref, stream) in STREAMS.items():
        _verify(baseline / ref, LOCK[ref])
        reference, original = replay.read_items(baseline / ref)
        header, projected = replay.read_items(run / stream)
        _check_slots(header, reference, original, projected, LOCK[ref])
        frozen = replay.recompute_summary_from_items(original, reference)
        comparison = replay.recompute_summary_from_items(projected, header)
        mixed = [r for r in projected if r.arm == "G"]
        if study == "primary":
            prior = {(r.scan, r.seed, r.noise): r for r in mixed if r.failure is None}
            frozen_protocol = reference.provenance["protocol"]
            result["protocol"] = {
                "generator": "TRELLIS.2-4B",
                "weights_revision": frozen_protocol["weights_revision"],
                "source_revision": frozen_protocol["source_revision"],
                "real_manifest_sha256": LOCK["manifests/G.jsonl"],
                "test_manifest_sha256": LOCK["manifests/GSO.jsonl"],
                "train": {
                    **frozen_protocol["train"],
                    "arms": [ARM],
                    "targets": REAL + SYNTH,
                    "real_draws": DRAWS - SYNTH_DRAWS,
                    "synthetic_draws": SYNTH_DRAWS,
                },
                "inference": {
                    **frozen_protocol["inference"],
                    "models": len(SEEDS),
                    "expected": len(SEEDS) * len(NOISES) * header.scans,
                },
                "bootstrap": frozen_protocol["bootstrap"],
                "primary": frozen_protocol["primary"],
                "contrast": f"{ARM}-G",
                "thresholds_pp": [1.0, 0.5],
                "positive_lower_ci_required": True,
                "max_failure_increase_pp": 1.0,
            }
            result["experiment"] = header.provenance
        else:
            for row in mixed:
                key = row.scan, row.seed, row.noise
                if key in prior and prior[key] != row:
                    raise ValueError("recovery changed a primary success")
            for name in ("recipe", "training", "telemetry"):
                if header.provenance[name] != result["experiment"][name]:
                    raise ValueError("sensitivity belongs to a different fit")
            if checks := header.provenance["telemetry"].get("decoder_controls"):
                result["guarded_g_sensitivity"] = _guarded_contrast(original, mixed, checks)
        arms = {**frozen["arms"], ARM: comparison["arms"]["G"]}
        models = dict(frozen["models"])
        for seed in SEEDS:
            models[f"{ARM}-{seed}"] = comparison["models"][f"G-{seed}"]
        absolute = {
            name: absolute_intervals(
                mixed if name == ARM else [r for r in original if r.arm == name]
            )
            for name in arms
        }
        contrasts = {
            f"{ARM}-{SLOTS[key]}": comparison["comparisons"][f"G-{key}"]
            for key in ("S", "R", "Base")
        }
        result[study] = {
            "arms": arms,
            "models": models,
            "f2_intervals": absolute,
            "comparisons": contrasts,
            "reference_sha256": LOCK[ref],
            "items_sha256": bench._digest(run / stream),
            "attempts": len(original) + len(mixed),
            "mixed_failures": sum(r.failure is not None for r in mixed),
        }
    result["adoption"] = adoption(result["primary"]["comparisons"][f"{ARM}-G"])
    return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "encode", "train", "generate", "score", "auxiliary", "seal", "replay"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--run", required=True, type=Path)
        if name != "encode":
            cmd.add_argument("--baseline", required=True, type=Path)
        if name in ("train", "generate", "auxiliary"):
            cmd.add_argument("--seed", required=True, type=int, choices=SEEDS)
        if name in ("encode", "train", "generate"):
            cmd.add_argument("--weights", required=True, type=Path)
        if name == "prepare":
            cmd.add_argument("--production", required=True, type=Path)
        elif name == "encode":
            cmd.add_argument("--dino", required=True, type=Path)
        elif name == "train":
            cmd.add_argument("--stage", required=True, choices=RANK)
        elif name == "score":
            cmd.add_argument("--workers", type=int, default=8)
            cmd.add_argument("--stream", action="store_true")
        elif name == "auxiliary":
            cmd.add_argument("--models", required=True, type=Path)
        elif name == "seal":
            cmd.add_argument("--telemetry", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    args["run"] = args["run"].resolve()
    if args.get("telemetry"):
        args["telemetry"] = _read(args["telemetry"])
    functions = {
        "prepare": prepare,
        "encode": encode,
        "train": train_stage,
        "generate": generate,
        "score": score,
        "auxiliary": auxiliary,
        "seal": seal,
        "replay": replay_recipe,
    }
    result = functions[command](**args)
    if result is not None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
