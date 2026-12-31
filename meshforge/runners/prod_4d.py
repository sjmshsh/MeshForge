"""Rank-local 4D production on a shared volume, one persistent Blender per GPU.

Run `meshforge sequence-render run.yaml --node-rank R` on each node, then
`meshforge sequence-render run.yaml --merge` once. Paths are relative to
the YAML file. Node names only establish the order of ranks.

    nodes: [first, second]
    gpu_ids: [0, 1]
    pairs: inputs/pairs.jsonl
    sequences: inputs/sequences
    hdri_manifest: lights/manifest.jsonl
    hdri_id: sky
    output: results
    render: {samples: 8, denoise: true}
    control_ids: []

Use a selected pairs file to restrict the run. Each pair must have both vehicle
tracks throughout its parent clip. The ingest command also stores the complete
pre-screen separately. The scratch directory defaults to the system temp area.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from meshforge.recipe import atomic_output
from meshforge.sequence.cdd_adapter import (
    fetch_cdd_public_subset,
    ingest_cdd_clip,
    mine_occlusion_pairs,
)
from meshforge.sequence.contracts import InterventionPair, SequenceRecord
from meshforge.sequence.paired_eval import (
    FCOSDetector,
    evaluate_pairs,
    read_jsonl,
    run_comparator,
    split_by_parent,
)
from meshforge.sequence.render_4d import VARIANTS, SequenceRenderer
from meshforge.sequence.replay import checked_light, detector_inputs, procedural_replay
from meshforge.sequence.sanitizer_v11 import public_record_allowed
from meshforge.sequence.visibility_qc import audit_pair


def _save(path, data):
    with atomic_output(path) as stream:
        json.dump(data, stream, allow_nan=False)


def _complete(seq, pair):
    times = {c.timestamp_ns for c in seq.cameras}
    return all(
        {
            s.timestamp_ns
            for s in seq.tracks
            if s.track_id == actor
            and s.validity
            and s.category in {"automobile", "heavy_truck", "trailer", "truck", "car", "van", "bus"}
        }
        == times
        for actor in (pair.occluder_track_id, pair.target_track_id)
    )


def ingest(source, output, *, download=False, limit=None):
    """Verify manifest and source hashes, mine and retain full-window vehicle pairs."""
    if limit is not None and limit < 1:
        raise ValueError("Positive clip limit required")
    if download:
        fetch_cdd_public_subset(source, num_clips=limit or 128)
    keys = json.loads((Path(source) / "manifest.json").read_text())["clip_keys"][:limit]
    out = Path(output)

    def sequences():
        for key in keys:
            sequence = ingest_cdd_clip(source, key)
            with atomic_output(out / "sequences" / f"{key}.json") as file:
                file.write(sequence.to_jsonl())
            yield sequence

    funnel = {}
    candidates = mine_occlusion_pairs(sequences(), funnel=funnel)
    kept = []
    current = None
    with atomic_output(out / "mined_pairs.jsonl") as file:
        for pair in candidates:
            file.write(pair.to_jsonl())
            if current is None or current.sequence_id != pair.sequence_id:
                current = _sequence(out / "sequences", pair)
            if _complete(current, pair):
                kept.append(pair)
    with atomic_output(out / "pairs.jsonl") as file:
        for pair in kept:
            file.write(pair.to_jsonl())
    _save(out / "funnel.json", funnel)
    return {"clips": len(keys), "candidates": len(candidates), "complete": len(kept)}


def _sequence(folder, pair):
    if Path(pair.sequence_id).name != pair.sequence_id:
        raise ValueError("Invalid sequence key")
    return SequenceRecord.from_jsonl((folder / f"{pair.sequence_id}.json").read_text())


def assign(pairs, slots, controls):
    """Balance complete pairs deterministically, counting controls as two pairs."""
    keys = {p.pair_id for p in pairs}
    if any(k in {"", ".", ".."} or Path(k).name != k for k in keys):
        raise ValueError("Invalid pair key")
    if not pairs or slots < 1 or len(keys) != len(pairs) or not set(controls) <= keys:
        raise ValueError("Invalid pairs, slots or control IDs")
    work = [[] for _ in range(slots)]
    costs = [0] * slots
    for pair in sorted(pairs, key=lambda p: p.pair_id not in controls):
        index = costs.index(min(costs))
        work[index].append(pair)
        costs[index] += 2 if pair.pair_id in controls else 1
    return work


def _publish(path, output, spec, controls):
    """QC locally, then atomically publish the complete directory including failures."""
    manifest = json.loads((path / "manifest.json").read_text())
    manifest.update(spec["lineage"])
    if not public_record_allowed(manifest):
        raise ValueError("Release denied by render metadata")
    _save(path / "manifest.json", manifest)
    _save(path / "replay.json", {k: v for k, v in spec.items() if k != "sequence"})
    try:
        qc = audit_pair(path, require_controls=controls)
    except ValueError as exc:
        qc = {"pair_id": path.name, "passed": False, "error": str(exc)}
    _save(path / "qc.json", qc)
    if qc["passed"]:
        _save(path / "tracks.json", detector_inputs(path, qc, spec))
    with tempfile.TemporaryDirectory(dir=output, prefix=".stage-") as stage:
        dest = Path(stage) / path.name
        shutil.copytree(path, dest, copy_function=shutil.copyfile)
        dest.rename(output / path.name)
    shutil.rmtree(path)
    return {
        "pair_id": path.name,
        "passed": qc["passed"],
        "views": len(manifest["views"]),
        "seconds": manifest["seconds"],
        "controls": controls,
    }


def render(config, *, node_rank=0, merge=False):
    """Read a YAML run spec. Each rank owns a disjoint list of pairs."""
    config = Path(config).resolve()
    cfg = yaml.safe_load(config.read_text())
    nodes, devices = cfg["nodes"], cfg["gpu_ids"]
    if (
        not nodes
        or not devices
        or len(set(nodes)) != len(nodes)
        or len(set(map(str, devices))) != len(devices)
        or not 0 <= node_rank < len(nodes)
    ):
        raise ValueError("Invalid node rank or duplicate devices")
    output = config.parent / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    pairs = [InterventionPair.from_dict(p) for p in read_jsonl(config.parent / cfg["pairs"])]
    controls = set(cfg.get("control_ids", []))
    tasks = assign(pairs, len(nodes) * len(devices), controls)
    if merge:
        rows = []
        inputs = {p.pair_id: p for p in pairs}
        for i in range(len(nodes)):
            report = json.loads((output / f"rank-{i}.json").read_text())
            owned = {p.pair_id for slot in tasks[i :: len(nodes)] for p in slot}
            if (
                report["rank"] != i
                or {r["pair_id"] for r in report["pairs"]} != owned
                or len(report["pairs"]) != len(owned)
            ):
                raise ValueError("Missing, duplicate or misplaced pairs")
            for row in report["pairs"]:
                key = row["pair_id"]
                directory = output / key
                replay = json.loads((directory / "replay.json").read_text())
                qc = json.loads((directory / "qc.json").read_text())
                source = inputs[key]
                pair = replay["intervention"]
                if not (
                    public_record_allowed(replay["lineage"])
                    and key == pair["pair_id"] == qc["pair_id"]
                    and pair["frozen_digest"] == source.frozen_digest
                    and pair["parent_group"] == source.parent_group
                    and pair["height_delta_m"] == source.height_delta_m
                    and row["controls"] == (key in controls)
                    and row["passed"] == qc["passed"]
                    and (not row["passed"] or (directory / "tracks.json").is_file())
                ):
                    raise ValueError("Inconsistent rank output or provenance")
            rows.extend(report["pairs"])
        data = {
            "pairs": rows,
            "views": sum(r["views"] for r in rows),
            "passed": sum(r["passed"] for r in rows),
        }
        _save(output / "index.json", data)
        return data

    hdri, light = checked_light(config.parent / cfg["hdri_manifest"], cfg["hdri_id"])
    options = dict(cfg.get("render", {}))
    if "blender_path" in options:
        options["blender_path"] = str(config.parent / options["blender_path"])
    scratch = config.parent / cfg["scratch"] if cfg.get("scratch") else None
    start = time.time()

    def run(slot):
        gpu, work = slot
        pending = None
        rows = []
        with (
            tempfile.TemporaryDirectory(dir=scratch) as temp,
            SequenceRenderer(
                temp,
                hdri_path=hdri,
                gpu_ids=[gpu],
                num_gpus=1,
                unoccluded_reference=True,
                **options,
            ) as renderer,
            ThreadPoolExecutor(1) as publisher,
        ):
            for pair in work:
                seq = _sequence(config.parent / cfg["sequences"], pair)
                if not _complete(seq, pair):
                    raise ValueError("Incomplete or nonvehicle actor in selected pair")
                spec = procedural_replay(seq, pair, light)
                controlled = pair.pair_id in controls
                path = renderer.render_pair(
                    spec["sequence"],
                    spec["intervention"],
                    variants=VARIANTS if controlled else ("A", "B"),
                )
                if pending is not None:
                    rows.append(pending.result())
                pending = publisher.submit(_publish, path, output, spec, controlled)
            if pending is not None:
                rows.append(pending.result())
        return rows

    with ThreadPoolExecutor(len(devices)) as pool:
        results = list(pool.map(run, zip(devices, tasks[node_rank :: len(nodes)], strict=True)))
    data = {
        "rank": node_rank,
        "start": start,
        "finish": time.time(),
        "pairs": [r for job in results for r in job],
    }
    _save(output / f"rank-{node_rank}.json", data)
    return data


def load_evaluation(root):
    """Read only passing pairs from the reconciled index; check rights again."""
    root = Path(root).resolve()
    for row in json.loads((root / "index.json").read_text())["pairs"]:
        if not row["passed"]:
            continue
        key = row["pair_id"]
        directory = (root / key).resolve()
        if directory.parent != root or directory.name != key:
            raise ValueError("Invalid pair directory")
        manifest = json.loads((directory / "manifest.json").read_text())
        qc = json.loads((directory / "qc.json").read_text())
        replay = json.loads((directory / "replay.json").read_text())
        if not (
            public_record_allowed(manifest)
            and public_record_allowed(replay["lineage"])
            and qc["passed"]
            and key == qc["pair_id"] == manifest["pair_id"] == replay["intervention"]["pair_id"]
        ):
            raise ValueError("Attempt to evaluate rejected data")
        for pair in json.loads((directory / "tracks.json").read_text()):
            if (
                pair["source_pair_id"] != key
                or pair["parent_clip_id"] != replay["intervention"]["parent_group"]
            ):
                raise ValueError("Mismatched evaluation parent")
            for side in ("A", "B"):
                for i, frame in enumerate(pair[side]["frames"]):
                    rgb = (directory / frame["rgb_path"]).resolve()
                    expected = directory / side / f"{i:06d}" / pair["camera"] / "rgb.png"
                    if rgb != expected or not rgb.is_relative_to(directory):
                        raise ValueError("Mismatched RGB stream")
                    frame["rgb_path"] = str(rgb)
            yield pair


def evaluate(
    source,
    checkpoint,
    output,
    *,
    training=None,
    frame_budget=None,
    device="cuda",
    resolution=512,
    batch_size=8,
    epochs=1,
    lr=1e-4,
    replicates=1000,
):
    """Evaluate all RGB tracks, or run the three-seed study using pre-split rows."""
    pairs = list(load_evaluation(source)) if Path(source).is_dir() else read_jsonl(source)
    if training is None:
        detector = FCOSDetector(checkpoint, device, resolution)
        result = evaluate_pairs(pairs, detector, batch_size=batch_size, replicates=replicates)
    else:
        if not frame_budget:
            raise ValueError("Training requires a frame budget")
        rows = split_by_parent(read_jsonl(training))
        if Path(source).is_dir():
            held_out = {r["parent_clip_id"] for r in rows if r["split"] == "test"}
            pairs = [p for p in pairs if p["parent_clip_id"] in held_out]
        result = run_comparator(
            rows,
            pairs,
            checkpoint,
            frame_budget=frame_budget,
            device=device,
            resolution=resolution,
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            replicates=replicates,
        )
    _save(Path(output), result)
    return {"pairs": len(pairs), "output": str(output)}
