#!/usr/bin/env python3
"""Run staged MeshForge production jobs on SSH nodes with shared storage.

Use `run --config configs/prod.local.json` from the checkout. The JSON file
specifies `remote_workspace` (a checkout visible to every node), `manifest`,
`output_dir`, `blender`, optional `remote_python`, and optional `ssh_options`.
The `render_nodes` and `model_nodes` lists contain objects with `host` and
`gpus` fields and optional `python` and `env` overrides. Model GPUs run one
process each. Blender starts `workers_per_gpu` processes per render GPU.

`render`, `vlm`, `alignment`, `score`, `gap_analysis`, `salvage` and
`synthesis` hold the corresponding operator settings. Point model paths to
local checkpoints. Configure `agent_endpoints` with the model GPUs' OpenAI
base URLs and set `agent_bind` and `agent_key` for managed servers. Set
`external_agents` to use existing endpoints. Set `synthesis_targets` to a
mapping of target categories to supported materials. Use `--start b` or
`--start c` to resume from completed upstream shards in the same output directory.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import hmac
import io
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshforge.cluster import split_shards
from meshforge.contracts import AssetRecord, AssetSource, SalvageTier
from meshforge.ops.align_dedup import AlignDedupOp, mark_duplicates
from meshforge.ops.annotate import VLMAnnotateOp
from meshforge.ops.gap_synth import GapDrivenSynthOp, _identity, load_gaps, sample_gaps
from meshforge.ops.l2_salvage import L2AgentSalvageOp, diagnose
from meshforge.ops.render_pool import BlenderRenderFusedOp, _gpu_slots
from meshforge.ops.score import DistributionGapAnalyzer, QualityScoreOp
from meshforge.recipe import atomic_output, read_manifest, write_manifest


def write_json(path, value):
    with atomic_output(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def timed_records(directory, records, run, *, parallelism=1):
    """Commit each completed asset so an interrupted shard can continue."""
    paths = directory / "assets"
    paths.mkdir(parents=True, exist_ok=True)

    def process(record):
        key = hashlib.sha256(record.asset_id.encode()).hexdigest()
        path = paths / f"{key}.json"
        if path.exists():
            return AssetRecord.model_validate_json(path.read_text())
        started = time.perf_counter()
        result = run(record)
        result.extra.setdefault("prod_timings", {})[directory.parent.name] = (
            time.perf_counter() - started
        )
        with atomic_output(path) as stream:
            stream.write(result.model_dump_json())
        return result

    with ThreadPoolExecutor(max_workers=parallelism) as executor:
        return list(executor.map(process, records))


def annotate_assets(config, directory, records, gpu_ids):
    if len(gpu_ids) != 1:
        raise ValueError("Annotation shards require exactly one GPU each")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
    vlm = VLMAnnotateOp(**(config["vlm"] | {"backend": "transformers", "device": "cuda"}))
    align = AlignDedupOp(**(config["alignment"] | {
        "device": "cuda", "embedding_dir": str(directory / "embeddings"),
    }))

    # Separate annotation checkpoints let an alignment retry reuse inference output.
    def annotator(record):
        if not record.render:
            return record
        try:
            vlm.process(record)
        except ValueError as error:
            record.extra["annotation_error"] = str(error)
            print(f"{record.asset_id}: {error}", file=sys.stderr, flush=True)
        return record

    def aligner(record):
        return align.process(record) if record.annotation and record.render else record

    eligible = [record for record in records if record.render]
    if eligible:
        started = time.perf_counter()
        _ = vlm._local_backend, align._clip, align._dino
        print(f"GPU {gpu_ids[0]} loaded Qwen, SigLIP, and DINOv2 in "
              f"{time.perf_counter() - started:.1f}s", flush=True)
    # Keep model batches intact, falling back to singles for malformed responses.
    batch_size = vlm.batch_size
    completed = []
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        folder = directory / "annotated"
        pending = []
        for record in batch:
            key = hashlib.sha256(record.asset_id.encode()).hexdigest()
            if record.render and not (folder / "assets" / f"{key}.json").exists():
                pending.append(record)
        if len(pending) > 1:
            try:
                vlm.process_batch(pending)
            except ValueError:
                pass  # The per-asset path retries and records a specific failure.
        annotated = timed_records(
            folder, batch, lambda record: record if record.annotation else annotator(record),
        )
        completed.extend(timed_records(directory, annotated, aligner))
        if offset % (batch_size * 10) == 0:
            print(f"GPU {gpu_ids[0]} scored features for {len(completed)}/{len(records)}",
                  flush=True)
    return completed


def render_assets(config, directory, records, gpu_ids):
    workers = config.get("workers_per_gpu", 2)
    settings = config.get("render", {}) | {
        "output_dir": str(directory), "blender_path": config["blender"],
        "num_gpus": len(gpu_ids), "workers_per_gpu": workers, "gpu_ids": gpu_ids,
    }
    with BlenderRenderFusedOp(**settings) as blender:
        def render(record):
            try:
                return blender.process(record)
            except RuntimeError as error:
                record.extra["stage_a_error"] = str(error)
                print(f"{record.asset_id}: {error}", file=sys.stderr, flush=True)
                return record

        return timed_records(directory, records, render, parallelism=len(gpu_ids) * workers)


def is_salvaged(record):
    return record.source == AssetSource.REAL_SALVAGED


def prepare_c(config):
    root = Path(config["output_dir"])
    records = read_manifest(root / "annotated_records.jsonl")
    candidates = []
    for record in records:
        if record.render is None:
            continue
        queued = record.audit and record.audit.recommended_tier == SalvageTier.L2_AGENT_QUEUE
        defects = diagnose(record)
        flagged = defects & {"wrong_orientation", "clutter_floor"}
        if flagged or queued:
            # Prefer actionable, isolated defects and limit the cost of opening very large scenes.
            rank = (
                not bool(defects), len(defects) != 1,
                "wrong_orientation" in defects,
                bool(record.audit and record.audit.component_count > 500),
                record.asset_id,
            )
            candidates.append((rank, record))
    candidates.sort(key=lambda row: row[0])
    write_manifest(root / "l2_inputs.jsonl", [
        row[1] for row in candidates[:config.get("salvage_limit", 60)]
    ])

    synth = config["synthesis"]
    measures = load_gaps(root / "gap_report.json")
    targets = config.get("synthesis_targets", {})
    if targets:
        measures = [gap for gap in measures if gap.material in targets.get(gap.category, [])]
    jobs = []
    for gap, variant in sample_gaps(measures, synth.get("max_synth_assets", 150)):
        asset_id, _ = _identity(gap, variant, synth.get("seed", 0))
        jobs.append(AssetRecord(
            asset_id=asset_id, mesh_path="", source=AssetSource.GAP_SYNTH,
            extra={"gap_target": asdict(gap), "gap_variant": variant},
        ))
    write_manifest(root / "synth_inputs.jsonl", jobs)
    print(f"Selected {min(len(candidates), config.get('salvage_limit', 60))} gray-zone "
          f"assets and {len(jobs)} synthesis jobs", flush=True)


def repair_or_synthesize(config, directory, records, gpu_ids, phase):
    options = config["salvage" if phase == "l2" else "synthesis"]
    slots = _gpu_slots({
        "gpu_ids": gpu_ids, "num_gpus": len(gpu_ids), "backend": options.get("backend", "OPTIX"),
        "workers_per_gpu": config.get("c_workers_per_gpu", 1),
    })
    endpoints = config.get("agent_endpoints", [])
    if phase == "l2":
        if not endpoints:
            raise ValueError("L2 requires at least one OpenAI-compatible endpoint")
        hosts = [urlsplit(url).hostname for url in endpoints]
        for key in ("NO_PROXY", "no_proxy"):
            os.environ[key] = ",".join(filter(None, [os.environ.get(key), *hosts]))
    queue = Queue()
    for slot in slots:
        queue.put(slot)

    def process(record):
        slot = queue.get()
        try:
            settings = options | {
                "blender_bin": config["blender"], "output_dir": str(directory / "jobs"),
                "gpu_pci_bus_id": slot,
            }
            if phase == "synth":
                return GapDrivenSynthOp(**settings).process(record)
            endpoint = int(hashlib.sha256(record.asset_id.encode()).hexdigest(), 16)
            settings.update(endpoint=endpoints[endpoint % len(endpoints)],
                            model=config["vlm"]["model"], api_key=config.get("agent_key"))
            result = L2AgentSalvageOp(**settings).process(record)
            result.extra["l2_agent_attempted"] = any(
                attempt["backend"] == "agent"
                for attempt in result.extra.get("l2_salvage", {}).get("attempts", [])
            )
            if is_salvaged(result):
                result.annotation = None
                result.alignment = None
                result.score = None
            return result
        finally:
            queue.put(slot)

    return timed_records(directory, records, process, parallelism=len(slots))


def serve_agent(config, shard, gpu_id):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    service = VLMAnnotateOp(**(config["vlm"] | {"backend": "transformers", "device": "cuda"}))
    _ = service._local_backend
    url = urlsplit(config["agent_endpoints"][shard])
    lock = threading.Lock()
    key = config["agent_key"]

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body):
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send(200, {"data": [{"id": service.model_name}]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {key}"):
                self.send_error(401)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 10_000_000:
                    raise ValueError("Request body size is outside service limits")
                request = json.loads(self.rfile.read(size))
                if request["model"] != service.model_name:
                    raise ValueError("Requested model is unavailable")
                messages = []
                images = []
                for message in request["messages"]:
                    content = message["content"]
                    if isinstance(content, list):
                        converted = []
                        for part in content:
                            if part["type"] == "text":
                                converted.append(part)
                                continue
                            if part["type"] != "image_url":
                                raise ValueError("Unsupported message content")
                            prefix, data = part["image_url"]["url"].split(",", 1)
                            if prefix != "data:image/png;base64":
                                raise ValueError("Expected an inline PNG image")
                            with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as img:
                                image = img.convert("RGB")
                            image.thumbnail((service.image_size, service.image_size))
                            images.append(image)
                            converted.append({"type": "image"})
                        content = converted
                    messages.append({"role": message["role"], "content": content})
                if len(images) != 1:
                    raise ValueError("Provide one diagnostic contact sheet")
                if len(json.dumps(messages)) > 32_768:
                    raise ValueError("Diagnostic text exceeds the service limit")
                with lock:
                    result, usage = service.generate_local_messages(
                        [messages], images, min(int(request.get("max_tokens", 192)), 192),
                    )
                self.send(200, {
                    "choices": [{"message": {"role": "assistant", "content": result[0]}}],
                    "usage": usage[0], "model": service.model_name,
                })
            except (KeyError, OSError, TypeError, ValueError) as error:
                self.send(400, {"error": str(error)})
            except RuntimeError as error:
                print(f"Inference failed: {error}", file=sys.stderr, flush=True)
                self.send_error(500)

    with ThreadingHTTPServer((config.get("agent_bind", "127.0.0.1"), url.port), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"Agent GPU {gpu_id} listening on port {url.port}", flush=True)
        try:
            sys.stdin.read()
        finally:
            server.shutdown()


def artifact(config, phase, shard):
    return Path(config["output_dir"]) / phase / str(shard)


def merge_shards(config, phase, total):
    root = Path(config["output_dir"])
    records = []
    for shard in range(total):
        records.extend(read_manifest(artifact(config, phase, shard) / "records.jsonl"))
    if phase == "a":
        output = "stage_a_records.jsonl"
    elif phase == "b":
        dedup_settings = config["alignment"]
        mark_duplicates(records, dedup_settings.get("dedup_cosine_threshold", 0.96),
                        dedup_settings.get("dedup_block_size", 1024))
        scorer = QualityScoreOp(**config.get("score", {}))
        records = scorer.process_batch(records)
        gap_options = config.get("gap_analysis", {})
        targets = config.get("synthesis_targets", {})
        if targets:
            observed = DistributionGapAnalyzer(**gap_options).analyze(records)
            gap_options = gap_options | {
                "categories": sorted(set(targets) | {
                    row["category"] for row in observed["library_histogram"]
                    if row["category"] != "unknown"
                }),
                "materials": sorted({
                    material for labels in targets.values() for material in labels
                } | {row["material"] for row in observed["library_histogram"]}),
            }
        DistributionGapAnalyzer(**gap_options).write_report(records, root / "gap_report.json")
        output = "annotated_records.jsonl"
    elif phase == "l2":
        output = "l2_records.jsonl"
    elif phase == "synth":
        output = "synth_records.jsonl"
    elif phase == "c_eval":
        output = "c_evaluated_records.jsonl"
    else:
        raise ValueError(f"Unexpected merge phase {phase}")
    write_manifest(root / output, records)


def prepare_evaluation(config):
    root = Path(config["output_dir"])
    salvaged = [record for record in read_manifest(root / "l2_records.jsonl") if is_salvaged(record)]
    synth = [
        record for record in read_manifest(root / "synth_records.jsonl")
        if record.render and record.score and record.score.accepted
    ]
    for record in synth:
        record.annotation = None
        record.score = None
    write_manifest(root / "c_eval_inputs.jsonl", salvaged + synth)


def compose_preview(paths, output, *, max_size=(1100, 350)):
    if not paths:
        return
    tiles = []
    for label, path in paths:
        with Image.open(path) as image:
            image = ImageOps.contain(image.convert("RGB"), max_size)
        tiles.append((label, image))
    width = max(image.width for _, image in tiles)
    preview = Image.new("RGB", (width, sum(image.height + 24 for _, image in tiles)), "#1b2128")
    draw = ImageDraw.Draw(preview)
    y = 0
    for label, image in tiles:
        draw.text((8, y + 6), label, fill="#eef2f6")
        preview.paste(image, ((width - image.width) // 2, y + 24))
        y += image.height + 24
    preview.save(output)


def summarize_production(config, real, annotated, attempts, synth, final):
    root = Path(config["output_dir"])
    stages = {}
    for phase in ("a", "b", "l2", "synth", "c_eval",
                  "refinement/l2", "refinement/synth", "refinement/c_eval"):
        profiles = [json.loads(path.read_text()) for path in (root / phase).glob("*/profile.json")]
        if profiles:
            elapsed = max(item["ended"] for item in profiles) - min(item["started"] for item in profiles)
            count = sum(item["assets"] for item in profiles)
            stages[phase] = {
                "wall_seconds": elapsed, "assets": count,
                "assets_per_hour": count * 3600 / elapsed if elapsed else None,
                "gpus": sum(len(item["gpus"]) for item in profiles),
            }
    audit = [r.repair.pre_audit for r in real if r.repair and r.repair.pre_audit]
    textured = [
        r.repair for r in real if r.repair and r.repair.repaired_mesh_path
        and r.repair.pre_audit and r.repair.pre_audit.has_textures
    ]
    all_textured = [r for r in audit if r.has_textures]
    preserved = sum(r.textures_preserved for r in textured)
    fixed = sum(
        bool(r.repair and r.repair.tier_applied == SalvageTier.L1_FIXED) for r in real
    )
    routed = sum(r.recommended_tier == SalvageTier.L1_FIXED for r in audit)
    routed_fixed = sum(
        bool(r.repair and r.repair.pre_audit
             and r.repair.pre_audit.recommended_tier == SalvageTier.L1_FIXED
             and r.repair.tier_applied == SalvageTier.L1_FIXED) for r in real
    )
    repaired = [r for r in attempts if is_salvaged(r)]
    successfully_annotated = [r for r in annotated if r.annotation]
    annotated_vision_usage = [
        r.extra["vlm_usage"] for r in successfully_annotated if "vlm_usage" in r.extra
    ]
    usage = {
        key: sum(item.get(key, 0) for item in annotated_vision_usage)
        for key in ("image_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
    }
    # The baseline repeats an identical prompt for all RGB views at their rendered size.
    # Qwen2.5-VL rounds to multiples of 28 within its default pixel budget.
    baseline = 0
    for record in successfully_annotated:
        if "vlm_usage" not in record.extra or not record.render:
            continue
        measured = record.extra["vlm_usage"]
        width, height = record.render.resolution
        baseline += record.render.num_views * (
            round(width / 28) * round(height / 28)
            + measured["prompt_tokens"] - measured["image_tokens"]
        )
    render_ok = sum(r.render is not None for r in real)
    if stages.get("a", {}).get("wall_seconds"):
        stages["a"]["rendered_per_hour"] = render_ok * 3600 / stages["a"]["wall_seconds"]
    return {
        "stages": stages,
        "l0": {
            "input": len(real), "audited": len(audit), "renders": render_ok,
            "discarded": sum(
                bool(r.repair and r.repair.tier_applied == SalvageTier.DISCARDED) for r in real
            ),
            "render_errors": sum("stage_a_error" in r.extra for r in real),
            "defects": Counter(defect for pre in audit for defect in pre.defects),
            "tiers": Counter(pre.recommended_tier.value for pre in audit),
        },
        "l1": {
            "repaired": fixed, "l0_routed": routed, "l0_routed_repaired": routed_fixed,
            "repair_rate": routed_fixed / routed if routed else None,
            "textured_inputs": len(all_textured), "textured_exports": len(textured),
            "preserved_textured_exports": preserved,
            "texture_preservation_rate": preserved / len(all_textured) if all_textured else None,
            "preservation_among_textured_exports": preserved / len(textured) if textured else None,
        },
        "vlm": {
            "annotated": len(successfully_annotated),
            "annotation_errors": sum("annotation_error" in r.extra for r in annotated),
            "annotation_asset_seconds": sum(r.annotation.annotate_time_sec for r in successfully_annotated),
            "siglip_asset_seconds": sum(
                r.extra.get("alignment_timings", {}).get("clip_sec", 0) for r in annotated
            ),
            "dinov2_asset_seconds": sum(
                r.extra.get("alignment_timings", {}).get("dinov2_sec", 0) for r in annotated
            ),
            "measured_usage": usage,
            "estimated_per_view_prompt_tokens": baseline,
            "estimated_saved_prompt_tokens": baseline - usage["prompt_tokens"],
            "estimated_prompt_token_savings_rate": (
                1 - usage["prompt_tokens"] / baseline if baseline else None
            ),
        },
        "l2": {
            "selected": len(attempts), "agent_called": sum(
                bool(r.extra.get("l2_agent_attempted")) for r in attempts
            ),
            "salvaged": len(repaired),
            "salvage_rate": len(repaired) / len(attempts) if attempts else None,
            "agent_patch_salvaged": sum(
                r.extra["l2_salvage"]["attempts"][-1]["backend"] == "agent" for r in repaired
            ),
            "model_response_assets": sum(
                bool(r.repair and r.repair.agent_tokens_used) for r in attempts
            ),
            "tokens_used": sum(r.repair.agent_tokens_used for r in attempts if r.repair),
        },
        "synthesis": {
            "attempted": len(synth), "rendered": sum(bool(r.render) for r in synth),
            "geometry_visual_pass": sum(bool(r.score and r.score.accepted) for r in synth),
            "generation_rejections": Counter(
                reason for r in synth if r.score for reason in r.score.reject_reasons
            ),
            "quality_accepted": sum(
                bool(r.score and r.score.accepted) for r in final if r.source == AssetSource.GAP_SYNTH
            ),
        },
        "final": {
            "records": len(final), "sources": Counter(r.source.value for r in final),
            "accepted": sum(bool(r.score and r.score.accepted) for r in final),
        },
    }


def finish_production(config):
    root = Path(config["output_dir"])
    real = read_manifest(root / "stage_a_records.jsonl")
    annotated = read_manifest(root / "annotated_records.jsonl")
    attempts = read_manifest(root / "l2_records.jsonl")
    synth = read_manifest(root / "synth_records.jsonl")
    updated = read_manifest(root / "c_evaluated_records.jsonl")
    survivors = {r.asset_id: r for r in updated if is_salvaged(r)}
    traces = {r.asset_id: r.extra.get("l2_salvage", {}) for r in attempts}
    original = {r.asset_id: r for r in real}
    final = [survivors.get(r.asset_id, r) for r in annotated]
    final.extend(r for r in updated if r.source == AssetSource.GAP_SYNTH)
    for record in final:
        prior = original.get(record.asset_id)
        stage_tiers = {}
        if prior and prior.repair:
            if prior.repair.pre_audit:
                stage_tiers["l0"] = prior.repair.pre_audit.recommended_tier.value
            stage_tiers["l1"] = prior.repair.tier_applied.value
        if record.asset_id in traces:
            stage_tiers["l2"] = (
                SalvageTier.L2_SALVAGED.value if is_salvaged(record)
                else SalvageTier.L2_AGENT_QUEUE.value
            )
            record.extra["l2_salvage"] = traces[record.asset_id]
        stage_tiers["final"] = (
            record.repair.tier_applied.value if record.repair else
            record.audit.recommended_tier.value if record.audit else "unavailable"
        )
        record.extra["stage_tiers"] = stage_tiers
    alignment = config["alignment"]
    mark_duplicates(final, alignment.get("dedup_cosine_threshold", 0.96),
                    alignment.get("dedup_block_size", 1024))
    QualityScoreOp(**config.get("score", {})).process_batch(final)
    write_manifest(root / "final_records.jsonl", final)

    rescued = []
    rescue_records = sorted(
        (r for r in updated if is_salvaged(r)),
        key=lambda r: (r.extra["l2_salvage"]["attempts"][-1]["backend"] != "agent", r.asset_id),
    )
    for record in rescue_records:
        path = record.extra.get("l2_salvage", {}).get("comparison")
        if path:
            label = record.extra.get("title") or record.asset_id
            if record.extra.get("creator"):
                label += f" / {record.extra['creator']} / {record.license or 'license unspecified'}"
            rescued.append((label.encode("ascii", "replace").decode(), path))
    for index, item in enumerate(rescued[:3], start=1):
        compose_preview(
            [item], root / f"objaverse_l2_before_after_{index}.png", max_size=(1100, 1100),
        )
    previews = []
    seen = set()
    for record in updated:
        target = record.extra.get("gap_target")
        path = record.extra.get("gap_synth", {}).get("comparison")
        if target and path and target["category"] not in seen:
            seen.add(target["category"])
            previews.append((f"{target['category']} / {target['material']} / {target['complexity']}", path))
    compose_preview(previews[:6], root / "gap_synth_examples.png")

    metrics = summarize_production(config, real, annotated, attempts, synth, final)
    pilot_l2 = root / "refinement" / "initial_l2_records.jsonl"
    if pilot_l2.is_file():
        pilot_records = read_manifest(pilot_l2)
        metrics["recovery"] = {
            "initial_l2_selected": len(pilot_records),
            "initial_l2_salvaged": sum(is_salvaged(record) for record in pilot_records),
            "synth_retries": metrics["stages"].get("refinement/synth", {}).get("assets", 0),
        }
    write_json(root / "prod_metrics.json", metrics)
    with atomic_output(root / "PROD_REPORT.md") as report:
        report.write("# MeshForge production run\n\n")
        report.write(
            "The real input was the full Objaverse manifest. The final manifest preserves "
            "quality scores and rejection reasons for the downstream ablations.\n\n"
        )
        report.write("| Phase | GPUs | Assets | Wall seconds | Assets/hour |\n")
        report.write("|---|---:|---:|---:|---:|\n")
        for name, stage in metrics["stages"].items():
            report.write(f"| {name} | {stage['gpus']} | {stage['assets']} | "
                         f"{stage['wall_seconds']:.1f} | {stage['assets_per_hour']:.1f} |\n")
        for section in ("l0", "l1", "vlm", "l2", "synthesis", "final", "recovery"):
            if section not in metrics:
                continue
            report.write(f"\n## {section.upper()}\n\n")
            for key, value in metrics[section].items():
                report.write(f"- **{key.replace('_', ' ')}** {json.dumps(value)}\n")
        report.write("\nEstimated VLM savings compare measured contact-sheet input tokens "
                     "with six separately prompted views at the source resolution. "
                     "Completion tokens are listed separately.\n")
        if rescued:
            report.write("\n## Objaverse comparison credits\n\n")
            for record in rescue_records[:3]:
                label = record.extra.get("title") or record.asset_id
                creator = record.extra.get("creator") or "creator unavailable"
                source_url = record.extra.get("source_url")
                link = f" [Source]({source_url})" if source_url else ""
                report.write(f"- {label} by {creator}, {record.license or 'license unavailable'}.{link}\n")


def execute_shard(config, phase, shard, total, gpu_ids):
    directory = artifact(config, phase, shard)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {"b": "stage_a_records.jsonl", "l2": "l2_inputs.jsonl",
              "synth": "synth_inputs.jsonl", "c_eval": "c_eval_inputs.jsonl"}
    manifest = config["manifest"] if phase == "a" else Path(config["output_dir"]) / inputs[phase]
    records = split_shards(read_manifest(manifest), total)[shard]
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = directory / "profile.json"
        report = directory / "records.jsonl"
        identity = {
            "inputs": hashlib.sha256(
                "\n".join(record.model_dump_json() for record in records).encode()
            ).hexdigest(),
            "gpus": gpu_ids,
            "settings": config.get("render", {}) if phase == "a" else {
                "vlm": config["vlm"], "alignment": config["alignment"],
                **({"salvage": config["salvage"]} if phase == "l2" else {}),
                **({"synthesis": config["synthesis"]} if phase == "synth" else {}),
            },
        }
        signature = directory / "identity.json"
        if signature.exists() and json.loads(signature.read_text()) != identity:
            raise ValueError(f"Shard configuration changed in {directory}")
        if profile.exists() and report.exists():
            return
        write_json(signature, identity)
        started = time.time()
        if phase in {"l2", "synth"}:
            results = repair_or_synthesize(config, directory, records, gpu_ids, phase)
        else:
            operator = render_assets if phase == "a" else annotate_assets
            results = operator(config, directory, records, gpu_ids)
        write_manifest(report, results)
        write_json(profile, {
            "started": started, "ended": time.time(), "assets": len(results), "gpus": gpu_ids,
        })


class ClusterRun:
    """Dispatch workers over SSH and aggregate their artifacts on shared storage."""

    def __init__(self, config):
        self.config = config
        self.render_nodes = config["render_nodes"]
        self.model_nodes = config["model_nodes"]
        self.payload = json.dumps(config) + "\n"

    def command(self, node, phase, args):
        directory = self.config["remote_workspace"]
        executable = node.get("python", self.config.get("remote_python", "python3"))
        env = {
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "4",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        } | node.get("env", {})
        inner = shlex.join([
            "env", *(f"{key}={value}" for key, value in env.items()),
            executable, "-u", "scripts/run_prod_16gpu.py", phase, *args,
        ])
        return [
            "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            *self.config.get("ssh_options", []),
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", node["host"],
            f"cd {shlex.quote(directory)} && exec {inner}",
        ]

    def remote(self, phase, *args):
        self.invoke(self.render_nodes[0], phase, args)

    def invoke(self, node, phase, args):
        command = self.command(node, phase, args)
        for attempt in range(3):
            result = subprocess.run(command, input=self.payload, text=True, check=False)
            if result.returncode != 255 or attempt == 2:
                result.check_returncode()
                return
            time.sleep(2 ** (attempt + 1))

    def run_shards(self, phase):
        if phase in {"b", "c_eval"}:
            nodes = [(node, [gpu]) for node in self.model_nodes for gpu in node["gpus"]]
        else:
            nodes = [(node, node["gpus"]) for node in self.render_nodes]

        def worker(item):
            shard, (node, gpu_ids) = item
            args = ["--shard", str(shard), "--total", str(len(nodes)), "--gpus", *map(str, gpu_ids)]
            self.invoke(node, phase, args)

        with ThreadPoolExecutor(max_workers=len(nodes)) as launcher:
            list(launcher.map(worker, enumerate(nodes)))
        self.remote(phase, "--merge", "--total", str(len(nodes)))

    def launch_agents(self):
        nodes = [(node, gpu) for node in self.model_nodes for gpu in node["gpus"]]
        if len(nodes) != len(self.config["agent_endpoints"]):
            raise ValueError("Configure one agent endpoint per model GPU")
        jobs = []
        try:
            for shard, (node, gpu) in enumerate(nodes):
                args = ["--shard", str(shard), "--gpus", str(gpu)]
                job = subprocess.Popen(self.command(node, "serve", args), stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True)
                jobs.append(job)
                job.stdin.write(self.payload)
                job.stdin.flush()
            # Only advance when each server's model is loaded and listening.
            for job in jobs:
                for line in job.stdout:
                    print(line.strip(), flush=True)
                    if " listening on port " in line:
                        break
                else:
                    raise RuntimeError("A model server exited during startup")
            return jobs
        except BaseException:
            self.stop_agents(jobs)
            raise

    @staticmethod
    def stop_agents(jobs):
        for job in jobs:
            job.stdin.close()
        for job in jobs:
            try:
                job.wait(timeout=10)
            except subprocess.TimeoutExpired:
                job.terminate()
                job.wait()
            job.stdout.close()

    def run(self, start):
        if start == "a":
            self.run_shards("a")
        if start in {"a", "b"}:
            self.run_shards("b")
        if start == "c":
            # Recompute the gaps with the current synthesis targets.
            total = sum(len(node["gpus"]) for node in self.model_nodes)
            self.remote("b", "--merge", "--total", str(total))
        self.remote("prepare_c")
        with ThreadPoolExecutor(max_workers=1) as launcher:
            synthesis = launcher.submit(self.run_shards, "synth")
            agents = [] if self.config.get("external_agents") else self.launch_agents()
            try:
                self.run_shards("l2")
            finally:
                self.stop_agents(agents)
            synthesis.result()
        self.remote("prepare_evaluation")
        self.run_shards("c_eval")
        self.remote("finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[
        "run", "a", "b", "l2", "synth", "c_eval", "serve", "prepare_c",
        "prepare_evaluation", "finish",
    ])
    parser.add_argument("--config", type=Path, help="Local JSON cluster and operator settings")
    parser.add_argument("--start", choices=["a", "b", "c"], default="a")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--total", type=int)
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.config:
        config = json.loads(args.config.read_text())
    else:
        config = json.loads(sys.stdin.readline()) if args.phase == "serve" else json.load(sys.stdin)
    if args.phase == "run":
        ClusterRun(config).run(args.start)
    elif args.phase == "prepare_c":
        prepare_c(config)
    elif args.phase == "prepare_evaluation":
        prepare_evaluation(config)
    elif args.phase == "finish":
        finish_production(config)
    elif args.phase == "serve":
        if args.shard is None or not args.gpus or len(args.gpus) != 1:
            parser.error("--shard and a single --gpus value are required for serve")
        serve_agent(config, args.shard, args.gpus[0])
    elif args.merge and args.total:
        merge_shards(config, args.phase, args.total)
    elif args.shard is None or not args.gpus or not args.total:
        parser.error("--shard, --total and --gpus are required for worker phases")
    else:
        execute_shard(config, args.phase, args.shard, args.total, args.gpus)


if __name__ == "__main__":
    main()
