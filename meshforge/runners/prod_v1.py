"""Shared-volume, rank-local MeshForge production stages.

Launch once per host with --node-rank. Hosts do not need SSH access to one
another. Every rank sees the same YAML and input paths. Merge on a single host
after all rank processes have exited. Model runtimes are selected by the caller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from meshforge.contracts import AssetRecord, RenderBundle, RepairResult
from meshforge.recipe import atomic_output, read_manifest


def save(path: Path, data) -> None:
    with atomic_output(path) as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def _batch_cost(record):
    # VLM decode dominates file size. Avoid skew from a few very large GLBs.
    return 1 + min(0.5, record.audit.face_count / 1_000_000) if record.audit else 1


class AuditProcessor:
    """Re-audit original bytes for a declared alternative L0 policy."""

    def __init__(self, options):
        self.options = options
        self.operator = None

    def __call__(self, record):
        from meshforge.geometry import AuditV1Op

        if self.operator is None:
            self.operator = AuditV1Op(**self.options)
        if record.render or record.repair:
            raise ValueError("raw audits require the original input manifest")
        return self.operator.process(record)


class FusedProcessor:
    """Run import, L0, L1A and rendering in one persistent Blender process."""

    def __init__(self, options, *, raw=False):
        self.options = options.copy()
        self.raw = raw
        manifest = self.options.pop("hdri_manifest", None)
        self.lights = []
        if manifest:
            self.lights = [
                json.loads(line)["hdri_path"]
                for line in Path(manifest).read_text().splitlines()
                if line.strip()
            ]
            if not self.lights:
                raise ValueError("empty environment manifest")
        self.worker = None

    def __call__(self, record: AssetRecord):
        from meshforge.geometry import _GeometryWorker
        from meshforge.ops.render_pool import _gpu_slots, _request_in_output_dir

        if self.worker is None:
            self.worker = _GeometryWorker(self.options, _gpu_slots(self.options)[0])
        config = self.options.copy()
        if self.lights:
            seed = int(hashlib.sha256(record.asset_id.encode()).hexdigest(), 16)
            config["hdri_path"] = self.lights[seed % len(self.lights)]
        start = time.time()
        result = _request_in_output_dir(
            self.worker, record, config, "raw_v1" if self.raw else "fused_v1"
        )
        render = RenderBundle.model_validate(result["render"])
        if len(render.rgb_paths) != render.num_views:
            raise ValueError("incomplete render")
        if not self.raw:
            record.repair = RepairResult.model_validate(result["repair"])
            record.audit = record.repair.post_audit
            record.extra["audit_v1"] = result["audit_v1"]
        else:
            record.repair = None
        record.render = render
        record.extra.update(
            hdri_path=config.get("hdri_path"),
            geometry_started=start,
            geometry_seconds=time.time() - start,
        )
        return record


def dimensions(config, stage):
    hosts = config["nodes"]
    devices = config["gpu_ids"]
    slots = int(config[stage].get("workers_per_gpu", 1))
    if not hosts or not devices or slots < 1 or len(set(hosts)) != len(hosts):
        raise ValueError("expected unique hosts, GPUs and positive concurrency")
    if len(set(map(str, devices))) != len(devices):
        raise ValueError("duplicate GPU")
    return len(hosts), list(map(str, devices)) * slots


class BakeProcessor:
    """Compare an independent L1B branch against the raw textured asset.

    Keep rejected candidate evidence separate from the surviving L1A branch.
    For paired benchmarks the G-buffer and NPZs always reference the reimported
    L1B candidate, including cases that fail the visual gate.
    """

    def __init__(self, options):
        self.options = options
        self.worker = None

    def __call__(self, record):
        from meshforge.geometry import ReprExportOp, _GeometryWorker
        from meshforge.ops.render_pool import _gpu_slots, _request_in_output_dir

        options = self.options
        if self.worker is None:
            self.worker = _GeometryWorker(options, _gpu_slots(options)[0])
        bake = _request_in_output_dir(self.worker, record, options, "bake")
        record.watertight_bake = bake
        passed = bake["status"] == "passed"
        bake.update(success=passed, is_watertight=bake.get("post_watertight"))
        if not bake.get("post_audit"):
            return record
        path = bake["output_glb"]
        sample = AssetRecord(asset_id=record.asset_id, mesh_path=path)
        light = record.extra.get("hdri_path")
        output = _request_in_output_dir(
            self.worker, sample, {**options, "hdri_path": light}, "gbuffer"
        )
        sample = ReprExportOp(
            output_dir=options["output_dir"], **options.get("representation", {})
        ).process(sample)
        bake.update(
            **output, repr_paths=sample.repr_paths, representation=sample.extra["representation"]
        )
        if passed:
            bake["baked_mesh_path"] = path
            record.extra["l1a"] = {
                "render": record.render.model_dump(mode="json") if record.render else None,
                "repair": record.repair.model_dump(mode="json") if record.repair else None,
            }
            record.repair = RepairResult(
                tier_applied="l1_fixed",
                pre_audit=record.repair.pre_audit if record.repair else record.audit,
                post_audit=bake["post_audit"],
                repaired_mesh_path=path,
                salvage_success=True,
                actions=["watertight_bake"],
                repair_time_sec=bake["elapsed_s"],
            )
            record.audit = record.repair.post_audit
            record.render = RenderBundle.model_validate(output["render"])
            record.extra["gbuffer_bundle"] = output["gbuffer_bundle"]
            record.repr_paths = sample.repr_paths
        return record


def launch(config_path, config, stage, node):
    hosts, slots = dimensions(config, stage)
    if not 0 <= node < hosts:
        raise ValueError("node rank outside cluster")
    folder = Path(config["root"]) / stage
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    jobs = []
    log = folder / f"gpu-{node}.csv"
    with log.open("a") as stream:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=stream,
        )
        try:
            for i, gpu in enumerate(slots):
                rank = node * len(slots) + i
                args = [
                    sys.executable,
                    "-u",
                    "-m",
                    "meshforge.runners.prod_v1",
                    str(config_path),
                    stage,
                    "--rank",
                    str(rank),
                ]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
                with (folder / f"rank-{rank:04d}.log").open("a") as output:
                    jobs.append(
                        subprocess.Popen(args, env=env, stdout=output, stderr=subprocess.STDOUT)
                    )
            codes = [job.wait() for job in jobs]
        finally:
            monitor.terminate()
            monitor.wait()
    report = {"node": node, "start": start, "end": time.time(), "exit_codes": codes}
    save(folder / f"node-{node}.json", report)
    if any(codes):
        raise RuntimeError(f"stage {stage} failed on node {node}: {codes}")
    return report


def run(config, stage, rank=None):
    from meshforge.lakehouse import FaultTolerantShardRunner

    hosts, slots = dimensions(config, stage)
    params = config[stage]
    kind = params.get("kind", stage)
    if rank is not None and not 0 <= rank < hosts * len(slots):
        raise ValueError("worker rank outside cluster")
    folder = Path(config["root"]) / stage
    if rank is not None and params.get("wait_for"):
        # Let the next model load as soon as its own GPU is free. The two
        # manifests must already exist and both stages use the same GPU map.
        previous = params["wait_for"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", previous) or previous == stage:
            raise ValueError("invalid predecessor")
        if dimensions(config, previous) != (hosts, slots):
            raise ValueError("per-rank dependencies require matching GPU layouts")
        checkpoint = folder.parent / previous / f"shard-{rank:04d}" / "checkpoint.json"
        deadline = time.monotonic() + params.get("wait_timeout", 3600)
        while not checkpoint.exists() or json.loads(checkpoint.read_text())["state"] != "complete":
            if time.monotonic() >= deadline:
                raise TimeoutError(f"rank {rank} waiting for {previous}")
            time.sleep(2)
    if rank is not None:
        save(folder / f"start-{rank:04d}.json", {"start": time.time(), "rank": rank})
    records = read_manifest(params["manifest"])
    batching = kind in {"annotate", "parts"}
    runner = FaultTolerantShardRunner(
        folder,
        hosts * len(slots),
        timeout_s=params.get("timeout", 300),
        **({"cost": _batch_cost} if batching else {}),
    )
    if rank is None:
        return runner.merge(records)
    options = {"output_dir": str(folder), **params.get("options", {})}
    if kind in {"real", "raw"}:
        processor = FusedProcessor(options, raw=kind == "raw")
    elif kind == "audit":
        processor = AuditProcessor(options)
    elif kind == "bake":
        processor = BakeProcessor(options)
    elif kind == "sim2real":
        from meshforge.runners.benchmark import TierProcessor

        processor = TierProcessor(options)
    elif batching:
        from meshforge.runners.annotation import AnnotationProcessor

        shard = runner.plan(records)[rank]
        processor = AnnotationProcessor(shard, options, parts=kind == "parts")
        return runner.run_shard(rank, shard, processor)
    elif kind in {"bootstrap", "purify", "pcg", "l2"}:
        from meshforge.runners.synthesis import SynthesisProcessor

        processor = SynthesisProcessor(kind, options)
    else:
        raise ValueError(f"Unknown stage type: {kind}")
    return runner.run(records, processor, shard_id=rank)


def execute(config_path, stage, *, node=None, rank=None):
    config = yaml.safe_load(Path(config_path).read_text())
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", stage) or stage not in config:
        raise ValueError("expected a configured stage name")
    if node is not None:
        return launch(config_path, config, stage, node)
    return run(config, stage, rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("stage")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--node-rank", type=int)
    group.add_argument("--rank", type=int)
    group.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    print(json.dumps(execute(args.config, args.stage, node=args.node_rank, rank=args.rank)))


if __name__ == "__main__":
    main()
