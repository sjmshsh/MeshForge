"""Shard scheduling across nodes that share an asset and output filesystem."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from meshforge.contracts import AssetRecord
from meshforge.recipe import (
    GapSynthesis,
    Recipe,
    atomic_output,
    gap_synthesis_step,
    parse_manifest,
    read_manifest,
    run_recipe,
    validate_asset_ids,
    write_manifest,
)

GPU = Annotated[int, Field(ge=0)]
Host = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@:%\[\]-]*$")]


class ClusterNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: Host
    role: str = "worker"
    gpus: list[GPU] = Field(default_factory=list)
    workers_per_gpu: int | None = Field(default=None, gt=0)
    vlm_port: int | None = Field(default=None, ge=1, le=65535)

    @field_validator("gpus")
    @classmethod
    def unique_devices(cls, gpus: list[int]) -> list[int]:
        if len(gpus) != len(set(gpus)):
            raise ValueError("GPU IDs must be unique on each node")
        return gpus


class ClusterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared_root: Path
    python_bin: str = "python3"
    blender_bin: str | None = None
    work_dir: Path | None = None
    ssh_options: list[str] = Field(default_factory=lambda: ["-o", "BatchMode=yes"])
    nodes: list[ClusterNode] = Field(min_length=1)

    @field_validator("ssh_options", mode="before")
    @classmethod
    def expand_options(cls, options: list[str] | str) -> list[str]:
        return shlex.split(options) if isinstance(options, str) else options

    @model_validator(mode="after")
    def validate_paths_and_nodes(self) -> ClusterConfig:
        if not self.shared_root.is_absolute():
            raise ValueError("shared_root must be an absolute path")
        if self.work_dir is not None and not self.work_dir.is_absolute():
            raise ValueError("work_dir must be an absolute path")
        hosts = [node.host for node in self.nodes]
        if len(hosts) != len(set(hosts)):
            raise ValueError("cluster nodes must have distinct hosts")
        return self


def load_cluster_config(path: Path | str) -> ClusterConfig:
    with Path(path).open(encoding="utf-8") as stream:
        return ClusterConfig.model_validate(yaml.safe_load(stream))


def split_shards(records: list[AssetRecord], shard_count: int) -> list[list[AssetRecord]]:
    """Split into contiguous shards of balanced size, retaining input order."""
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    width, remainder = divmod(len(records), shard_count)
    offset = 0
    shards = []
    for index in range(shard_count):
        stop = offset + width + (index < remainder)
        shards.append(records[offset:stop])
        offset = stop
    return shards


def aggregate_reports(
    reports: list[Path],
    output_dir: Path,
    *,
    parquet: bool = True,
    gap_synthesis: GapSynthesis | None = None,
    blender_bin: str | None = None,
    resume: bool = True,
) -> tuple[Path, Path | None]:
    """Merge shard reports in input order and export typed Parquet columns."""
    records = [record for report in reports for record in read_manifest(report)]
    validate_asset_ids(records)
    if gap_synthesis and gap_synthesis.enabled and gap_synthesis.max_synth_assets:
        settings = gap_synthesis.model_dump(mode="json")
        step = gap_synthesis_step(settings, records, output_dir / "gap_report.json")
        records = run_recipe(
            Recipe(project="gap-synthesis", pipeline=[step]),
            records,
            output_dir=output_dir / ".gap-synthesis",
            blender_bin=blender_bin,
            resume=resume,
        )
    parquet_path = None
    if parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as error:
            raise RuntimeError("Parquet export requires meshforge[data]") from error
        rows = []
        for record in records:
            row = record.model_dump(mode="json")
            # Arbitrary JSON keys and values cannot share one Parquet struct schema.
            row["extra"] = json.dumps(row["extra"], ensure_ascii=False)
            rows.append(row)
        if rows:
            table = pa.Table.from_pylist(rows)
        else:
            table = pa.table({"asset_id": pa.array([], type=pa.string())})
        parquet_path = output_dir / "report.parquet"
        with atomic_output(parquet_path, mode="wb") as stream:
            pq.write_table(table, stream)
    jsonl_path = output_dir / "report.jsonl"
    write_manifest(jsonl_path, records)
    return jsonl_path, parquet_path


def _ssh(
    config: ClusterConfig,
    node: ClusterNode,
    args: list[str],
    *,
    data: str | None = None,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["ssh", *config.ssh_options, "--", node.host, shlex.join(args)],
        input=data or "",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-3000:]
        raise RuntimeError(f"{node.host} exited with {result.returncode}: {detail}")
    return result


_STAGE_FILE = """
import os
import shutil
import sys
import tempfile
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
    try:
        shutil.copyfileobj(sys.stdin.buffer, target)
        target.flush()
        os.replace(target.name, path)
    finally:
        Path(target.name).unlink(missing_ok=True)
"""

_AGGREGATE = """
import sys
from pathlib import Path
from meshforge.cluster import aggregate_reports
from meshforge.recipe import GapSynthesis

aggregate_reports(
    [Path(path) for path in sys.argv[6:]], Path(sys.argv[1]), parquet=sys.argv[2] == "yes",
    gap_synthesis=GapSynthesis.model_validate_json(sys.argv[3]),
    blender_bin=sys.argv[4] or None, resume=sys.argv[5] == "yes",
)
"""


def _in_workspace(config: ClusterConfig, args: list[str]) -> list[str]:
    work_dir = config.work_dir or config.shared_root
    return ["sh", "-c", 'cd "$1" && shift && exec "$@"', "meshforge", str(work_dir), *args]


def launch_shards(
    config: ClusterConfig,
    recipe: Recipe,
    manifest: Path,
    *,
    output_dir: Path | None = None,
    role: str | None = None,
    resume: bool = True,
    parquet: bool = True,
) -> tuple[Path, Path | None]:
    """Stage inputs, execute one shard per participating node, then merge reports."""
    nodes = [node for node in config.nodes if role is None or node.role == role]
    if not nodes:
        raise ValueError(f"no cluster nodes match role {role!r}")
    coordinator = nodes[0]
    run_dir = output_dir or config.shared_root / "runs" / recipe.project
    if not run_dir.is_absolute():
        run_dir = config.shared_root / run_dir
    shared_mounted = config.shared_root.is_dir()
    if manifest.is_file():
        records = read_manifest(manifest)
    elif manifest.is_absolute() and not shared_mounted:
        source = _ssh(config, coordinator, ["cat", "--", str(manifest)]).stdout
        records = parse_manifest(source.splitlines(), manifest)
    else:
        raise FileNotFoundError(manifest)
    if not records:
        raise ValueError("cannot launch shards with an empty manifest")

    worker_recipe = recipe.model_copy(update={"gap_synthesis": GapSynthesis()})
    final_synthesis = recipe.gap_synthesis
    if any(step.enabled and step.op == "gap_driven_synth" for step in recipe.pipeline):
        final_synthesis = GapSynthesis()
    recipe_text = yaml.safe_dump(worker_recipe.model_dump(mode="json"), sort_keys=False)
    shards = split_shards(records, min(len(records), len(nodes)))
    manifest_texts = [
        "".join(record.model_dump_json() + "\n" for record in shard) for shard in shards
    ]
    snapshot = hashlib.sha256()
    snapshot.update(recipe_text.encode())
    snapshot.update(config.model_dump_json().encode())
    for node in nodes[: len(shards)]:
        snapshot.update(node.host.encode())
        snapshot.update(b"\0")
    for manifest_text in manifest_texts:
        snapshot.update(manifest_text.encode())
        snapshot.update(b"\0")
    snapshot_id = snapshot.hexdigest()
    stage_dir = run_dir / ".inputs" / snapshot_id

    def stage(path: Path, text: str) -> None:
        if shared_mounted:
            with atomic_output(path) as stream:
                stream.write(text)
        else:
            _ssh(config, coordinator, [config.python_bin, "-c", _STAGE_FILE, str(path)], data=text)

    recipe_path = stage_dir / "recipe.yaml"
    stage(recipe_path, recipe_text)
    report_paths = []
    jobs = []
    for index, manifest_text in enumerate(manifest_texts):
        node = nodes[index]
        shard_name = f"shard-{index:04d}"
        shard_path = stage_dir / f"{shard_name}.jsonl"
        shard_output = run_dir / "shards" / snapshot_id / shard_name
        stage(shard_path, manifest_text)
        report_paths.append(shard_output / "report.jsonl")
        args = [
            config.python_bin,
            "-m",
            "meshforge.cli",
            "run",
            "--recipe",
            str(recipe_path),
            "--manifest",
            str(shard_path),
            "--output-dir",
            str(shard_output),
            "--workers-per-gpu",
            str(node.workers_per_gpu or recipe.workers_per_gpu),
        ]
        if node.gpus:
            args = ["env", f"CUDA_VISIBLE_DEVICES={','.join(map(str, node.gpus))}", *args]
            for gpu in node.gpus:
                args.extend(["--gpu", str(gpu)])
        else:
            args.append("--cpu")
        if config.blender_bin:
            args.extend(["--blender-bin", config.blender_bin])
        if node.vlm_port is not None:
            args.extend(["--vlm-port", str(node.vlm_port)])
        if not resume:
            args.append("--no-resume")
        jobs.append((node, _in_workspace(config, args)))

    failures = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(_ssh, config, node, args): node.host for node, args in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except (OSError, RuntimeError) as error:
                failures.append(f"{futures[future]}: {error}")
    if failures:
        raise RuntimeError("shard failures:\n" + "\n".join(sorted(failures)))

    needs_synthesis = final_synthesis.enabled and final_synthesis.max_synth_assets > 0
    local_parquet = not parquet or importlib.util.find_spec("pyarrow") is not None
    if shared_mounted and not needs_synthesis and local_parquet:
        return aggregate_reports(
            report_paths,
            run_dir,
            parquet=parquet,
        )
    command = [
        config.python_bin,
        "-c",
        _AGGREGATE,
        str(run_dir),
        "yes" if parquet else "no",
        final_synthesis.model_dump_json(),
        config.blender_bin or "",
        "yes" if resume else "no",
        *(str(path) for path in report_paths),
    ]
    _ssh(config, coordinator, _in_workspace(config, command))
    return run_dir / "report.jsonl", run_dir / "report.parquet" if parquet else None
