"""Declarative recipe validation, execution planning and stage checkpoints."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import pkgutil
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

import meshforge.ops
from meshforge.contracts import AssetRecord
from meshforge.ops import BaseOp, get_op_cls

Name = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
_BLENDER_SEQUENCE = ("mesh_audit", "mesh_repair_l1", "blender_render_fused")
_BLENDER_MODULES = {
    "mesh_audit": "meshforge.ops.audit",
    "mesh_repair_l1": "meshforge.ops.repair",
    "blender_render_fused": "meshforge.ops.render_pool",
}


class RecipeStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Name
    id: Name | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[Name] = Field(default_factory=list)
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def expand_operator_mapping(cls, value: Any) -> Any:
        if isinstance(value, dict) and "op" not in value and len(value) == 1:
            op, config = next(iter(value.items()))
            return {"op": op, "config": {} if config is None else config}
        return value

    @property
    def key(self) -> str:
        return self.id or self.op


class GapSynthesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    min_samples_per_category: int = Field(default=50, ge=0)
    max_synth_assets: int = Field(default=300, ge=0)
    hdri_dir: Path | None = None
    enable_isp_postprocess: bool = True


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: Name = "meshforge"
    output_dir: Path = Path("outputs/run")
    num_gpus: int = Field(default=1, ge=0)
    workers_per_gpu: int = Field(default=1, gt=0)
    blender_op_fusion: bool = True
    pipeline: list[RecipeStep] = Field(min_length=1)
    gap_synthesis: GapSynthesis = Field(default_factory=GapSynthesis)

    @model_validator(mode="after")
    def validate_topology(self) -> Recipe:
        all_keys = Counter(step.key for step in self.pipeline)
        duplicate = [key for key, count in all_keys.items() if count > 1]
        if duplicate:
            raise ValueError(f"duplicate pipeline step IDs: {', '.join(duplicate)}")
        preceding: set[str] = set()
        for step in self.pipeline:
            if not step.enabled:
                continue
            missing = set(step.depends_on) - preceding
            if missing:
                raise ValueError(
                    f"step {step.key!r} requires earlier enabled steps: {', '.join(sorted(missing))}"
                )
            preceding.add(step.key)
        if not preceding:
            raise ValueError("pipeline must contain an enabled step")
        return self

    @classmethod
    def from_yaml(cls, path: Path | str) -> Recipe:
        return load_recipe(path)


def load_recipe(path: Path | str) -> Recipe:
    with Path(path).open(encoding="utf-8") as stream:
        return Recipe.model_validate(yaml.safe_load(stream))


def load_builtin_operators() -> None:
    meshforge.ops._load_v1()
    for module in pkgutil.iter_modules(meshforge.ops.__path__):
        if module.name != "base" and not module.name.startswith("_"):
            importlib.import_module(f"meshforge.ops.{module.name}")


@dataclass(frozen=True)
class PlannedGroup:
    steps: tuple[RecipeStep, ...]
    blender: bool = False
    automatic_gap: bool = False

    @property
    def fused(self) -> bool:
        return self.blender and len(self.steps) > 1


class FusionPlanner:
    """Group consecutive Blender-capable steps without changing pipeline order."""

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe

    def plan(self) -> list[PlannedGroup]:
        load_builtin_operators()
        groups: list[PlannedGroup] = []
        pending: list[RecipeStep] = []
        for step in self.recipe.pipeline:
            if not step.enabled:
                continue
            operator = get_op_cls(step.op)
            if self.recipe.blender_op_fusion and operator.supports_blender_fusion:
                pending.append(step)
                continue
            if pending:
                groups.append(PlannedGroup(tuple(pending), blender=True))
                pending.clear()
            groups.append(PlannedGroup((step,), blender=operator.supports_blender_fusion))
        if pending:
            groups.append(PlannedGroup(tuple(pending), blender=True))
        automatic_gap = (
            self.recipe.gap_synthesis.enabled and self.recipe.gap_synthesis.max_synth_assets
        )
        has_synth = any(
            step.enabled and step.op == "gap_driven_synth" for step in self.recipe.pipeline
        )
        if automatic_gap and not has_synth:
            get_op_cls("gap_driven_synth")
            settings = self.recipe.gap_synthesis.model_dump(mode="json")
            step = RecipeStep(op="gap_driven_synth", config=settings)
            groups.append(PlannedGroup((step,), automatic_gap=True))
        return groups


class RecipeRunner:
    """Validate, dry-run or execute the same declarative recipe."""

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe

    def validate(self) -> list[PlannedGroup]:
        return FusionPlanner(self.recipe).plan()

    def dry_run(self) -> dict[str, Any]:
        return {
            "project": self.recipe.project,
            "output_dir": str(self.recipe.output_dir),
            "num_gpus": self.recipe.num_gpus,
            "workers_per_gpu": self.recipe.workers_per_gpu,
            "stages": [
                {
                    "steps": [step.key for step in group.steps],
                    "operators": [step.op for step in group.steps],
                    "blender": group.blender,
                    "fused": group.fused,
                }
                for group in self.validate()
            ],
            "gap_synthesis": self.recipe.gap_synthesis.model_dump(mode="json"),
        }

    def run(self, records: list[AssetRecord], **runtime: Any) -> list[AssetRecord]:
        return run_recipe(self.recipe, records, **runtime)


def read_manifest(path: Path | str) -> list[AssetRecord]:
    """Read a JSONL AssetRecord manifest and resolve relative input mesh paths."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        return parse_manifest(stream, path)


def parse_manifest(lines: Iterable[str], path: Path) -> list[AssetRecord]:
    records = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = AssetRecord.model_validate_json(line)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid asset record: {error}") from error
        mesh_path = Path(record.mesh_path)
        if record.mesh_path and not mesh_path.is_absolute():
            record.mesh_path = str((path.parent / mesh_path).resolve())
        records.append(record)
    validate_asset_ids(records)
    return records


def validate_asset_ids(records: list[AssetRecord]) -> None:
    seen: set[str] = set()
    for record in records:
        if not record.asset_id or record.asset_id in seen:
            raise ValueError(f"empty or duplicate asset ID: {record.asset_id!r}")
        seen.add(record.asset_id)


@contextmanager
def atomic_output(path: Path, *, mode: str = "w"):
    """Write a sibling file then replace the destination in a single operation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"encoding": "utf-8"} if mode == "w" else {}
    with NamedTemporaryFile(
        mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False, **options
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_manifest(path: Path, records: list[AssetRecord]) -> None:
    with atomic_output(path) as stream:
        for record in records:
            stream.write(record.model_dump_json() + "\n")


class _Checkpoint(BaseModel):
    fingerprint: str
    next_stage: int = Field(ge=0)
    records: list[AssetRecord]


def _fingerprint(recipe: Recipe, records: list[AssetRecord], runtime: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for item in (recipe.model_dump(mode="json"), runtime):
        digest.update(json.dumps(item, sort_keys=True).encode())
        digest.update(b"\n")
    for record in records:
        digest.update(json.dumps(record.model_dump(mode="json"), sort_keys=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _compatible_blender_config(group: PlannedGroup, configs: list[dict[str, Any]]) -> dict | None:
    names = tuple(step.op for step in group.steps)
    if names not in (_BLENDER_SEQUENCE[:2], _BLENDER_SEQUENCE[1:], _BLENDER_SEQUENCE):
        return None
    merged: dict[str, Any] = {}
    for name, config in zip(names, configs, strict=True):
        if get_op_cls(name).__module__ != _BLENDER_MODULES[name]:
            return None
        if any(key in merged and merged[key] != value for key, value in config.items()):
            return None
        merged.update(config)
    return merged


def _instantiate(stack: ExitStack, name: str, config: dict[str, Any]) -> BaseOp:
    operator = get_op_cls(name)(**config)
    close = getattr(operator, "close", None)
    if callable(close):
        stack.callback(close)
    return operator


def _process_operator(operator: BaseOp, records: list[AssetRecord]) -> list[AssetRecord]:
    requires_render = {"vlm_annotate": "meshforge.ops.annotate",
                       "align_and_dedup": "meshforge.ops.align_dedup"}
    if type(operator).__module__ != requires_render.get(operator.op_name):
        return operator.process_batch(records)
    positions = [index for index, record in enumerate(records) if record.render]
    results = list(records)
    for index, record in zip(
        positions, operator.process_batch([records[index] for index in positions]), strict=True
    ):
        results[index] = record
    return results


def gap_synthesis_step(
    settings: dict[str, Any], records: list[AssetRecord], report: Path
) -> RecipeStep:
    from meshforge.ops.score import DistributionGapAnalyzer

    analyzer = DistributionGapAnalyzer(
        min_samples_per_category=settings["min_samples_per_category"]
    )
    gap_report = analyzer.write_report(records, report)
    return RecipeStep(op="gap_driven_synth", config=settings | {"gap_report": gap_report})


def _run_group(
    group: PlannedGroup,
    records: list[AssetRecord],
    defaults: dict[str, Any],
    overrides: dict[str, Any],
    vlm_port: int | None,
) -> list[AssetRecord]:
    steps = group.steps
    if group.automatic_gap:
        report = Path(defaults["output_dir"]) / "gap_report.json"
        steps = (gap_synthesis_step(steps[0].config, records, report),)
    configs = []
    for step in steps:
        config = {"output_dir": defaults["output_dir"], **step.config}
        if group.blender:
            config = defaults | config | overrides
        if step.op in {"l2_agent_salvage", "gap_driven_synth"}:
            if "blender_path" in overrides:
                config["blender_bin"] = overrides["blender_path"]
            if overrides.get("backend") == "CPU":
                config["backend"] = "CPU"
        if step.op == "vlm_annotate" and vlm_port is not None:
            endpoint = urlsplit(config.get("endpoint") or "http://127.0.0.1/v1")
            if endpoint.hostname in {"127.0.0.1", "localhost", "::1"}:
                host = "[::1]" if endpoint.hostname == "::1" else endpoint.hostname
                config["endpoint"] = urlunsplit(endpoint._replace(netloc=f"{host}:{vlm_port}"))
        configs.append(config)
    with ExitStack() as stack:
        merged = _compatible_blender_config(group, configs) if group.fused else None
        if merged is not None:
            operator = _instantiate(stack, group.steps[-1].op, merged)
            results = operator.process_batch(records)
        else:
            operators = [
                _instantiate(stack, step.op, config)
                for step, config in zip(steps, configs, strict=True)
            ]
            fused = getattr(operators[0], "process_fused", None)
            if group.fused and callable(fused):
                results = fused(records, operators[1:])
            else:
                results = records
                for operator in operators:
                    results = _process_operator(operator, results)
        return results


def run_recipe(
    recipe: Recipe,
    records: list[AssetRecord],
    *,
    output_dir: Path | None = None,
    resume: bool = True,
    blender_bin: str | None = None,
    gpu_ids: list[int] | None = None,
    workers_per_gpu: int | None = None,
    vlm_port: int | None = None,
) -> list[AssetRecord]:
    """Run each planned stage as a batch, checkpointing only completed stages."""
    validate_asset_ids(records)
    groups = FusionPlanner(recipe).plan()
    root = (output_dir or recipe.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    defaults = {
        "output_dir": str(root),
        "num_gpus": recipe.num_gpus,
        "workers_per_gpu": recipe.workers_per_gpu,
    }
    overrides: dict[str, Any] = {}
    if blender_bin is not None:
        overrides["blender_path"] = blender_bin
    if gpu_ids is not None:
        overrides.update(gpu_ids=gpu_ids, num_gpus=len(gpu_ids))
    if gpu_ids == [] or (gpu_ids is None and recipe.num_gpus == 0):
        overrides["backend"] = "CPU"
    if workers_per_gpu is not None:
        overrides["workers_per_gpu"] = workers_per_gpu

    fingerprint = _fingerprint(recipe, records, defaults | overrides | {"vlm_port": vlm_port})
    checkpoint_path = root / "checkpoint.json"
    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another recipe is running in {root}") from error

        if resume and checkpoint_path.exists():
            checkpoint = _Checkpoint.model_validate_json(
                checkpoint_path.read_text(encoding="utf-8")
            )
            if checkpoint.fingerprint != fingerprint or checkpoint.next_stage > len(groups):
                raise ValueError(f"checkpoint differs from current run in {root}; use --no-resume")
        else:
            checkpoint = _Checkpoint(
                fingerprint=fingerprint,
                next_stage=0,
                records=[record.model_copy(deep=True) for record in records],
            )
            with atomic_output(checkpoint_path) as stream:
                stream.write(checkpoint.model_dump_json())
        current = checkpoint.records
        for index, group in enumerate(groups[checkpoint.next_stage :], start=checkpoint.next_stage):
            # Operators can mutate their records before failing. Persist only successful input stages.
            try:
                current = _run_group(group, current, defaults, overrides, vlm_port)
            except Exception as error:
                stage = ", ".join(step.key for step in group.steps)
                raise RuntimeError(f"stage {stage} failed: {error}") from error
            validate_asset_ids(current)
            checkpoint = _Checkpoint(fingerprint=fingerprint, next_stage=index + 1, records=current)
            with atomic_output(checkpoint_path) as stream:
                stream.write(checkpoint.model_dump_json())
        write_manifest(root / "report.jsonl", current)
        return current
