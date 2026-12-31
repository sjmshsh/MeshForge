"""MeshForge command-line interface."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
import yaml

from meshforge.cluster import launch_shards, load_cluster_config
from meshforge.contracts import AssetRecord
from meshforge.ops import list_ops
from meshforge.recipe import (
    Recipe,
    RecipeRunner,
    RecipeStep,
    atomic_output,
    load_builtin_operators,
    load_recipe,
    read_manifest,
    run_recipe,
)

app = typer.Typer(no_args_is_help=True, help="Declarative 3D asset curation.")

_CORE = ("pydantic", "pyyaml", "numpy", "pillow", "trimesh", "scipy", "typer", "rich")
_OPTIONAL = (
    "pymeshlab",
    "manifold3d",
    "open3d",
    "pyarrow",
    "objaverse",
    "huggingface_hub",
    "torch",
    "transformers",
)
_MESH_EXTENSIONS = {".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl"}


@contextmanager
def _command_errors():
    try:
        yield
    except (OSError, KeyError, RuntimeError, ValueError, ImportError, yaml.YAMLError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


def _emit_json(result: dict) -> None:
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


def _probe(args: list[str]) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or result.stderr.strip() or None


@app.command()
def doctor(
    blender_bin: Annotated[str | None, typer.Option(help="Blender executable path.")] = None,
) -> None:
    """Check the runtime, GPU visibility and registered operators."""
    with _command_errors():
        versions = {}
        for name in (*_CORE, *_OPTIONAL):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        executable = blender_bin or os.environ.get("BLENDER_EXECUTABLE") or "blender"
        blender = _probe([executable, "--version"])
        gpus = _probe(["nvidia-smi", "-L"])
        load_builtin_operators()
        _emit_json(
            {
                "python": sys.version.split()[0],
                "blender": blender.splitlines()[0] if blender else None,
                "gpus": gpus.splitlines() if gpus else [],
                "dependencies": versions,
                "operators": list_ops(),
            }
        )
        if blender is None or any(versions[name] is None for name in _CORE):
            raise typer.Exit(1)


@app.command()
def plan(
    recipe: Annotated[Path, typer.Option("--recipe", "-r", help="YAML recipe.")],
) -> None:
    """Validate and display recipe topology and Blender fusion groups."""
    with _command_errors():
        _emit_json(RecipeRunner(load_recipe(recipe)).dry_run())


@app.command()
def run(
    recipe: Annotated[Path, typer.Option("--recipe", "-r", help="YAML recipe.")],
    manifest: Annotated[Path, typer.Option("--manifest", "-m", help="Input asset JSONL.")],
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
    blender_bin: Annotated[str | None, typer.Option()] = None,
    gpu: Annotated[list[int] | None, typer.Option("--gpu", min=0, help="Physical GPU ID.")] = None,
    cpu: Annotated[bool, typer.Option(help="Use CPU for Blender operations.")] = False,
    workers_per_gpu: Annotated[int | None, typer.Option(min=1)] = None,
    vlm_port: Annotated[int | None, typer.Option(min=1, max=65535)] = None,
) -> None:
    """Execute a recipe and write a report, resuming from completed stages."""
    with _command_errors():
        if cpu and gpu:
            raise ValueError("--cpu and --gpu cannot be combined")
        if gpu and len(gpu) != len(set(gpu)):
            raise ValueError("--gpu values must be unique")
        spec = load_recipe(recipe)
        records = RecipeRunner(spec).run(
            read_manifest(manifest),
            output_dir=output_dir,
            resume=resume,
            blender_bin=blender_bin,
            gpu_ids=[] if cpu else (gpu or None),
            workers_per_gpu=workers_per_gpu,
            vlm_port=vlm_port,
        )
        _emit_json(
            {
                "assets": len(records),
                "report": str((output_dir or spec.output_dir).resolve() / "report.jsonl"),
            }
        )


def _audit_inputs(source: Path) -> list[AssetRecord]:
    if source.suffix.lower() == ".jsonl" and not source.is_dir():
        return read_manifest(source)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        paths = sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in _MESH_EXTENSIONS
        )
    else:
        paths = [source] if source.suffix.lower() in _MESH_EXTENSIONS else []
    if not paths:
        raise ValueError(f"no supported meshes in {source}")
    base = source if source.is_dir() else source.parent
    return [
        AssetRecord(asset_id=path.relative_to(base).as_posix(), mesh_path=str(path.resolve()))
        for path in paths
    ]


@app.command()
def audit(
    source: Annotated[Path, typer.Argument(help="Mesh, mesh directory or input JSONL manifest.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/audit"),
    blender_bin: Annotated[str | None, typer.Option()] = None,
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
) -> None:
    """Run a standalone geometry and material audit."""
    with _command_errors():
        spec = Recipe(project="meshforge-audit", pipeline=[RecipeStep(op="mesh_audit")])
        records = run_recipe(
            spec,
            _audit_inputs(source),
            output_dir=output_dir,
            blender_bin=blender_bin,
            resume=resume,
        )
        _emit_json({"assets": len(records), "report": str(output_dir.resolve() / "report.jsonl")})


def summarize_records(records: list[AssetRecord]) -> dict:
    audited = [record.audit for record in records if record.audit is not None]
    scored = [record.score for record in records if record.score is not None]
    return {
        "assets": len(records),
        "sources": dict(Counter(record.source.value for record in records)),
        "licenses": dict(Counter(record.license or "unknown" for record in records)),
        "audited": len(audited),
        "loadable": sum(report.loadable for report in audited),
        "recommended_tiers": dict(Counter(report.recommended_tier.value for report in audited)),
        "defects": dict(Counter(defect for report in audited for defect in report.defects)),
        "repaired": sum(
            bool(record.repair and record.repair.salvage_success) for record in records
        ),
        "rendered": sum(record.render is not None for record in records),
        "annotated": sum(record.annotation is not None for record in records),
        "duplicates": sum(
            bool(record.alignment and record.alignment.is_duplicate) for record in records
        ),
        "scored": len(scored),
        "accepted": sum(score.accepted for score in scored),
        "mean_quality": sum(score.overall_score for score in scored) / len(scored)
        if scored
        else None,
    }


@app.command()
def stats(
    manifest: Annotated[Path, typer.Argument(help="Input manifest or JSONL report.")],
) -> None:
    """Summarize licenses, audit defects, processing outcomes and quality scores."""
    with _command_errors():
        _emit_json(summarize_records(read_manifest(manifest)))


@app.command("shard-launch")
def shard_launch(
    recipe: Annotated[Path, typer.Option("--recipe", "-r", help="YAML recipe.")],
    manifest: Annotated[Path, typer.Option("--manifest", "-m", help="Input asset JSONL.")],
    cluster: Annotated[Path, typer.Option("--cluster", "-c")] = Path("configs/cluster.local.yaml"),
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    role: Annotated[str | None, typer.Option(help="Use nodes with the specified role.")] = None,
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
    parquet: Annotated[bool, typer.Option("--parquet/--no-parquet")] = True,
) -> None:
    """Dispatch manifest shards and aggregate JSONL and Parquet reports."""
    with _command_errors():
        paths = launch_shards(
            load_cluster_config(cluster),
            load_recipe(recipe),
            manifest,
            output_dir=output_dir,
            role=role,
            resume=resume,
            parquet=parquet,
        )
        _emit_json({"jsonl": str(paths[0]), "parquet": str(paths[1]) if paths[1] else None})


@app.command()
def ingest(
    mesh: Path,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    blender_bin: str | None = None,
) -> None:
    """Convert an OBJ, FBX, glTF, PLY, STL or USD file into a canonical GLB."""
    from meshforge.geometry.ingest import ingest_mesh

    with _command_errors():
        result = ingest_mesh(mesh, output_dir, blender_path=blender_bin)
        _emit_json(result)
        if not result["output_glb"]:
            raise typer.Exit(1)


@app.command("watertight-bake")
def watertight_bake(
    mesh: Path,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    blender_bin: str | None = None,
    backend: str = "OPTIX",
    bake_resolution: int = 1024,
    target_faces: int = 20000,
) -> None:
    """Run L1B and report the topology and appearance gates."""
    from meshforge.geometry.watertight_bake import bake_mesh

    with _command_errors():
        _emit_json(bake_mesh(
            mesh, output_dir, blender_path=blender_bin, backend=backend,
            bake_resolution=bake_resolution, target_faces=target_faces,
        ))


@app.command("prod-v1")
def production(config: Path, stage: str, node_rank: int | None = None, merge: bool = False):
    """Run a configured stage on this host, or merge and verify all rank reports."""
    with _command_errors():
        from meshforge.runners.prod_v1 import execute

        if (node_rank is None) != merge:
            raise ValueError("choose either --node-rank or --merge")
        _emit_json(execute(config, stage, node=node_rank))


@app.command("annotate-v1")
def annotate_v1(config: Path, node_rank: int = 0, parts: bool = False):
    """Run global alignment and captioning, or SAM2 and part-level VLM labels."""
    production(config, "parts" if parts else "annotate", node_rank)


@app.command("synth-agent")
def synth_agent(config: Path, node_rank: int = 0, surgery: bool = False):
    """Generate two-round PCG models or apply audited L2 repairs."""
    production(config, "l2" if surgery else "pcg", node_rank)


@app.command("bootstrap-3d")
def bootstrap_3d(config: Path, node_rank: int = 0, purify: bool = False):
    """Generate raw shapes, or audit and texture a merged shape manifest."""
    production(config, "purify" if purify else "bootstrap", node_rank)


@app.command("sim2real")
def sim2real(config: Path, node_rank: int = 0, evaluate: bool = False):
    """Render three matched tiers, or evaluate their merged report."""
    if evaluate:
        with _command_errors():
            from meshforge.runners.benchmark import evaluate

            _emit_json(evaluate(yaml.safe_load(config.read_text())))
    else:
        production(config, "sim2real", node_rank)


@app.command("publish-v1")
def publish_v1(config: Path):
    """Deduplicate across manifests and verify the complete v1 release."""
    with _command_errors():
        from meshforge.runners.release import publish_manifests

        _emit_json(publish_manifests(yaml.safe_load(config.read_text())))


@app.command()
def lakehouse(root: Path, manifest: Path | None = None, verify_content: bool = False):
    """Verify a snapshot. Supply --manifest to upsert its records first."""
    with _command_errors():
        from meshforge.lakehouse import MeshForgeLakehouse

        lake = MeshForgeLakehouse(root)
        if manifest:
            lake.write(read_manifest(manifest))
        count = lake.verify(verify_content=verify_content)
        _emit_json({"snapshot": str(lake.snapshot), "rows": count, "summary": lake.summary()})


@app.command("sequence-ingest")
def sequence_ingest(
    source: Path,
    output: Path,
    download: bool = False,
    limit: int | None = None,
):
    """Verify and mine a public CDD directory. Use --download to fetch the pinned subset."""
    with _command_errors():
        from meshforge.runners.prod_4d import ingest

        _emit_json(ingest(source, output, download=download, limit=limit))


@app.command("sequence-render")
def sequence_render(config: Path, node_rank: int = 0, merge: bool = False):
    """Render and audit a YAML rank, or reconcile all completed ranks with --merge."""
    with _command_errors():
        from meshforge.runners.prod_4d import render

        _emit_json(render(config, node_rank=node_rank, merge=merge))


@app.command("sequence-eval")
def sequence_eval(
    source: Path,
    checkpoint: Path,
    output: Path,
    training: Path | None = None,
    frame_budget: int | None = None,
    device: str = "cuda",
    resolution: int = 512,
    height: Annotated[int | None, typer.Option(help="Use resolution as width with this height.")] = None,
    batch_size: int = 8,
    epochs: int = 1,
    lr: float = 1e-4,
    replicates: int = 1000,
):
    """Score a merged run or paired JSONL. Supply training rows for the four-arm study."""
    with _command_errors():
        from meshforge.runners.prod_4d import evaluate

        _emit_json(
            evaluate(
                source,
                checkpoint,
                output,
                training=training,
                frame_budget=frame_budget,
                device=device,
                resolution=resolution if height is None else (resolution, height),
                batch_size=batch_size,
                epochs=epochs,
                lr=lr,
                replicates=replicates,
            )
        )


def _write_replay(items: Path, output: Path | None, *, calibration: bool = False):
    from meshforge.eval.replay import recompute_summary_from_items

    if output and output.resolve() == items.resolve():
        raise ValueError("Choose a separate summary file to preserve the sealed items")
    summary = recompute_summary_from_items(items)
    if calibration and "calibration" not in summary:
        raise ValueError("Calibration requires controlled interventions or human anchor records")
    text = json.dumps(summary, sort_keys=True, allow_nan=False, indent=2)
    if output is None:
        typer.echo(text)
    else:
        with atomic_output(output) as stream:
            print(text, file=stream)


@app.command("eval-calibrate")
def eval_calibrate(items: Path, output: Path | None = None):
    """Calibrate judges from sealed perturbations, controls and human anchors."""
    with _command_errors():
        _write_replay(items, output, calibration=True)


@app.command(
    "eval-gen3d-lora",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def eval_gen3d_lora(ctx: typer.Context):
    """Prepare, train, generate, score or seal a matched TRELLIS.2 study."""
    with _command_errors():
        from meshforge.eval.gen3d_lora_bench import main

        # Retain the module's phase-specific validation and variadic seeds/noises.
        main(ctx.args, prog=ctx.command_path)


@app.command("eval-round2")
def eval_round2(lock: Path, items: Path, output: Path | None = None):
    """Rebuild the 72-probe study from a study lock and its paired predictions."""
    with _command_errors():
        from meshforge.eval.round2_diagnosis import replay

        if output and output.resolve() in {items.resolve(), lock.resolve()}:
            raise ValueError("Choose a separate summary file to preserve the study")
        with items.open(encoding="utf-8") as stream:
            result = replay(json.loads(lock.read_text()), (json.loads(line) for line in stream))
        if output is None:
            _emit_json(result)
        else:
            with atomic_output(output) as stream:
                json.dump(result, stream, indent=2, allow_nan=False)


@app.command("eval-replay")
def eval_replay(items: Path, output: Path | None = None):
    """Recompute sealed evaluation tables and paired intervals offline."""
    with _command_errors():
        _write_replay(items, output)


if __name__ == "__main__":
    app()
