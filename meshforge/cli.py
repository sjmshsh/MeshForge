"""MeshForge command-line interface."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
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

app = typer.Typer(no_args_is_help=True, help="Curate 3D assets, simulate 4D scenes and evaluate data.")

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


@contextmanager
def _command_errors():
    try:
        yield
    except (
        OSError,
        KeyError,
        RuntimeError,
        ValueError,
        ImportError,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as error:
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


def _audit_inputs(source: Path, cache: Path, blender_bin: str | None):
    from meshforge.geometry.auto_ingest import auto_ingest, auto_ingest_directory

    if source.is_dir():
        ready, summary = auto_ingest_directory(source, cache, blender_path=blender_bin)
        if not summary["total"]:
            raise ValueError(f"no supported meshes in {source}")
    else:
        items = (
            read_manifest(source)
            if source.suffix.lower() == ".jsonl"
            else [AssetRecord(asset_id=source.name, mesh_path=str(source.resolve()))]
        )
        ready, errors = [], []
        for record in items:
            try:
                ready.append(auto_ingest(record, cache, blender_path=blender_bin))
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append({"original_path": record.mesh_path, "error": str(exc)})
        summary = {"total": len(items), "ready": len(ready), "failed": len(errors), "errors": errors}
    # A warm cache has exactly the same content as a cold conversion. Keep the
    # transient hit flag out of recipe fingerprints so a second audit resumes.
    for record in ready:
        if "ingest" in record.extra:
            record.extra["ingest"].pop("cache_hit", None)
    return ready, summary


@app.command()
def audit(
    source: Annotated[Path, typer.Argument(help="Mesh, mesh directory or input JSONL manifest.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs/audit"),
    blender_bin: Annotated[str | None, typer.Option()] = None,
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
    extended: Annotated[bool, typer.Option(help="Include per-face UV Jacobian statistics.")] = False,
) -> None:
    """Convert mixed input formats, then audit geometry and materials."""
    with _command_errors():
        inputs, summary = _audit_inputs(source, output_dir / "ingest_cache", blender_bin)
        step = RecipeStep(op="mesh_audit_v1" if extended else "mesh_audit")
        if extended and blender_bin:
            step.config["blender_path"] = blender_bin
        records = run_recipe(
            Recipe(project="meshforge-audit", pipeline=[step]),
            inputs,
            output_dir=output_dir,
            blender_bin=blender_bin,
            resume=resume,
        )
        _emit_json({
            "assets": len(records), "report": str(output_dir.resolve() / "report.jsonl"),
            "ingest": summary,
        })
        if summary["failed"]:
            raise typer.Exit(1)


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


@app.command("pbr-complete")
def pbr_complete(
    mesh: Path,
    output: Annotated[Path, typer.Option("--output", "-o")],
    reference: Annotated[Path, typer.Option(help="Style reference image.")],
    weights: Annotated[Path, typer.Option(help="Local Hunyuan Paint PBR weights.")],
    dino: Annotated[Path, typer.Option(help="Local DINOv2-giant directory.")],
    seed: int = 0,
    steps: Annotated[int, typer.Option(min=1)] = 15,
    view_size: Annotated[int, typer.Option(min=256, max=512)] = 512,
    texture_size: Annotated[int, typer.Option(min=32, max=2048)] = 768,
):
    """Bake a six-view candidate material to a separate GLB with local CUDA models."""
    with _command_errors():
        from functools import partial

        from PIL import Image

        from meshforge.geometry.pbr_complete import HunyuanPaint, complete_pbr

        if view_size % 64 or output.resolve() == reference.resolve():
            raise ValueError("Use a multiple of 64 for view size and a separate output")
        with Image.open(reference) as image:
            paint = partial(HunyuanPaint(weights, dino), reference=image, seed=seed, steps=steps)
            _emit_json(complete_pbr(
                mesh, output, paint, view_size=view_size, texture_size=texture_size,
            ))


@app.command()
def retopo(
    mesh: Path,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    profile: Annotated[str, typer.Option(help="quad_flow or native_lowpoly")] = "quad_flow",
    target_faces: int = 2000,
    max_hausdorff_ratio: float = 0.05,
    max_self_intersection_ratio: float = 0.001,
    bake_resolution: int = 512,
    backend: str = "CPU",
    blender_bin: str | None = None,
):
    """Rebake a mesh in Blender and retain the source on gate failure."""
    with _command_errors():
        from meshforge.geometry.retopo_v13 import retopologize_asset

        result = retopologize_asset(
            mesh, output_dir, profile=profile, target_faces=target_faces,
            max_hausdorff_ratio=max_hausdorff_ratio,
            max_self_intersection_ratio=max_self_intersection_ratio,
            bake_resolution=bake_resolution, backend=backend, blender_path=blender_bin,
        )
        _emit_json(result)
        if result["status"] != "passed":
            raise typer.Exit(1)


@app.command("stream-dedup")
def stream_dedup(
    vectors: Annotated[Path, typer.Argument(help="Row-aligned DINO embeddings (.npy).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Component labels (.npy).")],
    shapes: Annotated[Path | None, typer.Option(help="Optional Uni3D embeddings (.npy).")] = None,
    threshold: float = 0.96,
    shape_weight: float = 0.5,
    backend: str = "lsh",
    batch_size: int = 512,
    guard: Annotated[bool, typer.Option("--guard", help="Poll NodeHealthGuard during search.")] = False,
):
    """Search approximate neighbours and verify edges by cosine before clustering."""
    with _command_errors():
        import numpy as np

        from meshforge.streaming import ANNVectorDeduplicator, NodeHealthGuard

        if output.suffix != ".npy" or any(
            p and output.resolve() == p.resolve() for p in (vectors, shapes)
        ):
            raise ValueError("Choose a separate .npy output")
        search = ANNVectorDeduplicator(
            threshold, shape_weight=shape_weight, backend=backend, batch_size=batch_size,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        health = NodeHealthGuard(disk_paths=[output.parent]) if guard else None
        labels = search.cluster(
            np.load(vectors, mmap_mode="r", allow_pickle=False),
            np.load(shapes, mmap_mode="r", allow_pickle=False) if shapes else None,
            guard=health,
        )
        with atomic_output(output, mode="wb") as stream:
            np.save(stream, labels, allow_pickle=False)
        _emit_json({
            "output": str(output), "rows": len(labels), "clusters": len(np.unique(labels)),
            "backend": search.backend_used, "candidates": search.candidates,
            "verified_edges": search.verified_edges,
        })


@app.command(
    "eval-gen3d-synth",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def eval_gen3d_synth(ctx: typer.Context):
    """Run or replay the fixed-dose synthetic TRELLIS.2 geometry comparison."""
    with _command_errors():
        from meshforge.eval.gen3d_synth_recipe import main

        main(ctx.args, prog=ctx.command_path)


@app.command("coding-op")
def coding_op(
    mesh: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    rule: Annotated[str | None, typer.Option(help="Expert rule: zero-area or repeated.")] = None,
    spec: Annotated[Path | None, typer.Option(help="Verified operator specification JSON.")] = None,
    negative_control: bool = False,
):
    """Evaluate one shadow repair and leave the original file untouched."""
    with _command_errors():
        from meshforge.coding_ops import (
            SynthesizedOperator,
            SynthesizedOperatorSpec,
            reference_operator,
        )
        from meshforge.coding_ops.cluster_miner import REPEATED, ZERO_AREA

        if (spec is None) == (rule is None):
            raise ValueError("Choose exactly one of --rule or --spec")
        if spec is not None:
            try:
                proposal = SynthesizedOperatorSpec.from_dict(json.loads(spec.read_text()))
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid operator specification") from exc
        else:
            rules = {"zero-area": ZERO_AREA, "repeated": REPEATED}
            if rule not in rules:
                raise ValueError("Expected zero-area or repeated")
            proposal = reference_operator(rules[rule])
        operator = SynthesizedOperator(proposal, output_dir, timeout_s=12, memory_mb=512)
        record = AssetRecord(asset_id=mesh.name, mesh_path=str(mesh.resolve()))
        result = operator.process(record, negative_control=negative_control)
        _emit_json({
            "mode": "shadow",
            "source": record.mesh_path,
            "candidate": result.extra.get("effective_mesh_path"),
            "decision": result.extra["coding_operator"],
        })


@app.command("parametric-family")
def parametric_family(
    blueprint: Annotated[str, typer.Argument(help="Blueprint ID, for example floor_cabinet.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    seed: int = 42,
):
    """Validate an assembly and export three poses, face labels and matched cameras."""
    with _command_errors():
        from dataclasses import asdict

        from meshforge.parametric import (
            BLUEPRINTS,
            export_assembly,
            export_counterfactuals,
            validate_articulated_instance,
        )
        from meshforge.parametric.articulated_family import counterfactual_render_spec

        if blueprint not in BLUEPRINTS:
            raise ValueError("Choose a blueprint from " + ", ".join(BLUEPRINTS))
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("Choose an empty output directory for each assembly")
        program = BLUEPRINTS[blueprint]
        instance = program.build(program.sample_params(seed), seed)
        check = validate_articulated_instance(instance)
        if not check.passed:
            _emit_json({"validation": asdict(check)})
            raise typer.Exit(1)
        rig = counterfactual_render_spec(instance)
        manifest = export_assembly(instance, output_dir)
        poses = export_counterfactuals(instance, output_dir / "poses")
        cameras = output_dir / "rig.json"
        with atomic_output(cameras) as stream:
            json.dump(rig, stream, allow_nan=False)
        _emit_json({
            "manifest": str(manifest), "rig": str(cameras), "validation": asdict(check),
            "poses": {name: str(path) for name, path in poses.items()},
        })


@app.command("recipe-search")
def recipe_search(
    study: Annotated[Path, typer.Argument(help="JSON splits and pinned feature descriptors.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    cache: Annotated[Path | None, typer.Option(help="Directory of four-view .pt bundles.")] = None,
    checkpoint: Annotated[Path | None, typer.Option(help="Optional local Qwen checkpoint.")] = None,
    device: str = "cpu",
    replay: Annotated[str | None, typer.Option(help="Verify a journal against its history SHA-256.")] = None,
):
    """Search data mixtures on frozen features or replay a locked decision offline."""
    with _command_errors():
        from meshforge.curation.feature_search import run_feature_search

        try:
            result = run_feature_search(
                json.loads(study.read_text()), cache or study.parent, output_dir,
                device=device, checkpoint=checkpoint, replay=replay,
            )
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid study or feature format: {exc}") from exc
        _emit_json(result)


def _ad_rows(path: Path):
    """Read one JSON object, an array, or a stream of JSONL records."""
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in stream if line.strip())
        else:
            data = json.load(stream)
            rows = data if isinstance(data, list) else [data]
        for row in rows:
            if not isinstance(row, dict) or not row:
                raise ValueError("Expected nonempty JSON objects")
            yield row


@app.command("ad-gs-audit")
def ad_gs_audit(
    asset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    conventions: Annotated[Path, typer.Option(help="GaussianConventions JSON.", exists=True)],
    track: Annotated[Path | None, typer.Option(help="Ordered states in JSON or JSONL.")] = None,
    repair_output: Annotated[Path | None, typer.Option(help="New .ply or .splat.")] = None,
    target_lwh_m: Annotated[
        tuple[float, float, float] | None, typer.Option(help="Verified length, width and height.")
    ] = None,
):
    """Audit a metric Gaussian asset. Write a separate repair only if every gate passes."""
    with _command_errors():
        from dataclasses import asdict
        from tempfile import TemporaryDirectory

        from meshforge.ad_gs import (
            GaussianConventions,
            audit_dynamic_gs_track,
            audit_gaussian_asset,
            read_gaussian_asset,
            repair_gaussian_asset,
            write_gaussian_asset,
        )

        if target_lwh_m is not None and repair_output is None:
            raise ValueError("--target-lwh-m requires --repair-output")
        spec = json.loads(conventions.read_text())
        try:
            schema = GaussianConventions(**spec)
        except TypeError as exc:
            raise ValueError("Expected all five GaussianConventions fields") from exc
        cloud = read_gaussian_asset(asset, schema, strict=False)
        audit = audit_gaussian_asset(cloud)
        report = {"audit": asdict(audit)}
        if track is not None:
            report["track"] = asdict(audit_dynamic_gs_track(audit, _ad_rows(track)))
        if repair_output is not None:
            if repair_output.exists() or repair_output.is_symlink():
                raise ValueError("Choose a new repair output to preserve the source")
            repair = repair_gaussian_asset(cloud, target_lwh_m=target_lwh_m)
            report["repair"] = {
                "after": asdict(repair.after),
                "transform": repair.transform.tolist(),
                "volume_ratio": repair.volume_ratio,
                "alpha_iou": repair.alpha_iou,
                "rollback_reasons": repair.rollback_reasons,
            }
            if repair.rolled_back:
                _emit_json(report)
                raise typer.Exit(1)
            repair_output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=repair_output.parent) as tmp:
                staged = Path(tmp) / repair_output.name
                write_gaussian_asset(staged, repair.asset)
                os.link(staged, repair_output)
            report["output"] = str(repair_output)
        _emit_json(report)


@app.command("ad-cornercase")
def ad_cornercase(
    sequence: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    family: Annotated[str, typer.Argument(help="Procedural hazard ID, for example fallen_tire.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    distance_m: float | None = None,
    lateral_offset_m: float = 0.0,
    frames: Annotated[int | None, typer.Option(min=1, help="Use the first N ticks.")] = None,
    follow_ego_path: bool = False,
    seed: int = 0,
    light_manifest: Annotated[Path | None, typer.Option(help="Enable Blender rendering.")] = None,
    light_id: str = "wasteland_clouds",
):
    """Place a hazard and export layouts and occupancy, optionally with Cycles passes."""
    with _command_errors():
        from meshforge.ad_cornercase import (
            CornerCaseRenderer,
            export_conditioning,
            inject_cornercase_into_sequence,
        )
        from meshforge.sequence import SequenceRecord

        clip = SequenceRecord.from_jsonl(sequence.read_text())
        times = sorted({c.timestamp_ns for c in clip.cameras})
        if frames is not None and frames > len(times):
            raise ValueError("Requested more ticks than available")
        shot = inject_cornercase_into_sequence(
            clip,
            family,
            distance_m=distance_m,
            lateral_offset_m=lateral_offset_m,
            follow_ego_path=follow_ego_path,
            seed=seed,
            window_timestamps_ns=times[:frames],
        )
        if light_manifest is None:
            output = export_conditioning(shot, output_dir)
        else:
            with CornerCaseRenderer(
                output_dir,
                light_manifest=light_manifest,
                light_id=light_id,
            ) as renderer:
                output = renderer.render(shot)
        _emit_json(
            {
                "manifest": str(output / "manifest.json"),
                "family": family,
                "distance_m": shot.distance_m,
                "ground_residual_m": shot.ground_residual_m,
                "frames": len(shot.frames),
                "views": sum(len(f.cameras) for f in shot.frames),
            }
        )


@app.command("ad-closedloop")
def ad_closedloop(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    replicates: Annotated[int, typer.Option(min=1)] = 1000,
    seed: Annotated[int, typer.Option(min=0)] = 41,
    delayed_only: bool = False,
    steps: Annotated[
        bool, typer.Option(help="Score one episode of observed post-step states.")
    ] = False,
):
    """Bootstrap scored A/B drive pairs, or summarize a realized episode with --steps."""
    with _command_errors():
        from meshforge.ad_closedloop import episode_metrics, paired_bootstrap

        try:
            rows = _ad_rows(source)
            if steps:
                if delayed_only:
                    raise ValueError("--delayed-only requires paired replay")
                _emit_json(episode_metrics(rows))
                return
            pairs = (pair for row in rows for pair in row.get("pairs", [row]))
            if delayed_only:
                pairs = (row for row in pairs if row["delta_t_vis_ms"] > 0)
            _emit_json(paired_bootstrap(pairs, replicates=replicates, seed=seed))
        except (TypeError, AttributeError) as exc:
            raise ValueError("Invalid replay record") from exc


def _ad_rgb_frames(clip, index: Path, samples):
    import numpy as np
    from PIL import Image

    grid = {(c.sensor_id, c.timestamp_ns) for c in clip.cameras}
    for row in samples:
        key = row["sensor_id"], row["timestamp_ns"]
        if key not in grid:
            raise ValueError("Repeated or unknown RGB camera and timestamp")
        grid.remove(key)
        with Image.open(index.parent / row["path"]) as image:
            yield key[0], key[1], np.asarray(image.convert("RGB"))


@app.command("ad-worldmodel-qc")
def ad_worldmodel_qc(
    source: Annotated[Path, typer.Argument(exists=True, help="Sequence JSON, JSONL or directory.")],
    budget: Annotated[int | None, typer.Option(min=0)] = None,
    max_per_drive: Annotated[int, typer.Option(min=1)] = 1,
    validation_fraction: Annotated[float, typer.Option(min=0, max=1)] = 0.2,
    rgb_index: Annotated[
        Path | None, typer.Option(help="Optional sampled RGB index JSONL.")
    ] = None,
):
    """Audit multi-view geometry and motion and build a drive-isolated clip recipe."""
    with _command_errors():
        from collections import defaultdict
        from dataclasses import asdict

        from meshforge.ad_worldmodel import audit_multiview_clip, build_worldmodel_recipe
        from meshforge.sequence import SequenceRecord

        images = defaultdict(list)
        audits = []
        try:
            if rgb_index is not None:
                for sample in _ad_rows(rgb_index):
                    images[sample["clip_id"]].append(sample)
            paths = sorted(source.glob("*.json")) if source.is_dir() else [source]
            for path in paths:
                for row in _ad_rows(path):
                    clip = SequenceRecord.from_dict(row)
                    rgb = None
                    if rgb_index is not None:
                        rgb = _ad_rgb_frames(clip, rgb_index, images.pop(clip.sequence_id, []))
                    audits.append(audit_multiview_clip(clip, rgb_frames=rgb))
        except TypeError as exc:
            raise ValueError("Invalid clip or RGB index") from exc
        if not audits or images:
            raise ValueError("Expected clips and matching RGB index entries")
        recipe = build_worldmodel_recipe(
            audits,
            budget=budget,
            max_per_drive=max_per_drive,
            validation_fraction=validation_fraction,
        )
        _emit_json(
            {
                "audits": [{**asdict(a), "issues": a.issues, "passed": a.passed} for a in audits],
                "funnel": recipe.funnel,
                "entries": [asdict(e) for e in recipe.entries],
                "strata": [{"stratum": k, "count": v} for k, v in sorted(recipe.strata.items())],
            }
        )


@app.command("dynamic4d-export")
def dynamic4d_export(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Embedded GLB.")],
    rights: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="RightsRecord JSON.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="New bundle directory.")],
    frames: Annotated[int, typer.Option(min=2)] = 16,
    fps: float = 12.0,
    start_s: float = 0.0,
    loop: bool = False,
    keep_scale: Annotated[bool, typer.Option(help="Keep source scale when grounding.")] = False,
    views: Annotated[int, typer.Option(min=1)] = 4,
    resolution: Annotated[int, typer.Option(min=8)] = 288,
    points: Annotated[int, typer.Option(min=1)] = 2048,
    seed: Annotated[int, typer.Option(min=0)] = 0,
    samples: Annotated[int, typer.Option(min=1)] = 16,
    backend: Annotated[str, typer.Option(help="CPU or OPTIX.")] = "CPU",
    blender_bin: str | None = None,
):
    """Audit and clean an animated GLB, then export synchronized tracks, masks and flow."""
    with _command_errors():
        from meshforge.dynamic4d import asset_pipeline as assets
        from meshforge.sequence import RightsRecord
        from meshforge.sequence.sanitizer_v11 import public_record_allowed

        record = RightsRecord.from_dict(json.loads(rights.read_bytes()))
        if not public_record_allowed({"rights": record.to_dict()}):
            raise ValueError("Explicit public export rights with a supported license are required")
        if output.exists():
            raise FileExistsError(output)
        if backend.upper() not in {"CPU", "OPTIX"}:
            raise ValueError("Choose CPU or OPTIX")
        blender = blender_bin or os.environ.get("BLENDER_EXECUTABLE") or "blender"
        asset = assets.load_animated_glb(
            source,
            frame_count=frames,
            fps=fps,
            start_s=start_s,
            loop=loop,
            rights=record,
            blender_path=blender,
        )
        before = assets.audit_dynamic_4d_asset(asset)
        cleaned = assets.clean_dynamic_4d_asset(asset, target_size_m=None if keep_scale else 1.0)
        after = assets.audit_dynamic_4d_asset(cleaned)
        bundle = assets.export_dynamic_4d_bundle(
            cleaned,
            output,
            views=views,
            resolution=resolution,
            points=points,
            seed=seed,
            samples=samples,
            backend=backend.upper(),
            blender_path=blender,
        )
        _emit_json(
            {
                "manifest": str(bundle.manifest),
                "source_flags": before.flags,
                "cleaned_flags": after.flags,
                "smoothed_frames": cleaned.smoothed_frames,
                "rolled_back": cleaned.rolled_back,
                "reprojection_p95_px": bundle.reprojection_p95_px,
                "conservation_max_m": bundle.conservation_max_m,
                "optical_flow_max_px": bundle.optical_flow_max_px,
            }
        )


@app.command("scene4d-gen")
def scene4d_gen(
    archetype: Annotated[str, typer.Argument(help="Scene name from scene_factory.ARCHETYPES.")],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="New directory or blueprint file.")
    ],
    blueprint: Annotated[
        bool, typer.Option(help="Write a JSON plan without running Blender.")
    ] = False,
    seed: Annotated[int, typer.Option(min=0)] = 0,
    frames: Annotated[int, typer.Option(min=3)] = 16,
    fps: Annotated[int, typer.Option(min=1, help="Must divide 480 Hz.")] = 5,
    rig: Annotated[str | None, typer.Option(help="orbit, chase or vehicle_3cam.")] = None,
    width: Annotated[int, typer.Option(min=16)] = 512,
    height: Annotated[int, typer.Option(min=16)] = 288,
    samples: Annotated[int, typer.Option(min=1)] = 12,
    hdri: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    gpu: Annotated[int | None, typer.Option(min=0, help="OptiX device. Omit for CPU.")] = None,
    blender_bin: str | None = None,
):
    """Generate a metric embodied or road scene with Bullet and Cycles."""
    with _command_errors():
        from meshforge.dynamic4d import scene_factory as scenes

        if output.exists():
            raise FileExistsError(output)
        if archetype not in scenes.ARCHETYPES:
            raise ValueError("Choose one of " + ", ".join(scenes.ARCHETYPES))
        scene = scenes.build_scene(
            archetype, seed, frames=frames, fps=fps, rig=rig, resolution=(width, height)
        )
        if blueprint:
            if gpu is not None or hdri is not None or blender_bin is not None:
                raise ValueError("Rendering options cannot be used with --blueprint")
            with atomic_output(output) as stream:
                json.dump(scene.to_dict(), stream, allow_nan=False, indent=2)
            _emit_json({"blueprint": str(output), "domain": scene.domain, "simulated": False})
            return
        blender = blender_bin or os.environ.get("BLENDER_EXECUTABLE") or "blender"
        _emit_json(
            scenes.export_scene(
                scene,
                output,
                blender=blender,
                gpu=gpu,
                samples=samples,
                hdri_path=hdri,
            )
        )


def _replay_4d(source: Path, output: Path | None, rebuild):
    """Check the recomputed bytes before publishing a copy or printing a digest."""
    import hashlib

    if output and output.resolve() == source.resolve():
        raise ValueError("Choose a separate output to preserve the ledger")
    try:
        data = rebuild(source)
    except (TypeError, AttributeError, IndexError, KeyError) as exc:
        raise ValueError("Invalid 4D ledger") from exc
    if data != source.read_bytes():
        raise ValueError("Offline replay differs from ledger")
    if output:
        with atomic_output(output, mode="wb") as stream:
            stream.write(data)
    doc = json.loads(data)
    _emit_json(
        {
            "sha256": hashlib.sha256(data).hexdigest(),
            "summary": doc["summary"]["paired"] if "summary" in doc else doc["protocol"]["counts"],
        }
    )


@app.command("meta-eval-4d")
def meta_eval_4d(
    replay: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    cdd: Path | None = None,
    models: Path | None = None,
    volumes: Annotated[
        tuple[Path, Path] | None, typer.Option(help="Temporary and work volumes.")
    ] = None,
):
    """Replay a 4D judge calibration offline or score local data and weights on one GPU."""
    with _command_errors():
        from meshforge.dynamic4d import meta_eval_4d as judges

        if replay:
            if cdd or models or volumes:
                raise ValueError("Use --replay alone or with --output")
            _replay_4d(replay, output, judges.replay)
            return
        if not (cdd and models and volumes and output):
            raise ValueError("Supply --replay or --cdd, --models, --volumes and --output")
        data = judges.public_metrics(judges.run_inference(cdd, models, list(volumes)))
        with atomic_output(output, mode="wb") as stream:
            stream.write(data)


@app.command("recipe4d-eval")
def recipe4d_eval(
    replay: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    renders: Path | None = None,
    source: Path | None = None,
    model: Path | None = None,
):
    """Replay paired 4D recipe intervals offline or fit all training arms on one GPU."""
    with _command_errors():
        from meshforge.dynamic4d import downstream_recipe_4d as study

        if replay:
            if renders or source or model:
                raise ValueError("Use --replay alone or with --output")
            _replay_4d(replay, output, lambda path: study.replay(json.loads(path.read_bytes())))
            return
        if not (renders and source and model and output):
            raise ValueError("Supply --replay or --renders, --source, --model and --output")
        study.train(renders, source, model, output)


@contextmanager
def _audit_json(source: Path):
    """Keep input schema errors inside the CLI error boundary."""
    with _command_errors():
        data = json.loads(source.read_bytes())
        try:
            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object")
            yield data
        except (TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError(f"Invalid audit input: {exc}") from exc


@app.command("wild4d-admit")
def wild4d_admit(source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]):
    """Label a clip and its tracks from ClipEvidence JSON without discarding observations."""
    import numpy as np

    from meshforge.wild4d import ClipEvidence, ScaleAnchor, assess_clip

    with _audit_json(source) as doc:
        clip_id = doc.pop("clip_id")
        anchor = doc.pop("anchor", None)
        evidence = ClipEvidence(
            clip_id=clip_id,
            anchor=ScaleAnchor(**anchor) if anchor is not None else None,
            **{k: np.asarray(v) for k, v in doc.items() if v is not None},
        )
        result = assess_clip(evidence)
        _emit_json(
            {
                "clip_id": clip_id,
                "clip": asdict(result.clip),
                "tracks": [asdict(track) for track in result.tracks],
                "salvage_potential": result.salvage_potential,
            }
        )


@app.command("calib-revise")
def calib_revise(source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]):
    """Audit static correspondences against a reserved camera and maneuver frames in JSON."""
    import numpy as np

    from meshforge import calibration as cal

    with _audit_json(source) as doc:
        cameras = {}
        for name, camera in doc["cameras"].items():
            camera["lens"] = cal.CameraModel(**camera["lens"])
            camera["ego_from_camera"] = np.asarray(camera["ego_from_camera"], dtype=float)
            if camera.get("rectified") is not None:
                camera["rectified"] = cal.CameraModel(**camera["rectified"])
            if "readout" in camera:
                camera["readout"] = cal.Readout(**camera["readout"])
            cameras[name] = cal.CameraCalibration(**camera)
        result = cal.diagnose_and_revise_calibration(
            [cal.StaticFrame(**frame) for frame in doc["frames"]],
            cameras,
            cal.EgoTrajectory(**doc["trajectory"]),
            holdout_camera=doc["holdout_camera"],
            radar=[cal.RadarTargets(**group) for group in doc.get("radar", [])],
        )
        _emit_json(asdict(result))


@app.command("lineage-guard")
def lineage_guard(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    top_k: Annotated[int, typer.Option(min=1)] = 3,
    search: Annotated[str, typer.Option(help="Candidate search: exact or ann.")] = "exact",
):
    """Check train and evaluation records in JSON for cross-split derivatives."""
    from meshforge.governance import CrossModalContaminationGuard, CrossModalRecord

    with _audit_json(source) as doc:
        train = [CrossModalRecord(**item) for item in doc["train"]]
        evaluation = [CrossModalRecord(**item) for item in doc["evaluation"]]
        if not train or not evaluation:
            raise ValueError("Both splits need records")
        guard = CrossModalContaminationGuard(top_k=top_k)
        decisions = [asdict(d) for d in guard.scan(train, evaluation, search=search)]
        _emit_json({"counts": Counter(d["action"] for d in decisions), "candidates": decisions})


@app.command("collapse-forecast")
def collapse_forecast(source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]):
    """Test 100- and 300-step recipe rankings against 1,000-step F@2% from JSON cells."""
    from meshforge.collapse import forecast_recipes

    with _audit_json(source) as doc:
        _emit_json(forecast_recipes(doc["cells"]))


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
