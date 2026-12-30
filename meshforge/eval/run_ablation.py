"""Run both tasks with `python -m meshforge.eval.run_ablation final_records.jsonl`.

Raw renders may be supplied in `extra.raw_render` (a RenderBundle), or in an
original manifest passed via `--raw-records`. The cluster's staged input
manifests are discovered automatically when their snapshot is unambiguous.
Missing passes are rendered with Blender using the original or repaired mesh.
Raw quality gates may be supplied as `extra.raw_score` (a QualityScore).
Relative paths are resolved against each manifest; bundle-relative paths are
also supported. Dense inputs use optical-axis scene-meter depth and signed XYZ
normals. When no camera metadata is present, normals must be camera-space.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from queue import SimpleQueue
from tempfile import mkdtemp
from threading import Lock, local

from meshforge._digest import file_hexdigest
from meshforge.contracts import AssetRecord, AssetSource, QualityScore, RenderBundle, SalvageTier
from meshforge.recipe import atomic_output, read_manifest, validate_asset_ids

from . import GROUPS, Example, TrainConfig


def _label(value: str) -> str:
    return " ".join(value.casefold().split())


def _category(record: AssetRecord) -> str:
    if record.annotation is None:
        return "unknown"
    return _label(record.annotation.category) or "unknown"


def _caption(record: AssetRecord) -> str:
    annotation = record.annotation
    if annotation is None:
        return ""
    caption = annotation.short_caption.strip() or annotation.detailed_caption.strip()
    if caption or record.source != AssetSource.GAP_SYNTH or _category(record) == "unknown":
        return caption
    return " ".join([*annotation.materials[:1], annotation.category]).strip()


def _accepted(record: AssetRecord) -> bool:
    return bool(
        record.score
        and record.score.accepted
        and not record.score.reject_reasons
        and not (record.alignment and record.alignment.is_duplicate)
    )


def _curated(record: AssetRecord) -> bool:
    if not _accepted(record):
        return False
    if record.source == AssetSource.GAP_SYNTH or record.repair is None:
        return True
    repair = record.repair
    if repair.tier_applied == SalvageTier.PASS_CLEAN:
        return True
    return (
        repair.salvage_success
        and repair.textures_preserved
        and repair.tier_applied in (SalvageTier.L1_FIXED, SalvageTier.L2_SALVAGED)
    )


def _clean_test_candidate(record: AssetRecord, min_score: float) -> bool:
    if record.source == AssetSource.GAP_SYNTH or not _curated(record):
        return False
    audit = (record.repair.post_audit if record.repair else None) or record.audit
    annotation = record.annotation
    return bool(
        record.score.overall_score >= min_score
        and _caption(record)
        and annotation.orientation_ok
        and not annotation.has_clutter_or_floor
        and audit
        and audit.loadable
        and audit.face_count > 0
        and audit.flipped_normal_ratio == 0
        and audit.degenerate_face_ratio == 0
        and audit.non_manifold_edge_ratio <= 0.02
        and audit.self_intersection_ratio <= 0.05
        and audit.recommended_tier in (SalvageTier.PASS_CLEAN, SalvageTier.L2_SALVAGED)
        and not set(audit.defects).intersection(
            {
                "wrong_orientation",
                "clutter_floor",
                "floating_parts",
                "missing_material",
                "empty_surface",
                "deformed_mesh",
                "self_intersection_unchecked",
            }
        )
    )


def _original_unchanged(record: AssetRecord) -> bool:
    return record.source == AssetSource.REAL_RAW and (
        record.repair is None
        or (record.repair.tier_applied == SalvageTier.PASS_CLEAN and not record.repair.actions)
    )


def _drop_eligible(record: AssetRecord, original: AssetRecord | None, min_quality: float) -> bool:
    raw_score = record.extra.get("raw_score")
    if raw_score is not None:
        score = QualityScore.model_validate(raw_score)
        return score.accepted and not score.reject_reasons
    if original and original.score is not None:
        return _accepted(original)
    if _original_unchanged(record) and record.score:
        return _accepted(record)

    # Use pre-repair evidence where no raw quality score was persisted. Scene scale
    # alone does not disqualify a raw mesh in the drop-only baseline.
    from meshforge.ops.score import _geometry_score

    audit = (
        (original.repair.pre_audit if original and original.repair else None)
        or (original.audit if original else None)
        or (record.repair.pre_audit if record.repair else None)
        or record.audit
    )
    annotation = (original.annotation if original else None) or (
        record.annotation if record.source == AssetSource.REAL_RAW else None
    )
    return bool(
        audit
        and audit.loadable
        and audit.face_count > 0
        and audit.recommended_tier in (SalvageTier.PASS_CLEAN, SalvageTier.L1_FIXED)
        and _geometry_score(audit) >= min_quality
        and not set(audit.defects).difference({"non_canonical_bounds", "open_boundary"})
        and annotation
        and annotation.orientation_ok
        and not annotation.has_clutter_or_floor
    )


def _resolve(path: str, root: Path, bundle_dir: Path | None = None) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate.resolve())
    options = [root / candidate]
    if bundle_dir is not None:
        options.append(bundle_dir / candidate)
    # Legacy recipes can publish paths relative to the invocation directory.
    options.append(candidate)
    return str(next((item for item in options if item.exists()), options[0]).resolve())


def _resolve_bundle(bundle: RenderBundle, root: Path) -> RenderBundle:
    directory = Path(_resolve(bundle.output_dir, root))
    updates = {"output_dir": str(directory)}
    for field in ("rgb_paths", "depth_paths", "normal_paths", "mask_paths"):
        updates[field] = [_resolve(path, root, directory) for path in getattr(bundle, field)]
    if bundle.cameras_json_path:
        updates["cameras_json_path"] = _resolve(bundle.cameras_json_path, root, directory)
    return bundle.model_copy(update=updates)


def _load(path: Path) -> list[AssetRecord]:
    root = path.resolve().parent
    records = read_manifest(path)
    for record in records:
        if record.render:
            record.render = _resolve_bundle(record.render, root)
        if record.repair and record.repair.repaired_mesh_path:
            record.repair.repaired_mesh_path = _resolve(record.repair.repaired_mesh_path, root)
        if record.extra.get("raw_render") is not None:
            bundle = RenderBundle.model_validate(record.extra["raw_render"])
            record.extra["raw_render"] = _resolve_bundle(bundle, root).model_dump(mode="json")
        if record.extra.get("original_mesh_path"):
            record.extra["original_mesh_path"] = _resolve(record.extra["original_mesh_path"], root)
    return records


def _raw_mesh(record: AssetRecord, original: AssetRecord | None) -> str:
    return (
        (original.mesh_path if original else "")
        or record.extra.get("original_mesh_path")
        or (record.mesh_path if record.source == AssetSource.REAL_RAW else "")
    )


def _model_label(checkpoint: str) -> str:
    path = Path(checkpoint)
    return path.name if path.is_dir() or path.is_absolute() else checkpoint


def _raw_render(record: AssetRecord, original: AssetRecord | None) -> RenderBundle | None:
    if record.extra.get("raw_render") is not None:
        return RenderBundle.model_validate(record.extra["raw_render"])
    if original and original.render:
        return original.render
    return record.render if _original_unchanged(record) else None


def _file_digest(path: str, cache: dict[Path, str]) -> str | None:
    if not path:
        return None
    mesh = Path(path).resolve()
    # Identical glTF JSON can refer to different relative external files.
    if mesh.suffix.lower() not in {".glb", ".blend"} or not mesh.is_file():
        return None
    if mesh not in cache:
        with mesh.open("rb") as stream:
            cache[mesh] = file_hexdigest(stream)
    return cache[mesh]


def _identity_groups(
    records: list[AssetRecord],
    originals: dict[str, AssetRecord],
) -> dict[str, str]:
    """Cluster shared source identities, dedup links, render paths and exact mesh copies."""
    parents: dict[tuple[str, str], tuple[str, str]] = {}
    digests: dict[Path, str] = {}

    def root(token: tuple[str, str]) -> tuple[str, str]:
        while token in parents:
            parent = parents[token]
            if parent in parents:
                parents[token] = parents[parent]
            token = parent
        return token

    for record in [*records, *originals.values()]:
        tokens = [("asset", record.asset_id)]
        if record.alignment and record.alignment.duplicate_of:
            tokens.append(("asset", record.alignment.duplicate_of))
        for field in ("original_asset_id", "source_asset_id", "parent_asset_id"):
            if record.extra.get(field):
                tokens.append(("asset", str(record.extra[field])))
        for field in ("source_uid", "duplicate_cluster_id", "geometry_sha256"):
            if record.extra.get(field):
                tokens.append((field, str(record.extra[field])))
        paths = [record.mesh_path, record.extra.get("original_mesh_path")]
        if record.repair:
            paths.append(record.repair.repaired_mesh_path)
        for path in filter(None, paths):
            mesh = Path(path).resolve()
            if not mesh.is_dir():
                tokens.append(("mesh", str(mesh)))
            if digest := _file_digest(path, digests):
                tokens.append(("mesh_sha256", digest))
        for bundle in (record.render, _raw_render(record, None)):
            if bundle:
                tokens.extend(("rgb", str(Path(path).resolve())) for path in bundle.rgb_paths)
        roots = sorted({root(token) for token in tokens})
        for token in roots[1:]:
            parents[token] = roots[0]
    return {
        record.asset_id: repr(root(("asset", record.asset_id)))
        for record in [*records, *originals.values()]
    }


@dataclass(frozen=True)
class Split:
    groups: dict[str, list[AssetRecord]]
    test: list[AssetRecord]
    long_tail: set[str]
    excluded_ids: set[str]
    real_train_category_counts: dict[str, int]


def split_records(
    records: list[AssetRecord],
    *,
    originals: dict[str, AssetRecord] | None = None,
    seed: int = 42,
    test_fraction: float = 0.2,
    min_test_score: float = 0.75,
    tail_max_count: int = 10,
    drop_min_geometry: float = 0.8,
    held_out_records: list[AssetRecord] | None = None,
) -> Split:
    if not 0 < test_fraction < 1 or not 0 <= min_test_score <= 1 or tail_max_count < 0:
        raise ValueError("Invalid test fraction, quality threshold or long-tail count")
    if not 0 <= drop_min_geometry <= 1:
        raise ValueError("Drop-only geometry threshold must be between zero and one")
    population = records if held_out_records is None else [*records, *held_out_records]
    validate_asset_ids(population)
    originals = originals or {}
    identity = _identity_groups(population, originals)
    final_ids = {record.asset_id for record in records}
    raw_only = [record for asset_id, record in originals.items() if asset_id not in final_ids]
    real = [record for record in [*records, *raw_only] if record.source != AssetSource.GAP_SYNTH]
    drop = [
        record
        for record in real
        if _drop_eligible(record, originals.get(record.asset_id), drop_min_geometry)
    ]

    def key(record: AssetRecord) -> bytes:
        return hashlib.sha256(f"{seed}:{record.asset_id}".encode()).digest()

    eligible: dict[str, AssetRecord] = {}
    candidates = records if held_out_records is None else held_out_records
    for record in sorted(candidates, key=key):
        if _clean_test_candidate(record, min_test_score):
            eligible.setdefault(identity[record.asset_id], record)
        elif held_out_records is not None:
            raise ValueError(
                f"Explicit held-out asset {record.asset_id!r} failed the clean test gate"
            )
    drop_groups = {identity[record.asset_id] for record in drop}
    categories = Counter(_category(record) for record in eligible.values())
    by_category = defaultdict(list)
    for group, record in eligible.items():
        by_category[_category(record)].append((group, record))
    # Interleave categories so a small test fraction still represents rarer categories.
    order = {
        category: index
        for index, category in enumerate(
            sorted(by_category, key=lambda category: (categories[category], category))
        )
    }
    interleaved = sorted(
        (index, order[category], group, record)
        for category, candidates in by_category.items()
        for index, (group, record) in enumerate(candidates)
    )
    held_groups = set()
    test = []
    desired = (
        max(2, math.ceil(len(eligible) * test_fraction))
        if held_out_records is None
        else len(eligible)
    )
    for _, _, group, record in interleaved:
        if (
            held_out_records is None
            and group in drop_groups
            and len(drop_groups - held_groups) <= 2
        ):
            continue
        held_groups.add(group)
        test.append(record)
        if len(test) == desired:
            break
    if len(test) < 2:
        raise ValueError(
            "Need two independent clean test assets while preserving the drop-only arm"
        )
    excluded = {asset_id for asset_id, group in identity.items() if group in held_groups}
    curated = [
        record
        for record in records
        if record.asset_id not in excluded
        and record.source != AssetSource.GAP_SYNTH
        and _curated(record)
    ]
    synthetic = [
        record
        for record in records
        if record.asset_id not in excluded
        and record.source == AssetSource.GAP_SYNTH
        and _curated(record)
    ]
    histogram = Counter(_category(record) for record in curated)
    long_tail = {
        record.asset_id
        for record in test
        if _category(record) != "unknown" and histogram[_category(record)] <= tail_max_count
    }
    return Split(
        groups={
            "raw": sorted((r for r in real if r.asset_id not in excluded), key=key),
            "drop_only": sorted((r for r in drop if r.asset_id not in excluded), key=key),
            "curated_salvaged": sorted(curated, key=key),
            "meshforge_full": sorted([*curated, *synthetic], key=key),
        },
        test=sorted(test, key=lambda record: record.asset_id),
        long_tail=long_tail,
        excluded_ids=excluded,
        real_train_category_counts=dict(sorted(histogram.items())),
    )


def _load_originals(path: Path, explicit: Path | None) -> tuple[dict[str, AssetRecord], str]:
    if explicit:
        return {record.asset_id: record for record in _load(explicit)}, "explicit_raw_manifest"
    for name in ("annotated_records.jsonl", "stage_a_records.jsonl"):
        staged = path.parent / name
        if staged.is_file() and staged.resolve() != path.resolve():
            return {
                record.asset_id: (
                    record
                    if _original_unchanged(record)
                    else record.model_copy(update={"render": None, "score": None})
                )
                for record in _load(staged)
                if record.source == AssetSource.REAL_RAW
            }, name
    snapshots = sorted((path.parent / ".inputs").glob("*/shard-*.jsonl"))
    if len({shard.parent for shard in snapshots}) == 1:
        return {
            record.asset_id: record for shard in snapshots for record in _load(shard)
        }, "cluster_input_snapshot"
    return {}, "final_record_provenance"


def _has_rgb(bundle: RenderBundle | None) -> bool:
    return bool(bundle and bundle.rgb_paths and all(Path(p).is_file() for p in bundle.rgb_paths))


def _has_dense(bundle: RenderBundle | None) -> bool:
    if not _has_rgb(bundle):
        return False
    count = len(bundle.rgb_paths)
    passes = [bundle.depth_paths, bundle.normal_paths]
    if bundle.mask_paths:
        passes.append(bundle.mask_paths)
    return all(
        len(paths) == count and all(Path(path).is_file() for path in paths) for paths in passes
    ) and (not bundle.cameras_json_path or Path(bundle.cameras_json_path).is_file())


# The production dense renderer uses the same optical depth and normal conventions for both
# glTF and the native Blender scenes emitted by L2 repair and synthesis.
_NATIVE_RENDER = """
import json
import runpy
import sys
from pathlib import Path
import bpy

worker_path, mesh, output, serialized = sys.argv[sys.argv.index("--") + 1:]
worker = runpy.run_path(worker_path)
bpy.ops.wm.open_mainfile(filepath=mesh, load_ui=False, use_scripts=False)
render = worker["_render"]
studio_lighting = worker["_lighting"]

def lighting(scene, center, radius, config):
    world = scene.world
    if (world and world.use_nodes and any(
        node.type == "TEX_ENVIRONMENT" and node.image for node in world.node_tree.nodes
    )):
        return "hdri"
    return studio_lighting(scene, center, radius, config)

render.__globals__["_lighting"] = lighting
result = render(Path(output), json.loads(serialized))
Path(output, "native_render.json").write_text(json.dumps(result), encoding="utf-8")
"""


class BlenderFallback:
    """Render missing dense bundles in a separate output tree."""

    def __init__(
        self,
        output_dir: Path,
        stack: ExitStack,
        *,
        blender: str | None,
        backend: str,
        samples: int,
        min_views: int,
        size: int | None = None,
        gpu_ids: list[int] | None = None,
        workers_per_gpu: int = 1,
        timeout: int = 600,
    ) -> None:
        self.output_dir = output_dir
        self.stack = stack
        self.blender = blender or os.environ.get("BLENDER_EXECUTABLE", "blender")
        self.backend = backend
        self.samples = samples
        self.min_views = min_views
        self.size = size
        self.timeout = timeout
        self.threads = local()
        self.lock = Lock()
        self.slots = SimpleQueue()
        if gpu_ids:
            from meshforge.ops.render_pool import _gpu_slots

            for pci in _gpu_slots(
                {
                    "backend": backend,
                    "gpu_ids": gpu_ids,
                    "num_gpus": len(gpu_ids),
                    "workers_per_gpu": workers_per_gpu,
                }
            ):
                self.slots.put(pci)
        else:
            for _ in range(workers_per_gpu):
                self.slots.put(None)
        self.render_count = 0

    def __call__(
        self,
        asset_id: str,
        mesh: str,
        template: RenderBundle | None,
    ) -> RenderBundle:
        path = Path(mesh)
        if not mesh or not path.is_file():
            raise ValueError(
                f"Missing original or repaired mesh for {asset_id!r}. Supply the original "
                "manifest using --raw-records or provide paired renders in extra.raw_render."
            )
        views = (
            self.min_views
            if self.size
            else max(
                self.min_views,
                len(template.rgb_paths) if template else 0,
            )
        )
        options = {
            "backend": self.backend,
            "samples": self.samples,
            "num_views": views,
            "resolution": [self.size, self.size]
            if self.size
            else (template.resolution if template else [224, 224]),
            "export_depth": True,
            "export_normal": True,
            "export_mask": True,
            "save_contact_sheet": False,
        }
        stat = path.stat()
        cache_key = json.dumps([str(path), stat.st_size, stat.st_mtime_ns, options], sort_keys=True)
        directory = self.output_dir / hashlib.sha256(cache_key.encode()).hexdigest()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            metadata = directory / "render.json"
            if metadata.is_file():
                cached = RenderBundle.model_validate_json(metadata.read_text(encoding="utf-8"))
                if _has_dense(cached):
                    return cached
            work = Path(mkdtemp(prefix="passes-", dir=directory))
            try:
                render = self._render(asset_id, path, work, options)
                if not _has_dense(render):
                    raise RuntimeError(
                        f"Blender did not produce aligned dense passes for {asset_id!r}"
                    )
                with atomic_output(metadata) as stream:
                    stream.write(render.model_dump_json())
                with self.lock:
                    self.render_count += 1
                return render
            except BaseException:
                shutil.rmtree(work)
                raise

    def _render(self, asset_id: str, path: Path, directory: Path, options: dict) -> RenderBundle:
        from meshforge.ops.render_pool import _WORKER, _BlenderWorker

        if not hasattr(self.threads, "pci"):
            self.threads.pci = self.slots.get_nowait()
        pci = self.threads.pci
        if path.suffix.lower() == ".blend":
            metadata = directory / "native_render.json"
            completed = subprocess.run(
                [
                    self.blender,
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--threads",
                    "4",
                    "--python-exit-code",
                    "1",
                    "--python-expr",
                    _NATIVE_RENDER,
                    "--",
                    str(_WORKER),
                    str(path),
                    str(directory),
                    json.dumps(options),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=dict(os.environ, MESHFORGE_GPU_PCI_BUS_ID=pci) if pci else None,
            )
            if completed.returncode or not metadata.is_file():
                raise RuntimeError(
                    f"Native Blender render failed for {asset_id!r}: "
                    f"{(completed.stdout + completed.stderr)[-2000:]}"
                )
            return RenderBundle.model_validate_json(metadata.read_text(encoding="utf-8"))
        worker = getattr(self.threads, "worker", None)
        if worker is None or worker.process.poll() is not None:
            self.threads.worker = _BlenderWorker(
                {"blender_path": self.blender, "timeout_sec": self.timeout}, pci
            )
            with self.lock:
                self.stack.callback(self.threads.worker.close)
        result = self.threads.worker.request(
            {
                "mode": "render",
                "mesh_path": str(path),
                "output_dir": str(directory),
                "config": options,
            }
        )
        return RenderBundle.model_validate(result["render"])


@dataclass(frozen=True)
class Cohort:
    geometry: list[Example]
    retrieval: list[Example]
    omissions: dict[str, int]


def prepare_cohorts(
    split: Split,
    originals: dict[str, AssetRecord],
    render_missing,
    *,
    workers: int = 1,
    skip_unrenderable_raw: bool = False,
) -> tuple[dict[str, Cohort], Cohort]:
    cache: dict[tuple[str, bool], tuple[Example, Example | None] | None] = {}

    def prepare(record: AssetRecord, raw: bool) -> tuple[Example, Example | None] | None:
        original = originals.get(record.asset_id)
        if raw:
            audit = (
                (original.repair.pre_audit if original and original.repair else None)
                or (original.audit if original else None)
                or (record.repair.pre_audit if record.repair else None)
                or record.audit
            )
            bundle = _raw_render(record, original)
            if (
                not _has_dense(bundle)
                and audit
                and (not audit.loadable or "empty_surface" in audit.defects)
            ):
                return None
            mesh = _raw_mesh(record, original)
            caption = str(record.extra.get("raw_caption") or "").strip()
            caption = caption or (_caption(original) if original else "") or _caption(record)
        else:
            bundle, caption = record.render, _caption(record)
            mesh = (record.repair.repaired_mesh_path if record.repair else None) or record.mesh_path
        dense = bundle
        if not _has_dense(dense):
            try:
                dense = render_missing(record.asset_id, mesh, bundle or record.render)
            except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                if not raw or not skip_unrenderable_raw:
                    raise
                print(f"Skipping raw {record.asset_id!r}: {error}", flush=True)
                return None
        rgb = bundle if _has_rgb(bundle) else dense
        return (
            Example(record.asset_id, dense, caption),
            Example(record.asset_id, rgb, caption) if caption else None,
        )

    def cohort(records: list[AssetRecord], raw: bool) -> Cohort:
        geometry, retrieval = [], []
        omissions: Counter = Counter()
        for record in records:
            sample = cache[record.asset_id, raw]
            if sample is None:
                omissions["unloadable_raw_mesh"] += 1
                continue
            dense, rgb = sample
            geometry.append(dense)
            if rgb is None:
                omissions["missing_retrieval_caption"] += 1
            else:
                retrieval.append(rgb)
        return Cohort(geometry, retrieval, dict(omissions))

    pending = {}
    for name, records in [*split.groups.items(), ("clean_test", split.test)]:
        raw = name in ("raw", "drop_only")
        pending.update(((record.asset_id, raw), record) for record in records)

    def prepare_one(key):
        return prepare(pending[key], key[1])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        cache.update(zip(pending, executor.map(prepare_one, pending), strict=True))
    groups = {name: cohort(split.groups[name], raw=name in ("raw", "drop_only")) for name in GROUPS}
    test = cohort(split.test, raw=False)
    if len(test.geometry) != len(split.test) or len(test.retrieval) != len(split.test):
        raise ValueError("Every clean test asset must be usable in both downstream tasks")
    return groups, test


def _write_results(output: Path, result: dict) -> None:
    def number(value: float | None) -> str:
        return "—" if value is None else f"{value:.4f}"

    geometry_keys = (
        "depth_absrel",
        "depth_delta_1_25",
        "normal_mean_angular_error_deg",
        "normal_below_11_25_deg",
    )
    retrieval_keys = (
        "text_to_3d_r1",
        "text_to_3d_r5",
        "text_to_3d_mean_rank",
        "3d_to_text_r1",
        "3d_to_text_r5",
    )
    test_count = len(result["split"]["test_asset_ids"])
    tail_count = len(result["split"]["long_tail_asset_ids"])
    lines = [
        "# MeshForge downstream ablation",
        "",
        (
            f"Held-out clean assets {test_count}. Long-tail assets {tail_count}. "
            f"Optimizer updates per arm and task {result['training']['steps']}."
        ),
        "",
        "## Metric depth and surface normals",
        "",
        (
            "| Training arm | Train assets | Test subset | AbsRel ↓ | δ < 1.25 ↑ | "
            "Mean angular error (°) ↓ | Normals < 11.25° ↑ |"
        ),
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in GROUPS:
        arm = result["groups"][name]
        for subset, label in (("overall", "All"), ("long_tail", "Long tail")):
            metrics = arm["geometry"][subset]
            cells = [name, str(arm["geometry_train_assets"]), label]
            lines.append(
                "| " + " | ".join([*cells, *(number(metrics[key]) for key in geometry_keys)]) + " |"
            )
    lines.extend(
        [
            "",
            "## Multiview 3D–text retrieval",
            "",
            (
                "| Training arm | Train assets | Text→3D R@1 ↑ | Text→3D R@5 ↑ | "
                "Text→3D mean rank ↓ | 3D→text R@1 ↑ | 3D→text R@5 ↑ |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in GROUPS:
        arm = result["groups"][name]
        cells = [name, str(arm["retrieval_train_assets"])]
        lines.append(
            "| "
            + " | ".join(
                [
                    *cells,
                    *(number(arm["retrieval"][key]) for key in retrieval_keys),
                ]
            )
            + " |"
        )
    with atomic_output(output / "ablation_results.json") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with atomic_output(output / "ablation_results.md") as stream:
        stream.write("\n".join(lines) + "\n")


def run_ablation(
    args: argparse.Namespace,
    *,
    geometry_encoder=None,
    retrieval_encoder=None,
) -> dict:
    import torch

    from .geometry_ablation import GeometryAblation
    from .retrieval_ablation import RetrievalAblation, caption_key

    start = time.perf_counter()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    config = TrainConfig(args.seed, args.steps, args.batch_size, args.lr, args.weight_decay)
    if (
        min(
            args.render_samples,
            args.geometry_views,
            args.retrieval_views,
            args.feature_batch_size,
            args.render_workers,
            args.render_timeout,
        )
        < 1
    ):
        raise ValueError("Render samples, view counts and feature batch size must be positive")
    if args.retrieval_views < 2:
        raise ValueError("Multiview retrieval requires at least two views")
    backend = args.render_backend or ("OPTIX" if device.type == "cuda" else "CPU")
    if args.render_gpus and backend == "CPU":
        raise ValueError("Render GPU IDs require the CUDA or OPTIX Blender backend")
    if args.render_size is not None and args.render_size < 1:
        raise ValueError("Fallback render size must be positive")
    records = _load(args.records)
    originals, provenance = _load_originals(args.records, args.raw_records)
    split = split_records(
        records,
        originals=originals,
        seed=args.seed,
        test_fraction=args.test_fraction,
        min_test_score=args.min_test_score,
        tail_max_count=args.tail_max_count,
        drop_min_geometry=args.drop_min_geometry,
        held_out_records=_load(args.held_out_records) if args.held_out_records else None,
    )
    if len(split.groups["meshforge_full"]) == len(split.groups["curated_salvaged"]):
        raise ValueError(
            "MeshForge-full requires accepted gap-synthesis assets in the training pool"
        )
    with ExitStack() as stack:
        fallback = BlenderFallback(
            args.output_dir.resolve() / "eval_renders",
            stack,
            blender=args.blender_bin,
            backend=backend,
            samples=args.render_samples,
            min_views=max(args.geometry_views, args.retrieval_views),
            size=args.render_size,
            gpu_ids=args.render_gpus,
            workers_per_gpu=args.render_workers,
            timeout=args.render_timeout,
        )
        groups, test = prepare_cohorts(
            split,
            originals,
            fallback,
            workers=args.render_workers * len(args.render_gpus or [None]),
            skip_unrenderable_raw=args.skip_unrenderable_raw,
        )
    print(f"Prepared cohorts in {time.perf_counter() - start:.1f}s", flush=True)
    for name, group in [*groups.items(), ("clean_test", test)]:
        if (
            not group.geometry
            or len({caption_key(example.caption) for example in group.retrieval}) < 2
        ):
            raise ValueError(
                f"{name} needs dense supervision and at least two distinct retrieval captions"
            )
        if any(len(example.render.rgb_paths) < 2 for example in group.retrieval):
            raise ValueError(f"{name} has a retrieval asset without multiple RGB views")

    retrieval_config = replace(
        config,
        batch_size=min(config.batch_size, *(len(group.retrieval) for group in groups.values())),
    )
    geom = GeometryAblation(
        device,
        image_size=args.image_size,
        target_size=args.target_size,
        views=args.geometry_views,
        feature_batch_size=args.feature_batch_size,
        encoder=geometry_encoder,
        dinov2_model=args.dinov2_model,
        local_files_only=args.local_files_only,
    )
    retrieval = RetrievalAblation(
        device,
        views=args.retrieval_views,
        feature_batch_size=args.feature_batch_size,
        model_id=args.siglip_model,
        local_files_only=args.local_files_only,
        encoder=retrieval_encoder,
    )
    empty = geom.prepare(
        [*test.geometry, *(sample for group in groups.values() for sample in group.geometry)]
    )
    for name, group in [*groups.items(), ("clean_test", test)]:
        excluded = [example.asset_id for example in group.geometry if example.cache_key in empty]
        if not excluded:
            continue
        if name not in ("raw", "drop_only") or not args.skip_unrenderable_raw:
            raise ValueError(f"{name} assets lack valid dense supervision: {', '.join(excluded)}")
        kept = [example for example in group.geometry if example.cache_key not in empty]
        if not kept:
            raise ValueError(f"{name} has no remaining dense supervision")
        groups[name] = replace(
            group,
            geometry=kept,
            omissions={**group.omissions, "missing_valid_dense_supervision": len(excluded)},
        )
        print(f"Skipped empty geometry in {name}: {', '.join(excluded)}", flush=True)
    print(f"Prepared geometry features in {time.perf_counter() - start:.1f}s", flush=True)
    retrieval.prepare(
        [
            *test.retrieval,
            *(sample for group in groups.values() for sample in group.retrieval),
        ]
    )
    print(f"Prepared retrieval features in {time.perf_counter() - start:.1f}s", flush=True)
    result = {
        "schema_version": 1,
        "training": {
            **asdict(config),
            "retrieval_batch_size": retrieval_config.batch_size,
            "geometry_backbone": (
                _model_label(args.dinov2_model)
                if args.dinov2_model
                else type(geom.encoder).__name__
            ),
            "retrieval_backbone": (
                type(retrieval.encoder).__name__
                if retrieval_encoder is not None
                else _model_label(args.siglip_model)
            ),
            "geometry_views": args.geometry_views,
            "retrieval_views": args.retrieval_views,
            "image_size": args.image_size,
            "geometry_target_size": args.target_size,
            "device": str(device),
            "fallback_render_size": args.render_size,
            "fallback_render_samples": args.render_samples,
        },
        "split": {
            "test_asset_ids": [record.asset_id for record in split.test],
            "test_lineage_excluded_ids": sorted(split.excluded_ids),
            "long_tail_asset_ids": sorted(split.long_tail),
            "real_curated_training_category_counts": split.real_train_category_counts,
            "long_tail_max_real_training_count": args.tail_max_count,
            "min_test_score": args.min_test_score,
            "drop_fallback_min_geometry_score": args.drop_min_geometry,
            "raw_provenance": provenance,
            "raw_caption_policy": "explicit_raw_caption_then_original_then_final_annotation",
            "test_source": "external_clean_manifest" if args.held_out_records else "final_manifest",
            "synthesis_source": "precomputed_manifest",
        },
        "groups": {},
    }
    for name, group in groups.items():
        arm_start = time.perf_counter()
        geometry = geom.run(group.geometry, test.geometry, split.long_tail, config)
        retrieval_metrics = retrieval.run(group.retrieval, test.retrieval, retrieval_config)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result["groups"][name] = {
            "geometry_train_assets": len(group.geometry),
            "retrieval_train_assets": len(group.retrieval),
            "geometry_train_asset_ids": [example.asset_id for example in group.geometry],
            "retrieval_train_asset_ids": [example.asset_id for example in group.retrieval],
            "gap_synth_train_assets": sum(
                record.source == AssetSource.GAP_SYNTH for record in split.groups[name]
            ),
            "omissions": group.omissions,
            "geometry": geometry,
            "retrieval": retrieval_metrics,
            "seconds": time.perf_counter() - arm_start,
        }
    result["runtime"] = {
        "seconds": time.perf_counter() - start,
        "blender_renders_generated": fallback.render_count,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
    }
    _write_results(args.output_dir, result)
    return result


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("records", type=Path, help="Final AssetRecord JSONL manifest")
    cli.add_argument("--output-dir", type=Path, default=Path("outputs/ablation"))
    cli.add_argument(
        "--raw-records", type=Path, help="Optional original mesh/render JSONL manifest"
    )
    cli.add_argument(
        "--held-out-records",
        type=Path,
        help="Use an independent already-clean test manifest, isolated before corpus gap analysis",
    )
    cli.add_argument("--device", help="PyTorch device, default CUDA when available")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--steps", type=int, default=500)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--test-fraction", type=float, default=0.2)
    cli.add_argument("--min-test-score", type=float, default=0.75)
    cli.add_argument("--tail-max-count", type=int, default=10)
    cli.add_argument("--drop-min-geometry", type=float, default=0.8)
    cli.add_argument("--image-size", type=int, default=224)
    cli.add_argument("--target-size", type=int, default=112)
    cli.add_argument("--geometry-views", type=int, default=2)
    cli.add_argument("--retrieval-views", type=int, default=4)
    cli.add_argument("--feature-batch-size", type=int, default=16)
    cli.add_argument(
        "--dinov2-model", help="Local or Hugging Face DINOv2 checkpoint instead of ResNet-18"
    )
    cli.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    cli.add_argument("--local-files-only", action="store_true", help="Load SigLIP from local cache")
    cli.add_argument("--blender-bin")
    cli.add_argument("--render-backend", choices=("CPU", "CUDA", "OPTIX"))
    cli.add_argument("--render-samples", type=int, default=32)
    cli.add_argument("--render-size", type=int, help="Render fallback passes at this square size")
    cli.add_argument("--render-gpus", type=int, nargs="+", help="Physical GPU IDs for Blender")
    cli.add_argument("--render-workers", type=int, default=1, help="Blender workers per GPU")
    cli.add_argument("--render-timeout", type=int, default=600, help="Timeout per fallback render")
    cli.add_argument("--skip-unrenderable-raw", action="store_true")
    return cli


def main() -> None:
    args = parser().parse_args()
    result = run_ablation(args)
    print(
        f"Wrote {args.output_dir / 'ablation_results.json'} and "
        f"{args.output_dir / 'ablation_results.md'} "
        f"({result['runtime']['seconds']:.1f}s)"
    )


if __name__ == "__main__":
    main()
