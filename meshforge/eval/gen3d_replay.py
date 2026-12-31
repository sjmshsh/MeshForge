"""Replay matched geometry experiments from one row per attempted native mesh.

The frozen model has no training seed. It appears once per scan and noise,
even when paired with several independently trained adapters. Only a failed
export contributes a zero to the unconditional primary endpoint. Regional
recalls are conditional on both export success and nonempty GT support.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat, JsonValue, StrictBool, model_validator

from . import gen3d_lora_bench as bench
from .replay import Count, EvalRunManifest, Token, _Schema, write_items

Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
Cosine = Annotated[FiniteFloat, Field(ge=-1, le=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
REGIONS = ("back", "front", "thin", "detail")
ARMS = ("Base", "R", "S", "G")
CONTRASTS = ("S-R", "G-S", "G-R", "S-Base", "G-Base", "R-Base")


class SurfaceScore(_Schema):
    """Raw fractions, distances normalized by the GT diagonal and mesh counts."""

    f1: Fraction
    f2: Fraction
    precision1: Fraction
    precision2: Fraction
    recall1: Fraction
    recall2: Fraction
    chamfer_diag: Nonnegative
    normal_consistency: Fraction
    back_fraction: Fraction
    front_fraction: Fraction
    thin_fraction: Fraction
    detail_fraction: Fraction
    back_recall2: Fraction | None
    front_recall2: Fraction | None
    thin_recall2: Fraction | None
    detail_recall2: Fraction | None
    faces: Count
    components: Count
    floaters: Count
    has_floaters: StrictBool
    floater_area_fraction: Fraction
    edge_manifold: StrictBool
    vertex_manifold: StrictBool
    watertight: StrictBool
    intersecting_faces: Count | None
    self_intersecting: StrictBool | None
    self_intersection_ratio: Fraction | None

    @model_validator(mode="after")
    def check_metrics(self):
        for pct in (1, 2):
            p, r = getattr(self, f"precision{pct}"), getattr(self, f"recall{pct}")
            f = 2 * p * r / (p + r) if p + r else 0.0
            if not math.isclose(getattr(self, f"f{pct}"), f, abs_tol=1e-12):
                raise ValueError("inconsistent F-score")
        if not math.isclose(self.back_fraction + self.front_fraction, 1):
            raise ValueError("inconsistent front and back support")
        for name in REGIONS:
            if (getattr(self, name + "_fraction") == 0) != (
                getattr(self, name + "_recall2") is None
            ):
                raise ValueError("regional recall requires nonempty GT support")
        if (
            not self.faces
            or self.floaters >= self.components
            or self.has_floaters != bool(self.floaters)
        ):
            raise ValueError("invalid component census")
        n = self.intersecting_faces
        expected = None if n is None else n / self.faces
        if self.self_intersection_ratio != expected or self.self_intersecting != (
            None if n is None else bool(n)
        ):
            raise ValueError("inconsistent self-intersection counts")
        return self

    def support(self):
        return tuple(getattr(self, k + "_fraction") for k in REGIONS)


class GeometryPrediction(_Schema):
    kind: Literal["mesh"] = "mesh"
    scan: Count
    arm: Literal["Base", "R", "S", "G"]
    seed: Count | None
    noise: Count
    failure: Token | None = None
    mesh_sha256: Digest | None = None
    native: SurfaceScore | None = None
    post: SurfaceScore | None = None
    auxiliary: dict[Literal["uni3d_i", "uni3d_t", "ulip_i", "ulip_t"], Cosine] = Field(
        default_factory=dict
    )
    seconds: Nonnegative
    peak_gib: Nonnegative
    reserved_gib: Nonnegative
    replay_identical: StrictBool | None = None

    @model_validator(mode="after")
    def check_output(self):
        if (self.arm == "Base") != (self.seed is None):
            raise ValueError("only the frozen model has no training seed")
        fields = (self.native, self.post, self.mesh_sha256)
        if self.failure is None:
            if None in fields or self.native.support() != self.post.support():
                raise ValueError(
                    "successful outputs require a digest and paired native/post scores"
                )
        elif any(x is not None for x in fields) or self.auxiliary:
            raise ValueError("failed export cannot carry scores")
        return self

    def observation(self):
        return {
            "asset_id": self.scan,
            "arm": self.arm,
            "seed": self.seed,
            "noise": self.noise,
            "success": self.failure is None,
            "f2": self.native.f2 if self.native else 0.0,
            "native": self.native.model_dump() if self.native else {},
            "post": self.post.model_dump() if self.post else {},
            "auxiliary": self.auxiliary,
        }


class GeometryManifest(EvalRunManifest):
    task: Literal["gen3d"] = "gen3d"
    scans: int = Field(gt=0, strict=True)
    noises: list[Count] = Field(min_length=1)
    samples_per_surface: int = Field(default=50_000, gt=0, strict=True)
    # Codes, settings, digests and measured resource accounting only.
    provenance: dict[Token, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_design(self):
        if tuple(self.arms) != ARMS or len(set(self.noises)) != len(self.noises):
            raise ValueError("expected Base/R/S/G and distinct inference noises")

        def check(value):
            if isinstance(value, dict):
                for k, v in value.items():
                    check(k)
                    check(v)
            elif isinstance(value, list):
                for v in value:
                    check(v)
            elif (
                isinstance(value, str)
                and not value.replace("-", "").replace("_", "").replace(".", "").isalnum()
            ):
                raise ValueError("use provenance codes and digests without paths or free text")

        check(self.provenance)
        return self

    def validate_schedule(self, rows):
        models = [("Base", None), *product(("R", "S", "G"), self.seeds)]
        expected = set(product(range(1, self.scans + 1), self.noises, models))
        support = {}
        for row in rows:
            key = (row.scan, row.noise, (row.arm, row.seed))
            if key not in expected:
                raise ValueError("duplicate or unexpected scan, noise, arm or training seed")
            expected.remove(key)
            if row.native is not None:
                mask = row.native.support()
                if support.setdefault(row.scan, mask) != mask:
                    raise ValueError("GT mask changed across paired predictions")
        if expected:
            raise ValueError("incomplete schedule, include an explicit row for every failed export")
        failed = sum(r.failure is not None for r in rows)
        counts = {
            "items": len(rows),
            "scans": self.scans,
            "models": len(models),
            "failed": failed,
            "ok": len(rows) - failed,
            "replayed": sum(r.replay_identical is not None for r in rows),
            "identical": sum(r.replay_identical is True for r in rows),
            **{
                k: sum(k in r.auxiliary for r in rows)
                for k in ("uni3d_i", "uni3d_t", "ulip_i", "ulip_t")
            },
        }
        if self.expected_counts and self.expected_counts != counts:
            raise ValueError("denominator or failure count mismatch")
        return counts


def _index(rows, *, arm, seed, expected):
    result = {}
    for row in rows:
        key = row["asset_id"], row["noise"]
        if key not in expected or key in result:
            raise ValueError("duplicate or unexpected prediction")
        if row.get("arm", arm) != arm or row.get("seed", seed) != seed:
            raise ValueError("wrong model for prediction")
        result[key] = row
    if result.keys() != expected:
        raise ValueError("incomplete prediction table")
    return result


def seal_study(run, items, *, seeds, noises, limit, provenance=None, draws=1000, bootstrap_seed=42):
    """Join the score, auxiliary and export logs. Never copy source IDs or paths."""
    run = Path(run)
    refs = bench._rows(run, "GSO")[:limit]
    ids = sorted(r["asset_id"] for r in refs)
    alignment = json.loads((run / "alignment.json").read_text())
    if len(set(ids)) != limit or set(ids).intersection(alignment["dev_ids"]):
        raise ValueError("invalid independent reference set")
    manifest = GeometryManifest(
        run_id="trellis2-geometry",
        dataset_version="GSO-512",
        model_versions={"generator": "TRELLIS.2-4B"},
        prompt_version="raw-view",
        camera_config={"azimuth": 0, "elevation": 18, "rotation": alignment["rotation"]},
        seeds=list(seeds),
        arms=list(ARMS),
        noises=list(noises),
        scans=limit,
        bootstrap_seed=bootstrap_seed,
        replicates=draws,
        provenance=provenance or {},
    )
    expected = set(product(ids, noises))
    records = []
    for arm in ARMS:
        for seed in seeds[:1] if arm == "Base" else seeds:
            folder = run / "outputs" / "GSO" / f"{arm}-{seed}"
            options = {"arm": arm, "seed": seed, "expected": expected}
            exports = _index(bench._jsonl(folder / "exports.jsonl"), **options)
            scores = _index(bench._jsonl(folder / "scores.jsonl"), **options)
            aux = {}
            if (folder / "auxiliary.jsonl").is_file():
                valid = {k for k, row in scores.items() if row["success"]}
                aux = _index(
                    bench._jsonl(folder / "auxiliary.jsonl"), **{**options, "expected": valid}
                )
            for scan, uid in enumerate(ids, start=1):
                for noise in noises:
                    key = uid, noise
                    e, s = exports[key], scores[key]
                    if s["success"] != ("failure" not in e) or s["success"] != ("failure" not in s):
                        raise ValueError("export and score outcomes disagree")
                    if s["f2"] != (s["native"]["f2"] if s["success"] else 0):
                        raise ValueError("primary score mismatch")
                    records.append(
                        GeometryPrediction(
                            scan=scan,
                            arm=arm,
                            seed=None if arm == "Base" else seed,
                            noise=noise,
                            failure=s.get("failure"),
                            mesh_sha256=e.get("sha256"),
                            native=s.get("native"),
                            post=s.get("post"),
                            auxiliary=aux.get(key, {}).get("auxiliary", {}),
                            seconds=e["seconds"],
                            peak_gib=e["peak_gib"],
                            reserved_gib=e["reserved_gib"],
                            replay_identical=e.get("replay_identical"),
                        )
                    )
    return write_items(items, manifest, records)


def _secondary(row):
    # Use explicit units so a change in cosine cannot be mistaken for percentage points.
    result = {}
    for stage in ("native", "post"):
        block = row[stage]
        for name in (
            "f2",
            "f1",
            "watertight",
            "edge_manifold",
            "vertex_manifold",
            "has_floaters",
            "self_intersecting",
            "self_intersection_ratio",
            "floater_area_fraction",
            *(region + "_recall2" for region in REGIONS),
        ):
            key = "f2_success" if name == "f2" else name
            result[f"{stage}_{key}_pp"] = None if block.get(name) is None else 100 * block[name]
        for name in (
            "chamfer_diag",
            "normal_consistency",
            "faces",
            "components",
            "floaters",
            "intersecting_faces",
        ):
            result[f"{stage}_{name}"] = block.get(name)
    for name in ("uni3d_i", "uni3d_t", "ulip_i", "ulip_t"):
        result[name] = row["auxiliary"].get(name)
    return result


def _conditional_intervals(values, names, *, seed, draws):
    """Complete scan pairs per metric. Share the same draws for a common support."""
    indices = {}
    output = {}
    for name, column in zip(names, values.T, strict=True):
        pairs = column[np.isfinite(column)]
        n = len(pairs)
        if not n:
            output[name] = {"scans": 0, "delta": None, "ci95": None}
            continue
        if n not in indices:
            indices[n] = np.random.default_rng(seed).integers(n, size=(draws, n))
        replicates = pairs[indices[n]].mean(axis=1)
        output[name] = {
            "scans": n,
            "delta": float(pairs.mean()),
            "ci95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        }
    return output


def _tables(grouped, manifest, *, secondary):
    options = {"seed": manifest.bootstrap_seed, "draws": manifest.replicates}
    arms, pairs, indexed, matrices = {}, {}, {}, {}
    for arm, rows in grouped.items():
        arms[arm] = bench.summarize(rows) if secondary else bench.summarize(rows)["f2"]
        # Expand Base only for pairing. Never duplicate its denominator in arm tables.
        if arm == "Base":
            rows = [{**r, "seed": seed} for r in rows for seed in manifest.seeds]
        indexed[arm] = sorted(rows, key=lambda r: (r["asset_id"], r["seed"], r["noise"]))
        if secondary:
            scores = [_secondary(r) for r in indexed[arm]]
            keys = list(scores[0])
            matrices[arm] = np.array([list(r.values()) for r in scores], dtype=float).reshape(
                -1, len(manifest.seeds), len(manifest.noises), len(keys)
            )
    for name in CONTRASTS:
        a, b = name.split("-")
        diff = bench.paired_bootstrap(indexed[a], indexed[b], **options)
        if secondary:
            # Missing values propagate until after both noise and training-seed means.
            delta = (matrices[a] - matrices[b]).mean(axis=2)
            diff["conditional"] = _conditional_intervals(delta.mean(axis=1), keys, **options)
            for j, seed in enumerate(sorted(manifest.seeds)):
                diff["by_seed"][str(seed)]["conditional"] = _conditional_intervals(
                    delta[:, j], keys, **options
                )
        pairs[name] = diff
    return {"arms": arms, "comparisons": pairs}


def geometry_summary(manifest, rows):
    """Deterministic native, post, paired, stratified and per-seed tables."""
    counts = manifest.validate_schedule(rows)
    grouped = {arm: [] for arm in ARMS}
    by_model = defaultdict(list)
    by_scan = defaultdict(lambda: defaultdict(list))
    support = {}
    for row in sorted(rows, key=lambda x: (x.scan, x.arm, x.seed, x.noise)):
        obs = row.observation()
        grouped[row.arm].append(obs)
        model = "Base" if row.seed is None else f"{row.arm}-{row.seed}"
        by_model[model].append(row)
        by_scan[row.scan][row.arm].append(obs["f2"])
        if row.native:
            support[row.scan] = dict(zip(REGIONS, row.native.support(), strict=True))
    result = {
        "manifest": manifest.model_dump(),
        "counts": counts,
        "failures": dict(Counter(r.failure for r in rows if r.failure)),
        **_tables(grouped, manifest, secondary=True),
        "models": {},
        "scans": {},
        "slices": {},
    }
    for key, block in by_model.items():
        result["models"][key] = {
            **bench.summarize([r.observation() for r in block]),
            "export_seconds": math.fsum(r.seconds for r in block),
            "peak_gib": max(r.peak_gib for r in block),
            "reserved_gib": max(r.reserved_gib for r in block),
            "verified": sum(r.replay_identical is True for r in block),
        }
    for scan, values in by_scan.items():
        result["scans"][str(scan)] = {
            "gt_fractions": support.get(scan),
            "f2": {k: float(np.mean(v)) for k, v in values.items()},
        }
    # An all-failure scan has no reference masks in its export records. Keep
    # it in the unconditional primary and leave stratification unavailable.
    if len(support) == manifest.scans and len(support) >= 2:
        for feature in ("thin", "detail", "back"):
            order = sorted(support, key=lambda i: (support[i][feature], i))
            cut = len(order) // 2
            for level, subset in (("low", order[:cut]), ("high", order[cut:])):
                selected = set(subset)
                parts = {
                    a: [r for r in block if r["asset_id"] in selected]
                    for a, block in grouped.items()
                }
                result["slices"][f"{feature}_{level}"] = {
                    "scan_ids": sorted(selected),
                    "mean_gt_fraction": float(np.mean([support[i][feature] for i in subset])),
                    **_tables(parts, manifest, secondary=False),
                }
    return result
