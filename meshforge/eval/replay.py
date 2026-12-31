"""Offline replay from a manifest followed by de-identified item JSON Lines.

Use write_items(path, manifest, rows), then recompute_summary_from_items(path).
The manifest fixes arm order, seeds, camera and model versions, expected
counts and the bootstrap. A failed trial must have a row. Neither a missing
metric nor a missing observation window is interpreted as a zero score.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from itertools import pairwise, product
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from meshforge.sequence.paired_eval import _counterfactual_contrast, _interval, paired_summary
from meshforge.sequence.sanitizer_v11 import FORBIDDEN_PATTERNS

Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,127}$")]
Count = Annotated[int, Field(ge=0, strict=True)]
Status = Literal["ok", "missing", "not_applicable", "failed"]
STATUS = ("ok", "missing", "not_applicable", "failed")
_PRIVATE = [re.compile(p, re.IGNORECASE) for p, _ in FORBIDDEN_PATTERNS]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class EvalRunManifest(_Schema):
    kind: Literal["manifest"] = "manifest"
    version: Literal["1.2.0"] = "1.2.0"
    run_id: Token
    dataset_version: Token
    model_versions: dict[Token, Token] = Field(min_length=1)
    prompt_version: Token
    camera_config: dict[Token, JsonValue] = Field(min_length=1)
    seeds: list[Count] = Field(min_length=1)
    arms: list[Token] = Field(min_length=1)
    bootstrap_seed: Count = 120
    replicates: int = Field(default=1000, ge=1)
    expected_counts: dict[Token, Count] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_protocol(self):
        for items in (self.seeds, self.arms):
            if len(set(items)) != len(items):
                raise ValueError("Duplicate seed or arm")

        def check_camera(value):
            if isinstance(value, dict):
                for k, v in value.items():
                    check_camera(k)
                    check_camera(v)
            elif isinstance(value, list):
                for v in value:
                    check_camera(v)
            elif isinstance(value, str) and not re.fullmatch(r"[\w.+-]+", value):
                raise ValueError("Use camera parameters, not paths or free text")

        check_camera(self.camera_config)
        return self


class _Outcome(_Schema):
    status: Status = "ok"
    reason: Token | None = None

    @model_validator(mode="after")
    def check_reason(self):
        if (self.status == "ok") != (self.reason is None):
            raise ValueError("Only unavailable outcomes require a reason code")
        return self


class Metric(_Outcome):
    """A scalar prediction with its own coverage, independent of item status."""

    value: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_value(self):
        if (self.status == "ok") != (self.value is not None):
            raise ValueError("Only successful metrics can carry numbers")
        return self


class _Record(_Outcome):
    item_id: Token
    source_id: Token
    seed: Count
    arm: Token
    split: Token = "test"


class AssetEvalRecord(_Record):
    """One condition, one source object (or one GIF within a prompt cluster)."""

    kind: Literal["asset"] = "asset"
    study: Literal["benchmark", "controlled", "anchor"] = "benchmark"
    condition: Token = "clean"
    tier: int = Field(default=0, ge=0, le=3)
    source: Token = "unspecified"
    category: Token = "unspecified"
    role: Token = "none"
    magnitude: FiniteFloat | None = None
    visible_area: FiniteFloat | None = Field(default=None, ge=0, le=1)
    metrics: dict[Token, Metric] = Field(default_factory=dict)
    predictions: dict[Token, FiniteFloat | list[FiniteFloat]] = Field(default_factory=dict)
    features: dict[Token, list[FiniteFloat]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_result(self):
        if self.status == "ok" and not self.metrics:
            raise ValueError("A successful item requires explicit metrics")
        if self.status != "ok" and (self.metrics or self.features or self.predictions):
            raise ValueError("Unavailable items cannot supply scores")
        return self


class TrackPrediction(_Schema):
    """Detector outputs for one track. A missing t_det denotes right censoring."""

    frames: int = Field(gt=0, strict=True)
    fp: Count
    t_vis: FiniteFloat | None
    t_det: FiniteFloat | None
    short_followup: bool = False

    @model_validator(mode="after")
    def validate_times(self):
        if self.t_det is not None and (self.t_vis is None or self.t_det < self.t_vis):
            raise ValueError("Confirmed detection must follow emergence")
        return self

    def outcomes(self):
        lag = self.t_det - self.t_vis if self.t_det is not None else None
        return dict(
            **self.model_dump(),
            lag=lag,
            censored=lag is None,
            recall_05s=lag is not None and lag <= 0.5,
        )


class DriveEvalRecord(_Record):
    """One camera/target pair. All tracks of a parent drive share source_id."""

    kind: Literal["drive"] = "drive"
    hard_occlusion: bool
    A: TrackPrediction | None = None
    B: TrackPrediction | None = None

    @model_validator(mode="after")
    def check_sides(self):
        if (self.A is not None) != (self.status == "ok") or (self.B is not None) != (
            self.status == "ok"
        ):
            raise ValueError("Successful drive records need both tracks")
        return self

    @property
    def paired_emergence(self):
        return self.status == "ok" and self.A.t_vis is not None and self.B.t_vis is not None

    def effect(self):
        if not self.paired_emergence:
            raise ValueError("Both tracks must emerge")
        a, b = self.A.outcomes(), self.B.outcomes()
        return {
            "A": a,
            "B": b,
            "delta_lag": None if a["censored"] or b["censored"] else b["lag"] - a["lag"],
            "delta_recall_05s": int(b["recall_05s"]) - int(a["recall_05s"]),
            "delta_censoring": int(b["censored"]) - int(a["censored"]),
        }


def _status(rows):
    counts = Counter(x.status for x in rows)
    return {s: counts[s] for s in STATUS}


def _census(rows, arms):
    drives = [r for r in rows if r.kind == "drive"]
    paired = [r for r in drives if r.paired_emergence]
    sides = [s for r in drives if r.status == "ok" for s in (r.A, r.B)]
    lookup = {(r.seed, r.item_id, r.arm): r for r in paired}
    contrasts = [
        (r, lookup[r.seed, r.item_id, right])
        for left, right in pairwise(arms)
        for r in paired
        if r.arm == left and (r.seed, r.item_id, right) in lookup
    ]
    metrics = [x for r in rows if r.kind == "asset" for x in r.metrics.values()]
    return dict(
        items=len(rows),
        assets=len(rows) - len(drives),
        drives=len(drives),
        full_frame=sum(t.frames for t in sides),
        paired_emergence=len(paired),
        joint_detections=sum(r.A.t_det is not None and r.B.t_det is not None for r in paired),
        difference_in_differences=len(contrasts),
        four_detections=sum(
            all(t.t_det is not None for t in (a.A, a.B, b.A, b.B)) for a, b in contrasts
        ),
        **_status(rows),
        **{f"metric_{k}": v for k, v in _status(metrics).items()},
    )


def _validate(manifest, rows):
    if getattr(manifest, "task", None) == "gen3d":
        return manifest.validate_schedule(rows)
    keys, sources, cells = set(), {}, defaultdict(set)
    for r in rows:
        key = (r.kind, r.item_id, r.seed, r.arm)
        if key in keys:
            raise ValueError("Duplicate item in arm/seed")
        keys.add(key)
        cells[r.kind, r.item_id].add((r.seed, r.arm))
        source = (r.kind, r.source_id)
        if sources.setdefault(source, r.split) != r.split:
            raise ValueError("Source crosses splits")
        signature = (
            (r.source_id, r.split, r.hard_occlusion)
            if r.kind == "drive"
            else (r.source_id, r.split, r.study, r.condition, r.tier, r.source, r.category, r.role)
        )
        if sources.setdefault(("item", r.kind, r.item_id), signature) != signature:
            raise ValueError("Unpaired item identity or intervention")
    expected = set(product(manifest.seeds, manifest.arms))
    if not cells or any(cell != expected for cell in cells.values()):
        raise ValueError("Incomplete design: record missing or failed trials explicitly")
    counts = _census(rows, manifest.arms)
    if any(counts.get(k) != v for k, v in manifest.expected_counts.items()):
        raise ValueError("Denominator or failure count mismatch")
    return counts


def _line(row):
    text = row.model_dump_json(exclude_defaults=False)
    if any(p.search(text) for p in _PRIVATE):
        raise ValueError("Private identifier in replay record")
    return text


def write_items(path, manifest, rows):
    """Seal counts at export. No local paths, prompts, filenames or exception text."""
    rows = list(rows)
    counts = _validate(manifest, rows)
    header = manifest.model_copy(update={"expected_counts": counts})
    lines = [_line(header), *(_line(r) for r in rows)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")
    return header


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read_items(path):
    with Path(path).open(encoding="utf8") as stream:
        header = json.loads(next(stream, ""), object_pairs_hook=_unique)
        schema = EvalRunManifest
        records = {"asset": AssetEvalRecord, "drive": DriveEvalRecord}
        if isinstance(header, dict) and header.get("task") == "gen3d":
            from meshforge.eval.gen3d_replay import GeometryManifest, GeometryPrediction

            schema = GeometryManifest
            records = {"mesh": GeometryPrediction}
        manifest = schema.model_validate(header)
        if not manifest.expected_counts:
            raise ValueError("Unsealed JSONL: use write_items to include the denominator census")
        _line(manifest)
        rows = []
        for line in stream:
            data = json.loads(line, object_pairs_hook=_unique)
            cls = records.get(data.get("kind")) if isinstance(data, dict) else None
            if cls is None:
                raise ValueError("Unrecognized replay item")
            row = cls.model_validate(data)
            _line(row)
            rows.append(row)
    counts = _validate(manifest, rows)
    if counts != manifest.expected_counts:
        raise ValueError("Incomplete denominator census")
    return manifest, rows


def cluster_means(rows, *, replicates, seed):
    """Resample entire source clusters and recompute each ratio of sums.

    rows contains (source, {metric: value or None}) tuples. Coverage counts
    refer to actual items. Replicates with no eligible denominator are omitted.
    """
    rows = list(rows)
    names = sorted({k for _, scores in rows for k in scores})
    clusters = defaultdict(lambda: np.zeros((len(names), 2)))
    for source, scores in rows:
        bucket = clusters[source]
        for j, k in enumerate(names):
            value = scores.get(k)
            if value is not None:
                bucket[j] += [value, 1]
    if not clusters:
        return {}
    data = np.stack([clusters[k] for k in sorted(clusters)])
    n = len(data)
    totals = np.empty((replicates + 1, len(names), 2))
    totals[0] = data.sum(axis=0)
    rng = np.random.default_rng(seed)
    for start in range(1, replicates + 1, 64):
        part = totals[start : start + 64]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=len(part))
        part[:] = (weights @ data.reshape(n, -1)).reshape(part.shape)
    result = {}
    for k, (numer, denom) in zip(names, totals.transpose(1, 2, 0), strict=True):
        means = np.divide(numer, denom, out=np.full(len(numer), np.nan), where=denom > 0)
        result[k] = dict(n=int(denom[0]), **_interval(means))
    return result


def _asset_summary(rows, options, right=None):
    obs = []
    for r in rows:
        other = right[r.seed, r.item_id] if right is not None else None
        scores = {}
        for name in r.metrics.keys() | (other.metrics.keys() if other else set()):
            a = r.metrics.get(name)
            b = other.metrics.get(name) if other else None
            value = a.value if a else None
            if other:
                value = b.value - value if value is not None and b and b.value is not None else None
            scores[name] = value
        obs.append((r.source_id, scores))
    return {
        "items": len(rows),
        **_availability(rows, right),
        "metrics": cluster_means(obs, **options),
    }


def _availability(rows, right):
    if right is None:
        return {"status": _status(rows)}
    partners = [right[r.seed, r.item_id] for r in rows]
    paired = sum(a.status == b.status == "ok" for a, b in zip(rows, partners, strict=True))
    return {
        "left_status": _status(rows),
        "right_status": _status(partners),
        "both_ok": paired,
        "excluded": len(rows) - paired,
    }


def _drive_summary(rows, options, right=None):
    output = {}
    for label, flag in (("overall", None), ("hard", True), ("normal", False)):
        subset = [r for r in rows if flag is None or r.hard_occlusion == flag]
        ok = [r for r in subset if r.status == "ok"]
        paired = [r for r in ok if r.paired_emergence]
        if right is None:
            full = [(r.source_id, r.A.outcomes(), r.B.outcomes()) for r in ok]
            units = [(r.source_id, r.A.outcomes(), r.B.outcomes()) for r in paired]
            result = paired_summary(units, **options)
            contrasts = {}
        else:
            full = []
            units = []
            for r in ok:
                s = right[r.seed, r.item_id]
                if s.status != "ok":
                    continue
                for side in ("A", "B"):
                    a, b = getattr(r, side), getattr(s, side)
                    if (a.t_vis, a.frames) != (b.t_vis, b.frames):
                        raise ValueError("Mismatched drive observation windows")
                    full.append((r.source_id, a.outcomes(), b.outcomes()))
                if r.paired_emergence:
                    units.append((r.source_id, r.effect(), s.effect()))
            result = _counterfactual_contrast(units, **options)
            contrasts = {
                side: paired_summary(
                    [(source, left[side], other[side]) for source, left, other in units], **options
                )
                for side in ("A", "B")
            }
        # Only FP/frame is defined over non-emergent tracks. Pool counts
        # before division, preserving unequal frame counts on the two sides.
        totals = defaultdict(lambda: np.zeros(4))
        for parent, a, b in full:
            totals[parent] += [a["fp"], a["frames"], b["fp"], b["frames"]]
        frames = None
        if totals:
            from meshforge.sequence.paired_eval import _clip_totals

            p, n, q, m = _clip_totals(totals, **options).T
            frames = {
                "left_frames": int(n[0]),
                "right_frames": int(m[0]),
                "left": _interval(p / n),
                "right": _interval(q / m),
                "delta": _interval(q / m - p / n),
            }
        key = "paired_emergence" if right is None else "difference_in_differences"
        output[label] = {
            **_availability(subset, right),
            "full_frame": frames,
            key: result,
            **contrasts,
        }
    return output


def _tables(rows, arms, options, compute):
    by_arm = {arm: [r for r in rows if r.arm == arm] for arm in arms}
    tables = {arm: compute(rs, options) for arm, rs in by_arm.items()}
    deltas = {}
    for a, b in pairwise(arms):
        lookup = {(r.seed, r.item_id): r for r in by_arm[b]}
        deltas[f"{b}-{a}"] = compute(by_arm[a], options, lookup)
    return {"arms": tables, "paired_deltas": deltas}


def recompute_summary_from_items(items, manifest=None):
    """Rebuild point estimates, paired contrasts and CIs from JSONL or typed records."""
    if isinstance(items, (str, Path)):
        if manifest is not None:
            raise ValueError("JSONL already contains a manifest")
        manifest, items = read_items(items)
    # With python -m, the geometry schema inherits the package's manifest
    # class, which is distinct from the copy loaded in __main__.
    if getattr(manifest, "task", None) == "gen3d":
        from meshforge.eval.gen3d_replay import GeometryManifest, geometry_summary

        if not isinstance(manifest, GeometryManifest):
            raise TypeError("A geometry manifest is required")
        return geometry_summary(manifest, list(items))
    if not isinstance(manifest, EvalRunManifest):
        raise TypeError("A run manifest is required")
    rows = sorted(items, key=lambda r: (r.kind, r.source_id, r.seed, r.arm, r.item_id))
    counts = _validate(manifest, rows)
    options = {"replicates": manifest.replicates, "seed": manifest.bootstrap_seed}
    output = {
        "manifest": manifest.model_dump(),
        "counts": counts,
        "reasons": dict(Counter(r.reason for r in rows if r.reason)),
        "metric_reasons": dict(
            Counter(
                m.reason for r in rows if r.kind == "asset" for m in r.metrics.values() if m.reason
            )
        ),
    }
    for kind, compute in (("asset", _asset_summary), ("drive", _drive_summary)):
        group = [r for r in rows if r.kind == kind and (kind == "drive" or r.study == "benchmark")]
        if group:
            output[kind] = {}
            for split in sorted({r.split for r in group}):
                cohort = [r for r in group if r.split == split]
                output[kind][split] = {
                    "pooled": _tables(cohort, manifest.arms, options, compute),
                    "by_seed": {
                        str(seed): _tables(
                            [r for r in cohort if r.seed == seed], manifest.arms, options, compute
                        )
                        for seed in manifest.seeds
                    },
                }
    calibration = [r for r in rows if r.kind == "asset" and r.study != "benchmark"]
    if calibration:
        from meshforge.eval.calibration import calibration_summary

        if len(manifest.arms) != 1 or len(manifest.seeds) != 1:
            raise ValueError("Use one fixed camera seed and arm per calibration study")
        output["calibration"] = calibration_summary(calibration, **options)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recompute evaluation tables from a sealed JSONL.")
    parser.add_argument("items", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            recompute_summary_from_items(args.items), sort_keys=True, allow_nan=False, indent=2
        )
    )
