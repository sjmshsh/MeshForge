"""One-shot data recipe search on frozen, globally deduplicated feature pools.

The trusted host supplies the training and judging adapters, their artifact/config
SHA-256s, and split manifests. Keep the two judges' feature stores separate.
Only the host resolves asset IDs. The untrusted agent is text in/text out:
pass e.g. meshforge.synth.agent_pcg.OpenAIChat as the optional chat transport
to run(). No generated code, YAML object constructors or model tools are run.
An in-process Python callback is trusted infrastructure, never agent code.

Training rows require split='dev_train', asset_id, lineage_id (the joint
component across stages and near duplicates), family_id, category, source and
the four METRICS as [0,1] quality scores, higher is better (use the reciprocal
condition number for UV Jacobians). Queries require only split ('dev_val' or
'locked_test'), the same three IDs and a predeclared boolean hard mask.
"""

from __future__ import annotations

import ast
import hashlib
import json
import marshal
import math
import operator
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import CodeType, MappingProxyType

import numpy as np
import yaml

METRICS = ("topology", "uv_jacobian", "trimodal_alignment", "multiview_consistency")
REAL = "real_curated"
SYNTHETIC = ("gen3d_bootstrap", "parametric_family")
SOURCES = (REAL, *SYNTHETIC, "operator_rescued")
PURE, FIXED = "pure_real_baseline", "fixed_10pct_baseline"
RANDOM, AGENT = "random_recipe_search", "agent_recipe_search"
ARMS = (PURE, FIXED, RANDOM, AGENT)
SEEDS = (17, 42, 73)
BOOTSTRAPS = 1000


def _json(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data) -> str:
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _positive(value, name):
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"invalid {name}")


def _number(value, maximum=1.0) -> float:
    if type(value) not in (float, int) or not 0 <= value <= maximum:
        raise ValueError("expected a finite, nonnegative number in range")
    return float(value)


class _RecipeLoader(yaml.SafeLoader):
    """Two mapping levels, plain scalars, no YAML references or overrides."""

    depth = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        if (
            event.anchor is not None
            or event.tag is not None
            or isinstance(event, yaml.SequenceStartEvent)
            or self.depth >= 2
            and isinstance(event, yaml.MappingStartEvent)
        ):
            raise ValueError("invalid YAML structure")
        self.depth += 1
        node = super().compose_node(parent, index)
        self.depth -= 1
        return node

    def construct_mapping(self, node, deep=False):
        result = {}
        for key, value in self.construct_pairs(node, deep=True):
            if type(key) is not str or key in result:
                raise ValueError("expected unique string keys")
            result[key] = value
        return result


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _scorer(expression: str | None) -> Callable[[Mapping], float]:
    """Interpret only bounded arithmetic on primitive floats. No eval or compile."""
    if expression is None:
        return lambda row: 0.0
    if type(expression) is not str or not re.fullmatch(r"[a-z0-9_E.()+*/ -]{1,256}", expression):
        raise ValueError("invalid score expression")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid score expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("score expression too complex")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in METRICS:
            return operator.itemgetter(node.id)
        if isinstance(node, ast.Constant):
            value = _number(node.value, 1e6)
            return lambda row: value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = visit(node.operand)
            return (lambda row: -operand(row)) if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op, left, right = _BINARY[type(node.op)], visit(node.left), visit(node.right)

            def apply(row):
                try:
                    result = op(left(row), right(row))
                except ArithmeticError as exc:
                    raise ValueError("invalid score arithmetic") from exc
                if not math.isfinite(result):
                    raise ValueError("nonfinite score")
                return result

            return apply
        raise ValueError("forbidden score operation or field")

    return visit(tree.body)


@dataclass(frozen=True)
class DataRecipeCandidate:
    """Minimum quality thresholds, relative draw weights and absolute draw caps."""

    recipe_id: str
    filters: Mapping[str, float] = field(default_factory=dict)
    source_weights: Mapping[str, float] = field(default_factory=lambda: {REAL: 1.0})
    max_per_family_cap: int | None = None
    max_per_category_cap: int | None = None
    optional_score_expr: str | None = None

    def __post_init__(self):
        if type(self.recipe_id) is not str or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,64}", self.recipe_id
        ):
            raise ValueError("invalid recipe_id")
        for key, allowed, maximum in (("filters", METRICS, 1), ("source_weights", SOURCES, 1e6)):
            values = getattr(self, key)
            if not isinstance(values, Mapping) or set(values) - set(allowed):
                raise ValueError(f"invalid {key}")
            clean = {k: _number(v, maximum) for k, v in values.items()}
            object.__setattr__(self, key, MappingProxyType(clean))
        if not any(self.source_weights.values()):
            raise ValueError("empty source mix")
        for cap in (self.max_per_category_cap, self.max_per_family_cap):
            if cap is not None:
                _positive(cap, "cap")
        _scorer(self.optional_score_expr)

    @classmethod
    def from_yaml(cls, text: str) -> DataRecipeCandidate:
        if type(text) is not str or len(text) > 4096:
            raise ValueError("invalid recipe size")
        try:
            values = yaml.load(text, Loader=_RecipeLoader)
            if not isinstance(values, dict) or "source_weights" not in values:
                raise ValueError("expected a recipe mapping with source_weights")
            return cls(**values)
        except (yaml.YAMLError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("invalid recipe YAML or unexpected field") from exc

    def as_dict(self) -> dict:
        return {
            **vars(self),
            "filters": dict(self.filters),
            "source_weights": dict(self.source_weights),
        }

    def recipe_digest(self) -> str:
        return _digest(self.as_dict())


def recipe_digest(recipe: DataRecipeCandidate) -> str:
    """SHA-256 of the complete canonical recipe, including its identifier."""
    return recipe.recipe_digest()


def _rows(pool, split):
    rows = []
    ids, lineages = set(), set()
    keys = {"asset_id", "lineage_id", "family_id", "split"}
    train = split == "dev_train"
    keys.update(("category", "source", *METRICS) if train else ("hard",))
    for raw in pool:
        if not isinstance(raw, Mapping) or set(raw) != keys or raw["split"] != split:
            raise ValueError(f"expected only {split} feature rows with the required fields")
        row = dict(raw)
        for k in keys - set(METRICS) - {"hard"}:
            s = row[k]
            if type(s) is not str or not s.strip() or s != s.strip():
                raise ValueError(f"invalid {k}")
        if row["asset_id"] in ids or row["lineage_id"] in lineages:
            raise ValueError("duplicate asset or lineage in pool")
        ids.add(row["asset_id"])
        lineages.add(row["lineage_id"])
        if train:
            if row["source"] not in SOURCES:
                raise ValueError("invalid training source")
            for metric in METRICS:
                row[metric] = _number(row[metric])
        elif type(row["hard"]) is not bool:
            raise ValueError("missing boolean hard mask")
        rows.append(row)
    if not rows or not train and not any(r["hard"] for r in rows):
        raise ValueError("empty split or hard slice")
    return sorted(rows, key=operator.itemgetter("asset_id"))


def _quotas(weights, budget):
    # Largest remainders with exact decimal ratios and stable source tie breaks.
    amounts = {s: Fraction(str(w)) for s, w in weights.items() if w}
    total = sum(amounts.values())
    ideal = {s: w * budget / total for s, w in amounts.items()}
    counts = {s: int(n) for s, n in ideal.items()}
    order = sorted(ideal, key=lambda s: (counts[s] - ideal[s], s))
    for s in order[: budget - sum(counts.values())]:
        counts[s] += 1
    return {s: counts[s] for s in sorted(counts) if counts[s]}


def _capped_selection(options, remaining, caps, rng):
    """Pick the highest ranked feasible partial epoch under intersecting caps."""
    first = [row for s, n in remaining.items() for row in options[s][:n]]
    if all(
        all(count <= limits[k] for k, count in Counter(r[key] for r in first).items())
        for key, limits in caps.items()
    ):
        return first

    # Greedy ranking can strand a second source in a full family/category.
    # Only solve the constrained remainder when independent top-k violates a cap.
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    bounds = {("source", s): (n, n) for s, n in remaining.items()}
    for key, limits in caps.items():
        bounds.update({(key, group): (0, n) for group, n in limits.items()})
    index = {k: i for i, k in enumerate(bounds)}
    items, costs, row_indices, columns = [], [], [], []
    for s, n in remaining.items():
        if not n:
            continue
        for rank, row in enumerate(options[s]):
            for key in ("source", *caps):
                row_indices.append(index[key, row[key]])
                columns.append(len(items))
            items.append(row)
            costs.append(rank + rng.random() / len(first))
    matrix = csc_matrix(
        (np.ones(len(columns)), (row_indices, columns)), shape=(len(bounds), len(items))
    )
    result = milp(
        costs,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, *zip(*bounds.values())),
        options={"mip_rel_gap": 0.0, "node_limit": 10_000},
    )
    if not result.success:
        raise ValueError("infeasible family or category caps or solver limit reached")
    return [r for r, take in zip(items, result.x, strict=True) if take > 0.5]


def materialize_training_manifest(
    pool: Iterable[Mapping], recipe: DataRecipeCandidate, budget: int, seed: int
) -> list[str]:
    """Return exactly budget ordered asset IDs or fail before a training call.

    Per source, draw complete shuffled epochs before the ranked partial epoch.
    Thus a roster can be smaller than the draw budget without dropping real
    coverage. Every repetition counts toward both caps. Duplicate lineage
    variants are forbidden even when filtered out. Input order is immaterial.
    """
    _positive(budget, "budget")
    if type(seed) is not int:
        raise ValueError("expected integer seed")
    rows = _rows(pool, "dev_train")
    rng = random.Random(seed)
    quotas = _quotas(recipe.source_weights, budget)
    rank = _scorer(recipe.optional_score_expr)
    options = defaultdict(list)
    for row in rows:
        if row["source"] in quotas and all(row[k] >= v for k, v in recipe.filters.items()):
            options[row["source"]].append(row)
    caps = {}
    for key, cap in (
        ("family_id", recipe.max_per_family_cap),
        ("category", recipe.max_per_category_cap),
    ):
        if cap is not None:
            caps[key] = {r[key]: cap for r in rows}
    remaining, epochs = {}, {}
    for source, n in quotas.items():
        batch = options[source]
        if not batch:
            raise ValueError("no eligible assets for requested source")
        rng.shuffle(batch)
        batch.sort(key=rank, reverse=True)
        epochs[source], remaining[source] = divmod(n, len(batch))
        for key, limits in caps.items():
            for row in batch:
                limits[row[key]] -= epochs[source]
                if limits[row[key]] < 0:
                    raise ValueError("infeasible full-epoch caps")
    tail = defaultdict(list)
    for row in _capped_selection(options, remaining, caps, rng):
        tail[row["source"]].append(row)
    schedule = []
    for source, n in quotas.items():
        stream, batch = [], options[source]
        for _ in range(epochs[source]):
            rng.shuffle(batch)
            stream.extend(batch)
        rng.shuffle(tail[source])
        stream.extend(tail[source])
        if len(stream) != n:
            raise ValueError("inexact source quota")
        schedule.extend(((i + 0.5) / n, source, r) for i, r in enumerate(stream))
    for key, cap in (
        ("family_id", recipe.max_per_family_cap),
        ("category", recipe.max_per_category_cap),
    ):
        if cap and max(Counter(r[key] for _, _, r in schedule).values()) > cap:
            raise ValueError("draw cap exceeded")
    return [r["asset_id"] for _, _, r in sorted(schedule)]


def _baselines(pool, budget):
    counts = Counter(row["source"] for row in pool)
    synthetic = {s: counts[s] for s in SYNTHETIC if counts[s]}
    if budget % 10 or not 0 < counts[REAL] <= budget * 9 // 10 or not synthetic:
        raise ValueError("need exact 10% synthetic draws and full curated real coverage")
    weights = {REAL: 9 * sum(synthetic.values()), **synthetic}
    return {
        PURE: DataRecipeCandidate(PURE),
        FIXED: DataRecipeCandidate(FIXED, source_weights=weights),
    }


def _diagnostics(rows, ranks):
    """Validate the full query grid before computing any slice."""
    if not isinstance(ranks, Mapping) or ranks.keys() != {r["asset_id"] for r in rows}:
        raise ValueError("incomplete or mispaired query IDs")
    if any(type(v) is not int or not 1 <= v <= len(rows) for v in ranks.values()):
        raise ValueError("invalid retrieval rank")
    slices = {}
    for name, hard in (("overall", None), ("hard", True), ("easy", False)):
        values = [ranks[r["asset_id"]] for r in rows if hard is None or r["hard"] == hard]
        if values:
            hits = values.count(1)
            slices[name] = {
                "queries": len(values),
                "misses": len(values) - hits,
                "r1_pct": 100 * hits / len(values),
            }
    return slices


def _dev_key(trial):
    d = trial["diagnostics"]
    return d["overall"]["r1_pct"], d["hard"]["r1_pct"]


def _context(pool, budget):
    stats = {}
    for s in SOURCES:
        group = [r for r in pool if r["source"] == s]
        if group:
            stats[s] = {
                "count": len(group),
                "mean_quality": {
                    k: round(math.fsum(r[k] for r in group) / len(group), 4) for k in METRICS
                },
            }
    return {
        "instruction": "Maximize validation R@1, then hard R@1. Return only one YAML mapping. "
        "Include recipe_id (short slug) and source_weights (nonnegative relative draw counts). "
        "You can use filters (minimum scores in [0,1]), max_per_family_cap and max_per_category_cap "
        "(positive integer draw limits), optional_score_expr (descending rank with only quality "
        "names, numbers, parentheses and + - * /). All scores are higher-is-better. "
        "Every draw counts toward the caps, including repeated epochs.",
        "budget": budget,
        "metrics": METRICS,
        "sources": stats,
        "families": len({r["family_id"] for r in pool}),
        "categories": len({r["category"] for r in pool}),
    }


def _proposal(context, rng, history, trial):
    """Random initialization and mutation use one DSL, sampler and validity test."""
    sources = list(context["sources"])
    weights = {s: rng.randint(0, 20) for s in sources}
    if rng.random() < 0.75:
        weights[REAL] += rng.randint(20, 120)
    if not any(weights.values()):
        weights[REAL] = 1
    filters = {m: round(rng.random(), 3) for m in METRICS if rng.random() < 0.35}

    def arithmetic(operators):
        if not operators:
            return rng.choice((*METRICS, str(round(rng.uniform(0, 2), 3))))
        if rng.random() < 0.1:
            return f"-({arithmetic(operators - 1)})"
        left = rng.randrange(operators)
        op = rng.choice("+-*/")
        return f"({arithmetic(left)} {op} {arithmetic(operators - left - 1)})"

    expr = None if rng.random() < 0.25 else arithmetic(rng.randrange(7))

    def cap(groups):
        n = context["budget"]
        return rng.choice([None, rng.randint(math.ceil(n / context[groups]), n)])

    proposal = {
        "filters": filters,
        "source_weights": weights,
        "optional_score_expr": expr,
        "max_per_family_cap": cap("families"),
        "max_per_category_cap": cap("categories"),
    }
    if history and rng.random() < 0.8:
        parent = max(history, key=_dev_key)
        mutation = parent["recipe"].copy()
        # More exploration if hard queries account for most of the remaining misses.
        errors = parent["diagnostics"]
        fraction = errors["hard"]["misses"] / max(1, errors["overall"]["misses"])
        for name in rng.sample(list(proposal), 1 + int(2 * fraction)):
            mutation[name] = proposal[name]
        proposal = mutation
    proposal["recipe_id"] = f"trial_{trial}"
    return DataRecipeCandidate.from_yaml(_json(proposal))


def _search_trial(pool, context, history, rng, trial, seed, chat, arm):
    """At most one external proposal. Rejection costs the slot, filled by a blind draw."""
    used = {row["manifest_sha256"] for row in history}
    adaptive = history if arm == AGENT and chat is None else []
    if chat is not None:
        try:
            text = chat(_json({**context, "trial": trial, "dev_history": history}))
            recipe = DataRecipeCandidate.from_yaml(text)
            ids = materialize_training_manifest(pool, recipe, context["budget"], seed)
            if _digest(ids) not in used:
                return recipe, ids, "endpoint"
        except (ValueError, OSError, KeyError, IndexError):
            pass
    for _ in range(64):
        try:
            recipe = _proposal(context, rng, adaptive, trial)
            ids = materialize_training_manifest(pool, recipe, context["budget"], seed)
        except ValueError:
            continue
        if _digest(ids) in used:
            continue
        method = "evolution" if adaptive else "random"
        return recipe, ids, "rejected_random_fallback" if chat is not None else method
    # Tiny pools can have fewer distinct schedules than trials. Keep the
    # evaluation count fixed with an unrestricted draw from the same DSL.
    weights = {s: rng.randint(1, 100) for s in context["sources"]}
    recipe = DataRecipeCandidate(f"trial_{trial}", source_weights=weights)
    ids = materialize_training_manifest(pool, recipe, context["budget"], seed)
    return recipe, ids, "random_fallback_repeat" if _digest(ids) in used else "random_fallback"


def _ci95(numerators, denominator):
    """Exact linear interpolation at 1/40 and 39/40, rounding only the final pp."""
    values = sorted(numerators)
    limits = []
    for tail in (1, 39):
        i, r = divmod((len(values) - 1) * tail, 40)
        interpolated = (40 - r) * values[i] + r * values[i + 1]
        limits.append(float(Fraction(100 * interpolated, 40 * denominator)))
    return limits


def _paired(galleries, predictions, seed, reference=FIXED):
    """Paired R@1 contrasts in pp, conditional on fixed galleries and training seeds.

    Resample queries within gallery, retaining the same ID for all arms and seeds.
    Use integer paired hit differences before averaging to preserve ties at zero.
    """
    rng = np.random.default_rng(seed)
    results = {arm: {} for arm in ARMS}
    for scope in ("overall", "hard"):
        groups = {
            name: [q["asset_id"] for q in queries if scope == "overall" or q["hard"]]
            for name, queries in galleries.items()
        }
        # A common integer denominator preserves exact zero even across unequal galleries.
        size = math.lcm(*(len(ids) for ids in groups.values()))
        denominator = size * len(SEEDS) * len(groups)
        draws = np.zeros((len(ARMS), BOOTSTRAPS), dtype=object)
        by_gallery = {}
        points = [Fraction(0) for _ in ARMS]
        for name, ids in groups.items():
            n = len(ids)
            hits = np.array(
                [
                    [sum(predictions[arm, s, name][i] == 1 for s in SEEDS) for i in ids]
                    for arm in ARMS
                ]
            )
            diff = hits - hits[ARMS.index(reference)]
            by_gallery[name] = [
                float(Fraction(int(total) * 100, n * len(SEEDS))) for total in diff.sum(axis=1)
            ]
            for j, total in enumerate(hits.sum(axis=1)):
                points[j] += Fraction(int(total) * 100, n * len(SEEDS) * len(galleries))
            counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
            draws += (diff @ counts.T).astype(object) * (size // n)
        for j, arm in enumerate(ARMS):
            results[arm][scope] = {
                "r1_pct": float(points[j]),
                "delta_pp": float(points[j] - points[ARMS.index(reference)]),
                "ci95_pp": _ci95(draws[j], denominator),
                "gallery_delta_pp": {name: values[j] for name, values in by_gallery.items()},
            }
    return results


def _locked_statistics(galleries, predictions, seed, fixed):
    """Summarize the complete gallery × seed grid without re-ranking a subsample.

    SD measures variation between cells, using n−1. The paired query bootstrap
    conditions on all fitted models. Reuse identical draws for each reference.
    """
    scores = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for scope in ("overall", "hard"):
            cells = []
            for name, rows in galleries.items():
                ids = [r["asset_id"] for r in rows if scope == "overall" or r["hard"]]
                for s in SEEDS:
                    hits = sum(predictions[arm, s, name][i] == 1 for i in ids)
                    cells.append(Fraction(hits * 100, len(ids)))
            scores[arm][scope] = cells
    contrasts = {}
    for ref in (FIXED, RANDOM, PURE):
        paired = fixed if ref == FIXED else _paired(galleries, predictions, seed, ref)
        contrasts[ref] = {}
        for scope, cells in scores[AGENT].items():
            differences = [a - b for a, b in zip(cells, scores[ref][scope], strict=True)]
            contrasts[ref][scope] = {
                **paired[AGENT][scope],
                "sd_delta_pp": statistics.stdev(differences),
            }
    return {
        "cells": [[g, s] for g in galleries for s in SEEDS],
        "arms": {
            arm: {
                scope: {
                    "r1_pct": fixed[arm][scope]["r1_pct"],
                    "sd_pct": statistics.stdev(cells),
                    "cell_r1_pct": list(map(float, cells)),
                }
                for scope, cells in values.items()
            }
            for arm, values in scores.items()
        },
        "agent_minus": contrasts,
    }


def _decision(results, challenger):
    gates = {}
    for arm in (RANDOM, AGENT):
        overall, hard = results[arm]["overall"], results[arm]["hard"]
        gates[arm] = {
            "gain_at_least_2pp": overall["delta_pp"] >= 2,
            "positive_ci": overall["ci95_pp"][0] > 0,
            "no_hard_regression": min(hard["gallery_delta_pp"].values()) >= 0,
        }
    # The single primary challenger was named on dev, before seeing any test ranks.
    chosen = challenger if all(gates[challenger].values()) else FIXED
    return {
        "reference": FIXED,
        "paired": results,
        "gates": gates,
        "challenger": challenger,
        "selected_arm": chosen,
    }


class _Journal:
    """Append a SHA-256 chain, or check every recomputed event against it."""

    def __init__(self, stream, replay):
        self.stream = stream
        self.replay = replay
        self.head = "0" * 64
        self.saved = self._next()

    def _next(self):
        if self.replay and (line := self.stream.readline()):
            event = json.loads(line)
            if not isinstance(event, dict) or line != _json(event) + "\n":
                raise ValueError("noncanonical audit record")
            return event
        return None

    def emit(self, phase, **fields):
        event = {"phase": phase, "previous_sha256": self.head, **fields}
        self.head = event["sha256"] = _digest(event)
        if self.replay:
            if _json(self.saved) != _json(event):
                raise ValueError(f"invalid replay at {phase}")
            self.saved = self._next()
        else:
            self.stream.write(_json(event) + "\n")
            self.stream.flush()
            if phase in ("lock", "freeze", "decision"):
                os.fsync(self.stream.fileno())


def _adapter_digest(adapter):
    # Exclude the absolute checkout location, including inside comprehension code.
    def portable(code):
        consts = tuple(portable(c) if isinstance(c, CodeType) else c for c in code.co_consts)
        return code.replace(co_filename="", co_consts=consts)

    if not callable(adapter):
        raise TypeError("expected callable adapter")
    code = getattr(adapter, "__code__", None) or getattr(adapter.__call__, "__code__", None)
    if code is None:
        raise ValueError("provide a Python adapter and its pinned artifact digest")
    return hashlib.sha256(marshal.dumps(portable(code), 2)).hexdigest()


class LocalRecipeCoder:
    """Offline Qwen chat transport. The model receives only the harness's dev JSON.

    The host pins the checkpoint and selects the visible device. There is one
    generation per proposal, including rejected answers. Preserve the transcript
    separately from the manifest journal to audit sampling and rejections.
    """

    system = (
        "Design training data recipes for text-to-3D retrieval. Use the development replay "
        "and easy/hard failure counts to improve on earlier attempts. Explore different "
        "mixtures, then refine the best. Give a distinct mix on every trial. "
        "Respond with ONE YAML mapping, no explanation or markdown. Required keys are "
        "recipe_id and source_weights, a mapping of exact source names to numbers. "
        "Optional filters are minimums applied to ALL sources. Leave enough eligible "
        "assets in each source to preserve diversity. All complete epochs are shuffled. "
        "An optional_score_expr string ranks the remaining partial epoch. Omit caps "
        "unless confident that every repeated draw fits. Never repeat a previous schedule."
    )

    def __init__(self, checkpoint: Path, *, seed: int, device="cuda:0"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.seed = seed
        self.transcript = []
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
        ).eval()

    def __call__(self, prompt: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        length = inputs["input_ids"].shape[1]
        seed = self.seed + len(self.transcript)
        with torch.inference_mode():
            torch.manual_seed(seed)
            tokens = self.model.generate(
                **inputs, max_new_tokens=256, do_sample=True, temperature=0.65, top_p=0.9
            )[0, length:]
        answer = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        self.transcript.append(
            {
                "messages": messages,
                "seed": seed,
                "input_tokens": length,
                "output_tokens": len(tokens),
                "answer": answer,
            }
        )
        fenced = re.fullmatch(r"```(?:yaml|yml|json)?\s*\n(.*?)\n```", answer, re.DOTALL)
        return fenced[1] if fenced else answer


def _view_indices(indices, assets, views, seed):
    """Cycle through all orbit views per asset, with seeded starting offsets."""
    offsets = np.random.default_rng(seed).integers(views, size=assets)
    for i in indices:
        yield i * views + int(offsets[i] % views)
        offsets[i] += 1


def fit_recipe_probes(pool, ids, config):
    """Fit fresh v1 heads on a FrozenPool, honoring the exact ordered DSL draws.

    The standard probe sampler shuffles the entire input pool. Here each draw
    contributes one caption / image pair and one calibrated depth / normal view.
    The two heads see identical asset quotas, including repeated exposures.
    """
    import torch
    from torch.nn import functional as F

    from meshforge.eval.geometry_ablation import DenseDecoder
    from meshforge.eval.retrieval_ablation import DualAdapter, _contrastive_loss

    if len(ids) != config.batch_size * config.steps or pool.views != 4:
        raise ValueError("expected exact draw budget and four views")
    lookup = {uid: i for i, uid in enumerate(pool.ids)}
    if len(lookup) != len(pool.ids) or not lookup.keys() >= set(ids):
        raise ValueError("expected unique training features for all draws")
    indices = [lookup[i] for i in ids]
    dense = list(_view_indices(indices, len(lookup), pool.views, config.seed))
    torch.manual_seed(config.seed)
    decoder = DenseDecoder(tuple(x.shape[1] for x in pool.pyramid)).to(pool.device)
    adapter = DualAdapter(pool.images.shape[1], pool.texts.shape[1]).to(pool.device)
    losses = {}
    for name, head, order in (("geometry", decoder, dense), ("retrieval", adapter, indices)):
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for idx in torch.tensor(order, device=pool.device).split(config.batch_size):
            if name == "geometry":
                pred, normals = pool.predict(decoder, idx)
                depth, target = pool.depth[idx], pool.normal[idx]
                valid = depth > 0
                cos = (normals * F.normalize(target, dim=1)).sum(dim=1)
                loss = F.smooth_l1_loss(pred[valid].log(), depth[valid].log())
                loss = loss + (1 - cos[target.norm(dim=1) > 0]).mean()
            else:
                logits = adapter(pool.images[idx], pool.texts[idx])
                labels = pool.labels[idx]
                loss = _contrastive_loss(logits / 0.07, labels[:, None] == labels[None, :])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses[name] = float(loss.detach())
    return decoder.eval(), adapter.eval(), losses


class RecipeSearchHarness:
    """Run one study per fresh, access-controlled output directory.

    trainer(tuple_of_ordered_draw_ids, seed) returns a fitted model. Each
    judge(model, tuple_of_query_ids) returns {asset_id: one_based_rank}. Dev
    and locked judges use the same frozen metric in separate data contexts.
    Supply SHA-256s binding the actual training and judging artifacts, feature
    stores and configs. The host must verify these external artifacts and hold
    exclusive write access to the run directory. Keep the returned audit hash.
    When supplied, fixed_synthetic_ids pins the v1.2 random 40 from a single
    generator for the fixed arm alone. Both search arms see the full dev pool.
    """

    def __init__(
        self,
        dev_train,
        dev_val,
        locked_test_galleries,
        *,
        trainer: Callable,
        dev_judge: Callable,
        test_judge: Callable,
        trainer_sha256: str,
        judge_sha256: str,
        budget: int,
        output_dir: Path,
        trials: int = 12,
        seed: int = 1203,
        fixed_synthetic_ids: Iterable[str] | None = None,
    ):
        _positive(budget, "budget")
        _positive(trials, "trials")
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid seed")
        for digest in (trainer_sha256, judge_sha256):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("missing SHA-256 artifact commitment")
        self._train = _rows(dev_train, "dev_train")
        self._val = _rows(dev_val, "dev_val")
        if len(locked_test_galleries) < 2 or not all(
            type(name) is str and name.strip() for name in locked_test_galleries
        ):
            raise ValueError("expected multiple named galleries")
        self._galleries = {
            name: _rows(rows, "locked_test") for name, rows in sorted(locked_test_galleries.items())
        }
        for key in ("asset_id", "lineage_id", "family_id"):
            seen = set()
            for rows in (self._train, self._val, *self._galleries.values()):
                values = {r[key] for r in rows}
                if seen & values:
                    raise ValueError(f"cross-split {key} leakage")
                seen.update(values)
        self._fixed_ids = None
        if fixed_synthetic_ids is not None:
            ids = list(fixed_synthetic_ids)
            available = {r["asset_id"] for r in self._train if r["source"] == SYNTHETIC[0]}
            if (
                len(ids) != 40
                or len(set(ids)) != 40
                or not available.issuperset(ids)
                or sum(r["source"] == REAL for r in self._train) != 180
                or budget != 360 * 16
            ):
                raise ValueError("expected v1.2 roster with 180 real and 40 generator IDs")
            self._fixed_ids = tuple(sorted(ids))
        _baselines(self._baseline_pool(), budget)
        if dev_judge is test_judge or (
            hasattr(dev_judge, "__self__")
            and dev_judge.__self__ is getattr(test_judge, "__self__", None)
        ):
            raise ValueError("use separate dev and test judges")
        self._trainer, self._dev_judge, self._test_judge = trainer, dev_judge, test_judge
        self._pinned_adapters = (trainer, dev_judge, test_judge)
        self._trainer_sha256, self._judge_sha256 = trainer_sha256, judge_sha256
        self._budget, self._trials, self._seed = budget, trials, seed
        self.history_path = Path(output_dir) / "search_history.jsonl"
        self._lock = _digest(self._protocol())
        self._started = False

    @property
    def lock_sha256(self):
        return self._lock

    def _baseline_pool(self):
        if self._fixed_ids is None:
            return self._train
        return [
            row
            for row in self._train
            if row["source"] == REAL or row["asset_id"] in self._fixed_ids
        ]

    def _protocol(self):
        return {
            "version": 1,
            **({"fixed_synthetic_ids": self._fixed_ids} if self._fixed_ids is not None else {}),
            "dev_train_sha256": _digest(self._train),
            "dev_val_sha256": _digest(self._val),
            "test_sha256": _digest(self._galleries),
            "trainer_sha256": self._trainer_sha256,
            "judge_sha256": self._judge_sha256,
            "adapters_sha256": [
                _adapter_digest(fn) for fn in (self._trainer, self._dev_judge, self._test_judge)
            ],
            "budget": self._budget,
            "trials": self._trials,
            "manifest_seed": self._seed,
            "dev_seed": self._seed,
            "test_seeds": SEEDS,
            "bootstrap_seed": self._seed,
            "proposal_seeds": {arm: f"{self._seed}:{arm}" for arm in (RANDOM, AGENT)},
            "resamples": BOOTSTRAPS,
            "arms": ARMS,
        }

    def _verify(self):
        current = (self._trainer, self._dev_judge, self._test_judge)
        if any(a is not b for a, b in zip(current, self._pinned_adapters, strict=True)) or (
            _digest(self._protocol()) != self._lock
        ):
            raise ValueError("study lock changed")

    def run(self, chat: Callable[[str], str] | None = None) -> dict:
        """Default to deterministic evolution. A failed run cannot reopen the test set."""
        self._verify()
        if self._started:
            raise RuntimeError("study already started")
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("x", encoding="utf-8") as stream:
            self._started = True
            return self._execute(_Journal(stream, False), chat)

    def replay(self, *, expected_sha256: str | None = None) -> dict:
        """Rebuild manifests, winners, paired intervals and the gate without any fits."""
        self._verify()
        with self.history_path.open(encoding="utf-8") as stream:
            try:
                audit = _Journal(stream, True)
                result = self._execute(audit, None)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("incomplete or malformed audit") from exc
            if (
                audit.saved is not None
                or expected_sha256 is not None
                and expected_sha256 != audit.head
            ):
                raise ValueError("unexpected audit tail or digest")
            return result

    def _develop(self, audit, chat):
        baseline_pool = self._baseline_pool()
        baselines = _baselines(baseline_pool, self._budget)
        context = _context(self._train, self._budget)
        query_ids = tuple(r["asset_id"] for r in self._val)
        winners = {}
        for arm in ARMS:
            history = []
            rng = random.Random(f"{self._seed}:{arm}")
            for trial in range(1, 1 + (1 if arm in baselines else self._trials)):
                if arm in baselines or audit.replay:
                    if arm in baselines:
                        recipe, method = baselines[arm], "fixed"
                    else:
                        recipe = DataRecipeCandidate(**audit.saved["recipe"])
                        method = audit.saved["method"]
                    ids = materialize_training_manifest(
                        baseline_pool if arm in baselines else self._train,
                        recipe,
                        self._budget,
                        self._seed,
                    )
                else:
                    recipe, ids, method = _search_trial(
                        self._train,
                        context,
                        history,
                        rng,
                        trial,
                        self._seed,
                        chat if arm == AGENT else None,
                        arm,
                    )
                if audit.replay:
                    ranks = audit.saved["ranks"]
                else:
                    self._verify()
                    model = self._trainer(tuple(ids), self._seed)
                    self._verify()
                    ranks = self._dev_judge(model, query_ids)
                    del model
                summary = {
                    "trial": trial,
                    "method": method,
                    "recipe": recipe.as_dict(),
                    "recipe_sha256": recipe_digest(recipe),
                    "manifest_sha256": _digest(ids),
                    "seed": self._seed,
                    "diagnostics": _diagnostics(self._val, ranks),
                }
                # Only this projection of the agent's own dev trials enters a prompt.
                history.append(summary)
                audit.emit("dev", arm=arm, sampled_ids=ids, ranks=dict(ranks), **summary)
                if arm not in winners or _dev_key(summary) > _dev_key(winners[arm]):
                    winners[arm] = {**summary, "sampled_ids": ids}
        return winners

    def _execute(self, audit, chat):
        audit.emit("lock", protocol=self._protocol(), lock_sha256=self._lock)
        winners = self._develop(audit, chat)
        challenger = max((RANDOM, AGENT), key=lambda arm: _dev_key(winners[arm]))
        frozen = {
            arm: {k: w[k] for k in ("trial", "recipe_sha256", "manifest_sha256")}
            for arm, w in winners.items()
        }
        self._verify()
        audit.emit("freeze", winners=frozen, challenger=challenger, lock_sha256=self._lock)
        predictions = {}
        for arm, winner in winners.items():
            for seed in SEEDS:
                if not audit.replay:
                    self._verify()
                    model = self._trainer(tuple(winner["sampled_ids"]), seed)
                for name, rows in self._galleries.items():
                    if audit.replay:
                        ranks = audit.saved["ranks"]
                    else:
                        self._verify()
                        ranks = self._test_judge(model, tuple(r["asset_id"] for r in rows))
                    diagnostics = _diagnostics(rows, ranks)
                    predictions[arm, seed, name] = dict(ranks)
                    audit.emit(
                        "test",
                        arm=arm,
                        seed=seed,
                        gallery=name,
                        ranks=dict(ranks),
                        hard_ids=[r["asset_id"] for r in rows if r["hard"]],
                        diagnostics=diagnostics,
                        **frozen[arm],
                    )
                if not audit.replay:
                    del model
        self._verify()
        decision = _decision(_paired(self._galleries, predictions, self._seed), challenger)
        decision["selected_recipe"] = winners[decision["selected_arm"]]["recipe"]
        audit.emit("decision", **decision)
        return {
            **decision,
            "locked_statistics": _locked_statistics(
                self._galleries, predictions, self._seed, decision["paired"]
            ),
            "winners": frozen,
            "lock_sha256": self._lock,
            "history_sha256": audit.head,
        }
