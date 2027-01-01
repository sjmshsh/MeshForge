"""Offline feature-probe study and adversarial checks for the locked recipe loop."""

import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from meshforge.curation import recipe_search as rs
from meshforge.curation.recipe_search import (
    DataRecipeCandidate,
    RecipeSearchHarness,
    materialize_training_manifest,
    recipe_digest,
)


def training_row(uid, family, category, source, *metrics):
    return {
        "asset_id": uid,
        "lineage_id": f"root-{uid}",
        "family_id": family,
        "category": category,
        "source": source,
        "split": "dev_train",
        **dict(zip(rs.METRICS, metrics or (0.8,) * 4, strict=True)),
    }


def queries(prefix, n, split="locked_test"):
    return [
        {
            "asset_id": f"{prefix}-{i:03}",
            "family_id": f"{prefix}-f{i}",
            "lineage_id": f"{prefix}-l{i}",
            "split": split,
            "hard": i % 4 == 0,
        }
        for i in range(n)
    ]


def features():
    rng = np.random.default_rng(710)
    train = []
    for s, count in zip(rs.SOURCES, (60, 36, 36, 24), strict=True):
        for i in range(count):
            train.append(
                training_row(
                    f"{s}-{i:03}",
                    f"{s}-f{i // 3}",
                    f"cat-{i // 3 % 8}",
                    s,
                    *rng.uniform(0.3, 1.0, 4).tolist(),
                )
            )
    return (
        train,
        queries("val", 72, "dev_val"),
        {f"sealed-{g}": queries(f"private-{g}", 100) for g in range(3)},
    )


class Fit:
    """Learn a text-to-visual ridge map, with one seeded perturbation per draw."""

    def __init__(self, train, events):
        self.events = events
        rng = np.random.default_rng(123)
        self.pairs = {}
        for r in train:
            x = rng.normal(size=12)
            # Synthetic sources over-represent a domain common in validation.
            shift = [0.0, 0.7, 1.0, 0.25][rs.SOURCES.index(r["source"])]
            y = (1 - shift) * x + shift * np.roll(x, 1)
            noise = 1 - r["trimodal_alignment"] * r["topology"]
            self.pairs[r["asset_id"]] = x, y + noise * rng.normal(size=12)

    def __call__(self, ids, seed):
        self.events.append(("fit", ids, seed))
        x, y = np.array([self.pairs[i] for i in ids]).transpose(1, 0, 2)
        x += np.random.default_rng(seed).normal(0, 0.2, x.shape)
        return np.linalg.solve(x.T @ x + np.eye(12), x.T @ y)


class Judge:
    """Independent stores with the same full-gallery cosine ranking code."""

    def __init__(self, rows, events, phase):
        self.events, self.phase = events, phase
        rng = np.random.default_rng(512 if phase == "dev" else 513)
        self.pairs = {}
        for row in rows:
            x = rng.normal(size=12)
            shift = 0.64 if phase == "dev" else 0.08
            y = (1 - shift) * x + shift * np.roll(x, 1)
            sigma = 1.35 if row["hard"] else 0.8
            self.pairs[row["asset_id"]] = x, y + rng.normal(0, sigma, size=12)

    def __call__(self, model, ids):
        self.events.append((self.phase, ids))
        x, y = np.array([self.pairs[i] for i in ids]).transpose(1, 0, 2)
        similarity = x @ model @ (y / np.linalg.norm(y, axis=1, keepdims=True)).T
        ranks = 1 + (similarity > similarity.diagonal()[:, None]).sum(axis=1)
        return dict(zip(ids, ranks.tolist(), strict=True))


def study(directory, *, data=None, events=None, **options):
    train, val, galleries = data or features()
    if events is None:
        events = []
    args = {
        "trainer": Fit(train, events),
        "dev_judge": Judge(val, events, "dev"),
        "test_judge": Judge([r for group in galleries.values() for r in group], events, "test"),
        "trainer_sha256": hashlib.sha256(b"toy-ridge-12-seed123").hexdigest(),
        "judge_sha256": hashlib.sha256(b"toy-cosine-12-seeds512-513").hexdigest(),
        "budget": 100,
        "output_dir": directory,
    }
    return RecipeSearchHarness(train, val, galleries, **{**args, **options})


def read_events(harness):
    return [json.loads(line) for line in harness.history_path.read_text().splitlines()]


def test_canonical_yaml_score_and_input_order():
    yaml = """recipe_id: rank
filters: {topology: 0.4}
source_weights:
  real_curated: 1
optional_score_expr: "2 * trimodal_alignment + (multiview_consistency - 0.3) / uv_jacobian"
"""
    recipe = DataRecipeCandidate.from_yaml(yaml)
    canonical = json.dumps(recipe.as_dict(), sort_keys=True, separators=(",", ":"))
    assert recipe_digest(recipe) == hashlib.sha256(canonical.encode()).hexdigest()
    assert recipe.recipe_digest() == DataRecipeCandidate.from_yaml(canonical).recipe_digest()
    assert recipe_digest(recipe) != recipe_digest(DataRecipeCandidate("rank"))
    with pytest.raises(TypeError):
        recipe.filters["topology"] = 0
    pool = [
        training_row("low", "a", "one", rs.REAL, 0.8, 1, 0.1, 0.2),
        training_row("high", "b", "two", rs.REAL, 0.4, 1, 0.9, 0.8),
        training_row("filtered", "c", "three", rs.REAL, 0.39, 1, 1, 1),
    ]
    assert materialize_training_manifest(pool, recipe, 1, 1) == ["high"]
    assert materialize_training_manifest(reversed(pool), recipe, 1, 31) == ["high"]
    with pytest.raises(ValueError, match="arithmetic"):
        materialize_training_manifest(
            pool, DataRecipeCandidate("bad", optional_score_expr="1/0"), 2, 0
        )


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "open('anything')",
        "exec('pass')",
        "topology.__class__",
        "(lambda:1)()",
        "getattr(topology, 'x')",
        "x[0]",
        "globals()",
        "test_r1",
        "asset_id",
        "lineage_id",
        "locked_test_galleries",
        "sum(x for x in y)",
        "import os",
        "1 << 3",
        "2 ** 99999999",
        "3 // 2",
        "1e999",
        "1j",
        "1 if 1 else 2",
        "True",
        "1+" * 90 + "1",
        "1" * 257,
        "1 # comment",
        "topologｙ",
        "(x := 1)",
        "1\n+2",
    ],
)
def test_restricted_ast(expr):
    with pytest.raises(ValueError):
        DataRecipeCandidate("bad", optional_score_expr=expr)


@pytest.mark.parametrize(
    "override",
    [
        "budget: 100",
        "judge: custom",
        "trainer: other",
        "seed: 4",
        "split: dev_val",
        "locked_test_galleries: {}",
        "filters: {test_score: 0.9}",
        "filters: {topology: .nan}",
        "filters: {uv_jacobian: .inf}",
        "filters: {topology: -1}",
        "filters: {topology: true}",
        "filters: {topology: 1, topology: 0}",
        "filters: &id {topology: 0}",
        "filters: *x",
        "recipe_id: override",
        "max_per_family_cap: true",
        "max_per_category_cap: 0",
        "optional_score_expr: !!python/object/apply:os.system ['invalid']",
        "optional_score_expr: [topology]",
        "filters: " + "{x: " * 300 + "0" + "}" * 300,
        "optional_score_expr: " + "x" * 4100,
    ],
)
def test_reject_non_dsl_yaml(override):
    with pytest.raises(ValueError):
        DataRecipeCandidate.from_yaml(
            "recipe_id: try\nsource_weights: {real_curated: 1}\n" + override
        )


@pytest.mark.parametrize(
    "weights",
    [{}, {"unseen": 2}, {rs.REAL: -1}, {rs.REAL: 0}, {rs.REAL: float("nan")}, {rs.REAL: True}],
)
def test_reject_invalid_weights(weights):
    with pytest.raises(ValueError):
        DataRecipeCandidate("weights", source_weights=weights)


def test_exact_feasible_selection_and_fail_closed_caps():
    pool = [
        training_row("first", "shared", "one", rs.REAL, 1, 1, 1, 1),
        training_row("second", "alone", "two", rs.REAL),
        training_row("only", "shared", "one", rs.SYNTHETIC[0]),
    ]
    recipe = DataRecipeCandidate(
        "constrained",
        source_weights={rs.REAL: 1, rs.SYNTHETIC[0]: 1},
        optional_score_expr="topology",
        max_per_family_cap=1,
        max_per_category_cap=1,
    )
    ids = materialize_training_manifest(pool, recipe, 2, 7)
    assert set(ids) == {"second", "only"}
    assert ids == materialize_training_manifest(reversed(pool), recipe, 2, 7)
    with pytest.raises(ValueError, match="infeasible"):
        materialize_training_manifest(pool, recipe, 4, 7)
    with pytest.raises(ValueError, match="eligible"):
        materialize_training_manifest(pool[:2], recipe, 2, 7)
    with pytest.raises(ValueError, match="lineage"):
        materialize_training_manifest(pool + [dict(pool[0], asset_id="clone")], recipe, 2, 7)
    with pytest.raises(ValueError, match="dev_train"):
        materialize_training_manifest(pool + [dict(pool[1], split="dev_val")], recipe, 2, 7)


def test_caps_on_repeated_draws_and_seeded_ties():
    train = features()[0]
    index = {r["asset_id"]: r for r in train}
    recipe = DataRecipeCandidate("epochs", max_per_family_cap=5, max_per_category_cap=15)
    schedules = set()
    for seed in range(10):
        ids = materialize_training_manifest(train, recipe, 90, seed)
        assert len(ids) == 90 and len(set(ids)) == 60
        assert ids == materialize_training_manifest(train[::-1], recipe, 90, seed)
        for k, limit in (("family_id", 5), ("category", 15)):
            assert max(Counter(index[i][k] for i in ids).values()) <= limit
        schedules.add(tuple(ids))
    assert len(schedules) == 10


@pytest.mark.parametrize("key", ["asset_id", "lineage_id", "family_id"])
@pytest.mark.parametrize("source", ["train", "val", "gallery"])
def test_cross_split_isolation(tmp_path, key, source):
    train, val, galleries = features()
    target = {"train": train, "val": val, "gallery": galleries["sealed-1"]}[source]
    target[0][key] = galleries["sealed-0"][0][key]
    with pytest.raises(ValueError, match="cross-split"):
        study(tmp_path, data=(train, val, galleries))


def test_full_offline_study_and_replay(tmp_path):
    calls = []
    train, val, galleries = features()
    index = {r["asset_id"]: r for r in train}
    harness = study(tmp_path, data=(train, val, galleries), events=calls)
    result = harness.run()
    events = read_events(harness)
    assert [e["phase"] for e in events] == ["lock"] + ["dev"] * 26 + ["freeze"] + ["test"] * 36 + [
        "decision"
    ]
    dev, freeze, test = events[1:27], events[27], events[28:-1]
    assert Counter(e["arm"] for e in dev) == {rs.PURE: 1, rs.FIXED: 1, rs.RANDOM: 12, rs.AGENT: 12}
    assert Counter(c[0] for c in calls) == {"fit": 26 + 12, "dev": 26, "test": 36}
    assert all(c[0] != "test" for c in calls[:52])
    assert all(c[0] != "dev" for c in calls[52:])
    assert all(set(c[1]) == {r["asset_id"] for r in val} for c in calls if c[0] == "dev")
    for entry in dev:
        recipe = DataRecipeCandidate(**entry["recipe"])
        assert recipe_digest(recipe) == entry["recipe_sha256"]
        ids = entry["sampled_ids"]
        assert len(ids) == 100 and ids == materialize_training_manifest(train, recipe, 100, 1203)
        for key, cap in (
            ("category", recipe.max_per_category_cap),
            ("family_id", recipe.max_per_family_cap),
        ):
            assert max(Counter(index[i][key] for i in ids).values()) <= (cap or 100)
    real = {i for i, r in index.items() if r["source"] == rs.REAL}
    assert set(dev[0]["sampled_ids"]) == real and real <= set(dev[1]["sampled_ids"])
    assert sum(index[i]["source"] in rs.SYNTHETIC for i in dev[1]["sampled_ids"]) == 10
    assert any(row["method"] == "evolution" for row in dev)
    assert freeze["winners"] == result["winners"]
    for arm in rs.ARMS:
        best = max((e for e in dev if e["arm"] == arm), key=rs._dev_key)
        if arm in (rs.RANDOM, rs.AGENT):
            assert len({e["manifest_sha256"] for e in dev if e["arm"] == arm}) == 12
        selected = [e for e in test if e["arm"] == arm]
        assert len(selected) == 9
        assert {(e["gallery"], e["seed"]) for e in selected} == {
            (g, s) for g in galleries for s in rs.SEEDS
        }
        assert all(e["manifest_sha256"] == best["manifest_sha256"] for e in selected)
        assert all(e["recipe_sha256"] == best["recipe_sha256"] for e in selected)
    assert result["selected_arm"] == rs.FIXED
    assert result["selected_recipe"] == dev[1]["recipe"]
    before = len(calls)
    assert harness.replay(expected_sha256=result["history_sha256"]) == result
    assert len(calls) == before
    duplicate = study(tmp_path / "duplicate")
    assert duplicate.run() == result
    assert harness.history_path.read_bytes() == duplicate.history_path.read_bytes()
    with pytest.raises(RuntimeError):
        harness.run()
    with pytest.raises(FileExistsError):
        study(tmp_path).run()


def test_endpoint_sees_only_dev_history_and_invalid_answer_gets_no_extra_fits(
    tmp_path, monkeypatch
):
    import io
    import urllib.request

    from meshforge.synth.agent_pcg import OpenAIChat

    prompts, calls = [], []

    def respond(request, *, timeout):
        prompt = json.loads(request.data)["messages"][0]["content"][0]["text"]
        assert "sealed-" not in prompt and "private-" not in prompt
        assert "test" not in prompt and "judge_sha256" not in prompt
        assert not any(c[0] == "test" for c in calls)
        doc = json.loads(prompt)
        assert len(doc["dev_history"]) == len(prompts)
        assert all("hard" in item["diagnostics"] for item in doc["dev_history"])
        prompts.append(doc)
        recipe = {
            "recipe_id": "answer",
            "source_weights": {rs.REAL: 4, "operator_rescued": 1},
            "optional_score_expr": "topology * multiview_consistency",
        }
        if len(prompts) == 2:
            recipe["budget"] = 5000
        if len(prompts) == 3:
            recipe["optional_score_expr"] = "__import__('os')"
        reply = {"choices": [{"message": {"content": json.dumps(recipe)}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    chat = OpenAIChat("fixture", base_url="https://example.org/v1", api_key="fixture")
    harness = study(tmp_path, events=calls, trials=4)
    result = harness.run(chat)
    agent = [e for e in read_events(harness) if e["phase"] == "dev" and e["arm"] == rs.AGENT]
    assert [e["method"] for e in agent] == ["endpoint"] + ["rejected_random_fallback"] * 3
    assert all(len(c[1]) == 100 for c in calls if c[0] == "fit")
    assert sum(c[0] == "dev" for c in calls) == 10
    assert harness.replay() == result and len(prompts) == 4


def test_dev_invariant_under_replacement_of_sealed_galleries(tmp_path):
    def trace(directory, data):
        prompts = []
        harness = study(directory, data=data, trials=3)
        harness.run(lambda prompt: prompts.append(prompt) or "invalid")
        dev = [r for r in read_events(harness) if r["phase"] == "dev"]
        return harness.lock_sha256, prompts, [r["sampled_ids"] for r in dev]

    train, val, _ = features()
    first = trace(tmp_path / "one", features())
    second = trace(tmp_path / "two", (train, val, {g: queries(g, 48) for g in ("X", "Y")}))
    assert first[0] != second[0]
    assert first[1:] == second[1:]


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("_budget", 120),
        ("_seed", 4),
        ("_trials", 100),
        ("_trainer_sha256", "a" * 64),
        ("_judge_sha256", "b" * 64),
        ("_trainer", lambda *_: None),
        ("_dev_judge", lambda *_: {}),
    ],
)
def test_changed_protocol_rejected_before_fit(tmp_path, attribute, value):
    calls = []
    harness = study(tmp_path, events=calls)
    setattr(harness, attribute, value)
    with pytest.raises(ValueError, match="lock"):
        harness.run()
    assert not calls


def test_changed_hard_mask_and_incomplete_ranks_fail_closed(tmp_path):
    calls = []
    harness = study(tmp_path, events=calls, trials=1)

    def tamper(prompt):
        harness._galleries["sealed-0"][0]["hard"] = False
        return "recipe_id: changed\nsource_weights: {real_curated: 1}"

    with pytest.raises(ValueError, match="lock"):
        harness.run(tamper)
    assert not any(c[0] == "test" for c in calls)
    bad = study(tmp_path / "invalid", trials=1, test_judge=lambda model, ids: {ids[0]: 1})
    with pytest.raises(ValueError, match="mispaired"):
        bad.run()
    with pytest.raises(RuntimeError):
        bad.run()
    with pytest.raises(ValueError):
        bad.replay()


def test_reject_shared_judge_and_swapped_feature_store(tmp_path):
    judge = Judge([], [], "dev")
    with pytest.raises(ValueError, match="separate"):
        study(tmp_path, dev_judge=judge, test_judge=judge)
    harness = study(tmp_path)
    harness._dev_judge = harness._test_judge
    with pytest.raises(ValueError, match="lock"):
        harness.run()


def test_replay_detects_modified_manifest_missing_test_or_untrusted_digest(tmp_path):
    harness = study(tmp_path, trials=2)
    harness.run()
    with pytest.raises(ValueError, match="digest"):
        harness.replay(expected_sha256="0" * 64)
    events = read_events(harness)
    for change in ("manifest", "missing", "extra"):
        rows = json.loads(json.dumps(events))
        if change == "manifest":
            rows[1]["sampled_ids"].reverse()
        elif change == "missing":
            rows.pop(-2)
        else:
            rows.append({})
        harness.history_path.write_text("".join(rs._json(row) + "\n" for row in rows))
        with pytest.raises(ValueError):
            harness.replay()


@pytest.mark.parametrize("budget", [0, 60, 99, 101])
def test_no_silent_real_coverage_loss_or_rounded_baseline(tmp_path, budget):
    with pytest.raises(ValueError):
        study(tmp_path, budget=budget)


def test_v12_low_dose_schedule():
    train = [
        training_row(f"asset-{i}", f"f{i}", "cat", rs.REAL if i < 180 else rs.SYNTHETIC[0])
        for i in range(220)
    ]
    fixed = rs._baselines(train, 5760)[rs.FIXED]
    ids = materialize_training_manifest(train, fixed, 5760, 17)
    assert set(ids) == {r["asset_id"] for r in train}
    synthetic = {r["asset_id"] for r in train[180:]}
    assert sum(i in synthetic for i in ids) == 576
    for i in range(0, len(ids), 80):
        assert sum(uid in synthetic for uid in ids[i : i + 80]) == 8


def test_tiny_pool_preserves_dev_trial_budget(tmp_path):
    train, val, galleries = features()
    harness = study(tmp_path, data=([train[0], train[60]], val, galleries), budget=10)
    harness.run()
    dev = [e for e in read_events(harness) if e["phase"] == "dev"]
    assert len(dev) == 26 and all(len(e["sampled_ids"]) == 10 for e in dev)
    assert any(e["method"] == "random_fallback_repeat" for e in dev)


def controlled_gate(wins, losses, hard_loss=False):
    """Paired wins/losses on easy queries only, plus an optional hard reversal."""
    galleries = features()[2]
    predictions = {}
    for j, (name, group) in enumerate(galleries.items()):
        easy = [q["asset_id"] for q in group if not q["hard"]]
        hard = group[0]["asset_id"]
        for seed in rs.SEEDS:
            for arm in rs.ARMS:
                ranks = {q["asset_id"]: 2 for q in group}
                hits = easy[:wins] if arm == rs.AGENT else easy[wins : wins + losses]
                for uid in hits:
                    ranks[uid] = 1
                if hard_loss and ((j == 0 and arm != rs.AGENT) or (j == 1 and arm == rs.AGENT)):
                    ranks[hard] = 1
                predictions[arm, seed, name] = ranks
    return rs._decision(rs._paired(galleries, predictions, 1203), rs.AGENT)


def test_exact_promotion_boundary_and_noisy_overfit():
    exact = controlled_gate(2, 0)
    assert exact["paired"][rs.AGENT]["overall"]["delta_pp"] == 2.0
    assert exact["selected_arm"] == rs.AGENT
    assert controlled_gate(1, 0)["selected_arm"] == rs.FIXED
    noisy = controlled_gate(26, 24)
    overall = noisy["paired"][rs.AGENT]["overall"]
    assert overall["delta_pp"] == 2.0 and overall["ci95_pp"][0] < 0 < overall["ci95_pp"][1]
    assert noisy["selected_arm"] == rs.FIXED
    hard = controlled_gate(10, 0, hard_loss=True)
    assert hard["paired"][rs.AGENT]["hard"]["delta_pp"] == 0
    assert hard["gates"][rs.AGENT]["positive_ci"] and hard["selected_arm"] == rs.FIXED


def test_exact_zero_at_interpolated_ci_boundary_fails():
    # For 1,000 resamples the linear lower limit is 0.025*x[24] + 0.975*x[25].
    bounds = rs._ci95([-39] * 25 + [1] * 975, 10)
    assert bounds == [0.0, 10.0]
    paired = controlled_gate(8, 0)["paired"]
    paired[rs.AGENT]["overall"]["ci95_pp"] = bounds
    assert rs._decision(paired, rs.AGENT)["selected_arm"] == rs.FIXED


def test_bootstrap_uses_exact_1000_joint_query_draws_and_equal_gallery_weights():
    galleries = {g: queries(g, n) for g, n in (("a", 20), ("b", 80))}
    predictions = {}
    rng = np.random.default_rng(12)
    expected = np.zeros(1000)
    for name, rows in galleries.items():
        n = len(rows)
        for arm in rs.ARMS:
            for seed in rs.SEEDS:
                # Opposite signed effects on the same query cancel between seeds.
                predictions[arm, seed, name] = {
                    r["asset_id"]: 1 if i == 0 and (arm == rs.AGENT) == (seed != 73) else 2
                    for i, r in enumerate(rows)
                }
        expected += rng.multinomial(n, [1 / n] * n, size=1000)[:, 0] * 100 / (n * 3 * 2)
    result = rs._paired(galleries, predictions, 12)[rs.AGENT]["overall"]
    assert result["ci95_pp"] == pytest.approx(np.quantile(expected, [0.025, 0.975]))
    assert result["delta_pp"] == pytest.approx((1 / 20 + 1 / 80) * 100 / 6)


def _roster_study(directory, generator_ids):
    roster = [
        training_row(f"{s}-{i}", f"{s}-family-{i}", "item", s)
        for s, n in zip(rs.SOURCES, (180, 53, 7, 0), strict=True)
        for i in range(n)
    ]
    _, val, tests = features()
    return study(
        directory,
        data=(roster, val, tests),
        budget=5760,
        trials=1,
        fixed_synthetic_ids=generator_ids,
    )


def test_fixed_roster_is_pinned_and_search_has_the_full_training_pool(tmp_path):
    chosen = [f"{rs.SYNTHETIC[0]}-{i}" for i in range(40)]
    harness = _roster_study(tmp_path, reversed(chosen))
    prompts = []

    def suggest(prompt):
        prompts.append(json.loads(prompt))
        return json.dumps({"recipe_id": "all", "source_weights": dict.fromkeys(rs.SOURCES[:3], 1)})

    result = harness.run(suggest)
    events = read_events(harness)
    real = {f"{rs.REAL}-{i}" for i in range(180)}
    assert set(events[1]["sampled_ids"]) == real
    ids = events[2]["sampled_ids"]
    assert set(ids) == real | set(chosen)
    assert sum(uid not in real for uid in ids) == 576
    assert len(set(events[4]["sampled_ids"])) == 240
    assert prompts[0]["sources"][rs.SYNTHETIC[0]]["count"] == 53
    assert not any(uid in json.dumps(prompts) for uid in chosen)
    assert harness.replay(expected_sha256=result["history_sha256"]) == result
    changed = chosen[1:] + [f"{rs.SYNTHETIC[0]}-40"]
    assert _roster_study(tmp_path, changed).lock_sha256 != harness.lock_sha256
    assert _roster_study(tmp_path, chosen).lock_sha256 == harness.lock_sha256
    with pytest.raises(ValueError, match="invalid replay"):
        _roster_study(tmp_path, changed).replay()


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["unknown"],
        ["agent_pcg"],
        ["real_curated-1"],
        ["gen3d_bootstrap-3"],
        ["parametric_family-1"],
    ],
)
def test_fixed_roster_rejects_missing_repeated_or_wrong_source(tmp_path, extra):
    chosen = [f"{rs.SYNTHETIC[0]}-{i}" for i in range(39)]
    with pytest.raises(ValueError, match="v1.2 roster"):
        _roster_study(tmp_path, chosen + extra)


def test_all_agent_contrasts_pair_cells_and_bootstrap_queries(tmp_path):
    harness = study(tmp_path, trials=2)
    result = harness.run()["locked_statistics"]
    events = [e for e in read_events(harness) if e["phase"] == "test"]
    rng = np.random.default_rng(1203)
    for scope in ("overall", "hard"):
        by_arm = {}
        cells = {}
        for arm in rs.ARMS:
            records = {(e["gallery"], e["seed"]): e for e in events if e["arm"] == arm}
            by_arm[arm] = records
            cells[arm] = np.array(
                [records[g, s]["diagnostics"][scope]["r1_pct"] for g, s in result["cells"]]
            )
            assert len(cells[arm]) == 9
            stats = result["arms"][arm][scope]
            assert stats["cell_r1_pct"] == pytest.approx(cells[arm])
            assert stats["r1_pct"] == pytest.approx(cells[arm].mean())
            assert stats["sd_pct"] == pytest.approx(cells[arm].std(ddof=1))
        draws = {ref: np.zeros(1000) for ref in (rs.PURE, rs.RANDOM, rs.FIXED)}
        for g in sorted({e["gallery"] for e in events}):
            row = by_arm[rs.AGENT][g, rs.SEEDS[0]]
            ids = sorted(row["ranks"] if scope == "overall" else row["hard_ids"])
            n = len(ids)
            counts = rng.multinomial(n, [1 / n] * n, size=1000)
            hits = {
                arm: np.mean([[grid[g, s]["ranks"][i] == 1 for i in ids] for s in rs.SEEDS], axis=0)
                for arm, grid in by_arm.items()
            }
            for ref in draws:
                draws[ref] += counts @ (hits[rs.AGENT] - hits[ref]) * 100 / (3 * n)
        for ref, values in draws.items():
            contrast = result["agent_minus"][ref][scope]
            diff = cells[rs.AGENT] - cells[ref]
            assert contrast["delta_pp"] == pytest.approx(diff.mean())
            assert contrast["sd_delta_pp"] == pytest.approx(diff.std(ddof=1))
            assert contrast["ci95_pp"] == pytest.approx(np.quantile(values, [0.025, 0.975]))


def test_depth_schedule_retains_each_draw_and_covers_each_orbit():
    indices = [2, 1, 2, 2, 2, 1, 2, 1, 1]
    views = list(rs._view_indices(indices, 3, 4, 17))
    assert views == list(rs._view_indices(indices, 3, 4, 17))
    assert [i // 4 for i in views] == indices
    assert set(views) == set(range(4, 12))
    assert views[0] == views[6]


def test_local_coder_keeps_raw_reply_and_unwraps_only_whole_fences(monkeypatch):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    valid = "recipe_id: a\nsource_weights: {real_curated: 1}"
    fenced = f"```yaml\n{valid}\n```"
    replies = iter([fenced, "ignored text\n" + fenced, valid + "\noptional_score_expr: f()"])

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            assert messages[-1] == {"role": "user", "content": "dev JSON"}
            return "wrapped"

        def __call__(self, text, **options):
            return Inputs(input_ids=torch.tensor([[1, 2]]))

        def decode(self, ids, **options):
            assert ids.tolist() == [3]
            return next(replies)

    class Model:
        device = "cpu"

        def eval(self):
            return self

        def generate(self, **options):
            assert options["max_new_tokens"] == 256
            return torch.tensor([[1, 2, 3]])

    def local(factory):
        def load(path, **options):
            assert options["local_files_only"] and not options["trust_remote_code"]
            return factory()

        return SimpleNamespace(from_pretrained=load)

    fake = SimpleNamespace(AutoTokenizer=local(Tokenizer), AutoModelForCausalLM=local(Model))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    coder = rs.LocalRecipeCoder("offline", seed=7, device="cpu")
    assert coder("dev JSON") == valid
    assert coder.transcript[0]["answer"] == fenced
    for _ in range(2):
        with pytest.raises(ValueError):
            DataRecipeCandidate.from_yaml(coder("dev JSON"))
    assert [t["seed"] for t in coder.transcript] == [7, 8, 9]


def test_ordered_manifest_trains_both_probe_heads(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from meshforge.eval import TrainConfig
    from meshforge.eval.flywheel_v1 import FrozenPool, evaluate_probes

    ids = list("abcd")
    rng = torch.Generator().manual_seed(32)
    for uid in ids:
        bundle = {
            "key": uid,
            "caption": uid,
            "image": torch.rand(8, generator=rng),
            "text": torch.rand(8, generator=rng),
            "depth": torch.ones(4, 6, 6),
            "normal": torch.ones(4, 3, 6, 6),
            "features": [torch.rand(4, 3, 4, 4, generator=rng)],
        }
        torch.save(bundle, tmp_path / f"{uid}.pt")
    pool = FrozenPool(
        [{"asset_id": i, "key": i, "caption": i} for i in ids], tmp_path, torch.device("cpu")
    )
    config = TrainConfig(seed=7, batch_size=2, steps=3)
    with pytest.raises(ValueError, match="budget"):
        rs.fit_recipe_probes(pool, ids, config)
    with pytest.raises(ValueError, match="training features"):
        rs.fit_recipe_probes(pool, "abcdxx", config)
    draws = "dbacdb"
    seen = []
    predict = pool.predict

    def track(head, idx):
        seen.extend(ids[i // 4] for i in idx.tolist())
        return predict(head, idx)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "predict", track)
        decoder, adapter, losses = rs.fit_recipe_probes(pool, draws, config)
    assert "".join(seen) == draws
    assert not decoder.training and not adapter.training
    assert set(losses) == {"retrieval", "geometry"} and np.isfinite(list(losses.values())).all()
    assert len(evaluate_probes(decoder, adapter, pool)) == 4
