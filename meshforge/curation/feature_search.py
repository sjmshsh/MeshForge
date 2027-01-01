"""Run the locked recipe protocol against a local four-view feature cache."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from .recipe_search import LocalRecipeCoder, RecipeSearchHarness, _digest, fit_recipe_probes


def run_feature_search(
    study: dict,
    cache: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    checkpoint: Path | None = None,
    replay: str | None = None,
) -> dict:
    """Bind feature keys, captions and digests to the protocol before any fits.

    The development and test judges hold separate pools. Test tensors are first
    loaded after the freeze event. Replay needs only the pinned study and journal.
    """
    from meshforge.eval import TrainConfig

    train, dev, tests = study["dev_train"], study["dev_val"], study["locked_test_galleries"]
    config = TrainConfig(steps=study.get("steps", 360), batch_size=study.get("batch_size", 16))
    if any(type(n) is not int for n in (config.steps, config.batch_size)):
        raise ValueError("steps and batch_size must be integers")
    features = study["features"]
    ids = {row["asset_id"] for split in (train, dev, *tests.values()) for row in split}
    if set(features) != ids:
        raise ValueError("feature roster must match the study splits")
    for item in features.values():
        if (
            set(item) != {"key", "caption", "sha256"}
            or not isinstance(item["caption"], str)
            or not item["caption"].strip()
            or not isinstance(item["key"], str)
            or not item["key"]
            or Path(item["key"]).name != item["key"]
            or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
        ):
            raise ValueError("invalid feature descriptor")
    for field in ("key", "sha256"):
        if len({item[field] for item in features.values()}) != len(ids):
            raise ValueError(f"duplicate feature {field}")

    def pool(order):
        import torch

        from meshforge.eval.flywheel_v1 import FrozenPool

        rows = []
        for uid in order:
            item = features[uid]
            path = cache / (item["key"] + ".pt")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"feature digest mismatch for {uid}")
            rows.append({"asset_id": uid, "key": item["key"], "caption": item["caption"]})
        return FrozenPool(rows, cache, torch.device(device))

    @lru_cache(maxsize=1)
    def training_pool():
        return pool(sorted(row["asset_id"] for row in train))

    def fit(order, seed):
        from dataclasses import replace

        _, adapter, _ = fit_recipe_probes(training_pool(), order, replace(config, seed=seed))
        return adapter

    def make_judge():
        load = lru_cache(maxsize=1)(pool)

        def judge(adapter, order):
            import torch

            from meshforge.eval.flywheel_v1 import _ranks

            gallery = load(order)
            with torch.inference_mode():
                ranks = _ranks(adapter(gallery.images, gallery.texts), gallery.labels)
            return dict(zip(order, ranks, strict=True))

        return judge

    harness = RecipeSearchHarness(
        train,
        dev,
        tests,
        trainer=fit,
        dev_judge=make_judge(),
        test_judge=make_judge(),
        trainer_sha256=_digest({"features": features, "config": vars(config)}),
        judge_sha256=_digest({"features": features, "metric": "text-to-3d-caption-rank-v1"}),
        budget=config.steps * config.batch_size,
        trials=study.get("trials", 12),
        seed=study.get("seed", 1203),
        fixed_synthetic_ids=study.get("fixed_synthetic_ids"),
        output_dir=output_dir,
    )
    if replay is not None:
        if checkpoint is not None:
            raise ValueError("replay does not accept a proposer checkpoint")
        return harness.replay(expected_sha256=replay)
    chat = None
    if checkpoint is not None:
        chat = LocalRecipeCoder(checkpoint, seed=study.get("seed", 1203), device=device)
    return harness.run(chat)
