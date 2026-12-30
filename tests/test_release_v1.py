"""Keep the portable v1 results, plates and published protocol in agreement."""

from statistics import fmean, stdev

import pytest
from PIL import Image

from scripts.generate_v1_figures import DOCS, check_seeds, read

DATA = DOCS / "benchmarks" / "v1"
ASSETS = DOCS / "assets" / "v1"


def test_public_v1_stats_and_shared_arms():
    ablation, sweep, rounds = (
        read(DATA, name) for name in ("ablation_5way", "mixture_sweep", "flywheel_2round")
    )
    for study in (ablation, sweep, rounds):
        check_seeds(study)
        assert study["protocol"]["seeds"] == [17, 42, 73]
        assert study["protocol"]["training"]["examples"] == 180
        assert study["protocol"]["slice_counts"] == {
            "hard_bucket": 39,
            "long_tail": 65,
            "overall": 100,
        }
        assert set(study["arm_order"]) == set(study["arms"])
    assert ablation["arms"]["meshforge_v1_full"] == sweep["arms"]["mix_30"]
    assert rounds["arms"]["mix_0"] == sweep["arms"]["mix_0"]
    for comparison, slices in rounds["paired_deltas"].items():
        left, right = (rounds["arms"][key]["per_seed"] for key in comparison.split(" minus "))
        for split, scores in slices.items():
            for metric, summary in scores.items():
                pairs = [
                    left[str(s)][split][metric] - right[str(s)][split][metric]
                    for s in rounds["protocol"]["seeds"]
                ]
                assert pairs == summary["values"]
                assert fmean(pairs) == pytest.approx(summary["mean"], abs=1e-14)
                assert stdev(pairs) == pytest.approx(summary["std"], abs=1e-14)


def test_production_balance():
    run = read(DATA, "prod_v1_metrics")
    real, release = run["real"], run["release"]
    assert real["initial_success"] + real["recovered"] == real["rendered"]
    assert real["rendered"] + real["quarantined"] == real["input"]
    assert run["pcg"]["attempted"] - run["pcg"]["failed"] == run["pcg"]["n"]
    assert run["pcg"]["n"] + run["gen3d"]["n"] == release["generated_candidates"]
    assert real["rendered"] + release["generated_candidates"] == release["all"]
    assert release["all"] - release["duplicates"] == release["records"]
    assert sum(release["passed_by_dataset"].values()) == release["accepted"]
    assert sum(release["by_dataset"].values()) == run["timing"]["pipeline"]["outputs"]


def test_public_images():
    images = list(ASSETS.glob("*.png"))
    assert len(images) == 6
    for name in ("README.md", "README_CN.md"):
        text = (DOCS.parent / name).read_text(encoding="utf-8")
        for path in images:
            assert path.relative_to(DOCS.parent).as_posix() in text
    for path in DOCS.rglob("*.png"):
        with Image.open(path) as im:
            assert im.mode == "RGB" and im.format == "PNG", path
            im.load()
            assert not im.info, path
            if path.parent == ASSETS:
                assert im.width == 2000 and path.stat().st_size < 1_500_000
