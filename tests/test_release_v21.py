"""Check the public decision tables independently of the model and sensor stacks."""

import json
from pathlib import Path

import pytest
from PIL import Image

DOCS = Path(__file__).resolve().parents[1] / "docs"


def study(name):
    table = DOCS / "benchmarks" / "v2_1" / f"{name}_v21.json"
    figure = DOCS / "assets" / "v2_1" / f"{name}_v21.png"
    report = (DOCS / "TECHNICAL_REPORT_V2_1.md").read_text(encoding="utf-8")
    for file in (table, figure):
        assert file.relative_to(DOCS).as_posix() in report
    assert table.stat().st_size < 100_000
    with Image.open(figure) as image:
        assert image.mode == "RGB" and not image.info
        image.verify()
    return json.loads(table.read_bytes())


def test_forced_coverage_reversal_and_transfer():
    data = study("wild4d_admission")
    native, qc, refined = "native_confidence_rank", "independent_qc_filter", "qc_plus_15pct_refine"
    for key, failures in [
        ("primary_336", [3310, 3299, 3298]),
        ("sensitivity_518", [3177, 3198, 3194]),
    ]:
        arms = data[key]["real"]["arms"]
        for name, count in zip((native, qc, refined), failures, strict=True):
            assert arms[name]["bad"] == count and arms[name]["kept"] == 3360
            assert arms[name]["slip"] == pytest.approx(count / 3360)
    transfer = data["primary_336"]["procedural"]["transfer"]
    assert all(transfer[name]["minus_native_ci95"][0] > 0 for name in (qc, refined))


def test_calibration_on_recorded_motion():
    data = study("calib_disentangle")["measured"]
    trials = data["fault_trials"]
    assert trials["revise"] + trials["retract_or_quarantine"] == trials["n"] == 1560
    assert trials["revise"] == data["boundary_only"]["groups"]["maneuvers"]["trials"] == 722
    assert data["negative_controls"]["retract_or_quarantine"] == 480
    assert data["clean_controls"]["revise"] == 0
    assert data["clean_controls"]["retract_or_quarantine"] == 64


def test_guard_blocks_inflation_and_checks_revocation():
    data = study("lineage_contamination")
    name = "v2.1 cross_modal_verified"
    guard = data["contamination"]["guards"][name]
    assert guard["merged_derivatives"] == 309 and guard["quarantined_derivatives"] == 3
    assert guard["merged_hard_negatives"] == 0
    results = data["contamination"]["inflation"]["results"]
    assert results["file_hash_only"]["5"]["inflation_pp"] == 2.32
    assert results[name]["5"]["inflation_pp"] == 0
    graph = data["lineage_1000000"]
    assert graph["checks"] == 8 and graph["full_recompute_mismatches"] == 0
    assert all(p["stale_hits"] == 0 for p in graph["phases"] if "stale_hits" in p)
    assert next(p for p in graph["phases"] if p["phase"] == "revocation")["live_remnants"] == 0


def test_g3_quality_uncertain_despite_fragmentation():
    data = study("collapse_curves")
    assert data["evaluation"]["raw_exports"] == data["verification"]["mesh_sha256_checked"] == 1664
    pairs = data["paired_intervals"]["raw"]
    assert len(pairs) == 3
    for contrast in pairs.values():
        lo, hi = contrast["f2"]["ci95_pp"]
        assert lo < 0 < hi
    assert pairs["full3_minus_mix0"]["floater_rate"]["delta_pp"] == 18.75
    scores = data["generation_metrics"]["raw"]
    coverage = [scores[k]["embeddings"]["uni3d"]["coverage"] for k in ("mix0", "full3")]
    assert coverage == [60 / 64, 55 / 64]
