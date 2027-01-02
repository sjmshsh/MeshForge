"""Cross-check driving study denominators and the offline figure inputs."""

import struct

from PIL import Image

from meshforge.ad_cornercase import FAMILIES
from meshforge.sequence.cdd_adapter import CDD_REVISION
from scripts.generate_v15_figures import ASSETS, DATA, read


def test_driving_aggregate_counts():
    gs = read(DATA, "3dgs_curation")
    gate = gs["method"]["gate"]["minimum_per_view_iou"]
    for family in gs["by_family"].values():
        scores = family["minimum_iou_by_seed"]
        assert len(scores) == family["defect_cases"]
        assert sum(x >= gate for x in scores) == family["first_pass_accepted"]
    totals = gs["summary"]
    assert totals["clean_core_rows"] + totals["removed_rows"] == totals["input_rows"]
    assert totals["delivered_at_target"] + totals["prune_and_ground_retries"] == 60

    cases = read(DATA, "cornercase_conditioning")
    replay = read(DATA, "closedloop_eval")
    qc = read(DATA, "worldmodel_qc")
    assert cases["revision"] == replay["rights"]["upstream_revision"] == CDD_REVISION
    assert qc["source"]["revision"] == CDD_REVISION
    assert [item["family"] for item in cases["tiles"]] == list(FAMILIES)
    detector = cases["detector"]
    for arm, pooled in (("hazard", "hazard_pooled"), ("paired_car", "control_pooled")):
        for key in ("eligible", "misses", "misses_at_score_0_3"):
            assert sum(v[arm][key] for v in detector["by_family"].values()) == detector[pooled][key]
    q = cases["quality"]
    assert q["positive_visible_area"] + q["fully_occluded"] + q["off_screen"] == q["views"]
    assert sum(replay["split"]["counts"].values()) == len(replay["pairs"]) == 48
    assert len({pair["parent_clip_id"] for pair in replay["pairs"]}) == 48
    cal, recipe = qc["calibration"], qc["recipe"]
    assert sum(row["tp"] for row in cal["modes"].values()) == cal["mode_hits"] == 200
    assert sum(recipe["split"].values()) == sum(recipe["strata"].values()) == 96
    assert recipe["drive_leaks"] == 0
    assert sum(recipe["funnel"].values()) == 2 * qc["baseline"]["clips"]


def test_driving_pngs_have_only_rgb_image_chunks():
    plots = list(ASSETS.glob("*.png"))
    assert len(plots) == 4
    assert {p.stem for p in plots} == {p.stem for p in DATA.glob("*.json")}
    for path in plots + list(DATA.glob("*.png")):
        with Image.open(path) as image:
            assert image.mode == "RGB" and not image.info
            image.verify()
        buf = path.read_bytes()
        assert len(buf) < 1_500_000
        offset, chunks = 8, []
        while offset < len(buf):
            size, tag = struct.unpack_from(">I4s", buf, offset)
            chunks.append(tag)
            offset += size + 12
        assert offset == len(buf) and set(chunks) == {b"IHDR", b"IDAT", b"IEND"}
