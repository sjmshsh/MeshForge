from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image, ImageDraw

from meshforge.contracts import (
    AlignmentMetrics,
    AnnotationRecord,
    AssetRecord,
    AuditReport,
    QualityScore,
    RenderBundle,
    RepairResult,
)
from meshforge.ops import get_op_cls
from meshforge.ops.align_dedup import AlignDedupOp, _view_metrics, mark_duplicates
from meshforge.ops.annotate import VLMAnnotateOp, parse_annotation
from meshforge.ops.score import DistributionGapAnalyzer, QualityScoreOp

ANNOTATION = {
    "short_caption": "A blue chair.",
    "detailed_caption": "A chair with blue upholstery and four wooden legs.",
    "category": "chair",
    "parts": ["legs", "seat", "back"],
    "materials": ["wood", "fabric"],
    "orientation_ok": True,
    "orientation_fix_hint": None,
    "has_clutter_or_floor": False,
}


@pytest.fixture
def chair(tmp_path):
    paths = []
    for view in range(3):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 10, 47, 42), fill=(60, 110, 180, 255))
        draw.rectangle((16, 36, 42, 48), fill=(90, 160, 210, 255))
        draw.rectangle((17, 47, 21, 57), fill=(115, 66, 30, 255))
        draw.rectangle((37, 46, 42, 56), fill=(140, 110, 40, 255))
        path = tmp_path / f"view_{view}.png"
        image.save(path)
        paths.append(str(path))
    return AssetRecord(
        asset_id="chair",
        mesh_path="chair.glb",
        audit=AuditReport(
            face_count=500,
            component_count=2,
            material_count=2,
            has_uv=True,
            has_textures=True,
            is_watertight=True,
            bbox_extents=[1, 2, 3],
        ),
        render=RenderBundle(output_dir=str(tmp_path), rgb_paths=paths, num_views=3),
        annotation=parse_annotation(json.dumps(ANNOTATION)),
        alignment=AlignmentMetrics(
            clip_text_image_mean=0.9,
            clip_text_image_min=0.8,
            dinov2_multiview_consistency=0.9,
        ),
    )


def test_operators_register():
    assert get_op_cls("vlm_annotate") is VLMAnnotateOp
    assert get_op_cls("align_and_dedup") is AlignDedupOp
    assert get_op_cls("quality_score") is QualityScoreOp


def test_annotation_accepts_fences_prose_and_preserves_semantic_defects():
    payload = {
        **ANNOTATION,
        "orientation_ok": False,
        "orientation_fix_hint": "Flip 180 degrees about its left-to-right axis",
        "has_clutter_or_floor": True,
    }
    raw = "Here is the result {draft}.\n```json\n" + json.dumps(payload) + "\n```\nOK."
    annotation = parse_annotation(raw, "local-vlm", 1.25)
    assert isinstance(annotation, AnnotationRecord)
    assert annotation.model_name == "local-vlm"
    assert annotation.annotate_time_sec == 1.25
    assert annotation.orientation_ok is False
    assert annotation.orientation_fix_hint == payload["orientation_fix_hint"]
    assert annotation.has_clutter_or_floor is True


@pytest.mark.parametrize(
    "change",
    [
        {"orientation_ok": "false"},
        {"orientation_ok": False},
        {"orientation_fix_hint": "unnecessary rotation"},
        {"has_clutter_or_floor": 0},
        {"materials": "wood"},
        {"parts": [""]},
        {"short_caption": " "},
        {"category": ""},
        {"unexpected": True},
    ],
)
def test_annotation_rejects_invalid_fields(change):
    with pytest.raises(ValueError, match="valid annotation"):
        parse_annotation(json.dumps({**ANNOTATION, **change}))


def test_annotation_rejects_missing_flag():
    with pytest.raises(ValueError, match="valid annotation"):
        parse_annotation(json.dumps({k: v for k, v in ANNOTATION.items() if k != "orientation_ok"}))


def test_http_annotation_builds_contact_sheet_and_retries(chair):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            text = "{invalid" if len(requests) == 1 else json.dumps(ANNOTATION)
            response = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            op = VLMAnnotateOp(endpoint=f"http://127.0.0.1:{server.server_port}/v1", api_key="test")
            op.process(chair)
        finally:
            server.shutdown()
            thread.join()
    assert len(requests) == 2
    path, authorization, last = requests[-1]
    assert path == "/v1/chat/completions"
    assert authorization == "Bearer test"
    content = last["messages"][0]["content"]
    url = content[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        assert image.size == (960, 960)
    assert '"bbox_extents": [1.0, 2.0, 3.0]' in content[1]["text"]
    assert "Output valid JSON only" in content[1]["text"]
    assert chair.annotation.category == "chair"


def test_local_batch_retries_only_invalid_results(chair, monkeypatch):
    second = chair.model_copy(update={"asset_id": "second"}, deep=True)
    chair.annotation = second.annotation = None
    sizes = []

    def generate(images, prompts):
        sizes.append(len(images))
        valid = json.dumps(ANNOTATION)
        return [valid, "bad JSON"] if len(images) == 2 else [valid]

    op = VLMAnnotateOp(backend="transformers", batch_size=2)
    monkeypatch.setattr(op, "_generate_local", generate)
    assert op.process_batch([chair, second]) == [chair, second]
    assert sizes == [2, 1]
    assert chair.annotation.short_caption == second.annotation.short_caption == "A blue chair."


def test_pairwise_view_consistency_uses_distinct_views():
    consistency, embedding = _view_metrics(np.array([[2, 0], [1, 0], [0, 3]]))
    assert consistency == pytest.approx(1 / 3)
    assert embedding == pytest.approx(np.array([2, 1]) / np.sqrt(5))
    assert _view_metrics(np.array([[3, 4]]))[0] == 0


def test_dedup_clusters_transitive_edges_across_blocks(tmp_path):
    records = []
    for asset_id, degrees in [("c", 24), ("z", 90), ("a", 0), ("b", 12)]:
        path = tmp_path / f"{asset_id}.npy"
        vector = np.deg2rad(degrees)
        np.save(path, [np.cos(vector), np.sin(vector)])
        records.append(
            AssetRecord(
                asset_id=asset_id,
                mesh_path=f"{asset_id}.glb",
                alignment=AlignmentMetrics(embedding_path=str(path)),
            )
        )
    assert np.cos(np.deg2rad(24)) < 0.96 < np.cos(np.deg2rad(12))
    assert mark_duplicates(records, 0.96, block_size=2) == records
    assert {r.asset_id: r.alignment.duplicate_of for r in records} == {
        "a": None,
        "b": "a",
        "c": "a",
        "z": None,
    }
    assert records[0].alignment.is_duplicate
    assert not records[1].alignment.is_duplicate


def test_alignment_batch_persists_embeddings_and_marks_duplicate(chair, monkeypatch):
    op = AlignDedupOp()
    monkeypatch.setattr(op, "_clip_scores", lambda images, text: np.array([0.9, 0.8, 0.7]))
    monkeypatch.setattr(op, "_dino_features", lambda images: np.array([[2, 3]] * len(images)))
    other = chair.model_copy(update={"asset_id": "duplicate"}, deep=True)

    assert op.process_batch([other, chair]) == [other, chair]
    assert chair.alignment.clip_text_image_mean == pytest.approx(0.8)
    assert chair.alignment.clip_text_image_min == pytest.approx(0.7)
    assert chair.alignment.dinov2_multiview_consistency == pytest.approx(1)
    assert np.linalg.norm(np.load(chair.alignment.embedding_path)) == pytest.approx(1)
    assert other.alignment.duplicate_of == "chair"
    assert other.alignment.embedding_path != chair.alignment.embedding_path


def test_quality_uses_post_repair_geometry_and_filters_semantic_defects(chair):
    chair.repair = RepairResult(post_audit=chair.audit.model_copy())
    chair.audit.loadable = False
    op = QualityScoreOp()
    assert op.process(chair) is chair
    assert chair.score.geometry_score == 1
    assert chair.score.texture_material_score == pytest.approx(1)
    assert chair.score.aesthetic_render_score > 0.7
    assert chair.score.accepted
    assert chair.score.difficulty_bucket == "easy"

    chair.annotation.orientation_ok = False
    chair.annotation.has_clutter_or_floor = True
    chair.alignment.is_duplicate = True
    op.process(chair)
    assert not chair.score.accepted
    assert set(chair.score.reject_reasons) == {"wrong_orientation", "clutter_floor", "duplicate"}


def test_quality_rejects_invalid_render_even_with_otherwise_high_score(chair):
    chair.render.rgb_paths = ["/missing/path.png"]
    QualityScoreOp(min_overall_score=0).process(chair)
    assert chair.score.aesthetic_render_score == 0
    assert chair.score.reject_reasons == ["invalid_render"]


def test_quality_filters_under_threshold_and_rejects_invalid_configuration(chair):
    QualityScoreOp(min_overall_score=1).process(chair)
    assert "below_min_overall_score" in chair.score.reject_reasons
    with pytest.raises(ValueError):
        QualityScoreOp(weights={"geometry": -1})


def test_gap_report_counts_multiple_materials_and_zero_cells(chair, tmp_path):
    chair.annotation.materials = ["Wood", " fabric ", "WOOD"]
    chair.score = QualityScore(accepted=True, difficulty_bucket="easy")
    lamp = chair.model_copy(update={"asset_id": "lamp"}, deep=True)
    lamp.annotation.category = "lamp"
    lamp.annotation.materials = ["Metal"]
    lamp.score.accepted = False
    path = tmp_path / "reports" / "gap_report.json"
    report = DistributionGapAnalyzer(
        min_samples_per_category=6, complexities=["easy", "hard"]
    ).write_report([chair, lamp], path)
    assert json.loads(path.read_text()) == report
    assert report["total_assets"] == 2
    assert report["counted_assets"] == 1
    assert report["category_counts"] == {"chair": 1}
    assert [(row["material"], row["count"]) for row in report["histogram"]] == [
        ("fabric", 1),
        ("wood", 1),
    ]
    assert report["library_histogram"][-1]["category"] == "lamp"
    assert len(report["gaps"]) == 10
    assert all(gap["deficit"] == 1 for gap in report["gaps"])
    assert any(gap["category"] == "lamp" and gap["material"] == "metal" for gap in report["gaps"])


def test_gap_can_request_an_entirely_missing_category_or_material():
    report = DistributionGapAnalyzer(
        min_samples_per_category=5,
        categories=["cup"],
        materials=["ceramic"],
        complexities=["easy", "hard"],
    ).analyze([])
    assert report["counted_assets"] == 0
    assert {gap["complexity"] for gap in report["gaps"]} == {"easy", "hard"}
    assert all(gap["deficit"] == 3 for gap in report["gaps"])
