"""CPU-only contract tests for verified contamination and revocable column lineage."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from meshforge.contracts import AssetRecord
from meshforge.governance import (
    ColumnLineageGraph,
    ColumnOperator,
    CrossModalContaminationGuard,
    CrossModalRecord,
    PixelFinding,
    audit_pixels,
    canonical_geometry_fingerprint,
    column_digest,
)


@pytest.mark.parametrize(
    ("fields", "evidence"),
    [
        ({"source_id": "scan:27"}, "identity"),
        ({"content_sha256": column_digest(b"same content")}, "sha256"),
        ({"drive_id": "sequence", "interval": (0, 4)}, "overlapping_drive_time"),
    ],
)
def test_trusted_links_bypass_embedding_pruning(fields, evidence):
    guard = CrossModalContaminationGuard(top_k=1)
    train = CrossModalRecord("train", uni3d=[1, 0], **fields)
    test = CrossModalRecord("test", uni3d=[0, 1], **fields)
    other = CrossModalRecord("other", uni3d=[1, 0])
    for mode in ("exact", "ann"):
        decisions = {d.eval_id: d for d in guard.scan([train], [other, test], search=mode)}
        assert decisions["test"].action == "merge"
        assert decisions["test"].evidence == evidence
        assert decisions["other"].action == "quarantine"


def test_time_intervals_are_scoped_and_half_open():
    guard = CrossModalContaminationGuard()
    a = CrossModalRecord("a", drive_id="sequence1", interval=(1, 3))
    assert guard.compare(a, replace(a, asset_id="b", interval=(2, 5))).action == "merge"
    assert guard.compare(a, replace(a, asset_id="b", interval=(3, 5))).action == "distinct"
    assert guard.compare(a, replace(a, asset_id="b", drive_id="sequence2")).action == "distinct"
    with pytest.raises(ValueError):
        replace(a, interval=(3, 2))


def test_canonical_geometry_requires_proper_rotation():
    rng = np.random.default_rng(21)
    pts = rng.standard_normal((512, 3)) * [1, 2, 3]
    transformed = (
        pts[rng.permutation(len(pts))] @ Rotation.random(random_state=rng).as_matrix() * 7 + 11
    )
    mirror = pts * [-1, 1, 1]
    fingerprint = canonical_geometry_fingerprint(pts)
    assert fingerprint == canonical_geometry_fingerprint(transformed)
    assert fingerprint == canonical_geometry_fingerprint(mirror)
    guard = CrossModalContaminationGuard()
    original = CrossModalRecord("raw", points=pts)
    decision = guard.compare(original, CrossModalRecord("scaled", points=transformed))
    assert decision.action == "merge" and decision.scores["chamfer"] < 1e-8
    assert guard.compare(original, CrossModalRecord("left", points=mirror)).action != "merge"
    with pytest.raises(ValueError):
        canonical_geometry_fingerprint(np.ones((100, 3)))


def test_small_surface_edits_and_same_category_lookalikes():
    rng = np.random.default_rng(23)
    points = rng.uniform(-1, 1, (1200, 3)) * [0.3, 0.5, 1]
    a = CrossModalRecord("scan", points=points, uni3d=[1, 0])
    b = CrossModalRecord("edit", points=points + rng.normal(0, 0.0003, points.shape), uni3d=[1, 0])
    guard = CrossModalContaminationGuard()
    assert guard.compare(a, b).action == "merge"
    different = replace(b, points=points * [1, 1, 2])
    assert guard.compare(a, different).action == "quarantine"


def _images():
    # Same outline, different panel detail and camera pose in each view.
    frame = np.zeros((5, 48, 48), dtype=np.uint8)
    for i, pixels in enumerate(frame):
        pixels[4:44, 4:44] = 150
        pixels[8:38, 10 + i * 5 : 14 + i * 5] = 15
        pixels[12 + i * 3 : 17 + i * 3, 9:36] = 50
    return frame


def test_visual_proof_requires_distinct_views_and_interior_agreement():
    images = _images()
    views = np.eye(len(images))
    guard = CrossModalContaminationGuard()
    a = CrossModalRecord("scan", views=images, dino=views)
    b = CrossModalRecord("render", views=images[::-1] // 2 + 30, dino=views[::-1])
    assert guard.compare(a, b).action == "merge"
    wrong = images.copy()
    wrong[:, 6:42, 6:42] = np.flip(wrong[:, 6:42, 6:42], axis=(1, 2))
    assert guard.compare(a, replace(b, views=wrong[::-1])).action == "quarantine"
    assert guard.compare(a, replace(b, views=None)).action == "quarantine"
    only = CrossModalRecord("one", views=images[:1], dino=views[:1])
    assert guard.compare(a, only).action != "merge"
    duplicate = CrossModalRecord("repeat", views=images[[0, 0]], dino=views[[0, 0]])
    assert guard.compare(duplicate, replace(duplicate, asset_id="copy")).action != "merge"


def test_temporal_evidence_needs_ordered_detail():
    embeddings = np.eye(5)
    frames = _images()
    a = CrossModalRecord("drive", frames=frames, clip=embeddings)
    guard = CrossModalContaminationGuard()
    for selection in ([1, 2, 3], [0, 2, 4]):
        b = CrossModalRecord("clip", frames=frames[selection], clip=embeddings[selection])
        assert guard.compare(a, b).evidence == "aligned_clip"
    reordered = CrossModalRecord("bad", frames=frames[::-1], clip=embeddings[::-1])
    assert guard.compare(a, reordered).action == "quarantine"
    assert guard.compare(a, replace(reordered, frames=None)).action == "quarantine"


def test_siglip_image_text_recall_does_not_union_captions():
    guard = CrossModalContaminationGuard(top_k=1)
    query = CrossModalRecord("caption", siglip_text=np.array([1, 0]))
    test = [
        CrossModalRecord("other", siglip_image=[[0, 1]]),
        CrossModalRecord("view", siglip_image=[[1, 0], [0.96, 0.1]]),
    ]
    for mode in ("exact", "ann"):
        found = list(guard.scan([query], test, search=mode))
        assert len(found) == 1
        assert found[0].eval_id == "view" and found[0].action == "quarantine"
    assert guard.compare(query, CrossModalRecord("unseen", uni3d=[1, 0])).action == "quarantine"
    with pytest.raises(ValueError):
        list(guard.scan([replace(query, siglip_text=[0, 0])], test))


OP = ColumnOperator.from_files(b"operator", params={"version": 1})
EMPTY = column_digest(b"")


def _store(graph, owner, column, *parents, op=OP, source=EMPTY, kind="cache"):
    return graph.materialize(
        owner, column, op, source, lambda: column.encode(), parents=parents, kind=kind
    )


def test_cache_identity_covers_all_eight_inputs():
    a, b = column_digest(b"A"), column_digest(b"B")
    keys = {OP.cache_key(a, [a, b]), OP.cache_key(b, [a, b]), OP.cache_key(a, [b, a])}
    for field, value in (
        ("operator_code_sha", a),
        ("weights_sha", a),
        ("params_sha", a),
        ("seed", 11),
        ("calib_version", "2"),
        ("rights_state", "grant-2"),
    ):
        keys.add(replace(OP, **{field: value}).cache_key(a, [a, b]))
    assert len(keys) == 9
    assert column_digest({"a": 1, "b": 2}) == column_digest({"b": 2, "a": 1})
    with pytest.raises(PermissionError):
        replace(OP, rights_state="Revoked")
    with pytest.raises(ValueError):
        OP.cache_key("not a digest")


def test_column_revision_targets_descendants_even_if_outputs_are_identical(tmp_path):
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"revision 1")
    with ColumnLineageGraph() as graph:

        def run(calibration):
            rgb = _store(graph, "a", "rgb")
            mesh = _store(graph, "a", "mesh")
            projection = _store(
                graph, "a", "projection", mesh, op=replace(OP, calib_version=calibration)
            )
            mask = _store(graph, "a", "visibility", projection)
            labels = _store(graph, "a", "labels", mask, projection)
            model = ColumnOperator.from_files(b"annotate", weights=weights)
            annotation = _store(graph, "a", "annotation", rgb, op=model)
            return [rgb, mesh, projection, mask, labels, annotation]

        first = run("1")
        assert not any(r.hit for r in first)
        assert all(r.hit for r in run("1"))
        calibrated = run("2")
        assert [r.hit for r in calibrated] == [True, True, False, False, False, True]
        with pytest.raises(PermissionError):
            graph.read(first[4])
        weights.write_bytes(b"revision 2")
        updated = run("2")
        assert [r.hit for r in updated] == [True] * 5 + [False]
        assert updated[-1].artifact_hash != first[-1].artifact_hash


def test_record_replay_checks_mesh_code_and_same_path_weights(tmp_path):
    mesh = tmp_path / "example.obj"
    code = tmp_path / "op.py"
    weights = tmp_path / "weights.bin"
    for path in (mesh, code, weights):
        path.write_bytes(b"before")
    record = AssetRecord(asset_id="unchanged", mesh_path=str(mesh))
    calls = []

    def process(item):
        calls.append(item.asset_id)
        item.extra["version"] = len(calls)
        return item

    with ColumnLineageGraph(tmp_path / "state.db") as graph:
        for i, path in enumerate([None, mesh, code, weights], 1):
            if path:
                path.write_bytes(b"after")
            op = ColumnOperator.from_files(code, weights=weights)
            for _ in range(2):
                assert graph.process_record(record, op, process).extra["version"] == i
        assert len(calls) == 4 and not record.extra


def test_confirmed_family_cascade_and_representative_withdrawal():
    with ColumnLineageGraph() as graph:
        guard = CrossModalContaminationGuard(lineage=graph)
        mesh = _store(graph, "a", "mesh")
        left = _store(graph, "a", "partition", mesh, kind="split")
        right = _store(graph, "b", "partition", kind="split")
        unrelated = _store(graph, "z", "partition", kind="split")
        sampler = _store(graph, "pool", "sampler", left, right, kind="sampler")
        report = _store(graph, "benchmark", "report", sampler, kind="eval_report")
        a = CrossModalRecord("a", siglip_text=[0, 1], source_id="obj:42")
        b = CrossModalRecord("b", siglip_text=[0, 1])
        assert guard.compare(a, b).action == "quarantine"
        assert graph.read(report) == b"report"
        guard.compare(a, replace(b, source_id=a.source_id))
        for ref in (left, right, sampler, report):
            assert graph.lookup(ref.asset_id, ref.column) is None
        assert graph.read(mesh) and graph.read(unrelated)
        assert graph.family("b") == graph.family("a") == "a"
        again = _store(graph, "a", "partition", mesh, kind="split")
        assert again.cache_key != left.cache_key
        assert graph.merge_families("b", "a") == 0
        assert graph.merge_families("c", "b") == 1
        _store(graph, "b", "partition", kind="split")
        graph.revoke_assets("a")
        assert graph.lookup("b", "partition") is None
        assert graph.family("c") == graph.family("b") == "b"
        assert graph.read(unrelated)


def test_revocation_fences_cross_asset_copies_and_keeps_run_history(tmp_path):
    database = tmp_path / "lineage.sqlite"
    with ColumnLineageGraph(database) as graph, ColumnLineageGraph(database) as other:
        src = _store(graph, "source", "rgb")
        clean = _store(graph, "untouched", "rgb")
        old = _store(graph, "derived", "embedding", src)
        graph.record_run("old", [old])
        new = _store(graph, "derived", "embedding", src, source=column_digest(1))
        refs = [src, new]
        for kind in ("manifest", "index", "cache", "export"):
            refs.append(_store(graph, "dataset", kind, refs[-1], clean, kind=kind))
        graph.record_run("new", iter([refs[-1]]))
        graph.record_run("other", [clean])
        assert other.revoke_assets(iter(["source", "source"])) == ["new", "old"]
        assert graph.read(clean)
        for ref in refs:
            assert graph.lookup(ref.asset_id, ref.column) is None
            with pytest.raises(PermissionError):
                graph.read(ref)
        with pytest.raises(PermissionError):
            _store(graph, "copy", "leak", src)
        with pytest.raises(PermissionError):
            graph.record_run("late", [old])
    with ColumnLineageGraph(database) as graph:
        assert graph.revoke_assets(["source"]) == ["new", "old"]
        with pytest.raises(PermissionError):
            _store(graph, "source", "rgb")
        assert graph.read(clean)


def test_batch_restart_replays_only_uncommitted_work_and_rejects_cycles(tmp_path):
    database = tmp_path / "checkpoint.sqlite"
    with ColumnLineageGraph(database) as graph:
        with graph.batch():
            a = _store(graph, "a", "decode")
            b = _store(graph, "b", "label", a)
        with pytest.raises(RuntimeError), graph.batch():
            _store(graph, "a", "decode", source=column_digest(1))
            _store(graph, "c", "decode")
            raise RuntimeError("interrupted")
    with ColumnLineageGraph(database) as graph:
        assert _store(graph, "a", "decode").hit
        assert graph.read(b) == b"label"
        assert not _store(graph, "c", "decode").hit
        with pytest.raises(PermissionError):
            _store(graph, "a", "decode", b)
        assert graph.read(b) == b"label"


@pytest.mark.parametrize(
    ("kind", "text"), [("text", "Sample 42"), ("watermark", "COPY"), ("coordinates", "0 N 0 E")]
)
def test_synthetic_overlays_are_blocked_as_events(kind, text):
    img = Image.new("RGB", (96, 32))
    ImageDraw.Draw(img).text((4, 4), text, fill="white")
    marked = np.asarray(img)
    blank = np.zeros_like(marked)

    def detector(i, frame):
        if i != 2 and np.array_equal(frame, marked):
            yield PixelFinding(kind, 1)

    def verifier(i, frame):
        if frame.max() > 64:
            yield PixelFinding(kind, 1)

    report = audit_pixels(iter([blank, marked, marked, blank]), detector, verifier)
    assert not report.allowed and report.frame_count == 4
    assert len(report.events) == 1
    event = report.events[0]
    assert (event.kind, event.first_frame, event.last_frame, event.observed_frames) == (
        kind,
        1,
        2,
        2,
    )
    assert event.both_detectors and text not in repr(report)
    assert not audit_pixels([marked], lambda i, f: [], verifier).allowed
    assert audit_pixels([blank], detector, verifier).allowed
    assert not audit_pixels([], detector, verifier).allowed
    with pytest.raises(ValueError):
        audit_pixels([blank], detector, detector)


def test_symmetric_geometry_and_short_clip_survive_recall_pruning():
    cube = np.indices((2, 2, 2)).reshape(3, -1).T
    turned = cube @ Rotation.from_euler("xyz", [0.17, 0.53, 0.38]).as_matrix()
    guard = CrossModalContaminationGuard(top_k=1)
    assert (
        guard.compare(
            CrossModalRecord("x", points=cube), CrossModalRecord("y", points=turned[::-1])
        ).action
        == "merge"
    )
    video = CrossModalRecord("full", frames=_images(), clip=np.eye(5))
    sub = CrossModalRecord("excerpt", frames=_images()[1:4], clip=np.eye(5)[1:4])
    distractor = CrossModalRecord("mean", clip=np.tile(sub.clip.mean(0), (3, 1)))
    for mode in ("exact", "ann"):
        decisions = list(guard.scan([sub], [distractor, video], search=mode))
        assert [(d.eval_id, d.action) for d in decisions] == [
            ("mean", "quarantine"),
            ("full", "merge"),
        ]
    ordered_renders = CrossModalRecord("renders", views=_images(), dino=np.eye(5))
    assert guard.compare(sub, ordered_renders).evidence == "aligned_clip"


def test_model_impact_includes_implicit_family_dependencies():
    with ColumnLineageGraph() as graph:
        graph.merge_families("first", "second")
        graph.merge_families("second", "third")
        source = _store(graph, "third", "raw")
        graph.record_run("geometry-only", [source])
        split = _store(graph, "third", "split", source, kind="split")
        report = graph.materialize(
            "pool", "report", OP, EMPTY, lambda: b"score", parents=iter([split])
        )
        assert report.cache_key == OP.cache_key(EMPTY, [split.artifact_hash])
        graph.record_run("family-aware", [report])
        assert graph.revoke_assets(["first"]) == ["family-aware"]
        assert graph.family("third") == "second"
        assert graph.lookup("pool", "report") is None
        assert graph.read(source) == b"raw"
