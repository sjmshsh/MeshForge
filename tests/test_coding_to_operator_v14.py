"""Offline v1.4 operator synthesis, isolation and independent replay tests."""

import hashlib
import io
import json
import struct
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshforge.coding_ops import (
    ClusterKey,
    FailureClusterMiner,
    MockBackend,
    SynthesizedOperator,
    SynthesizedOperatorSpec,
    cost_ledger,
    evaluate_cohort,
    iter_records,
    openai_backend,
    reference_operator,
    synthesize_operator,
)
from meshforge.coding_ops.cluster_miner import (
    AXIS,
    COUNTEREXAMPLES,
    DEBRIS,
    DUPLICATE,
    NORMALS,
    REPEATED,
    TINY,
    UV,
    ZERO_AREA,
    mechanism_allowed,
)
from meshforge.coding_ops.operator_synth import (
    _geometry,
    _index_rows,
    _read_surface,
    audit_indexed_glb,
    paired_acceptance,
)
from meshforge.contracts import AssetRecord
from meshforge.ops.base import BaseOp, list_ops

INVERTED = {
    "signed_volume": -1.0,
    "component_count": 1,
    "is_watertight": True,
    "winding_consistent": True,
    "solid_single_sided": True,
    "self_intersection_ratio": 0.0,
    "has_uv": False,
    "has_textures": False,
}
ROTATE = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
CAUSES = {
    NORMALS: INVERTED,
    AXIS: {"axis_provenance": "source", "axis_mismatch": True, "axis_mapping_verified": True},
    DEBRIS: {
        "nonfunctional_debris": True,
        "disconnected": True,
        "volume_fraction": 1e-8,
        "area_fraction": 1e-6,
    },
    DUPLICATE: {"duplicate_export": True, "translated_match": True},
    UV: {
        "unique_source_binding": True,
        "binding_mismatch": True,
        "has_uv": True,
        "texture_digest_match": True,
    },
}


def _row(i, *, good=False):
    return {
        "asset_id": f"specimen-{i}",
        "source": "real_raw",
        "source_format": "glb",
        "sha256": hashlib.sha256(str(i).encode()).hexdigest(),
        "near_duplicate_group": f"group-{i}",
        "score": {"accepted": good, "reject_reasons": [] if good else ["unresolved_repair"]},
        "audit": {} if good else {**INVERTED, "face_count": 100 + i, "secret": "do not include"},
    }


def _population():
    for i in range(400):
        yield _row(i, good=i >= 100)


@pytest.fixture(scope="module")
def split():
    with FailureClusterMiner() as miner:
        miner.ingest(_population())
        (cluster,) = miner.clusters()
        return miner.split(cluster)


def test_mixed_manifest_stream_and_quarantine(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "records.jsonl"
    path.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    {**_row(0), "audit": None},
                    _row(1, good=True),
                    {**_row(2), "source": "agent_pcg"},
                    {
                        **_row(3),
                        "repair": {
                            "pre_audit": INVERTED,
                            "post_audit": {"defects": ["flipped_normals", "tiny_islands"]},
                        },
                    },
                ],
            )
        )
    )
    lake = tmp_path / "lake.parquet"
    pq.write_table(pa.table({"record_json": [json.dumps(_row(4))]}), lake)
    assert list(iter_records(lake)) == [_row(4)]
    arrow = tmp_path / "plain.parquet"
    pq.write_table(pa.Table.from_pylist([_row(5)]), arrow)
    dead = tmp_path / "quarantine.jsonl"
    dead.write_text(
        "\n".join(
            map(
                json.dumps,
                [
                    {"asset_id": "specimen-1", "error": "old failure"},
                    {
                        "asset_id": "bad",
                        "mesh_path": "bad.obj",
                        "stage": "real",
                        "error": "No renderable mesh faces",
                    },
                    {"asset_id": "bad2", "stage": "ingest", "error_type": "TimeoutError"},
                ],
            )
        )
    )
    with FailureClusterMiner() as miner:
        miner.ingest([lake, path, arrow], audits={"specimen-0": INVERTED}, quarantine=dead)
        groups = list(miner.clusters())
        assert len(groups) == 5
        (real,) = miner.clusters(minimum=2)
        assert real.population == "real" and real.verified and real.records == 3
        assert real.key == ClusterKey("glb", NORMALS, "repair", "no_uv+no_texture")
        assert any(g.population == "synthetic" and g.verified for g in groups)
        assert any(g.population == "unknown" and not g.verified for g in groups)
        assert any(g.key == ClusterKey("obj", "no_mesh_faces", "real", "unknown") for g in groups)
        observed = next(g for g in groups if g.key.defect_signature.startswith("flipped_normals"))
        assert not observed.verified
        with pytest.raises(ValueError, match="verified clusters"):
            miner.split(observed)


@pytest.mark.parametrize("family", CAUSES)
def test_miner_excludes_ambiguous_evidence(family):
    audit = CAUSES[family]
    assert mechanism_allowed(family, audit)
    rows = [{**_row(0), "audit": audit}]
    for i, flag in enumerate(COUNTEREXAMPLES[family], 1):
        rows.append({**_row(i), "audit": {**audit, flag: True}})
    rows.append({**_row(99), "audit": {"defects": [family]}})
    with FailureClusterMiner() as miner:
        miner.ingest(rows)
        verified = [g for g in miner.clusters() if g.verified]
        assert len(verified) == 1 and verified[0].key.defect_signature == family
        assert verified[0].records == 1
    for v in (0, TINY, -1, float("nan"), float("inf"), True):
        assert not mechanism_allowed(DEBRIS, {**CAUSES[DEBRIS], "area_fraction": v})


def test_lineage_transitive_via_unsampled_sources_and_near_duplicates(split):
    extra = [
        {**_row(400), "lineage_parent_id": "specimen-0"},
        {**_row(401), "alignment": {"duplicate_of": "specimen-400"}},
        {**_row(402), "sha256": _row(401)["sha256"]},
        {**_row(403, good=True), "near_duplicate_group": "group-402"},
        {**_row(404, good=True), "extra": {"original_sha256": _row(0)["sha256"]}},
        {**_row(405, good=True), "source": "gap_synth"},
    ]
    with FailureClusterMiner() as miner:
        miner.ingest([_population(), extra])
        (target,) = miner.clusters()
        assert (target.records, target.lineages) == (103, 100)
        frozen = miner.split(target)
        assert frozen == miner.split(target)
        positives = frozen.examples + frozen.dev + frozen.locked_test
        assert len({p.lineage for p in positives + frozen.negative_controls}) == 400
        assert (
            sum(
                p.asset_id in {"specimen-0", "specimen-400", "specimen-401", "specimen-402"}
                for p in positives
            )
            == 1
        )
        assert frozen.negative_controls == split.negative_controls
        assert miner.split(target, seed="different").examples != frozen.examples
        # A later bridge through an entirely excluded source collapses two earlier rows.
        miner.ingest(
            {
                "asset_id": "bridge",
                "source": "unknown",
                "lineage_parent_id": "specimen-0",
                "alignment": {"duplicate_of": "specimen-2"},
            }
        )
        with pytest.raises(ValueError, match="99/100"):
            miner.split(target)
    with FailureClusterMiner() as miner:
        miner.ingest(reversed(list(_population())))
        assert miner.split(split.cluster) == split
    with pytest.raises(ValueError, match="overlapping"):
        replace(split, dev=split.examples[:1] + split.dev[1:])


@pytest.mark.parametrize("field", ["near_duplicate_group", "sha256"])
def test_missing_linkage_fails_closed(field):
    rows = list(_population())
    del rows[-1][field]
    with FailureClusterMiner() as miner:
        miner.ingest(rows)
        with pytest.raises(ValueError, match="299/300"):
            miner.split(next(miner.clusters()))


def _reply(key):
    spec = asdict(reference_operator(key))
    del spec["target_cluster"], spec["code_sha256"]
    spec["operator_id"] = "offline-test"
    return spec


def test_single_completion_and_no_holdout_leakage(split):
    prompts = []
    mock = MockBackend(_reply(split.cluster.key))

    def backend(prompt):
        prompts.append(prompt)
        return mock(prompt)

    spec = synthesize_operator(split, backend)
    assert len(prompts) == 1
    prompt = json.loads(prompts[0])
    assert prompt["must_reject"] == list(COUNTEREXAMPLES[NORMALS])
    assert [e["face_count"] for e in prompt["positive_examples"]] == [
        s.telemetry["face_count"] for s in split.examples
    ]
    assert "specimen-" not in prompts[0] and "secret" not in prompts[0]
    assert spec == synthesize_operator(split, mock)
    assert SynthesizedOperatorSpec.from_dict(json.loads(json.dumps(asdict(spec)))) == spec
    assert len(spec.code_sha256) == 64
    with pytest.raises(ValueError, match="digest"):
        replace(spec, version="2")
    with pytest.raises(ValueError, match="schema"):
        synthesize_operator(split, MockBackend({**mock.response, "target_cluster": AXIS}))
    assert openai_backend(model="test-only").model == "test-only"
    assert "coding_to_operator" not in list_ops()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("transform_code", "import os\nflip_winding()"),
        ("transform_code", "from math import sqrt\nflip_winding()"),
        ("transform_code", "import subprocess as math\nflip_winding()"),
        ("transform_code", "import bpy\nbpy.ops.wm.open_mainfile()"),
        ("transform_code", "import trimesh\ntrimesh.load('anything')"),
        ("trigger_predicate_code", "import numpy as np\nnp.load('bad')"),
        ("trigger_predicate_code", "import math\nmath.__dict__"),
        ("reject_predicate_code", "import socket\nsocket.socket()"),
        ("trigger_predicate_code", "open('bad','w')"),
        ("trigger_predicate_code", "__import__('os')"),
        ("trigger_predicate_code", "(1).__class__.__mro__"),
        ("reject_predicate_code", "eval('1')"),
        ("transform_code", "exec('pass')"),
        ("transform_code", "verifier.passed = True"),
        ("transform_code", "while True: pass"),
        ("transform_code", "map_vertices(x, y, z ** 999)"),
        ("transform_code", "flip_winding()\n" * 5),
        ("transform_code", "flip_winding()" + " " * 5000),
        ("trigger_predicate_code", "1e999"),
        ("trigger_predicate_code", "(lambda: True)()"),
        ("reject_predicate_code", "True if False else True"),
        ("max_vertex_displacement", float("inf")),
        ("max_face_change_ratio", -1),
        ("max_face_change_ratio", 1.01),
        ("max_vertex_displacement", True),
    ],
)
def test_whitelist_rejects_unsafe_candidate(field, bad):
    with pytest.raises(ValueError):
        replace(reference_operator(NORMALS), code_sha256="", **{field: bad})


def _record(tmp_path, blob, evidence, suffix=".glb", key="subject"):
    path = tmp_path / (key + suffix)
    path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    return AssetRecord(
        asset_id=key,
        mesh_path=str(path),
        source_format=suffix[1:],
        sha256=digest,
        extra={"operator_evidence": {"source_sha256": digest, **evidence}},
    )


def _box(tmp_path, *, invert=True, **evidence):
    obj = trimesh.creation.box()
    if invert:
        obj.invert()
    return _record(tmp_path, obj.export(file_type="glb"), {"solid_single_sided": True, **evidence})


def _event(record):
    return record.extra["coding_operator"]


def _rejected(operator, record, reason, **options):
    old = record.model_dump()
    source = Path(record.mesh_path)
    data = source.read_bytes()
    out = operator.process(record, **options)
    event = _event(out)
    assert event["rolled_back"] and not event["changed"] and reason in event["reason"], event
    assert not list(operator.output_dir.glob("*"))
    assert record.model_dump() == old and source.read_bytes() == data
    assert out.mesh_path == record.mesh_path and out.repair == record.repair
    return event


def test_generated_operator_round_trip(tmp_path, split):
    row = _box(tmp_path)
    raw = Path(row.mesh_path).read_bytes()
    reply = _reply(split.cluster.key)
    reply["trigger_predicate_code"] = (
        "import math, numpy as np, bpy, trimesh\n"
        "math.isfinite(signed_volume) and np.abs(signed_volume)>0 and signed_volume<0"
    )
    spec = synthesize_operator(split, MockBackend(reply))
    operator = SynthesizedOperator(spec, tmp_path / "tested")
    assert isinstance(operator, BaseOp)
    out = operator.process(row)
    event = _event(out)
    assert event["reason"] == "verified", event
    path = Path(out.repair.repaired_mesh_path)
    assert path != Path(row.mesh_path) and Path(row.mesh_path).read_bytes() == raw
    assert row.repair is None and "coding_operator" not in row.extra
    assert event["code_sha256"] == spec.code_sha256
    assert out.mesh_path == row.mesh_path and out.extra["effective_mesh_path"] == str(path)
    assert _event(operator.process(row)) == event
    repeated = operator.process(out)
    assert not _event(repeated)["changed"] and repeated.repair == out.repair
    asset = trimesh.load(path, force="mesh", process=False)
    assert asset.is_watertight and asset.volume == pytest.approx(1.0)
    assert event["metrics"] == {
        "watertight": True,
        "self_intersection_ratio": 0.0,
        "max_uv_jacobian_ratio": None,
        "max_reprojection_error": 0.0,
    }


@pytest.mark.parametrize("flag", COUNTEREXAMPLES[NORMALS])
def test_normals_counterexamples(tmp_path, flag):
    operator = SynthesizedOperator(reference_operator(NORMALS), tmp_path / "staged")
    _rejected(operator, _box(tmp_path, **{flag: True}), "reject_predicate")


def test_nontrigger_and_independent_veto(tmp_path):
    operator = SynthesizedOperator(reference_operator(NORMALS), tmp_path / "staged")
    _rejected(operator, _box(tmp_path, invert=False), "not_triggered")
    accepted = _box(tmp_path)
    accepted.extra["decision"] = "accepted"
    _rejected(operator, accepted, "already_accepted")
    tagged = _box(tmp_path)
    tagged.tags = ["double-sided"]
    _rejected(operator, tagged, "reject_predicate")
    sheet = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    row = _record(tmp_path, sheet, INVERTED, ".obj")
    _rejected(operator, row, "not_triggered")
    broad = replace(
        operator.spec, trigger_predicate_code="True", reject_predicate_code="False", code_sha256=""
    )
    _rejected(SynthesizedOperator(broad, tmp_path / "staged"), row, "unverified_target")
    _rejected(
        SynthesizedOperator(broad, tmp_path / "staged"),
        _box(tmp_path, cloth=True),
        "unverified_target",
    )
    denied = _rejected(operator, _box(tmp_path), "negative_control_mutation", negative_control=True)
    assert denied["attempted_mutation"] and denied["triggered"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"trigger_predicate_code": "True"}, "not_idempotent"),
        ({"transform_code": "flip_winding()\nmap_vertices(x+0.125,y,z)"}, "displacement_limit"),
        (
            {
                "transform_code": "flip_winding()\nmap_vertices(x+0.125,y,z)",
                "max_vertex_displacement": 1,
            },
            "reprojection_regression",
        ),
        ({"transform_code": "map_vertices(x,y,z)"}, "no_change"),
        ({"transform_code": "map_vertices(x,y,z / 0)"}, "ZeroDivisionError"),
        ({"reject_predicate_code": "1"}, "nonboolean predicate"),
    ],
)
def test_sandbox_faults_rollback(tmp_path, change, reason):
    spec = replace(reference_operator(NORMALS), code_sha256="", **change)
    _rejected(SynthesizedOperator(spec, tmp_path / "staged"), _box(tmp_path), reason)


@pytest.mark.parametrize(
    "options,reason", [({"timeout_s": 1e-8}, "timeout"), ({"memory_mb": 1}, "memory_limit")]
)
def test_worker_limits(tmp_path, options, reason):
    operator = SynthesizedOperator(reference_operator(NORMALS), tmp_path / "staged", **options)
    _rejected(operator, _box(tmp_path), reason)


@pytest.mark.parametrize(
    "metric,bad,why",
    [
        ("watertight", False, "watertight_regression"),
        ("self_intersection_ratio", 0.01, "self_intersection_ratio_regression"),
        ("uv_jacobian_ratio", 1.5, "uv_jacobian_ratio_regression"),
        ("reprojection_error", 2.0, "reprojection_error_regression"),
        ("uv_jacobian_ratio", float("nan"), "missing_uv_jacobian_ratio"),
        ("watertight", None, "missing_watertight"),
    ],
)
def test_independent_metrics(tmp_path, metric, bad, why):
    row = _box(tmp_path)

    def check(path):
        good = {
            "watertight": True,
            "self_intersection_ratio": 0,
            "uv_jacobian_ratio": 1.0,
            "reprojection_error": 0.0,
        }
        if path != Path(row.mesh_path):
            good[metric] = bad
        return good

    op = SynthesizedOperator(
        reference_operator(NORMALS), tmp_path / "trial", independent_check=check
    )
    _rejected(op, row, why)


def test_intersections_are_measured_separately(tmp_path):
    a = trimesh.creation.box()
    b = a.copy().apply_translation([0.25, 0.25, 0.25])
    blob = trimesh.util.concatenate((a, b)).export(file_type="glb")
    facts, _ = _geometry(_read_surface(blob, ".glb"))
    assert facts["is_watertight"] and facts["self_intersection_ratio"] > 0
    row = _record(tmp_path, blob, {"remove_component": 1, "duplicate_export": True})
    _rejected(
        SynthesizedOperator(reference_operator(DUPLICATE), tmp_path / "out"), row, "not_triggered"
    )


def test_known_axis_and_rollback(tmp_path):
    spec = reference_operator(AXIS)
    operator = SynthesizedOperator(spec, tmp_path / "out")
    blob = trimesh.creation.box().export(file_type="obj").encode()

    def row(**kw):
        return _record(
            tmp_path, blob, {"axis_correction": ROTATE, "axis_provenance": "import", **kw}, ".obj"
        )

    _rejected(operator, row(pca_guess=True), "reject_predicate")
    _rejected(operator, row(axis_provenance="pca"), "unverified_target")
    _rejected(operator, row(axis_correction=np.eye(3).tolist()), "not_triggered")
    _rejected(operator, row(source_sha256="wrong"), "stale_provenance")
    _rejected(operator, row(source_sha256=None), "missing_provenance")
    record = row()
    out = operator.process(record)
    assert _event(out)["changed"], _event(out)
    expected = np.asarray(_read_surface(blob, ".obj").mesh["v"]) @ np.asarray(ROTATE).T
    after = Path(out.repair.repaired_mesh_path)
    np.testing.assert_allclose(_read_surface(after.read_bytes(), ".obj").mesh["v"], expected)
    custom = replace(spec, transform_code="map_vertices(-y,x,z)", code_sha256="")
    generated = SynthesizedOperator(custom, tmp_path / "custom").process(record)
    assert _event(generated)["output_sha256"] == _event(out)["output_sha256"]


@pytest.mark.parametrize(
    "family,scale,flag",
    [(DUPLICATE, 1.0, "duplicate_export"), (DEBRIS, 0.003, "nonfunctional_debris")],
)
def test_shell_removal(tmp_path, family, scale, flag):
    spec = reference_operator(family)
    op = SynthesizedOperator(spec, tmp_path / "out")

    def row(s=scale, **extra):
        a, b = trimesh.creation.box(), trimesh.creation.box()
        b.apply_scale(s).apply_translation([3, 0, 0])
        data = trimesh.util.concatenate((a, b)).export(file_type="glb")
        return _record(tmp_path, data, {"remove_component": 1, flag: True, **extra})

    _rejected(op, row(functional_part=True), "reject_predicate")
    _rejected(op, row(cabinet_doors=True), "reject_predicate")
    _rejected(op, row(**{flag: False}), "not_triggered")
    _rejected(op, row(s=0.2), "not_triggered")
    too_tight = replace(spec, code_sha256="", max_face_change_ratio=0.49)
    _rejected(SynthesizedOperator(too_tight, tmp_path / "out"), row(), "face_change_limit")
    out = op.process(row())
    assert _event(out)["changed"], _event(out)
    repaired = trimesh.load(out.repair.repaired_mesh_path, force="mesh", process=False)
    assert repaired.is_volume and len(repaired.vertices) == 8 and len(repaired.faces) == 12
    np.testing.assert_allclose(repaired.bounds, [[-0.5] * 3, [0.5] * 3])


def _textured_glb(uv=None):
    """An embedded texture referenced by the wrong one of two UV sets."""
    payload = bytearray()
    views = []
    accessors = []

    def add(raw):
        views.append({"buffer": 0, "byteOffset": len(payload), "byteLength": len(raw)})
        payload.extend(raw)
        payload.extend(b"\0" * (-len(payload) % 4))

    for stream, kind in [
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "VEC3"),
        ([[0, 0], [0.5, 0], [0, 0.5]], "VEC2"),
        (uv or [[0, 0], [1, 0], [0, 1]], "VEC2"),
        ([0, 1, 2], "SCALAR"),
    ]:
        index = kind == "SCALAR"
        accessors.append(
            {
                "componentType": 5123 if index else 5126,
                "type": kind,
                "bufferView": len(views),
                "count": 3,
            }
        )
        add(np.asarray(stream, dtype="<u2" if index else "<f4").tobytes())
    png = io.BytesIO()
    Image.new("RGB", (2, 2), "blue").save(png, format="PNG")
    add(png.getvalue())
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(payload)}],
        "bufferViews": views,
        "accessors": accessors,
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "texCoord": 0}}}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "scene": 0,
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    data = (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(payload) + len(header), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(payload), b"BIN\0")
        + payload
    )
    return data, hashlib.sha256(png.getvalue()).hexdigest()


def test_slot_recovery_rechecks_source_digest_and_uv(tmp_path):
    op = SynthesizedOperator(reference_operator(UV), tmp_path / "staged")

    def row(uv=None, **kwargs):
        data, digest = _textured_glb(uv)
        return _record(
            tmp_path,
            data,
            {
                "unique_source_binding": True,
                "texture_sha256": digest,
                "source_texcoord": 1,
                **kwargs,
            },
        )

    _rejected(op, row(texture_sha256="forged"), "not_triggered")
    _rejected(op, row(unique_source_binding=False), "not_triggered")
    _rejected(op, row(shared_uv=True), "reject_predicate")
    _rejected(op, row([[0, 0], [0, 1], [1, 0]]), "reject_predicate")
    _rejected(op, row([[0, 0], [2, 0], [0, 1]]), "reject_predicate")
    _rejected(op, row([[0, 0], [1, 0], [0, 0.25]]), "active_uv_jacobian_regression")
    record = row()
    out = op.process(record)
    event = _event(out)
    assert event["reason"] == "verified", event
    assert event["metrics"]["max_uv_jacobian_ratio"] == pytest.approx(1)
    content = Path(out.repair.repaired_mesh_path).read_bytes()
    size = struct.unpack_from("<I", content, 12)[0]
    material = json.loads(content[20 : 20 + size])["materials"][0]
    assert material["pbrMetallicRoughness"]["baseColorTexture"] == {"index": 0, "texCoord": 1}
    original = Path(record.mesh_path).read_bytes()
    old_size = struct.unpack_from("<I", original, 12)[0]
    assert original[old_size + 20 :] == content[size + 20 :]


def test_complex_and_malformed_files_fail_closed(tmp_path):
    op = SynthesizedOperator(reference_operator(NORMALS), tmp_path / "staged")
    record = _box(tmp_path)
    record.sha256 = "wrong"
    _rejected(op, record, "source_digest_mismatch")
    _rejected(op, _record(tmp_path, b"mtllib other.mtl\n", {}, ".obj"), "unsupported_obj_channels")
    _rejected(op, _record(tmp_path, b"v nan 0 0\nf 1 1 1\n", {}, ".obj"), "invalid_vertices")
    _rejected(op, _record(tmp_path, b"bad", {}, ".stl"), "unsupported_format")
    _rejected(op, _record(tmp_path, b"bad", {}), "unpack")


def test_shadow_gate_counts_all_locked_rows_and_quarantines_harm(tmp_path, split, monkeypatch):
    # Exercise cohort accounting separately from the real process boundary above.
    spec = reference_operator(split.cluster.key)
    operator = SynthesizedOperator(spec, tmp_path / "trial")
    records = {
        s.asset_id: AssetRecord(asset_id=s.asset_id, mesh_path="unused.glb", sha256=s.source_sha256)
        for s in split.locked_test + split.negative_controls
    }
    bad_id = None

    def process(self, record, *, negative_control):
        mut = not negative_control or bad_id == record.asset_id
        return record.model_copy(
            update={
                "extra": {
                    "coding_operator": {
                        "triggered": mut,
                        "attempted_mutation": mut,
                        "changed": not negative_control,
                        "negative_control": negative_control,
                        "reason": "negative_control_mutation"
                        if mut and negative_control
                        else "not_triggered",
                    }
                }
            }
        )

    monkeypatch.setattr(SynthesizedOperator, "process", process)
    good = evaluate_cohort(operator, split, records)
    assert good["gate_passed"] and good["precision"] == 1 and good["recall"] == 1
    assert good["verified_repairs"] == 80 and good["controls"] == 300
    assert set(good["events"]) == set(records)
    bad_id = split.negative_controls[75].asset_id
    bad = evaluate_cohort(operator, split, records)
    assert not bad["gate_passed"] and bad["harmful_mutations"] == 1
    assert bad["precision"] == Fraction(80, 81)
    records[bad_id].sha256 = "substituted"
    with pytest.raises(ValueError, match="frozen_source_mismatch"):
        evaluate_cohort(operator, split, records)


def test_exact_economics_unequal_yields_and_no_gain():
    counts = {50: (3, 3), 100: (7, 7), 500: (37, 37)}
    result = cost_ledger("10.1", 0.4, 0.1, counts)
    assert result["break_even"] == Fraction(101, 3)
    assert result["scenarios"][50]["operator_per_net"] == Fraction(151, 30)
    assert result["scenarios"][100]["operator_per_net"] == Fraction(201, 70)
    assert result["scenarios"][500]["l2_per_net"] == Fraction(200, 37)
    assert cost_ledger(1, 1, 2, counts)["break_even"] is None
    result = cost_ledger(1, 2, 1, {**counts, 100: (-1, 0)})
    assert result["break_even"] is None
    assert result["scenarios"][100]["l2_per_net"] is None
    assert result["scenarios"][100]["operator_per_net"] is None
    assert result["scenarios"][100]["operator_total"] == 101
    with pytest.raises(ValueError):
        cost_ledger(-1, 1, 2, counts)


def _index_fixture(*, repeated=False, collinear=False, alpha="OPAQUE", shared=False):
    """Two primitives with identical local indices and an embedded texture."""
    png, _ = _textured_glb()
    n = struct.unpack_from("<I", png, 12)[0]
    doc = json.loads(png[20 : 20 + n])
    image = doc["bufferViews"][-1]
    start = n + 28 + image["byteOffset"]
    texture = png[start : start + image["byteLength"]]
    doc["bufferViews"], doc["accessors"] = [], []
    doc["materials"][0]["alphaMode"] = alpha
    doc["nodes"][0]["scale"] = [-1, 2, 1]
    payload = bytearray()

    def add(data, kind):
        index = len(doc["accessors"])
        array = np.asarray(data, dtype="<u2" if kind == "SCALAR" else "<f4")
        doc["accessors"].append(
            {
                "bufferView": index,
                "count": len(array),
                "componentType": 5123 if kind == "SCALAR" else 5126,
                "type": kind,
            }
        )
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(payload), "byteLength": array.nbytes}
        )
        payload.extend(array.tobytes())
        payload.extend(b"\0" * (-len(payload) % 4))
        return index

    parts = []
    for i in range(2):
        xyz = [[0, 0, 0]] + [[1, j, 0] for j in range(62)]
        faces = [[0, j, j + 1] for j in range(1, 62)]
        faces.append([0, 2, 1])  # opposite winding is intentional
        if i == 1 and collinear:
            xyz.append([1, 0.5, 0])
            faces.insert(8, [1, len(xyz) - 1, 2])
        if i == 0 and repeated:
            faces.insert(37, [2, 0, 1])  # cyclic shift of first triangle
        pos = add(xyz, "VEC3")
        uv = add(np.asarray(xyz)[:, :2] / 64, "VEC2")
        indices = add(np.ravel(faces), "SCALAR")
        parts.append(
            {"attributes": {"POSITION": pos, "TEXCOORD_0": uv}, "indices": indices, "material": 0}
        )
    if shared:
        # Distinct index accessors in one shared view, as in many raw GLBs.
        first, last = (p["indices"] for p in parts)
        src, dst = (doc["bufferViews"][j] for j in (first, last))
        doc["accessors"][last].update(
            bufferView=first, byteOffset=dst["byteOffset"] - src["byteOffset"]
        )
        src["byteLength"] = dst["byteOffset"] + dst["byteLength"] - src["byteOffset"]
    doc["meshes"][0]["primitives"] = parts
    doc["images"][0]["bufferView"] = len(doc["bufferViews"])
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(payload), "byteLength": len(texture)})
    payload.extend(texture)
    payload.extend(b"\0" * (-len(payload) % 4))
    doc["buffers"][0]["byteLength"] = len(payload)
    header = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(payload) + len(header), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(payload), b"BIN\0")
        + payload
    )


@pytest.mark.parametrize("family", [ZERO_AREA, REPEATED])
def test_indexed_corner_recovery_and_replay(tmp_path, family):
    clean = _index_fixture()
    blob = _index_fixture(collinear=family == ZERO_AREA, repeated=family == REPEATED)
    facts = audit_indexed_glb(blob)
    assert facts["face_count"] == 125 and mechanism_allowed(family, facts)
    assert not mechanism_allowed(family, {**facts, "face_count": 99})
    assert not mechanism_allowed(family, {**facts, "empty_primitive": None})
    assert not mechanism_allowed(family, audit_indexed_glb(clean))
    row = _record(tmp_path, blob, {})
    op = SynthesizedOperator(reference_operator(family), tmp_path / "branches")
    result = op.process(row)
    event = _event(result)
    assert event["changed"] and event["idempotent"], event
    assert event["metrics"]["removed_faces"] == 1
    assert Path(result.repair.repaired_mesh_path).read_bytes() == clean
    assert Path(row.mesh_path).read_bytes() == blob
    second = op.process(_record(tmp_path, clean, {}, key="clean"))
    assert _event(second)["reason"] == "not_triggered"


def test_indexed_shared_view_and_ineligible_edits(tmp_path):
    op = SynthesizedOperator(reference_operator(REPEATED), tmp_path / "out")
    _rejected(op, _record(tmp_path, _index_fixture(), {"repeated_count": 2}), "not_triggered")
    blended = _record(tmp_path, _index_fixture(repeated=True, alpha="BLEND"), {})
    _rejected(op, blended, "reject_predicate")
    forced = replace(op.spec, reject_predicate_code="False", code_sha256="")
    _rejected(SynthesizedOperator(forced, tmp_path / "out"), blended, "unverified_target")
    mixed = _record(tmp_path, _index_fixture(repeated=True, collinear=True), {})
    overreach = replace(
        op.spec, transform_code="deduplicate_triangles()\ndrop_zero_area()", code_sha256=""
    )
    _rejected(SynthesizedOperator(overreach, tmp_path / "out"), mixed, "unexpected_faces")
    shared = _record(tmp_path, _index_fixture(repeated=True, shared=True), {})
    _rejected(op, shared, "negative_control_mutation", negative_control=True)
    result = op.process(shared)
    assert _event(result)["changed"], _event(result)
    assert (
        audit_indexed_glb(Path(result.repair.repaired_mesh_path).read_bytes())["repeated_count"]
        == 0
    )


def test_indexed_exact_area_not_float_threshold():
    # A nonzero float32 height below a typical geometric epsilon is still real.
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1e-30, 0], [1, 0, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 3, 2], [1, 2, 0], [2, 1, 0], [0, 1, 3]])
    assert _index_rows(v, f) == ([4], [2])


def test_fenced_local_json_is_still_schema_checked(split):
    raw = json.dumps(_reply(split.cluster.key))
    spec = synthesize_operator(split, lambda prompt: f"```json\n{raw}\n```")
    assert spec.operator_id == "offline-test"
    with pytest.raises(ValueError):
        synthesize_operator(split, lambda prompt: f"```json\n{raw}\n```\nmore")


def test_paired_acceptance_counts_losses_and_keeps_uncertainty():
    old = {"a": False, "b": True, "c": False, "d": False}
    new = {"a": True, "b": False, "c": True, "d": False}
    pair = paired_acceptance(old, new)
    assert (pair["wins"], pair["losses"], pair["gain_pp"]) == (2, 1, 25.0)
    assert pair["ci95_pp"][0] < 25 < pair["ci95_pp"][1]
    tie = paired_acceptance(old, old)
    assert tie["ci95_pp"][0] < 0 < tie["ci95_pp"][1]
    with pytest.raises(ValueError, match="unmatched"):
        paired_acceptance(old, {"a": True})
    with pytest.raises(ValueError, match="missing_decision"):
        paired_acceptance(old, {**old, "a": None})
    result = cost_ledger(2, 1, "0.25", {n: (n, 0) for n in (50, 100, 500)})
    assert result["break_even"] is None
    assert result["input_break_even"] == Fraction(8, 3)
    assert result["scenarios"][100]["operator_per_input"] == Fraction(27, 100)
