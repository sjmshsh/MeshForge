import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meshforge.contracts import (
    AnnotationRecord,
    AssetRecord,
    AssetSource,
    AuditReport,
    RepairResult,
    SalvageTier,
)
from meshforge.ops import get_op_cls
from meshforge.ops._isp_postprocess import ISPConfig, apply_isp, postprocess_file
from meshforge.ops.gap_synth import (
    GapDrivenSynthOp,
    geometry_gate,
    load_gaps,
    sample_gaps,
    validate_geometry_program,
)
from meshforge.ops.l2_salvage import L2AgentSalvageOp, OpenAIPatchAgent, diagnose, validate_patch


def test_registered_operators_and_gray_zone_routing(tmp_path):
    assert get_op_cls("l2_agent_salvage") is L2AgentSalvageOp
    assert get_op_cls("gap_driven_synth") is GapDrivenSynthOp
    operator = L2AgentSalvageOp(output_dir=tmp_path)
    raw = AssetRecord(asset_id="clean", mesh_path="mesh.glb")
    assert operator.process(raw) is raw
    assert list(tmp_path.iterdir()) == []
    gray = raw.model_copy(update={
        "audit": AuditReport(defects=["missing_material", "non_manifold_edges"]),
        "annotation": AnnotationRecord(orientation_ok=False, has_clutter_or_floor=True),
    })
    assert diagnose(gray) == {"missing_material", "wrong_orientation", "clutter_floor"}


@pytest.mark.parametrize("patch", [
    "import bpy\nremove_clutter(0)",
    "bpy.ops.wm.save_as_mainfile(filepath='bad.blend')",
    "ground_asset()\nwhile True: pass",
    "rotate_asset('x', 45)",
    "rotate_asset('x', float(90))",
    "rotate_asset('x', 1e308)",
    "remove_clutter(True)",
    "remove_clutter(-1)",
    "remove_clutter(2)",
    "remove_clutter(0)\nremove_clutter(0)",
    "remove_clutter(*[0])",
    "settle_part(0)",
    "restore_materials(palette='wood')",
    "ground_asset()",
    "remove_clutter(0)\n" + "#" * 8192,
])
def test_agent_patch_rejects_code_and_out_of_bounds(patch):
    with pytest.raises(ValueError):
        validate_patch(patch, 2, {"clutter_floor", "wrong_orientation"})


def test_patch_literal_plan():
    assert validate_patch(
        "remove_clutter(1)\nrotate_asset('x', -90)\nground_asset()", 2,
        {"clutter_floor", "wrong_orientation"},
    ) == [("remove_clutter", (1,)), ("rotate_asset", ("x", -90)), ("ground_asset", ())]


def _audit(**updates):
    return AuditReport(
        **{
            "vertex_count": 32, "face_count": 28, "component_count": 1, "is_watertight": True,
            "bbox_extents": [1.2, 0.8, 0.5], "has_uv": True, "material_count": 2, **updates,
        }
    )


def _make_views(folder, color):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    cameras = []
    for index in range(2):
        frame = Image.new("RGBA", (36, 36))
        frame.paste(color, (2, 2, 34, 34))
        path = folder / f"view_{index:02d}.png"
        frame.save(path)
        cameras.append({"image": str(path)})
    camera_path = folder / "cameras.json"
    camera_path.write_text(json.dumps(cameras))
    return {
        "views": [cam["image"] for cam in cameras], "cameras_path": str(camera_path),
        "render_time": 0.3, "framing": {"center": [0, 0, 0], "radius": 1},
    }


def test_salvage_falls_back_and_updates_contract(monkeypatch, tmp_path):
    calls = []

    def blender(config, workdir, name, request):
        calls.append(request)
        if name == "before":
            return {
                **_make_views(request["output_dir"], (255, 0, 0, 255)),
                "audit": _audit(component_count=2, face_count=29, ground_offset_z=-0.4)
                .model_dump(exclude={"defects", "recommended_tier"}),
                "parts": [{"index": 0}, {"index": 1}], "clutter_candidates": [1],
                "missing_material_faces": 0, "floating_candidates": [],
            }
        Path(request["output"]).touch()
        return {
            **_make_views(request["output_dir"], (120, 0, 0, 255)),
            "audit": _audit().model_dump(exclude={"recommended_tier"}),
            "removed_faces": 1, "actions": ["remove_clutter", "ground_asset"],
            "clutter_candidates": [], "missing_material_faces": 0, "floating_candidates": [],
        }

    monkeypatch.setattr("meshforge.ops.l2_salvage._run_blender", blender)
    operator = L2AgentSalvageOp(
        output_dir=tmp_path, patch_agent=lambda brief: ("import bpy", 21),
    )
    raw = AssetRecord(
        asset_id="floor", mesh_path="a.glb",
        annotation=AnnotationRecord(has_clutter_or_floor=True),
        repair=RepairResult(repaired_mesh_path="l1.blend"),
    )
    result = operator.process(raw)
    assert result.source == AssetSource.REAL_SALVAGED
    assert raw.annotation.has_clutter_or_floor and not result.annotation.has_clutter_or_floor
    assert result.repair.salvage_success and result.repair.agent_tokens_used == 21
    assert result.repair.pre_audit.face_count == 29 and result.repair.post_audit.face_count == 28
    assert result.repair.post_audit.recommended_tier == SalvageTier.L2_SALVAGED
    assert Path(result.repair.patch_script_path).read_text().splitlines()[1] == "remove_clutter(1)"
    assert Path(result.render.contact_sheet_path).is_file()
    assert calls[0]["input"].endswith("l1.blend")
    assert calls[1]["plan"][0] == ("remove_clutter", (1,))
    assert [item["backend"] for item in result.extra["l2_salvage"]["attempts"]] == ["agent", "rules"]


def test_failed_salvage_preserves_existing_mesh(monkeypatch, tmp_path):
    def broken_blender(*args):
        raise FileNotFoundError("blender")

    monkeypatch.setattr("meshforge.ops.l2_salvage._run_blender", broken_blender)
    raw = AssetRecord(
        asset_id="orientation", mesh_path="a.glb",
        annotation=AnnotationRecord(orientation_ok=False),
        repair=RepairResult(repaired_mesh_path="l1.blend", post_audit=_audit()),
    )
    result = L2AgentSalvageOp(output_dir=tmp_path).process(raw)
    assert result.mesh_path == "a.glb" and result.repair.repaired_mesh_path == "l1.blend"
    assert result.repair.post_audit == raw.repair.post_audit
    assert not result.repair.salvage_success and "blender" in result.extra["l2_salvage"]["error"]


def test_openai_compatible_backend_uses_contact_sheet(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")

    class MockCompletions(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "choices": [{"message": {"content": "rotate_asset('x', 180)"}}],
                "usage": {"total_tokens": 73},
            }).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockCompletions)
    task = threading.Thread(target=server.serve_forever, daemon=True)
    task.start()
    try:
        sheet = _make_views(tmp_path, (1, 2, 3, 255))["views"][0]
        agent = OpenAIPatchAgent(f"http://127.0.0.1:{server.server_port}/v1", "local-vlm")
        assert agent({"contact_sheet": sheet, "defects": ["wrong_orientation"]}) == (
            "rotate_asset('x', 180)", 73,
        )
        path, request = calls[0]
        assert path == "/v1/chat/completions"
        assert request["model"] == "local-vlm"
        assert request["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png")
    finally:
        server.shutdown()
        task.join(timeout=2)
        server.server_close()


def test_gap_report_prioritizes_deficits_and_interleaves(tmp_path):
    report = {"gaps": [
        {"category": " Robot Gripper ", "complexity": "hard", "material": "metal", "deficit": 10},
        {"category": "traffic cone", "material": "plastic", "deficit": 2},
        {"category": "stool", "deficit": 0},
    ]}
    path = tmp_path / "gap_report.json"
    path.write_text(json.dumps(report))
    gaps = load_gaps(path)
    assert [(gap.category, i) for gap, i in sample_gaps(gaps, 5)] == [
        ("robot gripper", 0), ("traffic cone", 0), ("robot gripper", 1),
        ("traffic cone", 1), ("robot gripper", 2),
    ]
    assert len(sample_gaps(gaps, 1000)) == 12
    assert not sample_gaps(gaps, 0)
    with pytest.raises(ValueError):
        load_gaps({"gaps": report["gaps"][:1] * 2})


def test_geometry_and_program_constraints():
    assert geometry_gate(_audit()) == []
    assert set(geometry_gate(_audit(
        face_count=2, component_count=3, is_watertight=False, bbox_extents=[1, float("nan"), 4],
        ground_offset_z=0.03, degenerate_face_ratio=0.04,
    ))) == {
        "disconnected_geometry", "non_manifold_geometry", "face_count_out_of_range",
        "dimensions_out_of_range", "off_ground", "degenerate_geometry",
    }
    box = {"kind": "box", "at": [0, 0, 0], "size": [1, 0.8, 0.5]}
    assert validate_geometry_program(json.dumps([box]))[0]["operation"] == "union"
    for program in ([{**box, "at": [0, 0, float("inf")]}], [{**box, "operation": "difference"}],
                    [{**box, "path": "unsafe"}], [box] * 33, "__import__('bpy')"):
        with pytest.raises(ValueError):
            validate_geometry_program(program)


def test_gap_generation_uses_geometry_gate_before_blind_judge(monkeypatch, tmp_path):
    calls = []

    def fake_blender(config, directory, command, request, extension):
        calls.append(request)
        Path(request["output"]).touch()
        audit = _audit(component_count=2 if request["profile"] == "traffic_cone" else 1)
        return {**_make_views(request["output_dir"], (90, 120, 185, 255)), "audit": audit.model_dump()}

    scores = []

    def blind_judge(images):
        assert isinstance(images, tuple) and all(image.startswith(b"\x89PNG") for image in images)
        scores.extend(images)
        return 0.81

    monkeypatch.setattr("meshforge.ops.gap_synth._run_blender", fake_blender)
    synth = GapDrivenSynthOp(
        output_dir=tmp_path, max_synth_assets=2, blind_judge=blind_judge,
        gap_report={"gaps": [
            {"category": "Flange", "complexity": "hard", "material": "metal", "deficit": 1},
            {"category": "Traffic Cone", "complexity": "easy", "material": "plastic", "deficit": 1},
        ]},
    )
    original = AssetRecord(asset_id="original", mesh_path="original.blend")
    records = synth.process_batch([original])
    assert len(records) == 2 and records[0] is original and len(calls) == 2
    result = records[1]
    assert result.source == AssetSource.GAP_SYNTH and result.score.accepted and len(scores) == 2
    assert result.render.rgb_paths != result.extra["gap_synth"]["raw_rgb_paths"]
    assert Path(result.render.contact_sheet_path).is_file()
    rejection = next(tmp_path.glob("synth-traffic-cone-*/record.json"))
    assert json.loads(rejection.read_text())["score"]["reject_reasons"] == ["disconnected_geometry"]


def test_isp_seeded_ablation_and_finite_values(tmp_path):
    frame = np.full((48, 64, 4), 173, dtype=np.uint8)
    frame[:, :12, 3] = 0
    depth = np.linspace(0, 1, 48 * 64, dtype=np.float32).reshape((48, 64))
    assert np.array_equal(frame, apply_isp(frame, ISPConfig(enabled=False), seed=123))
    result = apply_isp(frame, seed=123, depth=depth)
    assert np.array_equal(result, apply_isp(frame, seed=123, depth=depth))
    assert np.array_equal(result[..., 3], frame[..., 3])
    assert not np.array_equal(result[..., :3], frame[..., :3])
    assert not np.array_equal(result, apply_isp(frame, seed=124, depth=depth))
    assert result.dtype == frame.dtype
    floating = np.array([[[float("inf"), float("-inf"), float("nan")]]], dtype=np.float32)
    finite = apply_isp(floating)
    assert np.isfinite(finite).all() and ((0 <= finite) & (finite <= 1)).all()
    with pytest.raises(ValueError):
        apply_isp(frame, depth=depth[:, :-1])
    with pytest.raises(ValueError):
        ISPConfig(vignette_strength=float("nan"))
    before, after = tmp_path / "before.png", tmp_path / "after.png"
    Image.fromarray(frame).save(before)
    postprocess_file(before, after, ISPConfig(enabled=False))
    with Image.open(after) as image:
        assert np.array_equal(frame, np.asarray(image))
