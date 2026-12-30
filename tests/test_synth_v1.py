"""Offline tests exercise orchestration, rollback, geometry and statistics without model weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meshforge.contracts import (
    AssetRecord,
    AssetSource,
    AuditReport,
    QualityScore,
    RenderBundle,
    SalvageTier,
)
from meshforge.synth import agent_l2_surgery as surgery
from meshforge.synth import agent_pcg as pcg
from meshforge.synth import gen3d_bootstrap as bootstrap
from meshforge.synth.physics_layout import settle, verify_contacts
from meshforge.synth.sim2real import camera_isp, cmmd, dinov2_fid, evaluate_tiers, render_tiers


@pytest.mark.parametrize(
    "bad",
    [
        "import os\nos.system('id')",
        "from subprocess import run",
        "import urllib.request",
        "import socket as math",
        "open('/tmp/a','w')",
        "eval('1')",
        "exec('pass')",
        "f = __import__",
        "p=bpy.ops.wm\np.open_mainfile(filepath='other.blend')",
        "bpy.data.images.load('/etc/file')",
        "bpy.ops.export_scene.gltf(filepath='surprise.glb')",
        "import bpy\nbpy.app.handlers.clear()",
        "getattr(bpy,'data')",
        "bpy.context.scene.__class__",
        "'{}'.format(bpy)",
        "while True: pass",
        "(lambda: 0)()",
        "from .math import pi",
        "from math import *",
        "@open\ndef xyz(): pass",
        "a=bpy.data.libraries",
        "",
        "def broken(",
    ],
)
def test_unsafe_rejected_before_blender(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(
        pcg.shutil, "which", lambda _: pytest.fail("must reject before resolving Blender")
    )
    with pytest.raises(pcg.UnsafeScript):
        pcg.BlenderSandbox().run(bad, tmp_path)


def test_custom_geometry_allowed():
    pcg.validate_script("""
import bpy, math, bmesh
from mathutils import Matrix,Vector
def build(scale=1):
    m=material("Bronze",(0.5,0.4,0.3),0.7)
    for i in range(3):
        rod((0,0,0),(math.cos(i),math.sin(i),scale),0.03,m)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1)
build()
""")
    pcg.validate_script("""
for o in list(bpy.context.scene.objects):
    if o.type=='LIGHT' or o.name.lower().startswith('pedestal'):
        bpy.data.objects.remove(o,do_unlink=True)
    elif not o.parent:
        o.matrix_world=Matrix.Rotation(radians(90),4,'X') @ o.matrix_world
canonicalize()
""")
    for code in [pcg._DRIVER, pcg._LIBRARY, pcg._FINISH]:
        compile(code, "blender.py", "exec")


def test_sandbox_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(pcg.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="bubblewrap"):
        pcg.BlenderSandbox().run("import bpy", tmp_path)


def test_api_uses_only_prompt_and_inline_image(tmp_path, monkeypatch):
    from io import BytesIO

    img = tmp_path / "secret-name.png"
    Image.new("RGB", (1, 1)).save(img)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://test.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local")

    def request(req, timeout):
        assert req.full_url.endswith("/v1/chat/completions")
        assert req.headers["Authorization"] == "Bearer local"
        assert b"secret-name" not in req.data
        msg = json.loads(req.data)["messages"]
        assert len(msg) == 1 and msg[0]["content"][1]["image_url"]["url"].startswith(
            "data:image/png"
        )
        return BytesIO(b'{"choices":[{"message":{"content":"result"}}]}')

    monkeypatch.setattr(pcg.urllib.request, "urlopen", request)
    assert pcg.OpenAIChat("vision")("caption", img) == "result"


class Responses:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    def __call__(self, prompt, image=None):
        self.calls.append((prompt, image))
        value = next(self.answers)
        return value if isinstance(value, str) else json.dumps(value)


def blueprint():
    return {
        "dimensions": [1, 1, 2],
        "parts": [
            {
                "name": n,
                "dimensions": [1, 1, 1],
                "center": [0, 0, i + 0.5],
                "material": "secret-alloy",
            }
            for i, n in enumerate(["a", "b"])
        ],
        "materials": {"secret-alloy": {"rgb": [1, 0, 0], "roughness": 0.4, "metallic": 0.2}},
    }


def rubric(score):
    return {
        "silhouette": score,
        "proportions": score,
        "part_completeness": score,
        "materials": score,
        "overall": score,
        "critique": "make the feet broader",
    }


class Sandbox:
    def __init__(self, fail_once=False):
        self.fail_once = fail_once
        self.runs = []

    def run(self, code, output, *, source=None, inspect=False):
        if inspect:
            hierarchy = output / "hierarchy.json"
            hierarchy.write_text(
                json.dumps(
                    [
                        {
                            "name": "ground51",
                            "type": "MESH",
                            "parent": None,
                            "vertices": 4,
                            "bounds": [[0] * 3, [1] * 3],
                            "materials": [],
                        }
                    ]
                )
            )
            return hierarchy
        self.runs.append(code)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("Traceback: floating disconnected parts: 3")
        candidate = output / "candidate.glb"
        candidate.write_bytes(b"new")
        return candidate


def inspect(mesh, output, config, asset_id):
    before = output.name == "before"
    return AssetRecord(
        asset_id=asset_id,
        mesh_path=str(mesh),
        audit=AuditReport(
            face_count=10,
            component_count=1,
            defects=["floating_parts"] if before else [],
            has_uv=True,
            has_textures=True,
            is_watertight=True,
        ),
        render=RenderBundle(
            output_dir=str(output),
            num_views=6,
            rgb_paths=[str(output / f"{i}.png") for i in range(6)],
            contact_sheet_path=str(output / "sheet.png"),
        ),
    )


def test_repair_then_blind_refinement_keeps_best(monkeypatch, tmp_path):
    monkeypatch.setattr(pcg, "inspect_asset", inspect)
    coder = Responses(
        blueprint(), "import os", "box((0,0,0),(1,1,1),m)", "build_number=123", "build_number=456"
    )
    critic = Responses(rubric(9), rubric(5))
    box = Sandbox(fail_once=True)
    asset = pcg.AgentPCG(coder, critic, box).generate("unseen object", tmp_path)
    assert asset.source == AssetSource.GAP_SYNTH and Path(asset.mesh_path).parent.name == "r01"
    assert len(box.runs) == 3 and asset.extra["rounds"][0]["recovered"]
    assert not asset.extra["rounds"][0]["attempts"][0]["ast_pass"]
    assert "Traceback: floating disconnected parts: 3" in coder.calls[3][0]
    assert "make the feet broader" in coder.calls[4][0]
    assert len(critic.calls) == 2
    for prompt, path in critic.calls:
        assert "unseen object" in prompt and path.name == "sheet.png"
        assert all(
            s not in prompt for s in ("secret-alloy", "build_number", "feet broader", "Traceback")
        )
    assert (tmp_path / "r02" / "model.py").is_file()


def test_invalid_round_stops_after_retry_limit(tmp_path):
    model = Responses(blueprint(), "exec('')", "import socket", "open('a')")
    with pytest.raises(RuntimeError, match="No valid candidate"):
        pcg.AgentPCG(model, Responses(), Sandbox(), rounds=1).generate("device", tmp_path)
    assert len(model.calls) == 4


@pytest.mark.parametrize(
    "score,alignment,accept",
    [
        (4, None, False),
        (6, None, False),
        (7, None, True),
        (7, 0.1, False),
        (7, 0.5, False),
        (7, 0.7, True),
    ],
)
def test_l2_two_gate_rollback(tmp_path, monkeypatch, score, alignment, accept):
    monkeypatch.setattr(surgery, "inspect_asset", inspect)
    source = tmp_path / "source.glb"
    source.write_bytes(b"original")
    record = AssetRecord(asset_id="unit", mesh_path=str(source))
    coder = Responses("bpy.data.objects.remove(bpy.data.objects.get('ground51'),do_unlink=True)")
    critic = Responses(
        {
            "subject": "tool",
            "front_view": 3,
            "orientation": "sideways",
            "clutter": "plane",
            "materials": "intact",
            "recommendation": "remove the floor",
        },
        rubric(6),
        rubric(score),
    )

    def fidelity(prompt, paths):
        assert prompt == "tool" and len(paths) == 6
        return 0.5 if Path(paths[0]).parent.name == "before" else alignment

    result = surgery.AgentL2Surgery(
        coder, critic, Sandbox(), fidelity=fidelity if alignment else None
    ).repair(record, tmp_path)
    assert result.extra["l2_surgery"]["accepted"] == accept
    assert source.read_bytes() == b"original" and record.extra == {}
    assert all(
        v in coder.calls[0][0] for v in ("ground51", "floating_parts", "sideways", "front_view")
    )
    if accept:
        assert result.repair.tier_applied == SalvageTier.L2_SALVAGED
        assert Path(result.mesh_path).read_bytes() == b"new"
    else:
        assert result.mesh_path == str(source) and result.repair is None


def test_new_defect_or_texture_loss_cannot_trade_for_score():
    old = AuditReport(face_count=120, defects=["a", "b"], has_textures=True)
    assert not surgery.improved(
        old, AuditReport(face_count=75, defects=["c"], has_textures=True), 1, 9
    )
    assert not surgery.improved(old, AuditReport(face_count=75), 1, 9)
    assert not surgery.improved(old, old, 2, 10)


def test_bootstrap_gate_records_both_stages(monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap, "inspect_asset", inspect)
    monkeypatch.setattr(bootstrap, "project_pbr", lambda raw, ref, output, **kwargs: output)
    monkeypatch.setattr(
        bootstrap,
        "run_blender_job",
        lambda *a, **kw: {
            "repair": {
                "repaired_mesh_path": str(tmp_path / "clean.glb"),
                "textures_preserved": True,
            }
        },
    )
    raw = AssetRecord(
        asset_id="sample",
        mesh_path="raw.glb",
        source=AssetSource.GAP_SYNTH,
        extra={"reference": "reference.png"},
    )
    features = np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 6 + [[0.8, 0.6]] * 6)
    result = bootstrap.BootstrapFunnel(lambda paths: features).purify(raw, tmp_path)
    assert result.extra["stages"]["before"]["alignment"] == 0
    assert result.extra["stages"]["after"]["alignment"] == pytest.approx(0.8)
    assert result.score.accepted and raw.score is None
    rejected = result.model_copy(update={"score": QualityScore(accepted=False)})
    assert bootstrap.training_assets([rejected, raw, result]) == [result]
    assert bootstrap.rejection_reasons(result, np.nan, 0.4) == ["visual_alignment"]
    assert "invalid_surface" in bootstrap.rejection_reasons(raw, 0.9, 0.4)
    result.audit.component_count = 2
    assert "disconnected_surface" in bootstrap.rejection_reasons(result, 0.9, 0.4)
    assert bootstrap.training_assets([result]) == []


def test_prompt_fidelity_gate_cannot_be_bypassed_by_stale_acceptance(tmp_path):
    asset = inspect(tmp_path / "mesh.glb", tmp_path / "after", {}, "g1")
    asset.source = AssetSource.GAP_SYNTH
    asset.score = QualityScore(accepted=True)
    asset.extra = {
        "min_alignment": 0.55,
        "min_prompt_fidelity": 0.01,
        "stages": {
            "before": {"accepted": False},
            "after": {"accepted": True, "alignment": 0.9},
        },
    }
    after = asset.extra["stages"]["after"]
    assert bootstrap.training_assets([asset]) == []
    for score in (0.0, float("nan"), 0.009):
        after["prompt_alignment"] = score
        assert bootstrap.training_assets([asset]) == []
    after["prompt_alignment"] = 0.8
    assert bootstrap.training_assets([asset]) == [asset]


def test_supplied_reference_and_pbr(tmp_path):
    import trimesh

    ref = tmp_path / "ref.png"
    im = Image.new("RGBA", (12, 12))
    im.paste((255, 30, 20, 255), (2, 2, 10, 10))
    im.save(ref)
    assert bootstrap.Hunyuan3DGenerator()._reference("prompt", ref, 3).getbbox() == (2, 2, 10, 10)
    raw = tmp_path / "raw.glb"
    trimesh.creation.box().export(str(raw))
    out = bootstrap.project_pbr(raw, ref, tmp_path / "pbr.glb")
    loaded = trimesh.load(str(out), force="mesh")
    assert loaded.visual.uv.shape[1] == 2
    assert loaded.visual.material.baseColorTexture is not None


def test_rigidbody_contact_graph_and_overlap():
    from itertools import product

    box = np.array(list(product((0.0, 1.0), repeat=3)))
    stack = verify_contacts([box, box + [0, 0, 1], box + [0, 0, 2]])
    assert not any(x["floating"] or x["penetrating"] for x in stack)
    assert stack[1]["contacts"] == [0, 2]
    above = verify_contacts([box + 3, box + [3, 3, 4]])
    assert all(x["floating"] for x in above)
    clash = verify_contacts([box, box + [0.8, 0, 0]])
    assert all(x["penetrating"] and x["penetration_m"] == pytest.approx(0.2) for x in clash)


def test_invalid_layout_stops_before_launch(tmp_path):
    with pytest.raises(ValueError):
        settle([], tmp_path)
    with pytest.raises(ValueError):
        settle([tmp_path / "input"], tmp_path, centers=[(1.0, np.nan, 2.0)])


def test_fid_singular_and_multidimensional():
    x = np.array([[1, 2, 0], [2, 3, 0.0], [3, 1, 0.0]])
    assert dinov2_fid(x, x) == pytest.approx(0, abs=1e-10)
    assert dinov2_fid(x, x + [1, 2, 3]) == pytest.approx(14.0)
    a = np.arange(5.0)[:, None]
    b = np.arange(8.0)[:, None] * 2
    expected = (a.mean() - b.mean()) ** 2 + (a.std(ddof=1) - b.std(ddof=1)) ** 2
    assert dinov2_fid(a, b) == pytest.approx(expected)


def test_cmmd_unbiased_unequal_samples():
    a = np.array([[0.0], [1.0]])
    b = np.array([[1.0], [2.0], [4.0]])

    def k(x, y):
        return np.exp(-((x - y) ** 2) / 2)

    expected = (
        k(0, 1)
        + sum([k(1, 2), k(1, 4), k(2, 4)]) / 3
        - 2 * np.mean([k(x, y) for x in [0, 1] for y in [1, 2, 4]])
    )
    assert cmmd(a, b, sigma=1, scale=1) == pytest.approx(expected)
    assert cmmd(a, a) < 0


@pytest.mark.parametrize("source", [[[np.nan], [3]], [[1]], [[1, 2], [3, 4]]])
def test_reject_bad_features(source):
    for f in (dinov2_fid, cmmd):
        with pytest.raises(ValueError):
            f(source, [[1], [2]])


def test_reality_gap_no_ordering_assumption():
    def features(paths):
        return np.array([[float(p.name)] for p in paths])

    tiers = [[Path(str(n))] * 2 for n in [1, 3, 2]]
    real = [Path("0")] * 2
    report = evaluate_tiers(tiers, real, dino=features, siglip=features)
    assert not any(report["strictly_decreasing"].values())
    assert [d["dinov2_fid"] for d in report["tiers"]] == [1.0, 9.0, 4.0]
    with pytest.raises(ValueError, match="held out"):
        evaluate_tiers(tiers, tiers[0], dino=features, siglip=features)


def test_camera_preserves_alpha_and_seed(tmp_path):
    im = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    im.paste((128, 80, 30, 255), (10, 10, 50, 50))
    a = np.asarray(camera_isp(im, 21, subject=im))
    np.testing.assert_array_equal(a, np.asarray(camera_isp(im, 21, subject=im)))
    assert a[0, 0, 3] == 0 and a[30, 30, 3] == 255
    assert not np.array_equal(a, np.asarray(camera_isp(im, 22, subject=im)))
    with pytest.raises(ValueError, match="HDRI"):
        render_tiers([tmp_path], [], tmp_path)
