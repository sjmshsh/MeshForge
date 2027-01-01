"""CPU acceptance and adversarial cases for articulated parametric programs."""

from __future__ import annotations

import json
import math
import subprocess
from collections import Counter
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest
import trimesh

from meshforge.parametric import (
    BLUEPRINTS,
    AgentBlueprintSynthesizer,
    MockCoder,
    ParametricBlueprint,
    StructuralDiversity,
    blender_bullet_settle,
    build_blender_script,
    export_assembly,
    export_counterfactuals,
    export_flattened,
    run_stress_matrix,
    validate_articulated_instance,
    verify_flattened,
)
from meshforge.parametric.articulated_family import (
    PART_CLASS_ID,
    counterfactual_render_spec,
    paired_part_transfer,
    part_confusion,
)


def build(key="floor_cabinet", seed=17):
    bp = BLUEPRINTS[key]
    return bp.build(bp.sample_params(seed), seed)


def test_distinct_programs():
    assert Counter(bp.family for bp in BLUEPRINTS.values()) == {
        "cabinet_door": 4,
        "drawer_unit": 4,
        "flip_lid_box": 4,
    }
    assert len({bp.program for bp in BLUEPRINTS.values()}) == 12


@pytest.mark.parametrize("key", BLUEPRINTS)
def test_template_contract_and_extreme_coverage(key):
    bp = BLUEPRINTS[key]
    boundary = list(bp.boundary_params())
    for a, b in combinations(bp.param_schema, 2):
        assert set(product(bp.param_schema[a], bp.param_schema[b])) <= {
            (p[a], p[b]) for p in boundary
        }
    for p in (
        bp.sample_params(23),
        *[{k: v[i] for k, v in bp.param_schema.items()} for i in (0, 1)],
    ):
        obj = bp.build_fn(p, 31)
        assert all(part.mesh.is_volume for part in obj.parts.values())
        assert all(part.mesh.is_watertight for part in obj.parts.values() if part.is_solid)
        assert len(obj.parts) == len({part.part_id for part in obj.parts.values()})
        assert len(obj.joints) >= 1
        result = validate_articulated_instance(obj)
        assert result.passed, result.errors
        assert result.sweep_samples == len(obj.joints) * 11
        assert result.dimension_residual_m <= 0.002
        assert len(result.support_margins_m) == 2 and min(result.support_margins_m) > 0
        assert result.face_ids_ok


def test_parameter_and_joint_validation():
    bp = BLUEPRINTS["floor_cabinet"]
    params = bp.sample_params(42)
    for change in (
        {"height_m": 99},
        {"width_m": float("nan")},
        {"hinge_right": 0.5},
        {"unused": 1},
    ):
        with pytest.raises(ValueError):
            bp.build({**params, **change})
    obj = build()
    with pytest.raises(ValueError, match="unknown"):
        obj.transforms({"nonexistent": 1})
    joint = obj.joints[0]
    with pytest.raises(ValueError, match="limits"):
        obj.transforms({joint.joint_id: joint.limit_max + 0.001})
    for change in (
        {"axis_dir": (0, 0, 0)},
        {"limit_max": 0},
        {"parent_part_id": "door"},
        {"default_state": math.inf},
        {"joint_type": "prismatic"},
    ):
        result = validate_articulated_instance(replace(obj, joints=(replace(joint, **change),)))
        assert not result.passed and "invalid joint" in result.errors[0]
    obj.parts["body"] = replace(obj.parts["body"], parent_id="door")
    assert "tree" in validate_articulated_instance(obj).errors[0]


def test_watertight_alone_does_not_certify_a_solid():
    obj = build()
    part = obj.parts["left"]
    part.mesh.vertices[0] = part.mesh.vertices[-1] + 0.02
    assert part.mesh.is_watertight
    assert "self-intersect" in validate_articulated_instance(obj).errors[0]
    obj = build()
    part = obj.parts["left"]
    part.mesh.update_faces(np.arange(len(part.mesh.faces) - 1))
    assert "watertight" in validate_articulated_instance(obj).errors[0]
    obj.parts["left"] = replace(part, is_solid=False)
    assert validate_articulated_instance(obj).passed


def test_dimension_threshold_and_open_support_failure():
    obj = build("dresser")

    def shifted(mm):
        return replace(obj, params={**obj.params, "width_m": obj.params["width_m"] + mm / 1000})

    assert validate_articulated_instance(shifted(2)).passed
    result = validate_articulated_instance(shifted(2.1))
    assert not result.passed and result.dimension_residual_m == pytest.approx(0.0021)
    joint = obj.joints[0]
    key = joint.child_part_id
    obj.parts[key] = replace(obj.parts[key], mass_kg=1e6)
    result = validate_articulated_instance(obj)
    assert not result.passed and result.support_margins_m[0] > 0 > result.support_margins_m[1]


def test_bullet_hook_checks_both_endpoints_and_can_veto():
    obj = build("bench")
    calls = []

    def settle(instance, state):
        assert instance is obj
        calls.append(state)
        return state == obj.state_at(0)

    result = validate_articulated_instance(obj, settle_hook=settle)
    assert calls == [obj.state_at(0), obj.state_at(1)]
    assert not result.passed and "settle" in result.errors[0]


def test_bullet_driver_sends_posed_hulls_and_fails_closed(monkeypatch):
    obj = build("bench")
    state = obj.state_at(1)

    def backend(command, **kwargs):
        compile(command[-1], "bullet.py", "exec")
        job = json.loads(kwargs["input"])
        assert set(job) == set(obj.parts)
        for key, mesh in obj.posed_meshes(state).items():
            assert np.allclose(job[key]["vertices"], mesh.vertices)
            assert job[key]["mass"] == obj.parts[key].mass_kg
        return subprocess.CompletedProcess(command, 0, stdout="SETTLE_OK\n")

    monkeypatch.setattr(subprocess, "run", backend)
    assert blender_bullet_settle(obj, state)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("blender", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    result = validate_articulated_instance(obj, settle_hook=blender_bullet_settle)
    assert not result.passed and "TimeoutExpired" in result.errors[0]


def fixture_program(family, program):
    schema = {key: (0.9, 1.1) for key in ("width_m", "depth_m", "height_m")}
    bp = ParametricBlueprint("fixture", family, schema, program)
    return bp.build(dict.fromkeys(schema, 1.0))


@pytest.mark.parametrize("fraction", [0.5, 0.35])
def test_thin_obstacle_in_middle_or_between_discrete_poses(fraction):
    def program(b):
        b.box("body", "body", None, (0, 0, 0), (1, 1, 0.04))
        b.box("door", "door", "body", (0.22, 0.82, 0.05), (0.75, 0.83, 1.0))
        b.joint("swing", "revolute", "body", "door", (0.22, 0.82, 0.05), (0, 0, -1), 1.4)
        theta = fraction * 1.4
        x = 0.22 + 0.49 * math.cos(theta) + 0.005 * math.sin(theta)
        y = 0.82 - 0.49 * math.sin(theta) + 0.005 * math.cos(theta)
        b.box("stop", "body", "body", (x - 0.002, y - 0.002, 0.5), (x + 0.002, y + 0.002, 0.504))

    obj = fixture_program("cabinet_door", program)
    result = validate_articulated_instance(obj)
    assert not result.passed and "collision" in result.errors[0] and "stop" in result.errors[0]
    del obj.parts["stop"]
    assert validate_articulated_instance(obj).passed


def test_two_drawers_intersect_at_different_stroke_fractions():
    def program(b):
        b.box("body", "body", None, (0, 0, 0), (1, 1, 0.04))
        b.box("a", "drawer", "body", (0.1, 0.45, 0.05), (0.11, 0.46, 1.0))
        b.box("b", "drawer", "body", (0.25, 0.1, 0.05), (0.26, 0.11, 1.0))
        b.joint("x", "prismatic", "body", "a", (0.1, 0.45, 0.05), (1, 0, 0), 0.5)
        b.joint("y", "prismatic", "body", "b", (0.25, 0.1, 0.05), (0, 1, 0), 0.5)

    result = validate_articulated_instance(fixture_program("drawer_unit", program))
    assert not result.passed and "neighbour collision" in result.errors[0]


def test_fixed_and_descendant_transforms():
    obj = build("nightstand")
    first, second = obj.joints
    mats = obj.transforms({first.joint_id: 0.15})
    assert np.allclose(mats[first.child_part_id][:3, 3], (0, -0.15, 0))
    assert np.array_equal(mats[first.child_part_id], mats[first.child_part_id + "_pull"])
    assert np.array_equal(mats["body"], mats[second.child_part_id])
    assert np.array_equal(mats["body"], np.eye(4))
    obj = build("glass_cabinet")
    mats = obj.transforms(obj.state_at(1))
    assert np.array_equal(mats["pane"], mats["door"])
    origin = [*obj.joints[0].axis_origin_m, 1]
    assert np.allclose(mats["door"] @ origin, origin)


@pytest.mark.parametrize("hinge_right", [0, 1])
def test_glass_door_pull_is_mounted_on_the_opposite_stile(hinge_right):
    bp = BLUEPRINTS["glass_cabinet"]
    obj = bp.build({**bp.sample_params(23), "hinge_right": hinge_right, "panel_m": 0.016})
    stile = obj.parts["door" if hinge_right else "stile"].mesh.bounds
    for i in (0, 1):
        post = obj.parts[f"door_post_{i}"].mesh.bounds
        assert post[1, 1] == pytest.approx(stile[0, 1])
        assert stile[0, 0] < post[0, 0] < post[1, 0] < stile[1, 0]


def test_assembly_tree_hulls_and_shader_replay(tmp_path):
    obj = build("glass_cabinet")
    manifest = json.loads(export_assembly(obj, tmp_path).read_text())
    scene = trimesh.load(tmp_path / "assembly.glb", force="scene", process=False)
    assert set(scene.geometry) == set(obj.parts) == set(manifest["parts"])
    assert manifest["joints"][0]["limit_max"] == obj.joints[0].limit_max
    for key, part in obj.parts.items():
        row = manifest["parts"][key]
        assert row["parent_id"] == part.parent_id
        assert scene.graph.transforms.parents[key] == (part.parent_id or scene.graph.base_frame)
        assert row["material_recipe"] == part.material_recipe
        hull = row["collision_hull"]
        assert np.array_equal(hull["vertices_m"], part.mesh.vertices)
        assert np.array_equal(hull["faces"], part.mesh.faces)
        assert np.allclose(
            scene.geometry[key].vertices @ np.array(manifest["source_to_gltf"]), part.mesh.vertices
        )
    script = (tmp_path / "cycles_pbr.py").read_text()
    assert script == build_blender_script(obj)
    compile(script, "cycles_pbr.py", "exec")
    assert all(
        channel in script for channel in ("BaseColor", "Roughness", "Metallic", "Height", "Normal")
    )
    assert '"EMIT"' in script and '"TANGENT"' in script and '"OPEN_EXR"' in script
    assert "ShaderNodeLightPath" not in script and "ShaderNodeCameraData" not in script


@pytest.mark.parametrize("template", ["wall_cabinet", "tool_chest", "hamper"])
def test_flat_counterfactuals_and_label_tamper(template, tmp_path):
    obj = build(template)
    paths = export_counterfactuals(obj, tmp_path)
    assert set(paths) == {"closed", "half_open", "full_open"}
    fixed = []
    for path in paths.values():
        meta = json.loads((path.parent / "state.json").read_text())
        mesh = trimesh.load(path, force="scene", process=False)
        assert len(mesh.geometry) == 1
        flat = next(iter(mesh.geometry.values()))
        ids = np.load(path.parent / "face_part_ids.npy", allow_pickle=False)
        world = trimesh.transform_points(flat.vertices, meta["inverse_normalization_transform"])
        poses = obj.posed_meshes(meta["state"])
        assert set(ids) == set(obj.parts) and len(ids) == len(flat.faces)
        for key, part in poses.items():
            triangles = world[flat.faces[ids == key]]
            assert np.allclose(triangles, part.triangles, atol=1e-6)
            assert flat.submesh([ids == key], append=True, repair=False).is_watertight
        fixed.append(
            (
                meta["camera"],
                meta["inverse_normalization_transform"],
                world[flat.faces[ids == "body"]].tolist(),
            )
        )
    assert fixed[0] == fixed[1] == fixed[2]
    joint = obj.joints[-1]
    custom = {joint.joint_id: joint.limit_max * 0.37}
    path = export_flattened(obj, tmp_path / "custom", custom)
    assert verify_flattened(obj, path.parent)
    labels = np.load(path.parent / "face_part_ids.npy", allow_pickle=False)
    labels[0] = labels[-1]
    np.save(path.parent / "face_part_ids.npy", labels, allow_pickle=False)
    with pytest.raises(ValueError, match="face-to-part"):
        verify_flattened(obj, path.parent)
    with pytest.raises(ValueError, match="state name"):
        export_counterfactuals(obj, tmp_path, {"../bad": {}})


def test_appearance_and_small_perturbations_are_not_diversity():
    bp = BLUEPRINTS["nightstand"]
    p = bp.sample_params(42)
    obj = bp.build(p, 1)
    seen = StructuralDiversity()
    assert validate_articulated_instance(obj, diversity=seen).passed
    other = bp.build(p, 2)
    assert other.parts["body"].material_recipe != obj.parts["body"].material_recipe
    assert bp.build(p, 1).parts["body"].material_recipe == obj.parts["body"].material_recipe
    for twin in [other, bp.build({**p, "height_m": p["height_m"] + 0.0001}, 3)]:
        result = validate_articulated_instance(twin, diversity=seen)
        assert not result.passed and "near duplicate" in result.errors[0]
    assert seen.tree_count == 1


@pytest.mark.parametrize("key", ["floor_cabinet", "dresser", "bench"])
def test_mock_agent_replays_frozen_program(key):
    native = BLUEPRINTS[key]
    bp = AgentBlueprintSynthesizer().synthesize("agent", native.family, native.param_schema)
    assert bp.source.startswith("def build") and not bp.repair_feedback
    assert validate_articulated_instance(bp.build(bp.sample_params(5150), 5150)).passed


def test_two_feedback_repairs_then_freeze():
    ref = BLUEPRINTS["floor_cabinet"]
    good = MockCoder()("Family cabinet_door")
    collision = good.replace("case(p+t+0.003,", "case(p,")
    wrong_size = good.replace('h = params["height_m"]', 'h = params["height_m"] - 0.01')
    model = MockCoder((collision, wrong_size, "```python\n" + good + "```"))
    bp = AgentBlueprintSynthesizer(model).synthesize("agent", ref.family, ref.param_schema)
    assert len(model.calls) == 3 and len(bp.repair_feedback) == 2
    assert "collision" in model.calls[1] and "door" in model.calls[1]
    assert "dimension residual" in model.calls[2]
    assert validate_articulated_instance(bp.build(bp.sample_params(51))).passed
    assert len(model.calls) == 3
    bad = MockCoder((collision,))
    with pytest.raises(ValueError, match="failed dev checks"):
        AgentBlueprintSynthesizer(bad).synthesize("agent", ref.family, ref.param_schema)
    assert len(bad.calls) == 3
    with pytest.raises(ValueError, match="at most two"):
        AgentBlueprintSynthesizer().synthesize("agent", ref.family, ref.param_schema, max_repairs=3)


@pytest.mark.parametrize(
    "attack",
    [
        "import os",
        "open('escape', 'w')",
        "__import__('os')",
        "box.__globals__",
        "x = params.__class__",
        "while True: pass",
        "x = 'huge' * 9999999",
        "x = 2 ** 999999",
        "x = 1e999",
        "x = [1] * 999999",
        "x = lambda: 1",
        "x = params.pop('height_m')",
        "handle('door', 0, 0, 0.1, **params)",
        "raise RuntimeError",
    ],
)
def test_no_execution_of_arbitrary_ast(attack, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bp = BLUEPRINTS["floor_cabinet"]
    model = MockCoder((MockCoder()("Family cabinet_door") + "    " + attack + "\n",))
    with pytest.raises(ValueError, match="failed dev checks"):
        AgentBlueprintSynthesizer(model).synthesize(
            "agent", bp.family, bp.param_schema, max_repairs=0
        )
    assert not list(tmp_path.iterdir())


def test_real_adapter_selection_without_network_or_weights(monkeypatch):
    from meshforge.synth import agent_pcg

    monkeypatch.setattr(agent_pcg, "HFChat", lambda model, **opts: (model, opts["device"]))
    local = AgentBlueprintSynthesizer.from_local("coder")
    assert local.model == ("coder", "cpu")
    remote = AgentBlueprintSynthesizer.from_api("coder", max_tokens=300)
    assert isinstance(remote.model, agent_pcg.OpenAIChat) and remote.model.max_tokens == 300


def test_benchmark_includes_duplicate_rejections_in_denominator():
    bp = BLUEPRINTS["floor_cabinet"]
    fixed = replace(bp, param_schema={k: (lo, lo) for k, (lo, _) in bp.param_schema.items()})
    metrics = run_stress_matrix(blueprints={"fixed": fixed}, variants=3, include_boundaries=False)
    assert metrics["holdout"]["attempted"] == 3
    assert metrics["holdout"]["passed"] == 1
    assert metrics["holdout"]["glb_round_trips"] == 9
    assert metrics["cost_model"]["programs_per_accepted"] == 1
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("name", ["sideboard", "pedestal", "toolbox", "hamper"])
def test_counterfactual_rig_includes_entire_motion_and_persistent_ids(name):
    obj = build(name)
    spec = json.loads(json.dumps(counterfactual_render_spec(obj), allow_nan=False))
    assert [p["id"] for p in spec["parts"]] == list(range(1, 1 + len(obj.parts)))
    assert [p["name"] for p in spec["parts"]] == list(obj.parts)
    assert {p["class_id"] for p in spec["parts"]} == {0, 1, 2}
    assert [p["fraction"] for p in spec["poses"]] == [0, 0.5, 1]
    for pose in spec["poses"]:
        state = obj.state_at(pose["fraction"])
        assert pose["state"] == state
        meshes = obj.posed_meshes(state)
        for part, motion in zip(spec["parts"], pose["transforms"], strict=True):
            posed = meshes[part["name"]]
            assert part["class_id"] == PART_CLASS_ID[part["label"]]
            assert np.array_equal(part["faces"], posed.faces)
            v = trimesh.transform_points(part["vertices"], np.array(motion))
            np.testing.assert_allclose(v, posed.vertices, atol=1e-9)
            for camera in spec["cameras"]:
                world = np.array(camera["camera_to_world"])
                assert np.linalg.det(world) == pytest.approx(1)
                view = trimesh.transform_points(v, np.linalg.inv(world))
                assert view[:, 2].max() < 0
                assert abs(view[:, :2]).max() <= 0.44 * camera["ortho_scale"] + 1e-9


@pytest.mark.parametrize("direction", [(0, 0, 1), (0, 0, 0), (1, math.nan, 0)])
def test_counterfactual_rig_rejects_degenerate_cameras(direction):
    with pytest.raises(ValueError, match="direction"):
        counterfactual_render_spec(build(), directions=(direction,))
    with pytest.raises(ValueError, match="margin"):
        counterfactual_render_spec(build(), margin=0.5)


def test_coder_prose_still_goes_through_sandbox():
    ref = BLUEPRINTS["dresser"]
    source = MockCoder()("Family drawer_unit").strip()
    wrapped = f"Here is the revision.\n```python\n{source}\n```\nFixed the overlap."
    named = wrapped.replace("case(p, 0, h)", "case(p, 0, h, roof=True)")
    model = MockCoder((named, wrapped))
    bp = AgentBlueprintSynthesizer(model).synthesize("agent", ref.family, ref.param_schema)
    assert bp.source == source
    assert "positional arguments only" in model.calls[1]
    for answer in (wrapped + wrapped, wrapped.replace("case(p, 0, h)", "import os")):
        with pytest.raises(ValueError, match="dev checks"):
            AgentBlueprintSynthesizer(MockCoder((answer,))).synthesize(
                "agent", ref.family, ref.param_schema, max_repairs=0
            )


def test_class_iou_and_paired_group_bootstrap():
    truth = np.array([0, 0, 1, 2], dtype=np.uint8)
    perfect = part_confusion(truth, truth)
    missed = part_confusion(truth, [0, 0, 1, 0])
    assert missed.tolist() == [[2, 0, 0], [0, 1, 0], [1, 0, 0]]
    base = np.tile(missed, (3, 4, 1, 1))
    changed = base.copy()
    changed[:, :2] = perfect
    arms = {"base": base, "same": base.copy(), "changed": changed}
    groups = ["a", "a", "b", "b"]
    report = paired_part_transfer(arms, groups, reference="base", seed=6, draws=256)
    assert report == paired_part_transfer(arms, groups, reference="base", seed=6, draws=256)
    assert report["groups"] == 2
    assert report["arms"]["same"]["paired_ci95"] == [0, 0]
    assert report["arms"]["base"]["mean"] == pytest.approx(5 / 9)
    assert report["arms"]["changed"]["mean"] == pytest.approx((0.8 + 1 + 0.5) / 3)
    assert report["arms"]["changed"]["paired_ci95"] == pytest.approx([0, 4 / 9])
    json.dumps(report, allow_nan=False)
    changed[1, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="unpaired"):
        paired_part_transfer(arms, groups, reference="base")


def test_bootstrap_keeps_sparse_physical_objects_paired():
    two = part_confusion([0, 1], [0, 1])
    three = part_confusion([0, 1, 2], [0, 1, 2])
    counts = np.stack([[two, three], [two, three]])
    scores = paired_part_transfer({"a": counts}, ["item1", "item2"], reference="a")
    assert scores["arms"]["a"]["ci95"] == [1, 1]
    with pytest.raises(ValueError, match="all part classes"):
        paired_part_transfer({"a": np.tile(two, (2, 2, 1, 1))}, ["a", "b"], reference="a")


@pytest.mark.parametrize("labels", [[0, -1], [0, 3], [0.0, 1.0], [], [[1, 2]], [1]])
def test_reject_malformed_point_labels(labels):
    with pytest.raises(ValueError):
        part_confusion([0, 1], labels)
