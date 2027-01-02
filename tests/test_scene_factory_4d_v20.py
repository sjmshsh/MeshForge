"""CPU contract tests and an opt-in Blender integration check for the scene factory."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from meshforge.dynamic4d import scene_factory as sf
from meshforge.streaming import HealthTrip, NodeHealth, NodeHealthGuard


def _actor(scene, name):
    return next(a for a in scene.actors if a.name == name)


@pytest.mark.parametrize("kind", sf.ARCHETYPES)
def test_blueprint_roundtrip_and_seed(kind):
    a = sf.build_scene(kind, seed=3)
    data = json.loads(json.dumps(a.to_dict(), allow_nan=False))
    assert data == sf.build_scene(kind, seed=3).to_dict()
    assert data == sf.Scene4DSpec.from_dict(data).to_dict()
    assert data["actors"] != sf.build_scene(kind, seed=2).to_dict()["actors"]
    assert a.domain == ("driving" if kind.startswith("ad_") else "embodied")
    assert not a.simulated
    assert a.frames == 16
    assert len(a.cameras) == len({c.name for c in a.cameras}) == 3
    assert all(a.mass_kg > 0 and a.hull in ("BOX", "SPHERE", "CYLINDER") for a in a.actors)
    assert any(obj.motion == "active" for obj in a.actors)
    assert data["time_s"] == [i / 5 for i in range(16)]
    assert all(len(c.world_from_camera) == 16 for c in a.cameras)
    sf.verify_scene(a)


@pytest.mark.parametrize(
    "options",
    [
        {"frames": 1},
        {"seed": -1},
        {"fps": 0},
        {"fps": 17},
        {"rig": "vehicle_3cam"},
        {"rig": "unknown"},
        {"resolution": (0, 64)},
    ],
)
def test_input_validation(options):
    with pytest.raises(ValueError):
        sf.build_scene(sf.ARCHETYPES[0], **options)


def test_relighting_keeps_physics_and_calibration():
    a = sf.build_scene(sf.ARCHETYPES[2])
    assert a.rig == "chase"
    assert np.all(np.diff([l.sun_elevation_deg for l in a.lighting]) < 0)
    assert np.all(np.diff([l.exposure_ev for l in a.lighting]) < 0)
    assert np.all(np.diff([l.haze_per_m for l in a.lighting]) > 0)
    light = sf.Lighting4D(45, 0, 0.001)
    reset = replace(a, lighting=sf.lighting_trajectory(16, light, light))
    assert reset.lighting == (light,) * 16
    assert reset.actors is a.actors and reset.cameras is a.cameras
    with pytest.raises(ValueError):
        sf.lighting_trajectory(16, sf.Lighting4D(0, 0, -1))


@pytest.mark.parametrize(
    "seed,kind", [(0, "revolute"), (1, "prismatic"), (2, "revolute"), (3, "revolute")]
)
def test_joints_return_to_bind_pose(seed, kind):
    scene = sf.build_scene(sf.ARCHETYPES[1], seed)
    joint = scene.joints[0]
    assert joint["joint_type"] == kind
    values = np.asarray(joint["values"])
    assert values[0] == values[-1] == 0
    assert 0 < values.max() <= joint["limit_max"]
    panel = _actor(scene, joint["child_part_id"]).world_from_local
    np.testing.assert_allclose(panel[0], panel[-1])
    assert not np.allclose(panel[0], panel[7])
    assert _actor(scene, "prop_1").motion == "active"


def test_driving_interactions_and_rigid_rig():
    crossing, merge, opening = [sf.build_scene(k) for k in sf.ARCHETYPES[3:]]
    assert [c.name for c in crossing.cameras] == ["front_wide", "cross_left", "cross_right"]
    ped = _actor(crossing, "pedestrian").world_from_local
    assert ped[0, 1, 3] < _actor(crossing, "van").world_from_local[0, 1, 3] < 0 < ped[-1, 1, 3]
    ego = _actor(crossing, "ego").world_from_local
    assert np.all(np.diff(ego[:, 0, 3], n=2) < 0)
    for c in crossing.cameras:
        extrinsics = np.linalg.inv(ego) @ c.world_from_camera
        assert np.allclose(extrinsics, extrinsics[0])
    car = _actor(merge, "merging_car").world_from_local
    assert car[0, 1, 3] < -3 and car[-1, 1, 3] == 0
    assert np.max(car[:, 1, 0]) > 0
    door = _actor(opening, "door").world_from_local
    np.testing.assert_allclose(
        door[:, :3, :3] @ [0.63, -0.07, 0] + door[:, :3, 3],
        np.tile([17.92, -1.76, 0.87], (16, 1)),
        atol=1e-9,
    )
    assert np.rad2deg(np.arccos(door[-1, 0, 0])) == pytest.approx(70)
    tire = _actor(opening, "tire")
    poses = tire.world_from_local
    roll = np.unwrap(np.arctan2(poses[:, 2, 0], poses[:, 1, 0]))
    np.testing.assert_allclose(poses[:, 1, 3] - poses[0, 1, 3], -roll * tire.size_m[0] / 2)


def test_contact_clock_and_penetration():
    s = sf.build_scene(sf.ARCHETYPES[0])
    surface = s.actors[0]
    sphere = _actor(s, "striker")
    poses = sphere.world_from_local.copy()
    poses[3:5, 2, 3] = 0.96
    sphere = replace(sphere, world_from_local=poses)
    events = sf._timeline([surface, sphere], 480)
    assert [(e.tick, e.state) for e in events] == [(3, "begin"), (5, "end")]
    assert events[0].timestamp_s == 3 / 480
    poses[0, 2, 3] = 0.95
    with pytest.raises(ValueError, match="Initial penetration"):
        sf._timeline([surface, sphere], 480)


def test_invalid_motion_or_calibration_fails_closed():
    scene = sf.build_scene(sf.ARCHETYPES[0])
    actor = scene.actors[-1]
    for bad in (float("nan"), 200):
        poses = actor.world_from_local.copy()
        poses[1, 1, 3] = bad
        with pytest.raises(ValueError):
            sf.verify_scene(
                replace(scene, actors=(*scene.actors[:-1], replace(actor, world_from_local=poses)))
            )
    camera = scene.cameras[0]
    for c in [replace(camera, K=np.eye(3)), replace(camera, name="../invalid")]:
        with pytest.raises(ValueError):
            sf.verify_scene(replace(scene, cameras=(c, *scene.cameras[1:])))


def test_dense_flow_uses_metric_depth_and_camera_motion():
    scene = sf.build_scene(sf.ARCHETYPES[3], resolution=(32, 16))
    cam = scene.cameras[0]
    z = np.zeros((16, 32), np.float32)
    ids = np.zeros_like(z, dtype=np.uint32)
    z[4, 3:5] = [8.0, 13.0]
    ped = _actor(scene, "pedestrian")
    ids[4, 4] = ped.instance_id
    flow, error = sf.dense_flow(scene, cam, 0, z, ids)
    assert error < 1e-6 and flow["valid"].sum() == 2
    assert np.all(flow["world_m"][4, 3] == 0)
    assert flow["camera_m"][4, 3, 2] < 0
    np.testing.assert_allclose(
        flow["world_m"][4, 4], np.diff(ped.world_from_local[:2, :3, 3], axis=0)[0]
    )
    with pytest.raises(ValueError):
        sf.dense_flow(scene, cam, scene.frames - 1, z, ids)
    with pytest.raises(ValueError):
        sf.dense_flow(scene, cam, 0, z, ids.astype(float))


def test_occupancy_tracks_rolling_hazard_in_world_coordinates():
    s = sf.build_scene(sf.ARCHETYPES[5], frames=5)
    occ = sf.occupancy_4d(s)
    g = occ["instance_id"]
    tire = _actor(s, "tire")
    pos = tire.world_from_local[:, :3, 3]
    points = np.floor((pos - occ["origin_m"]) / occ["voxel_size_m"]).astype(int)
    assert g.dtype == np.uint16 and g.shape[0] == 5
    for t, (x, y, z) in enumerate(points):
        assert g[t, z, y, x] == tire.instance_id
    assert not np.array_equal(g[0], g[-1])


def test_blender_metadata_is_stripped_without_pixel_changes(tmp_path):
    path = tmp_path / "rgb.png"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Scene", "extra")
    pixels = np.random.default_rng(4).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, pnginfo=metadata)
    sf._strip_png(path)
    with Image.open(path) as image:
        assert image.info == {}
        np.testing.assert_array_equal(np.asarray(image), pixels)


def test_trip_before_launch_does_not_publish(tmp_path):
    guard = NodeHealthGuard(
        telemetry=lambda: NodeHealth(36, 64, 10, {"scratch": 250}), max_load1=32
    )
    with pytest.raises(HealthTrip):
        sf.export_scene(sf.build_scene(sf.ARCHETYPES[0]), tmp_path / "clip", guard=guard)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    not os.environ.get("MESHFORGE_BLENDER"), reason="set MESHFORGE_BLENDER for integration"
)
def test_blender_end_to_end(tmp_path):
    scene = sf.build_scene(sf.ARCHETYPES[0], frames=7, fps=2, resolution=(96, 64))
    root = tmp_path / "clip"
    metrics = sf.export_scene(
        scene, root, blender=os.environ["MESHFORGE_BLENDER"], gpu=None, samples=1
    )
    assert metrics["physics_pass"] and metrics["projection_p95_px"] <= 1
    assert metrics["flow_max_error_m"] < 1e-5
    assert len(list(root.glob("*/*/rgb.png"))) == 21
    data = sf.Scene4DSpec.from_dict(json.loads((root / "scene.json").read_text()))
    assert data.simulated and data.contacts
    assert _actor(data, "block_4").world_from_local[-1, 2, 3] < 1.15
    with (
        np.load(root / "point_tracks_3d.npz") as tracks,
        np.load(root / "scene_flow_3d.npz") as flow,
    ):
        assert tracks["visible"].shape[:2] == (7, 3) and tracks["visible"].any()
        np.testing.assert_allclose(np.diff(tracks["world_m"], axis=0), flow["world_m"])
    for p in root.glob("*/*/rgb.png"):
        assert np.load(p.parent / "instance_id.npy").dtype == np.uint32
        assert np.load(p.parent / "z_depth_m.npy").shape == (64, 96)
        assert Path(p.parent / "scene_flow_3d.npz").exists() == (p.parent.parent.name != "000006")
