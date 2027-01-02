"""CPU contracts for metric hazards, collision, conditioning and the Cycles boundary."""

import hashlib
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull

from meshforge.ad_cornercase import (
    DOOR_ID,
    FAMILIES,
    HAZARD_CLASS,
    LOAD_ID,
    CornerCaseRenderer,
    build_hazard,
    in_frustum,
    inject_cornercase_into_sequence,
    layout_conditioning,
    occupancy_3d,
)
from meshforge.ad_cornercase import generator as g
from meshforge.sequence import (
    SequenceRecord,
    TrackState,
    fixture_gentle_curve,
    fixture_straight_overtake,
    project_box_corners_opencv,
)
from meshforge.sequence.vehicles import FINISHES


@pytest.fixture
def scene():
    return replace(fixture_gentle_curve()[0], tracks=())


WINDOW = (0, 100_000_000, 200_000_000)


@pytest.mark.parametrize("family", FAMILIES)
def test_convex_render_solids_equal_collision_hulls(family):
    item = build_hazard(family)
    assert item.bounds[0, 2] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.array(item.lwh_m) > 0)
    assert len(item.collision_hulls) == len(item.parts) > 1
    for part, v in zip(item.parts, item.collision_hulls):
        assert part.vertices is v and np.isfinite(v).all()
        assert len(part.materials) == len(part.faces)
        assert set(part.materials) <= FINISHES.keys() | g._FINISHES.keys()
        edges = [(i, j) for f in part.faces for i, j in zip(f, f[1:] + f[:1])]
        assert sorted(edges) == sorted((b, a) for a, b in edges)
        tris = np.array([(f[0], f[i], f[i + 1]) for f in part.faces for i in range(1, len(f) - 1)])
        a, b, c = v[tris].transpose(1, 0, 2)
        volume = (a * np.cross(b, c)).sum() / 6
        assert volume == pytest.approx(ConvexHull(v).volume, rel=1e-9)
    bigger = build_hazard(family, scale=1.13)
    np.testing.assert_allclose(bigger.lwh_m, np.array(item.lwh_m) * 1.13)


def _block(x, y, z=0.05, w=0.04):
    return np.array(list(product((x - w, x + w), (y - w, y + w), (z, z + 0.12))))


def test_tire_hole_flaps_and_cargo_are_physical():
    tire = build_hazard("fallen_tire")
    assert tire.lwh_m[2] == pytest.approx(0.22)
    assert build_hazard("fallen_tire", lean_deg=84).lwh_m[2] > 0.69
    assert not g._collides(tire, _block(0, 0))
    assert g._collides(tire, _block(0.29, 0))
    carton = build_hazard("cardboard_cargo_box", crush=0.54)
    assert carton.lwh_m[2] < build_hazard("cardboard_cargo_box", crush=0.0).lwh_m[2]
    assert sum(p.name == "flap" for p in carton.parts) == 4
    truck = build_hazard("flatbed_overhang_truck", overhang_m=2.1)
    tail = min(p.vertices[:, 0].min() for p in truck.parts if p.name == "tail_light")
    assert tail - truck.bounds[0, 0] == pytest.approx(2.1)
    assert g._collides(truck, _block(-5.0, 0, 1.28))
    assert not g._collides(truck, _block(-5.0, 0, 0.2))


def test_door_collision_between_ticks_only(scene):
    car = build_hazard("open_door_parked_car")
    obstacle = _block(0.25, 1.47, z=0.6, w=0.001)
    assert car.door_sweep_collides(obstacle)
    assert not car.at_angle(15).door_sweep_collides(obstacle)
    assert not car.door_sweep_collides(obstacle + [0, 0, 2])
    for angle in (0, 75):
        assert all(not g._overlap(v, obstacle) for v in car.at_angle(angle).collision_hulls)
    pose = np.eye(4)
    pose[:3, 3] = [20.25, 1.47, 0.6]
    # Sparse static state outside the selected time grid, with a bottom anchor.
    blocker = TrackState(
        "post", scene.end_ns, "pole", pose, (0.002, 0.002, 0.12), "bottom_center", False
    )
    blocked = replace(scene, tracks=(blocker,))
    with pytest.raises(ValueError, match="collision-free"):
        inject_cornercase_into_sequence(
            blocked, car, distance_m=20, window_timestamps_ns=(0, WINDOW[-1])
        )
    with pytest.raises(ValueError):
        car.at_angle(76)


def test_preserves_input_and_checks_tracks_ego_and_map(scene):
    seq, _ = fixture_straight_overtake()
    original = seq.to_jsonl()
    with pytest.raises(ValueError, match="collision-free"):
        inject_cornercase_into_sequence(
            seq, "fallen_tire", distance_m=15, window_timestamps_ns=WINDOW
        )
    assert seq.to_jsonl() == original
    for x in (9, 46, np.nan):
        with pytest.raises(ValueError):
            inject_cornercase_into_sequence(scene, "fallen_tire", distance_m=x)
    with pytest.raises(ValueError, match="collision-free"):
        inject_cornercase_into_sequence(scene, "fallen_tire", distance_m=10, ego_lwh_m=(24, 2, 2))
    pole = {"type": "3d_poles", "vertices": [[12, 0, 0], [12, 0, 2]]}
    with pytest.raises(ValueError, match="collision-free"):
        inject_cornercase_into_sequence(
            replace(scene, map_elements=(pole,)),
            "cardboard_cargo_box",
            distance_m=12,
            window_timestamps_ns=WINDOW,
        )
    a = inject_cornercase_into_sequence(seq, "cargo_tricycle_vru", seed=14)
    b = inject_cornercase_into_sequence(seq, "cargo_tricycle_vru", seed=14)
    assert 10 <= a.distance_m == b.distance_m <= 45
    assert a.sequence.tracks[: len(seq.tracks)] == seq.tracks
    assert SequenceRecord.from_jsonl(a.sequence.to_jsonl()) == a.sequence


def test_projected_hinge_sweep_occupancy_and_layout(scene):
    shot = inject_cornercase_into_sequence(
        scene,
        "open_door_parked_car",
        distance_m=18,
        window_timestamps_ns=WINDOW,
        require_all_cameras=True,
    )
    assert [f.hazard.door_angle_deg for f in shot.frames] == [0.0, 37.5, 75.0]
    assert shot.ground_residual_m < 1e-8
    assert shot.frames[-1].state.lwh_m[1] > shot.frames[0].state.lwh_m[1]
    for i, frame in enumerate(shot.frames):
        assert len(frame.cameras) == 3 and all(frame.in_frustum.values())
        for camera in frame.cameras:
            layout, row = layout_conditioning(shot, i, camera.sensor_id)
            assert layout.size == (camera.width, camera.height) and layout.mode == "RGB"
            assert layout.getbbox()
            assert row["parts"][0]["id"] == DOOR_ID
            assert row["hazard"]["bbox_xyxy_px"] is not None
            expected, _ = project_box_corners_opencv(frame.state, camera)
            np.testing.assert_allclose(expected, row["hazard"]["corners_px"])
        grid = occupancy_3d(shot, i)
        cells = grid["semantic"]
        assert cells.dtype == np.uint8 and cells.shape == (180, 80, 12)
        assert grid["classes"][HAZARD_CLASS] == "hazard"
        assert {1, 2, HAZARD_CLASS, 5} <= set(np.unique(cells))
        xyz = (np.argwhere(cells == HAZARD_CLASS) + 0.5) * grid["voxel_size_m"] + grid["origin_m"]
        assert np.mean(xyz[:, 0]) == pytest.approx(18 - i, abs=0.7)
    truck = inject_cornercase_into_sequence(
        scene, "flatbed_overhang_truck", distance_m=15, window_timestamps_ns=WINDOW
    )
    _, row = layout_conditioning(truck, 1, scene.cameras[0].sensor_id)
    assert row["parts"][0]["id"] == LOAD_ID


def test_frustum_flags_and_strict_visibility(scene):
    tire = build_hazard("fallen_tire")
    camera = scene.cameras[0]
    assert not in_frustum(tire, g._pose([-12, 0, 0]), camera)
    assert not in_frustum(tire, g._pose([12, 45, 0]), camera)
    assert in_frustum(tire, g._pose([12, 0, 0]), camera)
    opts = {"distance_m": 12, "window_timestamps_ns": WINDOW, "lateral_offset_m": 5.0}
    shot = inject_cornercase_into_sequence(scene, tire, **opts)
    assert not all(shot.frames[0].in_frustum.values())
    with pytest.raises(ValueError, match="frusta"):
        inject_cornercase_into_sequence(scene, tire, require_all_cameras=True, **opts)
    distorted = replace(
        camera, intrinsics={**camera.intrinsics, "distortion": (0.1, 0.0, 0.0, 0.0)}
    )
    with pytest.raises(ValueError, match="Rectified"):
        in_frustum(tire, np.eye(4), distorted)


def test_follow_ego_path_and_extrapolate_in_metric_frame(scene):
    shot = inject_cornercase_into_sequence(
        scene, "fallen_tire", distance_m=29, lateral_offset_m=0.55, follow_ego_path=True
    )
    ego = np.array(scene.cameras[-1].T_world_ego)
    prev = np.array(scene.cameras[-4].T_world_ego)
    heading = ego[:2, 3] - prev[:2, 3]
    heading /= np.linalg.norm(heading)
    np.testing.assert_allclose(shot.T_world_asset[:2, 0], heading)
    # The fixture travels 23 m of arc length and samples chords every metre.
    offset = shot.T_world_asset[:2, 3] - ego[:2, 3]
    assert heading @ offset == pytest.approx(6.0, abs=1e-4)
    assert shot.T_world_asset[:2, 1] @ offset == pytest.approx(0.55)


def test_banked_ground_and_partial_frustum(scene):
    lanes = tuple(
        {"type": "3d_lanes", "vertices": [[x, y, 0.04 * x - 0.025 * y] for x in range(0, 50, 2)]}
        for y in (-2.0, 2.0)
    )
    shot = inject_cornercase_into_sequence(
        replace(scene, map_elements=lanes),
        "cardboard_cargo_box",
        distance_m=18,
        window_timestamps_ns=WINDOW,
    )
    pose = shot.T_world_asset
    assert pose[2, 3] == pytest.approx(0.72, abs=0.002)
    np.testing.assert_allclose(pose[:3, 2], [-0.04, 0.025, 1.0], atol=0.002)
    # A thin frustum hits the cargo sides with every mesh vertex outside it.
    camera = scene.cameras[0]
    camera = replace(camera, intrinsics={"fx": 3e5, "fy": 3e5, "cx": 479.5, "cy": 269.5})
    truck = build_hazard("flatbed_overhang_truck")
    target = g._pose([18, 0, 0])
    xyz = g._transform(
        np.vstack(truck.collision_hulls), np.linalg.solve(camera.T_world_sensor, target)
    )
    uv = g._project(xyz, camera.intrinsics)
    assert not np.any(np.all((uv >= -0.5) & (uv < [959.5, 539.5]), axis=1))
    assert in_frustum(truck, target, camera)


def _fake_passes(job):
    # The independent pinhole calculation is compared with the Blender film
    # gate in production. Simulate worker files here, including empty sky.
    frames = []
    for f in job["frames"]:
        corners = {}
        for key, c in f["cameras"].items():
            folder = Path(job["output"]) / f"{f['index']:06d}" / key
            folder.mkdir(parents=True)
            points = g._transform(
                g.render.box_corners(f["lwh_m"]), np.linalg.solve(c["T_world_sensor"], f["pose"])
            )
            uv = points @ np.array(c["K"]).T
            corners[key] = (uv[:, :2] / uv[:, 2:] - 0.5).tolist()
            ids = np.zeros((c["height"], c["width"]), np.uint32)
            ids[300:311, 400:421] = 1
            np.save(folder / "instance_id.npy", ids)
            np.save(folder / "part_id.npy", ids.astype(np.uint8))
            np.save(folder / "z_depth_m.npy", ids.astype(np.float32) * 12)
            Image.new("RGB", ids.shape[::-1]).save(folder / "rgb.png")
            for mask in ("visible", "amodal"):
                Image.fromarray(ids.astype(np.uint8) * 255).save(folder / f"hazard_{mask}_mask.png")
        frames.append({"corners": corners, "ground_residual_m": 0.001})
    return {"frames": frames}


def test_export_atomicity_rights_and_projection_gate(tmp_path, monkeypatch, scene):
    light = tmp_path / "sky.hdr"
    light.write_bytes(b"fixture")
    manifest = tmp_path / "light.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "asset_id": "sky",
                "hdri_path": light.name,
                "source_url": "https://example.org/sky",
                "dataset_source": "fixture",
                "sha256": hashlib.sha256(light.read_bytes()).hexdigest(),
                "license": "CC0-1.0",
            }
        )
    )
    out = tmp_path / "out"
    sample = inject_cornercase_into_sequence(
        scene,
        "fallen_tire",
        distance_m=15,
        window_timestamps_ns=(0,),
        camera_ids=(scene.cameras[0].sensor_id,),
    )
    with CornerCaseRenderer(out, light_manifest=manifest, light_id="sky", backend="CPU") as engine:
        denied = replace(
            sample, sequence=replace(scene, rights=replace(scene.rights, export_allowed=False))
        )
        with pytest.raises(ValueError, match="denied"):
            engine.render(denied)

        def drift(job):
            result = _fake_passes(job)
            for point in next(iter(result["frames"][0]["corners"].values())):
                point[0] += 2.0
            return result

        monkeypatch.setattr(engine.worker, "run", drift)
        with pytest.raises(ValueError, match="Projection"):
            engine.render(sample)
        assert not list(out.iterdir())

        def wrong_part(job):
            result = _fake_passes(job)
            path = next(Path(job["output"]).glob("*/*/part_id.npy"))
            np.save(path, np.load(path) * DOOR_ID)
            return result

        monkeypatch.setattr(engine.worker, "run", wrong_part)
        with pytest.raises(ValueError, match="inconsistent"):
            engine.render(sample)
        assert not list(out.iterdir())
        monkeypatch.setattr(engine.worker, "run", _fake_passes)
        dest = engine.render(sample)
        view = dest / "000000" / scene.cameras[0].sensor_id
        assert json.loads((view / "bbox_3d.json").read_text())["projection_p95_px"] < 1e-6
        assert (view / "hdmap_layout_cond.png").is_file()
        with np.load(view.parent / "occupancy_3d.npz", allow_pickle=False) as grid:
            assert (grid["semantic"] == HAZARD_CLASS).any()
        with pytest.raises(FileExistsError):
            engine.render(sample)
