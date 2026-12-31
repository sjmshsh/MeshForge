"""CPU checks for the metric solids, process protocol and pixel-level audit."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meshforge.sequence import render_4d as render
from meshforge.sequence import visibility_qc as qc
from meshforge.sequence.vehicles import (
    FINISHES,
    bind_glb,
    build_road_proxy,
    build_vehicle_pair,
    metric_binding,
)


@pytest.mark.parametrize("delta", [0.4, 0.8])
def test_metric_superset(delta):
    a, b = build_vehicle_pair((4.83, 1.95, 1.42), delta)
    for car in (a, b):
        length, width, height = car.lwh_m
        np.testing.assert_allclose(
            car.bounds, [[-length / 2, -width / 2, 0], [length / 2, width / 2, height]]
        )
        tires = [p for p in car.parts if p.name == "tire"]
        assert len(tires) == 4
        for tire, contact in zip(tires, car.contacts_m):
            tread = tire.vertices[np.isclose(tire.vertices[:, 2], 0)]
            np.testing.assert_allclose(tread.mean(axis=0), contact, atol=1e-8)
        for part in car.parts:
            assert len(part.faces) == len(part.materials)
            assert set(part.materials) <= FINISHES.keys()
            # Each oriented edge has an opposite on the same closed part.
            edges = [(p, q) for face in part.faces for p, q in zip(face, face[1:] + face[:1])]
            assert sorted(edges) == sorted((q, p) for p, q in edges)
    assert b.lwh_m[2] - a.lwh_m[2] == pytest.approx(delta)
    assert all(x is y for x, y in zip(a.parts[:-1], b.parts[:-1]))
    ca, cb = (v.parts[-1].vertices.reshape(-1, 16, 3) for v in (a, b))
    np.testing.assert_array_equal(ca[:, :, :2], cb[:, :, :2])
    # Every face band is linearly interpolated. Test nested half-extents at
    # the union of all section knots, hence also between consecutive knots.
    z = np.unique(np.vstack((ca, cb))[:, :, 2])
    for axis in (0, 1):

        def extent(cabin, axis=axis):
            return np.interp(z, cabin[:, 0, 2], np.ptp(cabin[:, :, axis], axis=1))

        assert np.all(extent(ca) <= extent(cb) + 1e-10)
    assert np.all(np.diff(ca[:, 0, 2]) > 0)
    assert ca[0, 0, 2] == cb[0, 0, 2]


@pytest.mark.parametrize("delta", [0, -0.4, 0.5, np.nan])
def test_invalid_roof_intervention(delta):
    with pytest.raises(ValueError):
        build_vehicle_pair(height_delta_m=delta)


def test_external_alignment_keeps_scale_and_tire_plane():
    v = np.array([[5, 2, 4], [7, 6, 5], [6, 6, 4]], float)
    transform = metric_binding(v, [4.8, 1.9, 1.48], "+Y")
    mapped = v @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(np.ptp(mapped, axis=0), [4.8, 1.9, 1.48])
    np.testing.assert_allclose(mapped.min(axis=0), [-2.4, -0.95, 0], atol=1e-10)
    assert mapped[-1, 0] > 0
    with pytest.raises(ValueError):
        metric_binding(np.ones((6, 3)), [4, 2, 2])
    with pytest.raises(ValueError):
        bind_glb("car.glb", [4, 2, 2], license="unknown")


@pytest.mark.parametrize("kind", ["road", "curb", "lane_line", "pole"])
def test_curved_sloped_road_proxies(kind):
    line = [[0, 0, 0], [5, 0, 0.5], [10, 1, 1]]
    if kind == "pole":
        line = [[4, 1, 0], [4, 1, 3]]
    part = build_road_proxy(line, kind, width_m=0.22, height_m=0.12)
    assert set(part.materials) == {kind}
    assert np.isfinite(part.vertices).all()
    if kind == "pole":
        np.testing.assert_allclose(np.ptp(part.vertices, axis=0), [0.22, 0.22, 3])
    else:
        assert np.ptp(part.vertices[:4, 1]) == pytest.approx(0.22)
        assert part.vertices[:, 2].min() == pytest.approx(-0.12 if kind == "road" else 0)
    with pytest.raises(ValueError):
        build_road_proxy([[0, 0, 0], [0, 0, 0]], kind)


K = [[720.0, 0.0, 462.0], [0.0, 755.0, 294.0], [0.0, 0.0, 1.0]]
MOUNT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]], float)


def _sequence(count=1):
    cameras, tracks = [], []
    for i in range(count):
        ts = 100_000_000 * i
        ego = np.eye(4)
        ego[0, 3] = 0.4 * i
        cameras.append(
            {
                "timestamp_ns": ts,
                "sensor_id": "front",
                "K": K,
                "width": 960,
                "height": 540,
                "T_world_ego": ego,
                "T_ego_sensor": MOUNT,
                "T_world_sensor": ego @ MOUNT,
            }
        )
        for key, x, label in (("car", 12, 3), ("target", 25, 0xFFFFFFFF)):
            pose = ego.copy()
            pose[:3, 3] += [x, 0, 0.75]
            tracks.append(
                {
                    "track_id": key,
                    "timestamp_ns": ts,
                    "instance_id": label,
                    "origin_convention": "box_center",
                    "lwh_m": [4.0, 2.0, 1.5],
                    "T_world_object": pose,
                }
            )
    return {"sequence_id": "clip", "cameras": cameras, "tracks": tracks}, {
        "pair_id": "pair",
        "target_track_id": "target",
        "occluder_track_id": "car",
        "height_delta_m": 0.8,
    }


def test_record_adapter_and_exact_intrinsics():
    @dataclass
    class Record:
        sequence_id: str
        cameras: list
        tracks: list

    seq, pair = _sequence(2)
    expected = render.prepare_pair(seq, pair)
    assert render.prepare_pair(Record(**seq), pair) == expected
    assert expected["actors"]["target"]["instance_id"] == 0xFFFFFFFF
    assert expected["actors"]["target"]["pass_index"] <= 32767
    frame = expected["frames"][1]
    assert frame["poses"]["car"][2][3] == pytest.approx(0)
    assert frame["timestamp_ns"] == 100_000_000
    values = render.pinhole(K, 960, 540)
    assert values == pytest.approx(
        {"lens_mm": 27, "aspect": 720 / 755, "shift_x": -18 / 960, "shift_y": -24 / 540}
    )
    np.testing.assert_allclose((MOUNT @ render.CV_TO_BLENDER)[:3, 2], [-1, 0, 0])
    # Integer-center intrinsics in flat SensorSample records.
    seq["world_frame"] = "local_flu"
    for cam in seq["cameras"]:
        del cam["K"]
        cam["intrinsics"] = {"fx": 720.0, "fy": 755.0, "cx": 461.5, "cy": 293.5}
    seq["map_elements"] = [
        {"type": "3d_road_boundaries", "vertices": [[0, y, 0], [40, y, 0]]} for y in (-5, 5)
    ]
    job = render.prepare_pair(seq, pair)
    assert job["frames"] == expected["frames"]
    assert job["roads"][-1]["kind"] == "road"
    assert job["roads"][-1]["width_m"] == pytest.approx(10)


@pytest.mark.parametrize("fault", ["axis", "skew", "timestamp", "paths", "labels", "scale"])
def test_input_rejections(fault):
    seq, pair = _sequence(2)
    c = seq["cameras"][0]
    if fault == "axis":
        c["T_world_sensor"][:, 0] *= -1
    elif fault == "skew":
        c["K"] = [[700, 12, 480], [0, 711, 270], [0, 0, 1]]
    elif fault == "timestamp":
        seq["tracks"][1]["timestamp_ns"] += 100_000_000
    elif fault == "paths":
        pair["pair_id"] = "../unsafe"
    elif fault == "labels":
        seq["tracks"][1]["instance_id"] = 3
        seq["tracks"][3]["instance_id"] = 3
    else:
        seq["tracks"][0]["T_world_object"][0, 0] = 2
    with pytest.raises(ValueError):
        render.prepare_pair(seq, pair)


def test_binding_cannot_move_the_footprint_or_anchor():
    seq, pair = _sequence()
    pair["base_binding"] = {"dimensions_m": [4, 2, 1.5], "anchor_convention": "bottom_center"}
    pair["variant_binding"] = {**pair["base_binding"], "dimensions_m": [4, 2, 2.3]}
    render.prepare_pair(seq, pair)
    for key, value in (("dimensions_m", [5, 2, 2.3]), ("anchor_convention", "box_center")):
        intervention = {**pair, "variant_binding": {**pair["variant_binding"], key: value}}
        with pytest.raises(ValueError, match="Asset binding"):
            render.prepare_pair(seq, intervention)


def test_independent_projection_and_injected_controls():
    seq, pair = _sequence()
    frame = render.prepare_pair(seq, pair)["frames"][0]
    sensor = frame["cameras"]["front"]
    pose = frame["poses"]["target"]
    dims = [4.0, 2.0, 1.5]
    points = qc.project_corners_opencv(K, MOUNT, pose, dims)
    assert points[0] == pytest.approx([462 + 720 / 23, 294 + 755 * 1.6 / 23])
    assert np.percentile(
        qc.projection_errors(sensor, pose, dims, points + [0, 1]), 95
    ) == pytest.approx(1.0)
    assert all(qc.verify_negative_controls(sensor, pose, dims, points, 0, 100_000_000).values())
    with pytest.raises(ValueError):
        qc.verify_negative_controls(sensor, pose, dims, points + 2, 0, 100_000_000)


def test_visibility_area_and_truncation_are_independent():
    m = np.zeros((540, 960), np.uint8)
    m[:16, :16] = 255
    visible = m.copy()
    visible[:8] = 0
    assert not qc.frame_visibility(visible, m)["valid"]
    frame = qc.frame_visibility(visible, m, outside_pixels=64)
    assert frame["valid"] and frame["truncated"]
    assert frame["visibility_ratio"] == 0.5
    assert frame["truncation_fraction"] == pytest.approx(0.2)
    assert not qc.frame_visibility(m, m, outside_pixels=65)["valid"]
    m[1, 1] = 0
    assert not qc.frame_visibility(m, m, outside_pixels=0)["valid"]
    with pytest.raises(ValueError):
        qc.frame_visibility(np.ones_like(m), m)


def test_confirmed_run_onset_and_sensitivity():
    a = [0.0, 0.19, 0.0, 0.31, 0.35, 0.5, 0.75, 0.76, 0.85, 0.91]
    b = [0.0, 0.0, 0.0, 0.0, 0.22, 0.31, 0.46, 0.71, 0.75, 0.87]
    times = [i * 100_000_000 for i in range(10)]
    primary = qc.causal_delay(times, a, b)
    assert primary["A"] == {"index": 5, "t_vis": 500_000_000, "status": "emerged"}
    assert primary["B"]["index"] == 7
    assert primary["delta_t_vis"] == 200_000_000
    assert [qc.causal_delay(times, a, b, threshold=t)["A"]["index"] for t in qc.THRESHOLDS] == [
        3,
        5,
        6,
    ]
    valid = [True] * len(times)
    valid[4] = False
    assert qc.causal_delay(times, a, b, valid)["delta_t_vis"] is None


@pytest.mark.parametrize(
    ("v", "status"),
    [
        ([1.0] * 7, "already_visible"),
        ([0.0] * 8, "always_occluded"),
        ([0.0, 0.0, 0.0, 0.8, 0.9], "missing_valid"),
        ([], "missing_valid"),
    ],
)
def test_censoring_never_imputes_last_sample(v, status):
    outcome = qc.emergence_time(range(len(v)), v)
    assert outcome == {"status": status, "index": None, "t_vis": None}


def _view(ids):
    ids = np.array(ids, np.uint32)
    return {
        "ids": ids,
        "depth": np.where(ids == 9, 20, 10).astype(np.float32),
        "visible": ids == 9,
        "amodal": np.ones_like(ids, bool),
    }


def test_attribution_requires_nearer_occluder_at_every_changed_pixel():
    a = _view([[9, 9], [3, 9]])
    b = _view([[9, 3], [3, 9]])
    assert qc.verify_intervention(a, b, 9, 3)["passed"]
    assert not qc.verify_intervention(b, a, 9, 3)["passed"]
    b["depth"][0, 1] = 20
    assert qc.verify_intervention(a, b, 9, 3)["unattributed_px"] == 1
    b["depth"][0, 1] = 1
    b["ids"][0, 1] = 6
    assert not qc.verify_intervention(a, b, 9, 3)["passed"]
    b["ids"][0, 1] = 3
    b["amodal"][0, 1] = False
    assert not qc.verify_intervention(a, b, 9, 3)["passed"]


@pytest.mark.parametrize("key", ["ids", "visible", "amodal", "depth"])
def test_control_pixel_differences(key):
    a, b = _view([[9, 9]]), _view([[9, 9]])
    assert qc.control_difference(a, b) == 0
    b[key][0, 1] = 0
    assert qc.control_difference(a, b) == 1
    assert qc.control_difference(a, b, check_depth=False) == int(key != "depth")


@pytest.mark.parametrize("fault", ["exit", "timeout"])
def test_worker_recycles_and_discards_failed_pair(tmp_path, fault):
    # Exercise the actual subprocess protocol without Blender on CI.
    light = tmp_path / "sky.hdr"
    light.touch()
    out = tmp_path / "out"
    with render.SequenceRenderer(out, hdri_path=light, backend="CPU", timeout_sec=0.4) as pool:
        worker = pool.workers[0]
        code = "import sys; sys.exit(1)" if fault == "exit" else "import time; time.sleep(5)"
        worker.args = [sys.executable, "-c", code]
        with pytest.raises(RuntimeError if fault == "exit" else TimeoutError):
            pool.render_pair(*_sequence())
        assert worker.process is None and not list(out.iterdir())


def _write_mock_shard(job):
    views = []
    for f in job["frames"]:
        k = f["index"]
        f["poses"]["car"][1][3] = 4 if k >= 6 else 0
        sensor = f["cameras"]["front"]
        for variant in job["variants"]:
            root = Path(job["output"]) / variant / f"{k:06d}" / "front"
            root.mkdir(parents=True)
            corners = {}
            for key, pose in f["poses"].items():
                dims = list(job["actors"][key]["lwh_m"])
                if key == "car" and variant == "B":
                    dims[2] += job["height_delta_m"]
                corners[key] = qc.project_corners_opencv(
                    sensor["K"], sensor["T_world_sensor"], pose, dims
                ).tolist()
            ids = np.zeros((54, 96), np.uint32)
            full = np.zeros_like(ids, bool)
            full[20:30, 40:50] = True
            ids[full] = 0xFFFFFFFF if k >= (5 if variant == "B" else 3) else 3
            np.save(root / "instance_id.npy", ids)
            np.save(root / "z_depth_m.npy", np.where(ids == 3, 10, 20).astype(np.float32))
            Image.new("RGB", (96, 54)).save(root / "rgb.png")
            Image.fromarray((ids == 0xFFFFFFFF).astype(np.uint8) * 255).save(
                root / "visible_mask.png"
            )
            Image.fromarray(full.astype(np.uint8) * 255).save(root / "amodal_mask.png")
            views.append(
                {
                    "index": k,
                    "timestamp_ns": f["timestamp_ns"],
                    "variant": variant,
                    "camera": "front",
                    "path": str(root.relative_to(job["output"])),
                    "outside_pixels": 0,
                    "blender_corners": corners,
                    "contact_residuals_m": [0.0] * 8,
                }
            )
    return {"views": views}


def test_staging_and_end_to_end_audit(tmp_path, monkeypatch):
    seq, pair = _sequence(9)
    for camera in seq["cameras"]:
        camera.update(width=96, height=54, K=[[80, 0, 48], [0, 80, 27], [0, 0, 1]])
    light = tmp_path / "sky.hdr"
    light.touch()
    with render.SequenceRenderer(tmp_path / "out", hdri_path=light, backend="CPU") as pool:
        monkeypatch.setattr(pool.workers[0], "run", _write_mock_shard)
        path = pool.render_pair(seq, pair)
        with pytest.raises(FileExistsError):
            pool.render_pair(seq, pair)
    report = qc.audit_pair(path)
    json.dumps(report, allow_nan=False)
    records = list(qc.frame_bundles(path))
    assert len(records) == 36
    assert records[0]["camera_id"] == "front" and records[0]["visible_area_px"] == 0
    assert records[-1]["visibility_ratio"] == 1 and Path(records[-1]["z_depth_path"]).exists()
    assert report["passed"]
    assert report["emergence_s"]["front"]["0.5"]["delta_t_vis"] == pytest.approx(0.2)
    assert report["changed_px"] == 200 and report["unattributed_px"] == 0
    depth = path / "color_ctrl" / "000000" / "front" / "z_depth_m.npy"
    z = np.load(depth)
    z[0, 0] = 1
    np.save(depth, z)
    damaged = qc.audit_pair(path)
    assert not damaged["passed"] and damaged["color_diff_px"] == 1
