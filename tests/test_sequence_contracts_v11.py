"""Offline geometry, provenance, CDD WebDataset and counterfactual checks."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from dataclasses import is_dataclass, replace

import numpy as np
import pytest

from meshforge.sequence import (
    FrameBundle,
    SensorSample,
    SequenceQC,
    TrackState,
    audit_sequence,
    fetch_cdd_public_subset,
    fixture_adjacent_lane_merge,
    fixture_gentle_curve,
    fixture_straight_overtake,
    ingest_cdd_clip,
    inject_axis_flip,
    inject_scale_error,
    inject_timestamp_shift,
    intersect_rights,
    mine_occlusion_pairs,
    normalize_sequence,
    project_box_corners_opencv,
    validate_se3_matrix,
)
from meshforge.sequence import cdd_adapter as cdd


def _translation(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


_CAMERA = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize(
    "factory",
    [
        fixture_straight_overtake,
        fixture_gentle_curve,
        fixture_adjacent_lane_merge,
    ],
)
def test_original_fixture_and_round_trips(factory):
    seq, pair = factory()
    assert (seq, pair) == factory()
    assert seq.rights.license_id == "Apache-2.0"
    assert seq.rights.domain == "procedural_original"
    assert pair.frozen_digest == hashlib.sha256(seq.to_jsonl().encode()).hexdigest()
    assert seq.end_ns == 2_300_000_000
    assert len(pair.window_timestamps_ns) == 24
    assert len(seq.cameras) == 24 * len(pair.camera_ids)
    assert all((s.width, s.height) == (960, 540) for s in seq.cameras)
    assert pair.variant_binding.dimensions_m[2] == pytest.approx(
        pair.base_binding.dimensions_m[2] + pair.height_delta_m
    )
    qc = audit_sequence(seq)
    assert qc.passed and qc.max_rot_det_err < 1e-5
    assert normalize_sequence(seq) == seq
    for record in (seq, pair, seq.cameras[0], seq.tracks[0], pair.base_binding, seq.rights, qc):
        assert is_dataclass(record)
        assert type(record).from_dict(record.to_dict()) == record
        assert type(record).from_jsonl(record.to_jsonl()) == record
        assert len(record.to_jsonl().splitlines()) == 1
    mined = mine_occlusion_pairs([seq])
    assert any((p.occluder_track_id, p.target_track_id) == ("occluder", "target") for p in mined)
    for corrupt in (inject_axis_flip, inject_scale_error, inject_timestamp_shift):
        bad = corrupt(seq)
        qc = audit_sequence(bad)
        assert not qc.passed and qc.errors
        assert not mine_occlusion_pairs([bad])
    assert audit_sequence(seq).passed


def test_adjacent_negative_control_is_in_frame_and_disjoint():
    seq, pair = fixture_adjacent_lane_merge()
    camera = seq.lineage["negative_control_camera"]
    samples = [s for s in seq.cameras if s.sensor_id == camera]
    assert len(samples) == 24
    for sample in samples:
        boxes = {}
        for state in seq.tracks:
            if state.timestamp_ns == sample.timestamp_ns and state.track_id != "left_lane":
                uv, z = project_box_corners_opencv(state, sample)
                assert z.min() > 0 and uv.min() > 0 and np.all(uv < [sample.width, sample.height])
                boxes[state.track_id] = uv[:, 0]
        assert max(boxes[pair.target_track_id]) < min(boxes[pair.occluder_track_id])


@pytest.mark.parametrize(
    "change",
    [
        {"domain": "private_restricted"},
        {"license_id": ""},
        {"license_id": "NOASSERTION"},
        {"attribution": "   "},
        {"export_allowed": False},
        {"allowed_uses": ()},
    ],
)
def test_rights_fail_closed(change):
    seq, pair = fixture_straight_overtake()
    restricted = replace(seq.rights, **change)
    assert not restricted.export_allowed
    assert not intersect_rights([seq.rights, restricted]).export_allowed
    with pytest.raises(ValueError, match="export"):
        replace(pair, base_binding=replace(pair.base_binding, rights=restricted))
    funnel = {}
    assert not mine_occlusion_pairs([replace(seq, rights=restricted)], funnel=funnel)
    assert funnel["totals"]["rejected_rights"] == 2


def test_rights_use_intersection_and_combined_attribution():
    public = cdd.cdd_rights(cdd.CDD_REVISION)
    original = replace(fixture_straight_overtake()[0].rights, allowed_uses=["research"])
    combined = intersect_rights([original, public, original])
    assert combined.allowed_uses == ("research",)
    assert combined.export_allowed and combined.domain == "public_cleanroom"
    assert combined.license_id == "Apache-2.0 AND CC-BY-4.0"
    assert (
        original.attribution in combined.attribution and public.attribution in combined.attribution
    )
    assert not intersect_rights(
        [original, replace(public, allowed_uses=("commercial",))]
    ).export_allowed
    with pytest.raises(ValueError):
        intersect_rights([])


def test_pair_constraints():
    _, pair = fixture_straight_overtake()
    for changes in (
        {"target_track_id": pair.occluder_track_id},
        {"height_delta_m": 0.8},
        {"height_delta_m": 0.6},
        {"frozen_digest": "invalid"},
        {"variant_binding": replace(pair.variant_binding, unit_scale=2)},
        {"window_timestamps_ns": (1, 1)},
        {"camera_ids": ("cam", "cam")},
        {"status": "rejected"},
    ):
        with pytest.raises(ValueError):
            replace(pair, **changes)


@pytest.mark.parametrize("variant", ["A", "B", "AA", "color_ctrl"])
def test_frame_metrics(variant):
    record = FrameBundle(
        "seq", "pair", variant, 123, "front", "rgb", "z", "id", "vis", "amo", 13, 20, 0.65, False
    )
    assert FrameBundle.from_jsonl(record.to_jsonl()) == record
    assert (
        replace(record, visible_area_px=0, amodal_area_px=0, visibility_ratio=0).visibility_ratio
        == 0
    )
    for changes in (
        {"visibility_ratio": 0.75},
        {"visible_area_px": 21},
        {"amodal_area_px": -1},
        {"truncated": "false"},
        {"variant": "C"},
    ):
        with pytest.raises(ValueError):
            replace(record, **changes)
    with pytest.raises(ValueError):
        SequenceQC(passed=True, duplicate_keys=1)


def test_rigid_transform_and_projection_conventions():
    assert validate_se3_matrix(_CAMERA)
    for m in (
        np.eye(3),
        np.diag([-1, 1, 1, 1]),
        np.diag([1.01, 1 / 1.01, 1, 1]),
        np.diag([1, 1, 1, 2]),
        _translation(np.inf),
        _translation(np.nan),
    ):
        with pytest.raises(ValueError):
            validate_se3_matrix(m)
    k = {"fx": 800, "fy": 400, "cx": 480, "cy": 270}
    cam = SensorSample("cam", 0, "ns", "pinhole", 960, 540, k, np.eye(4), _CAMERA, _CAMERA)
    t = TrackState("car", 0, "car", _translation(10), (4, 2, 2), "box_center", True)
    uv, depths = project_box_corners_opencv(t, cam)
    assert uv.shape == (8, 2)
    np.testing.assert_allclose(depths, [8, 12, 8, 12] * 2)
    np.testing.assert_allclose(uv[[0, 2, 4]], [[580, 320], [380, 320], [580, 220]])
    bottom = replace(t, T_world_object=_translation(10, 0, -1), origin_convention="bottom_center")
    np.testing.assert_allclose(project_box_corners_opencv(bottom, cam)[0], uv)
    distorted = replace(cam, intrinsics={**k, "distortion": [0.5, 0, 0, 0]})
    np.testing.assert_allclose(
        project_box_corners_opencv(t, distorted)[0][0], [581.5625, 320.78125]
    )
    assert np.isnan(
        project_box_corners_opencv(replace(t, T_world_object=_translation(-10)), cam)[0]
    ).all()
    with pytest.raises(ValueError):
        replace(t, lwh_m=(4, 0, 2))
    with pytest.raises(ValueError):
        replace(cam, T_world_sensor=np.eye(4))
    with pytest.raises(ValueError):
        replace(cam, intrinsics={**k, "cx": float("nan")})
    with pytest.raises(ValueError):
        project_box_corners_opencv(t, replace(cam, camera_model="ftheta"))


def test_synchronization_and_nonfinite_data():
    seq, _ = fixture_gentle_curve()
    cameras = seq.cameras
    for samples in (
        cameras[1:],
        (*cameras, cameras[-1]),
        cameras[::-1],
        [s for s in cameras if s.sensor_id != cameras[0].sensor_id],
    ):
        with pytest.raises(ValueError):
            replace(seq, cameras=samples)
    with pytest.raises(ValueError):
        replace(seq, tracks=(*seq.tracks, seq.tracks[-1]))
    with pytest.raises(ValueError):
        replace(seq, map_elements=[{"vertices": [[0, 1, np.nan]]}])
    with pytest.raises(ValueError):
        replace(seq, lineage={"value": np.inf})
    invalid = inject_axis_flip(seq)
    object.__setattr__(invalid.cameras[0], "T_world_sensor", _translation(np.nan).tolist())
    assert not audit_sequence(invalid).passed


def test_mining_funnel_consecutive_vru_and_cap():
    seq, _ = fixture_straight_overtake()
    extra = tuple(
        replace(t, track_id="other", category="pedestrian")
        for t in seq.tracks
        if t.track_id == "target"
    )
    mixed = replace(seq, tracks=(*seq.tracks, *extra))
    funnel = {}
    picks = mine_occlusion_pairs([mixed], 1, funnel=funnel)
    assert len(picks) == 1
    totals = funnel["totals"]
    assert totals["ordered_pairs"] == 6
    assert totals["rejected_clip_cap"] == 1
    assert totals["rejected_category"] == 2
    assert sum(v for k, v in totals.items() if k != "ordered_pairs") == totals["ordered_pairs"]
    assert {p.target_track_id for p in mine_occlusion_pairs([mixed])} == {"target", "other"}
    with pytest.raises(ValueError, match="duplicate clip"):
        mine_occlusion_pairs([seq, seq])
    sparse = replace(seq, tracks=[t for t in seq.tracks if t.timestamp_ns % 300_000_000 != 0])
    assert not mine_occlusion_pairs([sparse], funnel=funnel)
    assert funnel["totals"]["rejected_consecutive"] == 1
    for threshold, stage in (
        ({"min_size_px": 900}, "clipped_size"),
        ({"min_separation_m": 30}, "depth_separation"),
        ({"min_iou": 0.99}, "iou"),
        ({"min_consecutive": 25}, "consecutive"),
    ):
        assert not mine_occlusion_pairs([seq], funnel=funnel, **threshold)
        assert funnel["totals"]["rejected_" + stage] > 0


def _tar(fields):
    out = io.BytesIO()
    with tarfile.open(mode="w", fileobj=out) as archive:
        for name, value in fields:
            payload = io.BytesIO()
            if name.endswith(".npy"):
                np.save(payload, value, allow_pickle=False)
            else:
                payload.write(json.dumps(value).encode())
            info = tarfile.TarInfo(name)
            info.size = payload.tell()
            payload.seek(0)
            archive.addfile(info, payload)
    return out.getvalue()


def _mock_hub(monkeypatch, *, bad_license=False, corrupt=False):
    """Construct original, tiny CDD-format tensors and WebDataset fields offline."""
    key = "sample_10_20"
    fields = {part: [] for part in cdd.CORE_PARTS + cdd.MAP_PARTS}
    for camera in cdd.FRONT_CAMERAS:
        fields["pinhole_intrinsic"].append(
            (f"{key}.pinhole_intrinsic.{camera}.npy", [900, 860, 960, 540, 1920, 1080])
        )
    start = _translation(120, 30, 0)
    start[:2, :2] = [[0, -1], [1, 0]]
    for i in range(7):
        ego = start @ _translation(x=i)
        fields["vehicle_pose"].append((f"{key}.{i:06d}.vehicle_pose.npy", ego))
        for camera in cdd.FRONT_CAMERAS:
            fields["pose"].append(
                (f"{key}.{i:06d}.pose.{camera}.npy", ego @ _translation(z=1.6) @ _CAMERA)
            )
        objects = {
            k: {
                "object_to_world": (ego @ _translation(x=x, z=0.8)).tolist(),
                "object_type": "Automobile",
                "object_lwh": [4.2, 1.8, 1.6],
                "object_is_moving": True,
                "aux_info": {"unexpected": "discard me"},
            }
            for k, x in [("near", 15), ("far", 23)]
        }
        fields["all_object_info"].append((f"{key}.{i:06d}.all_object_info.json", objects))
    line = {"vertices": [[120, 30, 0], [120, 32, 0]]}
    for part in cdd.MAP_PARTS:
        shape = {"unit": "METRIC"}
        if part == "3d_lanes":
            shape["polylines3d"] = {"polylines": [line, line]}
        elif part.startswith("3d_traffic"):
            shape["cuboid3d"] = {"vertices": line["vertices"] * 4}
        else:
            shape["polyline3d"] = line
        name = part if part.startswith("3d_traffic") else part[3:]
        fields[part].append((f"{key}.{name}.json", {"labels": [{"labelData": {"shape3d": shape}}]}))

    blobs = {f"{part}/{key}.tar": _tar(members) for part, members in fields.items()}
    blobs["cosmos_synthetic/video.tar"] = b"unrequested"
    metadata = {
        "sha": cdd.CDD_REVISION,
        "id": cdd.CDD_REPO,
        "cardData": {"license": "unknown" if bad_license else "cc-by-4.0"},
        "siblings": [
            {
                "rfilename": path,
                "lfs": {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)},
            }
            for path, blob in blobs.items()
        ],
    }
    seen = []

    def open_fake(url, timeout):
        assert cdd.CDD_REVISION in url and cdd.CDD_REPO in url
        if "/api/datasets/" in url:
            return io.BytesIO(json.dumps(metadata).encode())
        path = url.split(cdd.CDD_REVISION + "/", 1)[1]
        seen.append(path)
        content = blobs[path]
        return io.BytesIO(b"!" + content[1:] if corrupt else content)

    monkeypatch.setattr(cdd, "urlopen", open_fake)
    return key, seen


def test_hub_to_local_metric_sequence_and_mining(tmp_path, monkeypatch):
    key, seen = _mock_hub(monkeypatch)
    manifest = fetch_cdd_public_subset(tmp_path, num_clips=1, map_parts=cdd.MAP_PARTS)
    assert set(seen) == set(manifest["sha256"])
    assert len(seen) == 9 and not any("cosmos_synthetic" in name for name in seen)
    assert manifest["rights"]["license_id"] == "CC-BY-4.0"
    seen.clear()
    assert fetch_cdd_public_subset(tmp_path, [key], map_parts=cdd.MAP_PARTS) == manifest
    assert seen == []
    seq = ingest_cdd_clip(tmp_path, key, frame_count=3)
    assert seq.parent_group == "sample"
    assert seq.rights.export_allowed and seq.rights.upstream_revision == cdd.CDD_REVISION
    assert len(seq.cameras) == 9 and len(seq.tracks) == 6
    assert seq.lineage["sha256"] == manifest["sha256"]
    assert "discard me" not in seq.to_jsonl()
    assert seq.end_ns == 200_000_000 and seq.start_ns == 0
    assert seq.cameras[0].intrinsics == {"fx": 450, "fy": 430, "cx": 479.75, "cy": 269.75}
    np.testing.assert_allclose(seq.cameras[0].T_world_ego, np.eye(4))
    np.testing.assert_allclose(seq.cameras[-1].T_world_ego, _translation(x=6))
    np.testing.assert_allclose(seq.tracks[0].T_world_object, _translation(x=23, z=0.8))
    assert len(seq.map_elements) == 6
    assert {e["type"] for e in seq.map_elements} == set(cdd.MAP_PARTS)
    assert seq.map_elements[0]["vertices"] == [[0, 0, 0], [2, 0, 0]]
    assert audit_sequence(seq).passed
    (pair,) = mine_occlusion_pairs([seq])
    assert (pair.occluder_track_id, pair.target_track_id) == ("near", "far")
    assert pair.window_timestamps_ns == (0, 100_000_000, 200_000_000)
    assert ingest_cdd_clip(tmp_path, key, frame_count=7, sample_hz=30).end_ns == 200_000_000
    other = ingest_cdd_clip(
        tmp_path, key, frame_count=2, sample_hz=15, start_frame=1, width=1920, height=1080
    )
    assert other.cameras[0].intrinsics["cx"] == 960
    assert other.end_ns == 66_666_667
    with pytest.raises(ValueError, match="missing CDD field"):
        ingest_cdd_clip(tmp_path, key, frame_count=4)
    with pytest.raises(ValueError, match="divisor"):
        ingest_cdd_clip(tmp_path, key, sample_hz=7)
    with pytest.raises(ValueError, match="unlisted"):
        ingest_cdd_clip(tmp_path, "../unlisted")
    (tmp_path / "pose" / f"{key}.tar").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingest_cdd_clip(tmp_path, key, frame_count=3)


def test_refuse_bad_provenance_and_checksum(tmp_path, monkeypatch):
    key, seen = _mock_hub(monkeypatch, bad_license=True)
    with pytest.raises(ValueError, match="license"):
        fetch_cdd_public_subset(tmp_path, [key])
    assert not seen
    with pytest.raises(ValueError, match="SHA"):
        fetch_cdd_public_subset(tmp_path, [key], revision="main")
    _mock_hub(monkeypatch, corrupt=True)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_cdd_public_subset(tmp_path, [key])
    assert not (tmp_path / "manifest.json").exists()
    assert not list(tmp_path.rglob("*.tar"))


@pytest.mark.parametrize(
    "fields",
    [
        [("../outside.json", {})],
        [("wanted.json", {}), ("wanted.json", {})],
        [("wanted.npy", [np.inf])],
    ],
)
def test_tar_rejects_unsafe_duplicate_or_nonfinite_fields(tmp_path, fields):
    path = tmp_path / "clip.tar"
    path.write_bytes(_tar(fields))
    with pytest.raises(ValueError):
        cdd._read_members(path, {"wanted.json", "wanted.npy"})
    assert list(tmp_path.iterdir()) == [path]


def test_depth_gates_use_box_extent_and_strict_centre_separation():
    seq, _ = fixture_straight_overtake()
    # Place both boxes on the optical axis in every frame.
    for near, far, stage in [(13, 16, "depth_separation"), (3, 17, "depth"), (22, 59, "depth")]:
        tracks = []
        for state in seq.tracks:
            depth = far if state.track_id == "target" else near
            x = state.timestamp_ns / 1e8 + 1.5 + depth
            tracks.append(replace(state, T_world_object=_translation(x, 0, state.lwh_m[2] / 2)))
        funnel = {}
        assert not mine_occlusion_pairs([replace(seq, tracks=tracks)], funnel=funnel)
        assert funnel["totals"][f"rejected_{stage}"] == 2


def test_calibration_drift_and_clock_domain_mismatch():
    seq, _ = fixture_gentle_curve()
    first = seq.cameras[0]
    shifted = replace(first, intrinsics={**first.intrinsics, "cx": 481.5})
    bad = replace(seq, cameras=(shifted, *seq.cameras[1:]))
    assert not audit_sequence(bad).passed
    with pytest.raises(ValueError, match="clock domain"):
        replace(seq, cameras=(replace(first, clock_domain="other"), *seq.cameras[1:]))


def test_frozen_fixture_digests():
    # Pin numeric canonicalization and field ordering across platforms.
    assert [
        factory()[1].frozen_digest
        for factory in (
            fixture_straight_overtake,
            fixture_gentle_curve,
            fixture_adjacent_lane_merge,
        )
    ] == [
        "d02e1b40155f4cedefd18a7a4f81f04165c0237511e8f6c922f646406ac69fc5",
        "8bb2cd2787f15c4f35b2c88e24d9a4dc58e575be7202e4b498ce316b0ab0430d",
        "bbf27f753649626c4c572e1d64f65a4be531b97e598399d03916e8fbab8215b5",
    ]
