"""Original Apache-2.0 scenes generated from metric road and motion equations."""

from __future__ import annotations

import hashlib
import math
from copy import copy
from dataclasses import replace

import numpy as np

from .cdd_adapter import FRONT_CAMERAS, _make_pair
from .contracts import (
    SCHEMA_VERSION,
    InterventionPair,
    RightsRecord,
    SensorSample,
    SequenceRecord,
    TrackState,
)

_RIGHTS = RightsRecord(
    source_dataset="MeshForge procedural driving fixtures",
    upstream_url="https://github.com/sjmshsh/MeshForge",
    upstream_revision=SCHEMA_VERSION,
    license_id="Apache-2.0",
    attribution="MeshForge contributors. Original procedural geometry, Apache-2.0.",
    allowed_uses=("research", "commercial", "redistribution", "derivatives"),
    domain="procedural_original",
    export_allowed=True,
)
_OPENCV = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
_TIMES = tuple(i * 100_000_000 for i in range(24))
_Scene = tuple[SequenceRecord, InterventionPair]


def _stable(matrix):
    # Remove platform-specific trigonometric/BLAS roundoff and negative zeros
    # before the generated geometry becomes part of the frozen JSONL digest.
    return np.round(matrix, decimals=10) + 0.0


def _pose(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return _stable(np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], dtype=float))


def _road_pose(s, lateral, height, bend, heading=0):
    """Offset a point at arc length s along the local left normal."""
    angle = s * bend
    x, y = (math.sin(angle) / bend, (1 - math.cos(angle)) / bend) if bend else (s, 0)
    return _pose(
        x - lateral * math.sin(angle), y + lateral * math.cos(angle), height, angle + heading
    )


def _scene(name, bend, rig, traffic, edges, delta, control=None) -> _Scene:
    lanes = []
    for i, d in enumerate(edges):
        line = [_road_pose(s, d, 0, bend)[:3, 3].tolist() for s in range(-20, 101, 2)]
        kind = "3d_road_boundaries" if i in (0, len(edges) - 1) else "3d_lanes"
        lanes.append({"type": kind, "group": i, "vertices": line})
    cameras, tracks = [], []
    duration = _TIMES[-1] / 1e9
    for t in _TIMES:
        seconds = t / 1e9
        u = seconds / duration
        progress = u * u * (3 - 2 * u)
        rate = 6 * u * (1 - u) / duration
        ego = _road_pose(10 * seconds, 0, 0, bend)
        for cam, (x, y, z, yaw) in zip(FRONT_CAMERAS, rig):
            mount = _stable(_pose(x, y, z, math.radians(yaw)) @ _OPENCV)
            focal = round(480 / math.tan(math.radians(60)), 10)
            cameras.append(
                SensorSample(
                    sensor_id=cam,
                    timestamp_ns=t,
                    clock_domain="sequence_ns",
                    camera_model="pinhole",
                    width=960,
                    height=540,
                    intrinsics={"fx": focal, "fy": focal, "cx": 479.5, "cy": 269.5},
                    T_world_ego=ego,
                    T_ego_sensor=mount,
                    T_world_sensor=_stable(ego @ mount),
                )
            )
        for key, distance, speed, start, end, size in traffic:
            lateral = start + progress * (end - start)
            yaw = math.atan2(rate * (end - start), speed * (1 - bend * lateral))
            pose = _road_pose(distance + speed * seconds, lateral, size[2] / 2, bend, yaw)
            tracks.append(
                TrackState(
                    track_id=key,
                    timestamp_ns=t,
                    category="car",
                    T_world_object=pose,
                    lwh_m=size,
                    origin_convention="box_center",
                    is_moving=True,
                    asset_ref=f"proxy/{name}/{key}",
                )
            )
    lineage = {
        "sample_hz": 10,
        "frame_count": len(_TIMES),
        "generator": name,
        "camera_ids": list(FRONT_CAMERAS[: len(rig)]),
    }
    if control:
        lineage["negative_control_camera"] = control
    seq = SequenceRecord(
        schema_version=SCHEMA_VERSION,
        sequence_id=name,
        parent_group=name,
        split="fixture",
        world_frame="local_flu",
        time_base="sequence_ns",
        start_ns=0,
        end_ns=_TIMES[-1],
        cameras=cameras,
        tracks=tracks,
        map_elements=lanes,
        rights=_RIGHTS,
        lineage=lineage,
    )
    digest = hashlib.sha256(seq.to_jsonl().encode()).hexdigest()
    return seq, _make_pair(
        seq, tracks[0], "target", FRONT_CAMERAS[: len(rig)], _TIMES, delta, digest
    )


def fixture_straight_overtake() -> _Scene:
    """A faster car emerges to the right of a compact car on a two-lane road."""
    return _scene(
        "fixture_straight_overtake",
        0,
        [(1.5, 0, 1.7, 0)],
        [
            ("occluder", 15, 9.5, 0, 0, (4.15, 1.85, 1.38)),
            ("target", 23, 11.0, 0, -3.6, (4.6, 1.92, 1.65)),
        ],
        [-5.4, -1.8, 1.8],
        0.4,
    )


def fixture_gentle_curve() -> _Scene:
    """Two vehicles move laterally in opposite directions on a 185 m radius arc."""
    return _scene(
        "fixture_gentle_curve",
        1 / 185,
        [(1.5, 0, 1.7, 0), (1.7, 0.95, 1.55, 40), (1.7, -0.95, 1.55, -40)],
        [
            ("occluder", 16, 10, -0.7, 1.2, (4.35, 1.9, 1.42)),
            ("target", 26, 10.5, 0.9, -2.9, (4.65, 1.92, 1.72)),
        ],
        [-5.4, -1.8, 1.8, 5.4],
        0.8,
    )


def fixture_adjacent_lane_merge() -> _Scene:
    """A compact car starts merging. The left camera sees both cars separately."""
    return _scene(
        "fixture_adjacent_lane_merge",
        0,
        [(1.5, 0, 1.7, 0), (2.9, 1.18, 1.52, 14), (0.1, -1.18, 1.52, -14)],
        [
            ("occluder", 11, 10, -3.65, -2.94, (3.65, 1.65, 1.32)),
            ("target", 24, 10, -3.6, -3.6, (5.0, 2.05, 2.25)),
            ("left_lane", 18, 11, 3.6, 3.6, (4.6, 1.9, 1.68)),
        ],
        [-5.4, -1.8, 1.8, 5.4],
        0.4,
        control=FRONT_CAMERAS[1],
    )


def generate_fixtures() -> tuple[_Scene, ...]:
    return fixture_straight_overtake(), fixture_gentle_curve(), fixture_adjacent_lane_merge()


def _corrupt(seq: SequenceRecord, **changes) -> SequenceRecord:
    # Intentionally bypass constructor validation on a copy for negative QC tests.
    sample, damaged = copy(seq.cameras[0]), copy(seq)
    for name, value in changes.items():
        object.__setattr__(sample, name, value)
    object.__setattr__(damaged, "cameras", (sample, *seq.cameras[1:]))
    return damaged


def inject_axis_flip(seq: SequenceRecord) -> SequenceRecord:
    mirrored = np.asarray(seq.cameras[0].T_world_sensor).copy()
    mirrored[:, 0] *= -1
    return _corrupt(seq, T_world_sensor=tuple(map(tuple, mirrored.tolist())))


def inject_scale_error(seq: SequenceRecord, scale: float = 100.0) -> SequenceRecord:
    """Simulate a centimetre/metre mixup, preserving SE(3) and pose composition."""
    sample = seq.cameras[0]
    mount = np.asarray(sample.T_ego_sensor).copy()
    mount[:3, 3] *= scale
    bad = replace(sample, T_ego_sensor=mount, T_world_sensor=sample.T_world_ego @ mount)
    return replace(seq, cameras=(bad, *seq.cameras[1:]))


def inject_timestamp_shift(seq: SequenceRecord, shift_ns: int = 5_000_000) -> SequenceRecord:
    return _corrupt(seq, timestamp_ns=seq.cameras[0].timestamp_ns + shift_ns)
