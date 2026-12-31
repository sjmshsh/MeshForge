"""Turn a verified candidate into an isolated, full-window procedural replay."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .contracts import InterventionPair, RightsRecord, SequenceRecord, intersect_rights
from .sanitizer_v11 import public_record_allowed

USES = ("research", "commercial", "redistribution", "derivatives")
PROCEDURAL = RightsRecord(
    source_dataset="MeshForge procedural vehicles and roads",
    upstream_url="https://github.com/sjmshsh/MeshForge",
    upstream_revision="1.1.0",
    license_id="Apache-2.0",
    attribution="Original procedural geometry by MeshForge contributors, Apache-2.0.",
    allowed_uses=USES,
    domain="procedural_original",
    export_allowed=True,
)


def checked_light(manifest, asset_id):
    """Resolve a single CC0 light by content hash without exporting its local path."""
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    (row,) = [r for r in rows if r["asset_id"] == asset_id]
    if row["license"] != "CC0-1.0":
        raise ValueError("Require CC0 lighting")
    path = Path(row["hdri_path"])
    if not path.is_absolute():
        path = Path(manifest).parent / path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise ValueError("Lighting digest mismatch")
    return path, RightsRecord(
        source_dataset=row["dataset_source"],
        upstream_url=row["source_url"],
        upstream_revision=digest,
        license_id=row["license"],
        attribution=f"{asset_id} by {row['dataset_source']}, CC0-1.0",
        allowed_uses=USES,
        domain="public_cleanroom",
        export_allowed=True,
    )


def export_lineage(sequence: SequenceRecord, pair: InterventionPair, light: RightsRecord):
    """Validate each parent individually and preserve all attributions."""
    records = [
        sequence.rights,
        pair.rights,
        pair.base_binding.rights,
        pair.variant_binding.rights,
        PROCEDURAL,
        light,
    ]
    combined = intersect_rights(records)
    parents = [p.to_dict() for p in dict.fromkeys(records)]
    lineage = {
        "rights": sequence.rights.to_dict(),
        "ancestors": parents,
        "source_lineage": sequence.lineage,
        "allowed_uses": list(combined.allowed_uses),
    }
    if not (
        combined.export_allowed
        and {"derivatives", "redistribution"} <= set(combined.allowed_uses)
        and public_record_allowed(lineage)
        and light.license_id == "CC0-1.0"
    ):
        raise ValueError("Export denied by source lineage")
    if (
        sequence.sequence_id != pair.sequence_id
        or sequence.parent_group != pair.parent_group
        or hashlib.sha256(sequence.to_jsonl().encode()).hexdigest() != pair.frozen_digest
    ):
        raise ValueError("Sequence does not match the frozen pair")
    return lineage


def procedural_replay(sequence: SequenceRecord, pair: InterventionPair, light: RightsRecord):
    """Retain measured cameras, XY trajectories, yaw and dimensions of the two actors.

    Fit a common plane to the ego track and box bottoms with a flatness prior.
    Snap each vehicle to the plane before changing the roof. Record the vertical
    adjustment separately so contact QC is not mistaken for source pose accuracy.
    """
    lineage = export_lineage(sequence, pair, light)
    names = (pair.occluder_track_id, pair.target_track_id)
    times = sorted({c.timestamp_ns for c in sequence.cameras})
    tracks = [s for s in sequence.tracks if s.track_id in names and s.validity]
    if any([s.timestamp_ns for s in tracks if s.track_id == k] != times for k in names):
        raise ValueError("Both actors must span the complete camera grid")
    poses = np.array([s.T_world_object for s in tracks])
    bottom = poses[:, :3, 3].copy()
    for i, state in enumerate(tracks):
        if state.origin_convention == "box_center":
            bottom[i] -= poses[i, :3, 2] * state.lwh_m[2] / 2
    ego = np.array([c.T_world_ego for c in sequence.cameras])[:, :3, 3]
    observations = np.vstack([bottom, ego])
    center = observations.mean(axis=0)
    xy = observations[:, :2] - center[:2]
    grade = np.linalg.solve(xy.T @ xy + 10 * np.eye(2), xy.T @ (observations[:, 2] - center[2]))
    grade /= max(1.0, np.linalg.norm(grade) / 0.12)
    xy = bottom[:, :2] - center[:2]
    z = center[2] + xy @ grade
    cameras = np.array([c.T_world_sensor for c in sequence.cameras])[:, :3, 3]
    elevations = cameras[:, 2] - (center[2] + (cameras[:, :2] - center[:2]) @ grade)
    if elevations.min() <= 0:
        raise ValueError("Fitted plane intersects the camera rig")
    direction = grade / np.linalg.norm(grade) if grade.any() else np.array([1.0, 0.0])
    extent = max(180.0, 2 * np.linalg.norm(xy, axis=1).max())
    axis = np.r_[direction, grade @ direction]
    normal = np.r_[-grade, 1.0]
    normal /= np.linalg.norm(normal)
    road = {
        "kind": "road",
        "width_m": 2 * extent,
        "vertices": [(center + d * axis).tolist() for d in (-extent, extent)],
    }
    # Project nearby lane segments onto the procedural surface. The original
    # CDD polylines can include duplicate vertices and other road levels.
    markings = []
    for element in sequence.map_elements:
        if element.get("type") != "3d_lanes":
            continue
        line = np.asarray(element["vertices"])
        for a, b in itertools.pairwise(line):
            segment = np.array([a, b])
            offsets = segment[:, :2] - center[:2]
            surface = center[2] + offsets @ grade
            if (
                np.max(np.abs(segment[:, 2] - surface)) > 1.5
                or np.min(np.linalg.norm(offsets, axis=1)) > 60
                or np.linalg.norm(a[:2] - b[:2]) < 0.01
            ):
                continue
            segment[:, 2] = surface - 0.004
            markings.append({"kind": "lane_line", "vertices": segment.tolist()})
    samples = []
    for i, s in enumerate(tracks):
        forward = np.r_[poses[i, :2, 0], grade @ poses[i, :2, 0]]
        forward /= np.linalg.norm(forward)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([forward, np.cross(normal, forward), normal])
        pose[:3, 3] = [*bottom[i, :2], z[i]]
        samples.append(
            {
                **s.to_dict(),
                "T_world_object": pose.tolist(),
                "origin_convention": "bottom_center",
                "color": [0.055, 0.22, 0.39] if s.track_id == names[0] else [0.72, 0.24, 0.06],
            }
        )
    source = {
        "world_frame": sequence.world_frame,
        "sequence_id": sequence.sequence_id,
        "cameras": [c.to_dict() for c in sequence.cameras],
        "tracks": samples,
        "map_elements": [road, *markings],
    }
    intervention = {
        **pair.to_dict(),
        "window_timestamps_ns": times,
        "camera_ids": sorted({c.sensor_id for c in sequence.cameras}),
        "seed": 41,
    }
    return {
        "sequence": source,
        "intervention": intervention,
        "lineage": lineage,
        "mined_camera": pair.camera_ids[0],
        "source_window_ns": list(pair.window_timestamps_ns),
        "min_camera_height_m": float(elevations.min()),
        "ground_adjustments_m": (z - bottom[:, 2]).tolist(),
    }


def detector_inputs(directory, qc, replay, *, threshold=0.5):
    """Join audited camera tracks to visible object boxes for RGB-only evaluation.

    Paths are relative to the pair directory. A camera is hard when the
    original target spends at least six consecutive valid ticks below 20%
    visibility. Keep every camera, even when an onset cannot be measured.
    """
    from itertools import groupby

    from PIL import Image

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    p = replay["intervention"]
    if not (
        qc["passed"]
        and public_record_allowed(replay["lineage"])
        and qc["pair_id"] == manifest["pair_id"] == p["pair_id"]
    ):
        raise ValueError("Expected an audited public pair")
    target = manifest["target_id"]
    actors = manifest["actors"]
    categories = {s["track_id"]: s["category"] for s in replay["sequence"]["tracks"]}
    result = []
    for camera, track in qc["tracks"].items():
        delays = qc["emergence_s"][camera][str(threshold)]
        runs = [
            sum(1 for _ in group)
            for hidden, group in groupby(
                track, key=lambda r: r["A"]["valid"] and r["A"]["visibility_ratio"] < 0.2
            )
            if hidden
        ]
        row = {
            "pair_id": f"{p['pair_id']}.{camera}",
            "camera": camera,
            "source_pair_id": p["pair_id"],
            "parent_clip_id": p["parent_group"],
            "hard_occlusion": max(runs, default=0) >= 6,
        }
        for side in ("A", "B"):
            frames = []
            duration = sum(
                r[side]["valid"] and r[side]["visibility_ratio"] < 0.2 for r in track
            ) / len(track)
            for index, sample in enumerate(track):
                f = manifest["frames"][index]
                relative = Path(side, f"{index:06d}", camera)
                ids = np.load(root / relative / "instance_id.npy", allow_pickle=False)
                objects = []
                for k, actor in actors.items():
                    box = Image.fromarray(ids == actor["instance_id"]).getbbox()
                    objects.append(
                        {
                            "track_id": k,
                            "label": "truck"
                            if categories[k] in {"heavy_truck", "trailer", "truck"}
                            else "car",
                            "visible_bbox": box,
                        }
                    )
                sensor = np.asarray(f["cameras"][camera]["T_world_sensor"])
                pose = np.asarray(f["poses"][target])
                position = sensor[:3, :3].T @ (pose[:3, 3] - sensor[:3, 3])
                frames.append(
                    {
                        "timestamp_s": (f["timestamp_ns"] - track[0]["timestamp_ns"]) / 1e9,
                        "rgb_path": (relative / "rgb.png").as_posix(),
                        "objects": objects,
                        "occlusion": duration,
                        "distance_m": float(np.linalg.norm(position)),
                        "lateral_offset_m": float(position[0]),
                        "height_bucket": p["height_delta_m"],
                        "window_bucket": index // 6,
                        "valid": sample[side]["valid"],
                    }
                )
            row[side] = {**delays[side], "target_id": target, "frames": frames}
        result.append(row)
    return result
