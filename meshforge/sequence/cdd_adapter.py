"""Public NVIDIA Cosmos-Drive-Dreams geometry. No cameras' image data is fetched."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from meshforge._digest import file_hexdigest
from meshforge.sequence.contracts import (
    SCHEMA_VERSION,
    AssetBinding,
    InterventionPair,
    RightsRecord,
    SensorSample,
    SequenceQC,
    SequenceRecord,
    TrackState,
    project_box_corners_opencv,
    timeline_errors,
)

CDD_REPO = "nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"
CDD_URL = f"https://huggingface.co/datasets/{CDD_REPO}"
CDD_REVISION = "b405b5dea2a4e2e014d7c77d5ea5a28e77febf56"
CORE_PARTS = ("pose", "vehicle_pose", "pinhole_intrinsic", "all_object_info")
MAP_PARTS = ("3d_lanes", "3d_road_boundaries", "3d_poles", "3d_traffic_lights", "3d_traffic_signs")
FRONT_CAMERAS = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
)


def cdd_rights(revision: str) -> RightsRecord:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("pin a full Hugging Face commit SHA")
    return RightsRecord(
        source_dataset=CDD_REPO,
        upstream_url=CDD_URL,
        upstream_revision=revision,
        license_id="CC-BY-4.0",
        attribution=(
            f"NVIDIA, PhysicalAI Autonomous Vehicle Cosmos-Drive-Dreams, {CDD_URL} "
            f"at {revision}, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
            "MeshForge subset, resampled local geometry and derived occlusion candidates."
        ),
        allowed_uses=("research", "commercial", "redistribution", "derivatives"),
        domain="public_cleanroom",
        export_allowed=True,
    )


def _request(url, read):
    for attempt in range(6):
        try:
            with urlopen(url, timeout=120) as response:
                return read(response)
        except (HTTPError, URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if attempt == 5:
                raise
            delay = 2**attempt
            if isinstance(exc, HTTPError):
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                delay = max(delay, int(exc.headers.get("Retry-After", 0)))
            time.sleep(delay)


def _verify(path: Path, sha: str) -> None:
    with path.open("rb") as stream:
        if file_hexdigest(stream) != sha:
            raise ValueError(f"SHA-256 mismatch: {path.name}")


def _download(url: str, path: Path, sha: str, size: int) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("expected a regular local CDD file")
    if path.exists():
        _verify(path, sha)
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(response):
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            partial = Path(out.name)
            try:
                digest = hashlib.sha256()
                while block := response.read(1024 * 1024):
                    out.write(block)
                    digest.update(block)
                if out.tell() != size:
                    raise IncompleteRead(b"", size - out.tell())
                if digest.hexdigest() != sha:
                    raise ValueError(f"SHA-256 mismatch: {path.name}")
                out.close()
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)

    _request(url, save)


def fetch_cdd_public_subset(
    root: str | Path,
    clip_keys: list[str] | None = None,
    *,
    num_clips: int = 128,
    revision: str = CDD_REVISION,
    map_parts: tuple[str, ...] = MAP_PARTS[:2],
    workers: int = 6,
) -> dict:
    """Fetch aligned public LFS blobs and pin their hashes in manifest.json.

    Without explicit keys take the first clip per distinct drive, in sorted key
    order. Metadata and blobs are resolved at the same immutable Hub revision.
    """
    if (
        not set(map_parts) <= set(MAP_PARTS)
        or len(map_parts) != len(set(map_parts))
        or num_clips < 1
    ):
        raise ValueError("invalid map selection or clip count")
    parts = (*CORE_PARTS, *map_parts)
    rights = cdd_rights(revision)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    metadata = _request(
        f"{endpoint}/api/datasets/{CDD_REPO}/revision/{revision}?blobs=true", json.load
    )
    if (
        metadata["sha"] != revision
        or metadata["id"] != CDD_REPO
        or metadata["cardData"]["license"] != "cc-by-4.0"
    ):
        raise ValueError("unexpected CDD repository, revision or license")
    files = {
        item["rfilename"]: item["lfs"]
        for item in metadata["siblings"]
        if item["rfilename"].partition("/")[0] in parts and "lfs" in item
    }
    aligned = set.intersection(
        *(
            {
                Path(name).stem
                for name in files
                if re.fullmatch(rf"{part}/[a-zA-Z0-9_-]+\.tar", name)
            }
            for part in parts
        )
    )
    if clip_keys is None:
        drives = {}
        for key in sorted(aligned):
            drives.setdefault(key.split("_")[0], key)
        clip_keys = list(drives.values())[:num_clips]
        if len(clip_keys) < num_clips:
            raise ValueError("insufficient distinct CDD drives")
    if not clip_keys or len(set(clip_keys)) != len(clip_keys) or not set(clip_keys) <= aligned:
        raise ValueError("expected unique, aligned public CDD clip keys")

    root = Path(root)
    selected = {
        f"{part}/{key}.tar": files[f"{part}/{key}.tar"] for key in clip_keys for part in parts
    }
    hashes = {name: blob["sha256"] for name, blob in selected.items()}

    def download(name: str):
        url = f"{endpoint}/datasets/{CDD_REPO}/resolve/{revision}/{name}"
        _download(url, root / name, hashes[name], selected[name]["size"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download, selected))

    manifest = {
        "repo_id": CDD_REPO,
        "revision": revision,
        "rights": rights.to_dict(),
        "clip_keys": clip_keys,
        "parts": list(parts),
        "sha256": hashes,
    }
    with NamedTemporaryFile(dir=root, mode="w", delete=False) as out:
        json.dump(manifest, out, sort_keys=True, indent=2)
    Path(out.name).replace(root / "manifest.json")
    return manifest


def _read_members(path: Path, wanted: set[str]) -> dict:
    """Read selected WebDataset fields only. Never extract members to disk."""
    result = {}
    with tarfile.open(path, mode="r|*") as archive:
        for member in archive:
            if not member.isfile() or "/" in member.name or "\\" in member.name:
                raise ValueError("unexpected CDD TAR entry")
            field = member.name.removeprefix(path.stem + ".")
            if field not in wanted:
                continue
            if field in result or member.size > 64 * 1024**2:
                raise ValueError(f"duplicate or oversized TAR field {field}")
            data = archive.extractfile(member).read()
            if field.endswith(".npy"):
                array = np.load(io.BytesIO(data), allow_pickle=False)
                if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                    raise ValueError(f"invalid numeric field {field}")
                result[field] = array.astype(np.float64)
            else:
                result[field] = json.loads(data)
    return result


def _map_elements(part: str, document: dict) -> Iterable[dict]:
    for group, label in enumerate(document["labels"]):
        shape = label["labelData"]["shape3d"]
        if shape.get("unit", "METRIC") != "METRIC":
            raise ValueError("non-metric map")
        if part == "3d_lanes":
            lines = shape["polylines3d"]["polylines"]
        elif part in ("3d_traffic_signs", "3d_traffic_lights"):
            lines = [shape["cuboid3d"]]
        else:
            lines = [shape["polyline3d"]]
        for line in lines:
            yield {"type": part, "group": group, "vertices": line["vertices"]}


def _scale_intrinsics(values, width, height):
    fx, fy, cx, cy, w, h = values
    if w <= 0 or h <= 0:
        raise ValueError("invalid source image size")
    sx, sy = width / w, height / h
    return {"fx": fx * sx, "fy": fy * sy, "cx": (cx + 0.5) * sx - 0.5, "cy": (cy + 0.5) * sy - 0.5}


def ingest_cdd_clip(
    root: str | Path,
    clip_key: str,
    *,
    sample_hz: int = 10,
    frame_count: int = 24,
    start_frame: int = 0,
    camera_ids: tuple[str, ...] = FRONT_CAMERAS,
    width: int = 960,
    height: int = 540,
    split: str = "train",
) -> SequenceRecord:
    """Ingest one manifest-backed window. Local time starts at frame zero of the window."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rights = cdd_rights(manifest["revision"])
    parts = manifest["parts"]
    if (
        manifest["repo_id"] != CDD_REPO
        or manifest["rights"] != rights.to_dict()
        or clip_key not in manifest["clip_keys"]
        or not re.fullmatch("[a-zA-Z0-9_-]+", clip_key)
        or len(set(parts)) != len(parts)
        or not set(CORE_PARTS) <= set(parts) <= set(CORE_PARTS + MAP_PARTS)
    ):
        raise ValueError("invalid CDD provenance or unlisted clip")
    if (
        type(sample_hz) is not int
        or sample_hz <= 0
        or 30 % sample_hz
        or start_frame < 0
        or frame_count <= 0
        or not camera_ids
    ):
        raise ValueError("require a nonempty window and a positive integer divisor of 30 Hz")
    frames = [f"{start_frame + i * (30 // sample_hz):06d}" for i in range(frame_count)]
    fields = {
        "vehicle_pose": {f"{f}.vehicle_pose.npy" for f in frames},
        "pose": {f"{f}.pose.{cam}.npy" for f in frames for cam in camera_ids},
        "pinhole_intrinsic": {f"pinhole_intrinsic.{cam}.npy" for cam in camera_ids},
        "all_object_info": {f"{f}.all_object_info.json" for f in frames},
    }
    data, hashes, elements = {}, {}, []
    for part in parts:
        relative = f"{part}/{clip_key}.tar"
        path = root / relative
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("expected a regular local CDD file")
        hashes[relative] = manifest["sha256"][relative]
        _verify(path, hashes[relative])
        if part in fields:
            records = _read_members(path, fields[part])
            if missing := fields[part] - records.keys():
                raise ValueError(f"missing CDD field {min(missing)}")
            data.update(records)
        else:
            records = _read_members(path, {part + ".json", part[3:] + ".json"})
            if len(records) != 1:
                raise ValueError(f"missing or ambiguous map in {part}")
            elements.extend(_map_elements(part, next(iter(records.values()))))

    intrinsics = {
        cam: _scale_intrinsics(data[f"pinhole_intrinsic.{cam}.npy"], width, height)
        for cam in camera_ids
    }
    # Calibrate once. Subsequent measured camera poses must agree with the
    # same mount. Canonicalize only the derived solve for reproducible hashes.
    ego0 = data[f"{frames[0]}.vehicle_pose.npy"]
    mounts = {
        cam: np.round(np.linalg.solve(ego0, data[f"{frames[0]}.pose.{cam}.npy"]), 10) + 0.0
        for cam in camera_ids
    }
    cameras, tracks = [], []
    for i, frame in enumerate(frames):
        t = round(i * 1e9 / sample_hz)
        ego = data[f"{frame}.vehicle_pose.npy"]
        for cam in camera_ids:
            sensor = data[f"{frame}.pose.{cam}.npy"]
            cameras.append(
                SensorSample(
                    sensor_id=cam,
                    timestamp_ns=t,
                    clock_domain="sequence_ns",
                    camera_model="pinhole",
                    width=width,
                    height=height,
                    intrinsics=intrinsics[cam],
                    T_world_ego=ego,
                    T_ego_sensor=mounts[cam],
                    T_world_sensor=sensor,
                )
            )
        for key, obj in sorted(data[f"{frame}.all_object_info.json"].items()):
            tracks.append(
                TrackState(
                    track_id=key,
                    timestamp_ns=t,
                    category=obj["object_type"].lower(),
                    T_world_object=obj["object_to_world"],
                    lwh_m=obj["object_lwh"],
                    origin_convention="box_center",
                    is_moving=obj["object_is_moving"],
                    asset_ref=f"proxy/{key}",
                )
            )
    seq = SequenceRecord(
        schema_version=SCHEMA_VERSION,
        sequence_id=clip_key,
        parent_group=clip_key.partition("_")[0],
        split=split,
        world_frame="local_flu",
        time_base="sequence_ns",
        start_ns=0,
        end_ns=cameras[-1].timestamp_ns,
        cameras=cameras,
        tracks=tracks,
        map_elements=elements,
        rights=rights,
        lineage={
            "source_hz": 30,
            "sample_hz": sample_hz,
            "frame_count": frame_count,
            "start_frame": start_frame,
            "camera_ids": list(camera_ids),
            "sha256": hashes,
        },
    )
    seq = normalize_sequence(seq)
    qc = audit_sequence(seq)
    if not qc.passed:
        raise ValueError(f"failed CDD audit: {qc.errors}")
    return seq


def normalize_sequence(seq: SequenceRecord) -> SequenceRecord:
    """Rebase all world-space quantities on the first ego pose; keep no global offset."""
    start = next(s for s in seq.cameras if s.timestamp_ns == seq.start_ns)
    if np.allclose(start.T_world_ego, np.eye(4), rtol=0, atol=1e-12):
        return seq
    local = np.linalg.inv(start.T_world_ego)
    cameras = tuple(
        replace(s, T_world_ego=local @ s.T_world_ego, T_world_sensor=local @ s.T_world_sensor)
        for s in seq.cameras
    )
    tracks = tuple(replace(t, T_world_object=local @ t.T_world_object) for t in seq.tracks)
    elements = []
    for element in seq.map_elements:
        vertices = np.asarray(element["vertices"]) @ local[:3, :3].T + local[:3, 3]
        elements.append({**element, "vertices": vertices.tolist()})
    return replace(seq, cameras=cameras, tracks=tracks, map_elements=elements)


def audit_sequence(seq: SequenceRecord) -> SequenceQC:
    """Recheck samples, synchronization, shared ego motion and rigid camera mounts.

    Ground, collision and reprojection against reference labels require additional
    measurements. Their fields remain null until those checks have been run.
    """
    errors, missing, duplicate = [], 0, 0
    det_error = drift = 0.0
    # Check even records that were corrupted in memory after construction.
    try:
        errors, missing, duplicate = timeline_errors(seq)
        poses = np.asarray(
            [m for s in seq.cameras for m in (s.T_world_ego, s.T_ego_sensor, s.T_world_sensor)]
            + [t.T_world_object for t in seq.tracks],
            dtype=float,
        )
        if poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
            raise ValueError("invalid or non-finite transform")
        rotations = poses[:, :3, :3]
        det_error = float(np.max(np.abs(np.linalg.det(rotations) - 1)))
        if (
            det_error >= 1e-5
            or np.max(np.abs(poses[:, 3] - (0, 0, 0, 1))) >= 1e-5
            or np.max(np.abs(rotations.transpose(0, 2, 1) @ rotations - np.eye(3))) >= 1e-5
        ):
            errors.append("non-SE(3) pose")
        samples = poses[: 3 * len(seq.cameras)].reshape(-1, 3, 4, 4)
        egos, mounts, sensors = samples.transpose(1, 0, 2, 3)
        by_time, by_id = {}, {}
        calibration = {}
        for i, sample in enumerate(seq.cameras):
            by_time.setdefault(sample.timestamp_ns, egos[i])
            by_id.setdefault(sample.sensor_id, mounts[i])
            k = (sample.intrinsics, sample.camera_model, sample.width, sample.height)
            if calibration.setdefault(sample.sensor_id, k) != k:
                errors.append("changing calibration")
        if not np.allclose(
            by_time.get(seq.start_ns, np.zeros((4, 4))), np.eye(4), atol=1e-5, rtol=0
        ):
            errors.append("origin is not local to first ego")
        reference = np.stack([by_time[s.timestamp_ns] for s in seq.cameras])
        rigid = np.stack([by_id[s.sensor_id] for s in seq.cameras])
        for delta in (egos - reference, mounts - rigid, egos @ mounts - sensors):
            drift = max(drift, float(np.max(np.linalg.norm(delta[:, :3, 3], axis=1))))
            if np.max(np.abs(delta[:, :3, :3])) >= 1e-5 or drift >= 1e-5:
                errors.append("inconsistent ego or camera poses")
        if any(
            s.sensor_id in FRONT_CAMERAS and (m[2, 1] >= 0 or m[0, 2] <= 0)
            for s, m in zip(seq.cameras, mounts)
        ):
            errors.append("front camera is not OpenCV right/down/forward")
        # Revalidate scalar bounds, finite JSON and dimensions, including nested values.
        if not errors:
            SequenceRecord.from_dict(seq.to_dict())
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        errors.append(str(exc).splitlines()[0])
    return SequenceQC(
        passed=not errors,
        max_rot_det_err=det_error,
        max_pose_drift_m=drift,
        missing_frames=missing,
        duplicate_keys=duplicate,
        errors=tuple(dict.fromkeys(errors)),
    )


_VEHICLES = {
    "automobile",
    "car",
    "vehicle",
    "truck",
    "heavy_truck",
    "bus",
    "trolley_bus",
    "trailer",
    "other_vehicle",
    "van",
    "suv",
}
_VRUS = {"rider", "person", "pedestrian", "cyclist", "bicycle", "motorcyclist", "stroller", "vru"}
_STAGES = (
    "category",
    "coexistence",
    "depth",
    "clipped_size",
    "depth_separation",
    "iou",
    "consecutive",
    "clip_cap",
)


def _make_pair(
    seq: SequenceRecord,
    occluder: TrackState,
    target_id: str,
    cameras: tuple[str, ...],
    times: tuple[int, ...],
    delta: float,
    digest: str,
) -> InterventionPair:
    """Proxy A and B share a bottom anchor, so the new roof never moves the footprint."""
    length, width, height = occluder.lwh_m
    base = AssetBinding(
        asset_ref=occluder.asset_ref or f"proxy/{occluder.track_id}",
        revision="1",
        representation="proxy",
        dimensions_m=occluder.lwh_m,
        forward_axis="+X",
        anchor_convention="bottom_center",
        unit_scale=1.0,
        transform_4x4=np.eye(4),
        rights=seq.rights,
    )
    variant = replace(
        base,
        asset_ref=f"{base.asset_ref}/plus-{delta:.1f}m",
        dimensions_m=(length, width, height + delta),
    )
    key = json.dumps([digest, occluder.track_id, target_id, cameras, times, delta])
    return InterventionPair(
        pair_id=hashlib.sha256(key.encode()).hexdigest()[:24],
        sequence_id=seq.sequence_id,
        parent_group=seq.parent_group,
        target_track_id=target_id,
        occluder_track_id=occluder.track_id,
        camera_ids=cameras,
        window_timestamps_ns=times,
        base_binding=base,
        variant_binding=variant,
        height_delta_m=delta,
        frozen_digest=digest,
        status="candidate",
        reject_reason=None,
        rights=seq.rights,
    )


def _project_frame(
    camera: SensorSample,
    states: dict[int, TrackState],
    stage: np.ndarray,
    hits: dict,
    min_size_px: int,
    min_iou: float,
    min_separation_m: float,
):
    """Advance only the best stage reached by each ordered pair across all views."""
    vehicles, targets, boxes = [], [], {}
    for idx, state in states.items():
        uv, z = project_box_corners_opencv(state, camera)
        if z.min() < 1 or z.max() > 60 or not np.isfinite(uv).all():
            continue
        targets.append(idx)
        if state.category.lower() in _VEHICLES:
            vehicles.append(idx)
        # Pixel centres are integers. Image edges lie at -0.5 and size-0.5.
        lo = np.maximum(uv.min(axis=0), -0.5)
        hi = np.minimum(uv.max(axis=0), (camera.width - 0.5, camera.height - 0.5))
        w, h = hi - lo
        if min(w, h) >= min_size_px:
            boxes[idx] = (*lo, *hi, w * h, z.mean())
    indices = np.ix_(vehicles, targets)
    stage[indices] = np.maximum(stage[indices], 3)
    for i in vehicles:
        if i not in boxes:
            continue
        x0, y0, x1, y1, area, depth = boxes[i]
        for j, (u0, v0, u1, v1, other_area, other_depth) in boxes.items():
            if i == j:
                continue
            if other_depth - depth <= min_separation_m:
                stage[i, j] = max(stage[i, j], 4)
                continue
            overlap = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
            iou = overlap / (area + other_area - overlap)
            if iou < min_iou:
                stage[i, j] = max(stage[i, j], 5)
                continue
            stage[i, j] = 6
            hits[i, j, camera.sensor_id].append((camera.timestamp_ns, float(iou)))


def _mine_clip(seq, cap, min_size_px, min_iou, min_separation_m, min_consecutive):
    ids = sorted({s.track_id for s in seq.tracks})
    n = len(ids)
    stats = {
        "ordered_pairs": n * (n - 1),
        "rejected_qc": 0,
        "rejected_rights": 0,
        **{f"rejected_{name}": 0 for name in _STAGES},
        "accepted": 0,
    }
    if not seq.rights.export_allowed or not audit_sequence(seq).passed:
        key = "rejected_qc" if seq.rights.export_allowed else "rejected_rights"
        stats[key] = stats["ordered_pairs"]
        return [], stats

    index = {name: i for i, name in enumerate(ids)}
    frames = defaultdict(dict)
    vehicles, targets = set(), set()
    for state in seq.tracks:
        i = index[state.track_id]
        category = state.category.lower()
        if category in _VEHICLES:
            vehicles.add(i)
        if category in _VEHICLES or category in _VRUS:
            targets.add(i)
            if state.validity:
                frames[state.timestamp_ns][i] = state

    # 0 = fails class gate. Each successive value passes one more test.
    stage = np.zeros((n, n), dtype=np.uint8)
    stage[np.ix_(list(vehicles), list(targets))] = 1
    for states in frames.values():
        occluders = [i for i, t in states.items() if t.category.lower() in _VEHICLES]
        stage[np.ix_(occluders, list(states))] = 2
    hits = defaultdict(list)
    for camera in seq.cameras:
        if camera.camera_model == "pinhole":
            _project_frame(
                camera,
                frames[camera.timestamp_ns],
                stage,
                hits,
                min_size_px,
                min_iou,
                min_separation_m,
            )

    times = sorted({s.timestamp_ns for s in seq.cameras})
    position = {time: i for i, time in enumerate(times)}
    # Duration first, then mean IoU. Never join runs from different cameras.
    best = {}
    for (i, j, camera), samples in hits.items():
        run, total = [], 0.0
        for time_ns, iou in samples:
            if run and position[time_ns] != position[run[-1]] + 1:
                run, total = [], 0.0
            run.append(time_ns)
            total += iou
            if len(run) >= min_consecutive:
                score = (len(run), total / len(run), camera, tuple(run))
                if (i, j) not in best or score > best[i, j]:
                    best[i, j] = score
                stage[i, j] = 7
    pairs = []
    if best:
        digest = hashlib.sha256(seq.to_jsonl().encode()).hexdigest()
        for rank, ((i, j), (_, _, camera, window)) in enumerate(
            sorted(best.items(), key=lambda item: item[1], reverse=True)[:cap]
        ):
            pairs.append(
                _make_pair(
                    seq,
                    frames[window[0]][i],
                    ids[j],
                    (camera,),
                    window,
                    (0.4, 0.8)[rank % 2],
                    digest,
                )
            )
            stage[i, j] = 8
    counts = np.bincount(stage[~np.eye(n, dtype=bool)], minlength=9)
    for i, name in enumerate(_STAGES):
        stats[f"rejected_{name}"] = int(counts[i])
    stats["accepted"] = len(pairs)
    return pairs, stats


def mine_occlusion_pairs(
    sequences: Iterable[SequenceRecord],
    max_pairs_per_clip: int = 4,
    *,
    min_size_px: int = 16,
    min_iou: float = 0.1,
    min_separation_m: float = 3.0,
    min_consecutive: int = 3,
    funnel: dict | None = None,
) -> list[InterventionPair]:
    """Screen pinhole boxes, reporting exactly one outcome per ordered ID pair.

    All eight depths must be in [1,60] m. The separation test uses box centre
    depths. Both clipped dimensions must pass the size threshold. A candidate
    carries the longest uninterrupted qualifying interval in a single camera.
    Supply a mutable `funnel` for totals and per-clip counts.
    """
    if (
        max_pairs_per_clip < 0
        or min_size_px <= 0
        or not 0 < min_iou <= 1
        or not 0 <= min_separation_m < 60
        or min_consecutive < 1
    ):
        raise ValueError("invalid mining threshold")
    result, per_clip, totals = [], {}, Counter()
    for seq in sequences:
        if seq.sequence_id in per_clip:
            raise ValueError("duplicate clip would bypass the per-clip cap")
        pairs, stats = _mine_clip(
            seq, max_pairs_per_clip, min_size_px, min_iou, min_separation_m, min_consecutive
        )
        result.extend(pairs)
        per_clip[seq.sequence_id] = stats
        totals.update(stats)
    if funnel is not None:
        funnel.update(totals=dict(totals), per_clip=per_clip)
    return result
