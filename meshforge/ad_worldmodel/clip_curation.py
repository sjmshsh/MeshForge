"""Streaming quality checks and drive-isolated sampling of metric driving clips.

Use the same local FLU / OpenCV conventions as :mod:`meshforge.sequence`.
Only one sequence and its current RGB frame need to be resident. The batch
index and recipe retain O(N) compact summaries, never images or track arrays.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations, product

import numpy as np

from meshforge.sequence.contracts import (
    SensorSample,
    SequenceRecord,
    TrackState,
    timeline_errors,
    validate_se3_matrix,
)
from meshforge.streaming import ANNVectorDeduplicator, NodeHealthGuard

RGBFrames = Iterable[tuple[str, int, np.ndarray]]
Stratum = tuple[str, str, str, str]
_CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))


@dataclass(frozen=True)
class MotionProfile:
    displacement_m: float
    distance_m: float
    mean_speed_mps: float
    peak_speed_mps: float
    static_stop_ratio: float
    dynamic_actor_count: int
    mean_nearby_actors: float
    mean_relative_speed_mps: float
    cut_ins: int
    overtakes: int
    interaction_score: float
    mean_abs_curvature: float
    curvature_entropy: float
    speed_entropy: float
    motion_entropy_tier: str
    interaction_density: str
    road_curvature: str
    frozen: bool


def _entropy(values: np.ndarray, bins: Sequence[float]) -> float:
    counts = np.bincount(np.digitize(values, bins))
    if not counts.sum():
        return 0.0
    p = counts[counts > 0] / counts.sum()
    return float(-p @ np.log2(p) / math.log2(len(bins) + 1))


class MotionEntropyProfiler:
    """Use measured motion, including actors moving while the ego is stopped.

    Speed is planar. Curvature is a trajectory proxy for the road, in radians
    per metre. Ignore turns in place. Events count distinct tracks entering
    the forward corridor or passing the ego in an adjacent lane.
    """

    def profile(self, clip: SequenceRecord) -> MotionProfile:
        poses = {}
        for sample in clip.cameras:
            poses.setdefault(sample.timestamp_ns, sample.T_world_ego)
        times = sorted(poses)
        ego = np.asarray([poses[t] for t in times])
        dt = np.diff(times) * 1e-9
        steps = np.linalg.norm(np.diff(ego[:, :2, 3], axis=0), axis=1)
        speeds = steps / dt
        distance = float(steps.sum())
        mean = distance / dt.sum() if len(dt) else 0.0
        stop = float(dt[speeds < 0.3].sum() / dt.sum()) if len(dt) else 0.0
        yaw = np.unwrap(np.arctan2(ego[:, 1, 0], ego[:, 0, 0]))
        moving = speeds >= 0.3
        curvature = np.diff(yaw)[moving] / steps[moving]
        bend = float(np.mean(np.abs(curvature))) if len(curvature) else 0.0
        speed_h = _entropy(speeds, (0.3, 2, 5, 10, 15, 25))
        curve_h = _entropy(curvature, (-0.02, -0.003, 0.003, 0.02))

        lookup = dict(zip(times, ego))
        last = {}
        dynamic, cut_ins, passes = set(), set(), set()
        nearby = 0
        relative = 0.0
        max_actor_speed = 0.0
        for track in clip.tracks:
            t, key = track.timestamp_ns, track.track_id
            if not track.validity or t not in lookup:
                continue
            pose = lookup[t]
            p = np.asarray(track.T_world_object)[:3, 3]
            x, y, _ = pose[:3, :3].T @ (p - pose[:3, 3])
            old = last.get(key)
            last[key] = t, p, x, y
            if old is None or t <= old[0]:
                continue
            before, prev, px, py = old
            seconds = (t - before) * 1e-9
            delta = p[:2] - prev[:2]
            speed = math.hypot(*delta) / seconds
            max_actor_speed = max(max_actor_speed, speed)
            if speed < 0.5:
                continue
            dynamic.add(key)
            if abs(x) > 40 or abs(y) > 8:
                continue
            nearby += 1
            rel = delta - (pose[:2, 3] - lookup[before][:2, 3])
            relative += math.hypot(*rel) / seconds
            if 0 < x <= 40 and abs(py) > 1.8 >= abs(y):
                cut_ins.add(key)
            if (px < 0 <= x or x < 0 <= px) and 1.8 <= abs(y) <= 6:
                passes.add(key)
        density = nearby / max(1, len(dt))
        rel_mean = relative / max(1, nearby)
        score = min(1.0, density / 8 + min(rel_mean / 40, 0.3) + 0.4 * (len(cut_ins) + len(passes)))
        if stop >= 0.9 and density < 0.2 and not cut_ins and not passes:
            tier = "low"
        elif score >= 0.5 or speed_h + curve_h >= 0.8:
            tier = "high"
        else:
            tier = "medium"
        return MotionProfile(
            displacement_m=float(np.linalg.norm(ego[-1, :2, 3] - ego[0, :2, 3])),
            distance_m=distance,
            mean_speed_mps=float(mean),
            peak_speed_mps=float(speeds.max(initial=0)),
            static_stop_ratio=stop,
            dynamic_actor_count=len(dynamic),
            mean_nearby_actors=density,
            mean_relative_speed_mps=rel_mean,
            cut_ins=len(cut_ins),
            overtakes=len(passes),
            interaction_score=score,
            mean_abs_curvature=bend,
            curvature_entropy=curve_h,
            speed_entropy=speed_h,
            motion_entropy_tier=tier,
            interaction_density="dense" if density >= 3 else "sparse" if nearby else "none",
            road_curvature="turn" if bend >= 0.02 else "curve" if bend >= 0.003 else "straight",
            frozen=bool(len(dt) and speeds.max() < 1e-4 and max_actor_speed < 1e-4),
        )


@dataclass(frozen=True)
class VisualQuality:
    frames: int
    sharpness: float
    mean_luminance: float
    overexposed_ratio: float
    underexposed_ratio: float
    max_luminance_jump: float
    flicker_ratio: float
    black_frames: int
    frozen_frames: int
    lighting_bucket: str
    embedding: tuple[float, ...]
    issues: tuple[str, ...]


def audit_visual_frames(
    frames: RGBFrames, *, embed_rgb: Callable[[np.ndarray], np.ndarray] | None = None
) -> VisualQuality:
    """Consume (camera, ns, uint8 HWC RGB) once, in order per camera.

    Clip at luma >245 and <10. Freeze counts exact repeats within a view.
    Require a majority of the thumbnail to shift in the same direction
    for a mean luminance jump to be considered an exposure change.
    The default appearance descriptor is pooled RGB on a 4x4 grid. Supply a
    local encoder returning a 1-D feature (e.g. a DINOv2 CLS token) instead.
    No encoder, network access or frame cache is required by default.
    """
    from PIL import Image

    last = {}
    jump = sharp = bright = dark = lum = 0.0
    black = frozen = jumps = n = 0
    total = None
    for camera, timestamp, rgb in frames:
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 3:
            raise ValueError("expected uint8 HWC RGB with dimensions >= 3")
        n += 1
        image = Image.fromarray(rgb)
        luminance = image.convert("L")
        y = np.asarray(luminance, dtype=np.float32)
        center = y[1:-1, 1:-1]
        lap = y[2:, 1:-1] + y[:-2, 1:-1] + y[1:-1, 2:] + y[1:-1, :-2] - 4 * center
        sharp += float(lap.var())
        bright += float((y > 245).mean())
        dark += float((y < 10).mean())
        mean = float(y.mean())
        lum += mean
        black += int(y.max() < 10)
        digest = hashlib.blake2b(np.ascontiguousarray(rgb), digest_size=16).digest()
        thumb = np.asarray(luminance.resize((16, 16)), dtype=np.int16)
        if camera in last:
            prev, level, key, previous = last[camera]
            if timestamp <= prev:
                raise ValueError("RGB timestamps must increase within each view")
            delta = abs(mean - level)
            jump = max(jump, delta)
            if delta > 35:
                change = (thumb - previous) * np.sign(mean - level)
                jumps += int((change > 15).mean() > 0.5)
            frozen += int(key == (rgb.shape, digest))
        last[camera] = timestamp, mean, (rgb.shape, digest), thumb
        vector = np.asarray(
            embed_rgb(rgb) if embed_rgb else np.asarray(image.resize((4, 4))).ravel(), dtype=float
        )
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("invalid visual embedding")
        if total is None:
            total = np.zeros_like(vector)
        if vector.shape != total.shape:
            raise ValueError("inconsistent visual embedding dimensions")
        total += vector / max(1e-12, np.linalg.norm(vector))
    if not n:
        raise ValueError("empty RGB stream")
    lum /= n
    comparisons = max(n - len(last), 1)
    issues = {
        "black": black > 0,
        "frozen": frozen / comparisons >= 0.5,
        "blur": sharp / n < 12,
        "overexposure": bright / n > 0.15,
        "underexposure": dark / n > 0.6,
        "flicker": jumps > 0,
    }
    return VisualQuality(
        frames=n,
        sharpness=sharp / n,
        mean_luminance=lum,
        overexposed_ratio=bright / n,
        underexposed_ratio=dark / n,
        max_luminance_jump=jump,
        flicker_ratio=jumps / comparisons,
        black_frames=black,
        frozen_frames=frozen,
        lighting_bucket="dark" if lum < 65 else "bright" if lum > 165 else "day",
        embedding=tuple((total / max(1e-12, np.linalg.norm(total))).tolist()),
        issues=tuple(k for k, failed in issues.items() if failed),
    )


@dataclass(frozen=True)
class LandmarkFrame:
    """Synchronized world XYZ (N,3) and independently measured pixels (N,2).

    Pixel rows follow the same landmark order. Use NaN for missing points.
    """

    points_world: np.ndarray
    pixels: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class CalibrationAudit:
    max_orthogonality_error: float
    max_rotation_deg: float
    max_translation_m: float
    max_skew_ns: int
    missing_frames: int
    dropped_frame_ratio: float
    overlap_points: int
    max_pair_p95_px: float | None
    issues: tuple[str, ...]


def _project(xyz: np.ndarray, camera: SensorSample) -> np.ndarray:
    k = camera.intrinsics
    z = xyz[:, 2:3]
    xy = xyz[:, :2] / np.where(z > 0, z, np.nan)
    return xy * (k["fx"], k["fy"]) + (k["cx"], k["cy"])


def _points(tracks: list[TrackState], landmarks: np.ndarray) -> np.ndarray:
    if not tracks:
        return landmarks
    sizes = np.asarray([t.lwh_m for t in tracks])
    corners = _CORNERS * sizes[:, None, :]
    bottom = np.asarray([t.origin_convention == "bottom_center" for t in tracks])
    corners[bottom, :, 2] += 0.5 * sizes[bottom, 2:3]
    objects = np.asarray([t.T_world_object for t in tracks])
    corners = corners @ objects[:, :3, :3].transpose(0, 2, 1) + objects[:, None, :3, 3]
    return np.vstack((landmarks, corners.reshape(-1, 3)))


def _overlap(
    clip: SequenceRecord,
    frames: dict[int, dict[str, SensorSample]],
    mounts: dict[str, np.ndarray],
    observations: Mapping[int, LandmarkFrame] | None,
) -> tuple[int, float | None]:
    # Depth transfer is stronger than a point-to-epipolar-line distance here:
    # a horizontal calibration error can lie exactly along an epipolar line.
    tracks = defaultdict(list)
    landmarks = np.empty((0, 3))
    if observations is None:
        for track in clip.tracks:
            if track.validity:
                tracks[track.timestamp_ns].append(track)
        if clip.map_elements:
            vertices = np.vstack([e["vertices"] for e in clip.map_elements])
            landmarks = vertices[:: max(1, math.ceil(len(vertices) / 256))]
    relative = {
        (a, b): np.linalg.solve(mounts[b], mounts[a]) for a in mounts for b in mounts if a != b
    }
    count, worst = 0, None
    for t, samples in frames.items():
        if observations is not None:
            if t not in observations:
                continue
            measured = observations[t]
            points = np.asarray(measured.points_world, dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError("expected finite world XYZ")
        else:
            points = _points(tracks[t], landmarks)
        if not len(points):
            continue
        coords, pixels, visible = {}, {}, {}
        for name, cam in samples.items():
            if observations is not None and name not in measured.pixels:
                continue
            sensor = np.asarray(cam.T_world_sensor)
            xyz = (points - sensor[:3, 3]) @ sensor[:3, :3]
            uv = (
                np.asarray(measured.pixels[name], dtype=float)
                if observations is not None
                else _project(xyz, cam)
            )
            if uv.shape != (len(points), 2):
                raise ValueError("expected one pixel pair per landmark")
            coords[name], pixels[name] = xyz, uv
            visible[name] = (
                (xyz[:, 2] > 0.1)
                & (uv[:, 0] >= -0.5)
                & (uv[:, 0] < cam.width - 0.5)
                & (uv[:, 1] >= -0.5)
                & (uv[:, 1] < cam.height - 0.5)
            )
        for a, b in combinations(coords, 2):
            shared = visible[a] & visible[b]
            if not shared.any():
                continue
            count += int(shared.sum())
            errors = []
            for source, dest in ((a, b), (b, a)):
                delta = relative[source, dest]
                projected = coords[source][shared] @ delta[:3, :3].T + delta[:3, 3]
                camera = samples[dest]
                residual = _project(projected, camera) - pixels[dest][shared]
                err = np.linalg.norm(residual, axis=1)
                errors.append(
                    np.where(np.isfinite(err), err, math.hypot(camera.width, camera.height))
                )
            # Take the worst synchronized pair, so even brief drift is detectable.
            pair = np.maximum(*errors)
            p95 = math.ceil(0.95 * len(pair)) - 1
            worst = max(worst or 0.0, float(np.partition(pair, p95)[p95]))
    return count, worst


def _calibration(
    clip: SequenceRecord,
    reference_rig: Mapping[str, np.ndarray] | None,
    observations: Mapping[int, LandmarkFrame] | None,
    tolerance_px: float,
) -> CalibrationAudit:
    issues = []
    problems, missing, _ = timeline_errors(clip)
    if problems:
        issues.append("timestamp_desync")
    frames = defaultdict(dict)
    streams = defaultdict(list)
    first = {}
    mounts = {}
    for cam in clip.cameras:
        name = cam.sensor_id
        streams[name].append(cam.timestamp_ns)
        frames[cam.timestamp_ns][name] = cam
        initial = first.setdefault(name, cam)
        if name not in mounts:
            mount = initial.T_ego_sensor if reference_rig is None else reference_rig[name]
            if reference_rig is not None:
                validate_se3_matrix(mount)
            mounts[name] = np.asarray(mount)
        if (cam.intrinsics, cam.width, cam.height) != (
            initial.intrinsics,
            initial.width,
            initial.height,
        ):
            issues.append("intrinsic_drift")
        if cam.camera_model != "pinhole" or any(cam.intrinsics.get("distortion", ())):
            issues.append("unrectified_camera")
    if len(streams) < 2:
        issues.append("insufficient_views")
    if len(frames) < 2:
        issues.append("insufficient_frames")
    grid = clip.lineage.get("frame_count", len(frames))
    sensors = set(streams).union(clip.lineage.get("camera_ids", ()))
    if not missing and "sample_hz" not in clip.lineage and len(frames) > 2:
        intervals = np.diff(sorted(frames))
        gaps = int(np.maximum(np.rint(intervals / np.median(intervals)) - 1, 0).sum())
        if gaps:
            issues.append("timestamp_desync")
            missing += gaps * len(sensors)
            grid = len(frames) + gaps
    skew = max((max(row) - min(row) for row in zip(*streams.values())), default=0)
    matrices = np.asarray(
        [(s.T_world_ego, s.T_ego_sensor, s.T_world_sensor) for s in clip.cameras], dtype=float
    )
    r = matrices[..., :3, :3]
    if not np.isfinite(matrices).all():
        raise ValueError("non-finite camera pose")
    ortho = float(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3)).max())
    if (
        ortho >= 1e-5
        or np.abs(np.linalg.det(r) - 1).max() >= 1e-5
        or np.abs(matrices[..., 3, :] - (0, 0, 0, 1)).max() >= 1e-5
    ):
        issues.append("non_se3")
    ego, rig, sensor = matrices.transpose(1, 0, 2, 3)
    reference = np.stack([mounts[s.sensor_id] for s in clip.cameras])
    common = np.stack(
        [next(iter(frames[s.timestamp_ns].values())).T_world_ego for s in clip.cameras]
    )
    if not np.allclose(common, ego, rtol=0, atol=1e-5):
        issues.append("inconsistent_ego")
    rotation = translation = 0.0
    for actual, expected in ((rig, reference), (sensor, ego @ rig)):
        relative = actual[:, :3, :3].transpose(0, 2, 1) @ expected[:, :3, :3]
        cos = (np.trace(relative, axis1=1, axis2=2) - 1) * 0.5
        skew_part = relative - relative.transpose(0, 2, 1)
        sin = np.linalg.norm(skew_part, axis=(1, 2)) / math.sqrt(8)
        rotation = max(rotation, math.degrees(np.arctan2(sin, cos).max()))
        delta = actual[:, :3, 3] - expected[:, :3, 3]
        translation = max(translation, float(np.linalg.norm(delta, axis=1).max()))
    if rotation > 1 or translation > 0.05:
        issues.append("extrinsic_drift")
    count, error = 0, None
    if "non_se3" not in issues and "unrectified_camera" not in issues:
        count, error = _overlap(clip, frames, mounts, observations)
        if error is None:
            issues.append("no_overlap")
        elif error > tolerance_px:
            issues.append("reprojection")
    return CalibrationAudit(
        ortho,
        rotation,
        translation,
        skew,
        missing,
        missing / (grid * len(sensors)),
        count,
        error,
        tuple(dict.fromkeys(issues)),
    )


@dataclass(frozen=True)
class ClipAudit:
    clip_id: str
    parent_group: str
    start_ns: int
    end_ns: int
    export_allowed: bool
    calibration: CalibrationAudit
    motion: MotionProfile
    visual: VisualQuality | None
    half_signatures: tuple[tuple[float, ...], ...] = ()

    @property
    def issues(self) -> tuple[str, ...]:
        return (
            self.calibration.issues
            + (("static_stop_freeze",) if self.motion.frozen else ())
            + (self.visual.issues if self.visual else ())
        )

    @property
    def passed(self) -> bool:
        return not self.issues

    @property
    def stratum(self) -> Stratum:
        m = self.motion
        return (
            m.motion_entropy_tier,
            m.interaction_density,
            m.road_curvature,
            self.visual.lighting_bucket if self.visual else "unknown",
        )


def _half_signatures(clip: SequenceRecord) -> tuple[tuple[float, ...], ...]:
    """Compare a prefix against a suffix even after a world-origin reset.

    Four time samples per half, four nearest actors per sample. No absolute
    location, timestamp, camera name or track identity enters the descriptor.
    Skip empty and very short halves, which provide little evidence.
    """
    poses = {s.timestamp_ns: s.T_world_ego for s in clip.cameras}
    times = sorted(poses)
    half = len(times) // 2
    if half < 4:
        return ()
    offsets = np.linspace(0, half - 1, 4, dtype=int)
    halves = [[times[start + i] for i in offsets] for start in (0, len(times) - half)]
    samples = {t: [] for part in halves for t in part}
    for track in clip.tracks:
        t = track.timestamp_ns
        if not track.validity or t not in samples:
            continue
        ego = np.asarray(poses[t])
        p = np.asarray(track.T_world_object)[:3, 3]
        x, y, _ = ego[:3, :3].T @ (p - ego[:3, 3])
        length, width, height = track.lwh_m
        samples[t].append((math.hypot(x, y), x / 40, y / 20, length / 8, width / 4, height / 4))
    descriptors = []
    for part in halves:
        if sum(bool(samples[t]) for t in part) < 2:
            continue
        values = np.zeros((4, 4, 5))
        for i, t in enumerate(part):
            for j, actor in enumerate(nsmallest(4, samples[t])):
                values[i, j] = actor[1:]
        descriptors.append(tuple(values.ravel().tolist()))
    return tuple(descriptors)


def audit_multiview_clip(
    clip: SequenceRecord,
    *,
    rgb_frames: RGBFrames | None = None,
    embed_rgb: Callable[[np.ndarray], np.ndarray] | None = None,
    reference_rig: Mapping[str, np.ndarray] | None = None,
    observations: Mapping[int, LandmarkFrame] | None = None,
    tolerance_px: float = 2.0,
    drive_start_ns: int | None = None,
    clip_id: str | None = None,
) -> ClipAudit:
    """Audit rectified camera streams and return a compact summary.

    By default, observed pixels come from recorded world-to-camera geometry
    and transfer uses each camera's first mount. This detects changes, not
    constant common biases. Supply an independent reference rig (camera to
    ego) or measured pixels for absolute calibration checks.

    Windows use half-open drive time. For rebased sequences pass the original
    window start on the parent drive, or set lineage.drive_start_ns. Otherwise
    start_frame/source_hz, then the sequence clock, provides the time origin.
    Use distinct clip IDs for multiple windows from the same sequence.
    """
    if not math.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("expected positive pixel tolerance")
    lineage = clip.lineage
    if drive_start_ns is None:
        drive_start_ns = lineage.get("drive_start_ns")
    if drive_start_ns is None:
        drive_start_ns = (
            round(lineage["start_frame"] * 1e9 / lineage["source_hz"])
            if "start_frame" in lineage and "source_hz" in lineage
            else clip.start_ns
        )
    if type(drive_start_ns) is not int or drive_start_ns < 0:
        raise ValueError("expected nonnegative drive start in ns")
    calibration = _calibration(clip, reference_rig, observations, tolerance_px)
    motion = MotionEntropyProfiler().profile(clip)
    visual = (
        audit_visual_frames(rgb_frames, embed_rgb=embed_rgb) if rgb_frames is not None else None
    )
    if "sample_hz" in lineage:
        hz = lineage["sample_hz"]
        n = lineage.get("frame_count", round((clip.end_ns - clip.start_ns) * hz / 1e9) + 1)
        duration = round(n * 1e9 / hz)
    else:
        times = sorted({s.timestamp_ns for s in clip.cameras})
        period = round(np.median(np.diff(times))) if len(times) > 1 else 1
        duration = clip.end_ns - clip.start_ns + period
    return ClipAudit(
        clip_id or clip.sequence_id,
        clip.parent_group,
        drive_start_ns,
        drive_start_ns + duration,
        clip.rights.export_allowed,
        calibration,
        motion,
        visual,
        _half_signatures(clip),
    )


def stream_clip_audits(
    clips: Iterable[SequenceRecord],
    *,
    rgb_loader: Callable[[SequenceRecord], RGBFrames] | None = None,
    embed_rgb: Callable[[np.ndarray], np.ndarray] | None = None,
    guard: NodeHealthGuard | None = None,
) -> Iterator[ClipAudit]:
    """Yield one summary at a time. No frame or sequence history is retained."""
    iterator = iter(clips)
    while True:
        if guard is not None:
            guard.poll()
        clip = next(iterator, None)
        if clip is None:
            return
        yield audit_multiview_clip(
            clip, rgb_frames=rgb_loader(clip) if rgb_loader else None, embed_rgb=embed_rgb
        )
        del clip


def clip_signature(audit: ClipAudit) -> np.ndarray:
    """Fixed-scale kinematics and interactions, plus an optional appearance vector."""
    m, v = audit.motion, audit.visual
    signature = np.array(
        [
            0.25,
            m.displacement_m / 100,
            m.distance_m / 100,
            m.mean_speed_mps / 15,
            m.peak_speed_mps / 25,
            m.static_stop_ratio,
            m.speed_entropy,
            m.mean_abs_curvature * 25,
            m.curvature_entropy,
            math.log1p(m.dynamic_actor_count) / 4,
            m.mean_nearby_actors / 6,
            m.mean_relative_speed_mps / 15,
            m.cut_ins / 3,
            m.overtakes / 3,
            m.interaction_score,
        ],
        dtype=np.float32,
    )
    signature /= np.linalg.norm(signature)
    if v:
        visual = np.array(
            [
                v.mean_luminance / 255,
                math.log1p(v.sharpness) / 12,
                v.overexposed_ratio,
                v.underexposed_ratio,
                *v.embedding,
            ],
            dtype=np.float32,
        )
        signature = np.concatenate((signature, visual / max(1e-12, np.linalg.norm(visual))))
        signature /= np.linalg.norm(signature)
    return signature


def cluster_near_duplicates(
    audits: Sequence[ClipAudit],
    *,
    cosine_threshold: float = 0.9995,
    guard: NodeHealthGuard | None = None,
) -> tuple[int, ...]:
    """Union verified ANN neighbors and all intersecting intervals per drive.

    O(N log N) for fixed embedding width and LSH parameters. Appearance
    streams must use one encoder. A second index compares actor geometry
    across half-windows, even across drive aliases. Retrieval is approximate, but
    the sorted interval sweep is exact even when the signatures differ.
    Overlap chains are conservatively treated as a single component.
    """
    search = ANNVectorDeduplicator(threshold=cosine_threshold, backend="lsh")
    if not audits:
        return ()
    vectors = [clip_signature(a) for a in audits]
    widths = {len(v) for a, v in zip(audits, vectors) if a.visual}
    if len(widths) > 1:
        raise ValueError("use one visual encoder per index")
    matrix = np.zeros((len(audits), max(map(len, vectors))), dtype=np.float32)
    for i, v in enumerate(vectors):
        matrix[i, : len(v)] = v
    parents = search.cluster(matrix, guard=guard).tolist()

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parents[max(a, b)] = min(a, b)

    halves = [(i, v) for i, a in enumerate(audits) for v in a.half_signatures]
    if halves:
        labels = search.cluster(np.asarray([v for _, v in halves], dtype=np.float32), guard=guard)
        for (i, _), label in zip(halves, labels):
            join(i, halves[label][0])

    order = sorted(range(len(audits)), key=lambda i: (audits[i].parent_group, audits[i].start_ns))
    frontier = order[0]
    for i in order[1:]:
        if audits[i].parent_group != audits[frontier].parent_group:
            frontier = i
            continue
        if audits[i].start_ns < audits[frontier].end_ns:
            join(i, frontier)
        if audits[i].end_ns > audits[frontier].end_ns:
            frontier = i
    return tuple(root(i) for i in range(len(audits)))


@dataclass(frozen=True)
class RecipeEntry:
    clip_id: str
    parent_group: str
    split: str
    stratum: Stratum


@dataclass(frozen=True)
class WorldModelRecipe:
    entries: tuple[RecipeEntry, ...]
    funnel: dict[str, int]
    strata: dict[Stratum, int]


def build_worldmodel_recipe(
    audits: Iterable[ClipAudit],
    *,
    max_per_drive: int,
    budget: int | None = None,
    validation_fraction: float = 0.2,
    cosine_threshold: float = 0.9995,
    guard: NodeHealthGuard | None = None,
) -> WorldModelRecipe:
    """Select round-robin across occupied strata, with one outcome per clip.

    Rights and QC precede indexing. Prefer interactions within each stratum.
    Allocate entire selected drives to validation by stable hash rank. No
    duplicate component or parent drive can occur in both splits.
    """
    if type(max_per_drive) is not int or max_per_drive < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("invalid drive cap or validation fraction")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("invalid clip budget")
    reasons = (
        "rights",
        "repeated_id",
        "calibration",
        "static_stop_freeze",
        "visual",
        "duplicate",
        "drive_cap",
        "budget",
    )
    funnel = dict.fromkeys(("input", "accepted", *("rejected_" + name for name in reasons)), 0)
    seen, candidates = set(), []
    for audit in audits:
        if guard is not None:
            guard.poll()
        funnel["input"] += 1
        if not audit.export_allowed:
            funnel["rejected_rights"] += 1
        elif audit.clip_id in seen:
            funnel["rejected_repeated_id"] += 1
        elif audit.calibration.issues:
            funnel["rejected_calibration"] += 1
        elif audit.motion.frozen:
            funnel["rejected_static_stop_freeze"] += 1
        elif audit.visual and audit.visual.issues:
            funnel["rejected_visual"] += 1
        else:
            seen.add(audit.clip_id)
            candidates.append(audit)
    candidates.sort(key=lambda a: (-a.motion.interaction_score, a.clip_id))
    labels = cluster_near_duplicates(candidates, cosine_threshold=cosine_threshold, guard=guard)
    buckets = defaultdict(deque)
    for label, candidate in zip(labels, candidates):
        buckets[candidate.stratum].append((label, candidate))
    active = deque(sorted(buckets, key=lambda k: (len(buckets[k]), k)))
    used, drives, selected = set(), Counter(), []
    while active:
        key = active.popleft()
        bucket = buckets[key]
        while bucket:
            label, item = bucket.popleft()
            if label in used:
                funnel["rejected_duplicate"] += 1
            elif drives[item.parent_group] >= max_per_drive:
                funnel["rejected_drive_cap"] += 1
            elif budget is not None and len(selected) >= budget:
                funnel["rejected_budget"] += 1
            else:
                used.add(label)
                drives[item.parent_group] += 1
                selected.append(item)
                funnel["accepted"] += 1
                break
        if bucket:
            active.append(key)
    n_valid = round(len(drives) * validation_fraction)
    if validation_fraction and len(drives) > 1:
        n_valid = min(len(drives) - 1, max(1, n_valid))
    else:
        n_valid = 0
    order = sorted(drives, key=lambda group: hashlib.sha256(group.encode()).digest())
    validation = set(order[:n_valid])
    entries = tuple(
        RecipeEntry(
            a.clip_id,
            a.parent_group,
            "validation" if a.parent_group in validation else "train",
            a.stratum,
        )
        for a in selected
    )
    return WorldModelRecipe(entries, funnel, dict(Counter(item.stratum for item in entries)))
