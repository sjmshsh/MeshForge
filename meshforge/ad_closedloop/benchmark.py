"""Mine synchronized roof interventions and evaluate RGB-only kinematic replay.

Camera poses and pixels are prerecorded. The controller closes the loop on its
own longitudinal state, but cannot change the video or the other road users.
This is a stress test, not interactive simulation or a safety certification.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from meshforge.sequence.cdd_adapter import CDD_REVISION, _make_pair, cdd_rights
from meshforge.sequence.contracts import SequenceRecord
from meshforge.sequence.paired_eval import (
    COCO_IDS,
    CONFIDENCE,
    _box,
    _label,
    _rgb,
    match_frame,
)
from meshforge.sequence.replay import detector_inputs
from meshforge.sequence.visibility_qc import causal_delay

TICK_NS = 100_000_000
SIDES = ("A", "B")


def emergence_event(track):
    """Verify a 10 Hz A/B mask track. Never bridge gaps or short follow-up.

    The v1.1 onset needs three hidden and three visible samples. A detection
    starting at +500 ms can only be confirmed by observing +600 ms as well.
    Keep a full seven valid observations per side including onset.
    """
    times = [row["timestamp_ns"] for row in track]
    if (
        not times
        or any(type(t) is not int for t in times)
        or any(b - a != TICK_NS for a, b in pairwise(times))
    ):
        raise ValueError("expected a complete 10 Hz camera grid")
    valid = [all(row[s]["valid"] for s in SIDES) for row in track]
    ratios = [[row[s]["visibility_ratio"] for row in track] for s in SIDES]
    if not np.all((np.asarray(ratios) >= 0) & (np.asarray(ratios) <= 1)):
        raise ValueError("invalid visibility ratio")
    delay = causal_delay(times, *ratios, valid)
    if delay["delta_t_vis"] is None:
        return None
    indices = [delay[s]["index"] for s in SIDES]
    if any(i + 6 >= len(times) or not all(valid[i : i + 7]) for i in indices):
        return None
    common = [
        i for i in range(max(indices), len(times)) if valid[i] and min(r[i] for r in ratios) >= 0.5
    ]
    return {
        "onset": dict(zip(SIDES, indices, strict=True)),
        "delta_t_vis_ms": delay["delta_t_vis"] // 1_000_000,
        "common": common,
    }


def _project_boxes(states, cameras):
    """Vectorized cuboid projections. Each state uses its own shutter time."""
    poses = np.asarray([s.T_world_object for s in states])
    size = np.asarray([s.lwh_m for s in states])
    corners = np.asarray(list(product((-0.5, 0.5), repeat=3))) * size[:, None, :]
    world = corners @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
    sensors = {c.timestamp_ns: c.T_world_sensor for c in cameras}
    sensor = np.asarray([sensors[s.timestamp_ns] for s in states])
    xyz = (world - sensor[:, None, :3, 3]) @ sensor[:, :3, :3]
    k = cameras[0].intrinsics
    uv = xyz[:, :, :2] / np.maximum(xyz[:, :, 2:], 0.1)
    uv = uv * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    valid = (xyz[:, :, 2].min(axis=1) > 1) & (xyz[:, :, 2].max(axis=1) <= 65)
    valid &= np.all(hi - lo >= 8, axis=1)
    valid &= np.all((hi > 0) & (lo < [cameras[0].width, cameras[0].height]), axis=1)
    return lo, hi, xyz[:, :, 2].mean(axis=1), valid


def _candidate_grids(states, cameras, length):
    lo, hi, depth, valid = _project_boxes(states, cameras)
    groups = defaultdict(list)
    ticks = {c.timestamp_ns: i for i, c in enumerate(cameras)}
    for i in np.flatnonzero(valid):
        groups[ticks[states[i].timestamp_ns]].append(i)
    overlap = {}
    for tick, indices in groups.items():
        if len(indices) < 2:
            continue
        left, right, z = lo[indices], hi[indices], depth[indices]
        width = np.minimum(right[:, None], right) - np.maximum(left[:, None], left)
        fraction = np.maximum(width, 0).prod(axis=2) / (right - left).prod(axis=1)
        for i, j in zip(*np.where((z - z[:, None] > 3) & (fraction >= 0.35))):
            key = states[indices[i]].track_id, states[indices[j]].track_id
            if key not in overlap:
                overlap[key] = np.zeros(len(cameras))
            overlap[key][tick] = fraction[i, j]
    for (near, far), series in overlap.items():
        # Look for a transition, not a long run of high overlap. Use loose
        # proposal gates here. Only rendered, depth-audited masks establish onset.
        hidden = series >= 0.66
        last = -length
        for start in np.flatnonzero(hidden[:-2] & hidden[1:-1] & hidden[2:]):
            if start + length > len(series) or start - last < 4:
                continue
            if series[start + 3 : start + length - 6].min() < 0.6:
                last = int(start)
                yield near, far, last


def mine_emergence_windows(sequence: SequenceRecord, *, length=18, height_delta_m=0.8):
    """Yield isolated CDD window/pair proposals across cameras and track IDs.

    Input comes from ingest_cdd_clip at 10 Hz. Keep the measured times, camera
    rig and trajectories. Restrict to constant-size vehicles on the entire
    window. The caller must run emergence_event on the selected rendered view.
    """
    if (
        sequence.rights != cdd_rights(CDD_REVISION)
        or sequence.parent_group != sequence.sequence_id.partition("_")[0]
        or sequence.lineage.get("sample_hz") != 10
        or length < 10
        or height_delta_m not in (0.4, 0.8)
    ):
        raise ValueError("expected pinned 10 Hz CDD data and a feasible intervention")
    cameras, actors = defaultdict(list), defaultdict(dict)
    for c in sequence.cameras:
        cameras[c.sensor_id].append(c)
    states = [
        s
        for s in sequence.tracks
        if s.validity and s.category in {"automobile", "heavy_truck", "trailer", "bus"}
    ]
    if len(states) < 2:
        return
    for s in states:
        actors[s.track_id][s.timestamp_ns] = s
    for camera, stream in cameras.items():
        for near, far, start in _candidate_grids(states, stream, length):
            times = tuple(c.timestamp_ns for c in stream[start : start + length])
            if any(not set(times).issubset(actors[k]) for k in (near, far)):
                continue
            if any(len({actors[k][t].lwh_m for t in times}) != 1 for k in (near, far)):
                continue
            window = replace(
                sequence,
                start_ns=times[0],
                end_ns=times[-1],
                tracks=tuple(actors[k][t] for t in times for k in (near, far)),
                cameras=tuple(
                    c for c in sequence.cameras if times[0] <= c.timestamp_ns <= times[-1]
                ),
                map_elements=(),
                lineage={**sequence.lineage, "frame_count": length, "window_start_tick": start},
            )
            digest = hashlib.sha256(window.to_jsonl().encode()).hexdigest()
            yield (
                window,
                _make_pair(
                    window, actors[near][times[0]], far, (camera,), times, height_delta_m, digest
                ),
            )


def stratified_split(events: Iterable[dict], *, seed=117):
    """Hold out *every* delayed parent, including delays in auxiliary views.

    Supply all verified views before opening any predictions. Additional zero
    controls go to test (one fifth) and validation (one eighth).
    """
    delayed = {}
    for row in events:
        parent, delay = row["parent_clip_id"], row["delta_t_vis_ms"]
        if not parent or delay < 0 or delay % 100:
            raise ValueError("invalid drive or roof delay")
        delayed[parent] = delayed.get(parent, False) or delay >= 100
    controls = sorted(k for k, v in delayed.items() if not v)
    if len(controls) < 3 or not any(delayed.values()):
        raise ValueError("need a delayed drive and three independent controls")
    random.Random(seed).shuffle(controls)
    nt = max(1, round(len(controls) / 5))
    nv = max(1, round(len(controls) / 8))
    split = {k: "test" for k in delayed}
    for i, parent in enumerate(controls[nt:]):
        split[parent] = "val" if i < nv else "train"
    return split


def detection_metrics(event, side, hits: Sequence[bool]):
    """Confirm two consecutive hits, dating the hit to the first of the two."""
    start = event["onset"][side]
    if start < 0 or start + 6 >= len(hits):
        raise ValueError("need at least 600 ms of follow-up")
    first = next((i for i in range(start, len(hits) - 1) if hits[i] and hits[i + 1]), None)
    lag = (first - start) * 100 if first is not None else None
    common = event["common"]
    return {
        "t_vis_ms": start * 100,
        "t_det_ms": None if first is None else first * 100,
        "truncated_lag_ms": 500 if lag is None else min(lag, 500),
        "miss": int(lag is None),
        "recall_05s": int(lag is not None and lag <= 500),
        "common_visible_recall": sum(int(hits[i]) for i in common) / len(common)
        if common
        else None,
    }


def project_ground(box, camera, road):
    """Back-project the lower box midpoint onto a calibrated replay road.

    The replay's road axis follows its steepest slope. A ray above the
    horizon has no ground contact and contributes no range measurement.
    """
    x0, _, x1, y = _box(box)
    first, last = np.asarray(road["vertices"], dtype=float)
    axis = last - first
    norm2 = axis[:2] @ axis[:2]
    if not np.isfinite(axis).all() or norm2 <= 0:
        raise ValueError("invalid road axis")
    normal = np.r_[-axis[:2] * axis[2] / norm2, 1.0]
    pose = np.asarray(camera["T_world_sensor"], dtype=float)
    origin = pose[:3, 3]
    ray = pose[:3, :3] @ np.linalg.solve(camera["K"], [(x0 + x1) / 2, y, 1])
    height, slope = (origin - first) @ normal, ray @ normal
    if not math.isfinite(height) or not math.isfinite(slope) or height <= 0:
        raise ValueError("invalid camera relative to road")
    return None if slope >= -1e-8 else origin - ray * (height / slope)


def _ttc(gap, closing):
    if gap <= 0:
        return 0.0
    return gap / closing if closing > 0 else None


def plan_longitudinal(ranges_m, *, speed_mps=15.0, brake_ttc_s=1.5):
    """Causal 10 Hz IDM + latched AEB on an equivalent straight approach.

    Each optional RGB range is measured from the *initial* rig, not the
    prerecorded moving ego. Subtract the simulated travel. Require two
    consecutive observations for acquisition. The first confirmation is
    actionable at the second tick, with no backdating. Coast the last
    range for at most 0.3 s. Model the hazard as stationary between updates.
    No target labels, visibility onsets or future measurements enter control.
    """
    if not 0 < speed_mps < math.inf or not 0 < brake_ttc_s < math.inf:
        raise ValueError("expected positive speed and braking threshold")
    dt, accel, comfortable, limit = 0.1, 1.5, 2.0, 8.0
    v, x, previous_a = speed_mps, 0.0, 0.0
    detected = brake = last = None
    prior_seen = False
    trace = []
    for tick, distance in enumerate(ranges_m):
        if distance is not None and not 0 < distance < math.inf:
            raise ValueError("invalid range")
        if last is not None and tick - last > 3:
            last = None
        if distance is not None and (prior_seen or last is not None):
            if detected is None:
                detected = tick * 100
            obstacle, last = distance, tick
        prior_seen = distance is not None
        interaction = 0.0
        ttc = None
        if last is not None:
            gap = obstacle - x
            ttc = _ttc(gap, v)
            desired = 2.0 + 1.2 * v + v**2 / (2 * math.sqrt(accel * comfortable))
            interaction = (desired / max(gap, 0.1)) ** 2
            if brake is None and v > 0 and ttc is not None and ttc <= brake_ttc_s:
                brake = tick * 100
        idm = accel * (1.0 - (v / speed_mps) ** 4 - interaction)
        command = -limit if brake is not None else max(-4.0, idm)
        a = max(-v / dt, command)
        trace.append(
            {
                "time_ms": tick * 100,
                "x_m": x,
                "v_ego_mps": v,
                "a_ego_mps2": a,
                "ttc_s": ttc,
                "jerk_mps3": (a - previous_a) / dt,
            }
        )
        x += v * dt + 0.5 * a * dt**2
        v = max(0.0, v + a * dt)
        previous_a = a
    if len(trace) < 2:
        raise ValueError("need at least two ticks")
    return {"acquisition_ms": detected, "t_brake_ms": brake, "trace": trace}


def score_plan(plan, target_rear_m):
    """Score against the fixed target trajectory after running the controller."""
    trace = plan["trace"]
    rear = np.asarray(target_rear_m, dtype=float)
    if rear.shape != (len(trace),) or not np.isfinite(rear).all():
        raise ValueError("expected aligned finite target trajectory")
    gaps = rear - [r["x_m"] for r in trace]
    speeds = np.diff(rear) / 0.1
    ttc = [
        _ttc(float(g), r["v_ego_mps"] - float(u))
        for g, r, u in zip(gaps, trace, np.r_[speeds[0], speeds], strict=True)
    ]
    collision = bool(np.min(gaps) <= 0)
    risk = any(t is not None and t < 1.5 for t in ttc)
    brake = plan["t_brake_ms"]
    return {
        "acquisition_ms": plan["acquisition_ms"],
        "t_brake_ms": brake,
        "brake_by_horizon": int(brake is not None),
        "restricted_brake_ms": len(trace) * 100 if brake is None else brake,
        "min_headway_m": float(np.min(gaps)),
        "peak_deceleration_mps2": max(0.0, -min(r["a_ego_mps2"] for r in trace)),
        "rms_jerk_mps3": math.sqrt(sum(r["jerk_mps3"] ** 2 for r in trace) / len(trace)),
        "peak_jerk_mps3": max(abs(r["jerk_mps3"]) for r in trace),
        "collision": int(collision),
        "near_miss": int(risk and not collision),
        "ttc_below_1_5s": int(risk),
    }


def episode_metrics(steps: Iterable[dict], *, brake_threshold_mps2=2.0):
    """Extract realized metrics from post-step records, in simulation time.

    Use the maximum reported route fraction and actual collision flags. Never
    substitute a planned-trajectory score for a realized event. A command
    issue time, if available, is distinct from this observation timestamp.
    """
    if not 0 < brake_threshold_mps2 < math.inf:
        raise ValueError("invalid braking threshold")
    previous, progress = -math.inf, None
    collision = brake = None
    for step in steps:
        t, rc, a = (
            float(step[k]) for k in ("timestamp_s", "route_completion", "acceleration_mps2")
        )
        contact = step["collision"]
        if not isinstance(contact, (bool, np.bool_)) or not all(map(math.isfinite, (t, rc, a))):
            raise ValueError("expected finite state and boolean collision")
        if t <= previous or t < 0 or rc < 0:
            raise ValueError("invalid time or route fraction")
        previous = t
        progress = rc if progress is None else max(progress, rc)
        if contact and collision is None:
            collision = t
        if a <= -brake_threshold_mps2 and brake is None:
            brake = t
    if progress is None:
        raise ValueError("no realized steps")
    return {
        "route_completion": progress,
        "collision": collision is not None,
        "first_collision_s": collision,
        "first_brake_s": brake,
    }


def _predictions(predictions):
    for p in sorted(predictions, key=lambda p: p["score"], reverse=True):
        if not math.isfinite(p["score"]):
            raise ValueError("non-finite detector confidence")
        if p["score"] >= CONFIDENCE and _label(p["label"]) in COCO_IDS:
            yield p


def _matched_box(frame, predictions, target_id):
    """Recover the target match using exactly the v1.1 greedy assignment.

    Assignment is confidence ordered. The first prefix with a target hit ends
    in its assigned box. This scoring-only lookup must never feed the planner.
    """
    hit, fp = match_frame(frame, predictions, target_id)
    if not hit:
        return None, fp
    for i, p in enumerate(predictions):
        if match_frame(frame, predictions[: i + 1], target_id)[0]:
            return p["bbox"], fp
    raise AssertionError("missing assigned detection")


def rgb_range(image, predictions, camera, road, origin_xy):
    """Designate the warm-painted vehicle from RGB alone in a two-car replay.

    Take the highest-confidence vehicle with at least 10% warm pixels in
    the box. This simple appearance prior is specific to the procedural
    benchmark. It does not access ID masks, depth passes or annotated boxes.
    """
    height, width = image.shape[:2]
    for p in _predictions(predictions):
        if _label(p["label"]) not in (3, 6, 8):
            continue
        left, top, right, bottom = _box(p["bbox"])
        x0, x1 = np.clip([math.floor(left), math.ceil(right)], 0, width)
        y0, y1 = np.clip([math.floor(top), math.ceil(bottom)], 0, height)
        if x0 >= x1 or y0 >= y1:
            continue
        r, g, b = image[y0:y1, x0:x1].astype(np.int16).transpose(2, 0, 1)
        if np.mean((r - g > 18) & (r - b > 28)) < 0.10:
            continue
        point = project_ground(p["bbox"], camera, road)
        if point is not None:
            distance = float(np.linalg.norm(point[:2] - origin_xy))
            if distance > 0:
                return distance
    return None


def _evaluate_side(root, detector, views, primary, event, manifest, road, batch_size, side):
    frames = manifest["frames"]
    target = manifest["target_id"]
    origin = np.asarray(frames[0]["cameras"][primary]["T_world_sensor"])[:2, 3]
    truth = np.array([f["poses"][target] for f in frames])[:, :3, 3]
    hits, ranges, errors = [], [], []
    fp = 0
    view_counts = {}
    for view in views:
        camera = view["camera"]
        records = view[side]["frames"]
        view_counts[camera] = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            images = [_rgb({"rgb_path": root / r["rgb_path"]}) for r in batch]
            predictions = detector.predict(images)
            for tick, (frame, rgb, outputs) in enumerate(
                zip(batch, images, predictions, strict=True), start
            ):
                sensor = frames[tick]["cameras"][camera]
                preds = list(_predictions(outputs))
                if camera == primary:
                    ranges.append(rgb_range(rgb, preds, sensor, road, origin))
                box, unmatched = _matched_box(frame, preds, target)
                fp += unmatched
                if camera == primary:
                    hits.append(box is not None)
                if box is not None:
                    point = project_ground(box, sensor, road)
                    if point is not None:
                        errors.append(float(np.linalg.norm(point - truth[tick])))
                        view_counts[camera] += 1
    plan = plan_longitudinal(ranges)
    # A 1-D stress test maps every target onto the equivalent radial path,
    # with a fixed 2.25 m rear offset. No lane or lateral avoidance is modeled.
    target_rear = np.linalg.norm(truth[:, :2] - origin, axis=1) - 2.25
    count = len(views) * len(frames)
    return {
        **detection_metrics(event, side, hits),
        **score_plan(plan, target_rear),
        "fp": fp,
        "frames": count,
        "fp_per_frame": fp / count,
        "ADE_3d_m": float(np.mean(errors)) if errors else None,
        "projected_hits": view_counts,
        "hit_ticks": [i for i, hit in enumerate(hits) if hit],
        "ranges_m": ranges,
        "trace": plan["trace"],
    }


def evaluate_rendered_pair(directory, replay, qc, detector, *, batch_size=8):
    """Evaluate a depth-audited A/B pair from SequenceRenderer.

    Onset, common visibility and control use the preselected camera. Count
    false positives on all frames and ADE on projectable matched targets
    across all rendered views. Controls and labels never enter FCOS.
    """
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    camera = replay["mined_camera"]
    track = qc["tracks"][camera]
    if batch_size < 1 or not qc["passed"] or not all(qc["gates"].values()):
        raise ValueError("expected an audited pair and positive batch size")
    times = [f["timestamp_ns"] for f in manifest["frames"]]
    if any([r["timestamp_ns"] for r in rows] != times for rows in qc["tracks"].values()):
        raise ValueError("misaligned camera tracks")
    if any(f["cameras"].keys() != qc["tracks"].keys() for f in manifest["frames"]):
        raise ValueError("incomplete camera set")
    event = emergence_event(track)
    if event is None:
        raise ValueError("expected paired emergence and 600 ms of follow-up")
    views = detector_inputs(root, qc, replay)
    (road,) = [e for e in replay["sequence"]["map_elements"] if e["kind"] == "road"]
    a, b = (
        _evaluate_side(root, detector, views, camera, event, manifest, road, batch_size, s)
        for s in SIDES
    )
    both_brake = a["t_brake_ms"] is not None and b["t_brake_ms"] is not None
    return {
        "pair_id": manifest["pair_id"],
        "parent_clip_id": views[0]["parent_clip_id"],
        "camera": camera,
        **event,
        "A": a,
        "B": b,
        "delta_truncated_lag_ms": b["truncated_lag_ms"] - a["truncated_lag_ms"],
        "delta_t_brake_ms": b["t_brake_ms"] - a["t_brake_ms"] if both_brake else None,
        "delta_restricted_brake_ms": b["restricted_brake_ms"] - a["restricted_brake_ms"],
        "delta_min_headway_m": b["min_headway_m"] - a["min_headway_m"],
        "headway_loss_m": a["min_headway_m"] - b["min_headway_m"],
    }


METRICS = (
    "t_vis_ms",
    "truncated_lag_ms",
    "recall_05s",
    "miss",
    "common_visible_recall",
    "fp_per_frame",
    "ADE_3d_m",
    "brake_by_horizon",
    "t_brake_ms",
    "restricted_brake_ms",
    "min_headway_m",
    "peak_deceleration_mps2",
    "peak_jerk_mps3",
    "rms_jerk_mps3",
    "collision",
    "near_miss",
    "ttc_below_1_5s",
)


def paired_bootstrap(rows, *, metrics=METRICS, replicates=1000, seed=41):
    """Equal-weight parent means and paired percentile intervals for B minus A.

    All seeds and views stay with their parent. Optional timing and localization
    estimates use joint observations only. Report their support and empty draws
    explicitly. Truncated lag is mandatory on every eligible event.
    """
    groups = defaultdict(list)
    for row in rows:
        parent = row["parent_clip_id"]
        if not parent:
            raise ValueError("missing parent drive")
        groups[parent].append(row)
    n = len(groups)
    if not n or replicates < 1:
        raise ValueError("expected drives and positive bootstrap count")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=replicates)
    results = {}
    for key in metrics:
        parents, values = [], []
        observations = 0
        for i, parent in enumerate(sorted(groups)):
            pairs = []
            for row in groups[parent]:
                a, b = row["A"][key], row["B"][key]
                if a is None or b is None:
                    if key not in {"ADE_3d_m", "t_brake_ms", "common_visible_recall"}:
                        raise ValueError(f"missing required metric {key}")
                    continue
                if not math.isfinite(a) or not math.isfinite(b):
                    raise ValueError(f"non-finite metric {key}")
                pairs.append((a, b, b - a))
            if pairs:
                parents.append(i)
                values.append(np.mean(pairs, axis=0))
                observations += len(pairs)
        w = weights[:, parents]
        w = w[w.sum(axis=1) > 0]
        summary = {"drives": len(parents), "pairs": observations, "valid_replicates": len(w)}
        if values:
            means = np.mean(values, axis=0)
            draws = (w @ values) / w.sum(axis=1, keepdims=True)
        for j, label in enumerate(("A", "B", "delta")):
            summary[label] = {
                "estimate": float(means[j]) if values else None,
                "ci95": np.quantile(draws[:, j], [0.025, 0.975]).tolist() if len(w) else None,
            }
        results[key] = summary
    return {"drives": n, "replicates": replicates, "seed": seed, "metrics": results}


def compare_training_arms(left, right, *, metrics=METRICS, replicates=1000, seed=41):
    """Match trial seeds and pairs. Compare raised-roof performance and effects.

    In these summaries A and B index the left and right training arms.
    For 'effect', compute the roof difference inside each trial first.
    """

    def index(rows):
        records = {}
        for r in rows:
            key = r["seed"], r["pair_id"], r["parent_clip_id"], r["camera"]
            if key in records:
                raise ValueError("duplicate training observation")
            records[key] = r
        return records

    lhs, rhs = index(left), index(right)
    if not lhs or lhs.keys() != rhs.keys():
        raise ValueError("unpaired training arms")
    raised, effects = [], []
    for key, a in lhs.items():
        b = rhs[key]
        if a["onset"] != b["onset"] or a["common"] != b["common"]:
            raise ValueError("mismatched visibility windows")
        parent = a["parent_clip_id"]
        raised.append({"parent_clip_id": parent, "A": a["B"], "B": b["B"]})
        change = {"parent_clip_id": parent}
        for arm, row in zip(SIDES, (a, b), strict=True):
            change[arm] = {}
            for metric in metrics:
                low, high = row["A"][metric], row["B"][metric]
                change[arm][metric] = None if low is None or high is None else high - low
        effects.append(change)
    return {
        name: paired_bootstrap(data, metrics=metrics, replicates=replicates, seed=seed)
        for name, data in (("raised", raised), ("effect", effects))
    }
