"""Pixel-level checks for paired roof interventions, independent of Blender.

Use audit_pair(directory) on a published render. Times in the resulting
tracks are seconds from the first sample. No censored time is extrapolated.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

THRESHOLDS = (0.3, 0.5, 0.7)


def _count(mask):
    return int(np.count_nonzero(mask))


def _binary(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.all((mask == 0) | (mask == 1) | (mask == 255)):
        raise ValueError("Expected a binary HxW mask")
    return mask.astype(bool, copy=False)


def mask_iou(first, second):
    a, b = _binary(first), _binary(second)
    if a.shape != b.shape:
        raise ValueError("Misaligned masks")
    union = _count(a | b)
    return _count(a & b) / union if union else 1.0


def frame_visibility(visible_mask, amodal_mask, *, outside_pixels=None, min_area_px=None):
    """Measure the exact in-frame ratio independently of camera truncation.

    Supply an integer overscan count for edge-touching silhouettes. Without
    evidence that a clipped projection is sufficiently in frame, exclude it.
    """
    visible, full = _binary(visible_mask), _binary(amodal_mask)
    if visible.shape != full.shape or np.any(visible & ~full):
        raise ValueError("Visible target must be contained in the isolated mask")
    vis, area = _count(visible), _count(full)
    if min_area_px is None:
        min_area_px = max(1, int(np.ceil(256 * full.size / (960 * 540))))
    if outside_pixels is None:
        edge = full[[0, -1], :].any() or full[:, [0, -1]].any()
        fraction = 0.0 if edge or not area else 1.0
    else:
        if not isinstance(outside_pixels, (int, np.integer)) or outside_pixels < 0:
            raise ValueError("Invalid outside pixel count")
        projected = area + int(outside_pixels)
        fraction = area / projected if projected else 0.0
    return {
        "visible_area_px": vis,
        "amodal_area_px": area,
        "visibility_ratio": vis / area if area else 0.0,
        "in_frame_fraction": fraction,
        "truncation_fraction": 1 - fraction,
        "truncated": fraction < 1,
        "valid": bool(area >= min_area_px and fraction >= 0.8),
    }


def emergence_time(timestamps, ratios, valid=None, threshold=0.5):
    """First sample of a confirmed visible run after a confirmed hidden run.

    Require three consecutive valid observations on each side. Intermediate
    visibility in [0.2, threshold) may bridge the runs. Invalid frames break
    the entire history, so a later FOV re-entry cannot establish emergence.
    Times retain the input units (including integer nanoseconds).
    """
    times = list(timestamps)
    ratios = list(ratios)
    valid = [True] * len(times) if valid is None else list(valid)
    if (
        len(times) != len(ratios)
        or len(times) != len(valid)
        or any(a >= b for a, b in itertools.pairwise(times))
        or not np.isfinite(times).all()
        or not 0.2 < threshold <= 1
    ):
        raise ValueError("Expected aligned, strictly increasing times and a valid threshold")
    low = high = 0
    armed = False
    for index, (ratio, ok) in enumerate(zip(ratios, valid)):
        if not ok:
            low = high = 0
            armed = False
            continue
        if not 0 <= ratio <= 1:
            raise ValueError("Visibility fractions must lie in [0,1]")
        low = low + 1 if ratio < 0.2 else 0
        high = high + 1 if ratio >= threshold else 0
        armed |= low >= 3
        if high == 3:
            if armed:
                return {"status": "emerged", "index": index - 2, "t_vis": times[index - 2]}
            status = "already_visible" if index == 2 else "missing_valid"
            return {"status": status, "index": None, "t_vis": None}
    censored = armed and len(times) >= 6 and all(valid) and high == 0
    status = "always_occluded" if censored else "missing_valid"
    return {"status": status, "index": None, "t_vis": None}


def causal_delay(timestamps, ratios_a, ratios_b, valid=None, threshold=0.5):
    a = emergence_time(timestamps, ratios_a, valid, threshold)
    b = emergence_time(timestamps, ratios_b, valid, threshold)
    delay = None if a["t_vis"] is None or b["t_vis"] is None else b["t_vis"] - a["t_vis"]
    return {"A": a, "B": b, "delta_t_vis": delay}


def load_view(directory):
    """Read a bundle without color management, resampling or ID quantization."""
    path = Path(directory)
    ids = np.load(path / "instance_id.npy", allow_pickle=False)
    z = np.load(path / "z_depth_m.npy", allow_pickle=False)
    if (
        ids.dtype != np.uint32
        or z.dtype != np.float32
        or ids.ndim != 2
        or ids.shape != z.shape
        or not np.isfinite(z).all()
        or (z < 0).any()
        or np.any((ids != 0) & (z == 0))
    ):
        raise ValueError("Invalid ID or optical-axis depth pass")
    result = {"ids": ids, "depth": z}
    for key in ("visible", "amodal"):
        with Image.open(path / f"{key}_mask.png") as image:
            mask = np.asarray(image)
            if image.mode != "L" or mask.shape != ids.shape or mask.dtype != np.uint8:
                raise ValueError("Expected registered 8-bit mask")
            result[key] = _binary(mask)
    with Image.open(path / "rgb.png") as rgb:
        if rgb.mode != "RGB" or rgb.size != ids.shape[::-1]:
            raise ValueError("Expected registered RGB")
        rgb.verify()
    return result


def frame_bundles(directory):
    """Yield FrameBundle-compatible dictionaries, including every control."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    for view in manifest["views"]:
        path = root / view["path"]
        with (
            Image.open(path / "visible_mask.png") as visible,
            Image.open(path / "amodal_mask.png") as full,
        ):
            metrics = frame_visibility(visible, full, outside_pixels=view["outside_pixels"])
        yield {
            "sequence_id": manifest["sequence_id"],
            "pair_id": manifest["pair_id"],
            "variant": view["variant"],
            "timestamp_ns": view["timestamp_ns"],
            "camera_id": view["camera"],
            "rgb_path": str(path / "rgb.png"),
            "z_depth_path": str(path / "z_depth_m.npy"),
            "instance_id_path": str(path / "instance_id.npy"),
            "visible_mask_path": str(path / "visible_mask.png"),
            "amodal_mask_path": str(path / "amodal_mask.png"),
            "visible_area_px": metrics["visible_area_px"],
            "amodal_area_px": metrics["amodal_area_px"],
            "visibility_ratio": metrics["visibility_ratio"],
            "truncated": view["outside_pixels"] is None or metrics["truncated"],
        }


def control_difference(reference, control, *, check_depth=True):
    """Count unique mismatching pixels across the required channels."""
    changed = np.zeros_like(reference["ids"], dtype=bool)
    for key in ("ids", "visible", "amodal", "depth"):
        if key == "depth" and not check_depth:
            continue
        if reference[key].shape != control[key].shape:
            raise ValueError("Unregistered control")
        changed |= reference[key] != control[key]
    return _count(changed)


def verify_intervention(a, b, target_id, occluder_id):
    """Require positive depth ordering and direct B occluder ownership.

    At a lost pixel, A's full-scene depth is exactly the target depth. Any
    gain fails attribution even if it falls within the area tolerance.
    """
    if target_id == occluder_id or min(target_id, occluder_id) <= 0:
        raise ValueError("Expected distinct foreground actor IDs")
    va, vb = _binary(a["visible"]), _binary(b["visible"])
    if va.shape != vb.shape:
        raise ValueError("Unregistered intervention")
    for view, visible in ((a, va), (b, vb)):
        if not np.array_equal(visible, view["ids"] == target_id):
            raise ValueError("Target mask disagrees with actor labels")
    changed = va ^ vb
    covered = (b["ids"] == occluder_id) & (b["depth"] > 0) & (b["depth"] < a["depth"])
    bad = _count(changed & ~covered)
    delta = _count(vb) - _count(va)
    iou = mask_iou(a["amodal"], b["amodal"])
    return {
        "passed": iou >= 0.9999 and bad == 0 and delta <= 1,
        "amodal_iou": iou,
        "changed_px": _count(changed),
        "unattributed_px": bad,
        "gained_px": _count(vb & ~va),
        "area_delta_px": delta,
    }


def project_corners_opencv(K, T_world_sensor, T_world_object, lwh_m):
    """Independent pinhole projection, in bottom-then-top corner order."""
    signs = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    xyz = np.column_stack((np.tile(signs, (2, 1)) * 0.5, np.repeat([0, 1], 4))) * lwh_m
    world = np.asarray(T_world_object)
    camera = np.asarray(T_world_sensor)
    sensor = (xyz @ world[:3, :3].T + world[:3, 3] - camera[:3, 3]) @ camera[:3, :3]
    if np.any(sensor[:, 2] <= 0.01):
        return None
    pixels = sensor @ np.asarray(K).T
    return pixels[:, :2] / pixels[:, 2:]


def projection_errors(sensor, matrix, lwh_m, observed):
    """Euclidean per-corner errors, treating one-sided clipping as failure."""
    expected = project_corners_opencv(sensor["K"], sensor["T_world_sensor"], matrix, lwh_m)
    if expected is None and observed is None:
        return np.empty(0)
    if expected is None or observed is None:
        return np.full(8, np.inf)
    if np.shape(observed) != (8, 2) or not np.isfinite(observed).all():
        raise ValueError("Invalid projected corners")
    return np.linalg.norm(expected - observed, axis=1)


def _registered(sensor, pose, dimensions, observed, expected_ns, reported_ns):
    if expected_ns != reported_ns:
        return False
    error = projection_errors(sensor, pose, dimensions, observed)
    return bool(error.size and np.isfinite(error).all() and np.percentile(error, 95) <= 1.0)


def verify_negative_controls(sensor, pose, dimensions, observed, timestamp_ns, next_ns):
    """Inject three independent faults against a known-good measured view."""

    def accepts(camera=sensor, size=dimensions, time=timestamp_ns):
        return _registered(camera, pose, size, observed, timestamp_ns, time)

    if not accepts() or next_ns == timestamp_ns:
        raise ValueError("Need a valid baseline and a distinct adjacent timestamp")
    flipped = np.asarray(sensor["T_world_sensor"]) @ np.diag([1, -1, -1, 1])
    return {
        "axis_flip": not accepts(camera={**sensor, "T_world_sensor": flipped}),
        "scale_error": not accepts(size=np.asarray(dimensions) * 1.2),
        "timestamp_shift": not accepts(time=next_ns),
    }


def _separated(boxes, target):
    """Select unoccluded controls from projected bounds, independent of masks."""
    if boxes[target] is None:
        return False
    a = np.asarray(boxes[target])
    for actor, corners in boxes.items():
        if actor == target:
            continue
        if corners is None:
            return False
        b = np.asarray(corners)
        if not (np.any(a.max(axis=0) < b.min(axis=0)) or np.any(b.max(axis=0) < a.min(axis=0))):
            return False
    return True


def _geometry(view, frame, manifest):
    if view["timestamp_ns"] != frame["timestamp_ns"]:
        raise ValueError("Timestamp mismatch")
    sensor = frame["cameras"][view["camera"]]
    if view["blender_corners"].keys() != frame["poses"].keys():
        raise ValueError("Missing actor measurements")
    errors = []
    for key, pose in frame["poses"].items():
        dims = list(manifest["actors"][key]["lwh_m"])
        if key == manifest["occluder_id"] and view["variant"] == "B":
            dims[2] += manifest["height_delta_m"]
        errors.extend(projection_errors(sensor, pose, dims, view["blender_corners"][key]))
    return errors


def _synchronized_views(manifest, require_controls=True):
    groups = defaultdict(dict)
    for view in manifest["views"]:
        key = (view["index"], view["camera"])
        if view["variant"] in groups[key]:
            raise ValueError("Duplicate render")
        groups[key][view["variant"]] = view
    expected = {(i, c) for i, f in enumerate(manifest["frames"]) for c in f["cameras"]}
    if not expected or groups.keys() != expected:
        raise ValueError("Missing or unexpected frame")
    variants = set(manifest["variants"])
    if variants != {"A", "B", "AA", "color_ctrl"} and (require_controls or variants != {"A", "B"}):
        raise ValueError("Missing intervention or control")
    for key in sorted(groups):
        if groups[key].keys() != variants:
            raise ValueError("Missing intervention or control")
        yield key, groups[key]


def _delay_series(rows):
    times = [r["timestamp_ns"] - rows[0]["timestamp_ns"] for r in rows]
    valid = [r["A"]["valid"] and r["B"]["valid"] for r in rows]
    a = [r["A"]["visibility_ratio"] for r in rows]
    b = [r["B"]["visibility_ratio"] for r in rows]
    results = {}
    for tau in THRESHOLDS:
        delay = causal_delay(times, a, b, valid, tau)
        # Subtract integer nanoseconds first, then convert only the result.
        for variant in ("A", "B"):
            if delay[variant]["t_vis"] is not None:
                delay[variant]["t_vis"] /= 1e9
        if delay["delta_t_vis"] is not None:
            delay["delta_t_vis"] /= 1e9
        results[str(tau)] = delay
    return results


def audit_pair(directory, *, require_controls=True):
    """Audit all synchronized bundles and return JSON-compatible measurements.

    Require all four variants by default. For an explicitly unreplicated
    production pair use require_controls=False. Unmeasured controls stay null.
    An occluded or censored track is reportable
    without treating its missing onset as a zero delay. The positive-delay
    expectation is fixture-specific and separate from the invariance gates.
    """
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    target, occluder = manifest["target_id"], manifest["occluder_id"]
    actors = manifest["actors"]
    target_label = actors[target]["instance_id"]
    frames = manifest["frames"]
    tracks = defaultdict(list)
    errors, ground, isolated_ious = [], [], []
    faults = defaultdict(list)
    controls = "AA" in manifest["variants"]
    references = 0
    for (index, name), group in _synchronized_views(manifest, require_controls):
        frame = frames[index]
        sensor = frame["cameras"][name]
        row = {"index": index, "timestamp_ns": frame["timestamp_ns"]}
        views = {}
        for variant, view in group.items():
            if Path(view["path"]).parts != (variant, f"{index:06d}", name):
                raise ValueError("View path disagrees with the frame grid")
            bundle = load_view(root / view["path"])
            if bundle["ids"].shape != (sensor["height"], sensor["width"]):
                raise ValueError("Resolution mismatch")
            views[variant] = bundle
            errors.extend(_geometry(view, frame, manifest))
            ground.extend(view["contact_residuals_m"])
            if variant in ("A", "B"):
                metrics = frame_visibility(
                    bundle["visible"], bundle["amodal"], outside_pixels=view["outside_pixels"]
                )
                if view["outside_pixels"] is None:
                    metrics.update(
                        valid=False, truncated=True, in_frame_fraction=0.0, truncation_fraction=1.0
                    )
                row[variant] = metrics
                if metrics["valid"] and _separated(view["blender_corners"], target):
                    isolated_ious.append(mask_iou(bundle["ids"] == target_label, bundle["amodal"]))
                if view.get("unoccluded_reference"):
                    if variant != "A" or not metrics["valid"]:
                        raise ValueError("Invalid unoccluded control")
                    with Image.open(root / view["path"] / "reference_mask.png") as ref:
                        isolated_ious.append(mask_iou(ref, bundle["amodal"]))
                    references += 1
        row.update(
            verify_intervention(
                views["A"], views["B"], target_label, actors[occluder]["instance_id"]
            )
        )
        if controls:
            row["aa_diff_px"] = control_difference(views["A"], views["AA"])
            row["color_diff_px"] = control_difference(views["A"], views["color_ctrl"])
            with Image.open(root / group["A"]["path"] / "rgb.png") as base:
                for side, field in (("AA", "aa_rgb_diff_px"), ("color_ctrl", "paint_rgb_diff_px")):
                    with Image.open(root / group[side]["path"] / "rgb.png") as ctrl:
                        diff = np.abs(np.asarray(base, dtype=np.int16) - np.asarray(ctrl))
                        row[field] = _count(np.any(diff != 0, axis=2))
                        if side == "AA":
                            row["aa_rgb_max"] = int(diff.max())
                            row["aa_rgb_sum"] = int(diff.sum())
        tracks[name].append(row)
        if row["A"]["valid"] and len(frames) >= 2:
            neighbor = index + 1 if index + 1 < len(frames) else index - 1
            outcomes = verify_negative_controls(
                sensor,
                frame["poses"][target],
                actors[target]["lwh_m"],
                group["A"]["blender_corners"][target],
                frame["timestamp_ns"],
                frames[neighbor]["timestamp_ns"],
            )
            for fault, rejected in outcomes.items():
                faults[fault].append(rejected)

    rows = [r for track in tracks.values() for r in track]
    projection = float(np.percentile(errors, 95)) if errors and np.isfinite(errors).all() else None
    residual = float(np.percentile(ground, 95)) if ground and None not in ground else None
    unoccluded = min(isolated_ious, default=None)
    rejected = {k: sum(v) for k, v in faults.items()}
    gates = {
        "projection": projection is not None and projection <= 1.0,
        "contact": residual is not None and residual <= 0.05,
        "unoccluded": unoccluded is not None and unoccluded >= 0.99,
        "intervention": all(r["passed"] for r in rows),
        "negative_controls": len(faults) == 3 and all(all(values) for values in faults.values()),
    }
    if controls:
        gates["aa"] = not any(r["aa_diff_px"] for r in rows)
        gates["color"] = not any(r["color_diff_px"] for r in rows)
    if manifest.get("config", {}).get("unoccluded_reference"):
        gates["reference"] = references > 0
    return {
        "pair_id": manifest["pair_id"],
        "passed": all(gates.values()),
        "gates": gates,
        "projection_err_p95_px": projection,
        "ground_residual_p95_m": residual,
        "unoccluded_iou_min": unoccluded,
        "unoccluded_views": len(isolated_ious),
        "reference_views": references,
        "controls_measured": controls,
        "aa_rgb_max": max(r["aa_rgb_max"] for r in rows) if controls else None,
        "aa_rgb_sum": sum(r["aa_rgb_sum"] for r in rows) if controls else None,
        "amodal_iou_min": min(r["amodal_iou"] for r in rows),
        "max_area_delta_px": max(r["area_delta_px"] for r in rows),
        "negative_controls_rejected": rejected,
        "trials_per_fault": len(faults["axis_flip"]),
        **{
            key: sum(r[key] for r in rows) for key in ("changed_px", "unattributed_px", "gained_px")
        },
        **{
            key: sum(r[key] for r in rows) if controls else None
            for key in ("aa_diff_px", "color_diff_px", "aa_rgb_diff_px", "paint_rgb_diff_px")
        },
        "emergence_s": {name: _delay_series(track) for name, track in tracks.items()},
        "tracks": dict(tracks),
    }
