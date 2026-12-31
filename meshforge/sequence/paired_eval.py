"""RGB-only detection on paired, single-camera tracks, with parent-clip inference.

Each JSONL pair has pair_id, parent_clip_id, hard_occlusion (bool) and A / B.
Each side has t_vis (seconds), target_id and ordered frames. Frames carry
timestamp_s, rgb_path (or uint8 HWC rgb), and objects with track_id, label
(COCO name or ID), visible_bbox (pixel xyxy, null when invisible). Include all
visible road users for FP scoring. For a lone target the frame itself may
carry label and visible_bbox. Use distinct pair IDs for different cameras.

Training uses flat frame records with parent_clip_id, split and tier
(original_replay, pass_clean, l1_fixed or l2_salvaged). Supply occlusion
(fraction), distance_m and lateral_offset_m on training rows, and height_bucket
and window_bucket on swaps. Buckets must be fixed before sampling. Call
split_by_parent before constructing candidates if splits are not supplied.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

ARMS = (
    "original_replay",
    "pass_only_random_swap",
    "repaired_diverse_random_swap",
    "occlusion_gap_targeted_swap",
)
TIERS = ("original_replay", "pass_clean", "l1_fixed", "l2_salvaged")
LABELS = {
    "person": 1,
    "pedestrian": 1,
    "vru": 1,
    "bicycle": 2,
    "cyclist": 2,
    "car": 3,
    "vehicle": 3,
    "van": 3,
    "motorcycle": 4,
    "bus": 6,
    "truck": 8,
}
COCO_IDS = frozenset(LABELS.values())
FCOS_SHA256 = "99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7"
CONFIDENCE = 0.35


def read_jsonl(path):
    """Read JSON objects. Resolve relative RGB paths against the working directory."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _rgb(frame):
    value = frame["rgb"] if "rgb" in frame else frame["rgb_path"]
    if isinstance(value, (str, Path)):
        with Image.open(value) as image:
            value = np.asarray(image.convert("RGB"))
    pixels = np.asarray(value)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError("expected uint8 RGB pixels")
    # Materialize RGB only, even for a view into a larger multimodal array.
    return pixels.copy()


def _label(value):
    return LABELS.get(value.lower()) if isinstance(value, str) else value


def _box(box):
    x, y, right, bottom = map(float, box)
    if not all(map(math.isfinite, (x, y, right, bottom))) or x >= right or y >= bottom:
        raise ValueError("invalid visible xyxy box")
    return x, y, right, bottom


def _objects(frame, target_id=None):
    seen = set()
    for obj in frame.get("objects", [frame]):
        box = obj.get("visible_bbox", obj.get("visible_bbox_xyxy"))
        if box is None:
            continue
        track = obj["track_id"] if "objects" in frame else target_id
        if track in seen:
            raise ValueError("duplicate visible track")
        seen.add(track)
        label = _label(obj["label"])
        if label not in COCO_IDS:
            raise ValueError("expected a vehicle or VRU label")
        yield track, label, _box(box)


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return width * height / (area - width * height)


def match_frame(frame, predictions, target_id):
    """Confidence-ordered greedy one-to-one matching within vehicle / VRU groups."""
    remaining = {track: (label, box) for track, label, box in _objects(frame, target_id)}
    hit, fp = False, 0
    for pred in sorted(predictions, key=lambda p: p["score"], reverse=True):
        score, label = float(pred["score"]), _label(pred["label"])
        if not math.isfinite(score):
            raise ValueError("non-finite confidence")
        if score < CONFIDENCE or label not in COCO_IDS:
            continue
        box = _box(pred["bbox"])
        candidates = (
            (_iou(box, gt), track)
            for track, (category, gt) in remaining.items()
            if (label in (1, 2, 4)) == (category in (1, 2, 4))
        )
        overlap, track = max(candidates, key=lambda item: item[0], default=(0, None))
        if overlap >= 0.5:
            del remaining[track]
            hit |= track == target_id
        else:
            fp += 1
    return hit, fp


class MockDetector:
    """Replay a fixed sequence of per-image predictions, independent of supervision."""

    def __init__(self, predictions):
        self._predictions = iter(predictions)

    def predict(self, images):
        return [next(self._predictions) for _ in images]


def evaluate_track(side, detector, batch_size=8):
    """Onset is the first hit of a confirmed run. All misses are right-censored."""
    frames = side["frames"]
    start = None if side["t_vis"] is None else float(side["t_vis"])
    if not frames or (start is not None and not math.isfinite(start)) or batch_size < 1:
        raise ValueError(
            "expected a nonempty track, finite or absent onset and positive batch size"
        )
    hits = []
    visible_frames = 0
    first = detected = None
    previous, fp = -math.inf, 0
    for index in range(0, len(frames), batch_size):
        batch = frames[index : index + batch_size]
        predictions = detector.predict([_rgb(frame) for frame in batch])
        for frame, preds in zip(batch, predictions, strict=True):
            t = float(frame["timestamp_s"])
            if not math.isfinite(t) or t <= previous:
                raise ValueError("timestamps must increase strictly within one camera")
            previous = t
            hit, unmatched = match_frame(frame, preds, side["target_id"])
            if hit:
                hits.append(t)
            visible_frames += int(
                any(obj[0] == side["target_id"] for obj in _objects(frame, side["target_id"]))
            )
            fp += unmatched
            if start is not None and detected is None and t >= start:
                if hit and first is not None:
                    detected = first
                first = t if hit else None
    if start is not None and previous < start:
        raise ValueError("visibility onset after end of track")
    lag = None if detected is None else detected - start
    return {
        "t_vis": start,
        "t_det": detected,
        "lag": lag,
        "censored": lag is None,
        "status": side.get("status"),
        "hit_times_s": hits,
        "visible_frames": visible_frames,
        "recall_05s": None if start is None else detected is not None and detected <= start + 0.5,
        "short_followup": None if start is None else previous < start + 0.5,
        "fp": fp,
        "frames": len(frames),
        "fp_per_frame": fp / len(frames),
    }


def evaluate_pair(pair, detector, batch_size=8):
    hard = pair["hard_occlusion"]
    if not isinstance(hard, bool):
        raise TypeError("hard_occlusion must be boolean")
    a, b = (evaluate_track(pair[key], detector, batch_size) for key in ("A", "B"))
    eligible = a["t_vis"] is not None and b["t_vis"] is not None
    return {
        "pair_id": pair["pair_id"],
        "parent_clip_id": pair["parent_clip_id"],
        "hard_occlusion": hard,
        "A": a,
        "B": b,
        "delta_t_vis": b["t_vis"] - a["t_vis"] if eligible else None,
        "delta_lag": None if a["censored"] or b["censored"] else b["lag"] - a["lag"],
        "delta_recall_05s": int(b["recall_05s"]) - int(a["recall_05s"]) if eligible else None,
        "delta_fp_per_frame": b["fp_per_frame"] - a["fp_per_frame"],
        "delta_censoring": int(b["censored"]) - int(a["censored"]) if eligible else None,
    }


def _rates(totals):
    n, vis, joint, lag, recalled, fp, frames, censored, short = totals.T
    return {
        "t_vis": vis / n,
        "lag": np.divide(lag, joint, out=np.full_like(lag, np.nan), where=joint > 0),
        "recall_05s": recalled / n,
        "fp_per_frame": fp / frames,
        "censoring": censored / n,
        "short_followup": short / n,
    }


def _clip_totals(clips, replicates, seed):
    """Index zero is the full sample. Subsequent rows are bootstrap draws."""
    data = np.stack([clips[key] for key in sorted(clips)])
    totals = np.empty((replicates + 1, *data.shape[1:]))
    totals[0] = data.sum(axis=0)
    rng = np.random.default_rng(seed)
    probabilities = np.full(len(data), 1 / len(data))
    for start in range(1, replicates + 1, 64):
        block = totals[start : start + 64]
        weights = rng.multinomial(len(data), probabilities, size=len(block))
        block[:] = (weights @ data.reshape(len(data), -1)).reshape(block.shape)
    return totals


def _interval(diff):
    draws = diff[1:][np.isfinite(diff[1:])]
    return {
        "estimate": float(diff[0]) if np.isfinite(diff[0]) else None,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if draws.size else None,
        "valid_replicates": len(draws),
    }


def paired_summary(units, replicates=1000, seed=0):
    """Summarize (parent_clip_id, left_track, right_track) tuples.

    A bootstrap draw selects entire clips with replacement, retaining all
    targets, cameras, paired sides and training seeds of each selected clip.
    Recompute ratios in each draw, including FP / total frames. Lag uses the
    same joint subset on both sides. Empty lag draws are counted and omitted.
    """
    if replicates < 1:
        raise ValueError("positive replicate count required")
    clips = defaultdict(lambda: np.zeros((2, 9)))
    counts = {"joint": 0, "left_only": 0, "right_only": 0, "both_missed": 0}
    for parent, left, right in units:
        if not parent:
            raise ValueError("missing parent clip")
        a, b = not left["censored"], not right["censored"]
        joint = a and b
        counts[
            "joint" if joint else "left_only" if a else "right_only" if b else "both_missed"
        ] += 1
        for i, track in enumerate((left, right)):
            clips[parent][i] += [
                1,
                track["t_vis"],
                joint,
                track["lag"] if joint else 0,
                track["recall_05s"],
                track["fp"],
                track["frames"],
                track["censored"],
                track["short_followup"],
            ]
    if not clips:
        return None

    totals = _clip_totals(clips, replicates, seed)
    result = {
        "parents": len(clips),
        "pairs": sum(counts.values()),
        "counts": counts,
        "replicates": replicates,
        "left": {},
        "right": {},
        "delta": {},
    }
    for i, name in enumerate(("left", "right")):
        result[name]["censored"] = int(totals[0, i, 7])
    lhs, rhs = (_rates(totals[:, i]) for i in range(2))
    result["ci95"] = {"left": {}, "right": {}}
    for key in lhs:
        for side, rates in (("left", lhs), ("right", rhs)):
            result["ci95"][side][key] = _interval(rates[key])["ci95"]
        for name, value in (("left", lhs[key][0]), ("right", rhs[key][0])):
            result[name][key] = float(value) if np.isfinite(value) else None
        result["delta"][key] = _interval(rhs[key] - lhs[key])
    return result


def _strata(rows, replicates, seed, summarize=paired_summary):
    """Rows have (hard, parent, left, right). Empty strata stay explicit."""
    return {
        key: summarize(
            ((p, a, b) for hard, p, a, b in rows if flag is None or hard == flag),
            replicates,
            seed,
        )
        for key, flag in (("overall", None), ("hard", True), ("normal", False))
    }


def evaluate_pairs(pairs, detector, *, batch_size=8, replicates=1000, seed=0):
    """Run every image. Onset summaries require emergence on both sides.

    Keep the remaining tracks, including their detections, as an explicit
    separate stratum. No observation at time zero is imputed for these cases.
    """
    results = [evaluate_pair(pair, detector, batch_size) for pair in pairs]
    if not results or len({r["pair_id"] for r in results}) != len(results):
        raise ValueError("expected nonempty pairs with unique pair IDs")
    eligible = [r for r in results if r["delta_t_vis"] is not None]
    units = [(r["hard_occlusion"], r["parent_clip_id"], r["A"], r["B"]) for r in eligible]
    return {
        "pairs": eligible,
        "without_paired_onset": [r for r in results if r["delta_t_vis"] is None],
        **_strata(units, replicates, seed),
    }


def _counterfactual_contrast(units, replicates, seed):
    """Difference of the within-pair effects. Lag needs all four detections."""
    clips = defaultdict(lambda: np.zeros(9))
    for parent, left, right in units:
        for side in ("A", "B"):
            if any(left[side][k] != right[side][k] for k in ("t_vis", "frames")):
                raise ValueError("unpaired observation windows")
        a, b = left["delta_lag"], right["delta_lag"]
        joint = a is not None and b is not None
        clips[parent] += [
            1,
            joint,
            b - a if joint else 0,
            right["delta_recall_05s"] - left["delta_recall_05s"],
            right["delta_censoring"] - left["delta_censoring"],
            right["A"]["fp"] - left["A"]["fp"],
            left["A"]["frames"],
            right["B"]["fp"] - left["B"]["fp"],
            left["B"]["frames"],
        ]
    if not clips:
        return None
    n, joint, lag, recall, censoring, fp_a, frames_a, fp_b, frames_b = _clip_totals(
        clips, replicates, seed
    ).T
    return {
        "parents": len(clips),
        "pairs": int(n[0]),
        "joint": int(joint[0]),
        "delta_lag": _interval(
            np.divide(lag, joint, out=np.full_like(lag, np.nan), where=joint > 0)
        ),
        "delta_recall_05s": _interval(recall / n),
        "delta_censoring": _interval(censoring / n),
        "delta_fp_per_frame": _interval(fp_b / frames_b - fp_a / frames_a),
    }


def compare_arms(runs, *, replicates=1000, seed=0):
    """Compare adjacent training arms by seed and pair ID, including the change in Δlag."""
    indexed = {}
    for arm in ARMS:
        records = {}
        for run in runs[arm]:
            for row in run["evaluation"]["pairs"]:
                key = run["seed"], row["pair_id"], row["parent_clip_id"], row["hard_occlusion"]
                if key in records:
                    raise ValueError("duplicate arm observation")
                records[key] = row
        if not records or indexed and records.keys() != indexed[ARMS[0]].keys():
            raise ValueError("unpaired arm evaluation")
        indexed[arm] = records

    contrasts = {}
    for i, name in enumerate(("B-A", "C-B", "D-C")):
        left, right = indexed[ARMS[i]], indexed[ARMS[i + 1]]
        contrasts[name] = {}
        for side in ("A", "B"):
            units = [(k[3], k[2], left[k][side], right[k][side]) for k in left]
            contrasts[name][side] = _strata(units, replicates, seed)
        units = [(k[3], k[2], left[k], right[k]) for k in left]
        contrasts[name]["effect"] = _strata(units, replicates, seed, _counterfactual_contrast)
    return contrasts


def split_by_parent(rows, seed=0):
    """Assign approximately 80/10/10 by parent, or validate fixed assignments."""
    rows = list(rows)
    parents = sorted({r["parent_clip_id"] for r in rows})
    if len(parents) < 3 or not all(parents):
        raise ValueError("need at least three nonempty parent clip IDs")
    if any("split" in r for r in rows):
        splits = {}
        for row in rows:
            split = row.get("split")
            if splits.setdefault(row["parent_clip_id"], split) != split:
                raise ValueError("parent clip crosses splits")
        if set(splits.values()) != {"train", "val", "test"}:
            raise ValueError("complete train, val and test splits required")
    else:
        random.Random(seed).shuffle(parents)
        n = max(1, len(parents) // 10)
        splits = {
            parent: "test" if i < n else "val" if i < 2 * n else "train"
            for i, parent in enumerate(parents)
        }
    return [dict(r, split=splits[r["parent_clip_id"]]) for r in rows]


def gap_bucket(frame):
    """Fixed occlusion quartile, 10 m range and 2 m absolute lateral bins."""
    occ, distance, offset = map(
        float, (frame["occlusion"], frame["distance_m"], frame["lateral_offset_m"])
    )
    if not 0 <= occ <= 1 or distance < 0 or not all(map(math.isfinite, (distance, offset))):
        raise ValueError("invalid gap coordinates")
    return min(3, int(occ * 4)), int(distance // 10), int(abs(offset) // 2)


def build_arm_plan(rows, frame_budget, seed):
    """Return indices into split rows. Sample without replacement in each arm.

    B draws random clean swaps. C fills the exact same height/window quotas
    from the expanded pool, including at least one repair when feasible.
    D fills the least represented training bins first from that same pool.
    """
    if frame_budget < 1:
        raise ValueError("frame budget must be positive")
    rows = list(rows)
    if any("split" not in row for row in rows):
        raise ValueError("split by parent before sampling")
    rows = split_by_parent(rows)
    rng = random.Random(seed)
    original, clean = [], []
    by_slot, repairs, by_gap = defaultdict(list), defaultdict(list), defaultdict(list)
    clean_slots = set()
    occupancy = Counter()
    for idx, frame in enumerate(rows):
        if frame["split"] != "train":
            continue
        tier = frame["tier"]
        if tier not in TIERS:
            raise ValueError("unknown training tier")
        bucket = gap_bucket(frame)
        if tier == TIERS[0]:
            occupancy[bucket] += 1
            original.append(idx)
            continue
        slot = frame["height_bucket"], frame["window_bucket"]
        by_slot[slot].append(idx)
        if tier == TIERS[1]:
            clean.append(idx)
            clean_slots.add(slot)
        else:
            repairs[slot].append(idx)

    # Exclude unsupported repairs from both expanded arms. No C sample
    # could ever occupy a height/window slot absent from the B pool.
    for slot, indices in by_slot.items():
        if slot in clean_slots:
            for idx in indices:
                by_gap[gap_bucket(rows[idx])].append(idx)
    a = rng.sample(original, frame_budget)
    b = rng.sample(clean, frame_budget)
    slots = [(rows[i]["height_bucket"], rows[i]["window_bucket"]) for i in b]
    eligible = [j for j, slot in enumerate(slots) if slot in repairs]
    if not eligible:
        # Condition the random control on having at least one feasible repair.
        matched = [
            i for i in clean if (rows[i]["height_bucket"], rows[i]["window_bucket"]) in repairs
        ]
        if not matched:
            raise ValueError("no repairs matching sampled height/window slots")
        j = rng.randrange(frame_budget)
        b[j] = rng.choice(matched)
        slots[j] = rows[b[j]]["height_bucket"], rows[b[j]]["window_bucket"]
    else:
        j = rng.choice(eligible)
    repair = rng.choice(repairs[slots[j]])
    by_slot[slots[j]].remove(repair)
    for pool in by_slot.values():
        rng.shuffle(pool)
    c = [repair if k == j else by_slot[slot].pop() for k, slot in enumerate(slots)]
    d = []
    for pool in by_gap.values():
        rng.shuffle(pool)
    queue = [(occupancy[k], rng.random(), k) for k in by_gap]
    heapq.heapify(queue)
    for _ in range(frame_budget):
        count, _, key = heapq.heappop(queue)
        d.append(by_gap[key].pop())
        if by_gap[key]:
            heapq.heappush(queue, (count + 1, rng.random(), key))
    return dict(zip(ARMS, (a, b, c, d), strict=True))


class FCOSDetector:
    """Offline COCO_V1, trainable head only. Resolution is a side or (width, height)."""

    def __init__(self, checkpoint, device="cuda", resolution=512):
        import torch
        from torchvision.models.detection import fcos_resnet50_fpn

        with Path(checkpoint).open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != FCOS_SHA256:
                raise ValueError("expected the official FCOS ResNet50 FPN COCO_V1 checkpoint")
            stream.seek(0)
            weights = torch.load(stream, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.resolution = resolution
        width, height = (resolution, resolution) if isinstance(resolution, int) else resolution
        if min(width, height) < 1:
            raise ValueError("Positive detector dimensions required")
        self.model = fcos_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=min(width, height),
            max_size=max(width, height),
            fixed_size=(width, height),
        )
        self.model.load_state_dict(weights)
        self.model.backbone.requires_grad_(False)
        self.model.to(self.device).eval()

    def _tensor(self, rgb):
        import torch

        return torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, torch.float32).div_(255)

    def predict(self, images):
        import torch

        self.model.eval()
        with torch.inference_mode():
            outputs = self.model([self._tensor(rgb) for rgb in images])
        return [
            [
                {"label": label, "score": score, "bbox": box}
                for label, score, box in zip(
                    out["labels"].tolist(),
                    out["scores"].tolist(),
                    out["boxes"].tolist(),
                    strict=True,
                )
                if label in COCO_IDS
            ]
            for out in outputs
        ]

    def _training_sample(self, frame):
        import torch

        rgb = _rgb(frame)
        objects = list(_objects(frame))
        boxes = torch.tensor([box for _, _, box in objects], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([label for _, label, _ in objects], dtype=torch.int64)
        # FCOS applies the same fixed-size transform to RGB and boxes, and
        # maps inference coordinates back to the original camera image.
        return self._tensor(rgb), {
            "boxes": boxes.to(self.device),
            "labels": labels.to(self.device),
        }

    def fit(self, frames, *, seed, epochs, batch_size, lr):
        """Train with visible boxes as supervision. Include loading in step latency."""
        import torch

        if not frames or epochs < 1 or batch_size < 1 or not 0 < lr < math.inf:
            raise ValueError("invalid training budget")
        rng = random.Random(seed)
        torch.manual_seed(seed)
        self.model.train()
        self.model.backbone.eval()
        params = list(self.model.head.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        order = list(range(len(frames)))
        losses = []
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        for _ in range(epochs):
            rng.shuffle(order)
            for i in range(0, len(order), batch_size):
                batch = [self._training_sample(frames[j]) for j in order[i : i + batch_size]]
                images, targets = zip(*batch, strict=True)
                optimizer.zero_grad(set_to_none=True)
                loss = sum(self.model(list(images), list(targets)).values())
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite detector loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("non-finite trained parameters")
        self.model.eval()
        return {
            "frames": len(frames),
            "steps": len(losses),
            "mean_loss": float(np.mean(losses)),
            "step_ms": elapsed * 1000 / len(losses),
        }


@contextmanager
def _deterministic_cudnn():
    import torch

    backend = torch.backends.cudnn
    previous = backend.benchmark, backend.deterministic
    try:
        backend.benchmark, backend.deterministic = False, True
        yield
    finally:
        backend.benchmark, backend.deterministic = previous


def run_comparator(
    rows,
    test_pairs,
    checkpoint,
    *,
    frame_budget,
    device="cuda",
    resolution=512,
    epochs=1,
    batch_size=4,
    lr=1e-4,
    seeds=(17, 23, 41),
    replicates=1000,
):
    """Fit each arm from the identical checkpoint and evaluate the same held-out pairs.

    All training selections are locked before opening any test frame. No
    model selection, adaptive thresholding or test-derived gap analysis.
    """
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("expected three distinct training seeds")
    rows = split_by_parent(rows)
    test_ids = {r["parent_clip_id"] for r in rows if r["split"] == "test"}
    plans = {s: build_arm_plan(rows, frame_budget, s) for s in seeds}
    pairs = list(test_pairs)
    if not pairs or any(p["parent_clip_id"] not in test_ids for p in pairs):
        raise ValueError("expected pairs from the test split only")
    detector = FCOSDetector(checkpoint, device, resolution)
    initial = {k: v.detach().cpu().clone() for k, v in detector.model.head.state_dict().items()}
    runs = {arm: [] for arm in ARMS}
    for s, plan in plans.items():
        for arm, indices in plan.items():
            detector.model.head.load_state_dict(initial)
            frames = [rows[i] for i in indices]
            with _deterministic_cudnn():
                training = detector.fit(frames, seed=s, epochs=epochs, batch_size=batch_size, lr=lr)
                evaluation = evaluate_pairs(
                    pairs, detector, batch_size=batch_size, replicates=replicates
                )
            runs[arm].append(
                {
                    "seed": s,
                    "indices": indices,
                    "tiers": dict(Counter(r["tier"] for r in frames)),
                    "training": training,
                    "evaluation": evaluation,
                }
            )
    return {
        "budget": {
            "frames": frame_budget,
            "epochs": epochs,
            "batch_size": batch_size,
            "resolution": resolution,
            "optimizer": "AdamW",
            "lr": lr,
            "augmentation": "none",
            "deterministic_cudnn": True,
            "seeds": list(seeds),
            "confidence": CONFIDENCE,
            "checkpoint_sha256": FCOS_SHA256,
        },
        "runs": runs,
        "contrasts": compare_arms(runs, replicates=replicates),
    }
