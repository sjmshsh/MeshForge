"""Controlled two-frame depth and scene-flow study on audited CDD replays.

Run with python -m meshforge.dynamic4d.downstream_recipe_4d train --help.
Training requires the annotate extra, a local DINOv2 Base, and one visible GPU.
Replay needs only the base dependencies and the public score ledger.
Geometry uses OpenCV axes, metric Z and half-integer pixel centres. Flow
includes ego motion: P(t+1) in the next camera minus P(t) in the current one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from meshforge._digest import file_hexdigest
from meshforge.ad_worldmodel import audit_visual_frames
from meshforge.sequence.cdd_adapter import (
    CDD_REPO,
    CDD_REVISION,
    CORE_PARTS,
    FRONT_CAMERAS,
    MAP_PARTS,
    cdd_rights,
)
from meshforge.sequence.replay import PROCEDURAL
from meshforge.sequence.sanitizer_v11 import public_record_allowed
from meshforge.streaming import NodeHealthGuard

ARMS = (
    "raw_dirty_4d",
    "curated_clean_4d",
    "curated_plus_10pct_4d_synth",
    "replace_30pct_4d_synth",
)
SEEDS = (17, 42, 73)
METRICS = ("AbsRel", "delta_1.25", "EPE3D_m", "Acc_0.10m", "Acc_0.25m", "ATE_3d_m", "actor_EPE3D_m")
STEPS, BATCH = 400, 8
FRAMES, TICK_NS = 24, 100_000_000
HEIGHT, WIDTH = 108, 192
IMAGE_SIZE = (448, 252)
BOOTSTRAPS, BOOTSTRAP_SEED = 1000, 2020
HORIZON = 5
TRAIN = 40


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Monitor:
    """Fail closed before work, during ingestion, and between GPU batches."""

    def __init__(self):
        self.guard = NodeHealthGuard(
            disk_paths=("/tmp", "/workspace"),
            max_load1=32,
            max_load_ratio=1,
            max_ram_pct=35,
            min_free_disk_gb=150,
            max_gpu_vram_pct=66,
            max_gpu_temp_c=80,
        )
        self.peak = {}
        self.low = {}
        self.poll(force=True)

    def poll(self, force=False):
        if force:
            self.guard.check()
        else:
            self.guard.poll()
        sample = self.guard.last_sample
        if not sample.gpus:
            raise RuntimeError("Missing GPU telemetry")
        for name, value in {
            "load1": sample.load1,
            "ram_pct": sample.ram_pct,
            "gpu_temp_c": max(g.temperature_c for g in sample.gpus),
            "gpu_vram_pct": max(g.vram_pct for g in sample.gpus),
            "process_rss_gib": sample.peak_rss_gb,
        }.items():
            self.peak[name] = max(value, self.peak.get(name, 0))
        for path, free in sample.free_disk_gb.items():
            key = "min_free_" + Path(path).name + "_gib"
            self.low[key] = min(free, self.low.get(key, free))


@dataclass(frozen=True)
class Clip:
    rgb: np.ndarray  # T, H, W, RGB
    depth: np.ndarray  # T, h, w
    ids: np.ndarray  # 0 = environment, 1 and 2 = rigid vehicles
    k: np.ndarray  # intrinsics on the depth grid
    cameras: np.ndarray  # T, 4, 4, camera to world
    poses: np.ndarray  # T, 2, 4, 4, object to world
    rgb_ns: np.ndarray


def _verified_path(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Unexpected link or path")
    return path


def _candidates(renders: Path, source: Path, monitor: Monitor):
    """One audited baseline per drive. Reject inconsistent or mixed lineage."""
    catalog = _read(_verified_path(source, "manifest.json"))
    rights = cdd_rights(CDD_REVISION).to_dict()
    if not (
        catalog["repo_id"] == CDD_REPO
        and catalog["revision"] == CDD_REVISION
        and catalog["rights"] == rights
        and catalog["parts"] == list(CORE_PARTS + MAP_PARTS[:2])
    ):
        raise ValueError("Expected the pinned public CDD subset")
    accepted = {}
    rows = _read(_verified_path(renders, "index.json"))["pairs"]
    for row in sorted(rows, key=lambda x: x["pair_id"]):
        monitor.poll()
        pair = row["pair_id"]
        if row["passed"] is not True:
            continue
        if not re.fullmatch(r"[0-9a-f]{24}", pair):
            raise ValueError("Unexpected pair ID")
        folder = _verified_path(renders, pair)
        replay = _read(_verified_path(folder, "replay.json"))
        intervention = replay["intervention"]
        parent = intervention["parent_group"]
        if parent in accepted:
            continue
        manifest = _read(_verified_path(folder, "manifest.json"))
        qc = _read(_verified_path(folder, "qc.json"))
        seq = manifest["sequence_id"]
        lineage = replay["lineage"]
        origins = lineage["ancestors"]
        if not (
            public_record_allowed(manifest)
            and public_record_allowed(lineage)
            and public_record_allowed(intervention)
            and manifest["rights"] == lineage["rights"] == intervention["rights"] == rights
            and origins == manifest["ancestors"]
            and len(origins) == 3
            and origins[:2] == [rights, PROCEDURAL.to_dict()]
            and origins[2]["license_id"] == "CC0-1.0"
            and origins[2]["upstream_url"] == "https://polyhaven.com/a/furry_clouds"
            and manifest["source_lineage"] == lineage["source_lineage"]
            and qc["passed"] is True
            and qc["pair_id"] == manifest["pair_id"] == intervention["pair_id"] == pair
            and seq == intervention["sequence_id"]
            and re.fullmatch(r"[0-9a-f-]{36}_\d+_\d+", seq)
            and seq in catalog["clip_keys"]
            and seq.split("_")[0] == parent
            and replay["mined_camera"] in FRONT_CAMERAS
        ):
            raise ValueError("Unverified render, parent, or license")
        hashes = manifest["source_lineage"]["sha256"]
        if set(hashes) != {f"{part}/{seq}.tar" for part in catalog["parts"]}:
            raise ValueError("Incomplete source hashes")
        for name, expected in hashes.items():
            with _verified_path(source, name).open("rb") as stream:
                if catalog["sha256"][name] != expected or file_hexdigest(stream) != expected:
                    raise ValueError("Source checksum mismatch")
        accepted[parent] = (folder, manifest, replay["mined_camera"])
    return accepted


def split_drives(families: dict[str, set[str]], train=TRAIN):
    """Hash-ranked whole drives with no repeated vehicle geometry across splits."""
    parents = sorted(families, key=lambda key: _digest("split-4d/" + key))
    if not 0 < train < len(parents) or not all(families.values()):
        raise ValueError("Need independent drives and object families")
    fit, test = parents[:train], parents[train:]
    seen = set().union(*(families[k] for k in fit))
    if any(seen & families[k] for k in test):
        raise ValueError("Object family crosses drive split")
    return fit, test


def _cdd_clip(folder: Path, manifest: dict, camera: str, monitor: Monitor) -> Clip:
    frames = manifest["frames"]
    actors = manifest["actors"]
    names = sorted(actors, key=lambda key: actors[key]["instance_id"])
    if [actors[k]["instance_id"] for k in names] != [1, 2]:
        raise ValueError("Expected two labeled actors")
    views = [v for v in manifest["views"] if v["variant"] == "A" and v["camera"] == camera]
    views.sort(key=lambda v: v["index"])
    if len(views) != FRAMES or len(frames) != FRAMES:
        raise ValueError("Incomplete render")
    k = np.array(frames[0]["cameras"][camera]["K"])
    rgb, depth, ids, cameras, poses = [], [], [], [], []
    for t, (frame, view) in enumerate(zip(frames, views)):
        monitor.poll()
        sensor = frame["cameras"][camera]
        rel = f"A/{t:06d}/{camera}"
        if not (
            view["path"] == rel
            and view["index"] == frame["index"] == t
            and frame["timestamp_ns"] == view["timestamp_ns"] == t * TICK_NS
            and np.array_equal(k, sensor["K"])
        ):
            raise ValueError("Misaligned RGB, clock or pose")
        with Image.open(_verified_path(folder, rel, "rgb.png")) as image:
            if image.size != (960, 540):
                raise ValueError("Unexpected render size")
            rgb.append(
                np.asarray(image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BICUBIC))
            )
        # Odd stride preserves native pixel centres without interpolating labels.
        for array, filename in ((depth, "z_depth_m.npy"), (ids, "instance_id.npy")):
            raw = np.load(_verified_path(folder, rel, filename), allow_pickle=False)
            if raw.shape != (540, 960):
                raise ValueError("Unexpected raster")
            array.append(raw[2::5, 2::5].copy())
        cameras.append(sensor["T_world_sensor"])
        poses.append([frame["poses"][key] for key in names])
    k[:2] /= 5
    return Clip(
        np.stack(rgb),
        np.stack(depth),
        np.stack(ids),
        k,
        np.array(cameras),
        np.array(poses),
        np.arange(FRAMES) * TICK_NS,
    )


def _rays(k, h, w):
    y, x = np.indices((h, w), dtype=float) + 0.5
    return np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T


def _raycast(rays, centers, sizes, ego_z):
    """Pinhole ray intersections with a road and two translating rigid solids."""
    x, y, _ = rays.transpose(2, 0, 1)
    road_z = 1.45 / np.maximum(y, 1e-8)
    z = np.where(road_z <= 180, road_z, 0)
    labels = np.zeros_like(z, dtype=np.uint8)
    rgb = np.full((*z.shape, 3), [159, 193, 224], dtype=np.uint8)
    rgb[z > 0] = (89, 91, 96)
    stripes = (abs((x * z + 1.8) % 3.6 - 1.8) < 0.075) & ((z + ego_z) % 7 < 3)
    rgb[stripes & (z > 0)] = (218, 220, 218)
    for i, (center, size) in enumerate(zip(centers, sizes), 1):
        a = (center - size / 2) / rays
        b = (center + size / 2) / rays
        near = np.minimum(a, b).max(axis=2)
        far = np.maximum(a, b).min(axis=2)
        hit = (near > 0) & (near <= far) & ((z == 0) | (near < z))
        z[hit] = near[hit]
        labels[hit] = i
        rgb[hit] = (179, 81, 40) if i == 1 else (48, 101, 156)
        rgb[hit & (y * z < center[1] - 0.06 * size[1])] = (42, 54, 65)
        rgb[hit & (y * z > 1.28)] = (31, 34, 38)
    return rgb, z.astype(np.float32), labels


def procedural_clip(index: int) -> Clip:
    """Original analytic sequences with bounded speeds, contact and lane separation."""
    rng = np.random.default_rng(15000 + index)
    k = np.array([[94.0, 0, 96.0], [0, 94.0, 74.0], [0, 0, 1.0]])
    rays = _rays(k, HEIGHT, WIDTH)
    sizes = rng.uniform((1.7, 1.4, 3.8), (2.2, 2.3, 5.4), (2, 3))
    seconds = np.arange(FRAMES) * 0.1
    speed = rng.uniform(5, 29)
    cameras = np.tile(np.eye(4), (FRAMES, 1, 1))
    cameras[:, 2, 3] = speed * seconds
    poses = np.tile(np.eye(4), (FRAMES, 2, 1, 1))
    centers = poses[:, :, :3, 3]
    centers[:, :, 0] = [-1.85, 1.85]
    centers[:, :, 1] = 1.45 - sizes[:, 1] / 2
    speeds = speed + rng.uniform(-3, 5, 2)
    centers[:, :, 2] = rng.uniform(15, 36, 2) + seconds[:, None] * speeds
    relative = centers - cameras[:, None, :3, 3]
    if not (
        np.allclose(centers[:, :, 1] + sizes[:, 1] / 2, 1.45)
        and np.all(np.diff(centers[:, :, 0], axis=1) > sizes[:, 0].sum() / 2)
        and np.all(relative[:, :, 2] > sizes[:, 2] / 2)
        and np.max(np.linalg.norm(np.diff(centers, axis=0), axis=-1)) < 3.5
        and np.allclose(np.diff(centers, n=2, axis=0), 0)
    ):
        raise ValueError("Invalid procedural kinematics")
    rgb, depth, ids = zip(
        *(_raycast(rays, c, sizes, z) for c, z in zip(relative, cameras[:, 2, 3]))
    )
    resized = [
        np.asarray(Image.fromarray(a).resize(IMAGE_SIZE, Image.Resampling.BICUBIC)) for a in rgb
    ]
    return Clip(
        np.stack(resized),
        np.stack(depth),
        np.stack(ids),
        k,
        cameras,
        poses,
        np.arange(FRAMES) * TICK_NS,
    )


def temporal_gate(clip: Clip) -> tuple[str, ...]:
    """Detect failures from observed clocks, object acceleration and exposure."""
    if not (
        np.isfinite(clip.depth).all()
        and np.isfinite(clip.poses).all()
        and np.isfinite(clip.cameras).all()
        and np.isin(clip.ids, [0, 1, 2]).all()
    ):
        raise ValueError("Invalid geometry")
    issues = []
    if not np.array_equal(clip.rgb_ns, np.arange(FRAMES) * TICK_NS):
        issues.append("desync")
    jumps = np.diff(clip.poses[:, :, :3, 3], n=2, axis=0)
    if np.linalg.norm(jumps, axis=-1).max() > 1.0:
        issues.append("pose_jump")
    visual = audit_visual_frames(("view", t * TICK_NS, a) for t, a in enumerate(clip.rgb))
    if "flicker" in visual.issues:
        issues.append("flicker")
    return tuple(issues)


def corrupt(clip: Clip, defect: str, offset=1) -> Clip:
    """Apply only training faults. Preserve the audited master for repair."""
    if defect == "desync" and offset in (1, 2):
        idx = np.arange(FRAMES)
        idx[5:20] += offset
        return replace(clip, rgb=clip.rgb[idx], rgb_ns=clip.rgb_ns[idx])
    if defect == "flicker":
        rgb = clip.rgb.copy()
        rgb[4:20:2] = (rgb[4:20:2] * 0.35).astype(np.uint8)
        return replace(clip, rgb=rgb)
    if defect == "pose_jump":
        poses = clip.poses.copy()
        poses[5:21:5, :, 0, 3] += 2.5
        return replace(clip, poses=poses)
    raise ValueError("Unknown temporal defect")


def _motions(clip: Clip):
    # Each transform takes coordinates from camera t to t+1 for one rigid body.
    background = np.tile(np.eye(4), (len(clip.depth), 1, 1, 1))
    bodies = np.concatenate((background, clip.poses), axis=1)
    camera_from_body = np.linalg.inv(clip.cameras)[:, None] @ bodies
    return camera_from_body[1:] @ np.linalg.inv(camera_from_body[:-1])


def _valid(depth):
    return (depth >= 0.5) & (depth <= 80)


def scene_flow(clip: Clip) -> np.ndarray:
    """Metric 3D displacement on the source raster, including later occlusions."""
    rays = _rays(clip.k, *clip.depth.shape[1:])
    points = clip.depth[:-1, ..., None] * rays
    flow = np.zeros_like(points, dtype=np.float32)
    for label, transforms in enumerate(_motions(clip).transpose(1, 0, 2, 3)):
        valid = (clip.ids[:-1] == label) & _valid(clip.depth[:-1])
        for i, transform in enumerate(transforms):
            p = points[i, valid[i]]
            flow[i, valid[i]] = p @ transform[:3, :3].T + transform[:3, 3] - p
    return flow


def _project(xyz, k):
    xy = xyz @ k[:2].T
    return xy / xyz[:, 2:].clip(min=1e-6)


def visible_tracks(clip: Clip):
    """Five-step exact rigid trajectories with a depth and instance visibility test."""
    h, w = clip.depth.shape[1:]
    rays = _rays(clip.k, h, w)
    motions = _motions(clip)
    tracks = {}
    for t in range(0, len(clip.depth) - HORIZON, HORIZON):
        valid = _valid(clip.depth[t])
        ids = clip.ids[t, valid]
        xyz = rays[valid] * clip.depth[t, valid, None]
        path = [xyz]
        keep = np.ones(len(ids), bool)
        for j in range(t, t + HORIZON):
            m = motions[j, ids]
            xyz = (m[:, :3, :3] @ xyz[..., None])[..., 0] + m[:, :3, 3]
            u, v = _project(xyz, clip.k).T
            keep &= (u >= 0) & (u < w) & (v >= 0) & (v < h) & _valid(xyz[:, 2])
            x = u.astype(int).clip(0, w - 1)
            y = v.astype(int).clip(0, h - 1)
            keep &= ids == clip.ids[j + 1, y, x]
            keep &= np.isclose(xyz[:, 2], clip.depth[j + 1, y, x], rtol=0.10, atol=0.2)
            path.append(xyz)
        if keep.any():
            tracks[t] = np.stack(path)[:, keep]
    if not tracks:
        raise ValueError("Sequence has no visible five-step tracks")
    return tracks


def track_ate(pred_flow, k, tracks):
    """RMS 3D drift. Integrate from true XYZ using predicted projections only.

    Sample the nearest pixel, extending border values beyond the image. Freeze
    estimates behind the camera. No model-dependent rejection or realignment.
    """
    h, w = pred_flow.shape[1:3]
    total, count = 0.0, 0
    for start, reference in tracks.items():
        estimate = reference[0].copy()
        for step, target in enumerate(reference[1:]):
            u, v = _project(estimate, k).T.astype(int)
            delta = pred_flow[start + step, v.clip(0, h - 1), u.clip(0, w - 1)]
            estimate += delta * (estimate[:, 2:] > 0)
            total += np.square(estimate - target).sum()
            count += len(estimate)
    return float(np.sqrt(total / count))


def sequence_metrics(pred_depth, pred_flow, clip, flow, tracks):
    depth = clip.depth[:-1]
    valid = _valid(depth)
    if not valid.any() or not np.isfinite(pred_depth).all() or not np.isfinite(pred_flow).all():
        raise ValueError("Invalid predictions or empty sequence")
    z, p = depth[valid], pred_depth[valid]
    if (p <= 0).any():
        raise ValueError("Expected positive metric depths")
    error = np.linalg.norm(pred_flow[valid] - flow[valid], axis=1)
    actors = clip.ids[:-1][valid] != 0
    if not actors.any():
        raise ValueError("Missing actor observations")
    values = (
        (abs(p - z) / z).mean(),
        (np.maximum(p / z, z / p) < 1.25).mean(),
        error.mean(),
        (error < 0.1).mean(),
        (error < 0.25).mean(),
        track_ate(pred_flow, clip.k, tracks),
        error[actors].mean(),
    )
    return {k: round(float(v), 9) for k, v in zip(METRICS, values)}


def frozen_encoder(path):
    """Load only local DINOv2 Base weights, never a remote implementation."""
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(path, local_files_only=True)
    if (model.config.hidden_size, model.config.patch_size, model.config.num_hidden_layers) != (
        768,
        14,
        12,
    ):
        raise ValueError("Expected DINOv2 Base")
    return model.eval().requires_grad_(False).cuda()


def patch_tokens(encoder, frames, monitor):
    """Cache dense features once, keeping both times separate until training."""
    import torch

    tokens = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(frames), BATCH):
            monitor.poll()
            pixels = torch.from_numpy(frames[i : i + BATCH]).cuda().float() / 255
            pixels -= pixels.new_tensor([0.485, 0.456, 0.406])
            pixels /= pixels.new_tensor([0.229, 0.224, 0.225])
            dense = encoder(pixel_values=pixels.permute(0, 3, 1, 2)).last_hidden_state[:, 1:]
            grid = dense.transpose(1, 2).reshape(len(pixels), 768, HEIGHT // 6, WIDTH // 6)
            tokens.append(grid.bfloat16().contiguous())
    return torch.cat(tokens)


def make_decoder(channels=768):
    """Return a trainable shared projection, local matching volume and dual heads."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    def conv(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.SiLU()
        )

    def head(outputs):
        return nn.Sequential(
            conv(48, 32), nn.Conv2d(32, outputs * 9, 3, padding=1), nn.PixelShuffle(3)
        )

    class TemporalDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Sequential(nn.Conv2d(channels, 64, 1), nn.GroupNorm(8, 64), nn.SiLU())
            self.fusion = nn.Sequential(
                conv(3 * 64 + 9 + 2, 128),
                conv(128, 96),
                nn.Conv2d(96, 48 * 4, 3, padding=1),
                nn.PixelShuffle(2),
            )
            self.depth = head(1)
            self.flow = head(3)

        def forward(self, first, second):
            a, b = self.project(torch.cat((first, second)).float()).chunk(2)
            h, w = a.shape[-2:]
            # A trainable matching cost for every shift within one patch.
            q = F.normalize(a, dim=1)
            key = F.pad(F.normalize(b, dim=1), (1, 1, 1, 1))
            costs = [
                (q * key[:, :, y : y + h, x : x + w]).sum(1, keepdim=True)
                for y in range(3)
                for x in range(3)
            ]
            grid = torch.meshgrid(
                torch.linspace(-1, 1, h, device=a.device),
                torch.linspace(-1, 1, w, device=a.device),
                indexing="ij",
            )
            coords = torch.stack(grid).expand(len(a), -1, -1, -1)
            fused = self.fusion(torch.cat((a, b, b - a, *costs, coords), dim=1))
            return 8 * F.softplus(self.depth(fused)) + 0.1, self.flow(fused)

    return TemporalDecoder()


def joint_loss(pred_depth, pred_flow, depth, flow, ids):
    """Metric L1 and depth gradients plus actor-balanced flow and spatial TV."""
    import torch

    def mean(x, mask):
        return torch.where(mask, x.abs(), 0.0).sum() / (mask.sum().clamp(min=1) * x.shape[1])

    valid = (depth >= 0.5) & (depth <= 80)
    dz, df = pred_depth - depth, pred_flow - flow
    depth_loss = mean(dz, valid)
    flow_loss = mean(df, valid) + mean(df, valid & (ids != 0))
    for axis in (2, 3):
        left, right = valid.unfold(axis, 2, 1).unbind(-1)
        adjacent = left & right
        depth_loss = depth_loss + 0.25 * mean(dz.diff(dim=axis), adjacent)
        interior = adjacent & (ids.diff(dim=axis) == 0)
        flow_loss = flow_loss + 0.05 * mean(pred_flow.diff(dim=axis), interior)
    return 0.1 * depth_loss + flow_loss


def recipe_plan(real, synth):
    """Keep real slots aligned between arms and fix replacements across seeds."""
    if len(real) != TRAIN or len(synth) != 12 or len(set(real + synth)) != TRAIN + 12:
        raise ValueError("Need 40 unique baselines and 12 independent synthetic sequences")
    slots = sorted(range(TRAIN), key=lambda i: _digest("replace/" + real[i]))[:12]
    mixed = real.copy()
    for slot, key in zip(slots, synth):
        mixed[slot] = key
    return dict(zip(ARMS, (real.copy(), real.copy(), real + synth[:4], mixed)))


def sample_schedule(seed, count):
    """Shuffle complete pair epochs, then truncate to the fixed update budget."""
    rng = np.random.default_rng(seed)
    pairs = count * (FRAMES - 1)
    total = STEPS * BATCH
    order = np.concatenate([rng.permutation(pairs) for _ in range((total + pairs - 1) // pairs)])
    return np.stack(np.divmod(order[:total], FRAMES - 1), axis=1).reshape(STEPS, BATCH, 2)


def _exposures(members, order):
    counts = Counter(members[i].startswith("analytic-") for i in order[..., 0].ravel())
    return {"synthetic_pairs": counts[True], "baseline_pairs": counts[False]}


def _prepare(renders, source, encoder, monitor):
    import torch

    data = _candidates(renders.resolve(), source.resolve(), monitor)
    families = {
        k: {json.dumps(a["lwh_m"]) for a in m["actors"].values()} for k, (_, m, _) in data.items()
    }
    fit, test = split_drives(families)
    if len(test) < 24:
        raise ValueError("Need at least 24 independent evaluation drives")

    real = [_digest(p) for p in fit]
    synth = [f"analytic-{i:02d}" for i in range(12)]
    plan = recipe_plan(real, synth)
    defects = sorted(real, key=lambda k: _digest("fault/" + k))[:10]
    repairs, held, evidence = {}, {}, {}
    bank, tokens, targets = {}, [], []

    def store(key, clip):
        bank[key] = len(tokens)
        tokens.append(patch_tokens(encoder, clip.rgb, monitor))
        packed = np.concatenate(
            (
                clip.depth[:-1, ..., None],
                scene_flow(clip),
                clip.ids[:-1, ..., None].astype(np.float32),
            ),
            axis=-1,
        )
        targets.append(torch.from_numpy(packed).permute(0, 3, 1, 2).contiguous().cuda())

    for n, parent in enumerate(fit + test):
        monitor.poll()
        key = _digest(parent)
        clip = _cdd_clip(*data[parent], monitor)
        if temporal_gate(clip):
            raise ValueError("Clean reference failed temporal QC")
        evidence[key] = {
            "pair": data[parent][0].name,
            "families": sorted(map(_digest, families[parent])),
        }
        if parent in test:
            flow = scene_flow(clip)
            tracks = visible_tracks(clip)
            held[key] = (patch_tokens(encoder, clip.rgb, monitor), clip, flow, tracks)
            valid = _valid(clip.depth[:-1])
            evidence[key].update(
                valid_pixels=int(valid.sum()),
                actor_pixels=int((valid & (clip.ids[:-1] != 0)).sum()),
                tracks=sum(v.shape[1] for v in tracks.values()),
                zero_flow_epe_m=float(np.linalg.norm(flow[valid], axis=-1).mean()),
            )
        else:
            raw = clip
            if key in defects:
                j = defects.index(key)
                defect = ("flicker", "desync", "pose_jump")[j % 3]
                raw = corrupt(clip, defect, 1 + j % 2)
            # Route on the observed gates. Recovery uses the audited master,
            # which is available here because defects are controlled injections.
            issues = temporal_gate(raw)
            if issues:
                repairs[key] = issues
                store("raw/" + key, raw)
                clean = clip
            else:
                clean = raw
            store(key, clean)
        if (n + 1) % 10 == 0:
            print(f"Encoded {n + 1} baseline clips", flush=True)
    if set(repairs) != set(defects):
        raise ValueError("Incomplete repair or false positive")
    for i, key in enumerate(synth):
        monitor.poll()
        clip = procedural_clip(i)
        if temporal_gate(clip):
            raise ValueError("Synthetic clip failed temporal QC")
        store(key, clip)
    ledger = {"plan": plan, "repairs": repairs, "evidence": evidence, "test": list(held)}
    return ledger, held, (bank, torch.stack(tokens), torch.stack(targets))


def _fit(seed, arm, members, cache, monitor):
    import torch

    bank, tokens, targets = cache
    torch.manual_seed(seed)
    net = make_decoder().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=5e-5)
    order = sample_schedule(seed, len(members))
    exposures = _exposures(members, order)
    slots = [bank.get("raw/" + k, bank[k]) if arm == ARMS[0] else bank[k] for k in members]
    order[..., 0] = np.array(slots)[order[..., 0]]
    losses = []
    for batch in torch.from_numpy(order).cuda():
        monitor.poll()
        i, t = batch.unbind(-1)
        depth, flow, ids = targets[i, t].split([1, 3, 1], dim=1)
        pred = net(tokens[i, t], tokens[i, t + 1])
        loss = joint_loss(*pred, depth, flow, ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.detach())
    values = torch.stack(losses).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite training loss")
    return net.eval(), {
        **exposures,
        "first_20_loss": float(values[:20].mean()),
        "last_20_loss": float(values[-20:].mean()),
    }


def predict(net, tokens):
    """Run adjacent pairs only. Return Z and XYZ flow in metres as NumPy arrays."""
    import torch

    with torch.inference_mode():
        z, flow = zip(
            *(net(a, b) for a, b in zip(tokens[:-1].split(BATCH), tokens[1:].split(BATCH)))
        )
        return torch.cat(z)[:, 0].cpu().numpy(), torch.cat(flow).permute(0, 2, 3, 1).cpu().numpy()


def _score(net, held, monitor):
    result = {}
    for key, (features, clip, flow, tracks) in held.items():
        monitor.poll()
        result[key] = sequence_metrics(*predict(net, features), clip, flow, tracks)
    return result


def summarize(scores, test):
    """Pair by drive and seed. Resample drives after averaging the seed deltas."""
    seeds = list(map(str, SEEDS))
    if not test or len(set(test)) != len(test) or set(scores) != set(seeds):
        raise ValueError("Expected unique test drives and all seeds")
    for seed in seeds:
        if set(scores[seed]) != set(ARMS):
            raise ValueError("Incomplete arm set")
        for arm in ARMS:
            rows = scores[seed][arm]
            if set(rows) != set(test) or any(set(r) != set(METRICS) for r in rows.values()):
                raise ValueError("Unpaired sequence or missing endpoint")
    data = np.array(
        [[[[scores[s][a][d][m] for m in METRICS] for d in test] for a in ARMS] for s in seeds],
        dtype=float,
    )
    if not np.isfinite(data).all():
        raise ValueError("Invalid score")
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(test), size=(BOOTSTRAPS, len(test)))

    def metrics(values):
        return dict(zip(METRICS, np.round(values, 9).tolist()))

    runs = data.mean(axis=2)
    by_seed = {s: {a: metrics(v) for a, v in zip(ARMS, row)} for s, row in zip(seeds, runs)}
    means = {a: metrics(v) for a, v in zip(ARMS, runs.mean(axis=0))}
    paired = {}
    for label, i, j in (
        ("curated_minus_raw", 1, 0),
        ("plus_10pct_minus_curated", 2, 1),
        ("replace_30pct_minus_curated", 3, 1),
    ):
        diff = (data[:, i] - data[:, j]).mean(axis=0)
        lo, hi = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975], axis=0)
        paired[label] = {"delta": metrics(diff.mean(axis=0)), "lo": metrics(lo), "hi": metrics(hi)}
    return {"by_seed": by_seed, "means": means, "paired": paired}


def _canonical(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def replay(ledger):
    """Return canonical bytes with every aggregate recomputed from per-drive scores."""
    test = ledger["test"]
    plan = ledger["plan"]
    if any(set(test).intersection(members) for members in plan.values()):
        raise ValueError("Drive crosses split")
    expected = recipe_plan(plan[ARMS[1]], [f"analytic-{i:02d}" for i in range(12)])
    if plan != expected:
        raise ValueError("Unexpected coverage or recipe membership")
    fit = plan[ARMS[1]]
    evidence = ledger["evidence"]
    if set(evidence) != set(fit + test) or len({v["pair"] for v in evidence.values()}) != len(
        evidence
    ):
        raise ValueError("Missing or repeated source")
    shapes = {family for k in fit for family in evidence[k]["families"]}
    if not all(v["families"] for v in evidence.values()) or any(
        shapes.intersection(evidence[k]["families"]) for k in test
    ):
        raise ValueError("Missing or shared object family")
    if set(ledger["repairs"]) != set(sorted(fit, key=lambda k: _digest("fault/" + k))[:10]):
        raise ValueError("Unexpected repaired drives")
    for seed in SEEDS:
        for arm, members in plan.items():
            row = ledger["training"][str(seed)][arm]
            counts = _exposures(members, sample_schedule(seed, len(members)))
            if any(row[k] != v for k, v in counts.items()):
                raise ValueError("Training exposure mismatch")
    protocol = ledger["protocol"]
    if (
        protocol["bootstrap"],
        protocol["bootstrap_seed"],
        protocol["steps"],
        protocol["batch"],
        tuple(protocol["seeds"]),
    ) != (BOOTSTRAPS, BOOTSTRAP_SEED, STEPS, BATCH, SEEDS):
        raise ValueError("Incompatible training or bootstrap protocol")
    summary = summarize(ledger["scores"], test)
    return _canonical({**ledger, "summary": summary})


def train(renders, source, model, output):
    """Fit fresh final-step models without selecting on the held-out sequences."""
    if os.environ.get("OMP_NUM_THREADS") != "4":
        raise RuntimeError("Set OMP_NUM_THREADS=4")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    monitor = Monitor()
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.55)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    with (model / "model.safetensors").open("rb") as stream:
        weight_digest = file_hexdigest(stream)
    encoder = frozen_encoder(model)
    monitor.poll(force=True)
    ledger, held, cache = _prepare(renders, source, encoder, monitor)
    del encoder
    ledger.update(
        rights=cdd_rights(CDD_REVISION).to_dict(),
        protocol={
            "encoder": "facebook/dinov2-base",
            "weights_sha256": weight_digest,
            "seeds": SEEDS,
            "frames": FRAMES,
            "hz": 10,
            "grid": [HEIGHT, WIDTH],
            "steps": STEPS,
            "batch": BATCH,
            "bootstrap": BOOTSTRAPS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "track_steps": HORIZON,
            "primary": "EPE3D_m",
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        training={},
        scores={},
    )
    print(f"Ready: {len(held)} held out, {len(ledger['repairs'])} repaired", flush=True)
    for seed in SEEDS:
        scores = ledger["scores"][str(seed)] = {}
        training = ledger["training"][str(seed)] = {}
        for arm in ARMS:
            monitor.poll(force=True)
            net, info = _fit(seed, arm, ledger["plan"][arm], cache, monitor)
            training[arm] = info
            scores[arm] = _score(net, held, monitor)
            if seed == 42 and arm == ARMS[1]:
                torch.save(net.state_dict(), output / "curated_42.pt")
            print(seed, arm, info, flush=True)
    monitor.poll(force=True)
    ledger["telemetry"] = dict(
        **monitor.peak,
        **monitor.low,
        gpus_used=1,
        omp_threads=4,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    (output / "public_metrics.json").write_bytes(replay(ledger))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    for name in ("renders", "source", "model", "output"):
        fit.add_argument("--" + name, type=Path, required=True)
    check = commands.add_parser("replay")
    check.add_argument("ledger", type=Path)
    check.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        train(args.renders, args.source, args.model, args.output)
    else:
        result = replay(_read(args.ledger))
        if result != args.ledger.read_bytes():
            raise ValueError("Offline replay differs from ledger")
        if args.output:
            args.output.write_bytes(result)
        print("Byte-identical paired replay", hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    main()
