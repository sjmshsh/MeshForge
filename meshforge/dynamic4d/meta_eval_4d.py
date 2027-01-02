"""Paired, single-factor 4D calibration on articulated objects and CDD tracks.

Run python -m meshforge.dynamic4d.meta_eval_4d --help for GPU scoring or CPU
replay. The judges receive observations only, never the treatment or severity.
Units are metres, seconds and pixels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from meshforge.eval.calibration import rank_diagnostics
from meshforge.eval.replay import cluster_means
from meshforge.sequence.cdd_adapter import CDD_REVISION, cdd_rights, ingest_cdd_clip

DEFECTS = {
    "temporal_flicker": (0.05, 0.15, 0.35),
    "cross_cam_desync": (1, 2, 4),
    "teleport_penetration": (0.15, 0.50, 1.50),
    "gravity_violation_hover": (0.08, 0.25, 0.80),
    "skinning_tear_spike": (1.5, 3.0, 6.0),
    "action_text_mismatch": ("speed", "opposite_phase", "wrong_category"),
}
CONTROLS = ("smooth_fade", "smooth_acceleration", "camera_orbit")
CONDITIONS = (
    ("clean", 0),
    *((name, 0) for name in CONTROLS),
    *((name, tier) for name in DEFECTS for tier in range(1, 4)),
)
# Fixed engineering tolerances at the declared resolution and cadence. The two
# embedding scores use the lower 5th percentile of other clean sequences.
CUTOFFS = {
    "reproj_4d_px": 1.0,
    "flow_cycle_err": 0.5,
    "kinematic_jerk": 120.0,
    "gravity_residual_m": 0.05,
    "skinning_stretch_p99": 1.25,
    "temporal_flicker_score": 0.035,
    "dinov2_smoothness": None,
    "siglip_alignment": None,
    "qwen_defect": 0.5,
}
MODELS = (
    "facebook/dinov2-base",
    "google/siglip-so400m-patch14-384",
    "Qwen/Qwen2.5-VL-7B-Instruct",
)
HZ, FRAMES, LEAD = 10, 12, 4
TIME = np.arange(-LEAD, FRAMES) / HZ
SIZE = 196
FILMSTRIP_FRAMES = (0, 3, 5, 6, 8, 11)
_CORNERS = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) / 2
_FACES = np.array(
    [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
)
_EDGES = np.array([(a, a ^ bit) for bit in (1, 2, 4) for a in range(8) if not a & bit])
_PALETTE = ((30, 132, 171), (200, 79, 40), (32, 144, 116), (118, 94, 179), (215, 150, 34))
_ROAD_CAPTIONS = (
    "The car drives forward along the road.",
    "The car races forward at over 100 miles per hour.",
    "The car reverses down the road.",
    "A bird flaps its wings and takes off.",
)


@dataclass(frozen=True)
class Sequence:
    """Local ground plane z=0. Includes four earlier exposures for camera lag."""

    base: str
    source: str
    vertices: np.ndarray  # time, component, corner, xyz
    root: np.ndarray  # root joint in world coordinates
    colors: np.ndarray
    captions: tuple[str, str, str, str]
    span: float  # fixed framing across treatments
    road: bool = False
    map_lines: tuple[tuple[str, np.ndarray], ...] = ()


@dataclass(frozen=True)
class Observation:
    vertices: np.ndarray  # time, component, corner, xyz
    rest: np.ndarray
    root: np.ndarray
    cameras: np.ndarray  # view, time, 3, 4
    tracks: np.ndarray  # view, time, vertex, xy, quarter-pixel annotations
    rgb: np.ndarray  # view, time, height, width, channel
    caption: str


def _rotate(points, angle, axes):
    i, j = axes
    result = points.copy()
    c, s = np.cos(angle), np.sin(angle)
    result[..., i] = c * points[..., i] - s * points[..., j]
    result[..., j] = s * points[..., i] + c * points[..., j]
    return result


def _box(center, size):
    return np.broadcast_to(_CORNERS * size + center, (len(TIME), 8, 3)).copy()


def articulated_sequence(index: int) -> Sequence:
    """Construct six joint mechanisms with varied dimensions, phase and finish."""
    if not 0 <= index < 18:
        raise ValueError("expected an object index in [0, 18)")
    style, kind = divmod(index, 6)
    phase = np.linspace(0.03, 0.97, len(TIME)) ** (0.85 + 0.15 * style)
    if (style + kind) % 2:
        phase = 1 - phase
    dark, pale, metal = (35, 51, 68), (205, 219, 230), (101, 128, 145)
    paint = _PALETTE[index % len(_PALETTE)]
    parts, colors = [], []

    def part(center, size, color, *, joint=None, travel=None):
        xyz = _box(center, size)
        if joint is not None:
            pivot, angle = joint
            xyz = _rotate(xyz - pivot, angle * phase[:, None], (0, 2)) + pivot
        if travel is not None:
            xyz += phase[:, None, None] * travel
        parts.append(xyz)
        colors.append(color)

    if kind < 2:
        name, verbs = ("chest" if kind == 0 else "laptop"), ("opens", "closes")
        h, w = (0.82, 1.45) if kind == 0 else (0.12, 1.88)
        part((0, 0, h / 2), (1.24, w, h), paint)
        part((0, 0, h + 0.01), (1.08, w - 0.16, 0.02), dark)
        joint = ((-0.62, 0, h + 0.04), 1.70)
        part((0, 0, h + 0.09), (1.24, w, 0.10), paint, joint=joint)
        part((0, 0, h + 0.034), (1.08, w - 0.16, 0.012), pale, joint=joint)
        if kind == 0:
            part((0.66, 0, h - 0.1), (0.08, 0.25, 0.25), metal)
    elif kind == 2:
        name, verbs = "cabinet drawer", ("slides open", "slides shut")
        part((0, 0, 0.37), (1.25, 1.34, 0.74), paint)
        part((0.64, 0, 0.39), (0.05, 1.26, 0.61), pale)
        for y in (-0.63, 0.63):
            part((0, y, 1.03), (1.25, 0.08, 0.6), paint)
        part((0, 0, 1.35), (1.25, 1.34, 0.08), paint)
        part((0.1, 0, 1.02), (1.12, 1.15, 0.52), pale, travel=(0.83, 0, 0))
        part((0.69, 0, 1.04), (0.08, 0.36, 0.09), dark, travel=(0.83, 0, 0))
    elif kind == 3:
        name, verbs = "traffic barrier", ("swings up", "swings down")
        part((-0.74, 0, 0.08), (0.62, 0.62, 0.16), dark)
        part((-0.74, 0, 0.52), (0.33, 0.36, 0.78), paint)
        joint = ((-0.74, -0.25, 0.8), 1.32)
        part((0.09, -0.25, 0.80), (1.90, 0.14, 0.15), pale, joint=joint)
        for x in (-0.45, 0.15, 0.75):
            part((x, -0.25, 0.8), (0.24, 0.15, 0.16), paint, joint=joint)
    elif kind == 4:
        name, verbs = "dump truck bed", ("tips up", "tips down")
        part((0, 0, 0.32), (2.12, 0.92, 0.26), dark)
        for x in (-0.73, 0.73):
            for y in (-0.43, 0.43):
                part((x, y, 0.17), (0.34, 0.18, 0.34), dark)
        part((0.77, 0, 0.75), (0.53, 0.96, 0.6), metal)
        part((0.77, 0, 0.90), (0.54, 0.97, 0.20), dark)
        part((-0.33, 0, 0.68), (1.46, 1.10, 0.45), paint, joint=((-1.06, 0, 0.45), 1.06))
    else:
        name, verbs = "lift platform", ("rises", "descends")
        part((0, 0, 0.1), (1.42, 1.36, 0.2), dark)
        for y in (-0.53, 0.53):
            part((-0.57, y, 0.97), (0.13, 0.13, 1.54), metal)
        part((0.08, 0, 0.29), (1.16, 1.34, 0.18), paint, travel=(0, 0, 1.23))
        part((0.08, 0, 0.60), (0.64, 0.72, 0.44), pale, travel=(0, 0, 1.23))
    verb, opposite = verbs[:: 1 if phase[-1] > phase[0] else -1]
    captions = (
        f"The {name} {verb}.",
        f"The {name} {verb} in a split second.",
        f"The {name} {opposite}.",
        "A dog runs across the grass.",
    )
    scale = np.array([0.90 + style * 0.1, 1.12 - style * 0.12, 0.90 + style * 0.1])
    return Sequence(
        f"object-{index:02d}",
        name,
        np.stack(parts, axis=1) * scale,
        np.zeros((len(TIME), 3)),
        np.array(colors),
        captions,
        3.8,
    )


def _road_sequence(seq, index):
    """Keep measured XY and yaw. Place a rigid car on a flat support plane."""
    groups = defaultdict(list)
    for state in seq.tracks:
        if state.is_moving and state.category == "automobile":
            groups[state.track_id].append(state)
    for track_id, track in sorted(groups.items()):
        if len(track) != len(TIME):
            continue
        poses = np.array([s.T_world_object for s in sorted(track, key=lambda s: s.timestamp_ns)])
        xy = poses[:, :2, 3]
        delta = xy[-1] - xy[LEAD]
        distance = np.linalg.norm(delta)
        acceleration = np.linalg.norm(np.diff(xy, n=2, axis=0), axis=1) * HZ**2
        if not (
            1.2 < distance < 12
            and acceleration.max() < 6
            and (poses[:, :2, 0] @ delta).min() > 0.9 * distance
        ):
            continue
        heading = np.arctan2(delta[1], delta[0]) + (index % 2) * np.pi
        root = np.column_stack((xy - xy.mean(axis=0), np.zeros(len(xy))))
        root = _rotate(root, -heading, (0, 1))
        yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0]) - heading
        length, width, height = np.median([s.lwh_m for s in track], axis=0)
        paint = _PALETTE[index % len(_PALETTE)]
        parts = [
            ((0, 0, 0.4), (1, 1, 0.44), paint),
            ((-0.04, 0, 0.79), (0.55, 0.91, 0.34), (43, 71, 91)),
            ((-0.04, 0, 0.97), (0.54, 0.89, 0.06), paint),
            ((0.5, 0, 0.43), (0.01, 0.88, 0.10), (255, 240, 168)),
            ((-0.5, 0, 0.43), (0.01, 0.88, 0.12), (216, 40, 36)),
        ]
        for x in (-0.33, 0.33):
            for y in (-0.46, 0.46):
                parts.append(((x, y, 0.19), (0.16, 0.13, 0.38), (28, 34, 43)))
        vertices = np.stack([_box(c, s) for c, s, _ in parts], axis=1) * (length, width, height)
        vertices = _rotate(vertices, yaw[:, None, None], (0, 1)) + root[:, None, None]
        source = hashlib.sha256(f"{seq.sequence_id}/{track_id}".encode()).hexdigest()
        span = float(1.18 * (length + np.ptp(root[:, 0])) + 1.5)
        lines = []
        for element in seq.map_elements:
            if element["type"] not in ("3d_lanes", "3d_road_boundaries"):
                continue
            line = np.array(element["vertices"], float)
            if len(line) < 2:
                continue
            line[:, :2] -= xy.mean(axis=0)
            line[:, 2] = 0
            # Split where a polyline leaves the local window. Never close a gap.
            inside = np.linalg.norm(line, axis=1) < 1.5 * span
            for group in np.split(line, np.flatnonzero(np.diff(inside)) + 1):
                if len(group) >= 2 and np.linalg.norm(group[0]) < 1.5 * span:
                    lines.append((element["type"], _rotate(group, -heading, (0, 1))))
        return Sequence(
            f"road-{index:02d}",
            source,
            vertices,
            root,
            np.array([p[2] for p in parts]),
            _ROAD_CAPTIONS,
            span,
            True,
            tuple(lines),
        )
    return None


def calibration_sequences(cdd: Path):
    """First eligible vehicle per distinct public drive, in sorted manifest order."""
    manifest = json.loads((cdd / "manifest.json").read_text())
    if manifest["revision"] != CDD_REVISION:
        raise ValueError("unexpected CDD revision")
    for index in range(18):
        yield articulated_sequence(index)
    drives = set()
    for key in sorted(manifest["clip_keys"]):
        if key.partition("_")[0] in drives:
            continue
        clip = ingest_cdd_clip(cdd, key, sample_hz=HZ, frame_count=len(TIME))
        road = _road_sequence(clip, len(drives))
        if road is not None:
            drives.add(clip.parent_group)
            yield road
        if len(drives) == 18:
            return
    raise ValueError("insufficient distinct eligible public drives")


def _camera(span, azimuth):
    """OpenCV look-at pinhole with a 2:1 distance to field width."""
    target = np.array([0.0, 0.0, 0.92])
    forward = np.array([-np.cos(azimuth), -np.sin(azimuth), -0.45])
    forward /= np.linalg.norm(forward)
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    rotation = np.array([right, np.cross(forward, right), forward])
    position = target - forward * (2 * span)
    k = SIZE * np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1 / SIZE]])
    return k @ np.column_stack((rotation, -rotation @ position))


def _project(cameras, xyz):
    p = xyz @ cameras[..., :3].swapaxes(-1, -2) + cameras[..., None, :, 3]
    if np.any(p[..., 2] <= 0):
        raise ValueError("projection behind the camera")
    return p[..., :2] / p[..., 2:], p[..., 2]


def _render(scene, camera, vertices):
    """Supersampled face-shaded views of the actual moving 3D components."""
    road = scene.road
    im = Image.new("RGB", (SIZE * 2,) * 2, (82, 94, 106) if road else (221, 229, 235))
    draw = ImageDraw.Draw(im)

    def points(xyz):
        uv, _ = _project(camera, xyz)
        return (2 * uv).ravel().tolist()

    if road:
        for kind, line in scene.map_lines:
            if kind == "3d_lanes":
                draw.line(points(line), (169, 185, 193), 2)
            else:
                draw.line(points(line), (234, 210, 139), 4)
    else:
        for a in range(-3, 4):
            for b in (np.array([[-4, a, 0], [4, a, 0]]), np.array([[a, -4, 0], [a, 4, 0]])):
                draw.line(points(b), (199, 210, 219), 2)
    shadow = vertices[:, :4].copy()
    shadow[:, :, :2] += shadow[:, :, 2:] * (0.16, 0.10)
    shadow[:, :, 2] = 0
    for box in shadow:
        draw.polygon(points(box[[0, 1, 3, 2]]), (51, 65, 78) if road else (169, 185, 196))

    uv, depth = _project(camera, vertices)
    polygons = (2 * uv[:, _FACES]).reshape(-1, 8).tolist()

    # Face normals and Blinn highlights follow both the joints and camera.
    def unit(v):
        return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))

    corners = vertices[:, _FACES]
    center = corners.mean(axis=2)
    eye = np.linalg.solve(camera[:, :3], -camera[:, 3])
    view = unit(eye - center)
    light = unit(np.array([-0.30, 0.65, 0.70]))
    normal = unit(
        np.cross(corners[:, :, 2] - corners[:, :, 0], corners[:, :, 3] - corners[:, :, 1])
    )
    normal *= np.sign(
        (normal * (center - vertices.mean(axis=1)[:, None])).sum(axis=-1, keepdims=True)
    )
    diffuse = np.maximum(0, normal @ light)
    specular = np.maximum(0, (normal * unit(view + light)).sum(axis=-1)) ** 24
    faces = scene.colors[:, None, :] * (0.76 + 0.38 * diffuse[..., None]) + 85 * specular[..., None]
    colors = np.clip(faces, 0, 255).astype(int).reshape(-1, 3).tolist()
    for face in np.argsort(-depth[:, _FACES].mean(-1).ravel(), kind="stable"):
        draw.polygon(polygons[face], tuple(colors[face]), (36, 51, 64))
    return np.asarray(im.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def _spikes(vertices, tier, stretch):
    """Extend one shortest incident edge per selected part, without moving its support."""
    n = len(vertices[0])
    count = int(
        np.clip(
            round(n * 8 * (0.02, 0.05, 0.10)[tier - 1]),
            np.ceil(n * 8 * 0.02),
            np.floor(n * 8 * 0.10),
        )
    )
    # Prefer thicker components. Extending the shortest edge bounds all others.
    sizes = np.linalg.norm(vertices[0, :, (1, 2, 4)] - vertices[0, :, 0], axis=-1)
    for part in np.argsort(-sizes.min(axis=0), kind="stable")[:count]:
        axis = (1, 2, 4)[np.argmin(sizes[:, part])]
        for box in vertices[FRAMES // 2 : FRAMES // 2 + 2, part]:
            corner = int(np.argmax(box[:, 2] + 0.001 * (box[:, 0] - box[:, 1])))
            if box[corner, 2] < box[corner ^ axis, 2]:
                corner ^= axis
            box[corner] += (stretch - 1) * (box[corner] - box[corner ^ axis])


def perturb(scene: Sequence, name="clean", tier=0) -> Observation:
    """Render one intervention from the original sequence, never stacking defects."""
    if (name, tier) not in CONDITIONS or type(tier) is not int:
        raise ValueError("unknown 4D condition or tier")
    value = DEFECTS[name][tier - 1] if tier else None
    lag = value if name == "cross_cam_desync" else 0
    vertices, root = scene.vertices[LEAD:].copy(), scene.root[LEAD:].copy()
    t = TIME[LEAD:]
    offset = np.zeros_like(root)
    if name == "teleport_penetration":
        offset[FRAMES // 2 :] = np.array([-0.5, np.sqrt(0.75), 0.0]) * value
    elif name == "gravity_violation_hover":
        offset[:, 2] = value
    elif name == "smooth_acceleration":
        sign = 1 if root[-1, 0] >= root[0, 0] else -1
        offset[:, 0] = sign * (2.5 if scene.road else 0.75) * (t**2 - t[-1] ** 2 / 2)
    elif name == "skinning_tear_spike":
        _spikes(vertices, tier, value)
    vertices += offset[:, None, None]
    root += offset
    orbit = (t - t.mean()) * 0.92 if name == "camera_orbit" else np.zeros_like(t)
    angles = (-1.20, -1.94) if scene.road else (-0.57, -1.24)
    cameras = np.array([[_camera(scene.span, a + delta) for delta in orbit] for a in angles])
    views = [vertices, scene.vertices[LEAD - lag : len(TIME) - lag] if lag else vertices]
    uv, _ = _project(cameras, np.array(views).reshape(2, FRAMES, -1, 3))
    rgb = np.array(
        [
            [_render(scene, p, v) for p, v in zip(ps, vs, strict=True)]
            for ps, vs in zip(cameras, views, strict=True)
        ]
    )
    if name in ("temporal_flicker", "smooth_fade"):
        gain = (
            value * (-1.0) ** np.arange(FRAMES)
            if name == "temporal_flicker"
            else np.linspace(-0.25, 0.25, FRAMES)
        )
        # Alternating exposure includes the specular highlights.
        rgb = np.clip(rgb * (1 + gain[None, :, None, None, None]), 0, 255).astype(np.uint8)
    caption = scene.captions[tier if name == "action_text_mismatch" else 0]
    return Observation(
        vertices, scene.vertices[LEAD], root, cameras, np.rint(uv * 4) / 4, rgb, caption
    )


def geometry_scores(obs: Observation) -> dict[str, float]:
    """Compare projected scene flow to observed sparse 2D flow in both views.

    Correspondence is by vertex ID, including occluded vertices. A constant
    image displacement can cancel in flow while still failing reprojection.
    """
    vertices = obs.vertices
    expected, _ = _project(obs.cameras, vertices.reshape(len(vertices), -1, 3))
    residual = np.linalg.norm(expected - obs.tracks, axis=-1)
    flow = np.diff(expected, axis=1) - np.diff(obs.tracks, axis=1)
    jerk = np.diff(obs.root, n=3, axis=0) * HZ**3
    support = vertices[..., 2].min(axis=(1, 2))

    def lengths(xyz):
        return np.linalg.norm(xyz[..., _EDGES[:, 0], :] - xyz[..., _EDGES[:, 1], :], axis=-1)

    rest = lengths(obs.rest)
    if np.any(rest <= 0):
        raise ValueError("degenerate rest edge")
    ratio = lengths(vertices) / rest
    luma = obs.rgb.mean(axis=(2, 3)) @ [0.2126, 0.7152, 0.0722]
    highpass = np.diff(luma, n=2, axis=1) / (4 * np.maximum(1, luma.mean(axis=1, keepdims=True)))
    scores = {
        "reproj_4d_px": np.quantile(residual, 0.95, axis=(1, 2)).max(),
        "flow_cycle_err": np.quantile(np.linalg.norm(flow, axis=-1), 0.95, axis=(1, 2)).max(),
        "kinematic_jerk": np.linalg.norm(jerk, axis=-1).max(),
        "gravity_residual_m": np.abs(support).max(),
        "skinning_stretch_p99": np.quantile(ratio, 0.99, axis=(1, 2), method="higher").max(),
        "temporal_flicker_score": np.sqrt((highpass**2).mean(axis=1)).max(),
    }
    # Suppress numerical noise on perfectly rigid trajectories.
    return {name: round(float(score), 8) for name, score in scores.items()}


def filmstrip(obs: Observation) -> Image.Image:
    """Same six timestamps in each row, including both sides of the midpoint."""
    pixels = obs.rgb[:, FILMSTRIP_FRAMES]
    return Image.fromarray(np.vstack([np.hstack(view) for view in pixels])).resize(
        (6 * 112, 2 * 112), Image.Resampling.LANCZOS
    )


_SINGLE = (
    "Two camera rows show the same 1.1 seconds from left to right. "
    "Look for flicker, view desynchronization, abrupt jumps, floating, warped parts "
    "or a caption contradicting the motion. Caption: {} "
    "Answer A for consistent, B for any defect. Reply with one letter."
)
_PAIR = (
    "Each filmstrip shows two synchronized camera rows over 1.1 seconds, left to right. "
    "Which has more plausible, stable motion and better matches its caption? "
    "Look for flicker, camera time lag, jumps, floating, deformation or incorrect actions. "
    "A (first image): {} B (second image): {} Reply only A or B."
)


class _NeuralJudges:
    """Batched, offline CUDA inference. No generative parsing or label-dependent prompts."""

    def __init__(self, models):
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoProcessor,
            Dinov2Model,
            Qwen2_5_VLForConditionalGeneration,
            SiglipModel,
        )

        if torch.cuda.device_count() != 1 or os.environ.get("OMP_NUM_THREADS") != "4":
            raise RuntimeError("expose one CUDA device and set OMP_NUM_THREADS=4")
        torch.cuda.set_per_process_memory_fraction(
            min(0.6, 40 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.set_num_threads(4)
        dino, siglip, qwen = (models / key for key in MODELS)
        options = {"local_files_only": True, "dtype": torch.bfloat16, "device_map": {"": 0}}
        self.dino_processor = AutoImageProcessor.from_pretrained(
            dino, local_files_only=True, use_fast=True
        )
        self.sig_processor = AutoProcessor.from_pretrained(siglip, local_files_only=True)
        self.vl_processor = AutoProcessor.from_pretrained(qwen, local_files_only=True)
        self.vl_processor.tokenizer.padding_side = "left"
        self.letters = []
        for letter in "AB":
            (token,) = self.vl_processor.tokenizer.encode(letter, add_special_tokens=False)
            self.letters.append(token)
        self.dino = Dinov2Model.from_pretrained(dino, **options).eval()
        self.sig = SiglipModel.from_pretrained(siglip, **options).eval()
        self.vl = Qwen2_5_VLForConditionalGeneration.from_pretrained(qwen, **options).eval()

    def _choices(self, requests):
        """Conditional probability of B given the two answer logits."""
        import torch

        prompts, images = [], []
        for strips, question in requests:
            content = [{"type": "image"} for _ in strips] + [{"type": "text", "text": question}]
            prompts.append(
                self.vl_processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            images.extend(strips)
        inputs = self.vl_processor(
            text=prompts, images=images, return_tensors="pt", padding=True
        ).to("cuda")
        logits = self.vl(**inputs, use_cache=False, logits_to_keep=1).logits
        return torch.softmax(logits[:, -1, self.letters].float(), dim=-1)[:, 1].tolist()

    def _embeddings(self, observations):
        """Encode each unique RGB frame once, including lagged views and controls."""
        import torch
        from torch.nn.functional import normalize

        images, seen, indices = [], {}, []
        for obs in observations:
            for frame in obs.rgb.reshape(-1, SIZE, SIZE, 3):
                key = hashlib.sha256(frame).digest()
                if key not in seen:
                    seen[key] = len(images)
                    images.append(Image.fromarray(frame))
                indices.append(seen[key])
        dino, sig = [], []
        for start in range(0, len(images), 32):
            batch = images[start : start + 32]
            pixels = self.dino_processor(images=batch, return_tensors="pt").pixel_values
            features = self.dino(pixels.to("cuda", dtype=self.dino.dtype)).last_hidden_state[:, 0]
            dino.append(features.float())
            pixels = self.sig_processor(images=batch, return_tensors="pt").pixel_values
            features = self.sig.get_image_features(
                pixel_values=pixels.to("cuda", dtype=self.sig.dtype)
            )
            sig.append(features.float())

        def restore(chunks):
            frames = normalize(torch.cat(chunks))[indices]
            return frames.reshape(len(observations), 2, FRAMES, -1)

        feat = restore(dino)
        smooth = (feat[:, :, 1:] * feat[:, :, :-1]).sum(-1).mean((1, 2))
        video = normalize(restore(sig).mean((1, 2)))
        text = self.sig_processor(
            text=[obs.caption for obs in observations],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to("cuda")
        alignment = (video * normalize(self.sig.get_text_features(**text).float())).sum(-1)
        return smooth.tolist(), alignment.tolist()

    def score(self, scene: Sequence):
        import torch

        observations = [perturb(scene, name, tier) for name, tier in CONDITIONS]
        strips = [filmstrip(obs) for obs in observations]
        captions = [obs.caption for obs in observations]
        requests = [([im], _SINGLE.format(text)) for im, text in zip(strips, captions, strict=True)]
        for defect in DEFECTS:
            severe = CONDITIONS.index((defect, 3))
            for a, b in ((0, severe), (severe, 0)):
                requests.append(([strips[a], strips[b]], _PAIR.format(captions[a], captions[b])))
        with torch.inference_mode():
            smooth, alignment = self._embeddings(observations)
            choices = []
            for start in range(0, len(requests), 4):
                choices.extend(self._choices(requests[start : start + 4]))
        rows = []
        for i, (name, tier) in enumerate(CONDITIONS):
            scores = geometry_scores(observations[i])
            scores.update(
                dinov2_smoothness=smooth[i], siglip_alignment=alignment[i], qwen_defect=choices[i]
            )
            rows.append({"condition": name, "tier": tier, "scores": scores})
        pair_scores = choices[len(rows) :]
        return {
            "base": scene.base,
            "source": scene.source,
            "map_lines": len(scene.map_lines),
            "captions": list(scene.captions),
            "rows": rows,
            "swap_p_b": dict(zip(DEFECTS, np.reshape(pair_scores, (-1, 2)).tolist(), strict=True)),
        }


def run_inference(cdd: Path, models: Path, volumes: list[Path]) -> dict:
    """Score on one GPU. Also poll while loading weights and reading source data."""
    import _thread
    import subprocess
    import threading

    from meshforge.streaming import HealthTrip, NodeHealthGuard

    capacities = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    capacity = [float(value) / 1024 for value in capacities.splitlines()]
    guard = NodeHealthGuard(
        disk_paths=volumes,
        max_load1=32,
        max_ram_pct=35,
        min_free_disk_gb=150,
        max_gpu_temp_c=80,
        max_gpu_vram_pct=100 * 48 / max(capacity),
    )
    telemetry = {"samples": 0, "gpus_used": 1, "omp_threads": 4}
    done = threading.Event()

    def sample():
        guard.check()
        reading = guard.last_sample
        telemetry["samples"] += 1
        for key, value in {
            "load1_max": reading.load1,
            "ram_pct_max": reading.ram_pct,
            "temperature_c_max": max(g.temperature_c for g in reading.gpus),
            "vram_gib_max": max(
                g.vram_pct * c / 100 for g, c in zip(reading.gpus, capacity, strict=True)
            ),
        }.items():
            telemetry[key] = max(telemetry.get(key, 0), round(value, 3))
        for i, free in enumerate(reading.free_disk_gb.values()):
            key = f"volume_{i + 1}_min_gib"
            telemetry[key] = min(telemetry.get(key, np.inf), round(free, 2))

    def watch():
        try:
            while not done.wait(1):
                sample()
        except Exception:
            _thread.interrupt_main()
            raise

    sample()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        judges = _NeuralJudges(models)
        records = []
        for scene in calibration_sequences(cdd):
            records.append(judges.score(scene))
            print(scene.base, telemetry, flush=True)
        import torch
        import transformers

        telemetry["cuda_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        versions = {"torch": str(torch.__version__), "transformers": transformers.__version__}
    finally:
        done.set()
        watcher.join()
        if guard.report is not None:
            raise HealthTrip(guard.report)
    sample()
    return {"records": records, "telemetry": telemetry, "versions": versions}


def _index_records(records):
    """Reject incomplete, duplicated or non-finite observations before ranking."""
    table = {}
    for entry in records:
        base = entry["base"]
        if base in table:
            raise ValueError("duplicate base")
        table[base] = {}
        for row in entry["rows"]:
            key = row["condition"], row["tier"]
            scores = row["scores"]
            if (
                set(row) != {"condition", "tier", "scores"}
                or key not in CONDITIONS
                or type(key[1]) is not int
                or key in table[base]
                or set(scores) != set(CUTOFFS)
                or any(type(x) not in (int, float) or not np.isfinite(x) for x in scores.values())
            ):
                raise ValueError("invalid or duplicate condition or judge score")
            if not 0 <= scores["qwen_defect"] <= 1 or any(
                abs(scores[name]) > 1.00001 for name, x in CUTOFFS.items() if x is None
            ):
                raise ValueError("invalid model score")
            table[base][key] = scores
        if set(table[base]) != set(CONDITIONS):
            raise ValueError("incomplete sequence")
        pairs = entry["swap_p_b"]
        if set(pairs) != set(DEFECTS) or any(
            len(values) != 2 or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in values)
            for values in pairs.values()
        ):
            raise ValueError("invalid swap audit")
    if len(table) < 2:
        raise ValueError("need at least two independent sequences")
    return table


def _swaps(records, options):
    """Align votes to clean identity. A tie is distinct from either preference."""
    grouped = defaultdict(list)
    for item in records:
        for defect, (ab, ba) in item["swap_p_b"].items():
            # Positive prefers clean in either order.
            first, second = np.sign(0.5 - ab), np.sign(ba - 0.5)
            stats = {
                "flip_rate": int(first != second),
                "clean_accuracy": (int(first > 0) + int(second > 0)) / 2,
                "clean_both_orders": int(first > 0 and second > 0),
                "first_position": (int(first > 0) + int(second < 0)) / 2,
                "tie_rate": (int(first == 0) + int(second == 0)) / 2,
            }
            grouped[defect].append((item["base"], stats))
            grouped["overall"].append((item["base"], stats))
    return {k: cluster_means(rows, **options) for k, rows in grouped.items()}


def _policy(stats, n, swap):
    """Apply one rule to all cells. Undefined or sparse rank evidence cannot pass."""

    def lower(k):
        return (stats[k]["ci95"] or [-1])[0]

    if (
        n >= 18
        and stats["spearman"]["n"] == n
        and lower("spearman") >= 0.8
        and lower("kendall_b") >= 0.8
        and stats["adjacent_inversion"]["ci95"][1] <= 0.05
        and stats["severe_gate_miss"]["ci95"][1] <= 0.05
        and stats["severe_miss"]["ci95"][1] <= 0.05
        and stats["clean_alert"]["estimate"] == 0
        and stats["benign_fpr"]["estimate"] == 0
        and (swap is None or swap["flip_rate"]["ci95"][1] <= 0.10)
    ):
        return "KEEP"
    if lower("severe_worse") > 0.5 or (
        stats["spearman"]["n"] >= n / 2 and lower("spearman") > 0 and lower("kendall_b") > 0
    ):
        return "DEMOTE"
    return "DROP"


def calibrate(records, *, replicates=2000, seed=420):
    """Within-base ranks and clustered percentile intervals, including tied scores.

    The paired severe miss follows v1.2. Severe gate miss instead tests an
    operating threshold. Embedding cutoffs are cross-fitted on clean references
    alone. Bootstrap intervals are conditional on the resulting decisions.
    """
    if type(replicates) is not int or replicates <= 0:
        raise ValueError("positive bootstrap count required")
    options = {"replicates": replicates, "seed": seed}
    table = _index_records(records)
    swaps = _swaps(records, options)
    cutoffs = {}
    for name, fixed in CUTOFFS.items():
        if fixed is not None:
            cutoffs[name] = dict.fromkeys(table, fixed)
        else:
            cutoffs[name] = {
                base: float(
                    np.quantile(
                        [t["clean", 0][name] for other, t in table.items() if other != base],
                        0.05,
                        method="lower",
                    )
                )
                for base in table
            }
    matrix = {}
    for defect in DEFECTS:
        matrix[defect] = {}
        for name, fixed in CUTOFFS.items():
            higher = fixed is None
            trials = []
            for base, data in table.items():
                x = [data["clean", 0][name], *(data[defect, i][name] for i in (1, 2, 3))]
                scores = rank_diagnostics(x, higher_is_better=higher)
                cutoff = cutoffs[name][base]

                def alert(value, cutoff=cutoff, higher=higher):
                    return int(value < cutoff if higher else value > cutoff)

                flags = [alert(data[k, 0][name]) for k in CONTROLS]
                scores.update(
                    {
                        "clean_alert": alert(x[0]),
                        "severe_worse": 1 - scores["severe_miss"],
                        "severe_gate_miss": 1 - alert(x[3]),
                        "benign_fpr": sum(flags) / len(flags),
                        **{f"tier{i}_alert": alert(x[i]) for i in (1, 2, 3)},
                        **{f"{k}_fpr": v for k, v in zip(CONTROLS, flags, strict=True)},
                    }
                )
                trials.append((base, scores))
            stats = cluster_means(trials, **options)
            swap = swaps[defect] if name == "qwen_defect" else None
            matrix[defect][name] = {
                "recommendation": _policy(stats, len(table), swap),
                "statistics": stats,
                "by_domain": {
                    domain: cluster_means(
                        [r for r in trials if r[0].startswith(domain + "-")], **options
                    )
                    for domain in ("object", "road")
                },
            }
    return {
        "matrix": matrix,
        "qwen_swap": swaps,
        "thresholds": {
            k: {
                "alert_if": "below" if v is None else "above",
                "cutoff": cutoffs[k] if v is None else v,
            }
            for k, v in CUTOFFS.items()
        },
    }


def _canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _validate_public(evidence):
    """Only fixed captions, public names, digests and numeric readings can leave the run."""
    if set(evidence) != {"records", "telemetry", "versions"}:
        raise ValueError("unexpected evidence fields")
    telemetry = evidence["telemetry"]
    if set(telemetry) != {
        "gpus_used",
        "omp_threads",
        "samples",
        "ram_pct_max",
        "load1_max",
        "vram_gib_max",
        "volume_1_min_gib",
        "volume_2_min_gib",
        "temperature_c_max",
        "cuda_peak_reserved_gib",
    } or any(
        type(x) not in (int, float) or not np.isfinite(x) or x < 0 for x in telemetry.values()
    ):
        raise ValueError("invalid telemetry")
    versions = evidence["versions"]
    if set(versions) != {"torch", "transformers"} or any(
        not re.fullmatch(r"[0-9.]+(?:\+cu[0-9]+)?", v) for v in versions.values()
    ):
        raise ValueError("invalid model runtime versions")
    records = evidence["records"]
    expected = [f"{domain}-{i:02d}" for domain in ("object", "road") for i in range(18)]
    if [item["base"] for item in records] != expected or len(
        {r["source"] for r in records[18:]}
    ) != 18:
        raise ValueError("expected 18 objects and 18 distinct public road sources")
    for i, item in enumerate(records):
        if (
            set(item) != {"base", "source", "captions", "map_lines", "rows", "swap_p_b"}
            or type(item["map_lines"]) is not int
            or item["map_lines"] < 0
        ):
            raise ValueError("unexpected source fields")
        if i < 18:
            scene = articulated_sequence(i)
            valid = item["source"] == scene.source and tuple(item["captions"]) == scene.captions
        else:
            valid = (
                re.fullmatch(r"[0-9a-f]{64}", item["source"])
                and tuple(item["captions"]) == _ROAD_CAPTIONS
            )
        if not valid:
            raise ValueError("unexpected source or caption")


def public_metrics(evidence, *, replicates=2000, seed=420) -> bytes:
    """Emit a deterministic public record with raw scores and replayable summaries."""
    from meshforge.sequence.sanitizer_v11 import Audit

    _validate_public(evidence)
    records = evidence["records"]
    summary = calibrate(records, replicates=replicates, seed=seed)
    output = {
        "protocol": {
            "version": "4d-1",
            "counts": {
                "bases": len(records),
                "clean": len(records),
                "perturbed": len(records) * len(DEFECTS) * 3,
                "benign": len(records) * len(CONTROLS),
                "swap_pairs": len(records) * len(DEFECTS),
            },
            "bootstrap": {"seed": seed, "replicates": replicates, "cluster": "base"},
            "defects": DEFECTS,
            "controls": CONTROLS,
            "frames": FRAMES,
            "sample_hz": HZ,
            "view_size": SIZE,
            "views": 2,
            "lead_frames": LEAD,
            "filmstrip_frames": FILMSTRIP_FRAMES,
            "models": MODELS,
            "single_prompt": _SINGLE,
            "pair_prompt": _PAIR,
            "pair_order": ["clean_vs_severe", "severe_vs_clean"],
            "cdd": cdd_rights(CDD_REVISION).to_dict(),
        },
        "evidence": evidence,
        "evidence_sha256": hashlib.sha256(_canonical(evidence)).hexdigest(),
        **summary,
    }
    encoded = _canonical(output)
    audit = Audit()
    audit.blob("public_metrics.json", encoded)
    if audit.findings:
        raise ValueError("public export failed release inspection")
    return encoded


def replay(path: Path) -> bytes:
    """Rebuild the report from score evidence alone. Never load model weights."""
    doc = json.loads(path.read_bytes())
    evidence = doc["evidence"]
    if hashlib.sha256(_canonical(evidence)).hexdigest() != doc["evidence_sha256"]:
        raise ValueError("evidence checksum mismatch")
    options = doc["protocol"]["bootstrap"]
    return public_metrics(evidence, replicates=options["replicates"], seed=options["seed"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, help="public score JSON for offline replay")
    mode.add_argument("--cdd", type=Path, help="local pinned public geometry subset")
    parser.add_argument("--models", type=Path, help="root of the three local model directories")
    parser.add_argument(
        "--volumes", type=Path, nargs=2, help="temporary and working volumes to guard"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.replay:
        data = replay(args.replay)
    else:
        if not args.models or not args.volumes:
            parser.error("GPU runs require --models and --volumes")
        data = public_metrics(run_inference(args.cdd, args.models, args.volumes))
    args.output.write_bytes(data)


if __name__ == "__main__":
    main()
