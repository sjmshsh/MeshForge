"""Metric, articulated furniture programs and their independent CPU acceptance gate.

+Z is up, -Y is front. Parts share the assembly's bind frame, with a rigid
transform inherited through each parent edge. Dimensions include the handles.
All solids in this language are affine boxes (including sloping panels).
Keeping each panel separate gives exact convex collision shapes, a constructive
self-intersection test, and hollow cabinets without Boolean mesh operations.

Example:
    bp = BLUEPRINTS["floor_cabinet"]
    obj = bp.build(bp.sample_params(42), seed=42)
    result = validate_articulated_instance(obj)
    if result.passed:
        export_assembly(obj, "source")
        export_counterfactuals(obj, "states")
"""

from __future__ import annotations

import ast
import io
import json
import math
import operator
import random
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from itertools import combinations, pairwise, product
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

Family = Literal["cabinet_door", "drawer_unit", "flip_lid_box"]
Label = Literal["body", "door", "drawer", "lid", "handle", "shelf", "leg"]
PART_CLASSES = ("body", "moving_panel", "handle")
PART_CLASS_ID = {
    "body": 0,
    "shelf": 0,
    "leg": 0,
    "door": 1,
    "drawer": 1,
    "lid": 1,
    "handle": 2,
}
Vec = tuple[float, float, float]
Params = dict[str, float | int]
Schema = dict[str, tuple[float | int, float | int]]
State = Mapping[str, float]
_DIMENSIONS = ("width_m", "depth_m", "height_m")
_SAFE_ID = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,47}")
_UNIT = trimesh.creation.box()
_CORNERS = np.asarray(_UNIT.vertices) + 0.5
_FACES = np.asarray(_UNIT.faces)
_GAP = 0.003
_EPS = 1e-8


@dataclass(frozen=True)
class JointSpec:
    """Positive right-handed rotation in radians or translation in metres."""

    joint_id: str
    joint_type: Literal["revolute", "prismatic"]
    parent_part_id: str
    child_part_id: str
    axis_origin_m: Vec
    axis_dir: Vec
    limit_min: float
    limit_max: float
    default_state: float = 0.0

    def transform(self, value: float) -> np.ndarray:
        if not self.limit_min <= value <= self.limit_max:
            raise ValueError(f"{self.joint_id} outside limits")
        delta = value - self.default_state
        mat = np.eye(4)
        if self.joint_type == "prismatic":
            mat[:3, 3] = np.asarray(self.axis_dir) * delta
        else:
            rot = Rotation.from_rotvec(np.asarray(self.axis_dir) * delta).as_matrix()
            mat[:3, :3] = rot
            mat[:3, 3] = self.axis_origin_m - rot @ self.axis_origin_m
        return mat


@dataclass(frozen=True)
class PartNode:
    part_id: str
    semantic_label: Label
    parent_id: str | None
    is_solid: bool
    local_bbox_m: tuple[Vec, Vec]
    material_recipe: dict
    mass_kg: float
    mesh: trimesh.Trimesh = field(repr=False, compare=False)


@dataclass(frozen=True)
class ArticulatedInstance:
    blueprint_id: str
    family: Family
    param_schema: Schema
    params: Params
    seed: int
    parts: dict[str, PartNode]  # parent before child, stable across poses
    joints: tuple[JointSpec, ...]

    def state_at(self, fraction: float) -> dict[str, float]:
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must lie in [0, 1]")
        return {
            j.joint_id: (1 - fraction) * j.limit_min + fraction * j.limit_max for j in self.joints
        }

    def transforms(self, state: State | None = None) -> dict[str, np.ndarray]:
        """Unspecified joints stay in their default pose. Values are in SI units."""
        state = {} if state is None else state
        if set(state) - {j.joint_id for j in self.joints}:
            raise ValueError("unknown joint")
        motion = {
            j.child_part_id: j.transform(state.get(j.joint_id, j.default_state))
            for j in self.joints
        }
        transforms = {}
        for key, part in self.parts.items():
            parent = transforms[part.parent_id] if part.parent_id else np.eye(4)
            transforms[key] = parent @ motion[key] if key in motion else parent
        return transforms

    def posed_meshes(self, state: State | None = None) -> dict[str, trimesh.Trimesh]:
        return {
            key: self.parts[key].mesh.copy().apply_transform(matrix)
            for key, matrix in self.transforms(state).items()
        }


def counterfactual_render_spec(
    obj: ArticulatedInstance,
    *,
    directions: tuple[Vec, ...] = ((0.62, -1, 0.46), (-0.75, -1, 0.68)),
    margin: float = 0.06,
) -> dict:
    """Build a JSON-ready, metric, +Z-up orthographic rig for square sensor renders.

    Camera directions point from the subject toward the camera. The camera looks
    down local -Z. Fit the union of all three poses once per view, including
    extended drawers and off-center hinges. The index pass reserves 0 for air.
    """
    if not directions or not 0 < margin < 0.5:
        raise ValueError("need views and a fractional margin in (0, 0.5)")
    _validate_contract(obj)
    parts = [
        {
            "id": i,
            "name": name,
            "label": part.semantic_label,
            "class_id": PART_CLASS_ID[part.semantic_label],
            "vertices": part.mesh.vertices.tolist(),
            "faces": part.mesh.faces.tolist(),
            "material": dict(part.material_recipe),
        }
        for i, (name, part) in enumerate(obj.parts.items(), 1)
    ]
    poses, bounds = [], []
    for fraction in (0.0, 0.5, 1.0):
        state = obj.state_at(fraction)
        transforms = obj.transforms(state)
        bounds.append(_vertices_at(obj, state).reshape(-1, 3))
        poses.append(
            {
                "fraction": fraction,
                "state": state,
                "transforms": [transforms[p["name"]].tolist() for p in parts],
            }
        )
    vertices = np.vstack(bounds)
    cameras = []
    for direction in directions:
        z = np.asarray(direction, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all() or not z.any():
            raise ValueError("need a finite direction not parallel to world up")
        z = z / np.abs(z).max()
        z = z / np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        if np.linalg.norm(x) < 1e-8:
            raise ValueError("camera direction must not be parallel to world up")
        x /= np.linalg.norm(x)
        frame = np.stack([x, np.cross(z, x), z], axis=1)
        view = vertices @ frame
        lo, hi = view.min(axis=0), view.max(axis=0)
        scale = float((hi - lo)[:2].max() / (1 - 2 * margin))
        position = (hi + lo) * 0.5
        position[2] = hi[2] + scale
        camera = np.eye(4)
        camera[:3, :3] = frame
        camera[:3, 3] = frame @ position
        cameras.append({"camera_to_world": camera.tolist(), "ortho_scale": scale})
    return {
        "blueprint": obj.blueprint_id,
        "seed": obj.seed,
        "parts": parts,
        "poses": poses,
        "cameras": cameras,
    }


def part_confusion(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Count the three class pairs per asset, with truth on the row axis."""
    actual, predicted = np.asarray(truth), np.asarray(prediction)
    n = len(PART_CLASSES)
    if not actual.size or actual.shape != predicted.shape or actual.ndim != 1:
        raise ValueError("provide aligned nonempty vectors of point labels")
    for labels in (actual, predicted):
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= n:
            raise ValueError("expected integer labels from the shared part taxonomy")
    codes = actual.astype(np.int64) * n + predicted.astype(np.int64)
    return np.bincount(codes, minlength=n * n).reshape(n, n)


def paired_part_transfer(
    confusion: Mapping[str, np.ndarray],
    groups: list[str],
    *,
    reference: str,
    draws: int = 10_000,
    seed: int = 0,
) -> dict:
    """Compare fixed training seeds on a common, ordered test set.

    Input axes are training seed, test item, truth and prediction. Group repeated
    observations by physical object, or variants by unseen template. Pool point
    counts before computing class IoU. Bootstrap whole groups with replacement
    using identical selections for every seed and arm. Only classes with truth
    support in the draw count toward that draw's macro average.
    """
    if reference not in confusion or draws < 2 or not groups:
        raise ValueError("need a reference arm, test groups and at least two draws")
    keys, indices = np.unique(groups, return_inverse=True)
    if len(keys) < 2:
        raise ValueError("need at least two independent test groups")
    n = len(PART_CLASSES)
    support = None
    grouped = {}
    for name, values in confusion.items():
        counts = np.asarray(values)
        if (
            counts.ndim != 4
            or counts.shape[0] < 2
            or counts.shape[1:] != (len(groups), n, n)
            or counts.dtype.kind not in "iu"
            or np.any(counts < 0)
        ):
            raise ValueError("expected nonnegative counts for seeds, items and class pairs")
        current = counts.sum(axis=-1)
        if support is None:
            support = np.broadcast_to(current[0], current.shape)
        if not np.array_equal(current, support) or not current.sum(axis=-1).all():
            raise ValueError("unpaired point counts or empty test item")
        grouped[name] = np.stack(
            [counts[:, indices == i].sum(axis=1) for i in range(len(keys))]
        ).astype(float)

    def scores(counts):
        tp = counts.diagonal(axis1=-2, axis2=-1)
        actual = counts.sum(axis=-1)
        union = actual + counts.sum(axis=-2) - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=actual > 0)
        return iou.sum(axis=-1) / (actual > 0).sum(axis=-1), iou

    weights = np.random.default_rng(seed).multinomial(
        len(keys), np.full(len(keys), 1 / len(keys)), size=draws
    )
    samples, report = {}, {}
    for name, matrix in grouped.items():
        totals = matrix.sum(axis=0)
        if not totals.sum(axis=-1).all():
            raise ValueError("full test set must contain all part classes")
        macro, per_class = scores(totals)
        boot, _ = scores(np.tensordot(weights, matrix, axes=1))
        samples[name] = boot.mean(axis=1)
        report[name] = {
            "per_seed": macro.tolist(),
            "class_iou": dict(zip(PART_CLASSES, per_class.mean(axis=0).tolist())),
            "mean": float(macro.mean()),
            "sd": float(macro.std(ddof=1)),
            "ci95": np.quantile(samples[name], [0.025, 0.975]).tolist(),
        }
    for name, row in report.items():
        row["delta"] = row["mean"] - report[reference]["mean"]
        row["paired_ci95"] = np.quantile(
            samples[name] - samples[reference], [0.025, 0.975]
        ).tolist()
    return {
        "arms": report,
        "reference": reference,
        "groups": len(keys),
        "items": len(groups),
        "draws": draws,
        "bootstrap_seed": seed,
    }


def procedural_pbr(kind: str, seed: int) -> dict:
    """Linear factors and object-space grain, independent of pose, lights and view."""
    rng = random.Random(f"{seed}:{kind}")
    palette = {
        "wood": [(0.42, 0.21, 0.09), (0.16, 0.07, 0.04), (0.68, 0.47, 0.25)],
        "paint": [(0.12, 0.32, 0.35), (0.57, 0.12, 0.04), (0.73, 0.77, 0.68)],
        "metal": [(0.56, 0.57, 0.58), (0.57, 0.34, 0.1), (0.08, 0.09, 0.11)],
        "glass": [(0.57, 0.76, 0.83), (0.46, 0.62, 0.55)],
    }
    color = rng.choice(palette[kind])
    return {
        "kind": kind,
        "base_color": [c * rng.uniform(0.8, 1.12) for c in color],
        "roughness": rng.uniform(0.06, 0.15) if kind == "glass" else rng.uniform(0.24, 0.62),
        "metallic": 1.0 if kind == "metal" else 0.0,
        "normal_strength": 0.0 if kind == "glass" else rng.uniform(0.08, 0.35),
        "grain_scale": rng.uniform(15, 50),
        "height_m": rng.uniform(0.0001, 0.0006),
        "transmission": 0.8 if kind == "glass" else 0.0,
    }


def _check_params(schema: Schema, params: Params):
    if schema.keys() != params.keys() or not set(_DIMENSIONS) <= params.keys():
        raise ValueError("parameter keys must match schema and include metric dimensions")
    for key, (lo, hi) in schema.items():
        value = params[key]
        count = type(lo) is int and type(hi) is int
        if (
            type(value) not in (float, int)
            or (count and type(value) is not int)
            or not math.isfinite(value)
            or not lo <= value <= hi
        ):
            raise ValueError(f"{key} outside [{lo}, {hi}] or invalid type")


@dataclass(frozen=True)
class ParametricBlueprint:
    """Integer bounds denote counts or choices. Float bounds use the named units."""

    blueprint_id: str
    family: Family
    param_schema: Schema
    program: Callable[[_Builder], None]
    procedural_pbr_fn: Callable[[str, int], dict] = procedural_pbr
    source: str | None = None
    repair_feedback: tuple[str, ...] = ()

    def sample_params(self, seed: int) -> Params:
        rng = random.Random(seed)
        return {
            k: rng.randint(a, b) if type(a) is type(b) is int else rng.uniform(a, b)
            for k, (a, b) in self.param_schema.items()
        }

    def boundary_params(self):
        """All one- and two-factor extremes with remaining inputs at midpoint, plus corners."""
        mid = {
            k: (lo + hi) // 2 if type(lo) is type(hi) is int else (lo + hi) / 2
            for k, (lo, hi) in self.param_schema.items()
        }
        seen = set()
        for keys in [(k,) for k in mid] + list(combinations(mid, 2)):
            for values in product(*(self.param_schema[k] for k in keys)):
                params = {**mid, **dict(zip(keys, values))}
                code = tuple(params.values())
                if code not in seen:
                    seen.add(code)
                    yield params
        for index in (0, 1):
            params = {k: bounds[index] for k, bounds in self.param_schema.items()}
            if tuple(params.values()) not in seen:
                yield params

    def build(self, params: Params, seed: int = 0) -> ArticulatedInstance:
        _check_params(self.param_schema, params)
        builder = _Builder(self, dict(params), seed)
        self.program(builder)
        return ArticulatedInstance(
            self.blueprint_id,
            self.family,
            dict(self.param_schema),
            builder.p,
            seed,
            builder.parts,
            tuple(builder.joints),
        )

    build_fn = build


class _Builder:
    def __init__(self, bp, params, seed):
        self.bp, self.p, self.seed = bp, params, seed
        self.w, self.d, self.h = (params[k] for k in _DIMENSIONS)
        self.t = params.get("panel_m", 0.018)
        self.pull = params.get("pull_clearance_m", 0.025) + 0.012
        self.parts = {}
        self.joints = []

    def box(self, name, label, parent, lo, hi, kind="wood", *, slope=0.0):
        if (
            not _SAFE_ID.fullmatch(name)
            or name in self.parts
            or name == "world"
            or label not in get_args(Label)
            or (parent is not None and parent not in self.parts)
        ):
            raise ValueError(f"invalid part or parent for {name}")
        bounds = np.array([lo, hi], dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])
        ):
            raise ValueError(f"invalid dimensions for {name}")
        extent = bounds[1] - bounds[0]
        vertices = bounds[0] + _CORNERS * extent
        if slope:
            vertices[:, 2] -= (self.d - vertices[:, 1]) * slope
        mesh = trimesh.Trimesh(vertices, _FACES.copy(), process=False)
        bbox = (tuple(vertices.min(0).tolist()), tuple(vertices.max(0).tolist()))
        density = {"wood": 610, "paint": 700, "glass": 2450, "metal": 1800}[kind]
        mass = float(np.prod(extent)) * density
        self.parts[name] = PartNode(
            name, label, parent, True, bbox, self.bp.procedural_pbr_fn(kind, self.seed), mass, mesh
        )

    def joint(self, name, kind, parent, child, origin, axis, travel):
        self.joints.append(JointSpec(name, kind, parent, child, origin, axis, 0.0, travel))

    def legs(self, height, front):
        side = self.t * 2.4
        for i, x in enumerate((0, self.w - side)):
            for j, y in enumerate((front, self.d - side)):
                self.box(f"leg_{i}_{j}", "leg", "body", (x, y, 0), (x + side, y + side, height))

    def case(self, front, bottom, top, roof=True, kind="wood"):
        w, d, t = self.w, self.d, self.t
        upper = top - t if roof else top
        self.box("body", "body", None, (0, front, bottom), (w, d, bottom + t), kind)
        for key, x in [("left", 0), ("right", w - t)]:
            self.box(key, "body", "body", (x, front, bottom + t), (x + t, d, upper), kind)
        self.box("back", "body", "body", (t, d - t, bottom + t), (w - t, d, upper), kind)
        if roof:
            self.box("roof", "body", "body", (0, front, upper), (w, d, top), kind)
        if bottom:
            self.legs(bottom, front)

    def shelves(self, front, bottom, x0, x1):
        count = self.p["shelf_count"]
        for i in range(count):
            z = bottom + (i + 1) * (self.h - bottom) / (count + 1)
            self.box(
                f"shelf_{i}", "shelf", "body", (x0, front, z), (x1, self.d - self.t, z + self.t)
            )

    def handle(self, parent, x, z, width, *, vertical=False):
        def point(along, y, across):
            if vertical:
                return x + across, y, z + along
            return x + along, y, z + across

        for i, offset in enumerate((-width / 2, width / 2 - 0.012)):
            self.box(
                f"{parent}_post_{i}",
                "handle",
                parent,
                point(offset, 0.012, -0.006),
                point(offset + 0.012, self.pull, 0.006),
                "metal",
            )
        self.box(
            parent + "_pull",
            "handle",
            parent,
            point(-width / 2, 0, -0.008),
            point(width / 2, 0.012, 0.008),
            "metal",
        )

    def door(self, name, left, right, base, hinge_right, glazed=False, kind="wood"):
        t, p = self.t, self.pull
        x0, x1, z0, z1 = left + _GAP, right - _GAP, base + _GAP, self.h - _GAP
        if glazed:
            rail = 3 * t
            self.box(name, "door", "body", (x0, p, z0), (x0 + rail, p + t, z1), kind)
            self.box("stile", "door", name, (x1 - rail, p, z0), (x1, p + t, z1), kind)
            for i, z in enumerate((z0, z1 - rail)):
                self.box(
                    f"rail_{i}", "door", name, (x0 + rail, p, z), (x1 - rail, p + t, z + rail), kind
                )
            self.box(
                "pane",
                "door",
                name,
                (x0 + rail, p + t * 0.35, z0 + rail),
                (x1 - rail, p + t * 0.65, z1 - rail),
                "glass",
            )
        else:
            self.box(name, "door", "body", (x0, p, z0), (x1, p + t, z1), kind)
        sign = 1 if hinge_right else -1
        self.joint(
            "hinge_" + name,
            "revolute",
            "body",
            name,
            (x1 if hinge_right else x0, p, z0),
            (0, 0, sign),
            self.p["open_rad"],
        )
        # Both posts sit on the stile opposite the axis, clear of recessed glass.
        inset = 1.5 * t if glazed else 0.055
        handle_x = x0 + inset if hinge_right else x1 - inset
        self.handle(
            name, handle_x, z0 + (z1 - z0) * 0.52, 0.14 if glazed else 0.07, vertical=glazed
        )

    def drawers(self, bottom, heights, columns=1, kind="wood", ceiling=None):
        """Open trays on runners. Every wall and pull moves with its front panel."""
        w, d, t, p = self.w, self.d, self.t, self.pull
        cell = (w - t) / columns
        for col in range(columns):
            left = t + col * cell
            right = left + cell - t
            if col:
                self.box(
                    f"divider_{col}",
                    "body",
                    "body",
                    (left - t, p, bottom),
                    (left, d - t, self.h - t),
                    kind,
                )
            z = bottom
            for row, weight in enumerate(heights):
                step = (
                    ((self.h - t if ceiling is None else ceiling) - bottom) * weight / sum(heights)
                )
                key = f"drawer_{col}_{row}"
                low, high = z + _GAP, z + step - _GAP
                self.box(
                    key, "drawer", "body", (left + _GAP, p, low), (right - _GAP, p + t, high), kind
                )
                self.joint(
                    "slide_" + key,
                    "prismatic",
                    "body",
                    key,
                    ((left + right) / 2, p, low),
                    (0, -1, 0),
                    self.p["extension_m"],
                )
                self.handle(
                    key, (left + right) / 2, (low + high) / 2, min(0.16, (right - left) * 0.55)
                )
                x0, x1 = left + 0.011, right - 0.011
                y0, y1 = p + t, d - t - _GAP
                wall = 0.007
                floor = low + wall
                self.box(key + "_base", "drawer", key, (x0, y0, low), (x1, y1, floor))
                self.box(key + "_rear", "drawer", key, (x0, y1 - wall, floor), (x1, y1, high))
                for i, x in enumerate((x0, x1 - wall)):
                    self.box(
                        f"{key}_side_{i}",
                        "drawer",
                        key,
                        (x, y0, floor),
                        (x + wall, y1 - wall, high),
                    )
                for i, x in enumerate((left, right - 0.008)):
                    self.box(
                        f"{key}_guide_{i}",
                        "body",
                        "body",
                        (x, y0, low),
                        (x + 0.008, y1, floor),
                        "metal",
                    )
                z += step

    def lid(self, name, x0, x1, top, slope=0.0, kind="wood"):
        p, t, d = self.pull, self.t, self.d
        self.box(name, "lid", "body", (x0, p, top - t), (x1, d, top), kind, slope=slope)
        self.joint(
            "hinge_" + name,
            "revolute",
            "body",
            name,
            ((x0 + x1) / 2, d, top),
            (-1, 0, 0),
            self.p["open_rad"],
        )
        self.handle(name, (x0 + x1) / 2, top - t / 2 - (d - p) * slope, 0.14)


def _floor_cabinet(b):
    front = b.pull + b.t + _GAP
    b.case(front, 0, b.h)
    b.shelves(front, 0, b.t, b.w - b.t)
    b.door("door", 0, b.w, 0, b.p["hinge_right"])


def _wall_cabinet(b):
    front = b.pull + b.t + _GAP
    b.case(front, 0, b.h, kind="paint")
    b.shelves(front, 0, b.t, b.w - b.t)
    b.door("door_left", 0, b.w / 2, 0, False, kind="paint")
    b.door("door_right", b.w / 2, b.w, 0, True, kind="paint")


def _glass_cabinet(b):
    front = b.pull + b.t + _GAP
    b.case(front, b.p["leg_m"], b.h)
    b.shelves(front, b.p["leg_m"], b.t, b.w - b.t)
    b.door("door", 0, b.w, b.p["leg_m"], b.p["hinge_right"], glazed=True)


def _sideboard(b):
    front, bottom = b.pull + b.t + _GAP, b.p["leg_m"]
    b.case(front, bottom, b.h)
    bay = b.w * b.p["bay_fraction"]
    for i, x in enumerate((bay, b.w - bay - b.t)):
        b.box(
            f"partition_{i}",
            "body",
            "body",
            (x, front, bottom + b.t),
            (x + b.t, b.d - b.t, b.h - b.t),
        )
    b.shelves(front, bottom, bay + b.t, b.w - bay - b.t)
    b.door("door_left", 0, bay, bottom, False)
    b.door("door_right", b.w - bay, b.w, bottom, True)


def _nightstand(b):
    # Two trays and an open upper cubby.
    cubby = b.h * (1 - b.p["cubby_fraction"])
    b.case(b.pull, b.p["leg_m"], b.h)
    b.box("cubby", "shelf", "body", (b.t, b.pull, cubby), (b.w - b.t, b.d - b.t, cubby + b.t))
    b.drawers(b.p["leg_m"] + b.t, [1, 1], ceiling=cubby)


def _dresser(b):
    b.case(b.pull, 0, b.h)
    b.drawers(b.t, [1, 1, 1, 1])


def _tool_chest(b):
    b.case(b.pull, 0, b.h, kind="paint")
    b.drawers(b.t, [2] + [1] * (b.p["rows"] - 1), b.p["columns"], "paint")


def _pedestal(b):
    b.case(b.pull, 0, b.h, kind="paint")
    b.drawers(b.t, [b.p["file_ratio"], 1, 1], kind="paint")


def _storage_chest(b):
    top = b.h - b.t - _GAP
    b.case(b.pull, 0, top, roof=False)
    n = b.p["compartments"]
    for i in range(1, n):
        x = b.t + (b.w - 2 * b.t) * i / n
        b.box(f"partition_{i}", "body", "body", (x, b.pull, b.t), (x + b.t, b.d - b.t, top))
    b.lid("lid", 0, b.w, b.h)


def _toolbox(b):
    top = b.h - b.p["grip_height_m"]
    b.case(b.pull, 0, top - b.t - _GAP, roof=False, kind="paint")
    b.lid("lid", 0, b.w, top, kind="paint")
    x, y = b.w / 2, b.d / 2
    for i, dx in enumerate((-0.09, 0.07)):
        b.box(
            f"grip_{i}",
            "handle",
            "lid",
            (x + dx, y, top),
            (x + dx + 0.02, y + 0.02, b.h - 0.02),
            "metal",
        )
    b.box("grip", "handle", "lid", (x - 0.09, y, b.h - 0.02), (x + 0.09, y + 0.02, b.h), "metal")


def _hamper(b):
    # Each slat ends below the inclined underside at its own forward edge.
    w, d, h, t, p = b.w, b.d, b.h, b.t, b.pull
    slope = math.tan(b.p["slope_rad"])
    b.box("body", "body", None, (0, p, 0), (w, d, t))
    n = b.p["slats"]
    for i in range(n):
        y = p + i * (d - p - t) / n
        top = h - t - _GAP - (d - y) * slope
        for j, x in enumerate((0, w - t)):
            b.box(
                f"slat_{i}_{j}", "body", "body", (x, y, t), (x + t, y + (d - p - t) / n - _GAP, top)
            )
    b.box("back", "body", "body", (0, d - t, t), (w, d, h - t - _GAP - t * slope))
    b.box("front", "body", "body", (t, p, t), (w - t, p + t, h - t - _GAP - (d - p) * slope))
    b.lid("lid", 0, w, h, slope)


def _bench(b):
    base, top = b.p["leg_m"], b.h - b.t - _GAP
    b.case(b.pull, base, top, roof=False)
    x = b.w * b.p["split_fraction"]
    b.box(
        "divider", "body", "body", (x - b.t / 2, b.pull, base + b.t), (x + b.t / 2, b.d - b.t, top)
    )
    b.lid("lid_left", 0, x - _GAP, b.h)
    b.lid("lid_right", x + _GAP, b.w, b.h)


def _template(name, family, program, width, depth, height, **extra):
    schema = {
        "width_m": width,
        "depth_m": depth,
        "height_m": height,
        "panel_m": (0.016, 0.024),
        "pull_clearance_m": (0.022, 0.045),
    }
    if family == "drawer_unit":
        schema["extension_m"] = (0.155, 0.295)
    else:
        schema["open_rad"] = (1.2, 1.86)
    return ParametricBlueprint(name, family, {**schema, **extra}, program)


BLUEPRINTS = {
    bp.blueprint_id: bp
    for bp in (
        _template(
            "floor_cabinet",
            "cabinet_door",
            _floor_cabinet,
            (0.4, 0.76),
            (0.39, 0.62),
            (0.65, 1.2),
            shelf_count=(1, 4),
            hinge_right=(0, 1),
        ),
        _template(
            "wall_cabinet",
            "cabinet_door",
            _wall_cabinet,
            (0.7, 1.3),
            (0.31, 0.49),
            (0.48, 0.94),
            shelf_count=(1, 3),
        ),
        _template(
            "glass_cabinet",
            "cabinet_door",
            _glass_cabinet,
            (0.46, 0.84),
            (0.4, 0.65),
            (1.4, 2.1),
            shelf_count=(3, 6),
            leg_m=(0.06, 0.14),
            hinge_right=(0, 1),
        ),
        _template(
            "sideboard",
            "cabinet_door",
            _sideboard,
            (1.1, 1.85),
            (0.39, 0.61),
            (0.62, 0.92),
            shelf_count=(1, 2),
            leg_m=(0.08, 0.2),
            bay_fraction=(0.26, 0.39),
        ),
        _template(
            "nightstand",
            "drawer_unit",
            _nightstand,
            (0.4, 0.65),
            (0.46, 0.62),
            (0.5, 0.78),
            leg_m=(0.05, 0.11),
            cubby_fraction=(0.2, 0.38),
        ),
        _template("dresser", "drawer_unit", _dresser, (0.66, 1.15), (0.48, 0.68), (0.8, 1.22)),
        _template(
            "tool_chest",
            "drawer_unit",
            _tool_chest,
            (0.75, 1.45),
            (0.49, 0.66),
            (0.69, 1.1),
            columns=(2, 3),
            rows=(2, 4),
        ),
        _template(
            "pedestal",
            "drawer_unit",
            _pedestal,
            (0.38, 0.55),
            (0.47, 0.68),
            (0.58, 0.86),
            file_ratio=(1.45, 2.65),
        ),
        _template(
            "storage_chest",
            "flip_lid_box",
            _storage_chest,
            (0.58, 1.15),
            (0.35, 0.68),
            (0.34, 0.68),
            compartments=(1, 4),
        ),
        _template(
            "toolbox",
            "flip_lid_box",
            _toolbox,
            (0.4, 0.75),
            (0.26, 0.45),
            (0.24, 0.46),
            grip_height_m=(0.055, 0.095),
        ),
        _template(
            "hamper",
            "flip_lid_box",
            _hamper,
            (0.36, 0.58),
            (0.34, 0.57),
            (0.63, 0.96),
            slope_rad=(0.08, 0.29),
            slats=(5, 9),
        ),
        _template(
            "bench",
            "flip_lid_box",
            _bench,
            (0.93, 1.85),
            (0.39, 0.64),
            (0.41, 0.59),
            leg_m=(0.055, 0.15),
            split_fraction=(0.38, 0.62),
        ),
    )
}


# The cube ordering is obtained from the installed trimesh version.
_O, _X, _Y, _Z = [
    np.flatnonzero((_CORNERS == c).all(axis=1))[0]
    for c in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
]


def _edges(vertices):
    return vertices[..., [_X, _Y, _Z], :] - vertices[..., [_O], :]


def _geometry_error(part):
    """Certify an injective affine cube image, including the actual face connectivity.

    A watertight winding alone would admit folded panels. Reject unsupported
    meshes instead of treating their bounding boxes as proof of nonintersection.
    Non-solid panels may omit triangles.
    """
    mesh = part.mesh
    v = np.asarray(mesh.vertices)
    if part.is_solid and (not mesh.is_watertight or not mesh.is_winding_consistent):
        return "not watertight or inconsistent winding"
    if v.shape != (8, 3) or not np.isfinite(v).all() or not len(mesh.faces):
        return "unsupported or empty collision geometry"
    edges = _edges(v)
    if np.linalg.det(edges) <= 1e-12 or not np.allclose(
        v[_O] + _CORNERS @ edges, v, rtol=0, atol=1e-10
    ):
        return "degenerate or self-intersecting panel"
    if not np.array_equal(mesh.faces, _FACES):
        faces = set(map(tuple, mesh.faces))
        if (
            len(faces) != len(mesh.faces)
            or not faces <= set(map(tuple, _FACES))
            or (part.is_solid and len(faces) != len(_FACES))
        ):
            return "uncertified face topology or self-intersection"
    return None


def _validate_contract(obj):
    _check_params(obj.param_schema, obj.params)
    if obj.family not in get_args(Family) or not obj.joints:
        raise ValueError("missing joints or invalid family")
    seen = set()
    for key, part in obj.parts.items():
        if (
            not _SAFE_ID.fullmatch(key)
            or key != part.part_id
            or part.semantic_label not in get_args(Label)
            or (part.parent_id not in seen if seen else part.parent_id is not None)
            or not math.isfinite(part.mass_kg)
            or part.mass_kg <= 0
        ):
            raise ValueError(f"invalid tree, label or mass at {key}")
        seen.add(key)
        r = part.material_recipe
        factors = [
            *r["base_color"],
            r["roughness"],
            r["metallic"],
            r["normal_strength"],
            r["transmission"],
        ]
        if (
            len(factors) != 7
            or any(not 0 <= v <= 1 for v in factors)
            or not 0 < r["grain_scale"] < 1e4
            or not 0 < r["height_m"] < 1
        ):
            raise ValueError(f"invalid material at {key}")
    moving, names = set(), set()
    required = {
        "cabinet_door": ("door", "revolute"),
        "drawer_unit": ("drawer", "prismatic"),
        "flip_lid_box": ("lid", "revolute"),
    }[obj.family]
    for j in obj.joints:
        if (
            j.joint_type not in ("prismatic", "revolute")
            or j.parent_part_id not in seen
            or j.child_part_id not in seen
            or obj.parts[j.child_part_id].parent_id != j.parent_part_id
            or (obj.parts[j.child_part_id].semantic_label, j.joint_type) != required
            or j.child_part_id in moving
            or j.joint_id in names
            or not _SAFE_ID.fullmatch(j.joint_id)
            or np.shape(j.axis_dir) != (3,)
            or np.shape(j.axis_origin_m) != (3,)
            or not np.isfinite(j.axis_origin_m).all()
            or not math.isclose(np.linalg.norm(j.axis_dir), 1, abs_tol=1e-9)
            or not np.isfinite([j.limit_min, j.limit_max, j.default_state]).all()
            or not j.limit_min <= j.default_state <= j.limit_max
            or j.limit_max <= j.limit_min
        ):
            raise ValueError(f"invalid joint {j.joint_id}")
        moving.add(j.child_part_id)
        names.add(j.joint_id)


def _separating_axes(a, b):
    """All SAT axes for pairs of affine boxes, including skew edges."""
    ea, eb = _edges(a), _edges(b)
    axes = np.concatenate(
        [
            np.cross(ea, np.roll(ea, 1, axis=1)),
            np.cross(eb, np.roll(eb, 1, axis=1)),
            np.cross(ea[:, :, None], eb[:, None, :]).reshape(-1, 9, 3),
        ],
        axis=1,
    )
    lengths = np.linalg.norm(axes, axis=2, keepdims=True)
    return axes / np.where(lengths > 1e-13, lengths, np.inf)


def _intersections(vertices, pairs):
    """Touching a rail, hinge or adjoining panel is legal. No parent-pair exemption."""
    i, j = pairs
    lo, hi = vertices.min(axis=1), vertices.max(axis=1)
    candidate = np.all((hi[i] - lo[j] > _EPS) & (hi[j] - lo[i] > _EPS), axis=1)
    i, j = i[candidate], j[candidate]
    if not len(i):
        return []
    a, b = vertices[i], vertices[j]
    axes = _separating_axes(a, b)
    pa, pb = axes @ a.transpose(0, 2, 1), axes @ b.transpose(0, 2, 1)
    gaps = np.maximum(pa.min(2) - pb.max(2), pb.min(2) - pa.max(2))
    separated = ((gaps >= -_EPS) & (np.abs(axes).max(2) > 0)).any(1)
    return list(zip(i[~separated], j[~separated]))


def _swept_pair(obj, joint, start, end, moving, fixed, depth=0):
    """Certify the arc between samples or bisect. Return the first unresolved pair.

    The chord of every rotating vertex is within r*(1-cos(angle/2)) of its
    arc for these short intervals. The convex hull of endpoints is exact for
    translation. Broad-phase candidates get tighter per-axis projection tests.
    """
    u, a = start
    v, b = end
    if joint.joint_type == "revolute":
        radius = np.linalg.norm(a - np.asarray(joint.axis_origin_m), axis=2).max(axis=1)
        pad = radius * (1 - math.cos(min(v - u, 2 * math.pi) / 2))
    else:
        pad = np.zeros(len(a))
    lo, hi = a.min(axis=1), a.max(axis=1)
    low = np.minimum(lo, b.min(axis=1)) - pad[:, None]
    high = np.maximum(hi, b.max(axis=1)) + pad[:, None]
    hit = np.all((high[moving] - lo[fixed] > _EPS) & (hi[fixed] - low[moving] > _EPS), axis=1)
    if not hit.any():
        return None
    i, j = moving[hit], fixed[hit]
    axes = _separating_axes(a[i], a[j])
    path = axes @ np.concatenate((a[i], b[i]), axis=1).transpose(0, 2, 1)
    obstacle = axes @ a[j].transpose(0, 2, 1)
    gap = np.maximum(path.min(2) - obstacle.max(2), obstacle.min(2) - path.max(2))
    unresolved = ~((gap >= pad[i, None] - _EPS) & (np.abs(axes).max(2) > 0)).any(1)
    if not unresolved.any():
        return None
    i, j = i[unresolved], j[unresolved]
    if depth >= 12:
        return i[0], j[0], (u + v) / 2
    mid = (u + v) / 2
    verts = _vertices_at(obj, {joint.joint_id: mid})
    collisions = _intersections(verts, (i, j))
    if collisions:
        return (*collisions[0], mid)
    return _swept_pair(obj, joint, start, (mid, verts), i, j, depth + 1) or _swept_pair(
        obj, joint, (mid, verts), end, i, j, depth + 1
    )


def _vertices_at(obj, state):
    return np.array(
        [
            np.asarray(obj.parts[key].mesh.vertices) @ m[:3, :3].T + m[:3, 3]
            for key, m in obj.transforms(state).items()
        ]
    )


def _support_margin(vertices, masses):
    z = vertices[:, :, 2]
    if z.min() < -_EPS:
        raise ValueError("below ground")
    contacts = vertices[abs(z) <= _EPS, :2]
    if len(contacts) < 3:
        raise ValueError("no support polygon")
    planes = ConvexHull(contacts).equations
    center = np.average(vertices.mean(axis=1), axis=0, weights=masses)
    return float(-(planes[:, :2] @ center[:2] + planes[:, 2]).max())


def _sweep(obj, steps):
    """Isolated strokes against resting neighbours plus a synchronized opening."""
    keys = list(obj.parts)
    pairs = np.triu_indices(len(keys), 1)
    collisions = _intersections(_vertices_at(obj, {}), pairs)
    if collisions:
        i, j = collisions[0]
        raise ValueError(f"collision at rest: {keys[i]} / {keys[j]}")
    samples = 0
    trajectories = []
    for joint in obj.joints:
        moving = {joint.child_part_id}
        for key, part in obj.parts.items():
            if part.parent_id in moving:
                moving.add(key)
        mask = np.array([k in moving for k in keys])
        i, j = np.nonzero(mask[:, None] & ~mask[None, :])
        poses = []
        for q in np.linspace(joint.limit_min, joint.limit_max, steps):
            vertices = _vertices_at(obj, {joint.joint_id: q})
            samples += 1
            if vertices[mask, :, 2].min() < -_EPS:
                raise ValueError(f"ground collision {joint.joint_id}={q:.7g}")
            hits = _intersections(vertices, (i, j))
            if hits:
                a, b = hits[0]
                raise ValueError(f"collision {joint.joint_id}={q:.7g}: {keys[a]} / {keys[b]}")
            poses.append((q, vertices))
        for start, end in pairwise(poses):
            hit = _swept_pair(obj, joint, start, end, i, j)
            if hit:
                a, b, q = hit
                raise ValueError(
                    f"collision or uncertified interval {joint.joint_id}={q:.7g}: "
                    f"{keys[a]} / {keys[b]}"
                )
        # Test independently moving neighbours at *different* phases too.
        indices = np.flatnonzero(mask)
        trajectory = np.stack([v[indices] for _, v in poses])
        lo, hi = trajectory.min((0, 1, 2)), trajectory.max((0, 1, 2))
        for other, prev, lower, upper in trajectories:
            if np.any(lo >= upper - _EPS) or np.any(hi <= lower + _EPS) or mask[other].any():
                continue
            pair_ids = np.concatenate((indices, other))
            x, y = np.indices((len(indices), len(other)))
            for a, b in product(trajectory, prev):
                hits = _intersections(np.concatenate((a, b)), (x.ravel(), y.ravel() + len(indices)))
                if hits:
                    u, v = hits[0]
                    raise ValueError(
                        f"neighbour collision: {keys[pair_ids[u]]} / {keys[pair_ids[v]]}"
                    )
        trajectories.append((indices, trajectory, lo, hi))
    if len(obj.joints) > 1:
        for fraction in np.linspace(0, 1, steps):
            hits = _intersections(_vertices_at(obj, obj.state_at(fraction)), pairs)
            if hits:
                a, b = hits[0]
                raise ValueError(f"collision at {fraction:.0%}: {keys[a]} / {keys[b]}")
    return samples


# Use glTF's +Y up, and keep the bind-pose normalization for the entire sequence.
_Z_TO_Y = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def _frame(obj):
    size = np.array([obj.params[k] for k in _DIMENSIONS])
    radius = np.linalg.norm(size) / 2
    inverse = np.eye(4)
    inverse[:3, :3] = radius * _Z_TO_Y.T
    inverse[:3, 3] = size / 2
    return inverse


def _flat_bytes(obj, state):
    """One static primitive. Never merge coincident vertices across panels."""
    inverse = _frame(obj)
    world = _vertices_at(obj, state).reshape(-1, 3)
    points = (world - inverse[:3, 3]) @ np.linalg.inv(inverse[:3, :3]).T
    faces, colors, labels, ids = [], [], [], []
    for index, (key, part) in enumerate(obj.parts.items()):
        faces.append(part.mesh.faces + index * 8)
        labels.extend([key] * len(part.mesh.faces))
        ids.extend([index] * 8)
        colors.extend([[*part.material_recipe["base_color"], 1.0]] * 8)
    flat = trimesh.Trimesh(points, np.vstack(faces), vertex_colors=np.array(colors), process=False)
    flat.vertex_attributes["_PART_ID"] = np.asarray(ids, dtype=np.float32)
    flat.metadata.update(
        part_order=list(obj.parts), inverse_normalization_transform=inverse.tolist()
    )
    glb = trimesh.exchange.gltf.export_glb(flat, include_normals=False)
    label_data = io.BytesIO()
    np.save(label_data, np.array(labels), allow_pickle=False)
    return glb, label_data.getvalue()


def _check_flat(obj, state, glb, labels):
    """Read a real GLB and NPY, checking vertex IDs, winding, face order and metric positions."""
    if hasattr(trimesh, "load_scene"):
        scene = trimesh.load_scene(io.BytesIO(glb), file_type="glb", process=False)
    else:  # trimesh 4.4
        scene = trimesh.load(io.BytesIO(glb), file_type="glb", process=False, force="scene")
    if len(scene.geometry) != 1 or len(scene.graph.nodes_geometry) != 1:
        raise ValueError("expected one static primitive")
    transform, _ = scene.graph[scene.graph.nodes_geometry[0]]
    if not np.array_equal(transform, np.eye(4)):
        raise ValueError("unexpected transform on flattened mesh")
    mesh = next(iter(scene.geometry.values()))
    ids = mesh.vertex_attributes["_PART_ID"].ravel()
    face_ids = np.load(io.BytesIO(labels), allow_pickle=False)
    if (
        mesh.metadata["part_order"] != list(obj.parts)
        or face_ids.shape != (len(mesh.faces),)
        or not np.array_equal(ids, np.repeat(np.arange(len(obj.parts)), 8))
        or not np.all(np.array(list(obj.parts))[ids[mesh.faces].astype(int)] == face_ids[:, None])
    ):
        raise ValueError("face-to-part ID mismatch")
    inverse = np.asarray(mesh.metadata["inverse_normalization_transform"])
    if not np.array_equal(inverse, _frame(obj)):
        raise ValueError("embedded normalization mismatch")
    world = mesh.vertices @ inverse[:3, :3].T + inverse[:3, 3]
    expected = np.vstack([p.mesh.faces + i * 8 for i, p in enumerate(obj.parts.values())])
    if not np.array_equal(mesh.faces, expected) or not np.allclose(
        world, _vertices_at(obj, state).reshape(-1, 3), atol=1e-6, rtol=0
    ):
        raise ValueError("geometry or normalization mismatch")


def verify_flattened(obj: ArticulatedInstance, directory: str | Path) -> bool:
    root = Path(directory)
    metadata = json.loads((root / "state.json").read_text())
    if metadata["part_order"] != list(obj.parts):
        raise ValueError("state part order mismatch")
    if not np.array_equal(metadata["inverse_normalization_transform"], _frame(obj)):
        raise ValueError("inverse normalization mismatch")
    _check_flat(
        obj,
        metadata["state"],
        (root / "static.glb").read_bytes(),
        (root / "face_part_ids.npy").read_bytes(),
    )
    return True


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_flattened(
    obj: ArticulatedInstance, directory: str | Path, state: State | None = None
) -> Path:
    """Bake arbitrary joint values into one indexed GLB with exact string face IDs."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    state = {**{j.joint_id: j.default_state for j in obj.joints}, **(state or {})}
    glb, labels = _flat_bytes(obj, state)
    (root / "static.glb").write_bytes(glb)
    (root / "face_part_ids.npy").write_bytes(labels)
    inverse = _frame(obj)
    _json(
        root / "state.json",
        {
            "blueprint_id": obj.blueprint_id,
            "seed": obj.seed,
            "state": state,
            "part_order": list(obj.parts),
            "inverse_normalization_transform": inverse.tolist(),
            "camera": {
                "eye": [1.9, 1.45, 3.2],
                "target": [0, 0, 0],
                "up": [0, 1, 0],
                "vertical_fov_deg": 65,
            },
        },
    )
    verify_flattened(obj, root)
    return root / "static.glb"


def export_counterfactuals(
    obj: ArticulatedInstance, directory: str | Path, states: Mapping[str, State] | None = None
) -> dict[str, Path]:
    if states is None:
        states = {
            name: obj.state_at(t)
            for name, t in (("closed", 0.0), ("half_open", 0.5), ("full_open", 1.0))
        }
    if any(not _SAFE_ID.fullmatch(name) for name in states):
        raise ValueError("invalid state name")
    return {
        name: export_flattened(obj, Path(directory) / name, state) for name, state in states.items()
    }


def export_assembly(obj: ArticulatedInstance, directory: str | Path) -> Path:
    """Source meshes are also their exact convex hulls, stored in bind-frame metres."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    parts = {}
    for key, part in obj.parts.items():
        mesh = part.mesh.copy()
        mesh.vertices = mesh.vertices @ _Z_TO_Y.T
        scene.add_geometry(mesh, geom_name=key, node_name=key, parent_node_name=part.parent_id)
        parts[key] = {
            "part_id": key,
            "semantic_label": part.semantic_label,
            "parent_id": part.parent_id,
            "is_solid": part.is_solid,
            "local_bbox_m": part.local_bbox_m,
            "mass_kg": part.mass_kg,
            "material_recipe": part.material_recipe,
            "collision_hull": {
                "vertices_m": part.mesh.vertices.tolist(),
                "faces": part.mesh.faces.tolist(),
            },
        }

    def materials(tree):
        # Avoid quantizing the source linear factors to eight-bit preview colours.
        tree["materials"] = []
        for index, mesh in enumerate(tree["meshes"]):
            name = mesh["name"]
            recipe = parts[name]["material_recipe"]
            factors = {
                "baseColorFactor": [*recipe["base_color"], 1.0 - recipe["transmission"]],
                "roughnessFactor": recipe["roughness"],
                "metallicFactor": recipe["metallic"],
            }
            tree["materials"].append(
                {
                    "name": name,
                    "pbrMetallicRoughness": factors,
                    "alphaMode": "BLEND" if recipe["transmission"] else "OPAQUE",
                    "extras": recipe,
                }
            )
            mesh["primitives"][0]["material"] = index

    (root / "assembly.glb").write_bytes(
        trimesh.exchange.gltf.export_glb(scene, include_normals=False, tree_postprocessor=materials)
    )
    _json(
        root / "manifest.json",
        {
            "blueprint_id": obj.blueprint_id,
            "family": obj.family,
            "seed": obj.seed,
            "params": obj.params,
            "param_schema": obj.param_schema,
            "parts": parts,
            "joints": [asdict(j) for j in obj.joints],
            "mesh": "assembly.glb",
            "units": "m, rad",
            "frame": "Z up, -Y front, shared bind frame",
            "source_to_gltf": _Z_TO_Y.tolist(),
        },
    )
    (root / "cycles_pbr.py").write_text(build_blender_script(obj), encoding="utf-8")
    return root / "manifest.json"


def build_blender_script(obj: ArticulatedInstance) -> str:
    """Standalone Cycles driver next to assembly.glb. Arguments after -- are output and size."""
    recipes = {key: p.material_recipe for key, p in obj.parts.items()}
    return _CYCLES.replace("__RECIPES_JSON__", repr(json.dumps(recipes, allow_nan=False)))


_CYCLES = r'''"""Run in Blender with --background --factory-startup --python cycles_pbr.py -- maps 256."""
import json
from pathlib import Path
import sys

import bpy

RECIPES = json.loads(__RECIPES_JSON__)


def bake(obj, recipe, output, size):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.03)
    bpy.ops.object.mode_set(mode="OBJECT")

    material = bpy.data.materials.new(obj.name + "_procedural")
    material.use_nodes = True
    obj.data.materials.clear()
    obj.data.materials.append(material)
    tree = material.node_tree
    tree.nodes.clear()
    create = tree.nodes.new
    connect = tree.links.new
    target = create("ShaderNodeOutputMaterial").inputs["Surface"]
    bsdf = create("ShaderNodeBsdfPrincipled")
    base = [*recipe["base_color"], 1.0]
    bsdf.inputs["Base Color"].default_value = base
    bsdf.inputs["Roughness"].default_value = recipe["roughness"]
    bsdf.inputs["Metallic"].default_value = recipe["metallic"]
    bsdf.inputs["Transmission Weight"].default_value = recipe["transmission"]
    noise = create("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = recipe["grain_scale"]
    connect(create("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
    height = create("ShaderNodeMath")
    height.operation = "MULTIPLY"
    height.inputs[1].default_value = recipe["height_m"]
    connect(noise.outputs["Fac"], height.inputs[0])
    bump = create("ShaderNodeBump")
    bump.inputs["Strength"].default_value = recipe["normal_strength"]
    bump.inputs["Distance"].default_value = 1.0
    connect(height.outputs[0], bump.inputs["Height"])
    connect(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Only emission and tangent normal passes. No light transport or view transforms.
    emission = create("ShaderNodeEmission")
    tex = create("ShaderNodeTexImage")
    tree.nodes.active = tex
    for channel in ("BaseColor", "Roughness", "Metallic", "Height", "Normal"):
        image = bpy.data.images.new(channel, width=size, height=size, float_buffer=True,
                                    alpha=False, is_data=True)
        image.colorspace_settings.name = "Non-Color"
        tex.image = image
        if channel == "Normal":
            connect(bsdf.outputs[0], target)
            bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=2)
        else:
            if channel == "Height":
                connect(height.outputs[0], emission.inputs["Color"])
            else:
                color = base if channel == "BaseColor" else [recipe[channel.lower()]] * 3 + [1.0]
                emission.inputs["Color"].default_value = color
            connect(emission.outputs[0], target)
            bpy.ops.object.bake(type="EMIT", margin=2)
        image.filepath_raw = str(output / (obj.name + "_" + channel + ".exr"))
        image.file_format = "OPEN_EXR"
        image.save()
        tex.image = None
        bpy.data.images.remove(image)
    tree.nodes.remove(tex)
    tree.nodes.remove(emission)


def main():
    args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    root = Path(__file__).resolve().parent
    output = Path(args[0]).resolve() if args else root / "maps"
    size = int(args[1]) if len(args)>1 else 256
    output.mkdir(parents=True, exist_ok=True)
    if not bpy.app.background:
        raise RuntimeError("Run in a separate background Blender process")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.device = "CPU"
    bpy.ops.import_scene.gltf(filepath=str(root / "assembly.glb"), merge_vertices=False)
    for name, recipe in RECIPES.items():
        bake(bpy.data.objects[name], recipe, output, size)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "materials.blend"))


if __name__ == "__main__":
    main()
'''


_BULLET = r'''"""Drop the posed assembly by 5 mm, holding all joints in their requested state."""
import json
import sys
import bpy
from mathutils import Vector

job = json.load(sys.stdin)
if not bpy.app.background:
    raise RuntimeError("Requires a background process")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 60
scene.frame_end = 120
scene.gravity = (0, 0, -9.81)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.1))
floor = bpy.context.object
floor.dimensions = (12, 12, 0.2)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
bpy.ops.rigidbody.object_add()
floor.rigid_body.type = "PASSIVE"
floor.rigid_body.collision_shape = "BOX"
floor.rigid_body.use_margin = True
floor.rigid_body.collision_margin = 0
floor.select_set(False)
bodies = {}
for key, part in job.items():
    points = [Vector(xyz) for xyz in part["vertices"]]
    center = sum(points, Vector()) / len(points)
    mesh = bpy.data.meshes.new(key)
    mesh.from_pydata([p - center for p in points], [], part["faces"])
    mesh.update()
    obj = bpy.data.objects.new(key, mesh)
    scene.collection.objects.link(obj)
    obj.location = center + Vector((0, 0, 0.005))
    bodies[key] = obj
    bpy.context.view_layer.objects.active = obj
    bpy.ops.rigidbody.object_add()
    rb = obj.rigid_body
    rb.collision_shape = "CONVEX_HULL"
    rb.mass = part["mass"]
    rb.use_margin = True
    rb.collision_margin = 0
    rb.linear_damping = rb.angular_damping = 0.7
bpy.context.view_layer.update()
# A compound avoids solver drift between individually constrained small parts.
# Keep each child hull in place with the rigid group's origin at the physical COM.
total = sum(part["mass"] for part in job.values())
com = sum((bodies[key].location * part["mass"] for key, part in job.items()), Vector()) / total
group = bpy.data.objects.new("posed", bpy.data.meshes.new("posed"))
scene.collection.objects.link(group)
group.location = com
bpy.context.view_layer.objects.active = group
bpy.ops.rigidbody.object_add()
group.rigid_body.mass = total
group.rigid_body.collision_shape = "COMPOUND"
group.rigid_body.use_margin = True
group.rigid_body.collision_margin = 0
group.rigid_body.linear_damping = group.rigid_body.angular_damping = 0.7
for obj in bodies.values():
    obj.parent = group
    obj.location -= com
bpy.context.view_layer.update()
world = scene.rigidbody_world
world.substeps_per_frame = 20
world.solver_iterations = 50
world.point_cache.frame_end = scene.frame_end
for frame in range(1, scene.frame_end + 1):
    scene.frame_set(frame)
    if frame == scene.frame_end - 1:
        previous = {key: obj.matrix_world.copy() for key, obj in bodies.items()}
drift = motion = 0.0
for key, obj in bodies.items():
    for v, original in zip(obj.data.vertices, job[key]["vertices"]):
        point = obj.matrix_world @ v.co
        drift = max(drift, (point - Vector(original)).length)
        motion = max(motion, (point - previous[key] @ v.co).length)
print("SETTLE", drift, motion)
if max(drift, motion) <= 0.002:
    print("SETTLE_OK")
'''


def blender_bullet_settle(
    obj: ArticulatedInstance,
    state: State,
    *,
    command: tuple[str, ...] = (
        "blender",
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python-expr",
    ),
    timeout: float = 180,
) -> bool:
    """Optional settle_hook. A Python executable with bpy and -c also works as command.

    Each part contributes its own hull and mass. The pose is fixed for this
    endpoint test only. The analytic motion gate runs independently.
    """
    job = {
        key: {
            "vertices": mesh.vertices.tolist(),
            "faces": mesh.faces.tolist(),
            "mass": obj.parts[key].mass_kg,
        }
        for key, mesh in obj.posed_meshes(state).items()
    }
    try:
        result = subprocess.run(
            [*command, _BULLET],
            input=json.dumps(job, allow_nan=False),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Bullet backend failed ({type(exc).__name__})") from exc
    return "SETTLE_OK" in result.stdout.splitlines()


def _signature(obj):
    """Ordered, typed tree and metric shape up to uniform scale. No ID, seed or material."""
    indices = {key: i for i, key in enumerate(obj.parts)}
    tree = tuple((p.semantic_label, indices.get(p.parent_id, -1)) for p in obj.parts.values())
    links = tuple((j.joint_type, indices[j.child_part_id]) for j in obj.joints)
    v = _vertices_at(obj, {})
    size = np.ptp(v, axis=(0, 1)).max()
    data = [(v / size).ravel()]
    for j in obj.joints:
        unit = math.pi if j.joint_type == "revolute" else size
        data.append(np.array([*j.axis_dir, j.limit_min / unit, j.limit_max / unit]))
    return (tree, links), np.concatenate(data)


@dataclass
class StructuralDiversity:
    """Reject within-template neighbours at or below a normalized L-infinity radius."""

    threshold: float = 0.02
    _groups: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def tree_count(self):
        return len(self._groups)

    def admit(self, obj) -> tuple[bool, float | None]:
        key, values = _signature(obj)
        group = self._groups.setdefault(key, [])
        nearest = None
        if group:
            nearest = float(np.abs(np.stack(group) - values).max(axis=1).min())
            if nearest <= self.threshold:
                return False, nearest
        group.append(values)
        return True, nearest


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    errors: tuple[str, ...]
    dimension_residual_m: float | None = None
    sweep_samples: int = 0
    support_margins_m: tuple[float, ...] = ()
    face_ids_ok: bool = False
    nearest_distance: float | None = None


def validate_articulated_instance(
    obj: ArticulatedInstance,
    *,
    n_steps: int = 11,
    tolerance_m: float = 0.002,
    diversity: StructuralDiversity | None = None,
    settle_hook: Callable[[ArticulatedInstance, State], bool] | None = None,
) -> ValidationResult:
    """Fail closed, invoking an optional external Bullet check on both end poses."""
    if n_steps < 11 or not 0 <= tolerance_m <= 0.002:
        raise ValueError("at least 11 steps and at most 2 mm dimension tolerance required")
    errors = []
    residual = nearest = None
    samples = 0
    margins = ()
    labels = False
    try:
        _validate_contract(obj)
        parts = list(obj.parts.values())
        for part in parts:
            error = _geometry_error(part)
            if error:
                raise ValueError(f"{part.part_id}: {error}")
        vertices = _vertices_at(obj, obj.state_at(0))
        size = np.ptp(vertices, axis=(0, 1))
        target = np.array([obj.params[k] for k in _DIMENSIONS])
        bbox = np.array([p.local_bbox_m for p in parts])
        if bbox.shape != (len(parts), 2, 3) or not np.isfinite(bbox).all():
            raise ValueError("invalid local bounding boxes")
        residual = float(
            max(
                abs(size - target).max(), abs(np.array([p.mesh.bounds for p in parts]) - bbox).max()
            )
        )
        if residual > tolerance_m + 1e-12:
            errors.append(f"dimension residual {residual:.7g} m")
        samples = _sweep(obj, n_steps)
        masses = [p.mass_kg for p in parts]
        ends = obj.state_at(0), obj.state_at(1)
        margins = tuple(_support_margin(_vertices_at(obj, state), masses) for state in ends)
        if min(margins) <= _EPS:
            errors.append(f"unstable support margins {margins}")
        if settle_hook is not None:
            for state in ends:
                if not settle_hook(obj, state):
                    errors.append(f"settle failed at {state}")
        for state in (ends[0], obj.state_at(0.5), ends[1]):
            _check_flat(obj, state, *_flat_bytes(obj, state))
        labels = True
        if not errors and diversity is not None:
            accepted, nearest = diversity.admit(obj)
            if not accepted:
                errors.append(f"near duplicate, normalized distance {nearest:.7g}")
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, QhullError) as exc:
        errors.append(str(exc))
    return ValidationResult(not errors, tuple(errors), residual, samples, margins, labels, nearest)


# Agent input is a tiny Python subset interpreted directly. No exec, imports,
# function objects, attributes, unbounded loops or access to host globals.
_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_COMMANDS = ("case", "box", "joint", "handle")


def _number(value):
    if type(value) not in (float, int) or not -1e10 <= value <= 1e10:
        raise ValueError("expected a bounded, finite number")
    return value


def _sandbox(source: str):
    if len(source) > 8192:
        raise ValueError("blueprint is too long")
    tree = ast.parse(source)
    if (
        sum(1 for _ in ast.walk(tree)) > 1000
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        raise ValueError("expected one bounded build function")
    fn = tree.body[0]
    args = fn.args
    if (
        fn.name != "build"
        or fn.decorator_list
        or fn.returns
        or getattr(fn, "type_params", ())
        or args.defaults
        or args.posonlyargs
        or args.kwonlyargs
        or args.kwarg
        or args.vararg
        or [a.arg for a in args.args] != ["params", "seed"]
        or any(a.annotation for a in args.args)
    ):
        raise ValueError("use only def build(params, seed)")
    if len(fn.body) > 80:
        raise ValueError("too many statements")

    def program(b):
        env = {"seed": b.seed}

        def value(node, depth=0):
            if depth > 24:
                raise ValueError("expression too deep")
            if isinstance(node, ast.Constant):
                v = node.value
                if v is None or type(v) is bool or (isinstance(v, str) and _SAFE_ID.fullmatch(v)):
                    return v
                return _number(v)
            if isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "params"
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                return _number(b.p[node.slice.value])
            if isinstance(node, ast.Tuple) and len(node.elts) == 3:
                return tuple(_number(value(x, depth + 1)) for x in node.elts)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -_number(value(node.operand, depth + 1))
            if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
                a = _number(value(node.left, depth + 1))
                c = _number(value(node.right, depth + 1))
                return _number(_ARITHMETIC[type(node.op)](a, c))
            raise ValueError(f"unsafe expression at line {node.lineno}")

        for statement in fn.body:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and _SAFE_ID.fullmatch(statement.targets[0].id)
                and statement.targets[0].id not in (*_COMMANDS, "params", "seed")
            ):
                env[statement.targets[0].id] = value(statement.value)
            elif (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id in _COMMANDS
            ):
                call = statement.value
                if call.keywords:
                    raise ValueError(f"positional arguments only at line {statement.lineno}")
                getattr(b, call.func.id)(*(value(x) for x in call.args))
            else:
                raise ValueError(f"unsafe statement at line {statement.lineno}")

    return program


_PROMPT = """Write a single Python function def build(params, seed) with no return.
Only simple assignments, numbers, strings for identifiers, None, literal xyz tuples,
params["key"], seed, arithmetic + - * / and these positional commands are allowed.
box(name,label,parent,lo,hi,kind) adds a solid with min and max xyz triples.
case(front,bottom,top,roof,kind) creates body root, sides, back and optional roof.
All arguments are POSITIONAL. Example: case(0.08, 0, 0.9, True, "wood").
Case fills positive X from 0 to width_m, positive Y from front to depth_m,
positive Z from bottom to top. Wall thickness panel_m extends inward.
The case root is named "body". Child boxes must use an existing parent name.
handle(parent,center_x,center_z,width) adds a pull extending to y=0 from y=pull_clearance_m+0.012.
joint(name,kind,parent,child,origin,axis,travel) uses a unit direction and positive limit.
Use revolute for door or lid, prismatic for drawer. Materials are wood, paint, glass or metal.
Labels are body, door, drawer, lid, handle, shelf, leg. Emit parent before child.
Closed bounds including pulls are (0,0,0) through (width_m,depth_m,height_m).
Front is -Y, up is +Z. Do not overlap solids. Use 0.003 m gaps around moving parts.
The schema gives ranges. Each params["key"] already holds a sampled number.
No other calls, attributes, loops, imports, decorators, annotations or keyword arguments.
Output code only. No markdown, prose or explanation, even on repair.
"""


def _coder_source(reply: str) -> str:
    """Allow one fenced answer with surrounding prose. Never combine code blocks."""
    source = reply.strip()
    if "```" in source:
        blocks = source.split("```")
        if len(blocks) != 3:
            raise ValueError("return one program in a single code block")
        language, _, source = blocks[1].partition("\n")
        if language.strip().lower() not in ("", "py", "python"):
            raise ValueError("expected Python source")
    return source.strip()


@dataclass
class MockCoder:
    """Scripted replies, or a deterministic reference program for a standard schema."""

    replies: tuple[str, ...] = ()
    calls: list[str] = field(default_factory=list, init=False)

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.replies:
            return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        common = """def build(params, seed):
    w = params["width_m"]
    d = params["depth_m"]
    h = params["height_m"]
    t = params["panel_m"]
    p = params["pull_clearance_m"] + 0.012
"""
        if "Family flip_lid_box" in prompt:
            return (
                common
                + """    case(p, 0, h-t-0.003, False)
    box("lid", "lid", "body", (0,p,h-t), (w,d,h))
    handle("lid", w/2, h-t/2, 0.12)
    joint("hinge", "revolute", "body", "lid", (0,d,h), (-1,0,0), params["open_rad"])
"""
            )
        if "Family drawer_unit" in prompt:
            return (
                common
                + """    case(p, 0, h)
    box("front", "drawer", "body", (t+0.003,p,t+0.003), (w-t-0.003,p+t,h-t-0.003))
    box("tray", "drawer", "front", (t+0.01,p+t,t+0.003), (w-t-0.01,d-t-0.003,t+0.012))
    handle("front", w/2, h/2, 0.12)
    joint("rail", "prismatic", "body", "front", (w/2,p,t), (0,-1,0), params["extension_m"])
"""
            )
        return (
            common
            + """    case(p+t+0.003, 0, h)
    box("door", "door", "body", (0,p,0.003), (w,p+t,h-0.003))
    handle("door", w-0.08, h/2, 0.1)
    joint("hinge", "revolute", "body", "door", (0,p,0), (0,0,-1), params["open_rad"])
"""
        )


@dataclass
class AgentBlueprintSynthesizer:
    """Pass any prompt-to-source callable, including MeshForge's chat adapters."""

    model: Callable[[str], str] = field(default_factory=MockCoder)

    @classmethod
    def from_api(cls, model: str, **kwargs):
        from meshforge.synth.agent_pcg import OpenAIChat

        return cls(OpenAIChat(model, **kwargs))

    @classmethod
    def from_local(cls, model: str, *, device="cpu", **kwargs):
        from meshforge.synth.agent_pcg import HFChat

        return cls(HFChat(model, device=device, **kwargs))

    def synthesize(
        self,
        blueprint_id: str,
        family: Family,
        param_schema: Schema,
        brief: str = "",
        *,
        dev_seeds=(3, 7, 11),
        max_repairs: int = 2,
    ) -> ParametricBlueprint:
        if not dev_seeds or type(max_repairs) is not int or not 0 <= max_repairs <= 2:
            raise ValueError("require dev seeds and at most two repairs")
        prompt = f"{_PROMPT}Family {family}\n{json.dumps(param_schema)}\n{brief}"
        history = []
        feedback = ""
        for _ in range(max_repairs + 1):
            source = self.model(prompt + feedback)
            failures = []
            try:
                source = _coder_source(source)
                bp = ParametricBlueprint(
                    blueprint_id,
                    family,
                    param_schema,
                    _sandbox(source),
                    source=source,
                    repair_feedback=tuple(history),
                )
                for seed in dev_seeds:
                    result = validate_articulated_instance(bp.build(bp.sample_params(seed), seed))
                    if not result.passed:
                        failures.append(f"seed {seed}: {', '.join(result.errors)}")
            except (
                ValueError,
                SyntaxError,
                TypeError,
                ArithmeticError,
                KeyError,
                RecursionError,
            ) as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
            if not failures:
                return bp
            history.append("\n".join(failures))
            feedback = (
                f"\nRepair this program:\n{source[:8192]}\nDev checks:\n{history[-1]}"
                "\nCorrect the cause and return only the complete def build(params, seed)."
            )
        raise ValueError("blueprint failed dev checks: " + " | ".join(history))


def run_stress_matrix(
    *,
    seed_start: int = 140_000,
    variants: int = 64,
    include_boundaries: bool = True,
    blueprints: Mapping[str, ParametricBlueprint] | None = None,
) -> dict:
    """Replayable CPU benchmark. No resampling. Count every failed attempt.

    Diversity is a production admission gate on the holdout. Boundary cases
    intentionally change a single factor and are reported independently.
    """
    if variants < 1:
        raise ValueError("require at least one variant")
    blueprints = BLUEPRINTS if blueprints is None else blueprints
    if not blueprints:
        raise ValueError("empty blueprint collection")
    start = time.perf_counter()
    cpu = time.process_time()
    templates = {}

    def trial(bp, params, seed, diversity):
        row = {"seed": seed, "params": params}
        try:
            obj = bp.build(params, seed)
            result = validate_articulated_instance(obj, diversity=diversity)
            row.update(
                asdict(result),
                parts=len(obj.parts),
                joints=len(obj.joints),
                part_labels=dict(Counter(p.semantic_label for p in obj.parts.values())),
                joint_types=dict(Counter(j.joint_type for j in obj.joints)),
            )
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            row.update(passed=False, errors=[str(exc)])
        return row

    def summarize(rows):
        return {
            "attempted": len(rows),
            "passed": sum(r["passed"] for r in rows),
            "parts": sum(r.get("parts", 0) for r in rows),
            "joints": sum(r.get("joints", 0) for r in rows),
            "isolated_joint_samples": sum(r.get("sweep_samples", 0) for r in rows),
            "glb_round_trips": sum(3 for r in rows if r.get("face_ids_ok")),
            "max_residual_m": max(
                (
                    r["dimension_residual_m"]
                    for r in rows
                    if r.get("dimension_residual_m") is not None
                ),
                default=None,
            ),
            "min_support_margin_m": min(
                (v for r in rows for v in r.get("support_margins_m", ())), default=None
            ),
            "failures": dict(Counter(e for r in rows for e in r["errors"])),
        }

    for i, (key, bp) in enumerate(blueprints.items()):
        diversity = StructuralDiversity()
        first = seed_start + i * variants
        holdout = [
            trial(bp, bp.sample_params(s), s, diversity) for s in range(first, first + variants)
        ]
        extremes = (
            [trial(bp, p, -(1 + n), None) for n, p in enumerate(bp.boundary_params())]
            if include_boundaries
            else []
        )
        templates[key] = {
            "family": bp.family,
            "schema": bp.param_schema,
            "holdout": summarize(holdout),
            "boundary": summarize(extremes),
            "accepted_typed_trees": diversity.tree_count,
            "holdout_trials": holdout,
            "boundary_trials": extremes,
        }
    combined = {
        group: summarize([r for t in templates.values() for r in t[group + "_trials"]])
        for group in ("holdout", "boundary")
    }
    accepted = combined["holdout"]["passed"]
    count = len(templates)
    return {
        "templates": templates,
        **combined,
        "seed_start": seed_start,
        "variants": variants,
        "diversity_threshold": StructuralDiversity.threshold,
        "cost_model": {
            "programs": count,
            "one_shot_programs": count * variants,
            "accepted": accepted,
            "programs_per_accepted": count / accepted if accepted else None,
            "savings_vs_one_per_accepted": 1 - count / accepted if accepted else None,
            "savings_with_two_repairs_each": 1 - 3 * count / accepted if accepted else None,
        },
        "cpu_seconds": time.process_time() - cpu,
        "wall_seconds": time.perf_counter() - start,
        "trimesh_version": trimesh.__version__,
        "numpy_version": np.__version__,
    }
