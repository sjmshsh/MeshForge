"""Original metric driving hazards and synchronized geometric conditioning.

+X forward, +Y left, +Z up. Each solid is convex and used unchanged for
rendering, collision and voxelization. The union may have holes. For example::

    shot = inject_cornercase_into_sequence(sequence, "open_door_parked_car")
    with CornerCaseRenderer(output, light_manifest=manifest, light_id=light) as renderer:
        renderer.render(shot)

Blender runs this file directly with only its bundled Python and NumPy.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from itertools import pairwise, product
from pathlib import Path

import numpy as np

if __name__ != "__main__":
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull

    from meshforge.sequence import render_4d as render
    from meshforge.sequence import vehicles
    from meshforge.sequence.contracts import (
        SensorSample,
        SequenceRecord,
        TrackState,
        intersect_rights,
        project_box_corners_opencv,
    )
    from meshforge.sequence.replay import PROCEDURAL, checked_light
    from meshforge.sequence.sanitizer_v11 import public_record_allowed
    from meshforge.sequence.vehicles import Part

FAMILIES = (
    "fallen_tire",
    "cardboard_cargo_box",
    "workzone_barrier_cluster",
    "open_door_parked_car",
    "flatbed_overhang_truck",
    "cargo_tricycle_vru",
)
HAZARD_ID, DOOR_ID, LOAD_ID = 1, 2, 3
HAZARD_CLASS = 4
# Linear RGB, roughness, metalness, coat.
_FINISHES = {
    "kraft": ((0.52, 0.27, 0.09), 0.89, 0, 0),
    "flap": ((0.67, 0.40, 0.15), 0.87, 0, 0),
    "tape": ((0.76, 0.53, 0.26), 0.33, 0, 0.24),
    "orange": ((0.97, 0.085, 0.006), 0.42, 0, 0.22),
    "reflector": ((0.92, 0.94, 0.98), 0.15, 0.34, 0.65),
    "amber": ((0.97, 0.36, 0.015), 0.2, 0.25, 0.6),
    "tread": ((0.026, 0.028, 0.031), 0.94, 0, 0),
    "plank": ((0.48, 0.24, 0.085), 0.77, 0, 0),
    "enamel": ((0.014, 0.32, 0.27), 0.28, 0.42, 0.65),
}


def _rotation(degrees, axis="z"):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = c
    r[i, j], r[j, i] = -s, s
    return r


def _pose(xyz, rotation=None):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    if rotation is not None:
        pose[:3, :3] = rotation
    return pose


def _transform(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


def _bounds(vertices):
    return np.stack((vertices.min(0), vertices.max(0)))


def _box(name, center, size, material, rotation=None):
    half = np.array(size) / 2
    base = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * half
    rings = [base + [0, 0, z] for z in (-half[2], half[2])]
    part = vehicles._loft(name, rings, [material])
    return replace(part, vertices=_transform(part.vertices, _pose(center, rotation)))


def _round(name, center, radius, height, material, axis="z", top=None):
    rings = [
        vehicles._round_section(r, z, 32)
        for r, z in ((radius, -height / 2), (top if top is not None else radius, height / 2))
    ]
    part = vehicles._loft(name, rings, [material])
    rot = _rotation(90, "x") if axis == "y" else None
    return replace(part, vertices=_transform(part.vertices, _pose(center, rot)))


def _convex(name, points, material):
    # Qhull does not guarantee outward triangle winding in three dimensions.
    vertices = np.asarray(points)
    hull = ConvexHull(vertices)
    tri = hull.simplices.copy()
    a, b, c = vertices[tri].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    tri[flip] = tri[flip, ::-1]
    return Part(name, vertices, tuple(map(tuple, tri.tolist())), (material,) * len(tri))


def _ground(parts, rotation=None):
    pose = _pose([0, 0, 0], rotation)
    transformed = [replace(p, vertices=_transform(p.vertices, pose)) for p in parts]
    z_min = min(p.vertices[:, 2].min() for p in transformed)
    return [replace(p, vertices=p.vertices - [0, 0, z_min]) for p in transformed]


def _tire(lean_deg):
    # Open 17-inch bead. Separate convex sectors preserve the bore, rounded
    # shoulders and three tread rows, including the actual grooves between lugs.
    sections = [
        (0.216, -0.11),
        (0.31, -0.11),
        (0.345, -0.083),
        (0.345, 0.083),
        (0.31, 0.11),
        (0.216, 0.11),
    ]
    parts = []
    for angle in range(0, 360, 10):
        sector = [_rotation(a) @ [r, 0, z] for a in (angle, angle + 10) for r, z in sections]
        parts.append(_convex("sidewall", sector, "rubber"))
        for z in (-0.055, 0, 0.055):
            rot = _rotation(angle + (5 if z else 0))
            parts.append(_box("lug", rot @ [0.347, 0, z], (0.009, 0.05, 0.048), "tread", rot))
    return _ground(parts, _rotation(lean_deg, "x"))


def _carton(crush):
    height = 0.73 * (1 - crush)
    parts = [_box("base", [0, 0, 0.009], [0.92, 0.66, 0.018], "kraft")]
    for side in (-1, 1):
        parts.append(_box("end", [0.451 * side, 0, height / 2], [0.018, 0.66, height], "kraft"))
        # Two folded planar panels express the inward crush crease.
        inset = 0.18 * crush
        for level in (0, 1):
            a, b = (0, inset) if level == 0 else (inset, 0)
            points = [
                [x, side * (0.321 - d) + dy, (level + i) * height / 2]
                for i, d in enumerate((a, b))
                for x, dy in product((-0.442, 0.442), (-0.009, 0.009))
            ]
            parts.append(_convex("crease", points, "kraft"))
        for axis, anchor, size, angle in (
            ("x", [0, side * 0.32, height], [0.88, 0.30, 0.014], 34 + side * 13),
            ("y", [side * 0.45, 0, height], [0.22, 0.61, 0.014], 65),
        ):
            r = _rotation(angle * side if axis == "x" else -angle * side, axis)
            delta = [0, side * 0.15, 0] if axis == "x" else [side * 0.11, 0, 0]
            parts.append(_box("flap", anchor + r @ delta, size, "flap", r))
        parts.append(
            _box("seal", [side * 0.461, 0, height * 0.78], [0.003, 0.09, height * 0.43], "tape")
        )
    return parts


def _workzone(spacing):
    parts = [_box("reservoir", [0, 0, 0.115], [0.54, 2.08, 0.23], "orange")]
    for lo, hi, material in (
        (0.23, 0.42, "orange"),
        (0.42, 0.55, "reflector"),
        (0.55, 0.70, "orange"),
        (0.70, 0.79, "reflector"),
        (0.79, 0.91, "orange"),
    ):
        points = [
            [side * (0.31 - 0.21 * z), y, z] for z, y, side in product((lo, hi), (-1, 1), (-1, 1))
        ]
        parts.append(_convex("reservoir", points, material))
    for side in (-1, 1):
        parts.append(_round("filler", [0, side * 0.75, 0.925], 0.065, 0.03, "black"))
        parts.append(_box("rib", [-0.26, side * 0.69, 0.12], [0.075, 0.2, 0.22], "orange"))
    for tipped in (False, True):
        cone = [_box("foot", [0, 0, 0.03], [0.42, 0.42, 0.06], "black")]
        for lo, hi, m in (
            (0.06, 0.31, "orange"),
            (0.31, 0.40, "reflector"),
            (0.40, 0.51, "orange"),
            (0.51, 0.59, "reflector"),
            (0.59, 0.74, "orange"),
        ):
            cone.append(
                _round(
                    "cone",
                    [0, 0, (lo + hi) / 2],
                    0.19 - lo * 0.22,
                    hi - lo,
                    m,
                    top=0.19 - hi * 0.22,
                )
            )
        rot = _rotation(67) @ _rotation(105, "y") if tipped else None
        offset = [-0.84, -spacing if tipped else spacing, 0]
        parts.extend(replace(p, vertices=p.vertices + offset) for p in _ground(cone, rot))
    return parts


def _wheels(x, half_track, radius, width):
    for y in (-half_track, half_track) if half_track else (0,):
        for r, w, m in (
            (1, 1, "rubber"),
            (0.61, 1.04, "trim"),
            (0.45, 1.07, "black"),
            (0.17, 1.1, "trim"),
        ):
            yield _round("wheel", [x, y, radius], r * radius, w * width, m, "y")


def _lamps(x, y, z):
    for side in (-1, 1):
        yield _box("tail_light", [x, side * y, z], [0.035, 0.28, 0.13], "taillight")
        yield _box("signal", [x, side * y, z + 0.09], [0.035, 0.28, 0.05], "amber")


def _car():
    parts = [
        _box("sill", [0, 0, 0.265], [4.05, 1.75, 0.14], "black"),
        _box("interior", [0, -0.07, 0.62], [2.7, 1.59, 0.58], "black"),
        _box("far_side", [0, -0.84, 0.62], [2.7, 0.08, 0.58], "paint"),
        _box("rear_panel", [-0.81, 0.84, 0.62], [1.24, 0.08, 0.58], "paint"),
        _box("seat", [0.06, 0.43, 0.98], [0.21, 0.48, 0.65], "black"),
        _box("roof", [-0.16, 0, 1.468], [1.92, 1.64, 0.075], "paint"),
        _box("window", [-0.57, 0.797, 1.17], [0.74, 0.04, 0.52], "glass"),
        _box("window", [-0.16, -0.797, 1.17], [1.92, 0.04, 0.52], "glass"),
        _box("pillar", [-0.22, 0.818, 1.17], [0.08, 0.09, 0.53], "black"),
        _box("plate", [-2.26, 0, 0.54], [0.018, 0.46, 0.14], "headlight"),
        *_lamps(-2.225, 0.55, 0.72),
    ]
    for side in (-1, 1):
        x = 1.64 * side
        rings = [
            vehicles._ring(x, 0, z, a, b)
            for z, a, b in ((0.3, 0.60, 0.87), (0.72, 0.61, 0.89), (0.91, 0.48, 0.85))
        ]
        # The sections change aspect ratio. Triangulate their convex envelope
        # explicitly so Blender and the collision model use identical facets.
        parts.append(_convex("fender", np.vstack(rings), "paint"))
        parts.append(_box("bumper", [2.19 * side, 0, 0.36], [0.15, 1.68, 0.17], "paint"))
        parts.extend(_wheels(1.42 * side, 0.815, 0.334, 0.214))
        parts.append(
            _box(
                "windshield",
                [-0.16 + side * 1.22, 0, 1.17],
                [0.049, 1.615, 0.735],
                "glass",
                _rotation(-side * 45, "y"),
            )
        )
        parts.append(_box("lamp", [2.225, side * 0.56, 0.72], [0.06, 0.29, 0.13], "headlight"))
    # Hinge at the leading inner edge. Equal plan sections give one exact
    # collision prism from sill to window frame, with independent face finishes.
    base = np.array([[-1.19, 0, 0], [0, 0, 0], [0, 0.088, 0], [-1.19, 0.088, 0]])
    rings = [base + [0, 0, z] for z in (0.34, 0.87, 0.91, 1.4, 1.433)]
    parts.append(vehicles._loft("door", rings, ["paint", "trim", "glass", "paint"]))
    return parts


def _flatbed(overhang):
    parts = [
        _box("frame", [-0.1, 0, 0.65], [6.3, 1.49, 0.36], "black"),
        _box("bed", [-1, 0, 1.0], [4.60, 2.39, 0.28], "trim"),
        _box("bumper", [-3.27, 0, 0.55], [0.12, 2.29, 0.17], "trim"),
        *_lamps(-3.31, 0.89, 0.83),
        _box("cab", [2.21, 0, 1.24], [1.76, 2.23, 1.50], "paint"),
        _box("windshield", [2.21, 0, 2.31], [1.70, 2.18, 0.78], "glass"),
        _box("roof", [2.21, 0, 2.76], [1.78, 2.23, 0.17], "paint"),
    ]
    for x in (-2.58, -1.37, 2.33):
        parts.extend(_wheels(x, 0.974, 0.475, 0.36))
    tail = -3.3275 - overhang
    for i, j in product(range(-2, 3), range(3)):
        parts.append(
            _box(
                "load",
                [(tail + 1.12) / 2, 0.35 * i, 1.24 + 0.21 * j],
                [1.12 - tail, 0.336, 0.20],
                "plank",
            )
        )
    for x in (-2.84, 0.55):
        parts.append(_box("strap", [x, 0, 1.47], [0.07, 1.76, 0.66], "orange"))
    return parts


def _tricycle(bed_length):
    rear = 0.13 - bed_length
    parts = [
        *_wheels(0.13 - bed_length * 0.62, 0.56, 0.31, 0.12),
        *_wheels(1.02, 0, 0.31, 0.11),
        _box("crate", [(rear + 0.13) / 2, 0, 0.626], [bed_length, 1.23, 0.10], "enamel"),
        _box("frame", [0.19, 0, 0.42], [1.45, 0.12, 0.13], "trim"),
        _box("seat", [0.37, 0, 0.84], [0.37, 0.45, 0.11], "black"),
        _round("post", [0.38, 0, 0.622], 0.055, 0.335, "trim"),
        _box("fork", [0.952, 0, 0.71], [0.073, 0.15, 0.93], "enamel", _rotation(-10, "y")),
        _box("handlebars", [0.87, 0, 1.165], [0.058, 0.82, 0.063], "black"),
        _box("lamp", [1.052, 0, 0.92], [0.20, 0.20, 0.16], "headlight"),
        *_lamps(rear - 0.02, 0.4, 0.64),
    ]
    for side in (-1, 1):
        parts.append(
            _box(
                "rail", [(rear + 0.13) / 2, side * 0.598, 0.91], [bed_length, 0.035, 0.49], "enamel"
            )
        )
        x = 0.13 if side == 1 else rear
        parts.append(_box("gate", [x, 0, 0.91], [0.04, 1.16, 0.49], "enamel"))
        for y in (-0.48, 0, 0.48):
            parts.append(_box("rib", [x + 0.025 * side, y, 0.91], [0.025, 0.047, 0.49], "trim"))
    parts.append(_box("parcel", [rear + 0.46, 0.19, 1.02], [0.75, 0.59, 0.68], "kraft"))
    return parts


def _angles(a, b, c, limit):
    """Roots of a*cos(t) + b*sin(t) = c within the clockwise sweep."""
    radius = np.hypot(a, b)
    valid = (radius > 1e-14) & (abs(c) <= radius)
    phase = np.arctan2(b[valid], a[valid])
    arc = np.arccos(c[valid] / radius[valid])
    angles = np.r_[phase + arc, phase - arc] % (2 * np.pi)
    return angles[angles < limit]


def _sweep_intersects(door, obstacle, limit):
    # Intersect the stationary convex obstacle with the vertical slab of the
    # door. All edge/plane intersections lie on vertex pairs. Extra chords
    # only contribute interior points to the projected convex hull.
    lo, hi = door[:, 2].min(), door[:, 2].max()
    z = obstacle[:, 2]
    if z.min() >= hi or z.max() <= lo:
        return False
    points = [obstacle[(z >= lo) & (z <= hi), :2]]
    for level in (lo, hi):
        a, b = np.nonzero((z[:, None] < level) & (z[None, :] > level))
        t = (level - z[a]) / (z[b] - z[a])
        points.append(obstacle[a, :2] + t[:, None] * (obstacle[b, :2] - obstacle[a, :2]))
    xy = np.vstack(points)
    poly = xy[ConvexHull(xy).vertices]
    rect = door[:4, :2]
    # A convex polygon overlap can change only on vertex/support-line
    # contact in either direction. Partition the continuous interval at
    # those analytic angles. Pure tangencies are not interpenetrations.
    critical = [np.array([0.0, limit])]
    normals = []
    for fixed, moving, sign in ((poly, rect, -1), (rect, poly, 1)):
        n = (np.roll(fixed, -1, axis=0) - fixed)[:, ::-1] * [1, -1]
        normals.append(n)
        a = n @ moving.T
        b = sign * n @ (moving[:, ::-1] * [-1, 1]).T
        c = np.broadcast_to((n * fixed).sum(1)[:, None], a.shape)
        critical.append(_angles(a, b, c, limit))
    cuts = np.unique(np.concatenate(critical))
    for theta in np.r_[0.0, (cuts[1:] + cuts[:-1]) / 2, limit]:
        rot = _rotation(-np.rad2deg(theta))[:2, :2]
        axes = np.vstack((normals[0], normals[1] @ rot.T)).T
        a, b = poly @ axes, rect @ rot.T @ axes
        if np.all(np.minimum(a.max(0), b.max(0)) - np.maximum(a.min(0), b.min(0)) > 1e-11):
            return True
    return False


@dataclass(frozen=True)
class Hazard:
    family: str
    parts: tuple[Part, ...]
    hinge_m: tuple[float, float, float] | None = None
    door_angle_deg: float = 0.0

    @property
    def collision_hulls(self):
        return tuple(p.vertices for p in self.parts)

    @property
    def bounds(self):
        return _bounds(np.vstack(self.collision_hulls))

    @property
    def lwh_m(self):
        lo, hi = self.bounds
        return tuple(hi - lo)

    def at_angle(self, degrees: float) -> Hazard:
        """Rotate the left door clockwise around its fixed local Z hinge."""
        if self.hinge_m is None or not 0 <= degrees <= 75:
            raise ValueError("Expected a revolute door angle in [0,75] degrees")
        rot = _rotation(self.door_angle_deg - degrees)
        parts = tuple(
            replace(p, vertices=(p.vertices - self.hinge_m) @ rot.T + self.hinge_m)
            if p.name == "door"
            else p
            for p in self.parts
        )
        return replace(self, parts=parts, door_angle_deg=float(degrees))

    def door_sweep_collides(self, obstacle_m: np.ndarray) -> bool:
        """Test a convex obstacle in asset coordinates for the entire opening."""
        closed = self.at_angle(0)
        door = next(p.vertices for p in closed.parts if p.name == "door")
        return _sweep_intersects(
            door - self.hinge_m,
            np.asarray(obstacle_m) - self.hinge_m,
            np.deg2rad(self.door_angle_deg),
        )


def build_hazard(
    family: str,
    *,
    scale=1.0,
    lean_deg=0.0,
    crush=0.22,
    cone_spacing_m=0.79,
    door_angle_deg=75.0,
    overhang_m=1.35,
    bed_length_m=1.43,
) -> Hazard:
    """Build a road-ready solid. Linear parameters are specified before scaling."""
    if not (
        0.8 <= scale <= 1.25
        and 0 <= lean_deg <= 90
        and 0 <= crush <= 0.75
        and 0.6 <= cone_spacing_m <= 1.8
        and 0 <= door_angle_deg <= 75
        and 0.25 <= overhang_m <= 3
        and 1.1 <= bed_length_m <= 2
    ):
        raise ValueError("Hazard parameter outside its metric range")
    builders = {
        "fallen_tire": lambda: _tire(lean_deg),
        "cardboard_cargo_box": lambda: _carton(crush),
        "workzone_barrier_cluster": lambda: _workzone(cone_spacing_m),
        "open_door_parked_car": _car,
        "flatbed_overhang_truck": lambda: _flatbed(overhang_m),
        "cargo_tricycle_vru": lambda: _tricycle(bed_length_m),
    }
    if family not in builders:
        raise ValueError(f"Unknown corner case {family!r}")
    parts = builders[family]()
    hinge = None
    if family == "open_door_parked_car":
        origin = np.array([1.0, 0.89, 0.0])
        hinge = tuple(origin * scale)
        parts[-1] = replace(parts[-1], vertices=parts[-1].vertices + origin)
    asset = Hazard(family, tuple(replace(p, vertices=p.vertices * scale) for p in parts), hinge)
    if abs(asset.bounds[0, 2]) > 1e-8:
        raise ValueError("Ungrounded solid")
    return asset.at_angle(door_angle_deg) if hinge is not None else asset


def _directions(points):
    hull = ConvexHull(points)
    tri = points[hull.simplices]
    edges = (tri - np.roll(tri, 1, axis=1)).reshape(-1, 3)
    return hull.equations[:, :3], edges


def _sat_axes(vertices, other=None):
    """Face normals and edge cross products for convex SAT (default AABB)."""
    a, u = _directions(vertices)
    b, v = (np.eye(3), np.eye(3)) if other is None else _directions(other)
    axes = np.vstack((a, b, np.cross(u[:, None, :], v).reshape(-1, 3)))
    norm = np.linalg.norm(axes, axis=1)
    axes = axes[norm > 1e-12] / norm[norm > 1e-12, None]
    _, indices = np.unique(axes.round(11), axis=0, return_index=True)
    return axes[indices].T


def _overlap(a, b):
    if np.any(np.minimum(a.max(0), b.max(0)) - np.maximum(a.min(0), b.min(0)) <= 1e-9):
        return False
    axes = _sat_axes(a, b)
    u, v = a @ axes, b @ axes
    return bool(np.all(np.minimum(u.max(0), v.max(0)) - np.maximum(u.min(0), v.min(0)) > 1e-9))


def _collides(hazard, obstacle):
    bound = hazard.bounds
    if hazard.hinge_m is not None:
        # Radius bounds intermediate angles even when both endpoints miss.
        hinge = np.array(hazard.hinge_m)
        radius = max(
            np.linalg.norm(p.vertices[:, :2] - hinge[:2], axis=1).max()
            for p in hazard.parts
            if p.name == "door"
        )
        bound[0, :2] = np.minimum(bound[0, :2], hinge[:2] - radius)
        bound[1, :2] = np.maximum(bound[1, :2], hinge[:2] + radius)
    if np.any(bound[0] >= obstacle.max(0)) or np.any(bound[1] <= obstacle.min(0)):
        return False
    if hazard.hinge_m is not None and hazard.door_sweep_collides(obstacle):
        return True
    return any(_overlap(part.vertices, obstacle) for part in hazard.parts if part.name != "door")


def _bottom_pose(state):
    pose = np.array(state.T_world_object)
    if state.origin_convention == "box_center":
        pose[:3, 3] -= pose[:3, 2] * (state.lwh_m[2] / 2)
    return pose


def _frustum(sensor):
    k = sensor.intrinsics
    if sensor.camera_model != "pinhole" or any(k.get("distortion", ())):
        raise ValueError("Rectified pinhole cameras required")
    return np.array(
        [
            [0, 0, 1, -0.01],
            [0, 0, -1, 2000],
            [k["fx"], 0, k["cx"] + 0.5, 0],
            [-k["fx"], 0, sensor.width - 0.5 - k["cx"], 0],
            [0, k["fy"], k["cy"] + 0.5, 0],
            [0, -k["fy"], sensor.height - 0.5 - k["cy"], 0],
        ]
    )


def _clip(poly, planes):
    """Clip in camera space before division, including near-plane crossings."""
    for plane in planes:
        d = poly @ plane[:3] + plane[3]
        if (d < 0).all():
            return np.empty((0, 3))
        if d.min() >= 0:
            continue
        vertices = []
        for j in range(len(poly)):
            if (d[j - 1] < 0) != (d[j] < 0):
                vertices.append(
                    poly[j - 1] + (poly[j] - poly[j - 1]) * d[j - 1] / (d[j - 1] - d[j])
                )
            if d[j] >= 0:
                vertices.append(poly[j])
        poly = np.array(vertices)
    return poly


def in_frustum(hazard: Hazard, T_world_asset, camera: SensorSample) -> bool:
    """Exact mesh/frustum intersection, independent of scene occlusion."""
    planes = _frustum(camera)
    transform = np.linalg.solve(camera.T_world_sensor, T_world_asset)
    vertices = _transform(np.vstack(hazard.collision_hulls), transform)
    distance = vertices @ planes[:, :3].T + planes[:, 3]
    if np.any(distance.max(0) < 0):
        return False
    if np.any(distance.min(1) >= 0):
        return True
    for part in hazard.parts:
        points = _transform(part.vertices, transform)
        if any(len(_clip(points[list(face)], planes)) for face in part.faces):
            return True
    return False


@dataclass(frozen=True)
class HazardFrame:
    hazard: Hazard
    state: TrackState
    cameras: tuple[SensorSample, ...]
    in_frustum: dict[str, bool]


@dataclass(frozen=True)
class Injection:
    """The input plus one track. Its changing box center differs from the fixed hinge frame."""

    sequence: SequenceRecord
    frames: tuple[HazardFrame, ...]
    T_world_asset: np.ndarray
    distance_m: float
    lateral_offset_m: float
    map_parts: tuple[Part, ...]
    ground_residual_m: float


def _map_segments(elements, ego):
    kinds = {"3d_lanes": "lane_line", "3d_road_boundaries": "curb", "3d_poles": "pole"}
    segments = []
    inverse = np.linalg.inv(ego)
    for e in elements:
        name = e.get("type", e.get("kind", ""))
        kind = kinds.get(name, name)
        if kind not in ("lane_line", "curb", "pole", "road", "static_obstacle", "static_polygon"):
            continue
        points = _transform(e["vertices"], inverse)
        if kind in ("static_obstacle", "static_polygon"):
            segments.append((kind, points, e))
            continue
        for a, b in pairwise(points):
            # Keep long segments spanning the local scene even if both
            # endpoints are outside the 180 m map window.
            if (np.minimum(a[:2], b[:2]) > 90).any() or (np.maximum(a[:2], b[:2]) < -90).any():
                continue
            if np.linalg.norm((b - a)[: (3 if kind == "pole" else 2)]) > 1e-5:
                segments.append((kind, np.array([a, b]), e))
    return segments


def _surface(segments, xy):
    # Fit local grade and bank to the nearest points on mapped 3D lines.
    # Absent map support, the metric ego ground plane defines the replay.
    samples = []
    for kind, line, _ in segments:
        if kind not in ("lane_line", "road", "curb"):
            continue
        a, b = line
        v = b[:2] - a[:2]
        p = a + np.clip((xy - a[:2]) @ v / (v @ v), 0, 1) * (b - a)
        if np.linalg.norm(p[:2] - xy) < 10 and abs(p[2]) < 4:
            samples.append(p)
    if not samples:
        return _pose([*xy, 0])
    p = np.array(samples)
    p = p[abs(p[:, 2] - np.median(p[:, 2])) < 1.5]
    if not len(p):
        raise ValueError("Ambiguous ground level")
    xy_delta = p[:, :2] - xy
    design = np.column_stack([xy_delta, np.ones(len(p))])
    slope = np.linalg.solve(design.T @ design + np.diag([0.3, 0.3, 0]), design.T @ p[:, 2])
    if np.linalg.norm(slope[:2]) > 0.3:
        raise ValueError("Unsafe road grade")
    normal = np.r_[-slope[:2], 1.0]
    forward = np.r_[1.0, 0.0, slope[0]]
    normal /= np.linalg.norm(normal)
    forward /= np.linalg.norm(forward)
    return _pose([*xy, slope[2]], np.column_stack([forward, np.cross(normal, forward), normal]))


def _road_parts(segments, surface):
    inverse = np.linalg.inv(surface)
    for kind, line, e in segments:
        points = _transform(line, inverse)
        if kind == "road":
            continue
        if kind in ("static_obstacle", "static_polygon"):
            if np.ptp(points[:, 2]) < 1e-6:
                points = np.vstack([points, points + [0, 0, e.get("height_m", 1.0)]])
            yield _convex("obstacle", points, "curb")
            continue
        if kind == "pole":
            yield vehicles.build_road_proxy(points, "pole", e.get("width_m"))
            continue
        if np.max(abs(points[:, 2])) > 1.5:
            continue
        points[:, 2] = -0.004 if kind == "lane_line" else 0.0
        if np.linalg.norm(points[1, :2] - points[0, :2]) > 1e-5:
            yield vehicles.build_road_proxy(points, kind, e.get("width_m"), e.get("height_m"))


def _track_for(hazard, pose, timestamp, track_id):
    lo, hi = hazard.bounds
    box_pose = pose @ _pose([*(lo[:2] + hi[:2]) / 2, lo[2]])
    return TrackState(
        track_id,
        timestamp,
        hazard.family,
        box_pose,
        hazard.lwh_m,
        "bottom_center",
        False,
        asset_ref="procedural/" + hazard.family,
    )


def _candidate_clear(hazard, pose, obstacles, parts):
    inverse = np.linalg.inv(pose)
    # A sphere about the local origin bounds all fixed pieces. Include the
    # whole hinge orbit for a moving door.
    radius = np.linalg.norm(hazard.bounds, axis=1).max()
    if hazard.hinge_m is not None:
        radius += 2 * np.linalg.norm(hazard.hinge_m)

    def near(vertices):
        return (vertices.min(0) < radius).all() and (vertices.max(0) > -radius).all()

    for vertices in obstacles:
        points = _transform(vertices, inverse)
        if near(points) and _collides(hazard, points):
            return False
    for part in parts:
        if part.name != "lane_line" and near(part.vertices) and _collides(hazard, part.vertices):
            return False
    return True


def _path_pose(groups, ego, distance, lateral, follow):
    """Walk the measured XY polyline, continuing on the last forward tangent."""
    origin = np.zeros(2)
    forward = np.array([1.0, 0.0])
    if follow:
        inverse = np.linalg.inv(ego)
        for group in groups[1:]:
            point = (inverse @ group[0].T_world_ego)[:2, 3]
            step = point - origin
            length = np.linalg.norm(step)
            if length < 1e-4:
                continue
            if step @ forward <= 0:
                raise ValueError("Ego path reverses direction")
            forward = step / length
            if length >= distance:
                break
            distance -= length
            origin = point
    left = np.array([-forward[1], forward[0]])
    return origin + distance * forward + lateral * left, forward


def inject_cornercase_into_sequence(
    sequence: SequenceRecord,
    family: str | Hazard,
    *,
    distance_m: float | None = None,
    lateral_offset_m: float = 0.0,
    follow_ego_path: bool = False,
    seed: int = 0,
    camera_ids=None,
    window_timestamps_ns=None,
    require_all_cameras: bool = False,
    ego_lwh_m=(4.9, 2.0, 1.8),
    track_id="hazard",
    **parameters,
) -> Injection:
    """Place a fixed hazard along the initial ego heading, sampling only if distance is unset.

    Set follow_ego_path to measure distance and left offset along the selected
    XY trajectory, continuing on its final tangent beyond the last sample.
    Given distances are hard constraints. Check all selected ego poses, valid
    dynamic boxes at each tick, sparse static boxes, curbs, poles and solid
    map obstacles. A door opens from zero to the requested angle over the
    selected timestamps. At least one selected camera must see the geometry
    on each tick. Occlusion is measured separately by the renderer.
    """
    if isinstance(family, Hazard) and parameters:
        raise ValueError("Cannot override an existing hazard")
    asset = family if isinstance(family, Hazard) else build_hazard(family, **parameters)
    if (distance_m is not None and not 10 <= distance_m <= 45) or not np.isfinite(lateral_offset_m):
        raise ValueError("Expected a distance of 10–45 m and finite lateral offset")
    if len(ego_lwh_m) != 3 or not np.isfinite(ego_lwh_m).all() or min(ego_lwh_m) <= 0:
        raise ValueError("Invalid ego dimensions")
    if any(t.track_id == track_id for t in sequence.tracks):
        raise ValueError("Track ID already present")
    grid = sorted({c.timestamp_ns for c in sequence.cameras})
    times = grid if window_timestamps_ns is None else list(window_timestamps_ns)
    if not times or times != sorted(set(times)) or set(times) - set(grid):
        raise ValueError("Invalid timestamp window")
    names = (
        set(camera_ids)
        if camera_ids is not None
        else {
            c.sensor_id
            for c in sequence.cameras
            if c.camera_model == "pinhole" and c.T_ego_sensor[0][2] > 0
        }
    )
    groups = [
        tuple(c for c in sequence.cameras if c.timestamp_ns == t and c.sensor_id in names)
        for t in times
    ]
    if not names or any({c.sensor_id for c in group} != names for group in groups):
        raise ValueError("Missing synchronized front cameras")
    for group in groups:
        for c in group:
            _frustum(c)
            if not np.allclose(c.T_world_ego, group[0].T_world_ego, atol=1e-5, rtol=0):
                raise ValueError("Inconsistent synchronized ego poses")
    ego = np.asarray(groups[0][0].T_world_ego)
    segments = _map_segments(sequence.map_elements, ego)
    obstacles = [
        _transform(render.box_corners(ego_lwh_m), np.array(group[0].T_world_ego))
        for group in groups
    ]
    obstacles.extend(
        _transform(render.box_corners(s.lwh_m), _bottom_pose(s))
        for s in sequence.tracks
        if s.validity and (not s.is_moving or s.timestamp_ns in times)
    )
    distances = (
        [distance_m]
        if distance_m is not None
        else np.random.default_rng(seed).permutation(np.arange(10.0, 45.1, 0.5))
    )
    for x in distances:
        xy, heading = _path_pose(groups, ego, x, lateral_offset_m, follow_ego_path)
        surface = _surface(segments, xy)
        if follow_ego_path:
            up = surface[:3, 2]
            direction = np.r_[heading, -(heading @ up[:2]) / up[2]]
            direction /= np.linalg.norm(direction)
            surface[:3, :2] = np.column_stack((direction, np.cross(up, direction)))
        pose = ego @ surface
        parts = tuple(_road_parts(segments, surface))
        if not _candidate_clear(asset, pose, obstacles, parts):
            continue
        frames = []
        for timestamp, group in zip(times, groups):
            h = asset
            if h.hinge_m is not None and len(times) > 1:
                fraction = (timestamp - times[0]) / (times[-1] - times[0])
                h = asset.at_angle(fraction * asset.door_angle_deg)
            visible = {c.sensor_id: in_frustum(h, pose, c) for c in group}
            if not (all if require_all_cameras else any)(visible.values()):
                break
            frames.append(HazardFrame(h, _track_for(h, pose, timestamp, track_id), group, visible))
        if len(frames) != len(times):
            continue
        residual = max(abs(f.hazard.bounds[0, 2]) for f in frames)
        if residual > 0.02:
            continue
        augmented = replace(sequence, tracks=(*sequence.tracks, *(f.state for f in frames)))
        return Injection(
            augmented,
            tuple(frames),
            pose,
            float(x),
            float(lateral_offset_m),
            parts,
            float(residual),
        )
    raise ValueError("No collision-free placement in the requested camera frusta")


def _actors(shot, frame):
    return [
        s
        for s in shot.sequence.tracks
        if s.validity
        and s.timestamp_ns == frame.state.timestamp_ns
        and s.track_id != frame.state.track_id
    ]


def _labels(shot):
    ids = sorted({s.track_id for s in shot.sequence.tracks} - {shot.frames[0].state.track_id})
    if len(ids) > 32764:
        raise ValueError("Too many instances for the object-index pass")
    return {key: i for i, key in enumerate(ids, 4)}


def _voxelize(grid, points, label):
    """Positive volume intersection, including solids thinner than a voxel."""
    lower = np.maximum(np.floor(points.min(0)).astype(int), 0)
    upper = np.minimum(np.ceil(points.max(0)).astype(int), grid.shape)
    if (upper <= lower).any():
        return
    indices = np.indices(upper - lower).reshape(3, -1).T + lower
    axes = _sat_axes(points)
    p = points @ axes
    radius = 0.5 * np.abs(axes).sum(0)
    low, high = p.min(0) - radius + 1e-8, p.max(0) + radius - 1e-8
    for start in range(0, len(indices), 4096):
        cells = indices[start : start + 4096]
        x = (cells + 0.5) @ axes
        hit = np.all((x > low) & (x < high), axis=1)
        grid[tuple(cells[hit].T)] = label


def occupancy_3d(shot: Injection, frame_index=0) -> dict:
    """XYZ ego grid, 0.5 m cells. The extra forward margin covers 45 m placements."""
    frame = shot.frames[frame_index]
    ego = np.asarray(frame.cameras[0].T_world_ego)
    local = np.linalg.inv(ego)
    asset = local @ shot.T_world_asset
    origin = np.array([-40.0, -20.0, -1.0])
    pitch = 0.5
    grid = np.zeros((180, 80, 12), np.uint8)
    i, j = np.indices(grid.shape[:2])
    xy = (np.stack([i, j], axis=2) + 0.5) * pitch + origin[:2]
    n = asset[:3, 2]
    if abs(n[2]) < 1e-6:
        raise ValueError("Vertical road plane")
    z = asset[2, 3] - (xy - asset[:2, 3]) @ n[:2] / n[2]
    k = np.floor((z - origin[2]) / pitch).astype(int)
    mask = (k >= 0) & (k < grid.shape[2])
    grid[i[mask], j[mask], k[mask]] = 1
    for p in shot.map_parts:
        _voxelize(
            grid,
            (_transform(p.vertices, asset) - origin) / pitch,
            2 if p.name == "lane_line" else 5,
        )
    for state in _actors(shot, frame):
        box = _transform(render.box_corners(state.lwh_m), local @ _bottom_pose(state))
        _voxelize(grid, (box - origin) / pitch, 3)
    for v in frame.hazard.collision_hulls:
        _voxelize(grid, (_transform(v, asset) - origin) / pitch, HAZARD_CLASS)
    if not (grid == HAZARD_CLASS).any():
        raise ValueError("Hazard outside occupancy grid")
    return {
        "semantic": grid,
        "origin_m": origin,
        "voxel_size_m": pitch,
        "T_world_ego": ego,
        "timestamp_ns": frame.state.timestamp_ns,
        "classes": np.array(["empty", "road", "lane", "actor", "hazard", "static"]),
    }


_EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]


def _project(xyz, k):
    return xyz[:, :2] / xyz[:, 2:] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]


def _draw_segments(draw, segments, planes, k, color, width):
    # Parametric clipping on all six planes avoids joining points across Z=0.
    p = np.asarray(segments)
    a = p[:, 0] @ planes[:, :3].T + planes[:, 3]
    b = p[:, 1] @ planes[:, :3].T + planes[:, 3]
    t = np.divide(a, a - b, out=np.zeros_like(a), where=a != b)
    lo = np.where(a < 0, t, 0).max(1)
    hi = np.where(b < 0, t, 1).min(1)
    valid = (lo <= hi) & ~((a < 0) & (b < 0)).any(1)
    points = (
        p[valid, :1]
        + (p[valid, 1:] - p[valid, :1]) * np.stack([lo[valid], hi[valid]], axis=1)[:, :, None]
    )
    uv = _project(points.reshape(-1, 3), k)
    for line in uv.reshape(-1, 4):
        draw.line(line.tolist(), fill=color, width=width)
    return uv


def _part_state(shot, frame, name):
    h = frame.hazard
    rotation = _rotation(-h.door_angle_deg) if name == "door" else np.eye(3)
    vertices = np.vstack([p.vertices for p in h.parts if p.name == name]) @ rotation
    lo, hi = _bounds(vertices)
    anchor = rotation @ np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]
    return replace(
        frame.state,
        category=name,
        lwh_m=hi - lo,
        T_world_object=shot.T_world_asset @ _pose(anchor, rotation),
    )


def layout_conditioning(shot: Injection, frame_index: int, camera_id: str):
    """Return an RGB control image and metric labels with integer-center OpenCV pixels."""
    frame = shot.frames[frame_index]
    camera = next(c for c in frame.cameras if c.sensor_id == camera_id)
    canvas = Image.new("RGB", (camera.width, camera.height))
    draw = ImageDraw.Draw(canvas)
    cam = np.linalg.inv(camera.T_world_sensor)
    planes = _frustum(camera)
    lines = {}
    for part in shot.map_parts:
        if part.name not in ("lane_line", "curb", "pole"):
            continue
        rings = part.vertices.reshape(2, -1, 3)
        lines.setdefault(part.name, []).append(rings.mean(1))
    for kind, segments in lines.items():
        v = _transform(np.array(segments), cam @ shot.T_world_asset)
        color = (37, 167, 250) if kind == "lane_line" else (87, 238, 174)
        _draw_segments(draw, v, planes, camera.intrinsics, color, 2)
    labels = _labels(shot)
    objects = []

    def box(state, label, color, width):
        xyz = _transform(render.box_corners(state.lwh_m), _bottom_pose(state))
        points = _transform(xyz, cam)
        clipped = _draw_segments(
            draw, points[np.asarray(_EDGES)], planes, camera.intrinsics, color, width
        )
        uv, z = project_box_corners_opencv(state, camera)
        positive = z > 0.01
        # Projected boxes use the whole cuboid, independent of occlusion.
        if positive.all():
            xyxy = _bounds(uv).ravel()
            xyxy = np.clip(xyxy, [-0.5] * 4, [camera.width - 0.5, camera.height - 0.5] * 2)
            valid = (xyxy[2:] > xyxy[:2]).all()
        else:
            valid = len(clipped) > 0
            xyxy = _bounds(clipped).ravel() if valid else None
        return {
            "track_id": state.track_id,
            "category": state.category,
            "id": label,
            "T_world_box_bottom": _bottom_pose(state).tolist(),
            "lwh_m": list(state.lwh_m),
            "corners_world_m": xyz.tolist(),
            "corners_px": [v.tolist() if ok else None for v, ok in zip(uv, positive)],
            "bbox_xyxy_px": xyxy.tolist() if valid else None,
        }

    for s in _actors(shot, frame):
        objects.append(box(s, labels[s.track_id], (189, 132, 255), 1))
    target = box(frame.state, HAZARD_ID, (255, 152, 41), 2)
    parts = []
    for name, index in (("door", DOOR_ID), ("load", LOAD_ID)):
        if any(p.name == name for p in frame.hazard.parts):
            parts.append(box(_part_state(shot, frame, name), index, (255, 64, 84), 2))
    return canvas, {
        "camera": camera.to_dict(),
        "hazard": target,
        "actors": objects,
        "parts": parts,
        "in_frustum": frame.in_frustum[camera_id],
        "door_angle_deg": frame.hazard.door_angle_deg,
        "hinge_m": frame.hazard.hinge_m,
        "T_world_asset": shot.T_world_asset.tolist(),
    }


def _packed(parts):
    return [
        {
            "name": p.name,
            "vertices": p.vertices.tolist(),
            "faces": p.faces,
            "materials": p.materials,
        }
        for p in parts
    ]


def _job(shot, output, config):
    labels = _labels(shot)
    frames = []
    for index, frame in enumerate(shot.frames):
        cameras = {}
        for c in frame.cameras:
            key = render._identifier(c.sensor_id)
            sensor = render._sensor(c.to_dict())
            # OpenCV uses integer pixel centers. Blender's film gate starts
            # half a pixel earlier on each axis.
            sensor["K"][0][2] += 0.5
            sensor["K"][1][2] += 0.5
            cameras[key] = sensor
        actors = [
            {
                "label": labels[s.track_id],
                "category": s.category,
                "lwh_m": s.lwh_m,
                "pose": _bottom_pose(s).tolist(),
            }
            for s in _actors(shot, frame)
        ]
        box = _bottom_pose(frame.state)
        offset = np.linalg.solve(box, shot.T_world_asset)
        parts = [replace(p, vertices=_transform(p.vertices, offset)) for p in frame.hazard.parts]
        frames.append(
            {
                "index": index,
                "cameras": cameras,
                "actors": actors,
                "parts": _packed(parts),
                "pose": box.tolist(),
                "lwh_m": frame.state.lwh_m,
            }
        )
    return {
        "config": config,
        "output": str(output),
        "frames": frames,
        "roads": _packed(shot.map_parts),
        "T_world_asset": shot.T_world_asset.tolist(),
    }


def _render_shard(job):
    """Blender side of the persistent sequence worker protocol."""
    from mathutils import Matrix

    scene = bpy.context.scene
    passes._clear_scene()
    config = job["config"]
    passes._gpu(scene, config["backend"])
    passes._lighting(scene, np.zeros(3), 10, config)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.compositor_device = "CPU"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 4
    scene.cycles.seed = 23
    scene.view_settings.view_transform = "AgX"
    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_object_index = True
    scene.camera = passes._object(bpy.data.cameras.new("Pinhole"), (0, 0, 0), np.array([1, 0, 0]))
    scene.camera.data.clip_start = 0.01
    scene.camera.data.clip_end = 2000
    temp = Path(job["passes"])
    passes._compositor(scene, temp, {"id": "IndexOB", "z": "Depth"})
    vehicles.FINISHES.update({k: vehicles.Finish(*v) for k, v in _FINISHES.items()})
    palette = {k: render._material(k) for k in vehicles.FINISHES}

    def mesh(name, parts, label, pose):
        ob = render._mesh(name, parts, palette, label)
        ob.matrix_world = Matrix(pose)
        return ob

    def unpack(parts):
        return [vehicles.Part(**{**p, "vertices": np.asarray(p["vertices"])}) for p in parts]

    road = _box("road", [0, 0, -0.08], [450, 450, 0.16], "road")
    ground = mesh("surface", [road], 0, job["T_world_asset"])
    environment = [ground]
    if job["roads"]:
        environment.append(mesh("map", unpack(job["roads"]), 0, job["T_world_asset"]))
    labels = np.arange(32768, dtype=np.uint32)
    frames = []
    for frame in job["frames"]:
        hazards = []
        parts = unpack(frame["parts"])
        for label in (HAZARD_ID, DOOR_ID, LOAD_ID):
            subset = [
                p
                for p in parts
                if {"door": DOOR_ID, "load": LOAD_ID}.get(p.name, HAZARD_ID) == label
            ]
            if subset:
                hazards.append(mesh("hazard", subset, label, frame["pose"]))
        actors = []
        for actor in frame["actors"]:
            dims = actor["lwh_m"]
            if actor["category"] in ("automobile", "car", "truck", "heavy_truck", "bus", "vehicle"):
                pieces = vehicles.build_vehicle(dims).parts
            else:
                pieces = [_box("actor", [0, 0, dims[2] / 2], dims, "trim")]
            actors.append(mesh("actor", pieces, actor["label"], actor["pose"]))
        layer.update()
        # Measure actual contact vertices against the rendered road object.
        to_road = np.array(ground.matrix_world.inverted() @ hazards[0].matrix_world)
        vertices = np.array([v.co[:] for v in hazards[0].data.vertices])
        contacts = vertices[vertices[:, 2] <= vertices[:, 2].min() + 1e-6]
        residuals = []
        for p in _transform(contacts, to_road):
            ok, hit, *_ = ground.ray_cast(p + [0, 0, 2], (0, 0, -1))
            if not ok:
                raise ValueError("Missed road surface")
            residuals.append(float(abs(p[2] - hit.z)))
        corners = {}
        for name, sensor in frame["cameras"].items():
            directory = Path(job["output"]) / f"{frame['index']:06d}" / name
            directory.mkdir(parents=True)
            for ob in environment + actors:
                ob.hide_render = False
            projection = render._calibrate(scene, sensor)
            # Measure every projectable corner, including off-axis boxes
            # straddling the near plane of a neighboring camera.
            xyz = render.box_corners(frame["lwh_m"])
            clip = (
                np.column_stack([xyz, np.ones(8)])
                @ (projection @ np.array(hazards[0].matrix_world)).T
            )
            corners[name] = [
                (
                    (p[:2] / p[3] * [1, -1] + 1) * [sensor["width"] / 2, sensor["height"] / 2] - 0.5
                ).tolist()
                if p[3] > 0.01
                else None
                for p in clip
            ]
            scene.cycles.samples = config["samples"]
            scene.cycles.use_denoising = config["denoise"]
            ids, z = render._passes(scene, temp, labels, directory / "rgb.png")
            visible = (ids >= HAZARD_ID) & (ids <= LOAD_ID)
            np.save(directory / "part_id.npy", np.where(visible, ids, 0).astype(np.uint8))
            ids[visible] = HAZARD_ID
            np.save(directory / "instance_id.npy", ids)
            np.save(directory / "z_depth_m.npy", z)
            passes._write_png(directory / "hazard_visible_mask.png", visible.astype(np.uint8) * 255)
            for ob in environment + actors:
                ob.hide_render = True
            scene.cycles.samples = 1
            scene.cycles.use_denoising = False
            isolated, _ = render._passes(scene, temp, labels)
            passes._write_png(
                directory / "hazard_amodal_mask.png", (isolated > 0).astype(np.uint8) * 255
            )
        frames.append({"corners": corners, "ground_residual_m": max(residuals)})
        bpy.data.batch_remove(hazards + actors)
    return {"frames": frames}


def _finish_view(path, shot, index, name, measured):
    layout, labels = layout_conditioning(shot, index, name)
    observed = measured["corners"][name]
    expected = labels["hazard"]["corners_px"]
    labels["blender_corners_px"] = observed
    errors = []
    for obs, ref in zip(observed, expected, strict=True):
        if (obs is None) != (ref is None):
            raise ValueError("Inconsistent near-plane clipping")
        if ref is not None:
            errors.append(float(np.linalg.norm(np.subtract(obs, ref))))
    if (not errors and labels["in_frustum"]) or (errors and np.percentile(errors, 95) > 1):
        raise ValueError("Projection gate failed")
    with Image.open(path / "rgb.png") as rgb:
        pixels = np.array(rgb.convert("RGB"))
    Image.fromarray(pixels).save(path / "rgb.png")
    with Image.open(path / "hazard_visible_mask.png") as im:
        visible = np.asarray(im) > 0
    with Image.open(path / "hazard_amodal_mask.png") as im:
        amodal = np.asarray(im) > 0
    ids = np.load(path / "instance_id.npy", allow_pickle=False)
    part_ids = np.load(path / "part_id.npy", allow_pickle=False)
    z = np.load(path / "z_depth_m.npy", allow_pickle=False)
    valid_parts = {0, HAZARD_ID, *(part["id"] for part in labels["parts"])}
    if (
        pixels.shape[:2] != layout.size[::-1]
        or z.shape != ids.shape
        or z.shape != pixels.shape[:2]
        or amodal.shape != z.shape
        or ids.dtype != np.uint32
        or part_ids.dtype != np.uint8
        or not set(np.unique(part_ids)) <= valid_parts
        or not np.array_equal(part_ids > 0, visible)
        or z.dtype.kind != "f"
        or not np.isfinite(z).all()
        or (z < 0).any()
        or (z[visible] <= 0).any()
        or not np.array_equal(visible, ids == HAZARD_ID)
        or (visible & ~amodal).any()
        or (amodal.any() and not labels["in_frustum"])
    ):
        raise ValueError("Invalid or inconsistent render passes")
    layout.save(path / "hdmap_layout_cond.png")
    summary = {
        "camera_id": name,
        "in_frustum": labels["in_frustum"],
        "visible_px": int(visible.sum()),
        "amodal_px": int(amodal.sum()),
        "projection_errors_px": errors,
        "projection_p95_px": float(np.percentile(errors, 95)) if errors else None,
        "ground_residual_m": measured["ground_residual_m"],
    }
    (path / "bbox_3d.json").write_text(json.dumps({**labels, **summary}, allow_nan=False))
    return summary


def _export_parents(seq, *lights):
    parents = [seq.rights, PROCEDURAL, *lights]
    rights = intersect_rights(parents)
    if (
        not rights.export_allowed
        or not {"derivatives", "redistribution"} <= set(rights.allowed_uses)
        or not public_record_allowed(seq.to_dict())
    ):
        raise ValueError("Export denied by source lineage")
    return parents


def _write_manifest(stage, shot, parents, frames, **settings):
    manifest = {
        "sequence_id": shot.sequence.sequence_id,
        "family": shot.frames[0].hazard.family,
        "parents": [p.to_dict() for p in parents],
        "distance_m": shot.distance_m,
        "lateral_offset_m": shot.lateral_offset_m,
        "frames": frames,
        **settings,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))


def export_conditioning(shot: Injection, output_dir: str | Path) -> Path:
    """Export synchronized CPU layouts, labels and occupancy without a Blender worker."""
    parents = _export_parents(shot.sequence)
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "conditioning"
        stage.mkdir()
        frames = []
        for i, frame in enumerate(shot.frames):
            folder = stage / f"{i:06d}"
            folder.mkdir()
            np.savez_compressed(folder / "occupancy_3d.npz", **occupancy_3d(shot, i))
            views = []
            for camera in frame.cameras:
                name = render._identifier(camera.sensor_id)
                view = folder / name
                view.mkdir()
                image, labels = layout_conditioning(shot, i, name)
                image.save(view / "layout.png")
                (view / "labels.json").write_text(json.dumps(labels, allow_nan=False))
                views.append(name)
            frames.append({"index": i, "timestamp_ns": frame.state.timestamp_ns, "views": views})
        _write_manifest(stage, shot, parents, frames)
        stage.rename(out)
    return out


class CornerCaseRenderer:
    """One persistent Cycles worker, atomic per-sequence exports and verified CC0 lighting."""

    def __init__(
        self,
        output_dir,
        *,
        light_manifest,
        light_id,
        blender_path=None,
        samples=8,
        gpu_id=None,
        backend="OPTIX",
        denoise=True,
    ):
        path, self.light = checked_light(light_manifest, light_id)
        self.pool = render.SequenceRenderer(
            output_dir,
            hdri_path=path,
            blender_path=blender_path,
            samples=samples,
            denoise=denoise,
            backend=backend,
            blender_threads=8,
            gpu_ids=None if gpu_id is None else [gpu_id],
        )
        self.worker = self.pool.workers[0]
        self.worker.args[-1] = str(Path(__file__).resolve())

    def render(self, shot: Injection, *, name=None) -> Path:
        seq = shot.sequence
        parents = _export_parents(seq, self.light)
        final = self.pool.root / render._identifier(name or seq.sequence_id)
        if final.exists():
            raise FileExistsError(final)
        stage = Path(tempfile.mkdtemp(dir=self.pool.root, prefix=".staging-"))
        try:
            job = _job(shot, stage, self.pool.config)
            result = self.worker.run(job)
            frames = []
            for i, (frame, measurement) in enumerate(
                zip(shot.frames, result["frames"], strict=True)
            ):
                if measurement["ground_residual_m"] > 0.02:
                    raise ValueError("Ground contact gate failed")
                folder = stage / f"{i:06d}"
                np.savez_compressed(folder / "occupancy_3d.npz", **occupancy_3d(shot, i))
                views = [
                    _finish_view(folder / c.sensor_id, shot, i, c.sensor_id, measurement)
                    for c in frame.cameras
                ]
                frames.append(
                    {"index": i, "timestamp_ns": frame.state.timestamp_ns, "views": views}
                )
            _write_manifest(
                stage,
                shot,
                parents,
                frames,
                samples=self.pool.config["samples"],
                backend=self.pool.config["backend"],
            )
            stage.rename(final)
            return final
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.close()


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).parents[1] / d) for d in ("sequence", "ops")]
    import _blender_fused_worker as passes
    import bpy
    import render_4d as render
    import vehicles
    from mathutils import Matrix

    # Reuse the established calibration, pass extraction and on-disk RPC.
    render.bpy, render.Matrix, render.passes, render.vehicles = bpy, Matrix, passes, vehicles
    render._render_shard = _render_shard
    render._serve()
