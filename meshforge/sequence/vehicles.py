"""Original metric road and vehicle solids. Axes are forward, left, up.

Every procedural vehicle is anchored midway between its four ground contacts.
Dimensions include mirrors and bumpers. Geometry is independent of Blender so
bounds, contact and the roof intervention can be audited before rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Finish:
    """Linear RGB and Principled BSDF parameters."""

    color: tuple[float, float, float]
    roughness: float
    metallic: float = 0.0
    coat: float = 0.0


FINISHES = {
    "paint": Finish((0.055, 0.22, 0.39), 0.23, 0.56, 0.85),
    "glass": Finish((0.012, 0.032, 0.054), 0.12, 0.30, 0.75),
    "rubber": Finish((0.013, 0.016, 0.019), 0.78),
    "trim": Finish((0.42, 0.48, 0.53), 0.29, 0.92),
    "black": Finish((0.009, 0.011, 0.014), 0.26, 0.23),
    "headlight": Finish((0.82, 0.91, 1.0), 0.14, 0.44, 0.9),
    "taillight": Finish((0.62, 0.006, 0.009), 0.17, 0.26, 0.9),
    "road": Finish((0.09, 0.097, 0.105), 0.91),
    "lane_line": Finish((0.88, 0.86, 0.76), 0.65),
    "curb": Finish((0.42, 0.40, 0.37), 0.84),
    "pole": Finish((0.24, 0.26, 0.27), 0.46, 0.65),
}


@dataclass(frozen=True)
class Part:
    name: str
    vertices: np.ndarray
    faces: tuple[tuple[int, ...], ...]
    materials: tuple[str, ...]  # one per polygon


@dataclass(frozen=True)
class Vehicle:
    lwh_m: tuple[float, float, float]
    parts: tuple[Part, ...]
    contacts_m: np.ndarray

    @property
    def bounds(self) -> np.ndarray:
        vertices = np.vstack([part.vertices for part in self.parts])
        return np.stack([vertices.min(axis=0), vertices.max(axis=0)])


def _dimensions(lwh_m) -> tuple[float, float, float]:
    values = np.asarray(lwh_m, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Expected three positive, finite metric dimensions")
    return tuple(map(float, values))


def _loft(name, rings, bands, caps=None) -> Part:
    """Join successive CCW sections. Bands can label individual side faces."""
    vertices = np.asarray(rings, dtype=float)
    count, n, _ = vertices.shape
    faces = [tuple(reversed(range(n)))]
    materials = [caps or bands[0]]
    for level, band in enumerate(bands):
        for i in range(n):
            a, b = level * n + i, level * n + (i + 1) % n
            faces.append((a, b, b + n, a + n))
            materials.append(band if isinstance(band, str) else band[i])
    faces.append(tuple(range((count - 1) * n, count * n)))
    materials.append(caps or bands[-1])
    return Part(name, vertices.reshape(-1, 3), tuple(faces), tuple(materials))


# A rounded rectangle with extra stations for B-pillars on the long sides.
_PLAN = np.array(
    [
        [1, -0.76],
        [1, 0.76],
        [0.96, 0.93],
        [0.87, 1],
        [0.05, 1],
        [-0.04, 1],
        [-0.87, 1],
        [-0.96, 0.93],
        [-1, 0.76],
        [-1, -0.76],
        [-0.96, -0.93],
        [-0.87, -1],
        [-0.04, -1],
        [0.05, -1],
        [0.87, -1],
        [0.96, -0.93],
    ]
)


def _ring(x, y, z, a, b):
    return np.column_stack((_PLAN * [a, b] + [x, y], np.full(len(_PLAN), z)))


def _panel(name, xyz, size, material):
    x, y, z = xyz
    a, b, h = np.asarray(size) / 2
    return _loft(name, [_ring(x, y, z + i * h, a, b) for i in (-1, 1)], [material])


def _round_section(radius, z, sides=40):
    angle = np.arange(sides) * (2 * pi / sides)
    return np.stack((radius * np.cos(angle), radius * np.sin(angle), np.full(sides, z)), axis=1)


def _wheel(x, y, radius, width, side):
    # Build along local Z then rotate about X, keeping winding outward.
    sections = [
        (0.90, -0.50),
        (1, -0.35),
        (1, 0.35),
        (0.94, 0.49),
        (0.68, 0.50),
        (0.64, 0.52),
        (0.58, 0.52),
        (0.55, 0.48),
    ]
    tire = _loft(
        "tire",
        [_round_section(r * radius, z * width) for r, z in sections],
        ["rubber"] * 4 + ["trim"] * 3,
        caps="black",
    )
    disc = _loft(
        "hub", [_round_section(0.19 * radius, a * width, 20) for a in (0.48, 0.58)], ["trim"]
    )
    parts = [tire, disc]
    for i in range(5):
        angle = i * 2 * pi / 5
        c, s = cos(angle), sin(angle)
        spoke = _panel(
            "spoke",
            (0.35 * radius, 0, 0.515 * width),
            (0.52 * radius, 0.13 * radius, 0.055 * width),
            "trim",
        )
        spoke.vertices[:, :2] = spoke.vertices[:, :2] @ [[c, s], [-s, c]]
        parts.append(spoke)
    for part in parts:
        v = part.vertices
        v[:] = np.column_stack((x + v[:, 0], y + side * v[:, 2], radius - side * v[:, 1]))
    return parts


def _cabin(length, width, base_h, delta):
    # Every horizontal section is nested in every lower one. Stretching Z
    # about the fixed belt line therefore contains the entire original solid,
    # including the slanted glass and pillars. No accessories move with it.
    belt = 0.595 * base_h
    sections = [
        (0, 1, 1),
        (0.043, 0.99, 0.99),
        (0.082, 0.97, 0.98),
        (0.84, 0.67, 0.835),
        (0.92, 0.637, 0.81),
        (1, 0.56, 0.74),
    ]
    rings = [
        _ring(
            -0.044 * length,
            0,
            belt + z * (base_h + delta - belt),
            length * 0.336 * a,
            width * 0.442 * b,
        )
        for z, a, b in sections
    ]
    glass = ["glass" if i in (0, 3, 5, 8, 11, 13) else "black" for i in range(len(_PLAN))]
    return _loft("cabin", rings, ["paint", "trim", glass, "black", "paint"], caps="paint")


def build_vehicle(lwh_m=(4.6, 1.86, 1.44), height_delta_m=0.0) -> Vehicle:
    """Build a low car, or its strictly nested +0.4 / +0.8 m intervention."""
    length, width, h = _dimensions(lwh_m)
    if height_delta_m not in (0.0, 0.4, 0.8):
        raise ValueError("height_delta_m must be 0, 0.4 or 0.8 m")
    # Longitudinal and transverse half dimensions in fractions of L and W.
    hull = [
        (0.115, 0.448, 0.412),
        (0.17, 0.48, 0.431),
        (0.245, 0.486, 0.44),
        (0.43, 0.49, 0.445),
        (0.535, 0.48, 0.444),
        (0.625, 0.409, 0.43),
    ]
    parts = [
        _loft(
            "body",
            [_ring(0, 0, z * h, a * length, b * width) for z, a, b in hull],
            ["black", "paint", "paint", "paint", "paint"],
        )
    ]
    radius = min(0.074 * length, 0.19 * width, 0.245 * h)
    contacts = []
    for sign in (-1, 1):
        parts.append(
            _panel(
                "bumper",
                (sign * 0.469 * length, 0, 0.27 * h),
                (0.062 * length, 0.826 * width, 0.13 * h),
                "paint",
            )
        )
        parts.append(
            _panel(
                "valance",
                (sign * 0.482 * length, 0, 0.203 * h),
                (0.032 * length, 0.73 * width, 0.064 * h),
                "black",
            )
        )
        for side in (-1, 1):
            x, y = sign * 0.31 * length, side * 0.41 * width
            parts.extend(_wheel(x, y, radius, 0.127 * width, side))
            contacts.append((x, y, 0.0))
            light = "headlight" if sign > 0 else "taillight"
            parts.append(
                _panel(
                    light,
                    (sign * 0.471 * length, side * 0.306 * width, 0.471 * h),
                    (0.049 * length, 0.221 * width, 0.071 * h),
                    light,
                )
            )
            parts.append(
                _panel(
                    "door_handle",
                    (length * (-0.06 + sign * 0.124), side * 0.444 * width, 0.53 * h),
                    (length * 0.037, width * 0.012, h * 0.02),
                    "trim",
                )
            )
        parts.append(
            _panel(
                "mirror",
                (0.214 * length, sign * 0.451 * width, 0.66 * h),
                (0.043 * length, 0.098 * width, 0.07 * h),
                "paint",
            )
        )
        parts.append(
            _panel(
                "mirror_stem",
                (0.22 * length, sign * 0.43 * width, 0.624 * h),
                (0.021 * length, 0.062 * width, 0.06 * h),
                "black",
            )
        )
    parts.extend(
        [
            _panel(
                "grille",
                (0.486 * length, 0, 0.405 * h),
                (0.023 * length, 0.41 * width, 0.125 * h),
                "black",
            ),
            _panel(
                "plate",
                (-0.489 * length, 0, 0.411 * h),
                (0.009 * length, 0.229 * width, 0.082 * h),
                "headlight",
            ),
            _cabin(length, width, h, height_delta_m),
        ]
    )
    return Vehicle((length, width, h + height_delta_m), tuple(parts), np.array(contacts))


def build_vehicle_pair(lwh_m=(4.6, 1.86, 1.44), height_delta_m=0.8) -> tuple[Vehicle, Vehicle]:
    if height_delta_m not in (0.4, 0.8):
        raise ValueError("A roof intervention requires 0.4 or 0.8 m")
    a = build_vehicle(lwh_m)
    length, width, h = a.lwh_m
    b = Vehicle(
        (length, width, h + height_delta_m),
        (*a.parts[:-1], _cabin(length, width, h, height_delta_m)),
        a.contacts_m,
    )
    return a, b


def metric_binding(vertices, dimensions_m, forward_axis="+X") -> np.ndarray:
    """Map a Z-up mesh to exact LWH with a centered tire-plane origin."""
    axes = {"+X": 0, "+Y": -pi / 2, "-X": pi, "-Y": pi / 2}
    if forward_axis not in axes:
        raise ValueError("Specify the horizontal forward axis after glTF import")
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected finite XYZ vertices")
    c, s = cos(axes[forward_axis]), sin(axes[forward_axis])
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    oriented = v @ rotation.T
    lo, hi = oriented.min(axis=0), oriented.max(axis=0)
    if np.any(hi - lo < 1e-8):
        raise ValueError("Degenerate vehicle")
    anchor = (lo + hi) / 2
    anchor[2] = lo[2]
    scale = np.asarray(_dimensions(dimensions_m)) / (hi - lo)
    matrix = np.eye(4)
    matrix[:3, :3] = scale[:, None] * rotation
    matrix[:3, 3] = -scale * anchor
    return matrix


def bind_glb(path, dimensions_m, *, license, forward_axis="+X"):
    """Import a repaired CC vehicle into Blender, retaining its PBR materials.

    The caller supplies the license and the post-import heading. Input must be
    static and watertight. Return mesh objects with metric local vertices.
    """
    path = Path(path)
    if path.suffix.lower() != ".glb" or not str(license).startswith(("CC0-", "CC-BY-")):
        raise ValueError("Expected a CC-licensed .glb")
    import bpy
    from mathutils import Matrix

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()), merge_vertices=True)
    bpy.context.view_layer.update()
    imported = set(bpy.data.objects) - before
    meshes = {ob: ob.matrix_world.copy() for ob in imported if ob.type == "MESH"}
    vertices = [matrix @ v.co for ob, matrix in meshes.items() for v in ob.data.vertices]
    transform = Matrix(metric_binding(vertices, dimensions_m, forward_axis).tolist())
    for ob, matrix in meshes.items():
        ob.animation_data_clear()
        ob.parent = None
        ob.data = ob.data.copy()
        ob.data.transform(transform @ matrix)
        ob.matrix_world = Matrix.Identity(4)
    bpy.data.batch_remove(list(imported.difference(meshes)))
    return list(meshes)


def build_road_proxy(points, kind="road", width_m=None, height_m=None) -> Part:
    """Sweep a road, line or curb along a 3D centerline, or a pole along its axis.

    Road points lie on the wearing surface. Line and curb points lie at
    their bases. A pole takes its diameter from width_m.
    """
    defaults = {
        "road": (10.5, 0.16),
        "lane_line": (0.13, 0.006),
        "curb": (0.19, 0.15),
        "pole": (0.12, 0.12),
    }
    if kind not in defaults:
        raise ValueError(f"Unknown road part {kind}")
    w, h = defaults[kind]
    width, height, _ = _dimensions(
        (w if width_m is None else width_m, h if height_m is None else height_m, 1)
    )
    line = np.asarray(points, dtype=float)
    if line.ndim != 2 or line.shape[1] != 3 or len(line) < 2 or not np.isfinite(line).all():
        raise ValueError("Expected a finite 3D polyline with at least two vertices")
    delta = np.diff(line, axis=0)
    if kind != "pole":
        delta[:, 2] = 0
    norms = np.linalg.norm(delta, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Coincident centerline stations")
    directions = delta / norms[:, None]
    tangents = np.vstack([directions[0], directions[:-1] + directions[1:], directions[-1]])
    lengths = np.linalg.norm(tangents, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("Reversing centerline")
    tangents /= lengths[:, None]
    rings = []
    if kind == "pole":
        axis = np.eye(3)[np.argmin(abs(tangents[0]))]
        circle = _round_section(width / 2, 0, 16)
        for p, tangent in zip(line, tangents):
            axis = axis - tangent * (axis @ tangent)
            if np.linalg.norm(axis) < 1e-8:
                raise ValueError("Pole bends too sharply")
            axis /= np.linalg.norm(axis)
            rings.append(p + circle[:, :2] @ [axis, np.cross(tangent, axis)])
    else:
        up = np.array([0, 0, height])
        offsets = np.cross([0, 0, 1], tangents) * (width / 2)
        offsets[1:-1] /= lengths[1:-1, None] / 2
        for p, side in zip(line, offsets):
            bottom = p - up if kind == "road" else p
            rings.append([bottom - side, bottom + side, bottom + side + up, bottom - side + up])
    return _loft(kind, rings, [kind] * (len(line) - 1))
