"""Coding-to-4D-Scene. Metric rigid and articulated scenes, with a Blender exporter.

build_scene is a deterministic blueprint. Active bodies have their release
pose until simulate_scene or export_scene runs Blender Bullet. Clocks start
at zero. Actor origins are hull centres and cameras use OpenCV axes (right,
down, forward), pixel centres at half integers. Matrices map local to world,
+Z up. Road axes are forward, left, up. Instance 0 is the environment.

Example:
    scene = build_scene("tabletop_stack_collapse", seed=2)
    metrics = export_scene(scene, "clip", hdri_path="studio.hdr", gpu=0)

The manifest carries the resolved trajectories in metres, seconds and radians.
Root archives index time first, then camera (when applicable), then surface
sample. Each nonterminal view additionally carries dense flow.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np

ARCHETYPES = (
    "tabletop_stack_collapse",
    "articulated_cabinet_interaction",
    "object_drop_and_settle",
    "ad_pedestrian_crosswalk_cutin",
    "ad_workzone_lane_merge",
    "ad_sudden_door_and_debris",
)
RIGS = ("orbit", "chase", "vehicle_3cam")
_CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))
_CV = np.diag([1.0, -1.0, -1.0, 1.0])
_TICK_HZ = 480
_CONTACT_M = 0.0001


@dataclass(frozen=True)
class ActorTrajectory4D:
    name: str
    instance_id: int
    size_m: tuple[float, float, float]
    world_from_local: np.ndarray
    mass_kg: float
    friction: float
    restitution: float
    hull: str
    motion: str
    model: str
    color: tuple[float, float, float]
    linear_damping: float = 0.40
    angular_damping: float = 0.88


@dataclass(frozen=True)
class CameraTrajectory4D:
    name: str
    width: int
    height: int
    K: np.ndarray
    world_from_camera: np.ndarray


@dataclass(frozen=True)
class ContactEvent:
    """Hull contact state edge at an integer simulation tick, including initial support."""

    actor_a: str
    actor_b: str
    tick: int
    tick_hz: int
    state: str

    @property
    def timestamp_s(self):
        return self.tick / self.tick_hz


@dataclass(frozen=True)
class Lighting4D:
    sun_elevation_deg: float
    exposure_ev: float
    haze_per_m: float


@dataclass(frozen=True)
class Scene4DSpec:
    """A synchronized blueprint or resolved clip with the same ordered actor IDs."""

    archetype: str
    seed: int
    fps: int
    rig: str
    actors: tuple[ActorTrajectory4D, ...]
    cameras: tuple[CameraTrajectory4D, ...]
    lighting: tuple[Lighting4D, ...]
    joints: tuple[dict, ...]
    contacts: tuple[ContactEvent, ...] = ()
    simulated: bool = False

    @property
    def frames(self):
        return len(self.lighting)

    @property
    def domain(self):
        return "driving" if self.archetype.startswith("ad_") else "embodied"

    def to_dict(self):
        """Return a portable, JSON-ready graph including exact contact clocks."""
        result = {
            **asdict(self),
            "domain": self.domain,
            "gravity_m_s2": [0, 0, -9.81],
            "contact_tolerance_m": _CONTACT_M,
            "bullet_hz": _TICK_HZ,
            "time_s": np.arange(self.frames) / self.fps,
            "contacts": [dict(asdict(e), timestamp_s=e.timestamp_s) for e in self.contacts],
        }
        return json.loads(json.dumps(result, allow_nan=False, default=lambda x: x.tolist()))

    @classmethod
    def from_dict(cls, data):
        actors = tuple(
            ActorTrajectory4D(
                **{
                    **a,
                    "world_from_local": np.asarray(a["world_from_local"]),
                    "size_m": tuple(a["size_m"]),
                    "color": tuple(a["color"]),
                }
            )
            for a in data["actors"]
        )
        cameras = tuple(
            CameraTrajectory4D(
                **{
                    **c,
                    "K": np.asarray(c["K"]),
                    "world_from_camera": np.asarray(c["world_from_camera"]),
                }
            )
            for c in data["cameras"]
        )
        events = tuple(
            ContactEvent(**{k: v for k, v in e.items() if k != "timestamp_s"})
            for e in data["contacts"]
        )
        return cls(
            data["archetype"],
            data["seed"],
            data["fps"],
            data["rig"],
            actors,
            cameras,
            tuple(Lighting4D(**l) for l in data["lighting"]),
            tuple(data["joints"]),
            events,
            data["simulated"],
        )


def _dump(path, value):
    path.write_text(
        json.dumps(value, allow_nan=False, default=lambda x: x.tolist()), encoding="utf8"
    )


def _smooth(u):
    x = np.clip(u, 0, 1)
    return x * x * (3 - 2 * x)


def lighting_trajectory(frames, start=Lighting4D(58, 0.3, 0.001), end=Lighting4D(7, -0.65, 0.026)):
    """Interpolate weather independently so relighting preserves dynamics and calibration."""
    values = np.array([list(asdict(x).values()) for x in (start, end)])
    if (
        frames < 2
        or not np.isfinite(values).all()
        or np.any(abs(values[:, 0]) > 90)
        or np.any(values[:, 2] < 0)
    ):
        raise ValueError("Invalid lighting or frame count")
    return tuple(
        Lighting4D(*(values[0] + s * (values[1] - values[0])))
        for s in _smooth(np.linspace(0, 1, frames))
    )


def _pose(x, y, z, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0.0, 0.0, 0.0, 1.0]])


def _look(eye, target):
    z = np.subtract(target, eye)
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    return np.vstack((np.column_stack((x, np.cross(z, x), z, eye)), [0, 0, 0, 1]))


def _rig(actors, rig, width, height, u):
    by_name = {a.name: a.world_from_local[:, :3, 3] for a in actors}
    road = "ego" in by_name
    if rig == "vehicle_3cam" and not road:
        raise ValueError("vehicle_3cam needs an ego actor")
    cameras = []
    for i, offset in enumerate((0, 1, -1)):
        if rig == "vehicle_3cam":
            name = ("front_wide", "cross_left", "cross_right")[i]
            yaw = offset * math.radians(48)
            eyes = by_name["ego"] + [1.15, 0.48 * offset, 1.08]
            poses = [_look(e, e + [math.cos(yaw), math.sin(yaw), -0.115]) for e in eyes]
            fov = 90 if i == 0 else 80
        else:
            name = f"{rig}_{i}"
            fov = 56
            poses = []
            for t, f in enumerate(u):
                if road:
                    focus = by_name["ego"][t] + [6, 0, 0]
                    radius, rise = 13, 7
                else:
                    focus = np.array([0.0, -0.06, 1.36])
                    if rig == "chase":
                        moving = [
                            a.world_from_local[t, :3, 3] for a in actors if a.motion != "fixed"
                        ]
                        focus = 0.65 * focus + 0.35 * np.mean(moving, axis=0)
                    radius, rise = 3.12, 1.45
                angle = 0.86 * offset + (0.9 * (f - 0.5) if rig == "orbit" else -0.25)
                if road:
                    angle -= math.pi / 2
                eye = focus + [
                    radius * math.sin(angle),
                    -radius * math.cos(angle),
                    rise + 0.4 * abs(offset),
                ]
                poses.append(_look(eye, focus))
        focal = 0.5 * width / math.tan(math.radians(fov / 2))
        K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        cameras.append(CameraTrajectory4D(name, width, height, K, np.array(poses)))
    return tuple(cameras)


_TEAL = (0.018, 0.38, 0.43)
_GOLD = (0.97, 0.45, 0.045)
_RED = (0.85, 0.082, 0.028)
_CREAM = (0.83, 0.74, 0.56)
_BLUE = (0.04, 0.17, 0.55)
_DARK = (0.035, 0.045, 0.06)
_PALETTE = (_TEAL, _GOLD, _RED, _BLUE, _CREAM)


def _cabinet(add, joints, seed, u):
    from meshforge.parametric import BLUEPRINTS

    name = ("floor_cabinet", "nightstand", "storage_chest", "wall_cabinet")[seed % 4]
    blueprint = BLUEPRINTS[name]
    params = blueprint.sample_params(seed)
    unit = blueprint.build(params, seed)
    base = _pose(-params["width_m"] / 2, -params["depth_m"] / 2 + 0.12, 0.8)
    fractions = np.sin(np.pi * u) ** 2
    fractions[-1] = 0
    states = [unit.state_at(s) for s in fractions]
    matrices = [unit.transforms(s) for s in states]
    for joint in unit.joints:
        joints.append(
            {
                **asdict(joint),
                "world_from_assembly": base,
                "values": [s[joint.joint_id] for s in states],
            }
        )
    for key, part in unit.parts.items():
        lo, hi = np.array(part.local_bbox_m)
        bind = _pose(*((lo + hi) / 2))
        poses = np.array([base @ m[key] @ bind for m in matrices])
        moving = not np.allclose(poses, poses[:1])
        color = _GOLD if part.semantic_label == "handle" else (_TEAL if moving else _CREAM)
        add(key, hi - lo, poses, color, part.mass_kg, "kinematic" if moving else "fixed")
    for i, x in enumerate((-0.94, 0.94)):
        add(
            f"prop_{i}",
            (0.18, 0.18, 0.18),
            (x, 0.16, 0.89),
            (_RED, _BLUE)[i],
            0.28,
            "active",
            hull="SPHERE" if i else "BOX",
        )


def _tabletop(add, joints, kind, seed, rng, u):
    add("table", (3.4, 2.2, 0.14), (0, 0, 0.73), (0.52, 0.28, 0.12), 70, model="table")
    if kind == ARCHETYPES[1]:
        _cabinet(add, joints, seed, u)
    elif kind == ARCHETYPES[0]:
        h = rng.uniform(0.145, 0.17)
        for i in range(5):
            add(
                f"block_{i}",
                (0.165, 0.30, h),
                (0, 0, 0.8 + (i + 0.5) * h + i * 0.0002),
                _PALETTE[(seed + i) % 5],
                0.28,
                "active",
            )
        x = rng.uniform(0.17, 0.19) * (-1 if seed % 2 else 1)
        add("striker", (0.32,) * 3, (x, 0, 2.13), _RED, 1.3, "active", hull="SPHERE", bounce=0.45)
    else:
        add("step", (0.74, 1.35, 0.25), (-0.45, 0, 0.925), _TEAL, 9)
        add("upper_step", (0.48, 1.35, 0.20), (-0.58, 0, 1.15), _BLUE, 6)
        add(
            "roller",
            (0.24,) * 3,
            (-0.29, -0.26, rng.uniform(1.8, 2.05)),
            _GOLD,
            0.46,
            "active",
            hull="SPHERE",
            bounce=0.78,
        )
        add(
            "crate",
            (0.25, 0.23, 0.18),
            (-0.57, 0.25, rng.uniform(1.68, 1.92)),
            _RED,
            0.48,
            "active",
            bounce=0.6,
        )
        add(
            "ball",
            (0.30,) * 3,
            (rng.uniform(0.15, 0.5), 0.32, 1.87),
            _TEAL,
            0.34,
            "active",
            hull="SPHERE",
            bounce=0.89,
        )


def _driving(add, joints, kind, seed, rng, u):
    from meshforge.parametric import JointSpec

    add("road", (64, 12, 0.24), (9, 0, -0.12), (0.09, 0.095, 0.11), 1e5, model="road")
    stop = rng.uniform(11.5, 12.5)
    # Yield with constant deceleration, stopping short of the hazard.
    x = stop * (2 * u - u * u)
    add(
        "ego",
        (4.48, 1.83, 1.46),
        np.array([_pose(s, 0, 0.73) for s in x]),
        _BLUE,
        1600,
        "kinematic",
        model="car",
    )
    paint = _PALETTE[seed % len(_PALETTE)]
    if kind == ARCHETYPES[3]:
        add("van", (4.9, 2.02, 2.04), (14, -2.97, 1.02), paint, 2350, "active", model="car")
        y = -4.25 + rng.uniform(6.1, 7.7) * u
        add(
            "pedestrian",
            (0.54, 0.62, 1.75),
            np.array([_pose(17.65, s, 0.875) for s in y]),
            _RED,
            72,
            "kinematic",
            model="person",
        )
    elif kind == ARCHETYPES[4]:
        f = _smooth((u - rng.uniform(0.05, 0.19)) / 0.64)
        x = 6.5 + 15.5 * u
        y = -3.55 * (1 - f)
        heading = np.arctan2(np.gradient(y), np.gradient(x))
        poses = np.array([_pose(s, v, 0.8, a) for s, v, a in zip(x, y, heading)])
        add("merging_car", (4.55, 1.84, 1.6), poses, paint, 1750, "kinematic", model="car")
        for i in range(6):
            add(
                f"cone_{i}",
                (0.4, 0.4, 0.75),
                (17 + i * 1.2, -3.95 + 0.4 * i, 0.375),
                _RED,
                3,
                "active",
                model="cone",
            )
        for i in range(3):
            add(
                f"barrier_{i}",
                (2.2, 0.46, 0.94),
                (22 + i * 2.4, -3.3, 0.47),
                _GOLD,
                240,
                model="barrier",
            )
    else:
        add("parked", (4.5, 1.9, 1.58), (17, -2.71, 0.79), paint, 1530, "active", model="car")
        joint = JointSpec(
            "hinge",
            "revolute",
            "parked",
            "door",
            (17.92, -1.76, 0.87),
            (0, 0, -1),
            0,
            math.radians(70),
        )
        angles = joint.limit_max * _smooth((u - rng.uniform(0.18, 0.32)) / 0.36)
        joints.append({**asdict(joint), "world_from_assembly": np.eye(4), "values": angles})
        poses = np.array([joint.transform(a) @ _pose(17.29, -1.69, 0.87) for a in angles])
        add("door", (1.26, 0.14, 1.12), poses, paint, 31, "kinematic", model="door")
        dist = rng.uniform(3.6, 4.35) * u
        poses = []
        for d in dist:
            # Wheel axle along +X. The contact point has zero tangential speed.
            a = -d / 0.39
            c, s = math.cos(a), math.sin(a)
            pose = _pose(20.15, -3.2 + d, 0.39)
            pose[:3, :3] = [[0, 0, 1], [c, -s, 0], [s, c, 0]]
            poses.append(pose)
        add(
            "tire",
            (0.78, 0.78, 0.26),
            np.array(poses),
            _DARK,
            12,
            "kinematic",
            model="tire",
            hull="CYLINDER",
        )


def build_scene(
    archetype: str,
    seed: int = 0,
    *,
    frames: int = 16,
    fps: int = 5,
    rig: str | None = None,
    resolution: tuple[int, int] = (384, 216),
) -> Scene4DSpec:
    """Build a scene without Blender. Frame rate must divide the fixed Bullet clock.

    Seeds cycle through a single door, a drawer, a flip lid and double doors.
    Physical time spans (frames - 1) / fps. Shortening it can prevent settling.
    """
    if archetype not in ARCHETYPES or rig not in (*RIGS, None):
        raise ValueError("Unknown archetype or camera rig")
    if (
        not all(type(i) is int for i in (seed, frames, fps, *resolution))
        or seed < 0
        or frames < 3
        or fps < 1
        or _TICK_HZ % fps
        or len(resolution) != 2
        or min(resolution) < 16
    ):
        raise ValueError("Invalid seed, sampling clock or resolution")
    road = archetype.startswith("ad_")
    rig = rig or ("vehicle_3cam" if road else "chase" if archetype == ARCHETYPES[2] else "orbit")
    actors, joints = [], []
    u = np.linspace(0, 1, frames)

    def add(name, size, pose, color, mass, motion="fixed", model=None, hull="BOX", bounce=0.28):
        matrices = np.asarray(pose)
        if matrices.ndim == 1:
            matrices = np.repeat(_pose(*pose)[None], frames, axis=0)
        actors.append(
            ActorTrajectory4D(
                name,
                len(actors) + 1,
                tuple(size),
                matrices,
                mass,
                0.64,
                bounce,
                hull,
                motion,
                model or hull.lower(),
                color,
                *((0.76, 0.993) if archetype == ARCHETYPES[2] else (0.40, 0.88)),
            )
        )

    program = _driving if road else _tabletop
    program(add, joints, archetype, seed, np.random.default_rng(seed), u)
    cameras = _rig(actors, rig, *resolution, u)
    scene = Scene4DSpec(
        archetype,
        seed,
        fps,
        rig,
        tuple(actors),
        cameras,
        lighting_trajectory(frames),
        tuple(joints),
    )
    verify_scene(scene)
    return scene


def _axes(actor):
    axes = actor.world_from_local[:, :3, :3].transpose(0, 2, 1)
    if actor.hull == "CYLINDER":
        # A rolling wheel is axisymmetric. Keep the radial support vertical.
        axes = axes.copy()
        axes[:, 1] = [0, 0, 1]
        axes[:, 0] = np.cross(axes[:, 1], axes[:, 2])
    return axes


def _gap(a, b):
    """Signed hull separation, vectorized across time. Positive means separated."""
    if b.hull == "SPHERE" and a.hull != "SPHERE":
        return _gap(b, a)
    d = a.world_from_local[:, :3, 3] - b.world_from_local[:, :3, 3]
    ra, rb = np.asarray(a.size_m) / 2, np.asarray(b.size_m) / 2
    if a.hull == "SPHERE":
        if b.hull == "SPHERE":
            return np.linalg.norm(d, axis=1) - ra[0] - rb[0]
        local = np.einsum("tij,tj->ti", _axes(b), d)
        return np.linalg.norm(np.maximum(np.abs(local) - rb, 0), axis=1) - ra[0]
    # OBB separating axes are the six face normals and nine edge cross-products.
    x, y = _axes(a), _axes(b)
    cross = np.cross(x[:, :, None], y[:, None, :]).reshape(len(x), 9, 3)
    axes = np.concatenate((x, y, cross), axis=1)
    norm = np.linalg.norm(axes, axis=2)
    r = np.abs(axes @ x.transpose(0, 2, 1)) @ ra + np.abs(axes @ y.transpose(0, 2, 1)) @ rb
    gap = np.abs(np.einsum("tij,tj->ti", axes, d)) - r
    return np.max(np.divide(gap, norm, out=np.full_like(gap, -np.inf), where=norm > 1e-7), axis=1)


def _timeline(actors, hz):
    events = []
    for a, b in combinations(actors, 2):
        gap = _gap(a, b)
        if gap[0] < -1e-6:
            raise ValueError(f"Initial penetration between {a.name} and {b.name}")
        if gap.min() < (-0.012 if "active" in (a.motion, b.motion) else -1e-6):
            raise ValueError(f"Excess penetration between {a.name} and {b.name}: {gap.min():.5f} m")
        if a.motion == b.motion == "fixed":
            continue
        touching = gap <= _CONTACT_M
        for tick in np.flatnonzero(np.diff(touching, prepend=False)):
            events.append(
                ContactEvent(a.name, b.name, int(tick), hz, "begin" if touching[tick] else "end")
            )
    return tuple(sorted(events, key=lambda e: e.timestamp_s))


def _check_matrices(m, frames):
    if m.shape != (frames, 4, 4):
        raise ValueError("Expected one 4x4 pose per frame")
    r = m[:, :3, :3]
    if (
        not np.isfinite(m).all()
        or np.max(abs(m)) > 1e3
        or not np.allclose(m[:, 3], [0, 0, 0, 1])
        or not np.allclose(np.linalg.det(r), 1, atol=1e-5)
        or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5)
    ):
        raise ValueError("Expected bounded, finite rigid trajectories")


def verify_scene(scene: Scene4DSpec) -> tuple[ContactEvent, ...]:
    """Check the graph and return contact edges on its output clock.

    Resolved scenes retain the higher-frequency Bullet edges in scene.contacts.
    """
    if (
        scene.archetype not in ARCHETYPES
        or scene.rig not in RIGS
        or scene.frames < 3
        or type(scene.fps) is not int
        or scene.fps <= 0
        or _TICK_HZ % scene.fps
        or len(scene.cameras) != 3
        or len({c.name for c in scene.cameras}) != 3
        or len({a.name for a in scene.actors}) != len(scene.actors)
        or not scene.actors
        or [a.instance_id for a in scene.actors] != list(range(1, len(scene.actors) + 1))
    ):
        raise ValueError("Invalid scene contract")
    for light in scene.lighting:
        if (
            not -90 <= light.sun_elevation_deg <= 90
            or not math.isfinite(light.exposure_ev)
            or not math.isfinite(light.haze_per_m)
            or light.haze_per_m < 0
        ):
            raise ValueError("Invalid lighting sample")
    for a in scene.actors:
        _check_matrices(a.world_from_local, scene.frames)
        if (
            not re.fullmatch("[a-zA-Z0-9_]+", a.name)
            or len(a.size_m) != 3
            or not np.isfinite([a.mass_kg, a.friction, a.restitution, *a.size_m]).all()
            or min(*a.size_m, a.mass_kg) <= 0
            or not 0 <= a.friction <= 1
            or not 0 <= a.restitution <= 1
            or not 0 <= a.linear_damping <= 1
            or not 0 <= a.angular_damping <= 1
            or a.hull not in ("SPHERE", "BOX", "CYLINDER")
            or (a.hull == "SPHERE" and len(set(a.size_m)) != 1)
            or (a.hull == "CYLINDER" and a.size_m[0] != a.size_m[1])
            or (a.motion == "fixed" and not np.allclose(a.world_from_local, a.world_from_local[0]))
            or a.motion not in ("fixed", "active", "kinematic")
        ):
            raise ValueError("Invalid physics parameters")
        if (
            np.linalg.norm(np.diff(a.world_from_local[:, :3, 3], axis=0), axis=1).max() * scene.fps
            > 50
        ):
            raise ValueError("Runaway trajectory")
    for c in scene.cameras:
        _check_matrices(c.world_from_camera, scene.frames)
        if (
            not re.fullmatch("[a-zA-Z0-9_]+", c.name)
            or min(c.width, c.height) < 16
            or c.K.shape != (3, 3)
            or not np.isfinite(c.K).all()
            or c.K[0, 0] <= 0
            or not np.allclose(
                c.K, [[c.K[0, 0], 0, c.width / 2], [0, c.K[0, 0], c.height / 2], [0, 0, 1]]
            )
        ):
            raise ValueError("Expected a centred square-pixel pinhole")
    return _timeline(scene.actors, scene.fps)


def _simulate(scene, root):
    """Record every exposed Bullet step before downsampling. No hidden substeps."""
    import bpy
    from mathutils import Matrix

    contacts = verify_scene(scene)
    if scene.simulated:
        return scene
    if not any(a.motion == "active" for a in scene.actors):
        return replace(scene, contacts=contacts, simulated=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.context.scene
    stride = _TICK_HZ // scene.fps
    ticks = (scene.frames - 1) * stride + 1
    world.render.fps = _TICK_HZ
    world.render.fps_base = 1.0
    world.frame_end = ticks
    world.gravity = (0, 0, -9.81)
    active = {}
    bodies = []
    for a in scene.actors:
        # Scripted joints and traffic have imposed poses, spatially separate from
        # the free bodies. Check the combined assembly at every output timestamp.
        if a.motion == "kinematic" or (
            scene.archetype == ARCHETYPES[1] and a.motion == "fixed" and a.name != "table"
        ):
            continue
        bpy.ops.mesh.primitive_cube_add(size=1)
        ob = bpy.context.object
        ob.data.transform(Matrix.Diagonal((*a.size_m, 1)))
        ob.matrix_world = Matrix(a.world_from_local[0])
        bpy.ops.rigidbody.object_add()
        rb = ob.rigid_body
        rb.type = "ACTIVE" if a.motion == "active" else "PASSIVE"
        rb.mass, rb.friction, rb.restitution = a.mass_kg, a.friction, a.restitution
        rb.collision_shape = a.hull
        rb.use_margin, rb.collision_margin = True, 0.0
        rb.linear_damping, rb.angular_damping = a.linear_damping, a.angular_damping
        rb.use_deactivation = False
        poses = np.repeat(a.world_from_local[:1], ticks, axis=0)
        bodies.append(replace(a, world_from_local=poses))
        if a.motion == "active":
            active[a.name] = (ob, poses)
        ob.select_set(False)
    sim = world.rigidbody_world
    sim.substeps_per_frame, sim.solver_iterations = 1, 50
    sim.point_cache.frame_end = ticks
    for tick in range(ticks):
        world.frame_set(1 + tick)
        for ob, poses in active.values():
            poses[tick] = np.array(ob.matrix_world)
    edges = _timeline(bodies, _TICK_HZ)
    names = {a.name for a in bodies}
    # Keep the source of contact edges, including events between rendered frames.
    np.savez_compressed(
        root / "bullet.npz", tick_hz=_TICK_HZ, **{k: v[1] for k, v in active.items()}
    )
    for a in bodies:
        if a.name not in active:
            continue
        p = a.world_from_local
        _check_matrices(p, ticks)
        # A fast rotation can move a corner through support even with a stationary centre.
        corners = (_CORNERS * a.size_m) @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]
        corner_step = np.linalg.norm(np.diff(corners, axis=0), axis=-1)
        speed = np.linalg.norm(np.diff(p[:, :3, 3], axis=0), axis=1) * _TICK_HZ
        if (
            corner_step.max() > 0.25 * min(a.size_m)
            or speed.max() > 30
            or p[:, 2, 3].min() < (0.79 if scene.domain == "embodied" else 0.0)
        ):
            raise ValueError(f"Runaway or tunneling body {a.name}")
        if scene.archetype == ARCHETYPES[2]:
            drift = np.linalg.norm(p[-_TICK_HZ // 5 :, :3, 3] - p[-1, :3, 3], axis=1).max()
            if drift > 0.004 or not any(_gap(a, b)[-1] <= _CONTACT_M for b in bodies if b is not a):
                raise ValueError(f"{a.name} did not settle: {drift:.6f} m")
        if scene.archetype == ARCHETYPES[1] and np.max(abs(p - p[0])) > 0.002:
            raise ValueError("Unstable tabletop prop")
    if scene.archetype == ARCHETYPES[0] and active["block_4"][1][-1, 2, 3] > 1.15:
        raise ValueError("Impact did not collapse the stack")
    actors = tuple(
        replace(a, world_from_local=active[a.name][1][::stride]) if a.name in active else a
        for a in scene.actors
    )
    if "parked" in active:
        parent = active["parked"][1][::stride]
        actors = tuple(
            replace(a, world_from_local=parent @ np.linalg.inv(parent[0]) @ a.world_from_local)
            if a.name == "door"
            else a
            for a in actors
        )
    c = scene.cameras[0]
    # Resolve every rig against the final actors in the same numerical runtime.
    cameras = _rig(actors, scene.rig, c.width, c.height, np.linspace(0, 1, scene.frames))
    result = replace(scene, actors=actors, cameras=cameras, simulated=True)
    scripted = [e for e in verify_scene(result) if e.actor_a not in names or e.actor_b not in names]
    return replace(result, contacts=tuple(sorted([*scripted, *edges], key=lambda e: e.timestamp_s)))


def _run(scene, root, blender, guard, gpu, samples, hdri_path):
    from meshforge.streaming import NodeHealthGuard

    verify_scene(scene)
    if guard is None:
        paths = [p for p in ("/tmp", "/workspace") if Path(p).is_dir()]
        guard = NodeHealthGuard(
            disk_paths=paths or [root],
            max_load1=32,
            max_ram_pct=35,
            min_free_disk_gb=150,
            max_gpu_temp_c=80,
            max_gpu_vram_pct=100 * 48 / 72,
        )
    if gpu is not None and (type(gpu) != int or gpu < 0):
        raise ValueError("Specify one GPU index or None for CPU")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
    )
    with tempfile.TemporaryDirectory() as work:
        job = Path(work) / "job.json"
        _dump(
            job,
            {
                "scene": scene.to_dict(),
                "root": str(root.resolve()),
                "samples": samples,
                "backend": "CPU" if gpu is None else "OPTIX",
                "hdri": str(Path(hdri_path).resolve(strict=True)) if hdri_path else None,
            },
        )
        args = [
            str(blender),
            "--background",
            "--factory-startup",
            "--threads",
            "8",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            str(job),
        ]
        guard.check()
        with (
            tempfile.TemporaryFile() as log,
            subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT) as proc,
        ):
            try:
                while proc.poll() is None:
                    guard.poll()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        continue
                guard.check()
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                log.seek(max(0, log.tell() - 3000))
                raise RuntimeError(log.read().decode(errors="replace"))


def simulate_scene(scene: Scene4DSpec, *, blender="blender", guard=None) -> Scene4DSpec:
    """Run the physics gate without loading a GPU or rendering."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        _run(scene, root, blender, guard, None, 0, None)
        return Scene4DSpec.from_dict(json.loads((root / "scene.json").read_text()))


def export_scene(
    scene: Scene4DSpec,
    output_dir: str | Path,
    *,
    blender="blender",
    hdri_path=None,
    gpu: int | None = 0,
    samples: int = 8,
    guard=None,
) -> dict:
    """Atomically publish one verified clip and return its metrics.

    Select one OptiX GPU or use gpu=None for CPU Cycles. Supply a NodeHealthGuard
    to instrument the run. A failure leaves the requested destination absent.
    A resolved scene can be replayed with a different lighting trajectory.
    """
    if type(samples) != int or samples < 1:
        raise ValueError("Expected a positive sample count")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as work:
        root = Path(work) / "clip"
        root.mkdir()
        _run(scene, root, blender, guard, gpu, samples, hdri_path)
        result = json.loads((root / "metrics.json").read_text())
        root.rename(output_dir)
        return result


def _main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    root = Path(job["root"])
    scene = _simulate(Scene4DSpec.from_dict(job["scene"]), root)
    manifest = scene.to_dict()
    manifest["render"] = {
        "backend": job["backend"],
        "samples": job["samples"],
        "environment": Path(job["hdri"]).name if job["hdri"] else "studio",
    }
    _dump(root / "scene.json", manifest)
    _dump(root / "contact_events.json", manifest["contacts"])
    if job["samples"]:
        _render(scene, root, job)


def _apply(m, points):
    return points @ m[:3, :3].T + m[:3, 3]


def _camera_points(camera, t, world):
    m = camera.world_from_camera[t]
    return (world - m[:3, 3]) @ m[:3, :3]


def _project(camera, xyz):
    uvz = xyz @ camera.K.T
    z = uvz[:, 2:]
    return np.divide(uvz[:, :2], z, out=np.zeros_like(uvz[:, :2]), where=np.abs(z) > 1e-10)


def _rigid_flow(scene, t, world, ids):
    """Independent forward and inverse transform evaluation including float32 storage."""
    moved = world.copy()
    back = world.copy()
    for a in scene.actors:
        if a.motion == "fixed":
            continue
        mask = ids == a.instance_id
        m, n = a.world_from_local[t : t + 2]
        moved[mask] = _apply(n @ np.linalg.inv(m), world[mask])
        stored = (moved[mask] - world[mask]).astype(np.float32)
        back[mask] = _apply(m @ np.linalg.inv(n), world[mask] + stored)
    return moved, np.linalg.norm(world - back, axis=1).max(initial=0)


def dense_flow(scene, camera, t, z, ids):
    """Unproject a Z/index pass. Camera flow includes camera motion, in metres."""
    if (
        z.shape != (camera.height, camera.width)
        or z.shape != ids.shape
        or not np.isfinite(z).all()
        or np.any(z < 0)
        or not 0 <= t < scene.frames - 1
        or ids.dtype.kind not in "ui"
        or ids.min() < 0
        or ids.max() > len(scene.actors)
    ):
        raise ValueError("Invalid aligned Z and ID images or missing next frame")
    valid = z > 0
    y, x = np.nonzero(valid)
    rays = np.column_stack((x + 0.5, y + 0.5, np.ones(len(y)))) @ np.linalg.inv(camera.K).T
    xyz = rays * z[valid, None]
    world = _apply(camera.world_from_camera[t], xyz)
    moved, error = _rigid_flow(scene, t, world, ids[valid])
    world_m = np.zeros((*z.shape, 3), np.float32)
    camera_m = np.zeros_like(world_m)
    world_m[valid] = moved - world
    camera_m[valid] = _camera_points(camera, t + 1, moved) - xyz
    return {"world_m": world_m, "camera_m": camera_m, "valid": valid}, error


def occupancy_4d(scene):
    """World-aligned, voxel-centre collision occupancy, [time,z,y,x], 0 for free."""
    if scene.domain == "driving":
        origin, step, shape = (-4, -6, -0.2), 0.10, (30, 120, 320)
    else:
        origin, step, shape = (-1.8, -1.2, 0.6), 0.015, (120, 160, 240)
    grid = np.zeros((scene.frames, *shape), np.uint16)
    origin = np.asarray(origin)
    for a in scene.actors:
        r = np.asarray(a.size_m) / 2
        for t, m in enumerate(a.world_from_local):
            extent = np.abs(m[:3, :3]) @ r
            first = np.maximum(0, np.floor((m[:3, 3] - extent - origin) / step).astype(int))
            last = np.minimum(shape[::-1], np.ceil((m[:3, 3] + extent - origin) / step).astype(int))
            if np.any(first >= last):
                continue
            section = tuple(slice(l, h) for l, h in zip(first[::-1], last[::-1]))
            z, y, x = np.ogrid[section]
            d = [(idx + 0.5) * step + o - p for idx, o, p in zip((x, y, z), origin, m[:3, 3])]
            local = [sum(v * k for v, k in zip(d, axis)) for axis in m[:3, :3].T]
            if a.hull == "SPHERE":
                inside = sum(v**2 for v in local) <= r[0] ** 2
            elif a.hull == "CYLINDER":
                inside = (local[0] ** 2 + local[1] ** 2 <= r[0] ** 2) & (abs(local[2]) <= r[2])
            else:
                inside = np.logical_and.reduce([abs(v) <= k for v, k in zip(local, r)])
            if a.motion == "fixed":
                grid[(slice(None), *section)][:, inside] = a.instance_id
                break
            grid[(t, *section)][inside] = a.instance_id
    return {
        "instance_id": grid,
        "origin_m": origin,
        "voxel_size_m": step,
        "time_s": np.arange(scene.frames) / scene.fps,
    }


def _geometry(ob):
    mesh = ob.data
    mesh.calc_loop_triangles()
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", vertices)
    faces = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", faces)
    return vertices.reshape(-1, 3).astype(float), faces.reshape(-1, 3)


def _sample_surface(vertices, faces, rng, n):
    triangles = vertices[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    index = rng.choice(len(faces), n, p=areas / areas.sum())
    weights = rng.dirichlet(np.ones(3), n)
    return np.einsum("ni,nij->nj", weights, triangles[index])


def _tracks(scene, objects, decor, root):
    """Sample rendered triangles and test occlusion by first-hit rays on each posed mesh."""
    from mathutils.bvhtree import BVHTree

    rng = np.random.default_rng(scene.seed)
    meshes = [_geometry(ob) for ob in objects]
    samples = [_sample_surface(*mesh, rng, 192) for mesh in meshes]
    ids = np.repeat([a.instance_id for a in scene.actors], 192).astype(np.uint32)
    local = np.concatenate(samples)
    world = np.array(
        [
            np.concatenate(
                [_apply(a.world_from_local[t], p) for a, p in zip(scene.actors, samples)]
            )
            for t in range(scene.frames)
        ]
    )
    camera = np.empty((scene.frames, 3, len(ids), 3))
    uv = np.empty((*camera.shape[:-1], 2))
    visible = np.zeros(uv.shape[:-1], bool)
    for t, points in enumerate(world):
        vertices, faces = [decor[0]], [decor[1]]
        offset = len(decor[0])
        for a, (v, f) in zip(scene.actors, meshes):
            vertices.append(_apply(a.world_from_local[t], v))
            faces.append(f + offset)
            offset += len(v)
        bvh = BVHTree.FromPolygons(
            np.concatenate(vertices).tolist(), np.concatenate(faces).tolist(), all_triangles=True
        )
        for i, c in enumerate(scene.cameras):
            xyz = camera[t, i] = _camera_points(c, t, points)
            pixels = uv[t, i] = _project(c, xyz)
            eye = c.world_from_camera[t, :3, 3]
            inside = (xyz[:, 2] > 0.01) & ((pixels >= 0) & (pixels < [c.width, c.height])).all(1)
            for k in np.flatnonzero(inside):
                d = points[k] - eye
                distance = np.linalg.norm(d)
                hit = bvh.ray_cast(eye, d / distance)[3]
                visible[t, i, k] = hit is not None and abs(hit - distance) < 5e-5
    if not visible.any():
        raise ValueError("No visible surface tracks")
    flow = np.diff(world, axis=0)
    error = 0.0
    for t, delta in enumerate(flow):
        target, back = _rigid_flow(scene, t, world[t], ids)
        error = max(error, back, np.linalg.norm(world[t] + delta - target, axis=1).max())
    np.savez_compressed(
        root / "point_tracks_3d.npz",
        instance_id=ids,
        local_m=local,
        world_m=world,
        camera_m=camera,
        uv_px=uv,
        visible=visible,
    )
    np.savez_compressed(
        root / "scene_flow_3d.npz",
        instance_id=ids,
        world_m=flow,
        camera_m=np.diff(camera, axis=0),
        optical_px=np.diff(uv, axis=0),
        visible_both=visible[1:] & visible[:-1],
    )
    return error, len(ids), int(visible.sum())


class _Mesh:
    """A single labelled Blender mesh per rigid actor, including trim and markings."""

    def __init__(self, materials):
        self.materials = materials
        self.vertices, self.faces, self.colors = [], [], []

    def part(self, v, f, color):
        start = len(self.vertices)
        self.vertices.extend(v)
        self.faces.extend(tuple(start + i for i in face) for face in f)
        self.colors.extend([color] * len(f))

    def box(self, p, size, color):
        self.part(
            _CORNERS * size + p,
            [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)],
            color,
        )

    def lathe(self, p, profile, colors, *, scale=(1, 1, 1), n=32):
        angle = np.arange(n) * 2 * math.pi / n
        for (r, z), (s, w), color in zip(profile, profile[1:], colors):
            rings = [
                np.column_stack((a * np.cos(angle), a * np.sin(angle), np.full(n, b)))
                for a, b in ((r, z), (s, w))
            ]
            self.part(
                np.concatenate(rings) * scale + p,
                [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
                color,
            )

    def oval(self, p, size, color, stripe=False):
        a = np.linspace(-math.pi / 2, math.pi / 2, 21)
        colors = [_CREAM if stripe and i in (11, 12) else color for i in range(20)]
        self.lathe(p, list(zip(np.cos(a), np.sin(a))), colors, scale=np.asarray(size) / 2)

    def build(self, name, index, bevel=0.0):
        import bmesh
        import bpy

        data = bpy.data.meshes.new(name)
        data.from_pydata(self.vertices, [], self.faces)
        slots = {}
        for color in dict.fromkeys(self.colors):
            if color not in self.materials:
                mat = bpy.data.materials.new("finish")
                mat.use_nodes = True
                inputs = mat.node_tree.nodes["Principled BSDF"].inputs
                inputs["Base Color"].default_value = (*color, 1.0)
                inputs["Roughness"].default_value = 0.34 if color != _DARK else 0.68
                self.materials[color] = mat
            slots[color] = len(data.materials)
            data.materials.append(self.materials[color])
        data.polygons.foreach_set(
            "material_index", np.array([slots[c] for c in self.colors], np.int32)
        )
        data.update()
        if bevel:
            mesh = bmesh.new()
            mesh.from_mesh(data)
            bmesh.ops.bevel(mesh, geom=list(mesh.edges), offset=bevel, segments=3, affect="EDGES")
            mesh.to_mesh(data)
            mesh.free()
        ob = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(ob)
        ob.pass_index = index
        return ob


def _actor_mesh(a, materials):
    import vehicles

    mesh = _Mesh(materials)
    c, s = a.color, a.size_m
    center = (0, 0, 0)
    bevel = 0.0
    if a.model == "car":
        for part in vehicles.build_vehicle(s).parts:
            mesh.part(part.vertices - [0, 0, s[2] / 2], part.faces, c)
            mesh.colors[-len(part.faces) :] = [
                c if k == "paint" else vehicles.FINISHES[k].color for k in part.materials
            ]
    elif a.model == "sphere":
        mesh.oval(center, s, c, True)
    elif a.model == "person":
        mesh.oval((0, 0, 0.71), (0.265, 0.255, 0.33), (0.52, 0.27, 0.15))
        mesh.oval((0, 0, 0.805), (0.28, 0.27, 0.14), _DARK)
        mesh.oval((0, 0, 0.265), (0.4, 0.32, 0.71), c)
        for sign in (-1, 1):
            mesh.oval((0.20 * sign, 0.075 * sign, 0.24), (0.12, 0.135, 0.6), c)
            mesh.oval((0.20 * sign, 0.075 * sign, -0.056), (0.096, 0.105, 0.14), (0.52, 0.27, 0.15))
            mesh.oval((0.09 * sign, 0, -0.09), (0.18, 0.29, 0.38), _DARK)
            mesh.oval((0.09 * sign, 0.11 * sign, -0.46), (0.15, 0.18, 0.78), _BLUE)
            mesh.oval((0.09 * sign, 0.11 * sign + 0.06, -0.81), (0.16, 0.27, 0.13), _DARK)
    elif a.model == "tire":
        profile = [
            (0.225, -0.115),
            (0.355, -0.13),
            (0.39, -0.086),
            (0.39, -0.03),
            (0.38, -0.02),
            (0.39, -0.01),
            (0.39, 0.086),
            (0.355, 0.13),
            (0.225, 0.115),
            (0.225, -0.115),
        ]
        mesh.lathe(center, profile, [_DARK] * 9, n=64)
        for z in (-0.126, 0.126):
            mesh.box((0.30, 0, z), (0.07, 0.04, 0.005), _GOLD)
    elif a.model == "cone":
        mesh.box((0, 0, -0.345), (0.4, 0.4, 0.06), _DARK)
        mesh.lathe(
            center,
            [
                (0.18, -0.315),
                (0.13, -0.09),
                (0.098, 0.057),
                (0.07, 0.18),
                (0.049, 0.28),
                (0.028, 0.375),
                (0.0001, 0.375),
            ],
            [c, _CREAM, c, _CREAM, c, c],
        )
    elif a.model == "barrier":
        mesh.box(center, s, c)
        for x in (-0.81, -0.27, 0.27, 0.81):
            mesh.box((x, 0, 0.05), (0.27, 0.465, 0.73), _DARK)
    elif a.model == "door":
        mesh.box((0, 0, -0.24), (1.26, 0.14, 0.64), c)
        mesh.box((0, 0, 0.31), (1.26, 0.08, 0.5), _DARK)
        mesh.box((0, 0, 0.31), (1.17, 0.085, 0.42), (0.06, 0.14, 0.2))
        mesh.box((-0.43, 0.065, -0.05), (0.17, 0.03, 0.035), _CREAM)
    else:
        mesh.box(center, s, c)
        if a.model in ("box", "table"):
            bevel = min(0.009, 0.1 * min(s))
    return mesh.build(a.name, a.instance_id, bevel)


def _environment(scene, materials):
    mesh = _Mesh(materials)
    if scene.domain == "embodied":
        mesh.box((0, 0, -0.06), (30, 30, 0.12), (0.21, 0.24, 0.28))
        for x, y in product((-1.5, 1.5), (-0.94, 0.94)):
            mesh.box((x, y, 0.33), (0.10, 0.10, 0.66), _DARK)
    else:
        rng = np.random.default_rng(scene.seed)
        crosswalk = scene.archetype == ARCHETYPES[3]
        for side in (-1, 1):
            for x in range(-20, 41, 4):
                if not crosswalk or not 15 < x < 22:
                    mesh.box((x, side * 1.78, 0.001), (2, 0.115, 0.002), _CREAM)
            mesh.box((9, side * 5.32, 0.001), (64, 0.12, 0.002), _GOLD)
            for x in range(-17, 41, 6):
                if crosswalk and x == 19:
                    continue
                mesh.box((x, side * 7, 0.07), (5.98, 2.25, 0.14), (0.41, 0.41, 0.41))
                h = rng.uniform(4, 12)
                facade = tuple(rng.uniform(0.25, 0.65, 3))
                mesh.box((x, side * 11, h / 2), (5.85, 5, h), facade)
                for k in np.arange(1.4, h - 0.6, 2.4):
                    for dx in (-1.75, 0, 1.75):
                        mesh.box((x + dx, side * 8.49, k), (1.17, 0.04, 1.37), (0.06, 0.12, 0.17))
                mesh.box((x + 2.6, side * 6.25, 1.95), (0.12, 0.12, 3.9), _DARK)
                mesh.box((x + 2.6, side * 5.9, 3.9), (0.32, 1.05, 0.14), _CREAM)
        if crosswalk:
            mesh.box((19, 0, -0.13), (6, 50, 0.24), (0.10, 0.11, 0.13))
            for y in np.arange(-5.2, 5.5, 0.86):
                mesh.box((17.65, y, 0.004), (2.25, 0.48, 0.003), _CREAM)
        mesh.box((0, 0, -0.31), (180, 180, 0.1), (0.22, 0.26, 0.21))
    return mesh.build("surroundings", 0)


def _lighting(world, lib, job):
    import bpy

    lib._lighting(world, np.array([0, 0, 1]), 2, {"hdri_path": job["hdri"], "hdri_strength": 0.68})
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.angle = math.radians(4)
    ob = lib._object(sun, (0, 0, 0), np.array([1, 0, 0]))
    # Single-scattering screen-space haze: mix by exp(-extinction * optical Z).
    tree = getattr(world, "compositing_node_group", None) or world.node_tree
    source = next(n for n in tree.nodes if n.type == "R_LAYERS")
    output = next(n for n in tree.nodes if n.type in ("COMPOSITE", "GROUP_OUTPUT"))
    extinction = tree.nodes.new("CompositorNodeMath")
    extinction.operation = "MULTIPLY"
    tree.links.new(source.outputs["Depth"], extinction.inputs[0])
    transmission = tree.nodes.new("CompositorNodeMath")
    transmission.operation = "EXPONENT"
    tree.links.new(extinction.outputs[0], transmission.inputs[0])
    mix = tree.nodes.new("CompositorNodeMixRGB")
    mix.inputs[1].default_value = (0.55, 0.66, 0.8, 1)
    tree.links.new(transmission.outputs[0], mix.inputs[0])
    tree.links.new(source.outputs["Image"], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs["Image"])

    def set_weather(light):
        elevation = math.radians(light.sun_elevation_deg)
        ob.rotation_euler = (math.pi / 2 - elevation, 0, -0.78)
        sun.energy = 1.5 + 2.8 * max(0, math.sin(elevation))
        sun.color = (1, 0.46 + 0.51 * math.sin(elevation), 0.2 + 0.76 * math.sin(elevation))
        world.view_settings.exposure = light.exposure_ev
        extinction.inputs[1].default_value = -light.haze_per_m

    return set_weather


def _projection_errors(scene, objects, world, c, t):
    import bpy

    view = world.camera
    vp = view.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=c.width, y=c.height)
    vp = np.array(vp @ view.matrix_world.inverted())
    errors = []
    for a, ob in zip(scene.actors, objects):
        corners = _CORNERS * a.size_m
        ref = _camera_points(c, t, _apply(a.world_from_local[t], corners))
        uv = _project(c, ref)
        valid = (ref[:, 2] > 0.01) & ((uv >= 0) & (uv < [c.width, c.height])).all(1)
        if valid.any():
            clip = np.column_stack((corners, np.ones(8))) @ (vp @ np.array(ob.matrix_world)).T
            xy = clip[valid, :2] / clip[valid, 3:]
            actual = (xy * [1, -1] + 1) * [c.width / 2, c.height / 2]
            errors.extend(np.linalg.norm(actual - uv[valid], axis=1))
    return errors


def _strip_png(path):
    """Remove Blender file stamps and EXIF without recompressing the RGB pass."""
    image = path.read_bytes()
    if image[:8] != b"\x89PNG\r\n\x1a\n" or image[24:26] != b"\x08\x02":
        raise ValueError("Expected an 8-bit RGB PNG")
    clean = bytearray(image[:8])
    start = 8
    while start < len(image):
        stop = start + 12 + int.from_bytes(image[start : start + 4], "big")
        if image[start + 4 : start + 8] in (b"IHDR", b"IDAT", b"IEND"):
            clean.extend(image[start:stop])
        start = stop
    if start != len(image) or clean[-8:-4] != b"IEND":
        raise ValueError("Incomplete RGB pass")
    path.write_bytes(clean)


def _render(scene, root, job):
    import bpy
    from mathutils import Matrix

    package = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(package / "ops"), str(package / "sequence")]
    import _blender_fused_worker as lib

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.context.scene
    lib._gpu(world, job["backend"])
    world.render.resolution_percentage = 100
    world.render.use_persistent_data = True
    world.render.image_settings.file_format = "PNG"
    world.render.image_settings.color_mode = "RGB"
    world.render.image_settings.color_depth = "8"
    world.render.image_settings.compression = 12
    world.cycles.max_bounces = 4
    world.cycles.samples = job["samples"]
    world.cycles.seed = scene.seed % 2147483647
    world.cycles.use_adaptive_sampling = False
    world.cycles.use_denoising = True
    world.view_settings.view_transform = "AgX"
    world.camera = lib._object(bpy.data.cameras.new("Pinhole"), (0, 0, 0), np.array([1, 0, 0]))
    lens = world.camera.data
    lens.sensor_fit, lens.sensor_width, lens.clip_start, lens.clip_end = (
        "HORIZONTAL",
        36,
        0.01,
        500.0,
    )
    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_object_index = True
    materials = {}
    objects = [_actor_mesh(a, materials) for a in scene.actors]
    decor = _environment(scene, materials)
    error, n, visible = _tracks(scene, objects, _geometry(decor), root)
    np.savez_compressed(root / "occupancy_4d.npz", **occupancy_4d(scene))
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        passes = Path(tmp)
        lib._compositor(world, passes, {"id": "IndexOB", "z": "Depth"})
        set_weather = _lighting(world, lib, job)
        for t, light in enumerate(scene.lighting):
            set_weather(light)
            for a, ob in zip(scene.actors, objects):
                ob.matrix_world = Matrix(a.world_from_local[t])
            for camera in scene.cameras:
                view = root / f"{t:06d}" / camera.name
                view.mkdir(parents=True)
                w, h = camera.width, camera.height
                world.render.resolution_x, world.render.resolution_y = w, h
                lens.lens = camera.K[0, 0] * 36 / w
                world.camera.matrix_world = Matrix(camera.world_from_camera[t] @ _CV)
                layer.update()
                errors.extend(_projection_errors(scene, objects, world, camera, t))
                world.render.filepath = str(view / "rgb.png")
                bpy.ops.render.render(write_still=True)
                _strip_png(view / "rgb.png")
                ids = lib._consume_pass(passes, "id")[:, :, 0]
                z = lib._consume_pass(passes, "z")[:, :, 0].copy()
                if not np.all((ids >= 0) & (ids <= len(objects)) & (ids == np.floor(ids))):
                    raise ValueError("Filtered or out-of-range object index")
                ids = ids.astype(np.uint32)
                z[z >= lens.clip_end] = 0
                if not (np.isfinite(z).all() and np.all(z >= 0) and np.any(z > 0)):
                    raise ValueError("Invalid depth")
                np.save(view / "instance_id.npy", ids)
                np.save(view / "z_depth_m.npy", z)
                if t + 1 < scene.frames:
                    flow, residual = dense_flow(scene, camera, t, z, ids)
                    error = max(error, residual)
                    np.savez_compressed(view / "scene_flow_3d.npz", **flow)
    if not errors or not np.isfinite(errors).all() or np.percentile(errors, 95) > 1:
        raise ValueError("Projection verification failed")
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError("Flow verification failed")
    np.save(root / "projection_error_px.npy", np.asarray(errors))
    _dump(
        root / "metrics.json",
        {
            "archetype": scene.archetype,
            "seed": scene.seed,
            "domain": scene.domain,
            "views": scene.frames * 3,
            "backend": job["backend"],
            "samples": job["samples"],
            "blender": bpy.app.version_string,
            "tracks": n,
            "visible_samples": visible,
            "contacts": len(scene.contacts),
            "projection_corners": len(errors),
            "projection_p95_px": np.percentile(errors, 95),
            "flow_max_error_m": error,
            "physics_pass": True,
        },
    )


if __name__ == "__main__":
    _main()
