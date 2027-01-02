"""Audit and reversible repair of object-local 3D Gaussian splats.

The metric contract is metres, +X forward, +Z up, with the road at Z = 0.
The caller must transform other frames (including their covariances) first.
Angles are radians and timestamps are seconds. Raw file activations and SH
coefficients are retained. The implementation runs entirely on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit

Vec3 = tuple[float, float, float]
_SH0 = 0.28209479177387814
_SPLAT = np.dtype([("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("q", "u1", 4)])
_PLY_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
    "int8": "i1",
    "uint8": "u1",
    "int16": "i2",
    "uint16": "u2",
    "int32": "i4",
    "uint32": "u4",
    "float32": "f4",
    "float64": "f8",
}


@dataclass(frozen=True)
class GaussianConventions:
    """Declare raw storage explicitly. No activation is inferred from ranges."""

    scale_activation: Literal["exp", "linear"]
    opacity_activation: Literal["sigmoid", "linear"]
    quat_order: Literal["wxyz", "xyzw"]
    sh_degree: int
    coord_frame: str

    def __post_init__(self):
        if self.scale_activation not in ("exp", "linear"):
            raise ValueError("scale_activation must be exp or linear")
        if self.opacity_activation not in ("sigmoid", "linear"):
            raise ValueError("opacity_activation must be sigmoid or linear")
        if self.quat_order not in ("wxyz", "xyzw"):
            raise ValueError("quat_order must be wxyz or xyzw")
        if type(self.sh_degree) is not int or not 0 <= self.sh_degree <= 8:
            raise ValueError("sh_degree must be an integer from 0 to 8")
        if not isinstance(self.coord_frame, str) or not self.coord_frame.strip():
            raise ValueError("declare coord_frame explicitly")

    def require_metric(self):
        if self.coord_frame not in {"x_forward_y_left_z_up", "object_z_up", "vehicle_z_up"}:
            raise ValueError("convert to a metric, +X forward, +Z up object frame first")

    def require_splat(self):
        if (self.scale_activation, self.opacity_activation, self.quat_order, self.sh_degree) != (
            "linear",
            "linear",
            "wxyz",
            0,
        ):
            raise ValueError(".splat requires linear scales and alpha, wxyz and SH degree 0")


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array of shape {shape}")
    return a.astype(np.float64, copy=False)


@dataclass(frozen=True, eq=False)
class GaussianAsset:
    """Shape-checked raw arrays. Call validate() for strict numerical checks.

    SH layout is (N, coefficients, RGB), DC first. Omitted degree-zero colour
    means neutral grey. Extra scalar vertex fields such as normals survive pruning.
    A caller can pass damaged rows to the audit without first losing evidence.
    Raw rotations need finite norm >= 1e-8. Geometry normalizes them on use.
    """

    xyz: np.ndarray
    scales: np.ndarray
    opacity: np.ndarray
    quaternions: np.ndarray
    conventions: GaussianConventions
    sh: np.ndarray | None = None
    extras: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.conventions, GaussianConventions):
            raise TypeError("GaussianConventions required")
        xyz = np.asarray(self.xyz)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz must have shape (N, 3)")
        n = len(xyz)
        opacity = np.asarray(self.opacity)
        if opacity.shape == (n, 1):
            opacity = opacity[:, 0]
        degree = self.conventions.sh_degree
        sh = self.sh if self.sh is not None or degree else np.zeros((n, 1, 3))
        for name, value, shape in (
            ("xyz", xyz, (n, 3)),
            ("scales", self.scales, (n, 3)),
            ("opacity", opacity, (n,)),
            ("quaternions", self.quaternions, (n, 4)),
            ("sh", sh, (n, (degree + 1) ** 2, 3)),
        ):
            object.__setattr__(self, name, _array(value, shape, name))
        extras = {}
        for name, value in self.extras.items():
            if (
                not name.isascii()
                or not name.isidentifier()
                or name in ("x", "y", "z", "opacity")
                or name.startswith(("f_dc_", "f_rest_", "scale_", "rot_"))
            ):
                raise ValueError("invalid or reserved extra property name")
            extras[name] = _array(value, (n,), name)
        object.__setattr__(self, "extras", extras)

    @property
    def alpha(self) -> np.ndarray:
        return (
            expit(self.opacity)
            if self.conventions.opacity_activation == "sigmoid"
            else self.opacity
        )

    @property
    def scales_m(self) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore"):
            return (
                np.exp(self.scales) if self.conventions.scale_activation == "exp" else self.scales
            )

    def validate(self) -> None:
        invalid = _invalid(self)
        if not len(self.xyz):
            raise ValueError("empty asset")
        if bad := [key for key, mask in invalid.items() if mask.any()]:
            raise ValueError("invalid Gaussian rows: " + ", ".join(bad))

    def _rotation(self, idx) -> np.ndarray:
        q = self.quaternions[idx]
        if self.conventions.quat_order == "wxyz":
            q = q[:, [1, 2, 3, 0]]
        return Rotation.from_quat(q).as_matrix()

    def covariance(self, idx=slice(None)) -> np.ndarray:
        """Return metric 3x3 covariances, normalizing nonzero raw rotations."""
        r = self._rotation(idx) * self.scales_m[idx, None, :]
        return r @ r.transpose(0, 2, 1)


def _invalid(asset: GaussianAsset) -> dict[str, np.ndarray]:
    scales = asset.scales_m
    alpha = asset.alpha
    finite = np.isfinite(asset.opacity)
    for a in (asset.xyz, asset.scales, asset.quaternions, asset.sh, *asset.extras.values()):
        finite &= np.isfinite(a).all(axis=tuple(range(1, a.ndim)))
    with np.errstate(over="ignore", invalid="ignore"):
        norm = np.linalg.norm(asset.quaternions, axis=1)
    return {
        "nan_inf": ~finite,
        "quaternion": ~np.isfinite(norm) | (norm < 1e-8),
        "scale": (~np.isfinite(scales) | (scales <= 0)).any(1),
        "opacity": ~np.isfinite(alpha) | (alpha < 0) | (alpha > 1),
    }


def _ply_header(stream: BinaryIO) -> tuple[str, int, np.dtype]:
    """Bound header parsing and accept only scalar, vertex-only 3DGS PLYs."""
    if stream.readline(16).strip() != b"ply":
        raise ValueError("invalid PLY magic")
    fmt, count, fields = None, None, []
    while stream.tell() < 65536:
        row = stream.readline(4096).decode("ascii").split()
        if not row:
            break
        if row[0] in {"comment", "obj_info"}:
            continue
        if row == ["end_header"]:
            if fmt and count is not None and fields:
                order = ">" if fmt == "binary_big_endian" else "<"
                return fmt, count, np.dtype(fields).newbyteorder(order)
            break
        if len(row) == 3 and row[0] == "format" and fmt is None and row[2] == "1.0":
            fmt = row[1]
            if fmt not in {"ascii", "binary_big_endian", "binary_little_endian"}:
                break
        elif len(row) == 3 and row[:2] == ["element", "vertex"] and count is None:
            count = int(row[2])
        elif len(row) == 3 and row[0] == "property" and count is not None and row[1] in _PLY_TYPES:
            fields.append((row[2], _PLY_TYPES[row[1]]))
        else:
            break
    raise ValueError("malformed or unsupported PLY header")


def _names(prefix, n):
    return [f"{prefix}_{i}" for i in range(n)]


def _read_ply(stream, c, size, limit):
    fmt, n, dtype = _ply_header(stream)
    k = (c.sh_degree + 1) ** 2 - 1
    fields = set(dtype.names)
    groups = {"scale": 3, "rot": 4, "f_dc": 3, "f_rest": 3 * k}
    if not {"x", "y", "z", "opacity"} <= fields:
        raise ValueError("missing position or opacity")
    for prefix, count in groups.items():
        if {s for s in fields if s.startswith(prefix + "_")} != set(_names(prefix, count)):
            raise ValueError(f"{prefix} properties incompatible with declared schema")
    if not 0 < n <= limit or n * dtype.itemsize > (2 << 30):
        raise ValueError("invalid or excessive vertex count")
    if fmt == "ascii":
        data = np.loadtxt(stream, dtype=dtype, comments=None, ndmin=1, max_rows=n + 1)
        if len(data) != n:
            raise ValueError("PLY row count mismatch")
    else:
        if size - stream.tell() != n * dtype.itemsize:
            raise ValueError("PLY payload size mismatch")
        data = np.fromfile(stream, dtype=dtype, count=n)
        if len(data) != n:
            raise ValueError("short PLY read")

    def cols(names):
        fields.difference_update(names)
        return np.column_stack([data[name] for name in names])

    fields.remove("opacity")
    sh = np.empty((n, k + 1, 3))
    sh[:, 0] = cols(_names("f_dc", 3))
    if k:
        sh[:, 1:] = cols(_names("f_rest", 3 * k)).reshape(n, 3, k).transpose(0, 2, 1)
    return GaussianAsset(
        cols("xyz"),
        cols(_names("scale", 3)),
        data["opacity"],
        cols(_names("rot", 4)),
        c,
        sh,
        {s: data[s] for s in sorted(fields)},
    )


def read_gaussian_asset(
    path: str | Path,
    conventions: GaussianConventions,
    *,
    strict: bool = True,
    max_gaussians: int = 5_000_000,
) -> GaussianAsset:
    """Read PLY or 32-byte .splat. strict=False admits numerical damage for L0."""
    path = Path(path)
    if not isinstance(conventions, GaussianConventions):
        raise TypeError("GaussianConventions required")
    size = path.stat().st_size
    if path.suffix.lower() == ".ply":
        with path.open("rb") as stream:
            asset = _read_ply(stream, conventions, size, max_gaussians)
    elif path.suffix.lower() == ".splat":
        conventions.require_splat()
        if not 0 < size <= max_gaussians * 32 or size % 32:
            raise ValueError("invalid .splat payload size")
        data = np.fromfile(path, dtype=_SPLAT, count=size // 32)
        if len(data) != size // 32:
            raise ValueError("short .splat read")
        color = (data["rgba"][:, None, :3] / 255.0 - 0.5) / _SH0
        asset = GaussianAsset(
            data["xyz"],
            data["scale"],
            data["rgba"][:, 3] / 255.0,
            (data["q"].astype(float) - 128) / 128,
            conventions,
            color,
        )
    else:
        raise ValueError("expected .ply or .splat")
    if strict:
        asset.validate()
    return asset


def write_gaussian_asset(path: str | Path, asset: GaussianAsset, *, binary: bool = True) -> None:
    """Write raw PLY parameters, or quantized RGBA and unit rotation in .splat."""
    path = Path(path)
    asset.validate()
    if path.suffix.lower() == ".splat":
        asset.conventions.require_splat()
        if asset.extras or not binary:
            raise ValueError(".splat is binary and cannot represent extra fields")
        data = np.empty(len(asset.xyz), _SPLAT)
        data["xyz"], data["scale"] = asset.xyz, asset.scales
        rgba = np.column_stack((0.5 + _SH0 * asset.sh[:, 0], asset.opacity))
        data["rgba"] = np.rint(rgba.clip(0, 1) * 255)
        unit = asset.quaternions / np.linalg.norm(asset.quaternions, axis=1, keepdims=True)
        data["q"] = np.rint(128 + 128 * unit).clip(0, 255)
        if (
            not np.isfinite(data["xyz"]).all()
            or not (np.isfinite(data["scale"]) & (data["scale"] > 0)).all()
        ):
            raise ValueError("invalid float32 .splat coordinates or scale")
        data.tofile(path)
        return
    if path.suffix.lower() != ".ply":
        raise ValueError("expected .ply or .splat")
    fields = dict(zip("xyz", asset.xyz.T))
    fields.update(asset.extras)
    fields.update(zip(_names("f_dc", 3), asset.sh[:, 0].T))
    rest = asset.sh[:, 1:].transpose(0, 2, 1).reshape(len(asset.xyz), -1)
    fields.update(zip(_names("f_rest", rest.shape[1]), rest.T))
    fields["opacity"] = asset.opacity
    fields.update(zip(_names("scale", 3), asset.scales.T))
    fields.update(zip(_names("rot", 4), asset.quaternions.T))
    fmt = "binary_little_endian" if binary else "ascii"
    header = ["ply", f"format {fmt} 1.0", f"element vertex {len(asset.xyz)}"]
    header.extend(f"property float {name}" for name in fields)
    with np.errstate(over="ignore"):
        points = np.column_stack(list(fields.values())).astype("<f4")
    raw_scales = points[:, -7:-4].astype(float)
    if asset.conventions.scale_activation == "exp":
        with np.errstate(over="ignore", under="ignore"):
            raw_scales = np.exp(raw_scales)
    if (
        not np.isfinite(points).all()
        or not (np.isfinite(raw_scales) & (raw_scales > 0)).all()
        or (np.linalg.norm(points[:, -4:].astype(float), axis=1) < 1e-8).any()
    ):
        raise ValueError("parameters outside valid float32 PLY range")
    with path.open("wb") as stream:
        stream.write(("\n".join([*header, "end_header", ""])).encode("ascii"))
        if binary:
            points.tofile(stream)
        else:
            np.savetxt(stream, points, fmt="%.9g")


@dataclass(frozen=True)
class GaussianThresholds:
    """Physical scale bounds in metres, aspect is the largest/smallest sigma."""

    tau_alpha: float = 0.02
    tau_s: float = 0.5
    tau_a: float = 60.0
    voxel_m: float | None = None

    def __post_init__(self):
        if not 0 <= self.tau_alpha <= 1 or not 1 <= self.tau_a < np.inf:
            raise ValueError("invalid opacity or aspect threshold")
        if not 0 < self.tau_s < np.inf or (
            self.voxel_m is not None and not 0 < self.voxel_m < np.inf
        ):
            raise ValueError("invalid metric threshold")


_DEFAULT = GaussianThresholds()


@dataclass(frozen=True)
class GaussianAudit:
    gaussian_count: int
    nan_inf_ratio: float
    invalid_quaternion_ratio: float
    invalid_scale_ratio: float
    invalid_opacity_ratio: float
    low_opacity_ratio: float
    giant_scale_ratio: float
    floater_ratio: float
    floater_count: int
    core_count: int
    component_count: int
    voxel_m: float
    lwh_m: Vec3 | None
    ground_residual_m: float | None
    heading_axis_error_deg: float | None
    velocity_error_deg: float | None
    flags: tuple[str, ...]


def _components(xyz, voxel_m):
    """26-connected occupied voxels. No dense grid, even for distant outliers."""
    n = len(xyz)
    if voxel_m is None:
        # A local spacing estimate keeps sparse limbs connected. Bound the radius
        # so disconnected clouds cannot force arbitrary joins at low densities.
        voxel_m = 0.1
        if 5 <= n < 20_000:
            sample = xyz[:: max(1, n // 1024)]
            spacing = cKDTree(xyz).query(sample, k=5)[0][:, -1]
            voxel_m = float(np.clip(np.median(spacing) * 1.2, 0.1, 0.75))
    if not n:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), voxel_m
    with np.errstate(over="ignore", invalid="ignore"):
        grid = np.floor((xyz - xyz.min(0)) / voxel_m + 1e-9)
    if not np.isfinite(grid).all() or grid.max() > 2**51:
        raise ValueError("coordinate range exceeds the metric grid precision")
    shape = grid.max(0).astype(np.int64) + 1
    if np.prod(shape, dtype=float) < 2**62:
        flat = np.ravel_multi_index(grid.astype(np.int64).T, shape)
        keys, inverse = np.unique(flat, return_inverse=True)
        cells = np.column_stack(np.unravel_index(keys, shape))
    else:
        cells, inverse = np.unique(grid, axis=0, return_inverse=True)
    edges = cKDTree(cells).query_pairs(1, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(cells),) * 2)
    labels = connected_components(graph, directed=False)[1][inverse.ravel()]
    return labels, np.bincount(labels), voxel_m


def _candidate(asset, limits, invalid):
    scales = asset.scales_m
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        largest = scales.max(1)
        giant = (largest > limits.tau_s) | (largest / scales.min(1) > limits.tau_a)
    giant &= ~invalid["scale"]
    usable = ~np.logical_or.reduce(list(invalid.values())) & ~giant
    return np.flatnonzero(usable & (asset.alpha >= limits.tau_alpha)), giant


def _axis_error(xyz):
    # PCA resolves an axis, never a front/back sign. Abstain for near-round hulls.
    if len(xyz) < 3:
        return None
    xy = xyz[:, :2] - xyz[:, :2].mean(0)
    values, vectors = np.linalg.eigh(xy.T @ xy)
    if values[1] <= 1.2 * values[0]:
        return None
    return float(np.degrees(np.arctan2(abs(vectors[1, 1]), abs(vectors[0, 1]))))


def _inspect(asset, limits, velocity_xy=None):
    asset.conventions.require_metric()
    invalid = _invalid(asset)
    candidates, giant = _candidate(asset, limits, invalid)
    labels, counts, voxel = _components(asset.xyz[candidates], limits.voxel_m)
    core = candidates[labels == counts.argmax()] if counts.size else candidates
    n = len(asset.xyz)
    denom = max(1, n)
    floaters = len(candidates) - len(core)
    low = ~invalid["opacity"] & (asset.alpha < 0.02)
    flags = [name for name, mask in invalid.items() if mask.any()]
    for name, present in (
        ("low_opacity", low.any()),
        ("giant_scale", giant.any()),
        ("floaters", floaters),
    ):
        if present:
            flags.append(name)
    lwh = ground = axis = velocity = None
    if len(core):
        xyz = asset.xyz[core]
        lo, hi = np.percentile(xyz, [1, 99], axis=0)
        lwh = tuple(map(float, hi - lo))
        ground = float(lo[2])
        axis = _axis_error(xyz)
        if min(lwh) <= 0:
            flags.append("degenerate_hull")
        if abs(ground) > 0.02:
            flags.append("grounding")
        if axis is not None and axis > 20:
            flags.append("heading_axis")
    else:
        flags.append("empty_core")
    if velocity_xy is not None:
        v = _array(velocity_xy, (2,), "velocity_xy")
        if not np.isfinite(v).all():
            raise ValueError("velocity must be finite")
        if np.linalg.norm(v) > 0.5:
            velocity = float(abs(np.degrees(np.arctan2(v[1], v[0]))))
            if velocity > 45:
                flags.append("velocity_alignment")

    def ratio(mask):
        return int(mask.sum()) / denom

    audit = GaussianAudit(
        n,
        ratio(invalid["nan_inf"]),
        ratio(invalid["quaternion"]),
        ratio(invalid["scale"]),
        ratio(invalid["opacity"]),
        ratio(low),
        ratio(giant),
        floaters / denom,
        floaters,
        len(core),
        len(counts),
        voxel,
        lwh,
        ground,
        axis,
        velocity,
        tuple(flags),
    )
    # Protect substantial secondary components from destructive pruning. Compare
    # custom pruning policies against the nominal clean support, not themselves.
    protected = candidates[counts[labels] >= 0.05 * counts.max()] if counts.size else candidates
    return audit, core, protected


def audit_gaussian_asset(
    asset: GaussianAsset,
    *,
    thresholds: GaussianThresholds = _DEFAULT,
    velocity_xy: Sequence[float] | None = None,
) -> GaussianAudit:
    """L0 metrics. Ratios use all input rows, dimensions are P99 minus P01
    of the dominant visible component's centres. Ground is signed P01 Z.
    Optional velocity is expressed in the object's local axes, in m/s.
    """
    return _inspect(asset, thresholds, velocity_xy)[0]


@dataclass(frozen=True)
class DynamicTrackAudit:
    frame_count: int
    invalid_frame_count: int
    nonmonotonic_count: int
    gap_count: int
    max_gap_s: float | None
    label_lwh_m: Vec3 | None
    dimension_error_ratio: Vec3 | None
    dimension_mismatch_count: int
    scale_jitter_count: int
    pose_jitter_count: int
    velocity_error_deg: float | None
    flags: tuple[str, ...]


def audit_dynamic_gs_track(
    asset: GaussianAsset | GaussianAudit,
    track_states: Iterable[Mapping[str, object]],
    *,
    asset_path: str | Path | None = None,
    max_gap_s: float = 0.5,
    dimension_tolerance: float = 0.15,
    scale_step: float = 0.1,
    max_speed_mps: float = 70.0,
    max_acceleration_mps2: float = 12.0,
    max_yaw_rate_rps: float = 2.5,
    check_velocity: bool = True,
) -> DynamicTrackAudit:
    """Audit one bound track in input order. Supports l/w/h or lwh_m per state.

    Heading rotates local +X into the world XY plane. Invalid frames, nonpositive
    time deltas and gaps break differentiation. Yaw wraps at pi. Velocity alignment
    can be disabled for reversing vehicles. No asset paths are echoed in results.
    """
    bounds = (
        max_gap_s,
        dimension_tolerance,
        scale_step,
        max_speed_mps,
        max_acceleration_mps2,
        max_yaw_rate_rps,
    )
    if any(not 0 < b < np.inf for b in bounds):
        raise ValueError("track thresholds must be finite and positive")
    audit = asset if isinstance(asset, GaussianAudit) else audit_gaussian_asset(asset)
    states = list(track_states)
    n = len(states)
    data = np.full((n, 8), np.nan)
    paths = [] if asset_path is None else [asset_path]
    for i, row in enumerate(states):
        if not isinstance(row, Mapping):
            continue
        for key in ("asset_path", "ply_path"):
            if key in row:
                paths.append(row[key])
        try:
            dims = row["lwh_m"] if "lwh_m" in row else (row["l"], row["w"], row["h"])
            data[i] = [row["timestamp"], row["x"], row["y"], row["z"], row["heading"], *dims]
        except (KeyError, TypeError, ValueError, OverflowError):
            data[i] = np.nan
    flags = []
    for path in paths:
        try:
            exists = Path(path).is_file()
        except (OSError, ValueError, TypeError):
            exists = False
        if not exists:
            flags.append("broken_path")
            break
    valid = np.isfinite(data).all(1) & (data[:, 5:] > 0).all(1)
    invalid = n - int(valid.sum())
    pairs = valid[1:] & valid[:-1]
    data[~valid] = 0
    dt = np.diff(data[:, 0])
    nonmonotonic = int((pairs & (dt <= 0)).sum())
    gaps = int((pairs & (dt > max_gap_s)).sum())
    usable = pairs & (dt > 0) & (dt <= max_gap_s)
    interval = np.where(usable, dt, 1)
    position = data[:, 1:4]
    velocity = np.diff(position, axis=0) / interval[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    yaw = np.diff(data[:, 4])
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    pose = usable & ((speed > max_speed_mps) | (np.abs(yaw) > max_yaw_rate_rps * interval))
    accel = np.linalg.norm(np.diff(velocity, axis=0), axis=1) * 2 / (interval[1:] + interval[:-1])
    pose[1:] |= usable[1:] & usable[:-1] & (accel > max_acceleration_mps2)
    dims = data[:, 5:]
    jump = (abs(np.diff(dims, axis=0)) > scale_step * dims[:-1]).any(1)
    jitter = int((usable & jump).sum())
    label = mismatch = angle = None
    count = 0
    if valid.any():
        median = np.median(dims[valid], axis=0)
        label = tuple(map(float, median))
        if audit.lwh_m is not None:
            mismatch = tuple(map(float, abs(audit.lwh_m - median) / median))
            count = int(
                (abs(audit.lwh_m - dims[valid]) > dimension_tolerance * dims[valid]).any(1).sum()
            )
    moving = usable & (np.linalg.norm(velocity[:, :2], axis=1) > 0.5)
    if check_velocity and moving.any():
        delta = np.arctan2(velocity[:, 1], velocity[:, 0]) - (data[:-1, 4] + 0.5 * yaw)
        angle = float(
            np.degrees(np.median(abs(np.arctan2(np.sin(delta[moving]), np.cos(delta[moving])))))
        )
    for name, present in (
        ("empty_track", not n),
        ("invalid_frame", invalid),
        ("empty_core", audit.lwh_m is None),
        ("timestamp_order", nonmonotonic),
        ("timestamp_gap", gaps),
        ("dimension_mismatch", count),
        ("scale_jitter", jitter),
        ("pose_jitter", pose.any()),
        ("velocity_alignment", angle is not None and angle > 45),
    ):
        if present:
            flags.append(name)
    return DynamicTrackAudit(
        n,
        invalid,
        nonmonotonic,
        gaps,
        float(dt[pairs].max()) if pairs.any() else None,
        label,
        mismatch,
        count,
        jitter,
        int(pose.sum()),
        angle,
        tuple(flags),
    )


def _alpha_image(xy, cov, alpha, resolution):
    """Project elliptical 3-sigma footprints with a 0.3 pixel low-pass filter.

    Log-transmittance is additive, so the alpha image needs no depth sort.
    Bucket and batch the splats to bound temporary memory independently of N.
    """
    log_t = np.zeros(resolution**2)
    xx = cov[:, 0, 0] + 0.09
    yy = cov[:, 1, 1] + 0.09
    off = cov[:, 0, 1]
    det = xx * yy - off**2
    radius = np.floor(3 * np.sqrt(np.maximum(xx, yy)) + 0.5).astype(int)
    for r in np.unique(radius):
        ids = np.flatnonzero(radius == r)
        offsets = np.arange(-r, r + 1)
        u, v = np.meshgrid(offsets, offsets)
        u, v = u.ravel(), v.ravel()
        batch = max(1, 262144 // len(u))
        for start in range(0, len(ids), batch):
            idx = ids[start : start + batch]
            center = np.rint(xy[idx]).astype(int)
            x = center[:, 0, None] + u
            y = center[:, 1, None] + v
            dx, dy = x - xy[idx, 0, None], y - xy[idx, 1, None]
            d2 = (
                yy[idx, None] * dx**2 + xx[idx, None] * dy**2 - 2 * off[idx, None] * dx * dy
            ) / det[idx, None]
            mask = (d2 <= 9) & (x >= 0) & (y >= 0) & (x < resolution) & (y < resolution)
            weight = (alpha[idx, None] * np.exp(-0.5 * d2))[mask]
            pixel = y[mask] * resolution + x[mask]
            log_t += np.bincount(
                pixel, np.log1p(-np.minimum(weight, 1 - 1e-12)), minlength=log_t.size
            )
    return -np.expm1(log_t).reshape(resolution, resolution)


def multiview_alpha_iou(
    reference: GaussianAsset,
    candidate: GaussianAsset,
    *,
    resolution: int = 96,
    translation_m: Sequence[float] = (0.0, 0.0, 0.0),
    reference_indices: np.ndarray | None = None,
) -> Vec3:
    """Soft alpha IoU in XY, XZ and YZ. Register only an authorized translation.

    Each pair has the same pixel pitch and frustum. Resizing, covariance changes
    and missing parts remain visible. Both inputs must contain valid splats.
    """
    _check_resolution(resolution)
    reference.conventions.require_metric()
    candidate.conventions.require_metric()
    offset = _array(translation_m, (3,), "translation_m")
    if not np.isfinite(offset).all():
        raise ValueError("translation must be finite")
    idx = slice(None) if reference_indices is None else reference_indices
    left, right = reference.xyz[idx] + offset, candidate.xyz
    if not len(left) or not len(right):
        return (0.0, 0.0, 0.0)
    a, b = reference.alpha[idx], candidate.alpha
    if any(not np.isfinite(x).all() for x in (left, right, a, b)) or any(
        (x < 0).any() or (x > 1).any() for x in (a, b)
    ):
        raise ValueError("invalid projection input")
    ca, cb = reference.covariance(idx), candidate.covariance()
    radius = 3 * max(reference.scales_m[idx].max(), candidate.scales_m.max())
    lo, hi = np.minimum(left.min(0), right.min(0)), np.maximum(left.max(0), right.max(0))
    center = (lo + hi) / 2
    scores = []
    for axes in ([0, 1], [0, 2], [1, 2]):
        pitch = ((hi - lo)[axes].max() + 2 * radius) / (resolution - 3)

        def render(xyz, cov, alpha, axes=axes, pitch=pitch):
            xy = (xyz[:, axes] - center[axes]) / pitch + (resolution - 1) / 2
            projected = cov[:, axes, :][:, :, axes] / pitch**2
            return _alpha_image(xy, projected, alpha, resolution)

        first, second = render(left, ca, a), render(right, cb, b)
        union = np.maximum(first, second).sum()
        scores.append(float(np.minimum(first, second).sum() / union) if union else 0.0)
    return tuple(scores)


def _check_resolution(resolution):
    if type(resolution) is not int or not 16 <= resolution <= 512:
        raise ValueError("resolution must be an integer in [16, 512]")


@dataclass(frozen=True, eq=False)
class GaussianRepair:
    """The delivered asset and transform, with diagnostics for the *proposal*.

    On rejection the delivered transform and index map are identities. Keep the
    source unchanged while using this record, as it also backs lossless undo.
    """

    original: GaussianAsset
    asset: GaussianAsset
    before: GaussianAudit
    after: GaussianAudit
    kept_indices: np.ndarray
    transform: np.ndarray
    volume_ratio: float
    alpha_iou: Vec3
    rollback_reasons: tuple[str, ...]

    @property
    def rolled_back(self) -> bool:
        return bool(self.rollback_reasons)

    @property
    def inverse_transform(self) -> np.ndarray:
        return np.linalg.inv(self.transform)

    def undo(self) -> GaussianAsset:
        """Return the original raw values, including removed rows in file order."""
        return self.original


def _resize(asset, keep, factors, translation):
    """Push forward each full covariance, even when its axes are not canonical."""
    xyz = asset.xyz[keep] * factors + translation
    rotations = asset.quaternions[keep]
    scales = asset.scales[keep]
    extras = {name: col[keep] for name, col in asset.extras.items()}
    if not np.all(factors == 1):
        if np.all(factors == factors[0]):
            sigma = asset.scales_m[keep] * factors[0]
        else:
            # SVD of D R diag(s) avoids squaring the condition number.
            basis = factors[None, :, None] * asset._rotation(keep) * asset.scales_m[keep, None, :]
            axes, sigma, _ = np.linalg.svd(basis)
            axes[:, :, -1] *= np.sign(np.linalg.det(axes))[:, None]
            rotations = Rotation.from_matrix(axes).as_quat()
            if asset.conventions.quat_order == "wxyz":
                rotations = rotations[:, [3, 0, 1, 2]]
            if {"nx", "ny", "nz"} <= extras.keys():
                normals = np.column_stack([extras[name] for name in ("nx", "ny", "nz")]) / factors
                norms = np.linalg.norm(normals, axis=1, keepdims=True)
                normals /= np.where(norms > 0, norms, 1)
                extras.update(zip(("nx", "ny", "nz"), normals.T))
        scales = np.log(sigma) if asset.conventions.scale_activation == "exp" else sigma
    return GaussianAsset(
        xyz, scales, asset.opacity[keep], rotations, asset.conventions, asset.sh[keep], extras
    )


def repair_gaussian_asset(
    asset: GaussianAsset,
    *,
    thresholds: GaussianThresholds = _DEFAULT,
    target_lwh_m: Sequence[float] | None = None,
    scale_mode: Literal["isotropic", "anisotropic"] = "anisotropic",
    resolution: int = 96,
) -> GaussianRepair:
    """Propose L1 pruning, metric scaling about the origin and P01 grounding.

    A verified target is opt-in. An isotropic target must preserve proportions.
    Refuse loss of over 10% of protected box volume, any view below 0.92 IoU,
    remaining damage, or failure to reduce an existing ground or floater error.
    """
    _check_resolution(resolution)
    if scale_mode not in ("isotropic", "anisotropic"):
        raise ValueError("invalid scale mode")
    target = None
    if target_lwh_m is not None:
        target = _array(target_lwh_m, (3,), "target_lwh_m")
        if not (np.isfinite(target) & (target > 0)).all():
            raise ValueError("target dimensions must be positive and finite")
    before, keep, protected = _inspect(asset, thresholds)
    if thresholds != _DEFAULT:
        protected = _inspect(asset, _DEFAULT)[2]
    identity = np.eye(4)
    indices = np.arange(len(asset.xyz))

    def unchanged(reasons, volume=0.0, iou=(0.0, 0.0, 0.0)):
        return GaussianRepair(
            asset, asset, before, before, indices, identity, volume, iou, tuple(reasons)
        )

    if not len(protected) or before.lwh_m is None or min(before.lwh_m) <= 0:
        return unchanged(["insufficient_core"])
    factors = np.ones(3)
    if target is not None:
        with np.errstate(over="ignore", under="ignore"):
            factors = target / before.lwh_m
        if not np.all(np.isfinite(factors) & (factors > 0)):
            return unchanged(["incompatible_target"])
        if scale_mode == "isotropic":
            if not np.allclose(factors, factors.mean(), rtol=1e-6, atol=0):
                return unchanged(["incompatible_target"])
            factors[:] = factors.mean()
    with np.errstate(over="ignore"):
        translation = np.array([0.0, 0.0, -before.ground_residual_m * factors[2]])
    if not np.isfinite(translation).all():
        return unchanged(["invalid_transform"])
    if abs(translation[2]) <= 1e-10:
        translation[2] = 0
    if len(keep) == len(indices) and not translation.any() and np.all(factors == 1):
        return unchanged([], 1.0, (1.0, 1.0, 1.0))
    transform = np.diag([*factors, 1.0])
    transform[:3, 3] = translation
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            candidate = _resize(asset, keep, factors, translation)
            after = audit_gaussian_asset(candidate, thresholds=thresholds)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
        return unchanged(["invalid_transform"])
    if after.core_count != after.gaussian_count:
        return unchanged(["floaters" if after.floater_count else "invalid_core"])
    baseline = np.ptp(asset.xyz[protected], axis=0)
    if np.any(baseline <= 0):
        return unchanged(["insufficient_core"])
    volume = float(np.prod(np.ptp(candidate.xyz, axis=0) / baseline))
    iou = multiview_alpha_iou(
        asset,
        candidate,
        reference_indices=protected,
        # Put both bases on the same road plane, regardless of scale.
        translation_m=(0.0, 0.0, -before.ground_residual_m),
        resolution=resolution,
    )
    reasons = []
    if not np.isfinite(volume) or volume < 0.90:
        reasons.append("volume")
    if not all(score >= 0.92 for score in iou):
        reasons.append("silhouette")
    if after.ground_residual_m is None or abs(after.ground_residual_m) > 1e-10:
        reasons.append("grounding")
    if target is not None and (
        after.lwh_m is None or not np.allclose(target, after.lwh_m, rtol=1e-6, atol=0)
    ):
        reasons.append("target")
    if reasons:
        return unchanged(reasons, volume, iou)
    return GaussianRepair(asset, candidate, before, after, keep, transform, volume, iou, ())
