"""Static-scene calibration replay with a fail-closed, non-mutating revision policy.

Times are seconds on the trajectory clock. Transforms map column vectors from
the named source to the destination. Cameras use OpenCV axes, ego uses FLU.
A correction adds to camera trigger times and left-multiplies *orientations*
in ego coordinates, about each camera's own center. Only cameras known to
share that error may be audited together. No poses or raw data are rewritten.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


def _finite(value, dim=None):
    x = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(x)) or (dim is not None and x.shape[-1:] != (dim,)):
        raise ValueError("expected finite coordinates with the specified dimension")
    return x


def _normalize(p):
    norm = np.linalg.norm(p, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("zero ray")
    return p / norm


def _inverse_radius(poly, y, upper):
    """Safeguarded Newton on the first increasing branch of a radial model."""
    deriv = poly.deriv()
    if np.any(y > poly(upper) + 1e-9):
        raise ValueError("ray outside invertible polynomial domain")
    lo, hi = np.zeros_like(y), np.full_like(y, upper)
    x = np.minimum(y / deriv(0), upper)
    for _ in range(50):
        err = poly(x) - y
        done = np.abs(err) <= 2e-14 * (1 + y)
        if np.all(done):
            return x
        hi, lo = np.where(err > 0, x, hi), np.where(err < 0, x, lo)
        step = x - err / np.maximum(deriv(x), 1e-15)
        x = np.where(done, x, np.where((step > lo) & (step < hi), step, (lo + hi) / 2))
    raise ValueError("radial inversion did not converge")


@dataclass(frozen=True)
class RayCheck:
    max_pixel_error: float
    max_angle_rad: float
    count: int


@dataclass(frozen=True)
class CameraModel:
    """Native intrinsics and the subsequent native-to-image pixel affine.

    Pinhole uses OpenCV (k1,k2,p1,p2[,k3[,k4,k5,k6]]). Fisheye requires
    four equidistant radial terms. CDD f-theta has six ascending coefficients,
    a direction bit (backward means radius in pixels to angle in radians)
    and optional linear coefficients for [[c,d],[e,1]]. No implicit conversion.
    """

    model: Literal["pinhole", "ftheta", "fisheye"]
    width: int
    height: int
    cx: float
    cy: float
    fx: float | None = None
    fy: float | None = None
    distortion: tuple[float, ...] = ()
    polynomial: tuple[float, ...] = ()
    is_bw_poly: bool | None = None
    linear_cde: tuple[float, float, float] = (1.0, 0.0, 0.0)
    affine: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)
    image_size: tuple[int, int] | None = None

    def __post_init__(self):
        sizes = (self.width, self.height, *self.size)
        if len(sizes) != 4 or any(n < 1 or n != int(n) for n in sizes):
            raise ValueError("invalid camera dimensions")
        _finite(
            [self.cx, self.cy, *self.affine, *self.linear_cde, *self.distortion, *self.polynomial]
        )
        if len(self.affine) != 4 or min(self.affine[:2]) <= 0:
            raise ValueError("expected positive resize factors")
        if self.model == "ftheta":
            if (
                self.fx is not None
                or self.fy is not None
                or len(self.distortion)
                or len(self.polynomial) != 6
                or self.is_bw_poly not in (True, False)
                or abs(np.linalg.det(self.linear)) < 1e-10
            ):
                raise ValueError("invalid f-theta intrinsics")
            if self.polynomial[0] != 0 or self.polynomial[1] <= 0:
                raise ValueError("f-theta must be invertible at the optical axis")
        elif self.model in ("pinhole", "fisheye"):
            sizes = (0, 4, 5, 8) if self.model == "pinhole" else (4,)
            if (
                len(self.distortion) not in sizes
                or len(self.polynomial)
                or self.is_bw_poly is not None
                or tuple(self.linear_cde) != (1, 0, 0)
                or np.any(_finite([self.fx, self.fy]) <= 0)
            ):
                raise ValueError("incompatible lens parameters")
        else:
            raise ValueError("unknown lens model")

    @classmethod
    def from_cdd_ftheta(cls, vector):
        v = _finite(vector)
        if v.shape not in ((11,), (14,)) or v[10] not in (0, 1):
            raise ValueError("expected CDD f-theta vector and direction bit")
        return cls(
            "ftheta",
            v[2],
            v[3],
            v[0],
            v[1],
            polynomial=tuple(v[4:10]),
            is_bw_poly=bool(v[10]),
            linear_cde=tuple(v[11:]) or (1, 0, 0),
        )

    @classmethod
    def from_cdd_pinhole(cls, vector):
        values = _finite(vector, 6)
        if values.ndim != 1:
            raise ValueError("expected a single CDD pinhole vector")
        fx, fy, cx, cy, w, h = values
        return cls("pinhole", w, h, cx, cy, fx, fy)

    @property
    def size(self):
        return self.image_size or (self.width, self.height)

    @cached_property
    def linear(self):
        c, d, e = self.linear_cde
        return np.eye(2) if c == d == e == 0 else np.array([[c, d], [e, 1.0]])

    def crop_resize(self, crop, size):
        """Apply (left, top, width, height) then scale pixel coordinates to size."""
        left, top, w, h = _finite(crop, 4)
        if (
            min(left, top) < 0
            or min(w, h) <= 0
            or left + w > self.size[0]
            or top + h > self.size[1]
        ):
            raise ValueError("invalid image crop")
        ax, ay = _finite(size, 2) / [w, h]
        sx, sy, tx, ty = self.affine
        return replace(
            self,
            affine=(sx * ax, sy * ay, (tx - left) * ax, (ty - top) * ay),
            image_size=tuple(size),
        )

    def native_pixels(self, pixels):
        return (_finite(pixels, 2) - self.affine[2:]) / self.affine[:2]

    @cached_property
    def _radial(self):
        if self.model == "fisheye":
            coef = np.zeros(10)
            coef[1::2] = (1, *self.distortion)
            poly, limit = Polynomial(coef), np.pi / 2
        else:
            poly = Polynomial(self.polynomial)
            limit = np.inf if self.is_bw_poly else np.pi
        for root in poly.deriv().roots():
            if abs(root.imag) < 1e-8 and root.real > 0:
                limit = min(limit, root.real)
        if not np.isfinite(limit):
            limit = 1.0
            while poly(limit) < np.pi:
                limit *= 2
        return poly, limit

    def _map_radius(self, value, *, backward):
        poly, limit = self._radial
        if backward != bool(self.is_bw_poly):
            result = _inverse_radius(poly, value, limit)
        else:
            if np.any(value > limit):
                raise ValueError("non-monotonic radial model")
            result = poly(value)
        if backward and np.any(result >= (np.pi / 2 if self.model == "fisheye" else np.pi)):
            raise ValueError("pixel outside supported angular range")
        return result

    def _brown(self, xy, *, jac=False):
        k1, k2, p1, p2, k3, k4, k5, k6 = (*self.distortion, *([0] * (8 - len(self.distortion))))
        x, y = xy[..., 0], xy[..., 1]
        r = x * x + y * y
        a = 1 + r * (k1 + r * (k2 + r * k3))
        b = 1 + r * (k4 + r * (k5 + r * k6))
        if np.any(b <= 0):
            raise ValueError("singular pinhole distortion")
        s = a / b
        result = np.stack(
            (
                s * x + 2 * p1 * x * y + p2 * (r + 2 * x * x),
                s * y + p1 * (r + 2 * y * y) + 2 * p2 * x * y,
            ),
            -1,
        )
        if not jac:
            return result
        ds = (k1 + r * (2 * k2 + 3 * r * k3) - s * (k4 + r * (2 * k5 + 3 * r * k6))) / b
        return (
            result,
            s + 2 * ds * x * x + 2 * p1 * y + 6 * p2 * x,
            2 * ds * x * y + 2 * p1 * x + 2 * p2 * y,
            s + 2 * ds * y * y + 6 * p1 * y + 2 * p2 * x,
        )

    def _undistort(self, target):
        xy = target.copy()
        for _ in range(30):
            distorted, a, b, d = self._brown(xy, jac=True)
            error = distorted - target
            det = a * d - b * b
            if np.any(det <= 1e-14):
                raise ValueError("ambiguous pinhole inverse")
            if np.all(np.abs(error) < 1e-13):
                return xy
            u, v = error[..., 0], error[..., 1]
            xy -= np.stack((d * u - b * v, a * v - b * u), -1) / det[..., None]
        raise ValueError("pinhole inversion did not converge")

    def project(self, points):
        """Project (..., 3) camera coordinates. Image bounds are not clipped."""
        p = _finite(points, 3)
        z = p[..., 2]
        if self.model != "ftheta" and np.any(z <= 0):
            raise ValueError("point behind camera")
        if self.model == "pinhole":
            xy = p[..., :2] / z[..., None]
            xy = self._brown(xy) if len(self.distortion) else xy
        else:
            r = np.linalg.norm(p[..., :2], axis=-1)
            if np.any((r == 0) & (z <= 0)):
                raise ValueError("undefined ray")
            radius = self._map_radius(np.arctan2(r, z), backward=False)
            xy = p[..., :2] * (radius / np.where(r > 0, r, 1))[..., None]
        scaled = xy @ self.linear.T if self.model == "ftheta" else xy * [self.fx, self.fy]
        return _finite((scaled + [self.cx, self.cy]) * self.affine[:2] + self.affine[2:])

    def unproject(self, pixels):
        """Return (..., 3) unit bearing vectors."""
        offset = self.native_pixels(pixels) - [self.cx, self.cy]
        xy = (
            offset @ np.linalg.inv(self.linear).T
            if self.model == "ftheta"
            else offset / [self.fx, self.fy]
        )
        if self.model == "pinhole":
            xy = self._undistort(xy) if len(self.distortion) else xy
            return _normalize(np.concatenate((xy, np.ones_like(xy[..., :1])), -1))
        r = np.linalg.norm(xy, axis=-1)
        theta = self._map_radius(r, backward=True)
        xy = xy * (np.sin(theta) / np.where(r > 0, r, 1))[..., None]
        return np.concatenate((xy, np.cos(theta)[..., None]), -1)

    def edge_round_trip(self, samples=65) -> RayCheck:
        if samples < 2:
            raise ValueError("at least two samples per edge")
        w, h = np.subtract(self.size, 1)
        f = np.linspace(0, 1, samples)
        zero = np.zeros_like(f)
        pixels = np.vstack(
            (np.c_[w * f, zero], np.c_[w * f, h + zero], np.c_[zero, h * f], np.c_[w + zero, h * f])
        )
        rays = self.unproject(pixels)
        uv = self.project(rays)
        recovered = self.unproject(uv)
        angle = np.arctan2(
            np.linalg.norm(np.cross(rays, recovered), axis=1), (rays * recovered).sum(axis=1)
        )
        return RayCheck(
            float(np.linalg.norm(uv - pixels, axis=1).max()), float(angle.max()), len(uv)
        )


def _se3(value):
    t = _finite(value)
    if (
        t.shape[-2:] != (4, 4)
        or not np.allclose(t[..., 3, :], [0, 0, 0, 1])
        or not np.allclose(t[..., :3, :3] @ t[..., :3, :3].swapaxes(-1, -2), np.eye(3), atol=1e-5)
        or np.any(np.linalg.det(t[..., :3, :3]) <= 0)
    ):
        raise ValueError("expected rigid transforms")
    return t


def _rotate(m, p):
    return np.einsum("...ij,...j->...i", m, p)


class EgoTrajectory:
    """SE(3) trajectory with SLERP attitude and cubic world translation."""

    def __init__(self, times_s, world_from_ego):
        t, poses = _finite(times_s), _se3(world_from_ego)
        if t.ndim != 1 or len(t) < 2 or poses.shape != (len(t), 4, 4) or np.any(np.diff(t) <= 0):
            raise ValueError("expected strictly increasing pose knots")
        self.start, self.end = t[0], t[-1]
        self._translation = CubicSpline(t, poses[:, :3, 3], extrapolate=False)
        rotations = Rotation.from_matrix(poses[:, :3, :3])
        self._attitude = Slerp(t, rotations)
        self._knots = t.copy()
        self._rates = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / np.diff(t)[:, None]

    def at(self, times_s):
        t = _finite(times_s)
        if np.any((t < self.start) | (t > self.end)):
            raise ValueError("time outside pose coverage")
        poses = np.broadcast_to(np.eye(4), (*t.shape, 4, 4)).copy()
        poses[..., :3, 3] = self._translation(t)
        poses[..., :3, :3] = self._attitude(t.ravel()).as_matrix().reshape(*t.shape, 3, 3)
        return poses

    def motion(self, times_s):
        """Return world velocity, signed longitudinal acceleration and body angular rate."""
        t = _finite(times_s)
        pose = self.at(t)
        speed = self._translation(t, 1)
        accel = self._translation(t, 2)
        idx = np.clip(np.searchsorted(self._knots, t, side="right") - 1, 0, len(self._rates) - 1)
        return speed, np.sum(accel * pose[..., :3, 0], axis=-1), self._rates[idx]


@dataclass(frozen=True)
class Readout:
    exposure_s: float = 0.0
    readout_s: float = 0.0
    direction: Literal["top_to_bottom", "bottom_to_top", "left_to_right", "right_to_left"] = (
        "top_to_bottom"
    )

    def __post_init__(self):
        if self.direction not in (
            "top_to_bottom",
            "bottom_to_top",
            "left_to_right",
            "right_to_left",
        ):
            raise ValueError("invalid sensor readout axis")
        if np.any(_finite((self.exposure_s, self.readout_s)) < 0):
            raise ValueError("negative exposure or readout")

    def midpoint(self, trigger_s, pixels, camera: CameraModel, *, reverse=False):
        """Use the observed raw row or column, indexed from zero in readout order."""
        axis = int(self.direction in ("top_to_bottom", "bottom_to_top"))
        size = camera.height if axis else camera.width
        index = camera.native_pixels(pixels)[..., axis]
        if (self.direction in ("bottom_to_top", "right_to_left")) != reverse:
            index = size - 1 - index
        return _finite(trigger_s) + 0.5 * self.exposure_s + (index / size) * self.readout_s


def deskew_lidar(
    points, point_times_s, ego_from_lidar, trajectory: EgoTrajectory, *, reference_s=None
):
    """Map raw, stationary LiDAR returns to world or a reference ego frame.

    Already motion-compensated clouds must be transformed only once, using
    their supplied reference pose. Moving returns require independent tracking.
    """
    p, times, extrinsic = _finite(points, 3), _finite(point_times_s), _se3(ego_from_lidar)
    if p.ndim != 2 or p.shape[:-1] != times.shape or extrinsic.shape != (4, 4):
        raise ValueError("need one time per LiDAR point and a rigid sensor pose")
    ego = p @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    t = trajectory.at(times)
    world = _rotate(t[:, :3, :3], ego) + t[:, :3, 3]
    if reference_s is None:
        return world
    ref = trajectory.at(float(reference_s))
    return (world - ref[:3, 3]) @ ref[:3, :3]


@dataclass(frozen=True)
class RadarTargets:
    """One radar and one Doppler convention. Positive radial speed means receding."""

    times_s: np.ndarray
    directions: np.ndarray
    radial_mps: np.ndarray
    ego_from_radar: np.ndarray
    compensated: bool = False
    unambiguous: np.ndarray | None = None

    def p95_mps(self, trajectory: EgoTrajectory):
        times, directions = _finite(self.times_s), _finite(self.directions, 3)
        radar = _se3(self.ego_from_radar)
        valid = (
            np.ones(times.shape, bool) if self.unambiguous is None else np.asarray(self.unambiguous)
        )
        speeds = _finite(self.radial_mps)
        if (
            times.ndim != 1
            or speeds.shape != times.shape
            or valid.shape != times.shape
            or valid.dtype != bool
            or directions.shape != (*times.shape, 3)
            or radar.shape != (4, 4)
            or not np.any(valid)
        ):
            raise ValueError("missing unambiguous static radar measurements")
        times = times[valid]
        predicted = 0.0
        if not self.compensated:
            v, _, angular = trajectory.motion(times)
            ego_v = _rotate(trajectory.at(times)[:, :3, :3].transpose(0, 2, 1), v)
            sensor_v = ego_v + np.cross(angular, radar[:3, 3])
            los = _normalize(directions[valid]) @ radar[:3, :3].T
            predicted = -np.sum(los * sensor_v, axis=1)
        return float(np.percentile(np.abs(speeds[valid] - predicted), 95))


_STATIC = ("road_boundary", "curb", "pole", "building_edge", "lane_boundary")


def extract_static_edges(polylines: Mapping[str, Sequence[np.ndarray]], *, spacing_m=0.5):
    """Densify trusted static map lines. Omit moving and unclassified features."""
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("invalid sampling interval")
    points, kinds = [], []
    for kind in _STATIC:
        for line in polylines.get(kind, ()):
            p = _finite(line, 3)
            if p.ndim != 2 or len(p) < 2:
                continue
            for start, end in itertools.pairwise(p):
                n = int(np.ceil(np.linalg.norm(end - start) / spacing_m))
                if n:
                    points.append(np.linspace(start, end, n, endpoint=False))
                    kinds.extend([kind] * n)
            points.append(p[-1:])
            kinds.append(kind)
    return (np.vstack(points) if points else np.empty((0, 3))), np.asarray(kinds, dtype=str)


def match_static_edges(
    projected, kinds, observed: Mapping[str, np.ndarray], *, max_distance_px=8.0
):
    """Mutual nearest matches by class against independently detected, visible image edges.

    Returns indices in the projected landmark array and measured image pixels.
    Visibility/occlusion rejection must precede matching.
    """
    uv = _finite(projected, 2)
    kinds = np.asarray(kinds)
    if (
        uv.ndim != 2
        or kinds.shape != (len(uv),)
        or not np.isfinite(max_distance_px)
        or max_distance_px <= 0
    ):
        raise ValueError("invalid projected features")
    indices, pixels = [], []
    for kind in _STATIC:
        idx = np.flatnonzero(kinds == kind)
        if kind not in observed or not len(idx) or not len(observed[kind]):
            continue
        edges = _finite(observed[kind], 2)
        distances, nearest = cKDTree(edges).query(uv[idx])
        _, reverse = cKDTree(uv[idx]).query(edges)
        good = (distances <= max_distance_px) & (reverse[nearest] == np.arange(len(idx)))
        indices.extend(idx[good])
        pixels.extend(edges[nearest[good]])
    return np.asarray(indices, dtype=int), np.asarray(pixels, dtype=float).reshape(-1, 2)


@dataclass(frozen=True)
class CameraCalibration:
    lens: CameraModel
    ego_from_camera: np.ndarray
    rectified: CameraModel | None = None
    readout: Readout = Readout()

    def __post_init__(self):
        if _se3(self.ego_from_camera).shape != (4, 4):
            raise ValueError("expected one camera extrinsic")
        if self.rectified and (self.rectified.model != "pinhole" or len(self.rectified.distortion)):
            raise ValueError("rectified intrinsics must be undistorted pinhole")


@dataclass(frozen=True)
class StaticFrame:
    """Measured, visible, stationary correspondences for a single camera image.

    Supply points in world, or supply raw LiDAR points with both point_times_s
    and ego_from_lidar. In the latter case scan_time_s is the uncompensated
    scan time used for the two baselines. Quality fields are measured inputs.
    """

    camera: str
    trigger_s: float
    points: np.ndarray
    pixels: np.ndarray
    snr_db: float
    glare_fraction: float = 0.0
    confidence: float | np.ndarray = 1.0
    point_times_s: np.ndarray | None = None
    ego_from_lidar: np.ndarray | None = None
    scan_time_s: float | None = None
    holdout: bool = False

    @classmethod
    def from_lidar_edges(
        cls,
        camera: str,
        trigger_s: float,
        calibration: CameraCalibration,
        trajectory: EgoTrajectory,
        *,
        points,
        point_times_s,
        ego_from_lidar,
        scan_time_s: float,
        map_lines: Mapping[str, Sequence[np.ndarray]],
        image_edges: Mapping[str, np.ndarray],
        snr_db: float,
        glare_fraction: float = 0.0,
        holdout: bool = False,
        max_support_m: float = 0.45,
        max_distance_px: float = 8.0,
    ) -> StaticFrame:
        """Associate LiDAR-supported world polylines to visible semantic image edges.

        Use a coarse prior to seed matching. Image detections must come from
        the measured image. Unmatched, distant and occluded samples are omitted.
        Returned points retain their raw coordinates and individual timestamps.
        """
        if not np.isfinite(max_support_m) or max_support_m <= 0:
            raise ValueError("invalid map association radius")
        world = deskew_lidar(points, point_times_s, ego_from_lidar, trajectory)
        samples, kinds = extract_static_edges(map_lines, spacing_m=max_support_m)
        if not len(world) or not len(samples):
            raise ValueError("missing static support")
        distance, index = cKDTree(world).query(samples, distance_upper_bound=max_support_m)
        # A return can support several adjacent map samples. Keep the closest.
        order = np.argsort(distance)
        order = order[np.isfinite(distance[order])]
        hits, first = np.unique(index[order], return_index=True)
        labels = kinds[order[first]]
        pose = trajectory.at(trigger_s) @ calibration.ego_from_camera
        camera_points = (world - pose[:3, 3]) @ pose[:3, :3]
        lens = calibration.lens
        # Restrict association to the front hemisphere and the calibrated
        # angular range. Do not extrapolate a non-monotonic polynomial.
        visible = camera_points[:, 2] > 0
        if lens.model != "pinhole":
            poly, limit = lens._radial
            limit = poly(limit) if lens.is_bw_poly else limit
            visible &= (
                np.arctan2(np.linalg.norm(camera_points[:, :2], axis=1), camera_points[:, 2])
                < limit
            )
        uv = np.full((len(world), 2), np.nan)
        uv[visible] = lens.project(camera_points[visible])
        inside = np.all((uv >= 0) & (uv < lens.size), axis=1)
        # Conservative two-pixel z-buffer includes foreground returns that
        # did not match a static map edge.
        pixels = np.floor(uv[inside] / 2).astype(int)
        _, bin_id = np.unique(pixels, axis=0, return_inverse=True)
        depth = camera_points[inside, 2]
        nearest = np.full(len(depth), np.inf)
        np.minimum.at(nearest, bin_id, depth)
        inside[inside] = depth <= nearest[bin_id] + max_support_m
        labels, hits = labels[inside[hits]], hits[inside[hits]]
        keep, measured = match_static_edges(
            uv[hits], labels, image_edges, max_distance_px=max_distance_px
        )
        selected = hits[keep]
        if not len(selected):
            raise ValueError("no visible static correspondences")
        return cls(
            camera,
            trigger_s,
            np.asarray(points)[selected],
            measured,
            snr_db,
            glare_fraction=glare_fraction,
            point_times_s=np.asarray(point_times_s)[selected],
            ego_from_lidar=ego_from_lidar,
            scan_time_s=scan_time_s,
            holdout=holdout,
        )


@dataclass(frozen=True)
class CalibrationCorrection:
    clock_s: float
    rotation_rad: tuple[float, float, float]
    reverse_readout: bool


@dataclass(frozen=True)
class CalibrationAudit:
    status: Literal["revise", "retain", "retract_or_quarantine"]
    reasons: tuple[str, ...]
    revision: CalibrationCorrection | None = None
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def offline_calibration_valid(self):
        return self.status != "retract_or_quarantine"


def _motion_window(trajectory, times):
    # Suppress quantization of adjacent pose timestamps before testing excitation.
    t = np.asarray(times)
    half = min(0.35, (trajectory.end - trajectory.start) / 4)
    center = np.clip(t, trajectory.start + half, trajectory.end - half)
    before, at, after = trajectory.at(np.stack([center - half, center, center + half]))
    v0 = np.linalg.norm(at[:, :3, 3] - before[:, :3, 3], axis=1) / half
    v1 = np.linalg.norm(after[:, :3, 3] - at[:, :3, 3], axis=1) / half
    turn = Rotation.from_matrix(before[:, :3, :3].transpose(0, 2, 1) @ after[:, :3, :3])
    return (v0 + v1) / 2, (v1 - v0) / half, turn.as_rotvec()[:, 2] / (2 * half)


def _split_frames(frames, trajectory, holdout_camera, diagnostics):
    primary = [f for f in frames if f.camera != holdout_camera]
    times = np.unique([f.trigger_s for f in primary])
    if len(times) < 5 or not any(f.camera == holdout_camera for f in frames):
        raise ValueError("insufficient_independent_holdout")
    speed, accel, yaw = _motion_window(trajectory, times)
    maneuver = np.maximum(np.abs(yaw) / 0.015, -accel / 0.6)
    test = np.isin(times, [f.trigger_s for f in frames if f.holdout])
    if not np.any(test):
        test[np.argsort(-maneuver)[: max(1, len(times) // 5)]] = True
    if np.count_nonzero(~test) < 4:
        raise ValueError("insufficient_training_frames")
    diagnostics.update(
        train_speed_range_mps=float(np.ptp(speed[~test])),
        train_yaw_rate_range_rad_s=float(np.ptp(yaw[~test])),
        heldout_peak_turn_rad_s=float(np.max(np.abs(yaw[test]))),
        heldout_peak_braking_mps2=float(max(0, -np.min(accel[test]))),
    )
    reasons = []
    if (np.ptp(speed[~test]) < 0.6 and np.ptp(yaw[~test]) < 0.015) or (
        speed[~test].max() < 1 and np.max(np.abs(yaw[~test])) < 0.05
    ):
        reasons.append("low_excitation")
    if np.max(maneuver[test]) < 1:
        reasons.append("no_heldout_turn_or_braking")
    return set(times[test]), reasons


# Conditioning and finite differences are in 20 ms and 10 mrad units.
_SCALE = np.array([0.020, 0.010, 0.010, 0.010])
_LIMITS = np.array([4.0, 2.6, 2.6, 2.6])


class _Observations:
    def __init__(self, frames, cameras, trajectory, held_times, held_camera):
        self.trajectory = trajectory
        self.views = []
        rows = []
        count = 0
        for name in sorted({frame.camera for frame in frames}):
            cal = cameras[name]
            start = count
            for f in frames:
                if f.camera != name:
                    continue
                p, uv = _finite(f.points, 3), _finite(f.pixels, 2)
                if (
                    p.ndim != 2
                    or uv.shape != (len(p), 2)
                    or not len(p)
                    or np.any(uv < 0)
                    or np.any(uv >= cal.lens.size)
                ):
                    raise ValueError("invalid_static_correspondences")
                confidence = np.broadcast_to(_finite(f.confidence), (len(p),))
                if np.any((confidence <= 0) | (confidence > 1)):
                    raise ValueError("invalid_feature_confidence")
                split = 2 if name == held_camera else int(f.trigger_s in held_times)
                world = raw = p
                if any(x is not None for x in (f.point_times_s, f.ego_from_lidar, f.scan_time_s)):
                    if f.scan_time_s is None:
                        raise ValueError("missing_scan_time")
                    world = deskew_lidar(p, f.point_times_s, f.ego_from_lidar, trajectory)
                    raw = deskew_lidar(
                        p, np.full(len(p), f.scan_time_s), f.ego_from_lidar, trajectory
                    )
                normal = cal.readout.midpoint(f.trigger_s, uv, cal.lens)
                reverse = cal.readout.midpoint(f.trigger_s, uv, cal.lens, reverse=True)
                rows.append(
                    np.column_stack(
                        (
                            uv,
                            world,
                            raw,
                            normal,
                            reverse,
                            confidence,
                            np.full(len(p), f.trigger_s),
                            np.full(len(p), split),
                        )
                    )
                )
                count += len(p)
            self.views.append((cal, slice(start, count)))
        data = np.vstack(rows)
        self.uv, self.world, self.raw = data[:, :2], data[:, 2:5], data[:, 5:8]
        self.times, self.trigger = data[:, 8:10], data[:, 11]
        self.split = data[:, 12]
        self.train = self.split == 0
        distance = np.linalg.norm(self.world - trajectory.at(self.trigger)[:, :3, 3], axis=1)
        self.weight = np.sqrt(data[:, 10] * np.clip(30 / np.maximum(distance, 1), 0.2, 1))
        for i, n in enumerate((24, 8, 8)):
            if np.sum(data[self.split == i, 10]) < n:
                raise ValueError("insufficient_visible_support")

    def residual(self, parameters, *, reverse=False, baseline=None, training=False):
        """Vectorized per-point projection, without evaluating held views during fitting."""
        dt, *rotvec = parameters * _SCALE
        mask = self.train if training else slice(None)
        t = self.trigger if baseline else self.times[:, int(reverse)] + dt
        poses = self.trajectory.at(t[mask])
        world = self.raw if baseline else self.world
        rel = world[mask] - poses[:, :3, 3]
        ego = _rotate(poses[:, :3, :3].transpose(0, 2, 1), rel)
        rotation = Rotation.from_rotvec(rotvec).as_matrix()
        errors = np.empty_like(self.uv[mask])
        offset = 0
        for cal, sl in self.views:
            measured = self.uv[sl]
            if training:
                measured = measured[self.train[sl]]
            if not len(measured):
                continue
            end = offset + len(measured)
            mount = np.asarray(cal.ego_from_camera)
            xyz = (ego[offset:end] - mount[:3, 3]) @ (rotation @ mount[:3, :3])
            lens = cal.lens
            if baseline == "rectified_pinhole":
                measured = cal.rectified.project(lens.unproject(measured))
                lens = cal.rectified
            errors[offset:end] = lens.project(xyz) - measured
            offset = end
        return errors

    def score(self, errors):
        distances = np.linalg.norm(errors, axis=1)
        return {
            name: float(np.percentile(distances[self.split == i], 95))
            for i, name in enumerate(("train", "heldout_frames", "heldout_camera"))
        }

    def objective(self, x, reverse):
        return (
            self.residual(x, reverse=reverse, training=True) * self.weight[self.train, None]
        ).ravel()


def _information(jacobian, residual, diagnostics):
    """Condition the joint Jacobian and measure clock support orthogonal to rotation."""
    singular = np.linalg.svd(jacobian, compute_uv=False)
    dt, rotation = jacobian[:, 0], jacobian[:, 1:]
    orthogonal = dt - rotation @ np.linalg.lstsq(rotation, dt, rcond=None)[0]
    independent = np.linalg.norm(orthogonal) / max(np.linalg.norm(dt), 1e-12)
    condition = singular[0] / max(singular[-1], 1e-12)
    diagnostics.update(
        jacobian_condition=float(condition), clock_independent_fraction=float(independent)
    )
    if singular[-1] < 1e-6 or condition > 150 or independent < 0.12:
        return ["unidentifiable_clock_rotation"]
    # Robust residual scale, with a subpixel uncertainty floor even on exact replays.
    sigma = max(0.15, 1.4826 * np.median(np.abs(residual - np.median(residual))))
    std = sigma * _SCALE * np.sqrt(np.diag(np.linalg.inv(jacobian.T @ jacobian)))
    diagnostics.update(
        clock_std_ms=float(1000 * std[0]), rotation_std_deg=float(np.rad2deg(max(std[1:])))
    )
    return ["uncertain_solution"] if std[0] > 0.003 or max(std[1:]) > 0.001 else []


def diagnose_and_revise_calibration(
    frames: Sequence[StaticFrame],
    cameras: Mapping[str, CameraCalibration],
    trajectory: EgoTrajectory,
    *,
    holdout_camera: str,
    radar: Sequence[RadarTargets] = (),
    test_reverse_readout: bool = True,
) -> CalibrationAudit:
    """Compare four projection levels and propose a shared correction if identifiable.

    Mark maneuver frames with holdout=True or let the audit reserve the most
    dynamic fifth of timestamps. All views of reserved times and every frame
    of holdout_camera are excluded from fitting and readout selection. Scores
    are P95 Euclidean pixels in the indicated plane. The rectified baseline
    is omitted when explicit rectification parameters are unavailable.

    Quarantine revokes trust in offline calibration only. No tentative update
    escapes a failed gate. The caller retains raw frames and LiDAR in all cases.
    """
    scores, diagnostics = {}, {}

    def reject(*reasons):
        return CalibrationAudit(
            "retract_or_quarantine", tuple(reasons), scores=scores, diagnostics=diagnostics
        )

    try:
        if not frames or any(f.camera not in cameras for f in frames):
            return reject("missing_camera_or_observations")
        quality = _finite([(f.snr_db, f.glare_fraction, f.trigger_s) for f in frames])
        if np.min(quality[:, 0]) < 10 or np.max(quality[:, 1]) >= 0.25 or np.min(quality[:, 1]) < 0:
            return reject("low_snr_or_glare")
        if radar:
            diagnostics["radar_p95_mps"] = max(group.p95_mps(trajectory) for group in radar)
            if diagnostics["radar_p95_mps"] > 1.0:
                return reject("radar_ego_inconsistent")
        held, reasons = _split_frames(frames, trajectory, holdout_camera, diagnostics)
        obs = _Observations(frames, cameras, trajectory, held, holdout_camera)
        zero = np.zeros(4)
        if all(c.rectified for c, _ in obs.views):
            scores["rectified_pinhole"] = obs.score(
                obs.residual(zero, baseline="rectified_pinhole")
            )
        scores["native"] = obs.score(obs.residual(zero, baseline="native"))
        before = scores["time_compensated"] = obs.score(obs.residual(zero))
        if reasons:
            # Report degeneracy even when motion is too weak to attempt a solve.
            eps = 1e-4
            jac = np.column_stack(
                [
                    (obs.objective(e, False) - obs.objective(-e, False)) / (2 * eps)
                    for e in np.eye(4) * eps
                ]
            )
            reasons.extend(_information(jac, obs.objective(zero, False), diagnostics))
            return reject(*reasons)

        def fit(reverse):
            return least_squares(
                obs.objective,
                zero,
                args=(reverse,),
                bounds=(-_LIMITS, _LIMITS),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=45,
                x_scale="jac",
            )

        result, flipped = fit(False), False
        if test_reverse_readout and any(c.readout.readout_s for c, _ in obs.views):
            other = fit(True)
            if other.success and other.cost < 0.75 * result.cost:
                result, flipped = other, True
            elif other.success and other.cost <= 1.25 * result.cost + 1e-8:
                # A narrow band of observed rows can make a reversed readout
                # indistinguishable from a global trigger shift.
                difference = (other.x - result.x) * _SCALE
                if abs(difference[0]) > 0.0005 or np.linalg.norm(difference[1:]) > np.deg2rad(0.01):
                    return reject("ambiguous_readout_direction")
        if not result.success or np.any(np.abs(result.x) > 0.98 * _LIMITS):
            return reject("solver_failed_or_at_limit")
        reasons = _information(result.jac, result.fun, diagnostics)
        if reasons:
            return reject(*reasons)
        # Only propose independently significant changes. In particular, a
        # pure clock fault should not write a noise-sized rotation to the rig.
        proposal = result.x * _SCALE
        if abs(proposal[0]) < max(0.0005, 3 * diagnostics["clock_std_ms"] / 1000):
            proposal[0] = 0
        if np.linalg.norm(proposal[1:]) < np.deg2rad(
            max(0.01, 3 * diagnostics["rotation_std_deg"])
        ):
            proposal[1:] = 0
        after = scores["joint"] = obs.score(obs.residual(proposal / _SCALE, reverse=flipped))
        if max(after.values()) > 2.5:
            return reject("excessive_residual")
        if not flipped and not np.any(proposal):
            return CalibrationAudit("retain", (), scores=scores, diagnostics=diagnostics)
        if any(after[k] + 0.05 >= 0.95 * before[k] for k in before):
            return reject("insufficient_independent_improvement")
        dt, *rv = proposal
        revision = CalibrationCorrection(float(dt), tuple(map(float, rv)), flipped)
        return CalibrationAudit("revise", (), revision, scores, diagnostics)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return reject(str(error))
