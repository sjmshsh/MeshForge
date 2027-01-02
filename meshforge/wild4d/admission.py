"""Independent checks for monocular 4D labels.

The clip decision is an upper bound on the channels a track may publish.
Only the metric tier permits metric labels. Uncertainty is an evidence deficit
in [0, 1], not an error probability. Use cross_fitted_risk for calibration on
independently labelled queries. Neither admission nor refinement takes labels
or a reconstructor confidence as input.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit


class AdmissionTier(str, Enum):
    METRIC_3D_ADMITTED = "metric_3d_admitted"
    RELATIVE_GEOMETRY_ONLY = "relative_geometry_only"
    TRACKS_2D_ONLY = "2d_tracks_only"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class ScaleAnchor:
    """Independent source for the units already used by the reconstruction.

    Model agreement is not verification. Supply a measured baseline, surveyed
    distance or calibrated sensor and its relative uncertainty.
    """

    source: str
    relative_uncertainty: float
    verified: bool = False

    def __post_init__(self):
        if not self.source.strip() or not np.isfinite(self.relative_uncertainty):
            raise ValueError("scale anchor requires provenance and finite uncertainty")
        if self.relative_uncertainty < 0 or not isinstance(self.verified, bool):
            raise ValueError("invalid scale anchor")


@dataclass(frozen=True)
class ClipEvidence:
    """Arrays use frame-major order with a common query frame at index zero.

    camera_to_world (T,4,4) follows the OpenCV convention. intrinsics (T,3,3)
    map onto the same pixel grid as the independent xy tracker (T,N,2).
    returned_xy (T,N,2) tracks each observation back to the query frame.
    world_points (T,N,3) are the model's reconstructed trajectories, not GT.
    visible and foreground (T,N) are independent boolean observations.
    held_out (N,) marks tracks excluded from all local fitting. Optional
    check_frames (T,) additionally excludes frames from fitting. Use seconds
    for timestamps, otherwise angular speed is measured per frame.
    """

    clip_id: str
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    world_points: np.ndarray
    xy: np.ndarray
    returned_xy: np.ndarray
    visible: np.ndarray
    foreground: np.ndarray
    held_out: np.ndarray
    anchor: ScaleAnchor | None = None
    timestamps: np.ndarray | None = None
    check_frames: np.ndarray | None = None
    window_scales: np.ndarray | None = None

    def __post_init__(self):
        if not self.clip_id or self.xy.ndim != 3:
            raise ValueError("expected a clip ID and (T,N,2) observations")
        t, n, _ = self.xy.shape
        if t < 3 or n < 1:
            raise ValueError("need at least three frames and one track")
        for name, shape in (
            ("camera_to_world", (t, 4, 4)),
            ("intrinsics", (t, 3, 3)),
            ("world_points", (t, n, 3)),
            ("xy", (t, n, 2)),
            ("returned_xy", (t, n, 2)),
            ("visible", (t, n)),
            ("foreground", (t, n)),
            ("held_out", (n,)),
        ):
            a = getattr(self, name)
            if a.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if name in ("visible", "foreground", "held_out") and a.dtype != bool:
                raise ValueError(f"{name} must be boolean")
        if self.timestamps is not None:
            times = self.timestamps
            if times.shape != (t,) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
                raise ValueError("timestamps must be finite and strictly increasing")
        if self.check_frames is not None:
            f = self.check_frames
            if f.shape != (t,) or f.dtype != bool or f[0] or not f.any():
                raise ValueError("check_frames must select non-query frames")
        if self.window_scales is not None:
            scales = self.window_scales
            if (
                scales.ndim != 1
                or len(scales) < 2
                or not np.isfinite(scales).all()
                or min(scales) <= 0
            ):
                raise ValueError("need at least two positive overlapping-window scales")


@dataclass(frozen=True)
class Thresholds:
    """Pixel thresholds refer to the input grid and should be validated per domain."""

    angle_deg: float = 1.0
    baseline_ratio: float = 0.02
    reprojection_px: float = 3.0
    cycle_px: float = 3.0
    scale_drift: float = 0.08
    severe_drift: float = 0.35
    min_static: int = 4
    min_visible: int = 3
    correlation: float = 0.72
    max_anchor_uncertainty: float = 0.05

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("thresholds must be finite and positive")
        if self.correlation > 1 or self.scale_drift >= self.severe_drift or self.min_visible < 2:
            raise ValueError("invalid thresholds")


@dataclass(frozen=True)
class Decision:
    tier: AdmissionTier
    reasons: tuple[str, ...]
    uncertainty: float

    @property
    def metric_allowed(self) -> bool:
        return self.tier == AdmissionTier.METRIC_3D_ADMITTED


@dataclass(frozen=True)
class Diagnostics:
    """Clip geometry plus per-query residuals. Infinite errors indicate missing evidence."""

    rotation_deg: float
    triangulation_deg: float
    baseline_to_depth: float
    scale_drift: float | None
    static_support: int
    foreground_fraction: float
    background_rigid_px: float | None
    foreground_rigid_px: float | None
    focal_drift: float
    radius_correlation: float
    row_correlation: float
    column_correlation: float
    angular_speed_correlation: float
    cycle_px: np.ndarray
    reprojection_px: np.ndarray
    reappearance_px: np.ndarray
    reappearance_cycle_px: np.ndarray
    visibility_fraction: np.ndarray


@dataclass(frozen=True)
class Admission:
    clip: Decision
    tracks: tuple[Decision, ...]
    diagnostics: Diagnostics
    features: np.ndarray
    salvage_potential: float


def _quantile(x, q=0.5, default=None):
    return float(np.quantile(x, q)) if len(x) else default


def _correlation(x, y):
    if len(x) < 4 or np.std(x) < 1e-7 or np.std(y) < 1e-7:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _project(local, k):
    h = np.einsum("tij,tnj->tni", k, local)
    return h[:, :, :2] / np.where(h[:, :, 2:] > 1e-8, h[:, :, 2:], np.nan)


def _local(points, poses):
    return np.einsum("tji,tnj->tni", poses[:, :3, :3], points - poses[:, None, :3, 3])


def _rigid(c):
    # Freeze each reconstructed query in the world. A camera attached to a
    # moving object can make these residuals smaller on foreground than background.
    return _local(c.world_points[:1], c.camera_to_world)


def _valid_camera(c):
    k = c.intrinsics
    p = c.camera_to_world
    r = p[:, :3, :3]
    return (
        np.isfinite(k).all()
        and np.isfinite(p).all()
        and (k[:, 0, 0] > 0).all()
        and (k[:, 1, 1] > 0).all()
        and np.allclose(k[:, 2], [0, 0, 1])
        and (np.linalg.det(k) > 1e-8).all()
        and np.allclose(p[:, 3], [0, 0, 0, 1])
        and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
        and (np.linalg.det(r) > 0).all()
    )


def _parallax(c, static, rigid):
    r = c.camera_to_world[:, :3, :3]
    centers = c.camera_to_world[:, :3, 3]
    rays = np.concatenate([c.xy, np.ones((*static.shape, 1))], axis=2)
    rays = np.einsum("tij,tnj->tni", r @ np.linalg.inv(c.intrinsics), rays)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    cross = np.linalg.norm(np.cross(rays[0], rays), axis=-1)
    angle = np.degrees(np.arctan2(cross, (rays[0] * rays).sum(-1)))
    perpendicular = np.linalg.norm(np.cross(centers[:, None] - centers[0], rays[0]), axis=-1)
    ratio = perpendicular / np.maximum(rigid[0, :, 2], 1e-8)

    def typical_peak(a):
        return _quantile(np.where(static, a, 0).max(axis=0)[static.any(0)], default=0.0)

    rotations = Rotation.from_matrix(r @ r[0].T).magnitude()
    speed = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).magnitude()
    if c.timestamps is not None:
        speed /= np.diff(c.timestamps)
    return (
        float(np.degrees(rotations.max())),
        typical_peak(angle),
        typical_peak(ratio),
        np.r_[0.0, speed],
    )


def _drift(c, static, local, rigid):
    # Compare depths of common *static* landmarks after camera motion is
    # removed. This is invariant to a single global scale, unlike metric GT.
    estimates = []
    for window in np.array_split(np.arange(len(static)), min(4, len(static))):
        z = local[window, :, 2]
        valid = static[window] & np.isfinite(z) & (z > 0)
        if valid.any():
            estimates.append(np.median(local[window, :, 2][valid] / rigid[window, :, 2][valid]))
    ratios = []
    if len(estimates) > 1:
        estimates.append(1.0)  # the reconstructed query is the common depth reference
        ratios.append(max(estimates) / min(estimates) - 1)
    if c.window_scales is not None:
        ratios.append(np.ptp(c.window_scales) / min(c.window_scales))
    return float(max(ratios)) if ratios else None


def _lens(c, residual, static, speed, min_spread):
    # Signed residual fields avoid cancellation when readout reverses or
    # zoom changes direction. Compare frame-local trends as well as speed.
    trends = []
    frame_errors = []
    for i, keep in enumerate(static):
        if keep.sum() < 4:
            continue
        delta = residual[i, keep]
        # Use the predicted position as the independent variable. Measuring
        # radius on the displaced pixels makes shear look like a zoom.
        uv = c.xy[i, keep] + delta - c.intrinsics[i, :2, 2]
        radius = np.linalg.norm(uv, axis=1)
        radial = (delta * uv).sum(-1) / np.maximum(radius, 1e-8)
        # A subpixel vertical component may correlate perfectly with row even
        # for a large, uniform horizontal pose error. Gate each axis separately.
        axes = [v for v in delta.T if np.std(v) >= min_spread]
        trends.append(
            [
                abs(_correlation(radius, radial)) if axes else 0.0,
                max((abs(_correlation(uv[:, 1], v)) for v in axes), default=0.0),
                max((abs(_correlation(uv[:, 0], v)) for v in axes), default=0.0),
            ]
        )
        frame_errors.append([speed[i], np.median(np.linalg.norm(delta, axis=-1))])
    corr = np.quantile(trends, 0.75, axis=0) if trends else np.zeros(3)
    omega = _correlation(*np.asarray(frame_errors).T) if frame_errors else 0.0
    f = c.intrinsics[:, [0, 1], [0, 1]]
    return float((np.ptp(f, axis=0) / f.min(axis=0)).max()), *map(float, corr), omega


def _checks(c):
    return c.check_frames if c.check_frames is not None else np.arange(len(c.xy)) > 0


def _observed(c):
    return (
        c.visible
        & np.isfinite(c.xy).all(axis=-1)
        & np.isfinite(c.xy[0]).all(axis=-1)
        & c.visible[0]
    )


def _diagnose(c, p):
    n = len(c.held_out)
    ok = _observed(c)
    check = ok & _checks(c)[:, None]
    cycle = np.linalg.norm(c.returned_xy - c.xy[:1], axis=-1)
    # Do not attribute an independently detected correspondence failure to
    # the camera. The failed query still counts in the identity gate below.
    audit = check & c.held_out & (cycle <= p.cycle_px)
    moving = (c.foreground & ok).any(0)
    fg_fraction = float(moving[ok.any(0)].mean()) if ok.any() else 0.0
    camera_ok = _valid_camera(c)
    if camera_ok:
        rigid = _rigid(c)
        local = _local(c.world_points, c.camera_to_world)
        rigid_residual = _project(rigid, c.intrinsics) - c.xy
        residual = _project(local, c.intrinsics) - c.xy
    else:
        rigid = local = np.full(c.world_points.shape, np.nan)
        rigid_residual = residual = np.full(c.xy.shape, np.nan)
    valid = (rigid[0, :, 2] > 0) & np.isfinite(rigid_residual).all(-1)
    static = audit & ~moving & valid
    support = int((static.sum(0) >= min(p.min_visible - 1, _checks(c).sum())).sum())
    bg = _quantile(np.linalg.norm(rigid_residual[static], axis=-1))
    fg = _quantile(np.linalg.norm(rigid_residual[audit & moving & valid], axis=-1))
    if camera_ok:
        rotation, angle, baseline, speed = _parallax(c, static, rigid)
        drift = _drift(c, static, local, rigid)
        lens = _lens(c, rigid_residual, static, speed, p.reprojection_px / 2)
    else:
        rotation = angle = baseline = 0.0
        drift = None
        lens = (0.0,) * 5
    # Use the time-varying estimate for moving objects. On static tracks
    # require agreement with both the query and the per-view reconstruction.
    reproj = np.linalg.norm(residual, axis=-1)
    reproj[:, ~moving] = np.maximum(reproj, np.linalg.norm(rigid_residual, axis=-1))[:, ~moving]
    reappeared = ok & ~np.roll(ok, 1, axis=0)
    reappeared[0] = False

    def summarize(errors, mask, q=0.5, empty=np.inf):
        out = np.full(n, empty, dtype=float)
        for j in range(n):
            values = errors[mask[:, j], j]
            if len(values):
                out[j] = _quantile(values, q) if np.isfinite(values).all() else np.inf
        return out

    d = Diagnostics(
        rotation,
        angle,
        baseline,
        drift,
        support,
        fg_fraction,
        bg,
        fg,
        *lens,
        summarize(cycle, ok & (np.arange(len(ok))[:, None] > 0), 0.9),
        summarize(reproj, check),
        summarize(reproj, reappeared, 1, 0),
        summarize(cycle, reappeared, 1, 0),
        ok.mean(0),
    )
    projected = np.isfinite(local).all(-1) & (local[:, :, 2] > 0) & ok
    solver_ok = camera_ok and projected[0].any() and projected[1:].any()
    return d, moving, solver_ok


def assess_clip(c: ClipEvidence, thresholds: Thresholds = Thresholds()) -> Admission:
    """Apply independent camera, lens and identity gates before track-specific downgrades."""
    p = thresholds
    d, moving, solver_ok = _diagnose(c, p)
    reasons = []
    tier = AdmissionTier.METRIC_3D_ADMITTED
    if c.anchor is None or not c.anchor.verified:
        reasons.append("unverified_scale")
    elif c.anchor.relative_uncertainty > p.max_anchor_uncertainty:
        reasons.append("uncertain_scale")
    if d.scale_drift is None:
        reasons.append("unknown_scale_drift")
    elif d.scale_drift > p.scale_drift:
        reasons.append("scale_drift")
    if reasons:
        tier = AdmissionTier.RELATIVE_GEOMETRY_ONLY
    bg = d.background_rigid_px
    fg = d.foreground_rigid_px
    collapse = d.triangulation_deg < p.angle_deg or d.baseline_to_depth < p.baseline_ratio
    hijack = d.foreground_fraction >= 0.5 and (
        d.static_support < p.min_static
        or (bg is not None and fg is not None and bg > p.reprojection_px and bg > 2 * fg)
    )
    if collapse:
        reasons.append(
            "pure_rotation"
            if d.rotation_deg >= p.angle_deg and d.baseline_to_depth < p.baseline_ratio
            else "low_parallax"
        )
    if hijack:
        reasons.append("foreground_hijack")
    if d.static_support < p.min_static:
        reasons.append("insufficient_static_support")
    if bg is None or bg > p.reprojection_px:
        reasons.append("background_reprojection")
    severe_drift = d.scale_drift is not None and d.scale_drift > p.severe_drift
    if severe_drift:
        reasons.append("severe_scale_drift")
    inconsistent = (d.reprojection_px > p.reprojection_px) | (d.cycle_px > p.cycle_px)
    if c.held_out.any() and inconsistent[c.held_out].mean() >= 0.5:
        reasons.append("held_out_track_inconsistency")
    if (
        collapse
        or hijack
        or d.static_support < p.min_static
        or bg is None
        or bg > p.reprojection_px
        or severe_drift
        or "held_out_track_inconsistency" in reasons
    ):
        tier = AdmissionTier.TRACKS_2D_ONLY
    # Require substantial residual magnitude as well as structure. A correctly
    # modelled focal change alone does not establish a failed reconstruction.
    large = bg is not None and bg > 1.5 * p.reprojection_px
    zoom = large and (d.radius_correlation >= p.correlation or d.focal_drift > 0.10)
    shutter = large and not zoom and max(d.row_correlation, d.column_correlation) >= p.correlation
    if zoom:
        reasons.append("zoom_focal_break")
    if shutter:
        reasons.append("rolling_shutter_suspected")
    if not solver_ok:
        reasons.append("solver_collapse")
    lost = d.visibility_fraction * len(c.xy) < p.min_visible
    cycle_bad = d.cycle_px > p.cycle_px
    swap = (d.reappearance_cycle_px > p.cycle_px) | (d.reappearance_px > 2 * p.reprojection_px)
    broken = lost | cycle_bad | swap
    if broken.mean() >= 0.5:
        reasons.append("occlusion_id_swap" if swap.mean() >= 0.5 else "track_cycle_failure")
    if zoom or shutter or not solver_ok or broken.mean() >= 0.5:
        tier = AdmissionTier.QUARANTINED
    floor = {
        AdmissionTier.METRIC_3D_ADMITTED: 0.0,
        AdmissionTier.RELATIVE_GEOMETRY_ONLY: 0.35,
        AdmissionTier.TRACKS_2D_ONLY: 0.7,
        AdmissionTier.QUARANTINED: 1.0,
    }
    uncertainty = max(
        floor[tier],
        float(broken.mean()),
        min(0.5, (bg or 0.0) / (2 * p.reprojection_px)),
        min(0.5, d.scale_drift or 0.0),
    )
    clip = Decision(tier, tuple(reasons), uncertainty)
    tracks = []
    for j in range(len(moving)):
        detail = list(reasons)
        level = tier
        if lost[j]:
            detail.append("insufficient_visibility")
        if cycle_bad[j]:
            detail.append("forward_backward_cycle")
        if swap[j] and "occlusion_id_swap" not in detail:
            detail.append("occlusion_id_swap")
        if broken[j]:
            level = AdmissionTier.QUARANTINED
        elif d.reprojection_px[j] > p.reprojection_px:
            detail.append("track_reprojection")
            if tier != AdmissionTier.QUARANTINED:
                level = AdmissionTier.TRACKS_2D_ONLY
        tracks.append(
            Decision(
                level,
                tuple(detail),
                max(
                    uncertainty,
                    floor[level],
                    float(1 - d.visibility_fraction[j]),
                    min(0.5, d.cycle_px[j] / (2 * p.cycle_px)),
                ),
            )
        )
    features = np.column_stack(
        [
            d.cycle_px / p.cycle_px,
            d.reprojection_px / p.reprojection_px,
            d.reappearance_px / p.reprojection_px,
            d.reappearance_cycle_px / p.cycle_px,
            1 - d.visibility_fraction,
            moving,
            np.tile(
                [
                    p.angle_deg / max(d.triangulation_deg, 1e-6),
                    p.baseline_ratio / max(d.baseline_to_depth, 1e-6),
                    (d.scale_drift if d.scale_drift is not None else 1) / p.scale_drift,
                    p.min_static / max(1, d.static_support),
                    d.foreground_fraction,
                    (bg if bg is not None else 100) / p.reprojection_px,
                    hijack,
                    d.focal_drift,
                    d.radius_correlation,
                    d.row_correlation,
                    d.column_correlation,
                    abs(d.angular_speed_correlation),
                    "unverified_scale" in reasons or "uncertain_scale" in reasons,
                ],
                (len(moving), 1),
            ),
        ]
    )
    # A local pose update can help moderate static residuals with enough
    # independent support. It cannot supply missing scale or recover identities.
    fit = ~moving & ~c.held_out & ~broken
    salvage = 0.0
    if (
        tier != AdmissionTier.QUARANTINED
        and not collapse
        and not severe_drift
        and fit.sum() >= p.min_static
        and d.static_support >= p.min_static
        and bg is not None
        and bg > 0.5 * p.reprojection_px
    ):
        score = bg / p.reprojection_px
        salvage = float(score * np.exp(-score / 3) * (1 - broken.mean()) * fit.mean())
    return Admission(clip, tuple(tracks), d, np.clip(features, 0, 20), salvage)


@dataclass(frozen=True)
class RiskScores:
    """Higher score means higher risk. NaN probabilities denote ranking only."""

    score: np.ndarray
    probability: np.ndarray
    fold: np.ndarray
    brier: float | None


def _logits(x, y, test):
    """L2-regularized logistic model. Standardization is strictly train-only."""
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / scale

    def objective(w):
        logit = z @ w[:-1] + w[-1]
        r = expit(logit) - y
        loss = np.logaddexp(0, logit).sum() - y @ logit + 0.5 * w[:-1] @ w[:-1]
        return loss, np.r_[z.T @ r + w[:-1], r.sum()]

    fit = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"logistic fit failed: {fit.message}")
    return ((test - mean) / scale) @ fit.x[:-1] + fit.x[-1]


def _group_folds(groups, folds):
    keys, idx = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(42).permutation(len(keys))
    return order[idx] % min(folds, len(keys))


def cross_fitted_risk(features, parents, labels=None, *, domains=None, folds=5) -> RiskScores:
    """Score rows with all siblings of a mother video outside its training folds.

    Use binary independent failure labels or NaN for unknown. Within each outer
    training split, use inner out-of-group logits for a Platt calibrator. Only
    publish probabilities when the target domain has both classes and enough
    labelled parents for this nested split. Unseen domains get pooled logistic
    ranks. Without training support, use the mean bounded diagnostic severity.
    """
    x = np.asarray(features, float)
    groups = np.asarray(parents)
    n = len(x)
    domain = np.zeros(n) if domains is None else np.asarray(domains)
    y = np.full(n, np.nan) if labels is None else np.asarray(labels, float)
    if x.ndim != 2 or not n or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected nonempty finite diagnostic rows")
    if any(a.shape != (n,) for a in (groups, domain, y)) or not isinstance(folds, int) or folds < 2:
        raise ValueError("invalid groups, domains, labels or fold count")
    if not (np.isnan(y) | (y == 0) | (y == 1)).all():
        raise ValueError("labels must be 0, 1 or NaN")
    fold = _group_folds(groups, folds)
    score = (x / (1 + abs(x))).mean(axis=1)
    probability = np.full(n, np.nan)
    labelled = np.isfinite(y)
    for k in np.unique(fold):
        pool = (fold != k) & labelled
        if np.unique(y[pool]).size < 2:
            continue
        for d in np.unique(domain[fold == k]):
            test = (fold == k) & (domain == d)
            train = pool & (domain == d)
            if np.unique(y[train]).size < 2 or len(np.unique(groups[train])) < 3:
                score[test] = expit(_logits(x[pool], y[pool], x[test]))
                continue
            xt, yt = x[train], y[train]
            logits = _logits(xt, yt, x[test])
            score[test] = expit(logits)
            inner = _group_folds(groups[train], folds)
            oof = np.empty(len(inner))
            for j in np.unique(inner):
                use = inner != j
                if np.unique(yt[use]).size < 2:
                    break
                oof[~use] = _logits(xt[use], yt[use], xt[~use])
            else:
                calibrated = expit(_logits(oof[:, None], yt, logits[:, None]))
                probability[test] = score[test] = calibrated
    valid = labelled & np.isfinite(probability)
    brier = float(np.mean((probability[valid] - y[valid]) ** 2)) if valid.any() else None
    return RiskScores(score, probability, fold, brier)


@dataclass(frozen=True)
class Refinement:
    """Retain both versions even when the held-out comparison rejects the candidate."""

    before: ClipEvidence
    candidate: ClipEvidence
    fit_tracks: tuple[int, ...]
    check_tracks: tuple[int, ...]
    before_px: float
    after_px: float
    accepted: bool

    @property
    def result(self) -> ClipEvidence:
        return self.candidate if self.accepted else self.before


def _snapshot(c):
    arrays = {name: v.copy() for name, v in vars(c).items() if isinstance(v, np.ndarray)}
    for value in arrays.values():
        value.setflags(write=False)
    return replace(c, **arrays)


def _pose_residual(v, pts, targets, r, center, depth, k):
    xyz = (pts - center - depth * v[3:]) @ r @ Rotation.from_rotvec(v[:3]).as_matrix()
    projected = xyz @ k.T
    xy = projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)
    return np.r_[(xy - targets).ravel(), v / 0.025]


def _refine(c, p):
    # Motion-only local BA. Freeze frame zero and all reconstructed landmarks.
    # Recompute the fit mask on training data alone. In particular the scale
    # of the translation prior never uses held-out landmarks.
    c = _snapshot(c)
    observed = _observed(c)
    static = ~(c.foreground & observed).any(axis=0)
    fit_frames = np.arange(len(c.xy)) > 0
    if c.check_frames is not None:
        fit_frames &= ~c.check_frames
    cycle = np.linalg.norm(c.returned_xy - c.xy[:1], axis=-1)
    rigid = _rigid(c)
    valid = observed & static & np.isfinite(rigid).all(-1) & (rigid[:, :, 2] > 0)
    train = valid & ~c.held_out & fit_frames[:, None] & (cycle <= p.cycle_px)
    test = valid & c.held_out & _checks(c)[:, None] & (cycle <= p.cycle_px)
    poses = c.camera_to_world.astype(float)
    delta = np.zeros((len(poses), 6))
    fitted = [0]
    used = np.zeros(len(c.held_out), bool)
    for i in np.flatnonzero(train.sum(1) >= p.min_static):
        ids = train[i]
        pts = c.world_points[0, ids].astype(float)
        targets = c.xy[i, ids]
        r = poses[i, :3, :3]
        center = poses[i, :3, 3]
        depth = np.median(((pts - center) @ r)[:, 2])
        k = c.intrinsics[i].astype(float)

        fit = least_squares(
            _pose_residual,
            np.zeros(6),
            args=(pts, targets, r, center, depth, k),
            bounds=(-0.15, 0.15),
            loss="soft_l1",
            f_scale=p.reprojection_px,
            max_nfev=40,
        )
        if fit.success:
            delta[i] = fit.x
            delta[i, 3:] *= depth
            fitted.append(i)
            used |= ids
    # Interpolate corrections through frames excluded by the caller.
    times = np.arange(len(poses)) if c.timestamps is None else c.timestamps
    for j in range(6):
        delta[:, j] = np.interp(times, times[fitted], delta[fitted, j])
    poses[:, :3, :3] = poses[:, :3, :3] @ Rotation.from_rotvec(delta[:, :3]).as_matrix()
    poses[:, :3, 3] += delta[:, 3:]
    local = _local(c.world_points, c.camera_to_world)
    points = np.einsum("tij,tnj->tni", poses[:, :3, :3], local) + poses[:, None, :3, 3]
    points[0] = c.world_points[0]
    candidate = _snapshot(replace(c, camera_to_world=poses, world_points=points))

    def errors(version):
        uv = _project(_rigid(version), version.intrinsics)
        return np.linalg.norm(uv[test] - c.xy[test], axis=-1)

    old, new = errors(c), errors(candidate)
    before = float(np.median(old))
    after = float(np.median(new)) if np.isfinite(new).all() else float("inf")
    # Fixed validation cohort. Losing a formerly projectable observation
    # rejects the update, as does worsening the tail or the admission tier.
    accept = (
        len(fitted) > 1
        and after < 0.98 * before
        and np.quantile(new, 0.9) <= np.quantile(old, 0.9)
        and list(AdmissionTier).index(assess_clip(candidate, p).clip.tier)
        <= list(AdmissionTier).index(assess_clip(c, p).clip.tier)
    )
    return Refinement(
        c,
        candidate,
        tuple(map(int, np.flatnonzero(used))),
        tuple(map(int, np.flatnonzero(test.any(0)))),
        before,
        after,
        bool(accept),
    )


def selective_refinement(
    clips: Iterable[ClipEvidence], *, fraction: float = 0.15, thresholds: Thresholds = Thresholds()
) -> dict[str, Refinement]:
    """Attempt at most floor(fraction * flagged clips) updates, counting rollbacks.

    A scale-only downgrade does not by itself merit a fit. A moderate static
    residual is an actionable flag even before the hard reprojection cutoff.
    No budget is spent on irrecoverable failures or zero-potential clips.
    """
    if not 0 <= fraction <= 0.15:
        raise ValueError("refinement fraction must be in [0, 0.15]")
    seen = set()
    flagged = 0
    queue = []
    for c in clips:
        if c.clip_id in seen:
            raise ValueError("clip IDs must be unique")
        seen.add(c.clip_id)
        a = assess_clip(c, thresholds)
        if a.salvage_potential or set(a.clip.reasons) - {"unverified_scale", "uncertain_scale"}:
            flagged += 1
        if a.salvage_potential > 0:
            queue.append((-a.salvage_potential, c.clip_id, c))
    return {key: _refine(c, thresholds) for _, key, c in sorted(queue)[: int(fraction * flagged)]}
