"""Metric sequence records. T_a_b maps column vectors from b into a.

World/ego/object axes are forward, left, up (XYZ). Camera axes are OpenCV
right, down, forward. All distances are metres and all times integer ns.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from functools import cache
from typing import Annotated, Any, Literal, TypeVar

import numpy as np
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    TypeAdapter,
)
from pydantic.dataclasses import dataclass
from typing_extensions import Self

_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
_T = TypeVar("_T", bound="_Record")


@cache
def _adapter(cls: type[_T]) -> TypeAdapter[_T]:
    return TypeAdapter(cls)


class _Record:
    def to_dict(self) -> dict[str, Any]:
        return _adapter(type(self)).dump_python(self, mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return _adapter(cls).validate_python(data)

    def to_jsonl(self) -> str:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )

    @classmethod
    def from_jsonl(cls, line: str) -> Self:
        return _adapter(cls).validate_json(line)


@dataclass(config=_CONFIG, frozen=True)
class RightsRecord(_Record):
    source_dataset: str
    upstream_url: str
    upstream_revision: str
    license_id: str
    attribution: str
    allowed_uses: tuple[str, ...]
    domain: Literal["public_cleanroom", "procedural_original", "private_restricted"]
    export_allowed: StrictBool

    def __post_init__(self):
        # Preserve incomplete lineage for auditing, but never export it.
        if (
            self.domain == "private_restricted"
            or not all(
                (
                    self.source_dataset,
                    self.upstream_url,
                    self.upstream_revision,
                    self.license_id,
                    self.attribution,
                    self.allowed_uses,
                    *self.allowed_uses,
                )
            )
            or self.license_id.lower() in {"unknown", "none", "noassertion"}
        ):
            object.__setattr__(self, "export_allowed", False)


def intersect_rights(records: Iterable[RightsRecord]) -> RightsRecord:
    """Keep every parent's attribution and only permissions common to all."""
    parents = list(dict.fromkeys(records))
    if not parents:
        raise ValueError("rights intersection requires at least one parent")
    if len(parents) == 1:
        return parents[0]
    uses = set.intersection(*(set(p.allowed_uses) for p in parents))
    domains = {p.domain for p in parents}

    def combine(field: str, separator: str = " | ") -> str:
        return separator.join(dict.fromkeys(getattr(p, field) for p in parents))

    return RightsRecord(
        source_dataset=combine("source_dataset"),
        upstream_url=combine("upstream_url"),
        upstream_revision=combine("upstream_revision"),
        license_id=combine("license_id", " AND "),
        attribution=combine("attribution"),
        allowed_uses=tuple(sorted(uses)),
        domain=(
            "private_restricted"
            if "private_restricted" in domains
            else "public_cleanroom"
            if "public_cleanroom" in domains
            else "procedural_original"
        ),
        export_allowed=bool(uses) and all(p.export_allowed for p in parents),
    )


def validate_se3_matrix(matrix, *, atol: float = 1e-5) -> bool:
    """Raise on non-rigid, reflected or non-finite homogeneous transforms."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError("expected a finite 4x4 transform")
    r = m[:3, :3]
    if (
        np.max(np.abs(m[3] - (0, 0, 0, 1))) >= atol
        or abs(np.linalg.det(r) - 1) >= atol
        or np.max(np.abs(r.T @ r - np.eye(3))) >= atol
    ):
        raise ValueError("transform must be right-handed SE(3)")
    return True


def _rigid(matrix):
    validate_se3_matrix(matrix)
    return matrix


_Row = tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]
Matrix4 = Annotated[tuple[_Row, _Row, _Row, _Row], AfterValidator(_rigid)]
_Positive = Annotated[StrictFloat, Field(gt=0)]
_Dimensions = tuple[_Positive, _Positive, _Positive]
_Name = Annotated[str, Field(min_length=1)]
_Count = Annotated[StrictInt, Field(ge=0)]
_Distance = Annotated[StrictFloat, Field(ge=0)]
_Anchor = Literal["bottom_center", "box_center"]
SCHEMA_VERSION = "1.1.0"


@dataclass(config=_CONFIG, frozen=True)
class AssetBinding(_Record):
    """Rigid local alignment at the declared anchor, after converting units to metres."""

    asset_ref: _Name
    revision: _Name
    representation: Literal["mesh", "proxy"]
    dimensions_m: _Dimensions
    forward_axis: Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    anchor_convention: _Anchor
    unit_scale: _Positive
    transform_4x4: Matrix4
    rights: RightsRecord


@dataclass(config=_CONFIG, frozen=True)
class SensorSample(_Record):
    sensor_id: _Name
    timestamp_ns: _Count
    clock_domain: _Name
    camera_model: Literal["pinhole", "ftheta"]
    width: Annotated[StrictInt, Field(gt=0)]
    height: Annotated[StrictInt, Field(gt=0)]
    intrinsics: dict[str, StrictFloat | tuple[StrictFloat, ...]]
    T_world_ego: Matrix4
    T_ego_sensor: Matrix4
    T_world_sensor: Matrix4

    def __post_init__(self):
        k = self.intrinsics
        if not all(isinstance(k.get(key), float) for key in ("fx", "fy", "cx", "cy")):
            raise ValueError("intrinsics require scalar fx, fy, cx, cy")
        if k["fx"] <= 0 or k["fy"] <= 0:
            raise ValueError("focal lengths must be positive")
        if self.camera_model == "pinhole":
            distortion = k.get("distortion", ())
            if (
                k.keys() - {"fx", "fy", "cx", "cy", "distortion"}
                or not isinstance(distortion, tuple)
                or len(distortion) not in (0, 4, 5, 8)
            ):
                raise ValueError("use OpenCV distortion [k1,k2,p1,p2[,k3[,k4,k5,k6]]]")
        if not np.allclose(
            np.matmul(self.T_world_ego, self.T_ego_sensor), self.T_world_sensor, atol=1e-5, rtol=0
        ):
            raise ValueError("inconsistent camera and ego poses")


@dataclass(config=_CONFIG, frozen=True)
class TrackState(_Record):
    track_id: _Name
    timestamp_ns: _Count
    category: _Name
    T_world_object: Matrix4
    lwh_m: _Dimensions
    origin_convention: _Anchor
    is_moving: StrictBool
    validity: StrictBool = True
    asset_ref: _Name | None = None


@dataclass(config=_CONFIG, frozen=True)
class SequenceRecord(_Record):
    """Flat samples ordered in time within each sensor/track stream.

    Every camera shares the same grid. Tracks may enter or leave the scene.
    Map elements carry local metric XYZ vertices, optionally grouped as polylines.
    """

    schema_version: Literal["1.1.0"]
    sequence_id: _Name
    parent_group: _Name
    split: _Name
    world_frame: Literal["local_flu"]
    time_base: _Name
    start_ns: _Count
    end_ns: _Count
    cameras: Annotated[tuple[SensorSample, ...], Field(min_length=1)]
    tracks: tuple[TrackState, ...]
    map_elements: tuple[dict[str, Any], ...]
    rights: RightsRecord
    lineage: dict[str, Any]

    def __post_init__(self):
        json.dumps((self.map_elements, self.lineage), allow_nan=False)
        for element in self.map_elements:
            vertices = np.asarray(element.get("vertices"), dtype=float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError("expected finite metric XYZ vertices")
        errors, _, _ = timeline_errors(self)
        if errors:
            raise ValueError(", ".join(errors))


def timeline_errors(seq: SequenceRecord) -> tuple[list[str], int, int]:
    """Check synchronized cameras and sparse track streams; also used by QC."""
    errors = []
    streams: dict[str, list[int]] = {}
    track_times: dict[str, list[int]] = {}
    for s in seq.cameras:
        streams.setdefault(s.sensor_id, []).append(s.timestamp_ns)
    for state in seq.tracks:
        track_times.setdefault(state.track_id, []).append(state.timestamp_ns)
    for sensor_id in seq.lineage.get("camera_ids", ()):
        streams.setdefault(sensor_id, [])
    times = sorted({s.timestamp_ns for s in seq.cameras})
    expected = set(times)
    if not times or (times[0], times[-1]) != (seq.start_ns, seq.end_ns):
        errors.append("invalid time bounds")
    if any(s.clock_domain != seq.time_base for s in seq.cameras):
        errors.append("clock domain mismatch")
    hz = seq.lineage.get("sample_hz")
    if hz is not None:
        if type(hz) is not int or not 0 < hz <= 10**9:
            raise ValueError("invalid sample_hz")
        # Use rounded absolute offsets, never accumulate fractional periods.
        count = seq.lineage.get("frame_count", len(times))
        if type(count) is not int or not 0 < count <= 1_000_000:
            raise ValueError("invalid frame_count")
        expected = {seq.start_ns + round(i * 1e9 / hz) for i in range(count)}
    missing = sum(len(expected - set(stream)) for stream in streams.values())
    if missing or expected != set(times) or any(s.timestamp_ns not in expected for s in seq.tracks):
        errors.append("unsynchronized or missing timestamps")
    all_streams = (*streams.values(), *track_times.values())
    duplicate = sum(len(ts) - len(set(ts)) for ts in all_streams)
    if duplicate:
        errors.append("duplicate sample keys")
    if any(ts != sorted(ts) for ts in all_streams):
        errors.append("non-monotonic timestamps")
    return errors, missing, duplicate


@dataclass(config=_CONFIG, frozen=True)
class InterventionPair(_Record):
    pair_id: _Name
    sequence_id: _Name
    parent_group: _Name
    target_track_id: _Name
    occluder_track_id: _Name
    camera_ids: Annotated[tuple[_Name, ...], Field(min_length=1)]
    window_timestamps_ns: Annotated[tuple[_Count, ...], Field(min_length=1)]
    base_binding: AssetBinding
    variant_binding: AssetBinding
    height_delta_m: Literal[0.4, 0.8]
    frozen_digest: Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
    status: _Name
    reject_reason: _Name | None
    rights: RightsRecord

    def __post_init__(self):
        if self.target_track_id == self.occluder_track_id:
            raise ValueError("occluder and target must differ")
        if tuple(sorted(set(self.window_timestamps_ns))) != self.window_timestamps_ns:
            raise ValueError("pair timestamps must increase strictly")
        if len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError("duplicate pair cameras")
        a, b = self.base_binding, self.variant_binding
        if (
            a.anchor_convention != b.anchor_convention
            or a.forward_axis != b.forward_axis
            or a.unit_scale != b.unit_scale
            or a.transform_4x4 != b.transform_4x4
            or a.dimensions_m[:2] != b.dimensions_m[:2]
            or not math.isclose(
                b.dimensions_m[2] - a.dimensions_m[2], self.height_delta_m, abs_tol=1e-8
            )
        ):
            raise ValueError("variant must change only box height by height_delta_m")
        if (self.status == "rejected") != bool(self.reject_reason):
            raise ValueError("a rejection must carry a reason")
        if (
            self.rights.export_allowed
            and not intersect_rights([self.rights, a.rights, b.rights]).export_allowed
        ):
            raise ValueError("pair cannot grant export rights denied by its assets")


@dataclass(config=_CONFIG, frozen=True)
class FrameBundle(_Record):
    sequence_id: _Name
    pair_id: _Name
    variant: Literal["A", "B", "AA", "color_ctrl"]
    timestamp_ns: _Count
    camera_id: _Name
    rgb_path: _Name
    z_depth_path: _Name
    instance_id_path: _Name
    visible_mask_path: _Name
    amodal_mask_path: _Name
    visible_area_px: _Count
    amodal_area_px: _Count
    visibility_ratio: Annotated[StrictFloat, Field(ge=0, le=1)]
    truncated: StrictBool

    def __post_init__(self):
        expected = self.visible_area_px / self.amodal_area_px if self.amodal_area_px else 0
        if self.visible_area_px > self.amodal_area_px or not math.isclose(
            self.visibility_ratio, expected, abs_tol=1e-6
        ):
            raise ValueError("visibility ratio disagrees with mask areas")


@dataclass(config=_CONFIG, frozen=True)
class SequenceQC(_Record):
    passed: StrictBool
    max_rot_det_err: _Distance = 0.0
    max_pose_drift_m: _Distance = 0.0
    missing_frames: _Count = 0
    duplicate_keys: _Count = 0
    ground_residual_p95_m: _Distance | None = None
    projection_err_p95_px: _Distance | None = None
    collision_count: _Count | None = None
    errors: tuple[_Name, ...] = ()

    def __post_init__(self):
        if self.passed and (
            self.errors
            or self.missing_frames
            or self.duplicate_keys
            or self.max_rot_det_err >= 1e-5
        ):
            raise ValueError("a passing audit cannot contain failures")


_BOX_SIGNS = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])


def project_box_corners_opencv(
    track: TrackState,
    camera: SensorSample,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (8x2 pixel coordinates, 8 optical-axis depths in metres).

    Bottom-face corners precede top-face corners. Points on/behind the focal
    plane have NaN pixels; callers must test depth before computing bounds.
    """
    if camera.camera_model != "pinhole":
        raise ValueError("OpenCV projection requires pinhole calibration")
    if track.timestamp_ns != camera.timestamp_ns:
        raise ValueError("unsynchronized projection")
    corners = _BOX_SIGNS * np.asarray(track.lwh_m) * 0.5
    if track.origin_convention == "bottom_center":
        corners[:, 2] += track.lwh_m[2] * 0.5
    obj = np.asarray(track.T_world_object)
    sensor = np.asarray(camera.T_world_sensor)
    xyz = (corners @ obj[:3, :3].T + (obj[:3, 3] - sensor[:3, 3])) @ sensor[:3, :3]
    z = xyz[:, 2]
    x, y = (xyz[:, :2] / np.where(z > 0, z, np.nan)[:, None]).T
    k = camera.intrinsics
    if coeffs := k.get("distortion"):
        k1, k2, p1, p2, k3, k4, k5, k6 = coeffs + (0,) * (8 - len(coeffs))
        r2 = x * x + y * y
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        x, y = (
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y),
        )
    return np.column_stack((k["fx"] * x + k["cx"], k["fy"] * y + k["cy"])), z
