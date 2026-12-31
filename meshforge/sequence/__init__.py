"""Typed metric sequences, public CDD geometry and original driving fixtures."""

from .cdd_adapter import (
    audit_sequence,
    fetch_cdd_public_subset,
    ingest_cdd_clip,
    mine_occlusion_pairs,
    normalize_sequence,
)
from .contracts import (
    AssetBinding,
    FrameBundle,
    InterventionPair,
    RightsRecord,
    SensorSample,
    SequenceQC,
    SequenceRecord,
    TrackState,
    intersect_rights,
    project_box_corners_opencv,
    validate_se3_matrix,
)
from .fixtures import (
    fixture_adjacent_lane_merge,
    fixture_gentle_curve,
    fixture_straight_overtake,
    generate_fixtures,
    inject_axis_flip,
    inject_scale_error,
    inject_timestamp_shift,
)

__all__ = [
    "AssetBinding",
    "FrameBundle",
    "InterventionPair",
    "RightsRecord",
    "SensorSample",
    "SequenceQC",
    "SequenceRecord",
    "TrackState",
    "audit_sequence",
    "fetch_cdd_public_subset",
    "fixture_adjacent_lane_merge",
    "fixture_gentle_curve",
    "fixture_straight_overtake",
    "generate_fixtures",
    "ingest_cdd_clip",
    "inject_axis_flip",
    "inject_scale_error",
    "inject_timestamp_shift",
    "intersect_rights",
    "mine_occlusion_pairs",
    "normalize_sequence",
    "project_box_corners_opencv",
    "validate_se3_matrix",
]
