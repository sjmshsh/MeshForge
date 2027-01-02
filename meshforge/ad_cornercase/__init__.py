"""Parametric road hazards, metric injection and multi-view conditioning."""

from .generator import (
    DOOR_ID,
    FAMILIES,
    HAZARD_CLASS,
    HAZARD_ID,
    LOAD_ID,
    CornerCaseRenderer,
    Hazard,
    HazardFrame,
    Injection,
    build_hazard,
    export_conditioning,
    in_frustum,
    inject_cornercase_into_sequence,
    layout_conditioning,
    occupancy_3d,
)

__all__ = [
    "DOOR_ID",
    "FAMILIES",
    "HAZARD_CLASS",
    "HAZARD_ID",
    "LOAD_ID",
    "CornerCaseRenderer",
    "Hazard",
    "HazardFrame",
    "Injection",
    "build_hazard",
    "export_conditioning",
    "in_frustum",
    "inject_cornercase_into_sequence",
    "layout_conditioning",
    "occupancy_3d",
]
