"""MeshForge 3D and 4D data curation, simulation and evaluation."""

from importlib import import_module

from meshforge.contracts import AssetRecord, AssetSource, SalvageTier

__version__ = "2.1.0"
__all__ = [
    "AssetRecord",
    "AssetSource",
    "SalvageTier",
    "ad_closedloop",
    "ad_cornercase",
    "ad_gs",
    "ad_worldmodel",
    "annotate",
    "calibration",
    "coding_ops",
    "collapse",
    "dynamic4d",
    "geometry",
    "governance",
    "parametric",
    "streaming",
    "synth",
    "wild4d",
]


def __getattr__(name: str):
    if name in {
        "ad_closedloop",
        "ad_cornercase",
        "ad_gs",
        "ad_worldmodel",
        "geometry",
        "annotate",
        "calibration",
        "collapse",
        "governance",
        "wild4d",
        "synth",
        "lakehouse",
        "curation",
        "coding_ops",
        "dynamic4d",
        "parametric",
        "streaming",
    }:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
