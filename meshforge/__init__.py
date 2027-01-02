"""MeshForge 3D data curation and 4D counterfactual replay."""

from importlib import import_module

from meshforge.contracts import AssetRecord, AssetSource, SalvageTier

__version__ = "1.5.0"
__all__ = [
    "AssetRecord",
    "AssetSource",
    "SalvageTier",
    "ad_closedloop",
    "ad_cornercase",
    "ad_gs",
    "ad_worldmodel",
    "annotate",
    "coding_ops",
    "geometry",
    "parametric",
    "streaming",
    "synth",
]


def __getattr__(name: str):
    if name in {
        "ad_closedloop",
        "ad_cornercase",
        "ad_gs",
        "ad_worldmodel",
        "geometry",
        "annotate",
        "synth",
        "lakehouse",
        "curation",
        "coding_ops",
        "parametric",
        "streaming",
    }:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
