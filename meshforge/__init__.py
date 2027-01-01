"""MeshForge 3D data curation and 4D counterfactual replay."""

from importlib import import_module

from meshforge.contracts import AssetRecord, AssetSource, SalvageTier

__version__ = "1.3.0"
__all__ = ["AssetRecord", "AssetSource", "SalvageTier", "annotate", "geometry", "streaming", "synth"]


def __getattr__(name: str):
    if name in {"geometry", "annotate", "synth", "lakehouse", "curation", "streaming"}:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
