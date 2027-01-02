"""Dynamic asset curation, judge calibration, physics scenes and recipe studies."""

from importlib import import_module

from . import asset_pipeline, scene_factory
from .asset_pipeline import (
    Dynamic4DAsset,
    Dynamic4DAudit,
    Dynamic4DBundle,
    audit_dynamic_4d_asset,
    clean_dynamic_4d_asset,
    export_dynamic_4d_bundle,
    load_animated_glb,
)
from .scene_factory import Scene4DSpec, build_scene, export_scene, simulate_scene, verify_scene

__all__ = [
    "Dynamic4DAsset",
    "Dynamic4DAudit",
    "Dynamic4DBundle",
    "Scene4DSpec",
    "asset_pipeline",
    "audit_dynamic_4d_asset",
    "build_scene",
    "clean_dynamic_4d_asset",
    "downstream_recipe_4d",
    "export_dynamic_4d_bundle",
    "export_scene",
    "load_animated_glb",
    "meta_eval_4d",
    "scene_factory",
    "simulate_scene",
    "verify_scene",
]


def __getattr__(name: str):
    # Keep both standalone study entry points usable with python -m.
    if name in {"meta_eval_4d", "downstream_recipe_4d"}:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
