"""Base operator protocol and registry (Data-Juicer inspired declarative ops for 3D)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from meshforge.contracts import AssetRecord

_OP_REGISTRY: dict[str, type[BaseOp]] = {}


def register_op(name: str) -> Callable[[type[BaseOp]], type[BaseOp]]:
    def decorator(cls: type[BaseOp]) -> type[BaseOp]:
        cls.op_name = name
        _OP_REGISTRY[name] = cls
        return cls

    return decorator


def get_op_cls(name: str) -> type[BaseOp]:
    if name not in _OP_REGISTRY:
        raise KeyError(f"Unknown MeshForge operator '{name}'. Registered: {sorted(_OP_REGISTRY)}")
    return _OP_REGISTRY[name]


def list_ops() -> list[str]:
    return sorted(_OP_REGISTRY.keys())


class BaseOp(ABC):
    """Base class for all MeshForge 3D data operators."""

    op_name: str = "base_op"
    supports_blender_fusion: bool = False

    def __init__(self, **config: Any) -> None:
        self.config = config

    @abstractmethod
    def process(self, record: AssetRecord) -> AssetRecord:
        """Transform or enrich a single AssetRecord."""

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        """Default batch execution; subclasses may override for GPU/vLLM/Blender batching."""
        return [self.process(r) for r in records]
