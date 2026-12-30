"""MeshForge operators. Resolve v1 registrations on demand, without model runtimes."""

from importlib import import_module

# Import the lightweight operator modules to execute their registration decorators.
from meshforge.ops import (  # noqa: F401
    align_dedup,
    annotate,
    audit,
    gap_synth,
    l2_salvage,
    render_pool,
    repair,
    score,
)
from meshforge.ops.base import BaseOp, register_op
from meshforge.ops.base import get_op_cls as _resolve
from meshforge.ops.base import list_ops as _registered


def _load_v1() -> None:
    # Geometry itself imports this package while defining its pool.
    import_module("meshforge.ops.gbuffer_render")
    import_module("meshforge.annotate")


def get_op_cls(name: str) -> type[BaseOp]:
    _load_v1()
    return _resolve(name)


def list_ops() -> list[str]:
    _load_v1()
    return _registered()


__all__ = ["BaseOp", "get_op_cls", "list_ops", "register_op"]
