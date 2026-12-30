"""MeshForge 3D operators package."""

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
from meshforge.ops.base import BaseOp, get_op_cls, list_ops, register_op

__all__ = ["BaseOp", "get_op_cls", "list_ops", "register_op"]
