"""Import this package to register Layer 4 operators. Torch models load on demand."""

from meshforge.annotate.aesthetic import AestheticOp
from meshforge.annotate.hierarchical_vlm import HierarchicalVLMOp, parse_hierarchical_annotation
from meshforge.annotate.part_segment import PartSegmentOp, rasterize_faces
from meshforge.annotate.trimodal import (
    TriModalOp,
    alignment_scores,
    cluster_near_duplicates,
    sample_colored_points,
)

__all__ = [
    "AestheticOp",
    "HierarchicalVLMOp",
    "PartSegmentOp",
    "TriModalOp",
    "alignment_scores",
    "cluster_near_duplicates",
    "parse_hierarchical_annotation",
    "rasterize_faces",
    "sample_colored_points",
]
