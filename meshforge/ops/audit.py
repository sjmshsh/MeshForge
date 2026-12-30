"""L0 geometry and material inspection for glTF assets."""

from __future__ import annotations

from meshforge.contracts import AssetRecord, AuditReport
from meshforge.ops.base import BaseOp, register_op


@register_op("mesh_audit")
class MeshAuditOp(BaseOp):
    """Inspect an asset with the same rules used by the fused Blender worker."""

    supports_blender_fusion = True

    def process(self, record: AssetRecord) -> AssetRecord:
        from meshforge.ops.render_pool import run_blender_job

        result = run_blender_job(record, self.config, mode="audit")
        return record.model_copy(update={"audit": AuditReport.model_validate(result["audit"])})
