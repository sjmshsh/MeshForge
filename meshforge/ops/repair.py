"""L1 texture-preserving deterministic glTF repair."""

from __future__ import annotations

from meshforge.contracts import AssetRecord, RepairResult
from meshforge.ops.base import BaseOp, register_op


@register_op("mesh_repair_l1")
class MeshRepairL1Op(BaseOp):
    """Repair an asset and retain the L0 audit alongside the repair result."""

    supports_blender_fusion = True

    def process(self, record: AssetRecord) -> AssetRecord:
        from meshforge.ops.render_pool import run_blender_job

        result = run_blender_job(record, self.config, mode="repair")
        repair = RepairResult.model_validate(result["repair"])
        return record.model_copy(update={"audit": repair.post_audit, "repair": repair})
