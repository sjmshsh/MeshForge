"""Shared typed data contracts for MeshForge operators and recipes.

All operators consume and produce AssetRecord instances so independent modules
(audit, L1 repair, L2 agentic salvage, fused Blender render pool, local VLM
annotation, alignment/dedup, scoring, and gap-driven PCG synthesis) compose
cleanly through declarative YAML recipes.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_serializer


class AssetSource(str, Enum):
    REAL_RAW = "real_raw"
    REAL_SALVAGED = "real_salvaged"
    GAP_SYNTH = "gap_synth"
    GEN3D_BOOTSTRAP = "gen3d_bootstrap"
    AGENT_PCG = "agent_pcg"


class SalvageTier(str, Enum):
    PASS_CLEAN = "pass_clean"          # L0 passed as-is
    L1_FIXED = "l1_fixed"              # Fixed deterministically preserving UVs/textures
    L2_AGENT_QUEUE = "l2_agent_queue"  # Gray-zone semantic defect -> route to Coding Agent
    L2_SALVAGED = "l2_salvaged"        # Rescued by L2 Agentic visual repair loop
    DISCARDED = "discarded"            # Irrecoverable geometry/corrupt file


class AuditReport(BaseModel):
    loadable: bool = True
    error: str | None = None
    vertex_count: int = 0
    face_count: int = 0
    component_count: int = 0
    tiny_island_ratio: float = 0.0
    is_watertight: bool = False
    non_manifold_edge_ratio: float = 0.0
    degenerate_face_ratio: float = 0.0
    flipped_normal_ratio: float = 0.0
    self_intersection_ratio: float = 0.0
    has_uv: bool = False
    has_textures: bool = False
    material_count: int = 0
    bbox_extents: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    aspect_ratio_max: float = 1.0
    ground_offset_z: float = 0.0
    defects: list[str] = Field(default_factory=list)
    recommended_tier: SalvageTier = SalvageTier.PASS_CLEAN
    audit_time_sec: float = 0.0


class RepairResult(BaseModel):
    tier_applied: SalvageTier = SalvageTier.PASS_CLEAN
    repaired_mesh_path: str | None = None
    textures_preserved: bool = True
    actions: list[str] = Field(default_factory=list)
    pre_audit: AuditReport | None = None
    post_audit: AuditReport | None = None
    salvage_success: bool = False
    patch_script_path: str | None = None
    repair_time_sec: float = 0.0
    agent_tokens_used: int = 0


class RenderBundle(BaseModel):
    output_dir: str
    num_views: int = 0
    resolution: list[int] = Field(default_factory=lambda: [512, 512])
    rgb_paths: list[str] = Field(default_factory=list)
    depth_paths: list[str] = Field(default_factory=list)
    normal_paths: list[str] = Field(default_factory=list)
    mask_paths: list[str] = Field(default_factory=list)
    contact_sheet_path: str | None = None
    cameras_json_path: str | None = None
    render_time_sec: float = 0.0
    fused_in_process: bool = False
    backend: str = "OPTIX"


class AnnotationRecord(BaseModel):
    short_caption: str = ""
    detailed_caption: str = ""
    category: str = "unknown"
    parts: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    style_tags: list[str] = Field(default_factory=list)
    orientation_ok: bool = True
    orientation_fix_hint: str | None = None
    has_clutter_or_floor: bool = False
    model_name: str = ""
    annotate_time_sec: float = 0.0


class AlignmentMetrics(BaseModel):
    clip_text_image_mean: float = 0.0
    clip_text_image_min: float = 0.0
    dinov2_multiview_consistency: float = 0.0
    embedding_path: str | None = None
    is_duplicate: bool = False
    duplicate_of: str | None = None


class QualityScore(BaseModel):
    geometry_score: float = 0.0
    texture_material_score: float = 0.0
    aesthetic_render_score: float = 0.0
    alignment_score: float = 0.0
    overall_score: float = 0.0
    accepted: bool = False
    reject_reasons: list[str] = Field(default_factory=list)
    difficulty_bucket: str = "medium"


class AssetRecord(BaseModel):
    asset_id: str
    mesh_path: str
    source: AssetSource = AssetSource.REAL_RAW
    license: str | None = None
    tags: list[str] = Field(default_factory=list)
    audit: AuditReport | None = None
    repair: RepairResult | None = None
    render: RenderBundle | None = None
    annotation: AnnotationRecord | None = None
    alignment: AlignmentMetrics | None = None
    score: QualityScore | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    source_format: str = "glb"
    dataset_source: str = "unknown"
    category_hint: str | None = None
    file_bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = None
    watertight_bake: dict[str, Any] = Field(default_factory=dict)
    part_segmentation: dict[str, Any] = Field(default_factory=dict)
    trimodal_scores: dict[str, Any] = Field(default_factory=dict)
    aesthetic_score: float | None = None
    repr_paths: dict[str, str] = Field(default_factory=dict)
    sim2real_tier: str | None = None
    mining_round: int = 0
    lineage_parent_id: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info):
        data = handler(self)
        if info.mode == "json" and not (info.context or {}).get("include_defaults"):
            # The v0 shard merger infers Arrow structs from JSON. An empty
            # struct has no Parquet representation. Defaults restore these.
            for key in ("watertight_bake", "part_segmentation", "trimodal_scores", "repr_paths"):
                if data.get(key) == {}:
                    del data[key]
        return data

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record, including the v1 defaults."""
        return self.model_dump(mode="json", context={"include_defaults": True})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssetRecord:
        return cls.model_validate(data)
