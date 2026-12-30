"""Batched captioning, part labels and multi-encoder quality gates."""

from __future__ import annotations

import time

from meshforge.annotate import AestheticOp, HierarchicalVLMOp, PartSegmentOp, TriModalOp
from meshforge.contracts import AlignmentMetrics, AssetRecord, AssetSource, SalvageTier
from meshforge.ops.annotate import VLMAnnotateOp
from meshforge.ops.score import QualityScoreOp


def enforce_repair_gate(record):
    """Check the actual post-audit too, including on older stage outputs."""
    unresolved = {SalvageTier.DISCARDED, SalvageTier.L2_AGENT_QUEUE}
    audit = (record.repair.post_audit if record.repair else None) or record.audit
    if (record.repair and record.repair.tier_applied in unresolved) or (
        audit and (not audit.loadable or audit.recommended_tier in unresolved)
    ):
        if "unresolved_repair" not in record.score.reject_reasons:
            record.score.reject_reasons.append("unresolved_repair")
        record.score.accepted = False
    return record


def score_record(record, options):
    """Preserve independently measured bootstrap failures through final scoring."""
    scores = record.trimodal_scores
    record.alignment = AlignmentMetrics(
        clip_text_image_mean=scores["score_image_text_siglip"],
        clip_text_image_min=scores["min_image_text_siglip"],
        dinov2_multiview_consistency=scores["multiview_dino_consistency"],
        embedding_path=scores["embedding_dino_path"],
    )
    QualityScoreOp(min_overall_score=options.get("min_quality", 0.65)).process(record)
    reasons = record.score.reject_reasons
    if record.source == AssetSource.GEN3D_BOOTSTRAP:
        stage = record.extra["stages"]["after"]
        if not stage["accepted"]:
            reasons.extend(stage["reasons"] or ["bootstrap_gate"])
    if record.source == AssetSource.AGENT_PCG and record.extra["best_score"] < options.get(
        "min_judge", 6
    ):
        reasons.append("low_judge_score")
    if scores["trimodal_harmonic"] < options.get("min_trimodal", 0.15):
        reasons.append("weak_trimodal_alignment")
    if record.aesthetic_score < options.get("min_pickscore", 0.20):
        reasons.append("low_pickscore")
    record.score.accepted = not reasons
    return enforce_repair_gate(record)


class AnnotationProcessor:
    """Prefetch captions within this rank, keeping per-asset failure checkpoints.

    The processor is spawned inside the fault-tolerant runner. A batch failure
    retries each input individually, so one malformed VLM reply never prevents
    other records from progressing. No future input is marked done in advance.
    """

    def __init__(self, records: list[AssetRecord], options: dict, *, parts=False):
        self.records = records
        self.index = {r.asset_id: i for i, r in enumerate(records)}
        self.options = options
        self.parts = parts
        self.segment_only = bool(parts and options.get("segment_only"))
        self.labels_only = bool(parts and options.get("labels_only"))
        if self.segment_only and self.labels_only:
            raise ValueError("choose just one part stage")
        self.pending = {}
        self.size = int(options.get("batch_size", 4))
        if self.size < 1:
            raise ValueError("batch size must be positive")
        self.initialized = False

    def _load(self):
        folder = self.options["output_dir"]
        settings = dict(self.options.get("vlm", {}), batch_size=self.size)
        if self.parts:
            if not self.labels_only:
                self.segment = PartSegmentOp(**self.options["segment"], output_dir=folder)
            if not self.segment_only:
                self.caption = HierarchicalVLMOp(**settings)
        else:
            self.caption = VLMAnnotateOp(backend="transformers", **settings)
            self.preference = AestheticOp(**self.options["pickscore"])
            self.trimodal = TriModalOp(**self.options["trimodal"], output_dir=folder)
        self.initialized = True

    def _prefetch(self, row):
        start = time.perf_counter()
        offset = self.index[row.asset_id]
        group = self.records[offset : offset + self.size]
        batch = [item.model_copy(deep=True) for item in group]
        if self.parts and not self.labels_only:
            for item in batch:
                self.segment.process(item)
        self.caption.process_batch(batch)
        elapsed = time.perf_counter() - start
        for item in batch:
            key = "parts_batch" if self.parts else "caption_batch"
            item.extra[key] = {"seconds": elapsed, "size": len(batch)}
            self.pending[item.asset_id] = item

    def __call__(self, row):
        if not self.initialized:
            self._load()
        if self.segment_only:
            return self.segment.process(row)
        if row.asset_id not in self.pending:
            try:
                self._prefetch(row)
            except (RuntimeError, ValueError, OSError):
                # Retry this asset only. Other batch members have no checkpoint yet.
                if self.parts and not self.labels_only:
                    self.segment.process(row)
                self.pending[row.asset_id] = self.caption.process(row)
        result = self.pending.pop(row.asset_id)
        if self.parts:
            return result
        start = time.perf_counter()
        self.preference.process(result)
        self.trimodal.process(result)
        result.extra["alignment_seconds"] = time.perf_counter() - start
        return score_record(result, self.options.get("gate", {}))
