"""Experimental, unregistered deterministic repair candidates and shadow evaluation.

Example with a trusted audit sidecar and an injected completion backend::

    with FailureClusterMiner() as miner:
        miner.ingest(manifest, audits=audits, quarantine=dead_letters)
        cluster = next(c for c in miner.clusters(minimum=100)
                       if c.verified and c.population == "real")
        split = miner.split(cluster)
    spec = synthesize_operator(split, backend)
    candidate = SynthesizedOperator(spec, output_dir)
    expert = SynthesizedOperator(reference_operator(cluster.key), output_dir)
    comparison = [evaluate_cohort(op, split, by_asset_id) for op in (candidate, expert)]

Supply near_duplicate_group in extra even for checked singletons. For replay,
bind trusted operator_evidence to the effective source_sha256. Normals need
solid_single_sided. A texture repair needs unique_source_binding, texture_sha256
and source_texcoord. Axis repair uses axis_provenance and a 3x3 axis_correction.
Shell removal needs remove_component (zero-based, in first-face order) and
duplicate_export or nonfunctional_debris. Missing evidence never licenses a guess.
The development set is available separately for freezing rules before replay.
"""

from .cluster_miner import (
    Cluster,
    ClusterKey,
    ClusterSplit,
    FailureClusterMiner,
    Sample,
    iter_records,
)
from .operator_synth import (
    MockBackend,
    SynthesizedOperator,
    SynthesizedOperatorSpec,
    cost_ledger,
    evaluate_cohort,
    local_qwen_backend,
    openai_backend,
    reference_operator,
    synthesize_operator,
)

__all__ = [
    "Cluster",
    "ClusterKey",
    "ClusterSplit",
    "FailureClusterMiner",
    "MockBackend",
    "Sample",
    "SynthesizedOperator",
    "SynthesizedOperatorSpec",
    "cost_ledger",
    "evaluate_cohort",
    "iter_records",
    "local_qwen_backend",
    "openai_backend",
    "reference_operator",
    "synthesize_operator",
]
