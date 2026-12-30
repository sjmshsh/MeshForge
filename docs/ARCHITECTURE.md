# MeshForge architecture

> How a YAML recipe turns source meshes into audited, rendered, and traceable 3D data.

## Execution model

The unit of work is an [`AssetRecord`](../meshforge/contracts.py). Its stable asset ID
ties together the source and license, audit reports, repair result, render bundle,
annotation, alignment metrics, and final quality score. The render bundle records
camera metadata and per-view RGB, depth, normals, and masks when enabled.

```mermaid
flowchart TD
    A[AssetRecord manifest and YAML recipe] --> B[L0 geometry and material audit]
    B -->|Clean| D[Multiview render]
    B -->|Repairable or ambiguous| C[L1 texture-preserving repair]
    B -->|Irrecoverable| X[Rejected record]
    C -->|Usable mesh| D
    C -->|Irrecoverable after repair| X
    D --> E[Visual annotation and alignment]
    E -->|Unresolved semantic defect| F[L2 visual repair and verification]
    E -->|No L2 route| G[Quality scoring]
    F --> G
    G --> H[Gap analysis and gated PCG synthesis]
    G --> I[Local reports and public release export]
    H --> I
```

[`FusionPlanner`](../meshforge/recipe.py) groups adjacent, enabled operators that
declare Blender fusion support. The planner preserves declared stage order and
validates dependencies. The runner batches records by stage and atomically
checkpoints after a whole stage completes. A resume requires a matching recipe,
inputs, and runtime configuration. [Shard launch](../meshforge/cluster.py) can
partition a manifest across workers and aggregate their reports. Deduplication
performed within an individual shard only sees that shard's candidates.

## Blender process reuse and fusion

| Layer | What happens |
| --- | --- |
| Scheduling | The planner checks whether the built-in audit, L1 repair, and render configurations can run together. Compatible groups dispatch through the fused render operator. |
| Process | The render pool assigns a long-lived headless Blender process to each worker slot. Each process handles one request at a time. GPU slots select the device by PCI bus ID for CUDA or OptiX. |
| Asset | One import supplies geometry for the audit, texture-aware repair, and multiview render. The worker resets scene state between assets. Separate stages can still run with their individual settings when fusion is incompatible. |
| Failure | The pool recycles failed or timed-out processes. The recipe persists completed stages so a failed stage can be rerun from its input checkpoint. |

For the process-reuse benchmark, pair the fused pool with `cold_start: true` on
the same render operator. That setting closes the Blender process after each
asset. Use the same asset manifest, worker and GPU counts, camera settings,
render passes, resolution, and samples in both runs. The throughput figure
reports completed assets per wall-clock hour and computes speedup from the two
rates. The worker lifecycle and Blender code live in
[`render_pool.py`](../meshforge/ops/render_pool.py) and
[`_blender_fused_worker.py`](../meshforge/ops/_blender_fused_worker.py).

## L0 → L1 → L2 routing

| Stage | Evidence and state transition |
| --- | --- |
| **L0 audit** | Loadability, topology, disconnected islands, UVs, textures, and material probes drive the recommendation. Usable meshes can start at `pass_clean`. Irrecoverable inputs are marked `discarded`, and repairable inputs proceed to L1. |
| **L1 deterministic repair** | Repairs may remove tiny components or degenerate faces, normalize geometry, and generate UVs when missing. A post-audit checks the result. Successful repairs retain existing UV/material assignments where possible and record `l1_fixed`. Recoverable semantic defects can enter `l2_agent_queue`. |
| **L2 visual repair** | Signals from the audit and rendered views can route wrong orientation, floor clutter, missing materials, or floating parts to a bounded patch loop. The agent proposes structured edits. Rendering and geometry checks assess the edited result against the original, followed by a visual verdict when a judge is configured. A verified patch becomes `l2_salvaged` and carries a before/after sheet. |
| **Quality and gaps** | The quality stage combines geometry, texture/material, rendered appearance and alignment signals. The gap analyzer counts accepted assets across category, complexity, and material bins. Gap-Synth adds accepted PCG variants after structural and visual checks. |

L2 replaces the render bundle on a successful patch and clears the previous
score. If alignment ran earlier, its metrics still refer to the original render,
as recorded in the L2 trace. A recipe can run alignment again after L2 if it
needs updated post-repair metrics. See
[`l2_salvage.py`](../meshforge/ops/l2_salvage.py).

## Related systems

| Project | Published focus | MeshForge scope in the same area |
| --- | --- | --- |
| Data-Juicer | Declarative operators and scalable processing for multimodal datasets. [Documentation](https://datajuicer.github.io/data-juicer/en/main/index.html) | Applies the recipe pattern to 3D assets, with a shared mesh record and Blender process reuse. |
| TRELLIS | 3D generation from text or images using structured latents, with a data preparation toolkit. [Project](https://microsoft.github.io/TRELLIS/) | Prepares mesh and multiview training data with repair, annotation, and scoring stages. |
| MeshProcess | Mesh preprocessing for grasp pipelines, including processing example assets and rendering partial point clouds. [Repository](https://github.com/JYChen18/MeshProcess) | Curates general textured assets and records UV/material preservation and visual repair outcomes. |
| Objaverse++ | Objaverse subset curated with human-labeled quality and appearance attributes and a learned annotator. [Paper](https://arxiv.org/abs/2504.07334) | Routes individual assets through geometry checks, repair, and render-based quality decisions. |
| 3DCodeVerse | Executable 3D program corpus and coding harness with geometric and visual feedback. [Project](https://3dcodeverse.com/) | Repairs existing meshes through a constrained patch interface and uses measured dataset gaps to target PCG. |

## 4D roadmap

1. Define a sequence record with timestamps, camera trajectories, object identity,
   transforms, and frame-level render references. Keep single-frame records
   compatible with the existing pipeline.
2. Extend L0 to check missing frames, transform discontinuities, and topology
   changes. Extend L1 to normalize time and coordinates consistently across frames.
   Evaluate L2 edits across keyframes and check their temporal continuity.
3. Reuse an imported scene across camera trajectories and timestamps. Record
   sequence throughput, temporal failure rates, and geometry consistency.
4. Extend the gap analyzer to motion type and duration, evaluate synthetic
   sequences on a held-out split, and include sequence-level provenance in export.

## Release boundary

Use [the Hugging Face exporter](../meshforge/data/hf_export.py) on the final
asset manifest and an approved render directory. Its Parquet image fields
embed cleaned PNG bytes and use release-relative identifiers. The dataset card
and preview ZIP carry source credit and per-asset license metadata. See the
[quickstart](QUICKSTART.md#导出-hugging-face-数据集) for the export command and
[metric inputs](QUICKSTART.md#生成发布图表) for the chart contract.
