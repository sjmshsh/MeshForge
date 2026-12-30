# MeshForge v1.0 architecture

An [`AssetRecord`](../meshforge/contracts.py) is the unit of work. A source may yield several mesh versions. A production release chooses one version for rendering, retains its lineage and records a separate decision about whether the result can enter training.

```mermaid
flowchart TD
    A["1 · Acquisition<br/>Manifest, attribution, digests"] --> B["2 · Geometry<br/>L0 audit, L1A repair, L1B candidate"]
    B --> C["3 · Rendering and representations<br/>Views, cameras, points, SDF, voxels"]
    C --> D["4 · Multimodal curation<br/>Parts, captions, alignment, decisions"]
    D -->|Coverage gaps or unresolved defects| E["5 · Synthesis and editing<br/>Gen3D, PCG, L2, simulation"]
    E -->|Candidate mesh| B
    D -->|Global deduplication| F["6 · Publication and evaluation<br/>Snapshots, splits, probes"]
    F -. Validation errors only .-> E
```

These are six responsibilities. The repair levels L0, L1A, L1B and L2 are decisions within the workflow. The graph describes possible routes. The operator or scheduler explicitly launches each branch and merge.

## 1. Acquisition and identity

[Multi-source acquisition](../meshforge/data/multisource_fetch.py) checks primary files and sidecars, tracks source attribution and stores environment maps separately. Objaverse GLBs, Google Scanned Objects OBJ bundles and Poly Haven HDRIs have different validation requirements. A well-formed container can still lack a renderable surface.

| Record field | Interpretation in a production release |
| :--- | :--- |
| `asset_id` | Stable join key across audits, renders, repairs and evaluations |
| `mesh_path`, `sha256`, `file_bytes` | Source file and integrity evidence |
| `extra.effective_mesh_path`, `extra.effective_sha256` | Mesh underlying the selected render, possibly the original |
| `source`, `dataset_source`, `license` | Processing origin, library and per-asset terms |
| `lineage_parent_id`, `mining_round` | Ancestry and feedback round for split isolation |
| `audit`, `repair`, `watertight_bake` | Source or post-audit, repair evidence and optional bake decision |
| `render`, `annotation`, `trimodal_scores`, `score` | Views, labels, embedding references and quality decision |

A standalone ingest or bake operator can update the active path and retain source provenance in `extra`. The production assembler preserves input identity. A dedicated bake manifest may point directly at a candidate mesh. Check which representation the manifest describes before joining by ID.

## 2. Geometry and branch selection

1. **L0** checks topology, UVs, textures and canonical bounds. The extended audit welds identical positions when counting edges so UV seams do not create artificial openings. A principal axis is only a hint about the front.
2. **L1A** removes defects such as tiny islands, fixes normals and normalizes coordinates while retaining usable materials and UVs. Re-audit determines whether an unresolved case should enter the agent queue.
3. **L1B** builds an independent voxel proxy for eligible textured inputs. It decimates, unwraps, bakes base color, tangent-space normal, roughness and metallic maps via a cage, then exports and reimports the GLB. Matched-view PSNR and SSIM complement topology and UV checks. A failed candidate leaves the prior mesh in place.
4. **L2** uses Layer 5 to propose a bounded edit. A local success replaces geometry and views together. Global annotation and quality checks run on the selected branch.

[Geometry operators](../meshforge/geometry/__init__.py) expose `mesh_ingest`, `mesh_audit_v1`, `watertight_bake` and `repr_export`. [Branch assembly](../meshforge/runners/release.py) validates IDs and source paths. Preserve the independent raw and baked manifests when comparing policies.

## 3. Rendering, coordinates and reuse

The [recipe planner](../meshforge/recipe.py) validates enabled stages and dependencies. Compatible consecutive `mesh_audit`, `mesh_repair_l1` and `blender_render_fused` steps share an import. A long-lived [worker](../meshforge/ops/render_pool.py) handles one request at a time, resets the scene between assets and gets replaced on failure. A recipe can resume at a completed stage when its inputs and configuration match.

Production uses a separate [rank-local path](../meshforge/runners/prod_v1.py). Each real-mesh worker keeps Blender resident and assigns environment lighting by a stable hash of the asset ID. Raw and repaired comparisons can share that assignment. The ordinary RGB path and the optional [G-buffer operator](../meshforge/ops/gbuffer_render.py) have different costs and output contracts.

- Cameras describe the calibrated view. Convert glTF Y-up geometry to the Blender Z-up frame for ray casting. Keep part boxes in source coordinates.
- The seven G-buffer passes are RGB, albedo, world normals, optical-axis depth, roughness, metallic and mask. The downstream normal decoder uses signed camera-space targets.
- [Representation export](../meshforge/geometry/repr_export.py) records a shared unit frame for colored points, distance samples and sparse voxels. Check `is_watertight_sdf` for sign validity before interpreting distance queries.

## 4. Annotation, quality and global deduplication

[Annotation](../meshforge/annotate/) runs inference on demand. A silhouette guard checks the camera/mesh pairing before first-hit rays transfer SAM2 masks to faces. A seam-aware graph aggregates regions, then reprojection supplies numbered overlays for hierarchical VLM labels. Schema validation checks coverage and indices. Material identity still requires review.

Uni3D and EVA compare shape, image and text in one feature space. SigLIP, DINOv2 and PickScore provide separate alignment, view and preference signals. [Global curation](../meshforge/runners/annotation.py) applies quality thresholds and checks for unresolved defects, empty views, orientation and clutter. Component-level deduplication combines normalized DINOv2 and Uni3D vectors across sources. Representatives prefer acceptance, then higher quality, then asset ID. Per-shard flags alone miss cross-shard links.

## 5. Editing, synthesis and simulation

[Agent PCG](../meshforge/synth/agent_pcg.py) converts a prompt into a plan and Blender code. The host checks syntax, controls file access, imposes resource limits and validates the exported surface. The measured configuration used Linux Bubblewrap isolation. A blind visual judge sees the rendered candidate and prompt. [L2 surgery](../meshforge/synth/agent_l2_surgery.py) starts from an existing mesh and also requires a reduction in defect types and improved visual and text agreement.

[Bootstrap generation](../meshforge/synth/gen3d_bootstrap.py) uses a masked studio image to condition shape generation, projects appearance and runs geometry and image gates. [Physical layout](../meshforge/synth/physics_layout.py) checks contact and rest after export. [Rendering comparisons](../meshforge/synth/sim2real.py) hold geometry and camera fixed while varying shading and camera processing. Only selected candidates continue through the common multimodal checks.

## 6. Publication and downstream evaluation

[Snapshot storage](../meshforge/lakehouse.py) writes immutable `assets.parquet` and `index.jsonl` generations under a lock, then switches `CURRENT` atomically. Upserts key on asset ID and content SHA-256. Publication writes a replacement snapshot, verifies source content and compares record readback. Retain all files referenced by the records.

| Output | Purpose |
| :--- | :--- |
| `all_records_v1.jsonl` | Every scored row, including duplicate links |
| `duplicates_v1.jsonl` | Removed component members and their representative IDs |
| `final_records_v1.jsonl` | Full snapshot readback, including rejected examples for experiments |
| `accepted_records_v1.jsonl` | Training projection after global gates |
| `quarantine.jsonl` | Terminal failures for the relevant stage |
| `gap_report_v1.json` | Coverage among accepted examples |

The [split builder](../meshforge/curation/mixture.py) reserves clean real components and excludes their relatives. The [study builder](../meshforge/eval/mixture_flywheel.py) checks the joint lineage graph, restricts stage variants to training IDs and constructs equal-budget arms. [Frozen probes](../meshforge/eval/flywheel_v1.py) fit independent heads. Only validation diagnostics drive the next generation plan. Test scores are computed after membership is frozen.

A [Hugging Face export](../meshforge/data/hf_export.py) creates a separate local dataset of eligible views with a card and attribution. The lakehouse can contain file paths, rejected objects and assets without redistribution clearance. Never treat a snapshot as an upload bundle.

## Failure and replay boundaries

| Boundary | Recovery behavior |
| :--- | :--- |
| Recipe | Resume after the last compatible completed stage. Use `--no-resume` for a fresh run. |
| Rank | Largest estimated jobs are assigned first to the least-loaded rank. Each rank owns a lock, heartbeat, input fingerprint and per-asset completion records. |
| Asset | The isolated processor can be recycled after a timeout, native crash or memory failure. A completed quarantine record also counts as processed on resume. |
| Retry | Use a fresh stage with the original `kind` and a failed-ID manifest. `verified_union` rejects duplicate successes, missing IDs and unexpected outputs. |
| Merge | Verify rank reports and exact membership before a dependent stage or global deduplication. |
| Publication | Rehash content, verify the index and compare Parquet readback. Publish a training projection only after the global decision. |

See the [production runbook](production_v1.md) for launch commands and the [technical report](TECHNICAL_REPORT_V1.md) for measured coverage and failure rates.
