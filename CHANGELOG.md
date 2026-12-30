# Changelog

## [v1.0.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.0.0)

### Added

- Multi-source acquisition with provenance, primary and sidecar checks, versioned Parquet snapshots, resumable rank-local stages and quarantine reports.
- Multi-format ingest, expanded topology and UV audits, L1B cage rebaking with matched-camera verification, seven-channel rendering and point, distance and occupancy exports.
- SAM2-to-face projection, hierarchical Qwen annotations, Uni3D/EVA alignment, PickScore and cross-source duplicate grouping.
- Sandboxed Blender programming and L2 edits, SDXL-Turbo and Hunyuan3D-2mini bootstrap generation, physics checks and paired rendering tiers.
- Lineage-aware downstream evaluation with three optimization seeds, a five-way comparison, an equal-budget mixture sweep and two-round validation-driven mining.
- [Technical report](docs/TECHNICAL_REPORT_V1.md), [six reproducible figures](docs/benchmarks/v1/README.md), English and Chinese guides and a local [quickstart recipe](configs/quickstart.yaml).

### Changed

- The package supports Python 3.10+. CI covers 3.10, 3.11 and 3.12. The core CLI loads model runtimes on demand.
- Production distinguishes the complete deduplicated inventory from the training projection. The verified run retained 3,364 unique records and accepted 546. Use `extra.effective_mesh_path` to recover the selected geometry.
- The new study uses 180 assets and 360 updates per head per arm. It found different optimal mixture ratios for different tasks and no general hard-example mining benefit. The v0.1.1 results used a different protocol.

## [v0.1.1](https://github.com/sjmshsh/MeshForge/tree/v0.1.1)

- Published the 650-asset, 160-step four-way downstream comparison with depth, normal and retrieval metrics and a [benchmark chart](docs/assets/downstream_ablation.png).
- Added empty-view recovery to the evaluation workflow.

## [v0.1.0](https://github.com/sjmshsh/MeshForge/commit/4d46583)

- Introduced the YAML recipe engine, mesh audit and texture-preserving repair, persistent Blender rendering, visual annotation, alignment, constrained salvage and gap-driven procedural synthesis.
- Added the initial downstream harness, Hugging Face Parquet and Dataset Card export, bilingual documentation and GitHub Actions checks.
