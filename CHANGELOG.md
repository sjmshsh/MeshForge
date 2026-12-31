# Changelog

## [v1.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.1.0)

### Added

- Metric driving sequences, three original fixtures and pinned NVIDIA Cosmos-Drive-Dreams geometry ingestion with license, digest, projection and timing checks.
- Paired low and raised vehicle roofs, persistent multi-node Cycles rendering, five registered channels, pixel ownership checks and visibility onset tracking.
- RGB-only FCOS evaluation, parent-drive bootstrap intervals and four equal-budget training policies. The CLI adds `sequence-ingest`, `sequence-render` and `sequence-eval`.
- A [4D technical report](docs/TECHNICAL_REPORT_V1_1.md), bilingual release guides and [three reproducible figures](docs/benchmarks/v1_1/README.md) with measured inputs.

### Changed

- The sanitizer inspects binary strings, PNG, JPEG, MP4, ZIP, TAR, JSON, JSON Lines, Parquet, embedded rights, the Git index and commit history. Use `--deep --since v1.0.0` for the release range or `--history` for all commits reachable from HEAD.
- The package and runtime version are 1.1.0. The existing 3D snapshot schema stays at 1.0.0.

### Measured results

- All 124 selected pairs passed QC. Twelve camera pairs from 11 drives had paired onsets at 50% visibility. The mean visibility delay was +58.3 ms and the median was zero. One event explains the mean +16.7 ms change in detector lag.
- Four nodes and 16 GPUs achieved 65.85% fixed-workload efficiency. The four training arms tied on 0.5 s recall with three eligible test drives. Targeting changed visible-frame recall by +1.37 percentage points versus diverse random swaps and increased false positives by 0.07450 per frame.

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
