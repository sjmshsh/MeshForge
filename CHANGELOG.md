# Changelog

## [v2.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.1.0)

Four CPU commands support production data governance. Each reports decisions without changing its input.

- `wild4d-admit` assigns clip and track tiers. At 70% TUM coverage, raw slip was 98.51% for native confidence, 98.18% for independent QC and 98.15% for QC plus refinement. The gain reversed at higher resolution and downstream errors rose. Keep automatic dropping off and require verified scale for metric use.
- `calib-revise` checks clock, rotation and readout proposals against independent views and maneuvers. On 120 public CDD clips, 722/1,560 injected trials passed. Held-out maneuver boundary P95 fell from 26.65 to 0.50 px among accepted trials. The audit quarantined all 480 negatives and 64 clean controls, with no clean rewrites. PhysicalAI AV returned HTTP 401, leaving natural revisions untested.
- `lineage-guard` merged 309/312 GSO derivatives, held three and merged 0/312 hard negatives. Blocking matches and holds prevented +2.32 pp of Recall@1 inflation at 5% injection. The new column graph recorded zero stale hits, reachable revoked artifacts or parity mismatches in a 1,000,000-row replay.
- `collapse-forecast` rejected both selectors on one seed. At 100 and 300 steps, Spearman correlations were −0.486 and −0.771 and regret was 5.388 and 5.653 pp. The TRELLIS.2-4B study verified 1,664 exports over 6.7363 GPU·h. All three G3 raw F@2% intervals crossed zero. Full replacement increased floater incidence by 18.75 pp and reduced Uni3D coverage by 7.81 pp.

The part annotation preview now passes integer crop coordinates to Pillow for compatibility with Pillow 13.1.

[Technical report and credits](docs/TECHNICAL_REPORT_V2_1.md) · [Aggregate results](docs/benchmarks/v2_1/) · [Figures](docs/assets/v2_1/)

## [v2.0.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.0.0)

The [3D + 4D Data-Centric Playbook](README.md) ties decisions about repair, supervision and synthetic coverage to results on each target task.

- `dynamic4d-export` audits and cleans an animated GLB with explicit source rights. All 30 clips passed the track and flow checks, with 0/15,360 visibility disagreements. Seventeen still had geometry or motion warnings.
- `meta-eval-4d` calibrates nine judges across six interventions. Five targeted checks detected 540/540 injected physical and visual faults with 0/108 benign alerts. Qwen changed its preference on 173/216 order swaps.
- `scene4d-gen` builds six embodied and driving interactions. The 24 scenes produced 41,088 tracks, 1,080 dense flow maps and 380 sampled contact transitions. Use `--blueprint` to write an unsimulated scene graph without Blender.
- `recipe4d-eval` compares four pools across three seeds. On 26 unseen rendered drives, restoring ten training clips reduced mean flow error by 12.0% to 1.064 m. Adding four synthetic clips had an uncertain overall effect and raised vehicle-pixel error by 0.272 m [0.086, 0.470].

The two evaluation commands accept `--replay` for offline CPU verification. [Technical report and credits](docs/TECHNICAL_REPORT_V2_0.md) · [Score files](docs/benchmarks/v2_0/) · [Reproducible figures](scripts/generate_v20_figures.py)

## [v1.5.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.5.0)

- `ad-gs-audit` checks PLY and splat conventions, tracks and silhouettes. All 60 damaged procedural assets were grounded. The 15 cyclist resizes rolled back and a second pass retained their input scale.
- `ad-cornercase` exports synchronized camera layouts, metric boxes and occupancy on CPU, with optional Cycles rendering. Frozen FCOS missed 74/101 eligible hazards and 8/101 matched cars.
- `ad-closedloop` recomputes paired drive intervals or scores observed episode steps. In fixed-camera replay on 48 selected drives, a 0.8 m higher roof added 35.4 ms [10.4, 62.5] of capped lag and reduced minimum gap by 0.259 m [0.136, 0.400]. The first brake timing interval spans zero.
- `ad-worldmodel-qc` checks rig, time, motion and optional RGB, then assigns whole drives to splits. Five checks detected 200/200 injected clip–fault pairs on the calibration set. Flicker flagged two controls. Selection retained 77 training and 19 validation clips from 128 drives.

NVIDIA, [PhysicalAI Autonomous Vehicle Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), `b405b5de`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge resampled geometry, built procedural scenes, rendered interventions and derived the measurements. Hazard lighting uses Poly Haven’s [Wasteland Clouds](https://polyhaven.com/a/wasteland_clouds) (CC0).

[Technical report](docs/TECHNICAL_REPORT_V1_5.md) · [Aggregate tables](docs/benchmarks/v1_5/) · [Reproducible figures](scripts/generate_v15_figures.py)

## [v1.4.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.4.0)

- Keep `coding-op` in shadow mode. Generated and expert operators each restored 160/160 controlled meshes and made 0/300 control edits. Two of 576 real rejections passed shadow scoring after L1, with zero strict reimport passes. Production L2 restored 0/20 matched controls.
- `parametric-family` exports assemblies, matched poses and exact face labels. Twelve templates admitted 761/768 variants. Three guided programs admitted 191/192 at 0.761 model seconds per admission including the pilot. Across 18 fits, exact labels vs SAM2 gained 21.37 pp macro IoU on unseen templates and lost 8.54 pp on five physical objects.
- `recipe-search` fits ordered four-view probes and verifies locked journals offline. Over three galleries the 12-trial agent reached 44.67% R@1 vs fixed 10% at 42.78% and random search at 45.78%. The paired agent gain of 1.89 pp [−2.67, +6.44] and G2 hard decline of 2.42 pp leave fixed 10% in place.

[Technical report](docs/TECHNICAL_REPORT_V1_4.md) · [Aggregate tables](docs/benchmarks/v1_4/) · [Reproducible figures](scripts/generate_v14_figures.py)

## [v1.3.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.3.0)

- `audit` converts mixed directories before inspection and separates conversion failures from load errors. All six tested formats loaded. Add `--extended` for UV Jacobian and atlas measurements.
- `pbr-complete` bakes six-view candidate materials. Global passes rose from 2/24 projected to 5/24 completed, against 4/24 originals. Masked relighting MAE fell from 0.2082 to 0.1945.
- `retopo` retains the source on rejection. QuadriFlow passed 7/40 and native low-poly passed 18/40, with zero detected intersections among accepted candidates.
- `meshforge.streaming` adds transactional Parquet streaming and NodeHealthGuard. At 100K resampled rows, manifest RSS peaked at 125.32 MiB. `stream-dedup` paired ANN recovered 99.99586% of exact edges at 12.98× speedup.
- `eval-gen3d-synth` tests 10% synthetic draws. Keep pure G for TRELLIS.2-4B. The mix scored 43.966% vs 44.117% native F@2%, a paired −0.152 pp [−0.978, +0.565].

[Technical report](docs/TECHNICAL_REPORT_V1_3.md) · [Aggregate tables](docs/benchmarks/v1_3/) · [Three reproducible figures](scripts/generate_v13_figures.py)

## [v1.2.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.2.0)

### Added

- `meshforge eval-calibrate` evaluates 3D quality checks against controlled defects, presentation changes, human preferences and clean distribution controls.
- `meshforge eval-round2` verifies the study lock and recomputes the 72 retrieval and depth probes across three disjoint galleries.
- `meshforge eval-gen3d-lora` prepares matched training sets, trains two-stage TRELLIS.2 geometry adapters and scores held-out surfaces. It supports sharded generation, checked resume and explicit export failures.
- `meshforge eval-replay` recomputes paired comparisons offline. The [technical report](docs/TECHNICAL_REPORT_V1_2.md) includes the protocols, per-seed intervals, [aggregate tables](docs/benchmarks/v1_2/) and [three reproducible figures](scripts/generate_v12_figures.py). Raw predictions and the study lock remain private.

### Data decisions

- Keep task-specific topology and camera checks. In 4,000 judge records, clay presentation alone caused 53 new PickScore rejections among 53 prior passes. Geometry choices flipped on 39% of Qwen2.5-VL and 50% of InternVL3 swaps.
- Retain 180 real assets and add 40 screened random synthetics for retrieval. At 10% weight and 360 steps, overall R@1 rose 5.00 pp. At 18.18% and 440 steps, hard R@1 rose 6.40 pp against the equal-step real control.
- Across 128 held-out scans, repaired-target LoRA gained 3.653 pp in native F@2% over the frozen model. The full recipe gained 1.087 pp over random originals (95% CI [−0.440, +2.683]), missing the pre-registered +2.0 pp adoption bar. Recovering 13 failed exports in a separate analysis gave +0.729 pp over all 2,560 surfaces.

The package and runtime version are 1.2.0. The existing 3D and 4D schemas and production gates are unchanged.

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
