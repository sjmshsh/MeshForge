<div align="center">

# MeshForge

**3D + 4D Data & Simulation Ecosystem**

Asset curation · Dynamic ground truth · Embodied and driving simulation · Held-out evaluation

[![Release v2.1.0](https://img.shields.io/badge/release-v2.1.0-00756d)](https://github.com/sjmshsh/MeshForge/releases/tag/v2.1.0)
[![CI](https://github.com/sjmshsh/MeshForge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sjmshsh/MeshForge/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab)](pyproject.toml)
[![Blender 4.5 LTS](https://img.shields.io/badge/Blender-4.5_LTS-c65d24)](docs/production_v1.md)
[![Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-525a9e)](LICENSE)

**English** · [简体中文](README_CN.md) · [Quickstart](#quickstart) · [v2.1 report](docs/TECHNICAL_REPORT_V2_1.md) · [v2.0 report](docs/TECHNICAL_REPORT_V2_0.md) · [Driving benchmarks](docs/TECHNICAL_REPORT_V1_5.md) · [Coding experiments](docs/TECHNICAL_REPORT_V1_4.md) · [Pipeline report](docs/TECHNICAL_REPORT_V1_3.md) · [Playbook report](docs/TECHNICAL_REPORT_V1_2.md) · [4D report](docs/TECHNICAL_REPORT_V1_1.md) · [3D report](docs/TECHNICAL_REPORT_V1.md) · [Architecture](docs/ARCHITECTURE.md) · [Changelog](CHANGELOG.md)

</div>

## Unified 3D + 4D Data-Centric Playbook

**Start with the decision the data should improve.** MeshForge follows a mesh or a drive from its source license through repair, simulation and a held-out test. Save the original, keep related samples in one split, and check whether a change improves the target task under the same training budget.

| Decision | 3D assets | 4D sequences |
| --- | --- | --- |
| **What should pass?** | Check edges and intersections separately. Watertightness missed every injected intersection in [80 tests](docs/TECHNICAL_REPORT_V1_2.md). | Check correspondence and motion separately. All [30 animations](docs/assets/v2_0/dynamic4d_tracks.png) exported accurate tracks. **17** retained motion or geometry warnings. |
| **Which scores can reject data?** | Calibrate against a known change. A clay render alone made PickScore reject 53 prior passes. | Match each test to a fault. [Five checks](docs/assets/v2_0/meta_eval_4d.png) caught **540/540** controlled physical or visual changes with **0/108** benign alerts. Review action and caption disagreements. |
| **What should be repaired?** | Retain original and repaired candidates under one ID. [Same-ID mesh repair](docs/TECHNICAL_REPORT_V1_2.md) had an uncertain gain on generator fidelity. | Restore from a verified source when available. [Restoring ten clips](docs/assets/v2_0/recipe_4d.png) reduced scene-flow error from **1.208 to 1.064 m** on 26 unseen drives. |
| **When should I add synthetic data?** | For [text-to-3D retrieval](docs/TECHNICAL_REPORT_V1_2.md), keep all 180 real assets. Giving screened synthetics 10% of draws raised R@1 by **5.00 pp** at equal steps. | Retest the dose. Adding four clips to 40 drives changed flow error by **+0.066 m** [−0.073, +0.201]. Vehicle-pixel error rose **0.272 m** [+0.086, +0.470]. |
| **What can simulation establish?** | Verify appearance after [material transfer](docs/TECHNICAL_REPORT_V1_3.md) and transfer of [part labels](docs/TECHNICAL_REPORT_V1_4.md) on separate examples. | Validate geometry, timing and contacts in [24 physics scenes](docs/assets/v2_0/coding_4d_scenes.png). Use [paired replay](docs/TECHNICAL_REPORT_V1_5.md) to isolate an intervention under fixed camera inputs. |

## v2.1.0 — Production data governance for 3D and 4D

**Keep derivatives in one split and trace each published column back to its inputs.** The guard merged **309/312** transformed Google Scanned Objects pairs, held three and merged **0/312** hard negatives. Review still covered 1,394 of 3,177 candidates. At 5% injected contamination, file hashes let Recall@1 rise from 53.58% to 55.90%. Blocking both matches and review holds kept it at 53.58%.

![Derivative recall, false merges, retrieval inflation and targeted replay on one million simulated rows](docs/assets/v2_1/lineage_contamination_v21.png)

With 1% of sources changed, column lineage recomputed 10,000 rows instead of 994,368 in a 1,000,000-row SQLite replay. Eight checks found **0 parity mismatches**. Weight and calibration changes produced **0 stale hits**. Three withdrawals left **0 reachable revoked artifacts** inside the graph. External copies and trained weights require separate action.

- **[Label wild video](docs/assets/v2_1/wild4d_admission_v21.png).** At 70% TUM coverage, raw 3D failure rates were 98.51% with native confidence, 98.18% with QC and 98.15% with refinement. The ordering reversed at higher resolution and both QC selections hurt downstream prediction. Keep automatic dropping off. Metric use requires an independently verified scale anchor.
- **[Review calibration proposals](docs/assets/v2_1/calib_disentangle_v21.png).** On 120 public CDD clips, 722/1,560 injected faults passed the checks. Held-out maneuver boundary P95 fell from 26.65 to 0.50 px on those trials. All 480 negative controls and 64 clean cases were quarantined. No clean calibration was rewritten. PhysicalAI AV returned HTTP 401, so natural revisions remain untested.
- **[Check full training runs](docs/assets/v2_1/collapse_curves_v21.png).** Across 1,664 verified TRELLIS.2-4B exports, all three G3 F@2% intervals crossed zero. Full replacement raised floater incidence by 18.75 pp and reduced Uni3D coverage by 7.81 pp. Both 100- and 300-step recipe forecasts failed with 5.388 and 5.653 pp regret on one seed.

[Technical report and credits](docs/TECHNICAL_REPORT_V2_1.md) · [CPU commands and input formats](docs/TECHNICAL_REPORT_V2_1.md#cpu-commands-and-input-formats) · [Aggregate results](docs/benchmarks/v2_1/)

## v2.0.0 — Dynamic assets, calibrated judges, physics scenes and 4D recipes

![Three animated assets with fixed-camera surface tracks, visibility and projected forward motion](docs/assets/v2_0/dynamic4d_tracks.png)

*The same material point stays attached as the object moves. Cyan trails stop at occlusion and yellow arrows show the next displacement. Paper dragon by Yanez Designs and toolbox by hzsuywvbjndfrv, CC BY 4.0. Pinwheel by MeshForge, CC0. [Sources and changes](docs/TECHNICAL_REPORT_V2_0.md#sources-and-changes)*

- **Export motion.** `dynamic4d-export` binds points to triangles and writes synchronized RGB, optical depth, masks, tracks and flow. The 61,440 bindings produced 983,040 positions. All 15,360 sampled visibility decisions agreed with direct ray checks.
- **Calibrate judges.** `meta-eval-4d` compares nine judges across 36 base sequences. Qwen changed its preference on 173/216 order swaps. Check timing against correspondences and action phase against states.
- **Simulate both domains.** `scene4d-gen` covers three embodied and three driving interactions. The 24 clips produced 1,152 camera views, 1,080 dense flow maps and 380 sampled contact transitions.
- **Test a recipe.** `recipe4d-eval` recomputes paired intervals across drives. Restoration changed flow error by **−0.144 m** [−0.269, −0.032]. Replacing 30% of drives increased five-step drift by **0.279 m** [+0.059, +0.522]. The rendered study leaves transfer to filmed traffic open.

[Technical report](docs/TECHNICAL_REPORT_V2_0.md) · [Public measurements](docs/benchmarks/v2_0/) · [Rebuild the figures](scripts/generate_v20_figures.py) · [Offline reproduction](docs/TECHNICAL_REPORT_V2_0.md#offline-reproduction)

## v1.5.0 — Driving data quality and paired replay

**How much does a taller roof change what a detector sees?** Across 48 selected drives, raising a foreground roof by 0.8 m added **35.4 ms** of capped detection lag after visibility began. A virtual controller lost **25.9 cm** of minimum gap. Camera inputs and other actors stayed fixed. The change in first emergency braking time remains uncertain.

| Tool | Result |
| --- | --- |
| [Gaussian asset audit](docs/assets/v1_5/3dgs_curation.png) | All 60 damaged procedural clouds were pruned and grounded. **45** reached target size. All 15 cyclist resizes failed the silhouette check and were retried at input scale. All 60 clean controls stayed unchanged. |
| [Road hazard generator](docs/assets/v1_5/cornercase_conditioning.png) | Frozen FCOS missed **74/101** visible hazards and **8/101** matched cars across six families. Camera views from a clip are correlated. |
| [Paired replay](docs/assets/v1_5/closedloop_eval.png) | The 95% drive interval for added lag was **10.4–62.5 ms**. On 23 delayed drives, targeted sampling versus original replay changed gap loss by −16.3 cm [−42.7, +0.6]. |
| [Multi-view clip QC](docs/assets/v1_5/worldmodel_qc.png) | Five checks detected **200/200** injected clip–fault pairs on 40 calibration drives. A separate flicker check flagged two controls. Of 128 clips, **77** entered training and **19** validation, with zero shared drives. |

![Six road hazards with aligned RGB, depth, projected map and boxes, masks and occupancy](docs/assets/v1_5/cornercase_conditioning.png)

Run `meshforge ad-closedloop docs/benchmarks/v1_5/closedloop_eval.json` after installation to reproduce the frozen detector intervals offline. Add `--delayed-only` for the 23 drives with a measured visibility delay.

NVIDIA, [PhysicalAI Autonomous Vehicle Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), revision `b405b5de`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge resampled geometry, fitted roads, added procedural actors and hazards, rendered views and measured the interventions. Hazard lighting uses Poly Haven’s [Wasteland Clouds](https://polyhaven.com/a/wasteland_clouds) (CC0).

[Study design and CLI examples](docs/TECHNICAL_REPORT_V1_5.md) · [Measurements](docs/benchmarks/v1_5/) · [Rebuild the figures](scripts/generate_v15_figures.py)

## v1.4.0 — What can a coding agent add to a training set?

**Keep generated repairs in shadow evaluation. Test exact labels on real sensors. Retain fixed 10% for retrieval.** We tested three ways to use code in the data pipeline. A controlled repair, a simulated label and a development score each need a downstream check.

| Approach | What held up |
| --- | --- |
| [Coding to operator](docs/assets/v1_4/operator_shadow.png) | Qwen2.5-Coder and expert rules each restored **160/160** controlled files and changed **0/300** accepted controls. Of 576 real rejections, **2** passed shadow scoring after L1 and **0** passed strict reimport. Production L2 restored **0/20** on a matched controlled subset. |
| [Coding to parametric family](docs/assets/v1_4/family_transfer.png) | Twelve blueprints admitted **761/768** variants. Three guided programs admitted **191/192** at **0.761 model s/valid variant** including the failed pilot. Across 18 segmentation fits, exact labels vs SAM2 gained **21.37 pp** macro IoU on unseen templates and lost **8.54 pp** on five real depth objects. |
| [Coding to data recipe](docs/assets/v1_4/recipe_search.png) | Two 12-trial searches faced three locked galleries. Text-to-3D R@1 was **26.00%** pure real, **42.78%** fixed 10%, **44.67%** agent and **45.78%** random. Agent − fixed was **+1.89 pp** [−2.67, +6.44], with **−2.42 pp** on G2 hard queries. Neither search cleared promotion. |

![Matched joint states, 216 OptiX counterfactual frames and measured part-segmentation transfer](docs/assets/v1_4/family_transfer.png)

Try `meshforge parametric-family floor_cabinet --seed 17 -o outputs/cabinet` for a local assembly with three poses and face labels. Use `coding-op` for shadow candidates and `recipe-search` for training and offline decision replay.

[Technical report and CLI](docs/TECHNICAL_REPORT_V1_4.md) · [Aggregate data](docs/benchmarks/v1_4/) · [Rebuild the figures](scripts/generate_v14_figures.py)

## v1.3.0 — Training data from import to generator evaluation

**Keep the source until its replacement passes. Keep pure G for TRELLIS.2-4B.** Six-view painting rescued some materials. Neither retopology profile worked reliably across the full sample. The 10% synthetic mix that warranted a retrieval test did not clear the generator adoption thresholds.

| Pipeline decision | Measured result |
| --- | --- |
| Convert before audit and keep rollback | **6/6 formats** loaded. QuadriFlow passed **7/40**, native low-poly **18/40**. All 25 accepted candidates had zero detected self-intersections. |
| Review generated materials | Six-view Hunyuan Paint removed measured front/rear UV overlap. Global passes were **4/24 original, 2/24 projected, 5/24 completed**. Two-light MAE on 12 masked objects fell from 0.2082 to 0.1945. |
| Stream records, then verify ANN edges | On 100K resampled rows the writer peaked at **125.32 MiB**. Paired search used 1,511.07 MiB, ran **12.98×** faster and recovered **99.99586%** of exact edges. |
| Test transfer on held-out surfaces | Native F@2% was **43.966%** with 10% synthetic draws and **44.117%** for pure G. The paired change was **−0.152 pp** (95% CI [−0.978, +0.565]). All 768 mixed exports succeeded. |

![Measured material and retopology outcomes](docs/assets/v1_3/surface_gates.png)

Use `meshforge audit --extended` for mixed formats and UV diagnostics. The CLI also adds `pbr-complete`, `retopo`, `stream-dedup` and `eval-gen3d-synth`.

[Technical report and CLI inputs](docs/TECHNICAL_REPORT_V1_3.md) · [Aggregate results](docs/benchmarks/v1_3/) · [Scaling](docs/assets/v1_3/streaming_ann.png) · [Generator intervals](docs/assets/v1_3/trellis2_synth.png) · [Figure script](scripts/generate_v13_figures.py)

## v1.2.0 — Data Quality & Data Recipe Playbook

**Verified on 4,000 judge trials, 72 recipe probes and 2,560 TRELLIS.2-4B meshes.** Keep the original mesh, match each quality gate to the task, and test the training recipe against a control with the same budget.

| Decision | Actionable rule | Evidence |
| --- | --- | --- |
| **Which assets pass?** | For closed solids, require zero open or non-manifold edges and zero degenerate faces. Check intersections separately. With verified correspondences, require ≤1 px mean reprojection error at 256 px. Use appearance and vision-language scores for review. | Open edges caught **80/80** severe holes. PickScore <0.30 rejected **53/53** prior passes in clay. Swapping the display order flipped **39%** of Qwen2.5-VL and **50%** of InternVL3 geometry choices. |
| **How much synthetic data?** | For text-to-3D retrieval, retain **180 real assets** and add **40 random screened synthetics**. Give them **10%** of draws at 360 steps, or sample all 220 uniformly at 440 steps (**18.18%** synthetic). | Against equal-step real-only controls, overall recall at rank 1 rose **+5.00 pp** at 360 steps. Hard-query recall rose **+6.40 pp** at 440 steps (95% CI [+1.30, +11.33]). |
| **Should every training mesh be repaired?** | **Keep originals and repaired versions.** Compare random originals (R), curated originals (S) and same-ID finals (G). Leave universal repair experimental. | Native F@2% ranked **G > S > R > Base** by mean. **G − Base was +3.653 pp**. The full recipe **G − R was +1.087 pp** (95% CI [−0.440, +2.683]), below the pre-registered **+2.0 pp** bar with an interval crossing zero. |

[Technical report and seed tables](docs/TECHNICAL_REPORT_V1_2.md) · [Aggregate results](docs/benchmarks/v1_2/) · [Offline replay](docs/TECHNICAL_REPORT_V1_2.md#offline-replay) · [Figure script](scripts/generate_v12_figures.py)

### 1. Keep checks that measure the defect

Watertightness stayed unchanged on all 80 intersection tests. For nominally lossless texture processing, review masked RGB or two-light errors above 1/255 against a clean reference. None of the three judges cleared the human agreement, order stability and coverage requirements together on DB-3DME. Keep distribution metrics for comparing cohorts.

![Held-out defect alerts, style-only rejections, human-anchored order flips and clean versus contaminated cohorts](docs/assets/v1_2/judge_calibration_v12.png)

### 2. Preserve real coverage and control the step count

At batch size 16, allocate **576 of 5,760 draws** per head to synthetics at 360 steps. Randomly replacing 40 real assets instead gave **0.00 pp** overall and **−1.24 pp** on hard queries. At 10% weight, targeted minus random sampling gave **+0.71 pp** on hard queries (95% CI [−2.96, +4.30]). The three disjoint galleries disagreed. These frozen-feature probes establish a starting recipe for retrieval, with no claim of a universal optimum or transfer to generator training.

![Paired recall differences for replacement and additive mixtures, with hard-query results by gallery](docs/assets/v1_2/round2_data_recipe_v12.png)

### 3. Separate adaptation, filtering and same-ID repair

On 16 GPUs, nine geometry LoRA models and a shared frozen Base used two noises on **128 Google Scanned Objects (GSO) scans** held out from the pilot. Filtering (S − R) added **+0.346 pp** and changing the geometry on the same IDs (G − S) added **+0.741 pp**. Both paired intervals include zero. The primary score counts 13 failed exports as zero. Recovering them separately yielded all 2,560 meshes and **G − R of +0.729 pp**. The adoption decision held.

![Native GSO, Base, R, S and G mesh comparisons with paired fidelity changes, adoption threshold and memory sensitivity](docs/assets/v1_2/trellis2_lora_attribution_v12.png)

*Reference scans from [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/google-scanned-objects), Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge normalized and rendered the surfaces in clay. The images show one noise draw. The estimates pool all scans, seeds and noises.*

## v1.1.0 — 4D Autonomous-Driving Counterfactual Occlusion Extension

**How much later does a detector see a car when the vehicle in front gets taller?** MeshForge replays the same camera motion and two vehicle tracks twice, raising only the nearer roof by 0.4 or 0.8 m. At 10 Hz, each 960 × 540 view includes RGB, metric depth, instance IDs and two target masks. One mask gives the visible area and the other gives the full silhouette in isolation.

![Matched low and raised roofs at 0.5, 1.3 and 1.8 seconds with target visibility, FCOS hits and a rejected registration fault](docs/assets/v1_1/counterfactual_4d_showcase.png)

*In this front view, visibility and detection both moved from 1.3 to 1.8 s. The detector needed no extra time after emergence. A separate 24 px registration error failed the projection check.*

**Geometry and detection.** All 124 rendered pairs from 66 drives passed quality checks. Only 12 of 372 camera pairs had confirmed 50% emergence on both sides, spanning 11 drives. Mean visibility delay **Δt_vis was +58.3 ms** (median 0). Frozen FCOS-ResNet50-FPN added **Δlag of +16.7 ms** (95% CI [0, 54.5]). One event accounts for that entire mean lag change. Across all views, visible-frame recall fell 7.32 percentage points and false positives rose by 0.12959 per frame.

**Scaling.** On a fixed workload of 1,152 bundles, persistent Cycles workers reached **15.95189 bundles/s at 65.85% efficiency** on four nodes and 16 GPUs. Throughput changed little beyond 12 GPUs. The separate production run assigned whole pairs to workers and published 18,432 bundles including controls.

![Fixed-workload throughput and efficiency on 1, 4, 12 and 16 GPUs, cold comparisons, and paired timing differences with drive-level intervals](docs/assets/v1_1/scaling_and_causal_lag_4d.png)

**Four training arms, three seeds.** All arms reached 100% recall within 0.5 s on just three held-out drives with paired onsets. Only one qualified for the hard slice. Targeted swaps versus diverse random swaps (D − C) changed visible-frame recall by **+1.37 pp** (95% CI [−0.60, +3.13]) and added **0.07450 false positives per frame**. These exploratory replays establish no safety benefit or transfer to natural imagery.

![Equal-budget comparison of original replay, base swaps, diverse random swaps and targeted swaps with recall and false positives](docs/assets/v1_1/four_arm_4d_eval.png)

**Clean-room inputs.** NVIDIA, [PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), revision `b405b5dea2a4e2e014d7c77d5ea5a28e77febf56`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge selected and resampled public geometry, normalized coordinates and fitted the road. **Vehicle and road appearance is procedurally reconstructed** with original MeshForge assets and [Poly Haven’s Furry Clouds](https://polyhaven.com/a/furry_clouds) lighting (CC0). No source video or LiDAR was used.

**Release checks.** The hardened multi-format sanitizer checks text, binary strings, media metadata, nested archives, Parquet and JSON manifests, including embedded rights and ancestry. `python3 scripts/sanitize_check.py --deep --since v1.0.0` covers the current tree, index and new commits. The [4D report](docs/TECHNICAL_REPORT_V1_1.md) separates this zero-finding scope from five inherited findings in older public revisions.

[Reproduce the figures offline](docs/benchmarks/v1_1/README.md) · [Run the 4D pipeline](docs/TECHNICAL_REPORT_V1_1.md#replay-the-study) · [3D technical report](docs/TECHNICAL_REPORT_V1.md)

## v1.0.0 — 3D data curation, synthesis and evaluation


MeshForge turns heterogeneous 3D collections into traceable training sets. It checks mesh defects, repairs textured surfaces in Blender, projects image masks onto faces and tests whether each curation choice helps a downstream model. A single asset ID links the original file to its selected geometry, camera views, labels and rejection reasons.

**In one four-node run**, 16 GPUs processed 3,048 real inputs and 352 generation prompts in **36m 50s**. The verified snapshot holds **3,364 unique records**, including **546 accepted for training**. On a fixed test set, the best mixture depended on the task. Real-only training led on depth, 15% generated data led on retrieval and targeted hard-example replacement lost to the real baseline.

![Source meshes, untextured proxies and L1B exports with measured appearance fidelity and seven aligned passes](docs/assets/v1/l1b_watertight_bake.png)

*Selected Objaverse examples. The dark artifacts on the rebaked sneakers show why a passing full-frame score still warrants inspection. [Figure credits and inputs](docs/benchmarks/v1/README.md)*

## Quickstart

Use a POSIX host with Python 3.10 or newer. The first example needs neither model weights nor Blender. It creates a local GLB, checks the execution plan and verifies a Parquet snapshot against the source bytes.

```sh
git clone --branch v2.1.0 https://github.com/sjmshsh/MeshForge.git
cd MeshForge
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[data]'
mkdir -p outputs/demo
python - <<'PY'
import json
from pathlib import Path
import trimesh
root = Path("outputs/demo")
trimesh.creation.icosphere(subdivisions=2).export(root / "sphere.glb")
row = {"asset_id": "sphere", "mesh_path": "sphere.glb", "license": "CC0-1.0"}
(root / "input.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
PY
meshforge plan -r configs/quickstart.yaml
meshforge stats outputs/demo/input.jsonl
meshforge lakehouse outputs/demo/lake --manifest outputs/demo/input.jsonl --verify-content
```

Check the two rejected recipe forecasts on CPU, replay both 4D score files and inspect a scene plan. The forecast should return `"valid": false`. For full simulation, install Blender, omit `--blueprint` and choose a new directory.

```sh
meshforge collapse-forecast docs/benchmarks/v2_1/collapse_curves_v21.json
meshforge scene4d-gen ad_pedestrian_crosswalk_cutin --blueprint -o outputs/demo/crosswalk.json
meshforge meta-eval-4d --replay docs/benchmarks/v2_0/meta_eval_4d.json
meshforge recipe4d-eval --replay docs/benchmarks/v2_0/recipe_4d.json
```

Look for `"fused": true` and `"rows": 1`. Relative mesh paths resolve against the manifest. For the render step, put Blender on `PATH` or set `BLENDER_EXECUTABLE` to its executable. The measured runs used Blender 4.5.18 LTS.

```sh
meshforge doctor
meshforge run -r configs/quickstart.yaml -m outputs/demo/input.jsonl --cpu
meshforge stats outputs/demo/run/report.jsonl
```

Inspect `render.rgb_paths` and `render.contact_sheet_path` in the report. On an OptiX host, replace `--cpu` with `--gpu 0`. Use `--no-resume` to rerun a recipe. The [full recipe](configs/default_recipe.yaml) also needs a VLM endpoint and local encoders. For the distributed pipeline see the [stage configuration and launch guide](docs/production_v1.md).

| Optional workload | Dependencies |
| :--- | :--- |
| Repair and distance fields | `python -m pip install -e '.[repair]'` plus Blender for mesh jobs |
| Annotation and probes | `python -m pip install -e '.[annotate]'` plus compatible model weights. The annotation pilot used Transformers 4.57.6. |
| Generation | Hunyuan3D `hy3dgen`, Diffusers, ONNX Runtime and U²-Netp for bootstrap. Linux, Bubblewrap and Blender for generated code. |
| Tests and figures | `python -m pip install -e '.[dev,data]'`. Add PyTorch for probe tests and Blender for integration tests. |

## Where MeshForge fits

| Project | Published focus | MeshForge workflow |
| :--- | :--- | :--- |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | Multimodal data processing operators | A YAML planner fuses compatible mesh audit, repair and rendering steps into a single Blender import. |
| [Objaverse++](https://arxiv.org/abs/2504.07334) | Curated Objaverse subset with expert attributes and learned quality labels | Compare the original mesh, repaired candidates and selection decisions under one identity. |
| [TRELLIS](https://microsoft.github.io/TRELLIS/) | Text- and image-conditioned 3D generation with structured latents | Audit generated and real meshes together, then test controlled mixtures of the two. |
| [MeshProcess](https://github.com/JYChen18/MeshProcess) | Mesh preparation and partial point clouds for grasp workflows | Transfer materials after remeshing and verify appearance on the reimported GLB. |

These are differences in scope. The benchmarks below compare MeshForge data policies.

## Six-layer architecture

```mermaid
flowchart TD
    A["1 · Acquisition and provenance<br/>Source bytes, licenses, asset and drive IDs"] --> B["2 · Geometry<br/>L0 audit, L1A repair, L1B rebake"]
    B --> C["3 · Rendering and representations<br/>Calibrated views, SDF, tracks and scene flow"]
    C --> D["4 · Annotation and curation<br/>Parts, VLM, temporal checks, deduplication"]
    D -->|Gaps or repair candidates| E["5 · Synthesis and L2 editing<br/>Blender, Gen3D, embodied and driving scenes"]
    E -->|New or edited meshes| B
    D -->|Scored records| F["6 · Publication and evaluation<br/>Parquet, lineage splits, paired evaluation"]
    F -. Validation profiles .-> E
```

Layer numbers describe responsibilities. L0, L1A, L1B and L2 describe repair choices. Generated candidates return through the same checks. The [architecture guide](docs/ARCHITECTURE.md) covers worker lifetimes, retry boundaries and the distinction between source and effective geometry.

## What the pipeline measures

### Geometry and appearance

A 20-object stress test made all 20 exports watertight. **17 passed** the visual and topology gate. The original and exported meshes were compared in four matched views, including review cases in the means of **33.593729 dB PSNR** and **0.94589199 SSIM**.

The larger production cohort had **352 attempts**, **351 measurable pairs**, **341 watertight exports** and **298 passing bakes**. Only **58** passed all subsequent global gates. The six-view G-buffer yielded **14,742 files**. Check `is_watertight_sdf` before using signed supervision. Of 351 distance fields, 17 were unsigned.

### Multi-view part annotation

SAM2 masks vote on first-hit triangles across six calibrated cameras. MeshForge groups adjacent faces, reprojects the IDs and asks Qwen2.5-VL for part names and materials. In production, 280 of 288 candidates passed the silhouette check. The pipeline produced **279 complete hierarchies** with **1,305 named parts**. Mean mask agreement was **0.6591**. The masks also informed the segmentation, so this score measures consistency.

![SAM2 masks and numbered mesh parts for a chair and hammer, plus projections across views of a microscope and parasol](docs/assets/v1/sam2_3d_part_seg.png)

### Synthetic candidates and agent edits

SDXL-Turbo supplies a reference for Hunyuan3D-2mini. Decimation, projected appearance and surface checks admitted **159/224** locally and **62/224** globally. A coding agent separately generated Blender programs for **128** prompts. A blind visual judge selected **122** winners, of which **30** survived global curation. The two luggage carts below tied despite their different supports.

![Reference images, raw and purified meshes beside two rounds of open-vocabulary procedural generation](docs/assets/v1/gen3d_and_agent_pcg.png)

### Sim2Real rendering study

In the 30-object pilot, SigLIP CMMD fell through all tiers while DINOv2-FID reached its minimum at Tier 1. In production, the last step **lowered FID and raised CMMD**. The reference images are renders from real asset libraries. Transfer to photographs remains untested.

![Matched unlit, PBR and camera-processed views with separate pilot and production distance curves](docs/assets/v1/sim2real_tiers_chart.png)

## Four nodes and 16 GPUs

Four RTX PRO 5000 72 GB GPUs per host ran 32 persistent Blender workers across the cluster. The measured interval runs from the first geometry launch through verified publication. Stages overlap. Adding their times double-counts concurrent work.

![Production funnel by source and overlapping stage intervals from the 2,210.018-second run](docs/assets/v1/prod_16gpu_funnel.png)

Nine retries recovered real inputs. Six point-only files and one degenerate surface remained in quarantine. The **3,041** real successes and **346** generated candidates produced **3,387** scored records. Removing **23** duplicates left **3,364** rows. The training projection contains **454 real + 92 generated** examples. The snapshot also retains **2,818 rejects** for analysis.

## Downstream benchmarks

Each arm used **180 distinct assets**, four views per asset and **360 AdamW steps per head**. Frozen DINOv2 features feed a depth and normal decoder. Frozen SigLIP features feed text and pooled-view retrieval adapters. Values are **mean ± sample SD** across optimization seeds **17, 42, 73** on one split. T means text. Depth AbsRel is a ratio, normal error is in degrees and recall is in percent. Arrows show the preferred direction.

![Five-way data policies, generated-share sweep and hard-profile replacement with three-seed error bars](docs/assets/v1/downstream_ablation_mixture_flywheel.png)

### Five data policies · 100 test assets

| Arm | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | 0.07701 ± 0.00770 | 97.97 ± 0.37 | 20.55 ± 0.25 | 35.00 ± 3.61 | 35.67 ± 4.62 |
| Drop only | 0.06922 ± 0.00267 | 98.46 ± 0.15 | 19.42 ± 0.39 | 37.00 ± 5.57 | **40.33 ± 0.58** |
| L1A | 0.07281 ± 0.00792 | **98.71 ± 0.29** | 19.46 ± 0.11 | **45.33 ± 7.23** | **40.33 ± 2.52** |
| L1B | 0.07533 ± 0.00227 | 97.56 ± 0.79 | 21.32 ± 0.80 | 26.33 ± 1.53 | 26.67 ± 7.02 |
| Full | **0.06545 ± 0.00518** | 98.68 ± 0.12 | **19.30 ± 0.09** | 34.00 ± 9.85 | 37.00 ± 10.44 |

The fixed full recipe reduced mean AbsRel by **15.0%** relative to raw. L1A led text-to-3D R@1. Full used 30% generated data and scored **34.00%** on that metric, one percentage point below raw.

### Equal-budget mixture sweep · 100 test assets

| Generated | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | **0.06349 ± 0.00133** | **98.83 ± 0.08** | 19.48 ± 0.09 | 42.33 ± 3.79 | 38.67 ± 5.51 |
| 15% | 0.06688 ± 0.00505 | 98.63 ± 0.12 | 19.65 ± 0.44 | **45.33 ± 4.04** | **43.33 ± 7.77** |
| 30% | 0.06545 ± 0.00518 | 98.68 ± 0.12 | 19.30 ± 0.09 | 34.00 ± 9.85 | 37.00 ± 10.44 |
| 50% | 0.06392 ± 0.00084 | 98.32 ± 0.30 | **19.15 ± 0.05** | 36.00 ± 10.00 | 31.00 ± 7.81 |

**0%** led on both overall depth metrics. **15%** led both retrieval directions at R@1 and R@5 overall and on the 65 long-tail queries. **50%** gave the lowest mean normal error. Each additional generated example displaced one real example.

### Two-round hard-example mining · 39 hard-profile queries

| Arm | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| R1 real | **0.06453 ± 0.00266** | **98.72 ± 0.25** | 20.48 ± 0.08 | **49.57 ± 7.83** | **39.32 ± 7.83** |
| R2 random | 0.06756 ± 0.00270 | 98.69 ± 0.07 | **20.41 ± 0.34** | 39.32 ± 5.34 | 30.77 ± 6.78 |
| R2 targeted | 0.07107 ± 0.00513 | 98.35 ± 0.41 | 20.64 ± 0.05 | 31.62 ± 10.36 | 33.33 ± 6.78 |

Validation errors identified three profiles. Both second-round arms replaced the same 40 slots with 36 bootstrap and four coded assets. All 100 gallery items remained available. Targeting underperformed round one on **all seven** headline means. Against random replacement it lost **7.69 ± 7.69 percentage points** on text-to-3D R@1 and gained **2.56 ± 13.57** in the reverse direction. See the [technical report](docs/TECHNICAL_REPORT_V1.md) for R@5, paired differences, split controls and failure analysis.

## Honest findings & limitations

- **L2 rescue is local.** Of 80 surgery candidates, 48 had a valid scored pair, two passed locally and neither cleared global curation. Both had orientation flags.
- **The bake comparison changes membership.** The L1B arm samples from a screened, dirty, textured population. Only 58 promoted bakes passed the global gates, too few for an all-baked arm of 180. Drop-only uses loader-normalized bounds.
- **Rendering metrics disagree.** A different camera reversed the pilot FID gain over flat shading. In production, Tier 2 increased CMMD by 31.15% over Tier 1.
- **Mining showed no general benefit.** The hardest profile had only five validation examples. The control matched generators and slot positions, while prompt sets and face budgets differed.
- **The v1.0 3D probes have limited scope.** Seed variation measures optimization noise on one split. Captions and material labels are model predictions. Depth uses canonical object radii. Neither physical scale nor foundation-model pretraining gains were evaluated.

## CLI reference

Run `meshforge COMMAND --help` for defaults. `JOB` is a [production YAML](docs/production_v1.md), `R` is a recipe and `M` is a JSONL manifest.

| Command | Effect |
| :--- | :--- |
| `wild4d-admit JSON` | Assign clip and per-track tiers without dropping observations. |
| `calib-revise JSON` | Test a common clock and rotation correction against held-out views and maneuvers. |
| `lineage-guard JSON` | Report cross-split candidate matches, holds and distinct pairs. |
| `collapse-forecast JSON` | Recompute rank correlation and selection regret from the full score grid. |
| `dynamic4d-export GLB --rights JSON -o DIR` | Audit and clean an embedded animation, then export tracks and flow. |
| `meta-eval-4d --replay JSON` | Verify the evidence checksum and rebuild the judge matrix and order audit. |
| `scene4d-gen ARCHETYPE -o PATH` | Run Bullet and Cycles. Add `--blueprint` to write a CPU-only scene plan. |
| `recipe4d-eval --replay JSON` | Validate splits and draw counts, then recompute paired drive intervals. |
| `ad-gs-audit ASSET --conventions SPEC` | Check raw Gaussian parameters. Add `--repair-output` to write an accepted proposal. |
| `ad-cornercase SEQUENCE FAMILY -o DIR` | Place a metric hazard and export synchronized camera layouts and occupancy. |
| `ad-closedloop SOURCE` | Recompute paired replay statistics or supply `--steps` for an observed episode. |
| `ad-worldmodel-qc SOURCE` | Audit geometry and motion, optionally add `--rgb-index`, then select whole-drive splits. |
| `sequence-ingest SOURCE OUTPUT [--download]` | Verify pinned CDD inputs and mine pairs. |
| `sequence-render CONFIG [--node-rank N]` | Render and audit a rank or reconcile ranks with `--merge`. |
| `sequence-eval SOURCE CHECKPOINT OUTPUT` | Evaluate frozen FCOS or add `--training` for the matched arms. |
| `doctor [--blender-bin PATH]` | Print dependencies, devices and operators. Missing Blender gives a nonzero exit. |
| `plan -r R` | Validate a recipe and show fusion groups. |
| `run -r R -m M [-o DIR]` | Run or resume. Choose `--cpu` or repeat `--gpu ID`. |
| `audit SOURCE [-o DIR]` | Audit a mesh, directory or manifest. |
| `stats M` | Summarize licenses, defects and decisions. |
| `shard-launch -r R -m M -c CLUSTER` | Distribute recipe shards and aggregate outputs. |
| `ingest MESH -o DIR` | Convert OBJ, FBX, glTF/GLB, PLY, STL or USD family inputs to GLB. |
| `watertight-bake MESH -o DIR` | Run cage baking and appearance checks. `--backend` defaults to OptiX. |
| `prod-v1 JOB STAGE --node-rank N` | Launch a stage per host. Run `prod-v1 JOB STAGE --merge` once after all hosts exit. |
| `annotate-v1 JOB [--parts]` | Run global annotation or part labeling. |
| `synth-agent JOB [--surgery]` | Run procedural generation or L2 editing. |
| `bootstrap-3d JOB [--purify]` | Generate shapes or process the merged shapes. |
| `sim2real JOB [--evaluate]` | Render tiers or evaluate the merged benchmark. |
| `publish-v1 JOB` | Deduplicate and verify a local snapshot. |
| `lakehouse ROOT [--manifest M] [--verify-content]` | Upsert optional rows and verify the snapshot. |

The four stage shortcuts take `--node-rank N` for rendering or inference. Use `python -m meshforge.data.multisource_fetch --help` for acquisition. The v1 study uses the [matched-arm API](meshforge/eval/mixture_flywheel.py) and [frozen probes](meshforge/eval/flywheel_v1.py). The older `run_ablation` module implements the four-way protocol.

## Hugging Face Dataset Card export

After rendering the demo, export into a **new** directory. For production, use an approved subset of `accepted_records_v1.jsonl` and its render root.

```sh
python -m meshforge.data.hf_export outputs/demo/run/report.jsonl outputs/demo/hf \
  --render-root outputs/demo/run --rows-per-shard 128 --preview-limit 24
```

The exporter writes `data/train-*.parquet` with embedded views, `README.md` and `previews.zip` with attribution. It skips private, explicitly rejected, unsupported-license and unreadable rows. It accepts CC0-1.0 and CC-BY-4.0 with a recognized Sketchfab source for CC BY. This excludes GSO rows with only a Fuel URL and synthetic rows with unspecified terms. Review the previews and permissions before uploading. The command creates local files only.

## Reproduce the figures

The scripts below regenerate figures through v2.0. The [v2.1 figures](docs/assets/v2_1/) accompany aggregate tables that omit individual observations.

```sh
python -m pip install -e '.[dev,data]'
python scripts/generate_v1_figures.py --output-dir outputs/v1-figures
python scripts/generate_v11_figures.py --output-dir outputs/v11-figures
python scripts/generate_v12_figures.py --output-dir outputs/v12-figures
python scripts/generate_v13_figures.py --output-dir outputs/v13-figures
python scripts/generate_v14_figures.py --output-dir outputs/v14-figures
python scripts/generate_v15_figures.py --output-dir outputs/v15-figures
python scripts/generate_v20_figures.py --output-dir outputs/v20-figures
ruff check .
python -m pytest -q
python scripts/sanitize_check.py --deep --since v2.0.0
```

The [portable inputs](docs/benchmarks/v1/README.md) include all three seeds, summary statistics, stage timings and selected render tiles. They reproduce the figures without access to the training corpus. Meshes, model weights and checkpoints are separate.

## License and citation

For the governance and self-training studies, cite [v2.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.1.0) and the sources credited in [each study](docs/TECHNICAL_REPORT_V2_1.md).

For dynamic assets, judge calibration, physics scenes and recipe results, cite [v2.0.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.0.0) and the [corresponding datasets, creators and modifications](docs/TECHNICAL_REPORT_V2_0.md#sources-and-changes).

[Apache-2.0](LICENSE) covers the code. Asset and model terms apply separately. See [source models, creators and modifications](docs/benchmarks/v1/README.md#figure-credits).

For the data playbook and generation study, cite [v1.2.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.2.0) and its [technical report](docs/TECHNICAL_REPORT_V1_2.md).

For the 4D extension, cite [v1.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.1.0) and the pinned NVIDIA CDD dataset above. The original 3D study uses the citation below.

```bibtex
@software{meshforge2026,
  author  = {{MeshForge contributors}},
  title   = {{MeshForge}: 3D Data Curation, Synthesis and Evaluation},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/sjmshsh/MeshForge/releases/tag/v1.0.0}
}
```
