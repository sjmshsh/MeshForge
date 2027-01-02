# MeshForge v2.1.0 technical report

**What can the pipeline decide automatically?** A verified derivative can share its source’s split. An uncertain match needs review. A proposed camera correction must survive independent tests. The video and self-training studies both found cases where selecting on a better-looking intermediate score made the downstream result worse.

| Study | Evidence | Decision |
| --- | --- | --- |
| [Wild video](#wild-video-to-4d-admission) | At 70% TUM coverage, raw slip was 98.51% with native confidence, 98.18% with QC and 98.15% with QC plus refinement. The ordering reversed at higher resolution. | Use diagnostic tiers. Keep automatic dropping off. Require a verified metric scale anchor and the remaining geometry checks before metric use. |
| [Calibration](#multi-sensor-calibration-revision) | Across 120 CDD clips, 722/1,560 injected faults passed the revision checks. Held-out maneuver boundary P95 fell from 26.65 to 0.50 px on those trials. | Review proposals in shadow mode. The audit quarantined 480/480 adverse or low-excitation controls and 64 clean cases. It rewrote zero clean calibrations. |
| [Splits and lineage](#cross-modal-contamination-and-column-lineage) | On the GSO development set, the guard merged 309/312 derivatives and held three. It prevented +2.32 pp of Recall@1 inflation at 5% injection. A 1,000,000-row replay had 0 stale hits, 0 reachable revoked remnants and 0 parity mismatches. | Block both confirmed and uncertain derivatives from crossing splits. Check live column receipts before release. |
| [Self-training](#three-generations-of-self-training) | All three G3 raw F@2% intervals cross zero. Full replacement raised floater incidence by +18.75 pp and reduced Uni3D-B coverage by 7.81 pp (60/64 to 55/64). | The single-seed pilot does not establish broad collapse or safety. Reject both short-run recipe selectors and check the full horizon. |

Differences in rates are in percentage points (pp). The studies have different sampling units and holdouts. Their intervals and compute budgets apply separately. The [aggregate tables](benchmarks/v2_1/) omit individual observations, camera snapshots, asset manifests, model weights and telemetry traces. The four figures show measured results from the original studies.

## CPU commands and input formats

From the tagged source tree, install with `python -m pip install -e .`. Each command reads one JSON object and writes its decision to standard output. It leaves the input unchanged. A quarantine or a rejected forecast is a valid result. Inspect the decision fields before acting.

```sh
meshforge collapse-forecast docs/benchmarks/v2_1/collapse_curves_v21.json
```

This recomputes the ranks and regrets from 18 aggregate score cells. Both `horizons` entries return `passes: false` and the combined `valid` field is false. For a new experiment supply `cells` with one record per training seed, step count (100, 300, 1000) and synthetic percentage (0, 10, 20, 30, 50, 100). Each record needs `seed`, `steps`, `ratio` and `f2` as a fraction.

The other commands use your observations. The [CPU examples](../tests/test_cli_v21.py) include a camera pan, a low-signal rig and two cross-split candidates. The published aggregates cannot reconstruct individual clips or assets.

| Command | JSON input | Output and limits |
| --- | --- | --- |
| `meshforge wild4d-admit clip.json` | [ClipEvidence](../meshforge/wild4d/admission.py) fields with frame-major arrays. Use boolean visibility, foreground and held-out masks. An optional `anchor` gives its source, relative uncertainty and verified flag. | A clip decision and one tier, reason list and uncertainty per track in input order. The command neither filters nor fits poses. |
| `meshforge calib-revise rig.json` | A `trajectory` with `times_s` and `world_from_ego`, named `cameras` with lens and ego transform, a list of static `frames`, `holdout_camera` and optional `radar` groups. Use the [sensor model fields](../meshforge/calibration/sensor_audit.py). | `retain`, `revise` or `retract_or_quarantine`, with scores and reasons. Only a successful proposal returns a correction. Apply the common-error model only to sensors known to share the fault. |
| `meshforge lineage-guard split.json` | Nonempty `train` and `evaluation` arrays of [CrossModalRecord](../meshforge/governance/lineage_guard.py) objects with IDs and comparable features or trusted identity evidence. Defaults are `--top-k 3 --search exact`. | Candidate decisions and counts. An absent candidate gives no proof of independence. Use the Python graph API to track downstream artifacts and revoke access. |

The [collapse module](../meshforge/collapse/bootstrap_collapse.py) also exposes the generation schedule, paired intervals and experimental training functions. None of the four commands loads weights or starts a training job.

## Wild video to 4D admission

[Aggregate results](benchmarks/v2_1/wild4d_admission_v21.json)

**Keep automatic dropping off for unanchored monocular tracks.** On 48 real TUM windows, independent QC removed 11 more bad tracks than native confidence at the same 3,360-query budget. Raw slip still exceeded 98%. The result reversed at a larger VGGT input size, and training on the QC selections worsened full-holdout prediction error. The diagnostics can guide review and limit which channels are published. They do not establish accurate metric supervision.

![Track risk by coverage across three separate evaluation sets](assets/v2_1/wild4d_admission_v21.png)

### Evaluation design

The primary run contains 96 distinct 16-frame clips with 100 fixed queries per clip. The first 16 clips form a speed pilot included once in the total. The real set has eight parent sequences, each with six non-overlapping windows. The procedural set has 48 independent parents. The 40 additional fault injections reuse source windows and are analyzed separately.

**Real video.** [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, IROS 2012, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Voxel51 MCAP conversion](https://huggingface.co/datasets/Voxel51/TUM-RGBD) re-encodes color as H.264 and preserves registered depth and reference camera poses. The Freiburg 1 sequences were 360, desk, desk2, floor, plant, rpy, teddy and xyz. Each sequence was partitioned into six temporal blocks. Within each block one seeded window used every other color frame, with nearest pose within 25 ms and nearest depth within 30 ms. RGB and depth were undistorted and remapped with the supplied intrinsics. A random sample of 100 grid pixels with initial depth fixed the queries before inference.

For real data the reference is the static world position of the initial depth sample in the first camera frame. A projected point counts as visible in-frame when depth agrees within the larger of 3 cm or 4%. This static-scene approximation uses sensor references and cannot verify real dynamic identity or moving foreground. Some depth boundaries and rapidly moving cameras are ambiguous. No TUM image, model checkpoint or personal identifier is distributed here.

**Procedural motion.** Seeds 1000–1047 control textured planar surfaces at different depths, a moving camera and three moving foreground objects. Ray intersections produce exact 3D point motion. The first-frame object mask is supplied as foreground membership, an advantage over unconstrained footage. Depth agreement determines visibility. The synthetic set measures foreground retention. Outdoor road scenes and real moving-object annotations are absent.

**Models.** The research benchmark uses [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) under CC BY-NC 4.0, [VGGT code](https://github.com/facebookresearch/vggt), [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) and [TorchVision RAFT Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html) C+T V2. The CoTracker hub request returned a rate limit. RAFT ran 12 updates each way between frame zero and every later frame. Each backward flow was sampled at its corresponding forward endpoint. The independent track visibility proxy checks image bounds and cannot distinguish all occlusions.

The primary VGGT input is 336 × 252. VGGT tracks, interpolated depth and estimated camera matrices yield positions in the first predicted camera frame. One median first-frame depth ratio from the two models scales predicted depth and translation. No reference scale, reference pose, test depth, or native confidence enters geometric admission or refinement. This scale remains a prediction. The native baseline ranks by descending median VGGT track confidence.

**Scoring.** For each query, compute the Euclidean 3D position error divided by reference camera depth at each visible time. A median ratio strictly greater than 0.10 or any missing visible prediction counts as bad. Raw scoring uses no ground-truth alignment. The monocular output has no verified metric scale even after the predicted first-frame rescaling. Secondary scoring fits one proper similarity to all visible correspondences in each clip, once per geometry version. The table error in metres is the median across retained queries of their median visible raw errors. Slip divides admitted bad tracks by all admitted tracks. Foreground retention divides retained moving queries by all moving queries. A dash means the denominator is absent.

The logistic scorer standardizes within each training fold, holds out entire parent videos, then fits a Platt calibrator to inner grouped out-of-fold logits. Each set is fitted separately with five outer folds. Unseen domains without adequate labelled support receive ranks only. Calibration metrics use the labelled outer predictions. The reranked refinement arm fits the same procedure on updated geometry. Forced 70% coverage selects even high-risk tracks to compare orderings when the safety gate would return fewer. All 100% baselines remain separate. The study recorded cumulative counts at every ordered prefix. The release gives the aggregate results at the reported budgets. The rescue counts below compare the same full candidate set before and after refinement, independently of the 70% selection.

The intervals use 2,000 paired parent resamples with replacement and percentile endpoints at 2.5% and 97.5%. Each draw reselects 70% by fixed outer-fold scores with parent multiplicity. Intervals condition on the trained models. With only eight real parents they do not establish cross-domain reliability. Differences below are in percentage points, with negative slip differences favoring QC.

**Refinement.** Alternate queries form the held-out set and odd frames form validation frames. Only static training observations passing the independent 3 px cycle test enter a robust motion-only pose adjustment. Frame zero and landmark positions are fixed. Pose corrections interpolate through withheld frames. A candidate must improve median held-out static reprojection by more than 2% without increasing the 90th percentile or worsening the clip tier. Decisions use no reference errors. Fit and validation query IDs and both pose snapshots were recorded during the study, including discarded candidates. The 15% cap is rounded down and applied separately to the flagged clips of each set. Rollbacks consume budget.

An exploratory pass exposed a confound between failed correspondences and camera residuals. The final diagnostics exclude cycle failures from camera attribution while retaining them in the identity gate. The reported tables use the final diagnostic rule. This post hoc change makes the diagnostic comparison exploratory, even with grouped cross-fitting.

### Real TUM windows without injections

4,800 queries across 48 clips from 8 parents. The reference includes 44,419 visible observations. For 381 queries, only the initial observation was visible. Missing predictions affected 0 queries.

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 4736 / 4800 | 98.67% [97.21, 99.77] | 3174 | 66.12% | — | — | 0.709 |
| Native confidence | 70.00% | 3310 / 3360 | 98.51% [96.73, 99.88] | 2071 | 61.64% | — | — | 0.706 |
| Independent QC | 70.00% | 3299 / 3360 | 98.18% [96.28, 99.70] | 2168 | 64.52% | — | — | 0.693 |
| QC + selective refinement | 70.00% | 3298 / 3360 | 98.15% [96.31, 99.70] | 2195 | 65.33% | — | — | 0.682 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | -0.33 [-0.95, -0.12] | +2.89 [-1.40, 7.17] | — |
| QC + selective refinement | -0.36 [-0.98, -0.09] | +3.69 [-0.86, 8.48] | — |

The clip gate quarantined 47 clips and retained 1 for 2D tracks alone. It allowed 0 clips as relative geometry. No clip had a verified external metric anchor. The forced-coverage ranking above is a diagnostic comparison. It does not authorize publication as metric ground truth.

Outer-fold Brier scores were 0.01315 before and 0.01317 after refinement on 4,800 and 4,800 labelled tracks. A constant empirical prevalence gives a descriptive reference of 0.01316. Class imbalance makes small Brier scores easy to obtain here.

Of 48 flagged clips, 1 received a local solve and 1 passed validation. Only candidates with nonzero salvage potential entered the queue.

| Clip | Fit tracks | Held-out tracks | Before (px) | Candidate (px) | Decision |
|---|---:|---:|---:|---:|---|
| floor_1 | 50 | 50 | 3.580 | 0.845 | Keep |

| Scoring | Bad → good | Good → bad | Net (95% CI) | Net / allocated GPU-hour |
|---|---:|---:|---:|---:|
| Raw | 0 | 0 | 0 [0.00, 0.00] | 0.0 |
| Aligned | 0 | 0 | 0 [0.00, 0.00] | 0.0 |

### Procedural motion without injections

4,800 queries across 48 clips from 48 parents. The reference includes 58,692 visible observations. For 61 queries, only the initial observation was visible. Missing predictions affected 0 queries.

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 4726 / 4800 | 98.46% [97.15, 99.46] | 4509 | 93.94% | 1805 / 1805 | 100.00% | 0.948 |
| Native confidence | 70.00% | 3317 / 3360 | 98.72% [96.96, 99.79] | 3113 | 92.65% | 992 / 1805 | 54.96% | 1.203 |
| Independent QC | 70.00% | 3319 / 3360 | 98.78% [97.11, 99.88] | 3182 | 94.70% | 1287 / 1805 | 71.30% | 0.938 |
| QC + selective refinement | 70.00% | 3328 / 3360 | 99.05% [97.05, 99.76] | 3176 | 94.52% | 1140 / 1805 | 63.16% | 1.101 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | +0.06 [-0.42, 1.61] | +2.05 [-0.03, 4.52] | +16.34 [2.40, 31.60] |
| QC + selective refinement | +0.33 [-1.10, 1.67] | +1.87 [-0.33, 4.38] | +8.20 [-8.83, 28.46] |

The clip gate quarantined 38 clips and retained 10 for 2D tracks alone. It allowed 0 clips as relative geometry. No clip had a verified external metric anchor. The forced-coverage ranking above is a diagnostic comparison. It does not authorize publication as metric ground truth.

Outer-fold Brier scores were 0.01529 before and 0.01566 after refinement on 4,800 and 4,800 labelled tracks. A constant empirical prevalence gives a descriptive reference of 0.01518. Class imbalance makes small Brier scores easy to obtain here.

Of 48 flagged clips, 7 received a local solve and 7 passed validation. Only candidates with nonzero salvage potential entered the queue.

| Clip | Fit tracks | Held-out tracks | Before (px) | Candidate (px) | Decision |
|---|---:|---:|---:|---:|---|
| sim43_0 | 47 | 41 | 9.010 | 2.469 | Keep |
| sim46_0 | 42 | 41 | 13.534 | 2.281 | Keep |
| sim36_0 | 44 | 45 | 11.384 | 2.244 | Keep |
| sim04_0 | 44 | 42 | 3.168 | 1.754 | Keep |
| sim14_0 | 45 | 43 | 4.358 | 1.428 | Keep |
| sim03_0 | 38 | 28 | 4.380 | 2.326 | Keep |
| sim06_0 | 36 | 34 | 4.452 | 2.254 | Keep |

| Scoring | Bad → good | Good → bad | Net (95% CI) | Net / allocated GPU-hour |
|---|---:|---:|---:|---:|
| Raw | 2 | 0 | 2 [0.00, 6.05] | 232.9 |
| Aligned | 1 | 3 | -2 [-5.00, 0.00] | -232.9 |

### Predictor transfer to the complete real set

A linear ridge predictor with unit penalty learned final 3D positions in the initial camera frame from the normalized initial pixel and RAFT displacements over the next three frames. Each arm supplied procedural pseudo-labels only. Evaluation used all 4,800 real queries, including rejected and later occluded points. The static reference makes this an endpoint transfer probe, with no independent evidence for real nonrigid motion. Intervals resample eight real parent sequences.

| Selection | Training tracks | Real test tracks | Mean error in m (95% CI) | Median in m | Paired mean difference vs native in m (95% CI) |
|---|---:|---:|---:|---:|---:|
| Admit all | 4800 | 4800 | 0.928 [0.75, 1.14] | 0.746 | +0.064 [0.01, 0.12] |
| Native confidence | 3360 | 4800 | 0.864 [0.72, 1.05] | 0.723 | +0.000 [0.00, 0.00] |
| Independent QC | 3360 | 4800 | 0.934 [0.76, 1.15] | 0.753 | +0.070 [0.02, 0.13] |
| QC + selective refinement | 3360 | 4800 | 0.926 [0.74, 1.15] | 0.744 | +0.062 [0.01, 0.12] |

Native confidence yielded the lowest mean error. Both QC selections worsened prediction on the complete real set. Improved retention on the procedural foreground therefore does not justify automatic filtering.

### Injected faults only

4,000 queries across 40 clips from 16 parents. The reference includes 39,429 visible observations. For 237 queries, only the initial observation was visible. Missing predictions affected 0 queries.

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 3953 / 4000 | 98.83% [97.80, 99.71] | 3118 | 77.95% | 688 / 688 | 100.00% | 0.688 |
| Native confidence | 70.00% | 2764 / 2800 | 98.71% [97.26, 99.80] | 2081 | 74.32% | 235 / 688 | 34.16% | 0.709 |
| Independent QC | 70.00% | 2777 / 2800 | 99.18% [98.40, 99.90] | 2106 | 75.21% | 259 / 688 | 37.65% | 0.689 |
| QC + selective refinement | 70.00% | 2777 / 2800 | 99.18% [98.40, 99.90] | 2106 | 75.21% | 259 / 688 | 37.65% | 0.689 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | +0.46 [-0.43, 1.99] | +0.89 [-2.82, 3.85] | +3.49 [-35.17, 52.21] |
| QC + selective refinement | +0.46 [-0.43, 1.99] | +0.89 [-2.82, 3.85] | +3.49 [-35.17, 52.21] |

The clip gate quarantined 39 clips and retained 1 for 2D tracks alone. It allowed 0 clips as relative geometry. No clip had a verified external metric anchor. The forced-coverage ranking above is a diagnostic comparison. It does not authorize publication as metric ground truth.

Outer-fold Brier scores were 0.01169 before and 0.01169 after refinement on 4,000 and 4,000 labelled tracks. A constant empirical prevalence gives a descriptive reference of 0.01161. Class imbalance makes small Brier scores easy to obtain here.

Of 40 flagged clips, 0 received a local solve and 0 passed validation. Only candidates with nonzero salvage potential entered the queue.

| Scoring | Bad → good | Good → bad | Net (95% CI) | Net / allocated GPU-hour |
|---|---:|---:|---:|---:|
| Raw | 0 | 0 | 0 [0.00, 0.00] | — |
| Aligned | 0 | 0 | 0 [0.00, 0.00] | — |

The following interventions were applied after inference. They test diagnostic sensitivity on imperfect outputs. They do not estimate the prevalence of natural faults. The first four use one window per real parent per fault. For the fifth, the eight procedural clips with highest foreground fractions supply the moving subjects.

| Intervention | Expected detector | Flagged before | Flagged after | Newly flagged |
|---|---|---:|---:|---:|
| Zero camera translation, keep rotation | low_parallax, pure_rotation | 2 / 8 | 8 / 8 | 6 / 8 |
| Radial expansion increasing to 1.6× | zoom_focal_break | 3 / 8 | 6 / 8 | 3 / 8 |
| Horizontal shear increasing to 0.8 × row offset | rolling_shutter_suspected | 6 / 8 | 6 / 8 | 0 / 8 |
| Three-frame gap then permute 65 tracks | occlusion_id_swap | 2 / 8 | 7 / 8 | 5 / 8 |
| Subtract estimated foreground displacement from camera translation | foreground_hijack | 3 / 8 | 4 / 8 | 1 / 8 |

The shutter intervention added no new detector hits at the primary resolution. The shear is an approximation without measured sensor readout times. The foreground test is also limited by pre-existing camera failure. The fault variants share the original neural inference cost, so there is no independent GPU-hour denominator for this set.

### Sensitivity to the VGGT input size

The secondary run upsamples exactly the same color crops to 518 × 392 for VGGT and maps intrinsics and queries back onto the original grid. Independent tracks, reference positions and query counts stay fixed. This is a model-input sensitivity check with the same 96 clips.

#### TUM without injections at 518 pixels wide

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 4464 / 4800 | 93.00% [88.65, 96.90] | 1868 | 38.92% | — | — | 0.659 |
| Native confidence | 70.00% | 3177 / 3360 | 94.55% [90.15, 98.33] | 1179 | 35.09% | — | — | 0.679 |
| Independent QC | 70.00% | 3198 / 3360 | 95.18% [90.18, 98.78] | 1185 | 35.27% | — | — | 0.697 |
| QC + selective refinement | 70.00% | 3194 / 3360 | 95.06% [90.15, 98.87] | 1174 | 34.94% | — | — | 0.681 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | +0.62 [-1.88, 3.69] | +0.18 [-5.74, 6.52] | — |
| QC + selective refinement | +0.51 [-2.38, 4.26] | -0.15 [-3.99, 5.92] | — |

#### Procedural without injections at 518 pixels wide

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 4757 / 4800 | 99.10% [98.40, 99.69] | 4513 | 94.02% | 1805 / 1805 | 100.00% | 1.584 |
| Native confidence | 70.00% | 3332 / 3360 | 99.17% [98.15, 99.73] | 3083 | 91.76% | 827 / 1805 | 45.82% | 1.560 |
| Independent QC | 70.00% | 3328 / 3360 | 99.05% [98.30, 99.76] | 3094 | 92.08% | 1259 / 1805 | 69.75% | 1.301 |
| QC + selective refinement | 70.00% | 3327 / 3360 | 99.02% [98.33, 99.85] | 3074 | 91.49% | 1270 / 1805 | 70.36% | 1.302 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | -0.12 [-0.36, 0.86] | +0.33 [-0.48, 1.40] | +23.93 [12.97, 34.89] |
| QC + selective refinement | -0.15 [-0.33, 0.92] | -0.27 [-1.64, 0.95] | +24.54 [9.02, 34.37] |

#### Injected variants at 518 pixels wide

| Arm | Coverage | Raw failures / kept | Raw slip (95% CI) | Aligned failures | Aligned slip | FG kept / total | FG retention | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Admit all | 100.00% | 3782 / 4000 | 94.55% [90.30, 98.47] | 2542 | 63.55% | 688 / 688 | 100.00% | 0.645 |
| Native confidence | 70.00% | 2630 / 2800 | 93.93% [89.72, 98.27] | 1673 | 59.75% | 156 / 688 | 22.67% | 0.665 |
| Independent QC | 70.00% | 2680 / 2800 | 95.71% [91.23, 99.51] | 1836 | 65.57% | 592 / 688 | 86.05% | 0.692 |
| QC + selective refinement | 70.00% | 2680 / 2800 | 95.71% [91.23, 99.51] | 1836 | 65.57% | 592 / 688 | 86.05% | 0.692 |

| Paired change vs native (percentage points) | Raw slip (95% CI) | Aligned slip (95% CI) | FG retention (95% CI) |
|---|---:|---:|---:|
| Independent QC | +1.79 [-1.08, 5.93] | +5.82 [-1.93, 13.32] | +63.37 [20.44, 100.00] |
| QC + selective refinement | +1.79 [-1.08, 5.93] | +5.82 [-1.93, 13.32] | +63.37 [20.44, 100.00] |

At 518 pixels, TUM raw slip at 70% coverage was 94.55% for native confidence and 95.18% for QC. The paired interval includes zero. The enlarged input reduced all-track TUM aligned slip from 66.12% to 38.92%, but did not resolve absolute scale. Before refinement, the gate retained ten real clips as relative geometry and eight as 2D tracks alone. Five real refinements passed, with five rescues and four regressions. Six of seven procedural refinements passed and one was rolled back. The QC predictor again performed worse than native selection on the full real set.

### Cost and hardware limits

The runs used one NVIDIA RTX PRO 5000 Blackwell 72 GB with PyTorch 2.9.0+cu128 and TorchVision 0.24.0+cu128. The dedicated virtual environment reused the host CUDA-enabled Python stack. Only GPU 0 was visible to the inference process. OpenMP, MKL and OpenBLAS had four threads each. Every completed clip was saved atomically. An independent NodeHealthGuard supervisor polled the worker process tree, CPU load, free disk and all four GPUs throughout model execution. The nominal polling interval was 0.45 seconds plus sampling time. A warning at 85% pauses the worker. The supervisor checkpoints and stops the process group on a trip or loss of telemetry.

| Run | Clips | Samples | Elapsed s | Peak VRAM MiB | Peak °C | Peak process RSS GiB |
|---|---:|---:|---:|---:|---:|---:|
| 336 pilot | 16 | 35 | 16.400 | 9319 | 43 | 5.624 |
| 336 remainder | 80 | 96 | 46.774 | 9319 | 52 | 6.107 |
| 518 pilot | 16 | 61 | 29.448 | 12235 | 49 | 5.627 |
| 518 remainder | 80 | 203 | 100.427 | 12235 | 58 | 6.164 |

Across 3,596 telemetry rows the peak load divided by 256 CPUs was 0.00801, peak worker-tree RSS was 6.164 GiB, and minimum temporary and workspace free space was 1501.01 and 2883.82 GiB. The other three GPUs recorded 0 MiB allocated and 0% utilization at every sample. No guard warning or trip occurred. Peak GPU 0 memory was 11.95 GiB and temperature reached 58 °C. The allocator cap was 31 GiB, with a 40 GiB guard limit below the 48 GiB hard ceiling. Samples cannot exclude transients between polls.

The primary run consumed 0.017548 GPU-hours and the sensitivity run 0.036076, totaling **0.053625 GPU-hours** against the 12 GPU-hour cap. Elapsed time spans first to last guard samples for each inference launch, including model loading. CPU-only analysis and downloading are excluded. Domain costs allocate loading overhead in proportion to measured clip time. The two primary raw net rescues were both procedural, or 114.0 net tracks per GPU-hour across all 96 clips. On similarity-aligned scoring the net was −2 tracks. The sensitivity run produced two net raw rescues, or 55.4 per GPU-hour. With such small counts these rates are unstable.

## Multi-sensor calibration revision

[Aggregate results](benchmarks/v2_1/calib_disentangle_v21.json)

**Public CDD replay · 120 clips · 2 January 2027 · MeshForge 534b6d1**

The audit proposed 722 revisions in 1,560 injected fault trials on recorded vehicle motion (46.3%). It quarantined the other 838. Among accepted trials, pooled boundary P95 fell from **26.65 to 0.50 px** on held-out turns or braking frames and from **51.91 to 0.49 px** on a separate camera. All 480 negative controls were quarantined. The audit proposed **zero changes across 120 clean controls**, while withholding trust in 64 of them.

These results test the geometry and decision policy under controlled errors. The image coordinates, exposure schedule, per-return timestamps, adverse conditions and faults were generated. The source poses, map geometry, intrinsics, camera mounts and LiDAR scans come from NVIDIA CDD. The high refusal rate on clean clips is a material limitation for deployment.

![Revision coverage, clock and yaw errors, and held-out projection error](assets/v2_1/calib_disentangle_v21.png)

### What the public data support

[NVIDIA’s PhysicalAI AV release notes](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) describe the 26.09 update of 115 camera calibration sets and removal of 25 more. An anonymous request for [the feature-presence file](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/resolve/main/metadata/feature_presence.parquet) returned HTTP 401, GatedRepo. No restricted data or credentials were used. A natural old-versus-new calibration comparison needs authorized access to the relevant versions. This study gives no natural revision recall or retraction false-release estimate.

**Attribution.** NVIDIA, [PhysicalAI Autonomous Vehicle Cosmos Drive Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams), revision [b405b5d](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This AV calibration study sampled, transformed and reprojected the geometry, injected errors and computed aggregate metrics. The study recorded public clip IDs and SHA-256 digests of the first scans. The release reports aggregate decisions and hardware measurements.

* Used the first 120 keys of the 128-clip public cache manifest. Supplemented its camera poses, vehicle poses, pinhole, lane and road layers with matching public f-theta, pole and first LiDAR scan records at the same revision. Verified cached inputs and the two small added archives by digest. Checked the first NPZ member and its ZIP checksums from each LiDAR archive, without downloading complete scan sequences.
* All 120 clips provided seven paired lens records, a real scan and static map evidence. Scans contained 185,236–333,604 points each, 35,851,590 in total. Pole annotations were populated in 104 clips. The other 16 had an explicit empty layer.
* A single GPU matched map samples to returns within 0.45 m, yielding 166,839 distinct supported returns including 4,576 pole returns across 77 clips. This is a proximity check only. A map and scan can share upstream calibration errors.
* The recorded-motion replay selected 59,580 landmarks before injection, including 15,665 LiDAR-supported points. Every clip included LiDAR matches. The other 43,915 correspondences used map geometry to cover positions beyond the first scan. The replay uses known associations and synthetic visible-image features. End-to-end edge detection, occlusion accuracy and natural weather remain untested. No real radar data were available. Static-target Doppler checks were exercised in unit tests only.

### Fault recovery and coverage

An accepted correction adds seconds to image trigger times and rotates each camera around its own center in ego axes. The solver estimates a shared clock and a full 3D rotation. Independent per-camera faults fall outside this shared model. Each sign and magnitude is a new trial on the same clips. Repeated trials and multiple features in one frame are correlated.

| Injection on recorded motion | Trials | Revised | Quarantined | Clock absolute error P95 (ms) | Rotation error P95 (°) |
|---|---:|---:|---:|---:|---:|
| Clock only, ±5, ±20, ±50 ms | 720 | 334 | 386 | 0.0946 | 0 |
| Yaw only, ±0.1°, ±0.5° | 480 | 222 | 258 | 0 | 0.00390 |
| Reverse vertical readout | 120 | 55 | 65 | 0 | 0 |
| Clock and opposing image shift from yaw | 240 | 111 | 129 | 0.0940 | 0.00400 |
| All faults | 1,560 | 722 | 838 | 0.0877 | 0.00359 |

Errors condition on acceptance. Rotation error is the norm of the difference in small rotation vectors. The reported values describe the **proposed correction after suppressing insignificant components**. Clock-only trials proposed no nonzero rotations. Yaw-only trials proposed no clock offsets. All 55 accepted reversed readouts recovered the correct direction. No accepted trial exceeded 1 ms or 0.02° error or used a wrong direction. These are descriptive replay tolerances. The worst observed errors were 0.344 ms and 0.00689°.

**Cancellation challenge.** For each ±20 ms offset, selected the yaw that minimizes the clock-induced image shift using the left training view’s numerical yaw derivative, capped at ±1.25°. Used only training features and excluded both held-out groups. The median residual RMS on that view was 65.9% of the clock-only shift among the 111 accepted pairs. The audit returned both components in 109 of them. It suppressed two sub-0.007° rotations under the 0.01° floor. Ten trials with at least 0.1° yaw reduced the training-view RMS by at least half. All ten were accepted with both components and maximum errors of 0.049 ms and 0.00457°.

**Controls.** For each clip, replayed a 15 m/s straight trajectory and a stationary trajectory, with opposing signed clock and yaw faults. Also tested flagged low SNR with glare and a fault, and an unflagged high-noise clean calibration. Each group had 120/120 quarantines and zero released corrections. Flagged glare used SNR 5 dB and glare fraction 0.48. Both degraded groups used 5 px noise per image coordinate. Unflagged noise retained the nominal quality metadata. Most unflagged cases failed the motion or readout ambiguity checks. Zero observed failures in this repeated design does not establish a zero population failure rate.

**Cost of caution.** Among 120 nominal clips, 56 were retained and 64 quarantined. Reasons overlap. Counts include 55 without sufficient held-out turn or braking evidence, 22 with weak training motion, four with ambiguous readout, three with poor clock–rotation separation and one without enough independent holdout coverage. Only 57 unique clips yielded any accepted fault proposal.

### Held-out projection

The first table gives the median across accepted trials of each trial’s P95 over all visible static correspondences, including poles. The rectified score uses the supplied pinhole plane after ray-based remapping of measured pixels. Its pixel scale changes under rectification. Other levels use native pixels throughout. The first two levels treat each scan and camera as instantaneous.

| Projection level | Reserved frames (px) | Held-out camera (px) |
|---|---:|---:|
| Rectified pinhole | 50.14 | 82.34 |
| Native f-theta | 33.19 | 50.23 |
| Native with per-point deskew and row times | 8.54 | 10.50 |
| Joint proposal | 0.49 | 0.48 |

The following P95 values pool individual **road and lane boundary points only** across accepted trials. Before uses the nominal time-compensated calibration. After uses the exact proposal. The independent replay checked each trial’s all-feature held-out P95 against the engine to within 0.00001 px before filtering by class. Turn and braking subsets can overlap.

| Held-out set | Trials | Point observations | Before (px) | After (px) |
|---|---:|---:|---:|---:|
| Turn | 533 | 25,870 | 28.34 | 0.49 |
| Braking | 280 | 12,233 | 22.26 | 0.51 |
| Turn or braking | 722 | 36,764 | 26.65 | 0.50 |
| Cross-right camera | 722 | 108,816 | 51.91 | 0.49 |

### How excitation changes the decision

A separate counterfactual replay resampled each recorded pose path at time t − 0.25 T sin(2πt/T)/(2π), where T is clip duration. This keeps the path and endpoints and varies replay speed by ±25%. It reuses the same 120 clips. This is simulated additional excitation.

The retimed replay revised 1,427/1,560 faults across 110 clips. This comprised 659/720 clock faults, 440/480 yaw faults, 108/120 readout reversals and 220/240 pairs. It quarantined 133 fault trials and all 480 negative controls. Pooled held-out maneuver boundary P95 fell from 27.37 to 0.50 px and the held-out camera from 55.23 to 0.49 px. Retimed results do not enter the recorded-motion figures.

### Lens verification

The [CDD camera specification](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams#sensor-data) and [NVIDIA camera convention](https://nvidia.github.io/ncore/apis/data.html) define the f-theta mapping. Six ascending coefficients describe a degree-five polynomial. The direction bit selects pixel radius to angle for backward, or angle to radius for forward. The inverse is solved on the first increasing branch. All 840 sampled arrays had 11 entries and omitted the optional linear terms, so the linear map was identity. There were 360 backward and 480 forward records. Tests cover three explicit linear terms and inverse crop and resize transforms.

| Model | Edge samples | Maximum round trip (px) | Maximum angle (rad) |
|---|---:|---:|---:|
| CDD f-theta | 218,400 | 3.004 × 10⁻¹¹ | 3.270 × 10⁻¹⁴ |
| CDD rectified pinhole | 218,400 | 4.69 × 10⁻¹³ | 2.78 × 10⁻¹⁶ |

Used 65 samples on each edge, with corners repeated. On those same f-theta rays, pinhole projection and inversion returned a maximum angular error below 2.78 × 10⁻¹⁶ rad. Off-image projections were allowed for the mathematical ray comparison. Independently checked the rational pinhole and equidistant fisheye formulas against OpenCV 5.0.0 on 10,000 synthetic rays per lens. Maximum projection disagreement was below 6 × 10⁻¹³ px. Numerical inversion accuracy cannot establish physical calibration accuracy.

### Reproduction notes and decision policy

1. Use the source revision and selection order described above. Read vehicle poses at 30 Hz and derive mounts from frame zero in the initial rig coordinate system. Resample trusted lane, road and pole lines at up to 0.75 m spacing. For LiDAR support, query up to 5,000 map samples inside 100 m against the first compensated scan transformed by its supplied LiDAR-to-world pose. Keep distinct nearest returns within 0.45 m. The sample seed is 3900 + zero-based clip index.
2. Select 12 approximately uniform 30 Hz ticks from frame 12 to frame count minus 15. Use front-wide and cross-left for training and reserve cross-right. Keep up to 14 landmarks per view and tick from 7–65 m camera depth with image margins. Give measured returns 12 times the sampling weight of map samples and non-lane features three times lane weight. Seed the replay with 5100 + clip index. Generate image observations with a separate interpolated inverse table at 0.125 px steps, six row-time iterations and Gaussian noise of 0.2 px per coordinate. Reuse the same sample and noise realization across signed injections in a clip.
3. CDD supplies compensated scans and a scan start time. Per-point times and shutter parameters are controlled assumptions. Generate raw returns by applying inverse poses over a synthetic 100 ms sweep centered at each trigger. Use measured column divided by 3,600 for LiDAR features and uniform phase for map features. Recover world points with per-point times. For cameras, use 4 ms exposure, 18 ms readout, and row index divided by native height. Reverse the index for the direction fault. No claim of measured timing recovery is made.
4. Interpolate ego translation by cubic spline and attitude by SLERP. Reserve the two strongest maneuver times using motion over a 0.7 s window. Require a held-out turn of at least 0.015 rad/s or braking of 0.6 m/s². Reject low training excitation when speed range is under 0.6 m/s and yaw-rate range under 0.015 rad/s, with a separate near-stop check. Require at least four training times, 24 confidence-weighted training points and eight points in each holdout. Refuse at SNR below 10 dB or glare fraction at least 0.25.
5. Fit a bounded, robust least-squares model using camera time and three orientation components, scaled by 20 ms and 10 mrad. Weight visibility confidence and distance. Compare nominal and reversed readout on training residuals. Reject ambiguous competing solutions or boundary hits. Reject a scaled Jacobian condition above 150 or a clock column with under 12% of its norm independent of the rotation columns. Refuse clock standard error over 3 ms or component rotation standard error over 0.001 rad.
6. Suppress changes below three standard errors with absolute floors of 0.5 ms and 0.01°. Re-evaluate that exact proposal. Require P95 at most 2.5 px and improvement exceeding 5% plus 0.05 px separately on training, held-out frames and the held-out camera. Quarantine exposes no correction and revokes offline calibration trust. All raw observations remain available.

### Resource audit

Preflight and postflight found four idle GPUs. The GPU stage used one RTX PRO 5000 for batched point matching. Other stages used CPU geometry. The two GPU preparation runs took 18.25 s in total, about 0.0051 single-GPU hours of stage time. This excludes transfer and CPU replay. Three GPUs stayed idle at every sample. NodeHealthGuard plus absolute memory checks recorded 363 samples and zero trips. The study monitored phase-relative samples, temperature, memory, utilization, free space, CPU load and process RSS. Timings for overlapping phases must not be summed as wall time.

| Resource | Observed | Limit |
|---|---:|---:|
| Active GPUs | 1 | 1 |
| Peak device memory | 1,739 MiB | 40 GiB, emergency ceiling 48 GiB |
| Peak device temperature | 38 °C | Below 78 °C |
| Peak process RSS | 1.05 GiB | 32 GiB |
| Peak one-minute host load / logical CPUs, including preflight | 0.0163 | Below 0.20 |
| Minimum temporary and workspace free space | 1,262.99 and 2,871.10 GiB | At least 120 GiB each |
| OpenMP threads | 4 | 4 |

This replay supports shadow evaluation of candidate revisions. Deployment still needs synchronized images, independent static detections, instrumented timing and authorized natural revision histories.

## Cross-modal contamination and column lineage

[Aggregate results](benchmarks/v2_1/lineage_contamination_v21.json)

**MeshForge v2.1 · Development study**

The verified guard merged **309 of 312** generated derivative pairs and held the remaining three for review. It merged **0 of 312** selected hard negatives. Review costs were substantial. Of 3,177 candidate pairs, 1,394 went to review, including 205 selected hard negatives.

At 1% random source mutation, the lineage graph recomputed 20,000 column values on 10,000 rows. Rebuilding affected shards wrote 6,960,576 column values on 994,368 rows. Eight independent clean reconstructions agreed with the graph. Three withdrawals left zero reachable revoked payloads and identified three model runs. Across all eight passes there were zero parity mismatches.

![Family detection, retrieval inflation, row counts and replay time](assets/v2_1/lineage_contamination_v21.png)

### 1. What the guard could identify

| Guard | Derivatives merged | Family recall | Hard negatives merged | Hard negatives held |
|---|---:|---:|---:|---:|
| File digest | 0 | 0.00% | 0 / 312 | 0 |
| v1.3 dual-vector ANN | 3 | 0.96% | 1 / 312 | 0 |
| v2.1 verified | 309 | 99.04% | 0 / 312 | 205 |

**Development scope.** An earlier grayscale matching rule merged 31 hard negatives. The revised rule limits the influence of silhouettes. It requires local gradient agreement of at least 0.95 in a majority of matched views and at least two distinct views. The table uses the same development scans. Independent physical identity, real-world leakage rates and foundation-model training exposure remain untested.

#### Inputs and construction

- Google Research, [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All 312 manifest records passed the source and license checks. The run verified the mesh, material and texture checksums before deriving each copy. This report distributes aggregate measurements only.
- Each transformed bundle used vertex clustering with cell width equal to the longest extent divided by 55, a random proper rotation, 1.3–2.6× scale and translation. Median triangle count fell from 12,381 to 6,435. Both shapes used independent samples of 10,000 colored points. The six original textured orthographic renders per scan were 384 pixels square. Their copies received a channel shift, a central crop of 24–46 pixels per side and resizing. Titles supplied paired caption templates with limited synonym substitutions. The video probe extracted frames 2–5 of the transformed turntable. Random seeds start at 21000 in manifest order.
- Independent opaque IDs and 624 distinct SHA-256 bundle digests were used. Pair labels stayed outside the guard. Each transformed query received one directed hard negative, the highest mean DINOv2 and Uni3D cosine among other titles with different source mesh hashes in the same title-derived category. The 312 negative pairs used 189 distinct reference scans. The broad household category accounts for 237 scans. Separate catalog entries are a proxy for distinct physical objects.

#### Search and verification

Uni3D-B provided 1,024-dimensional shape features, DINOv2-base provided 768-dimensional view features, and SigLIP-SO400M provided 1,152-dimensional text and image features. The v1.3 baseline used 24 LSH tables, 64 neighbors, equal modality weights and a 0.96 fused threshold. Connected components determine family merges.

The new guard unions the top three candidates per compatible space, including a rotation-invariant shape summary and both SigLIP directions. Exact cosine search on 312 references found 3,177 candidates in 0.104 s. Approximate unit-vector tree search with relative distance tolerance 0.2 retained 3,176 of those pairs (99.97%) in 0.137 s. Both retrieved all true pairs. The exact search was faster here. Verification took 62.23 s. It checks proper PCA rotations, ICP and bidirectional Chamfer distance in RMS-radius units, plus spatially aligned view detail. It attributed 200 merges to aligned geometry with visual support and 109 to verified views.

| Single input to the guard | True pairs retrieved | Merged | Held | Missed or marked distinct | Hard negatives merged |
|---|---:|---:|---:|---:|---:|
| Remeshed, rotated geometry | 312 | 11 | 297 | 4 | 0 |
| Cropped, recolored views | 312 | 309 | 3 | 0 | 0 |
| Caption template | 311 | 0 | 305 | 7 | 0 |
| Four-frame excerpt | 312 | 298 | 14 | 0 | 0 |

The visual channel carries most of the observed recall. Geometry alone confirmed just 11 remeshed copies at the conservative local-surface threshold. Text similarity alone cannot prove identity. The clip probe represents an ordered turntable, with no independent video footage. Hard-negative rates include pairs outside the shortlist. The aggregate tables separate unretrieved candidates.

### 2. Exact retrieval inflation

| Guard | Clean Recall@1 | At 1% | Change | At 5% | Change |
|---|---:|---:|---:|---:|---:|
| File digest | 53.58% | 53.88% | +0.30 pp | 55.90% | +2.32 pp |
| v1.3 dual-vector ANN | 53.58% | 53.88% | +0.30 pp | 55.78% | +2.20 pp |
| v2.1 verified | 53.58% | 53.58% | +0.00 pp | 53.58% | +0.00 pp |

Fifty paired draws used seeds 21000–21049, with 200 training scans, 100 held out and 12 unused. Each draw proposed replacing 0, 2 or 10 training slots with transformed held-out examples. Blocking a proposal restored its original clean slot. File hashes and the dual-vector baseline screened proposals against that draw's test examples. The verified guard intersected its full development candidate decisions with the held-out IDs. A merge or review hold blocked the proposal. The experiment assumes a known clean starting pool and tests only proposed substitutions. The verified guard blocked every injected slot.

A centered ridge regression with penalty 0.1 mapped mean DINOv2 view features to Uni3D shape features. Each query searched all 100 held-out shapes by exact cosine. Each cell pools 5,000 queries with repeated scans. At 5% injection, the standard deviation of paired changes was 2.94 pp for hashes, 2.88 pp for dual ANN and 0 pp for verified filtering. These are simulated contamination effects for this retrieval task.

### 3. One million rows and seven columns

A 10,000-row pilot preceded the million-row replay. A local memory-backed SQLite database used WAL, full synchronization, a bounded page cache and batches of 1,000 rows. The simulated operators emit deterministic eight-byte values. The graph checks the input digest, ordered parent artifact hashes, code, weights, canonical parameters, seed, calibration and grant revision. Parent hashes also bind the owner, column, artifact kind, key and output bytes.

| Changed inputs | Shards touched | Naive rows | Targeted rows | Naive seconds | Targeted seconds |
|---|---:|---:|---:|---:|---:|
| 0.1% | 771 / 1,954 | 394,752 | 1,000 | 29.02 | 0.35 |
| 1% | 1,943 / 1,954 | 994,368 | 10,000 | 73.38 | 0.77 |
| 10% | 1,954 / 1,954 | 1,000,000 | 100,000 | 74.28 | 4.37 |

A seeded six-round permutation over pairs of three-digit integers selected exact counts without retaining a list of row IDs. Each trial restored the baseline. Naive replay wrote all seven fields in each touched 512-row shard to a fresh database. Targeted replay changed decode and the dependent neural annotation. Both timings include selection work. The timings describe simulated values, local storage and single-process execution.

- **Crash recovery.** Forced process exit left 500,000 committed rows and rolled back 117 partial rows. Reopening and checking the checkpoint took 0.027 s. Recomputing the remaining half took 38.15 s.
- **Weights.** Replacing bytes in the same weights file recomputed 1,000,000 annotation values in 37.34 s. Both decode and geometry returned 1,000,000 validated hits each.
- **Calibration.** A version-only revision recomputed 3,000,000 projections, visibility masks and labels in 71.37 s. Decode and geometry each reused every row. Neither revision produced a stale hit.
- **Family merge.** A merge invalidated two split decisions, a sampler, an evaluation report, a manifest, an index and an export in 0.396 ms. All seven regenerated receipts changed.
- **Withdrawal.** Revoking three sources took 0.623 ms. The graph returned exactly `current-checkpoint`, `independent-label-consumer` and `retired-checkpoint`. A control run stayed unaffected. Ten old and current downstream receipts failed access checks. The surviving family member acquired a fresh split without the withdrawn representative. There were 6,999,979 remaining row values and zero reachable revoked artifacts.
- **Parity.** Independent deterministic reconstruction checked 55,999,979 payloads, keys and artifact digests across eight passes, including split assignments. All matched. The delivered module rechecked the full surviving stream after the run and passed a separate regression for model runs that consumed only an implicit family dependency.

The graph is an opt-in cache and publication boundary. Call `process_record` for whole-record checkpoints or `materialize` for declared columns. Recreate operator snapshots from files on each run. Existing shard tickets remain unchanged. A downstream writer must declare all dependencies, use live receipts and recheck access before publication. Revocation blocks managed graph reads. External copies, forensic storage erasure and model unlearning are outside this measurement.

### 4. Privacy and safety

Synthetic RGB tests covered text, a watermark and a coordinate overlay. Independent detector callbacks receive decoded frames. The audit groups track events and blocks even a single unconfirmed finding. The tests use synthetic detectors and provide no estimate of real OCR, face or plate recall.

Preflight found four idle GPUs, a maximum temperature of 34°C, 1,455 GiB available host RAM and a one-minute load of 0.08 across 256 logical CPUs. One GPU was visible to model inference. The allocator cap was 32 GiB and OMP used four threads. NodeHealthGuard sampled approximately once per second. Telemetry includes development runs.

| Safety measure | Observed |
|---|---:|
| Active GPUs at peak | 1 of 4 |
| Peak GPU memory | 5,239 MiB |
| Maximum GPU temperature | 58°C |
| Peak process RSS | 5.259 GiB |
| Peak million-row replay RSS | 110.5 MiB |
| Maximum normalized host load | 0.0293 |
| Minimum temporary and workspace free capacity | 1503.8 and 3208.6 GiB |
| GPU wall time for extraction | 0.0676 GPU·h |
| Guard samples and observed violations | 1,341 and 0 |

Process RSS excludes filesystem-backed storage. Database size after replay was 1.460 GiB. The simulated replay used no GPU.

## Three generations of self-training

[Aggregate results](benchmarks/v2_1/collapse_curves_v21.json)

**Reject both short-run selectors. The pilot did not establish broad 3D collapse by G3.** Full replacement left mean raw F@2% almost unchanged, but Uni3D-B coverage fell from 60 to 55 of 64 real neighborhoods and the number of exports with floaters rose from 47 to 59. At G3 the paired recursive-minus-fixed difference was −0.543 percentage points (pp), with a 95% interval of [−2.580, +1.087]. This interval permits both harm and improvement. History replay showed no clear advantage. The coverage change was −7.81 pp, while the change in floater incidence was +18.75 pp.

The 100-step and 300-step choices lost 5.388 and 5.653 pp against the best measured 1,000-step recipe. Keep full-run checks for recipe selection. Monitor fragmentation and coverage when replacing real targets. One training seed and one inference noise leave cross-seed stability open.

**Measured compute** was 6.7363 GPU·h across four nodes, capped at one active GPU per node. The other three GPUs on each node stayed at zero sampled usage. The hardware table below accounts for every guarded invocation.

![Raw F scores, geometry Vendi score, coverage, tail F score, paired confidence intervals and the ratio sweep](assets/v2_1/collapse_curves_v21.png)

### Paired GSO results

All 64 fresh families contribute to each comparison. Entries are left minus right in pp with 95% percentile intervals. Each of 10,000 bootstrap draws resamples the same family indices on both sides, with seed 42. The primary endpoint is raw F@2%. The intervals quantify variation across scans with the fitted adapters held fixed.

| Paired comparison | Raw F@2% | Curated F@2% | Raw F@1% |
| --- | ---: | ---: | ---: |
| Recursive G3 − fixed G3 | −0.543 [−2.580, +1.087] | −0.642 [−2.729, +1.091] | −0.445 [−2.139, +1.121] |
| Full G3 − real G0 | +0.081 [−2.847, +3.306] | +0.310 [−2.539, +3.475] | −0.194 [−2.666, +2.505] |
| Replay G3 − recursive G3 | +0.022 [−0.517, +0.517] | −0.209 [−0.741, +0.266] | −0.0004 [−0.697, +0.760] |

Across 64 families, full replacement increased the share of raw meshes with floaters by +18.750 pp [+9.375, +28.125]. Its geometry Vendi score rose from 28.85 to 29.25 while the multi-view score fell from 25.48 to 23.51. These secondary outcomes show why diversity alone cannot establish quality. The reported intervals are unadjusted for multiple comparisons.

### Matched generations

All paths begin at the same real-only G0. Full replacement uses only the previous generation. The other paths make 210 real and 90 synthetic draws per stage. Fixed always uses G0, recursive uses the last generation, and replay samples 45 each from G0 and G1 at G2, then 30 each from G0, G1 and G2 at G3. Identical interventions share a checkpoint, including all three mixed G1 cells and every fixed-teacher cell. Reuse supplies no extra independent replicates.

F scores and floater rates are percentages. CD is mean unsquared symmetric Chamfer distance divided by the reference diagonal. All reported outcomes use the same scans. The curated mesh drops zero-area faces and connected islands smaller than 1% of total area, preserving the largest component. The same filter applies to every export, with no score-based selection.

| Checkpoint | Raw F@2% | Raw F@1% | Raw CD | Floaters % | Curated F@2% | Curated F@1% | Curated CD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real G0 | 53.177 | 38.838 | 0.04704 | 73.44 | 52.889 | 38.599 | 0.04726 |
| Full G1 | 52.694 | 38.063 | 0.04802 | 73.44 | 53.040 | 38.232 | 0.04761 |
| Full G2 | 52.800 | 37.899 | 0.04795 | 79.69 | 52.781 | 37.875 | 0.04798 |
| Full G3 | 53.258 | 38.644 | 0.04712 | 92.19 | 53.199 | 38.651 | 0.04717 |
| Fixed G1–G3 and shared mixed G1 | 52.650 | 38.233 | 0.04749 | 67.19 | 52.639 | 38.240 | 0.04751 |
| Recursive G2 | 52.013 | 37.259 | 0.04811 | 75.00 | 51.698 | 37.000 | 0.04833 |
| Recursive G3 | 52.107 | 37.788 | 0.04774 | 68.75 | 51.997 | 37.718 | 0.04755 |
| Replay G2 | 52.397 | 37.901 | 0.04754 | 68.75 | 52.385 | 37.907 | 0.04758 |
| Replay G3 | 52.129 | 37.787 | 0.04785 | 73.44 | 51.788 | 37.552 | 0.04809 |

The 1,664 evaluation attempts cover 24 unique study checkpoints and two historical adapters. All 1,664 exported successfully. Failed exports contribute zero F and recall. CD and floaters require a valid mesh. The filter removes floaters by construction, so a zero curated floater rate is a property of the filter.

#### Diversity at matched sample count

Raw geometry uses Uni3D-B on 10,000 deterministic surface points with constant RGB. DINOv2-base sees four neutral clay views at 90° increments and 18° elevation. Its descriptor averages normalized CLS tokens and renormalizes the mean. The model was trained for geometry only. The table reports [Vendi](https://arxiv.org/abs/2210.02410) from the trace-normalized cosine Gram spectrum, and [density and coverage](https://proceedings.mlr.press/v119/naeem20a.html) in real 5-nearest-neighbor balls. Coverage is a percentage. Each embedding result uses the same 64 successful families.

| Checkpoint | Raw F@2% | 3D Vendi | 3D density | 3D coverage | View Vendi | View density | View coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real G0 | 53.177 | 28.854 | 0.800 | 93.75 | 25.480 | 0.863 | 87.50 |
| Full G1 | 52.694 | 28.207 | 0.831 | 90.62 | 25.312 | 0.781 | 85.94 |
| Full G2 | 52.800 | 28.705 | 0.819 | 87.50 | 24.542 | 0.787 | 87.50 |
| Full G3 | 53.258 | 29.249 | 0.728 | 85.94 | 23.510 | 0.806 | 85.94 |
| Fixed G1–G3 and shared mixed G1 | 52.650 | 28.196 | 0.878 | 93.75 | 25.734 | 0.781 | 85.94 |
| Recursive G2 | 52.013 | 28.692 | 0.816 | 90.62 | 25.913 | 0.797 | 85.94 |
| Recursive G3 | 52.107 | 29.552 | 0.831 | 95.31 | 25.345 | 0.819 | 85.94 |
| Replay G2 | 52.397 | 28.374 | 0.812 | 92.19 | 26.085 | 0.784 | 84.38 |
| Replay G3 | 52.129 | 28.939 | 0.791 | 90.62 | 25.446 | 0.787 | 85.94 |

The largest near-duplicate rate in either encoder and either scoring mode was 0.00%. A duplicate has another generated neighbor with cosine similarity ≥0.98. The aggregate tables contain both raw and curated distributions, with quality alongside them.

#### Structure retention

The buckets use the reference geometry alone and overlap across 43 scans. A thin rod requires elongated neighborhoods around at least 5 of 1,000 sampled points at a radius of 5% of the diagonal. A hollow shape has a void covering at least 2% of the slice box for four consecutive slices of a 96-cell voxelization. High genus requires at least two handles on a closed dominant component. These are automatic geometric proxies. Scan artifacts can change membership. Values below are raw whole-scan **F@2% / recall at 2% / pass rate**, all in percent. A pass requires F@2% ≥ 0.50.

| Checkpoint | Thin rod (6) | Hollow (32) | High genus (27) | Any tail (43) |
| --- | ---: | ---: | ---: | ---: |
| Real G0 | 52.2 / 54.1 / 33.3 | 54.4 / 55.8 / 46.9 | 47.9 / 49.3 / 40.7 | 53.4 / 54.7 / 46.5 |
| Full G1 | 58.2 / 59.3 / 50.0 | 55.4 / 55.9 / 50.0 | 46.6 / 46.5 / 44.4 | 53.7 / 53.9 / 51.2 |
| Full G2 | 58.4 / 59.7 / 50.0 | 55.2 / 55.5 / 50.0 | 46.3 / 46.4 / 37.0 | 53.5 / 53.9 / 46.5 |
| Full G3 | 58.2 / 60.5 / 50.0 | 55.5 / 56.1 / 50.0 | 46.4 / 46.9 / 37.0 | 53.9 / 54.5 / 46.5 |
| Fixed G1–G3 and shared mixed G1 | 52.9 / 54.5 / 33.3 | 54.9 / 56.5 / 46.9 | 46.7 / 47.9 / 37.0 | 52.8 / 54.0 / 44.2 |
| Recursive G2 | 53.1 / 54.7 / 33.3 | 53.7 / 55.2 / 46.9 | 47.4 / 48.7 / 40.7 | 52.0 / 53.2 / 44.2 |
| Recursive G3 | 57.6 / 58.9 / 50.0 | 53.8 / 55.0 / 46.9 | 46.4 / 47.5 / 37.0 | 52.1 / 53.0 / 44.2 |
| Replay G2 | 53.2 / 54.8 / 33.3 | 54.6 / 56.1 / 46.9 | 47.9 / 49.2 / 44.4 | 52.7 / 53.8 / 46.5 |
| Replay G3 | 57.8 / 58.8 / 50.0 | 53.8 / 54.9 / 46.9 | 46.3 / 47.2 / 37.0 | 51.9 / 52.7 / 44.2 |

In the replacement path, only the high-genus group lost recall at G1, from 49.28% to 46.54%. It ended at 46.93%, a paired G3 difference of −2.345 pp [−7.604, +1.597]. The six thin-rod scans are too few to generalize. No sustained decline in both tail quality and overall quality appeared across all three generations.

### Short-run forecasts

Six matched fixed-teacher recipes used a frozen 300-update G0 teacher. The 100-, 300- and 1,000-update adapters are checkpoints on the same trajectory per ratio. Short rankings were saved before scoring any long checkpoint. The aggregate file records that the short-rank seal was verified. The test ranks recipes by raw F@2% on the same 64 families across horizons. It evaluates direct rank transfer. There is no fitted response curve, separate validation on new families or cross-model claim.

| Synthetic draws | 100 updates | 300 updates | 1,000 updates | Shape-token share at 1,000 |
| --- | ---: | ---: | ---: | ---: |
| 0% | 53.935 | 53.177 | 51.308 | 0.00% |
| 10% | 53.503 | 53.481 | 51.043 | 10.06% |
| 20% | 53.078 | 52.892 | 52.403 | 19.79% |
| 30% | 53.314 | 52.650 | 52.636 | 28.57% |
| 50% | 53.545 | 52.677 | 54.673 | 48.30% |
| 100% | 52.791 | 52.694 | 56.696 | 100.00% |

| Horizon | Spearman ρ | Selected ratio | Best at 1,000 | Regret (pp) | Decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | -0.486 | 0% | 100% | 5.388 | Fail |
| 300 | -0.771 | 10% | 100% | 5.653 | Fail |

The preregistered rule requires median Spearman ≥0.7 and regret ≤0.5 pp. A single seed supplies the median. Regret is the best observed long-run F@2% minus the long-run result of the short-run choice. Both horizons fail both criteria. The 100% fixed-teacher recipe led at 1,000 updates with 56.696% F@2%. This does not establish the safety of repeated replacement.

#### Historical sensitivity

The published v1.2 original G arm and v1.3 10% arm scored 44.117% and 43.966% on 128 previously evaluated scans with three seeds and two noises. Reusing their seed-17 adapters with noise 0 on this new panel gave **54.587% and 53.584%**. Those adapters used 16 draws per update. The v1.3 synthetic pool came from Hunyuan3D-2mini. These adapters provide a separate sensitivity check. All six matched 1,000-step anchors were trained anew to preserve the teacher, budget and test set.

### How to reproduce the pilot

The input manifest binds 178 CC BY 4.0 and two CC0 [Objaverse](https://huggingface.co/datasets/allenai/objaverse) originals from the verified G arm. Their effective geometry, original conditioning image and view-zero camera hashes were checked. The evaluation panel comes from [Google Scanned Objects](https://fuel.gazebosim.org/1.0/GoogleResearch/models) by Google Research, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We checked 72 new public candidates against 501 historical records spanning the previous pilot, confirmation, calibration and development inventories. Grouping uses product aliases, available GTINs, lineage fields, content hashes and normalized geometry fingerprints. Unknown foundation-model pretraining overlap remains possible.

Each stage begins with a fresh attention LoRA on the frozen TRELLIS.2-4B base. Sparse structure and shape use ranks 8 and 16, bf16 flows, gradient checkpointing, AdamW at 0.0001 and one draw per update. All paths reuse the conditioning order, times, dropout and per-draw noise. Each parent prediction is exported as a native mesh, transformed to the locked object frame, converted to a dual grid and re-encoded by both frozen VAEs. The 734 required targets all succeeded on the first attempt. There are 180 distinct original draw families and 172.30 effective ancestors per 300-update schedule, measured by exponentiating the entropy of family draw counts. This measure tracks sampling ancestry only.

| Checkpoint | Real draws | Synthetic draws | All shape tokens | Synthetic token share |
| --- | ---: | ---: | ---: | ---: |
| Real G0 | 300 | 0 | 697,898 | 0.00% |
| Full G1 | 0 | 300 | 635,147 | 100.00% |
| Full G2 | 0 | 300 | 631,106 | 100.00% |
| Full G3 | 0 | 300 | 614,205 | 100.00% |
| Fixed G1–G3 and shared mixed G1 | 210 | 90 | 682,727 | 27.64% |
| Recursive G2 | 210 | 90 | 683,688 | 27.74% |
| Recursive G3 | 210 | 90 | 683,403 | 27.71% |
| Replay G2 | 210 | 90 | 683,866 | 27.76% |
| Replay G3 | 210 | 90 | 684,101 | 27.79% |

Evaluation uses a 512 px textured view at azimuth 0° and elevation 18°, frozen conditioning, 12 sampling steps per flow and guarded 512-grid mesh decoding. A development-set yaw of −90° is fixed across all predictions. Independent AABB centering and uniform scaling precede exact nearest-neighbor queries on 50,000 independently sampled points per surface. Distances use the reference diagonal. No test-pair registration is fitted.

Use the [release implementation](../meshforge/collapse/bootstrap_collapse.py) from study revision `b0ebe99`. The module example shows how to verify the G cache, seal the panel, train and score with the guard, and regenerate the summary. The aggregate tables cover all 24 study adapter pairs, the draw and token totals, matched scores, forecast cells and paired intervals. The pilot uses [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), [Uni3D](https://huggingface.co/BAAI/Uni3D) and [DINOv2](https://huggingface.co/facebook/dinov2-base). The original studies are documented in the [v1.2 report](https://github.com/sjmshsh/MeshForge/blob/16c0643103e47dde0d0203eda6d95f4b55023de6/docs/TECHNICAL_REPORT_V1_2.md) and [v1.3 report](https://github.com/sjmshsh/MeshForge/blob/16c0643103e47dde0d0203eda6d95f4b55023de6/docs/TECHNICAL_REPORT_V1_3.md).

### Hardware and accounting

Every node passed preflight with four idle NVIDIA RTX PRO 5000 72GB Blackwell GPUs. The core run started on node A. Independent recipe fits and evaluation later ran concurrently on four nodes, each restricted to one GPU. All nodes used four OpenMP threads. The three unused devices on each node recorded zero MiB and zero utilization throughout. The final check found all 16 devices idle. NodeHealthGuard recorded 22,594 samples and no trips. Summed guarded time includes model initialization, feedback, guarded CPU scoring and the two historical checks.

| Node | GPU·h | Samples | Peak VRAM (MiB) | Max °C | Peak RSS (GiB) | Peak load / CPU | Min free temp / work (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2.90991 | 9,879 | 13369 | 74 | 16.624 | 0.06094 | 1488.9 / 3328.7 |
| B | 1.24671 | 4,158 | 12653 | 68 | 10.738 | 0.02271 | 1501.0 / 2866.8 |
| C | 1.21074 | 3,979 | 12671 | 72 | 11.156 | 0.11189 | 1263.7 / 2856.4 |
| D | 1.36890 | 4,578 | 13047 | 74 | 12.164 | 0.02245 | 1507.4 / 3189.2 |

Limits were 12 GPU·h total, a 40 GiB VRAM target with a 48 GiB hard ceiling, 32 GiB process RSS, temperature below 78°C, one-minute load per logical CPU below 0.20, and at least 120 GiB free on both local disks. The torch allocator was capped at 37 GiB. The largest observed interval between guard samples was 2.553 seconds. Hardware peaks are sampled values. The separate CPU-only holdout build peaked at 1.201 GiB RSS. All 1,664 saved evaluation files passed SHA-256 checks. A separate process recomputed the first raw and curated scan for each of the 26 checkpoints and exactly matched F@1%, F@2%, recall, Chamfer and floater status.
