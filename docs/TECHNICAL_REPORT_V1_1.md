# MeshForge v1.1.0 · 4D counterfactual occlusion in driving scenes

[English guide](../README.md) · [中文指南](../README_CN.md) · [Offline figure inputs](benchmarks/v1_1/README.md) · [3D technical report](TECHNICAL_REPORT_V1.md)

## What moved when the roof went up

A detector can report a car later because the camera sees it later, because recognition takes longer after the car emerges, or both. MeshForge measures these times separately. It replays one scene with two nested foreground vehicle shapes, renders the background target alone to measure its full silhouette and sends only RGB to the detector.

**The most pronounced geometric delay added no detector lag.** In the front view below, a 0.8 m increase in roof height postponed both emergence and detection by 500 ms. The only observed increase in post-emergence lag came from a different drive, where the camera saw the target 100 ms later and the detector confirmed it 300 ms later.

![Three matched timestamps showing low and tall roofs, target visibility and FCOS hits, plus a separate rejected calibration control](assets/v1_1/counterfactual_4d_showcase.png)

*Figure 1. The low roof exposes 50.66% of the target at 1.3 s. The raised roof exposes 36.57% at the same tick and crosses 50% at 1.8 s. Gold marks visible pixels within the white isolated silhouette. Hits before emergence remain visible on the timeline but cannot start a confirmed detection. The registration control below uses another drive.*

The study contains **124 verified source pairs from 66 drives**, with three camera views each. At the primary 50% threshold, only **12 of 372 camera pairs from 11 drives** had an onset on each side. In that subset mean visibility delay was +58.3 ms, median delay was 0 ms, and mean extra detector lag was +16.7 ms (paired 95% interval [0, 54.5]). Nine pairs had no change in either measure. A separate training study had only three eligible test drives and one hard case. Its four arms tied on recall within 0.5 s. The frame-level differences warrant investigation, especially the added false positives from targeted sampling.

## Public geometry and data selection

NVIDIA, [PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56) (CDD), Hugging Face revision `b405b5dea2a4e2e014d7c77d5ea5a28e77febf56`, [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). MeshForge selected, resampled and transformed the public geometry, isolated two moving actors, fitted the road and rendered the intervention. **All vehicle and road appearance is procedurally reconstructed** with original MeshForge vehicles and roads under [Apache-2.0](../LICENSE). [Furry Clouds by Poly Haven](https://polyhaven.com/a/furry_clouds) provides [CC0](https://creativecommons.org/publicdomain/zero/1.0/) lighting. The clean-room workflow used no source video, sensor imagery, LiDAR or private driving data.

The acquisition took the lexicographically first aligned clip per drive, then the first 128 drives. It verified the pinned repository, revision, license and all 768 TAR files against the upstream SHA-256 values. The six streams were `pose`, `vehicle_pose`, `pinhole_intrinsic`, `all_object_info`, `3d_lanes` and `3d_road_boundaries`. Together they occupied 1,798,492,160 bytes. Each clip contributed frames 0 through 69 at stride three from a 30 Hz source, giving 24 timestamps at 10 Hz over 2.3 s.

The first ego pose defines a local forward-left-up coordinate frame. OpenCV pinhole axes point right, down and forward. Resizing the intrinsic calibration to 960 × 540 preserves pixel centers. For each principal coordinate and its corresponding scale factor, the adjustment is

$$
c'=(c+0.5)s-0.5.
$$

All 128 sequence audits passed across 9,216 camera samples, 91,272 track states and 115,141 map elements. Maximum rotation determinant error was 8.68257 × 10⁻⁸ and maximum mount or composition drift was 8.02533 × 10⁻¹¹ m.

### From projected overlap to a measured event

Screening considered 335,136 ordered track pairs. Both boxes needed all eight corners at depths of 1–60 m, clipped width and height of at least 16 pixels, and a target center more than 3 m behind the occluder. The same camera had to sustain projected intersection over union (IoU) of at least 0.10 for three consecutive samples. The longest run won, with mean IoU breaking ties. Each clip contributed up to four pairs. Independent corner reprojection checked 3,129 retained timestamps.

| Selection stage | Source pairs | Drives |
| :---: | :---: | :---: |
| Geometric candidates | 223 | 83 |
| Both tracks span the full grid | 154 | 68 |
| Complete vehicle pairs | 152 | 66 |
| Selected and rendered | 124 | 66 |
| Passed replay QC | 124 | 66 |
| Both sides emerge in at least one camera at 30% | 13 | 12 |
| Both sides emerge in at least one camera at 50% | 12 | 11 |
| Both sides emerge in at least one camera at 70% | 9 | 9 |

The initial target counts were 178 automobiles, 17 heavy trucks, 26 trailers, one person and one rider. The production study covers vehicles only. Selection first favored one candidate per eligible drive, then balanced the 0.4 m and 0.8 m increments at 62 pairs each. Approximate projected silhouettes favored moving overlaps and likely emergence before detector inference. The original mining views were 61 front wide, 51 cross left and 12 cross right. The selection enriches changing occlusions, so its event frequency cannot estimate prevalence in CDD.

## Metric replay and quality control

Each sequence binds timestamped cameras and tracks to its upstream rights. A digest of the canonical sequence record, including its trailing newline, ties both interventions to the same input. The renderer checks the sequence identity and digest, ancestor licenses, derivative and redistribution permissions, export flags and lighting hash. The merge reconciles pair ownership, provenance and QC across ranks before evaluation.

The replay fixes the ego trajectory, camera calibrations, actor XY trajectories, headings and base box dimensions. A shared plane fitted to ego positions and actor bottoms limits grade to 12%. Nearby lane markings project onto that plane. Both vehicles are seated before the intervention. Absolute vertical adjustments were 0.0280 m at the median and 0.1490 m at P95. Projection and contact residuals measure the adjusted models. They cannot validate the original box heights. Trucks and trailers also use procedural proxies. All other traffic is absent.

Variant A uses the original roof. Variant B extends it upward from a fixed contact anchor, with geometry containing A. A bundle carries RGB, float32 optical-axis depth in metres, uint32 instance IDs, a visible target mask and an independently rendered target-only mask. The two masks share the sensor grid. A lost target pixel must belong to the occluder in B, and its depth there must be positive and nearer than the target depth in A. This test localizes the geometric cause of each changed pixel. It does not make a detector's internal response identifiable.

### Controls before production

Three original procedural benchmarks covered a straight overtake, a curve and adjacent lanes. All nine camera tracks showed 100–300 ms of delay at 50% visibility after a 0.8 m roof rise, with a 200 ms median. All 136,080 changed target pixels were lost to the nearer vehicle, with zero gains. All 216 paired camera frames passed the area and in-frame gates. A 10 m plane measured 10.0 m with unequal focal lengths and an off-center principal point. A separate clipped target with only 38.63% or 47.02% in frame was excluded even when the entire in-image portion was visible.

Four persistent OptiX processes rendered 864 bundles in 188.697071 s, including repeats and paint controls at every timestamp. With 12 denoised samples this produced 4.578767 bundles/s. The corner error P95 was 0.000190503 px over 13,824 corners. These designed fixtures and the smaller detector smoke test below are excluded from every CDD result.

### Production measurements

Four nodes with 16 NVIDIA RTX PRO 5000 72 GB Blackwell GPUs ran Blender 4.5.18 LTS, Cycles OptiX, eight denoised RGB samples, an independent isolated pass, seed 41, HDRI strength 1.35 and eight threads per process. A persistent worker owned an entire pair. Four control pairs cost twice as much in the scheduler. Each node processed 31 pairs. Local staging allowed the next render to overlap quality checks and publication. The merge rejected missing, duplicated or misplaced results.

The run published 17,856 A/B bundles and 576 control bundles, **18,432 total**. End-to-end time including QC and shared publication was 802.407 s, or 22.971 bundles/s and 556.33 source pairs/h. An independent readback checked the formats, target IDs and mask counts of 92,160 channel files occupying 85,641,961,809 bytes.

| Measurement | Observed | Gate or interpretation |
| :---: | :---: | :---: |
| A/B corner projection error, pooled P95 | 0.0019256 px | Pair P95 ≤ 1 px |
| A/B tire contact against ray casts, pooled P95 | 0.000001232 m | Pair P95 ≤ 0.05 m |
| Minimum A/B isolated-mask IoU | 1.000000 | ≥ 0.9999 |
| Minimum unoccluded vs isolated IoU | 1.000000 | ≥ 0.99 across 651 views including 124 road-plus-target checks |
| Target pixels lost / gained / unattributed | 91,340 / 0 / 0 | 100.00% directly attributed |
| Depth, ID or mask differences in A/A and paint controls | 0 px | Four controlled pairs |
| A/A RGB differences | 19,475 / 149,299,200 px | Maximum channel deviation 1 / 255 |
| Paint-only RGB differences | 495,720 px | Appearance changed |
| Axis, scale and time fault rejections | 2,931 / 2,931 per fault | All three fault types rejected |

The projection criterion bounds a percentile. The pooled maximum was 268.5695 px across 184,704 measured corners, so small P95 error does not bound the tail. Repeated RGB was not bitwise identical. Pairs without explicit repeats or paint controls have no measured results for those tests.

For a separate negative control, a copy of pair `1f30e016e29917f81853d870` had its measured foreground corners shifted 24 px horizontally in 48 left-camera views. The pooled error P95 rose from 0.0024 to 24.0001 px. Only the projection check failed. The altered copy in Figure 1 was excluded from the production counts.

## Fixed-workload scaling

The scaling test holds eight source pairs from eight drives constant. Each setting produces 8 × 2 variants × 24 timestamps × 3 cameras = 1,152 bundles with the same channels and production renderer settings. Cold workers start a fresh Blender process per pair. Persistent workers rebuild the scene and reuse the process. Within each mode, efficiency compares the observed rate with linear scaling from one GPU.

$$
r_n=\frac{1{,}152}{T_n}, \qquad \eta_n=\frac{r_n}{n\,r_1}.
$$

| Workers | GPUs | Nodes | Wall s | Bundles/s | Pairs/h | Efficiency |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Persistent | 1 | 1 | 760.851202 | 1.51409 | 37.852 | 100.00% |
| Cold | 1 | 1 | 753.338111 | 1.52919 | 38.230 | 100.00% |
| Persistent | 4 | 1 | 205.177260 | 5.61466 | 140.366 | 92.71% |
| Cold | 4 | 1 | 211.669990 | 5.44243 | 136.061 | 88.98% |
| Persistent | 12 | 3 | 73.338068 | 15.70808 | 392.702 | 86.45% |
| Persistent | 16 | 4 | 72.217156 | 15.95189 | 398.797 | 65.85% |

The timer includes startup, device selection, render passes, local writes, channel checks, atomic publication and shutdown. Input staging, transfer, QC and cleanup fall outside it. Across nodes the interval spans the first synchronized rank start through the last finish. The two timing protocols and work assignments differ, so the production rate is unsuitable for computing fixed-workload efficiency.

At 12 GPUs the 24 timestamps divided evenly. With 16 GPUs each node gave its four workers 2, 2, 1 and 1 timestamps. The longest shard limited throughput. Persistent divided by cold throughput was **0.9901× on one GPU and 1.0316× on four**. Each setting ran once on separate hosts. The small differences cannot establish a general persistence advantage.

![Two scaling curves, cold ratios and the timing difference estimates with their confidence intervals and event counts](assets/v1_1/scaling_and_causal_lag_4d.png)

*Figure 2. Fixed-workload throughput increased from 15.70808 to 15.95189 bundles/s between 12 and 16 GPUs. The lower panel describes a different experiment, the frozen detector on all jointly observed 50% onsets. Only one of the 12 events changed the detector’s lag. Whiskers represent paired drive-level intervals for timing.*

## Visibility, emergence and censoring

Visibility divides the visible target pixels by the target-only pixels inside the same image. A valid frame at this resolution requires at least 256 isolated pixels and at least 80% of the silhouette in frame. Overscan distinguishes a truncated object from a fully visible but tiny one. Unmeasured outside area disqualifies a sample for onset.

$$
v(t)=\frac{\lvert M_\mathrm{visible}(t)\rvert}{\lvert M_\mathrm{isolated}(t)\rvert}.
$$

Three consecutive valid samples below 20% establish occlusion. The first of three consecutive valid samples at or above the chosen threshold marks emergence. Intermediate visibility may bridge the runs. Invalid frames reset the history. A high run at the start is already visible. A fully valid, sufficiently long window with established occlusion, no confirmed emergence and a final below-threshold tick counts as always occluded. Other incomplete histories, including a first high run without the required low run, count as missing valid history. Missing times stay undefined. Observations lie on a 100 ms grid, though means and interpolated quartiles can fall between ticks.

Each status cell lists **emerged / already visible / always occluded / missing valid history**. Delay is raised minus original in milliseconds. The first table counts all 372 camera pairs.

| τ | Status A | Status B | Paired onsets | Mean ms | Median ms | Q1 to Q3 ms | IQR ms |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.3 | 13 / 84 / 12 / 263 | 14 / 84 / 12 / 262 | 13 | 53.8 | 0.0 | 0.0 to 100.0 | 100.0 |
| 0.5 | 12 / 62 / 14 / 284 | 13 / 56 / 16 / 287 | 12 | 58.3 | 0.0 | 0.0 to 25.0 | 25.0 |
| 0.7 | 10 / 33 / 18 / 311 | 13 / 30 / 20 / 309 | 10 | 10.0 | 0.0 | 0.0 to 0.0 | 0.0 |

The distribution matters more than the average. At 50% only three camera pairs shifted. At 70% one source pair contributes two camera observations, so 10 paired camera onsets correspond to nine source pairs.

| τ | 0 ms | 100 ms | 400 ms | 500 ms |
|:---:|:---:|:---:|:---:|:---:|
| 0.3 | 9 | 3 | 1 | 0 |
| 0.5 | 9 | 2 | 0 | 1 |
| 0.7 | 9 | 1 | 0 | 0 |

Restricting the calculation to the original mining camera leaves 124 observations and changes the set of eligible onsets.

| τ | Status A | Status B | Paired onsets | Mean ms | Median ms | Q1 to Q3 ms | IQR ms |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.3 | 12 / 64 / 11 / 37 | 13 / 64 / 11 / 36 | 12 | 58.3 | 0.0 | 0.0 to 100.0 | 100.0 |
| 0.5 | 11 / 45 / 12 / 56 | 12 / 41 / 14 / 57 | 11 | 63.6 | 0.0 | 0.0 to 50.0 | 50.0 |
| 0.7 | 8 / 23 / 16 / 77 | 11 / 21 / 18 / 74 | 8 | 12.5 | 0.0 | 0.0 to 0.0 | 0.0 |

## Frozen RGB detection

Torchvision FCOS-ResNet50-FPN COCO_V1 processed every one of the 17,856 A/B images. The inference transform retained 960 × 540 before padding. Masks, IDs, geometry and timestamps were excluded from the network input. Instance IDs generated tight visible boxes for both actors. A single visible pixel suffices for a frame-level target. The detector matches predictions greedily by confidence within road-user groups, one prediction per box, at confidence ≥ 0.35 and visible-box IoU ≥ 0.50.

Starting at visibility onset, two consecutive target hits confirm a detection at the first hit. Lag measures elapsed scene time from emergence to that detection. It is distinct from compute latency. For a camera pair with both events on both sides, the decomposition is exact.

$$
\begin{aligned}
\mathrm{lag}_s &= t_{\mathrm{det},s}-t_{\mathrm{vis},s}, \qquad s\in\{A,B\}, \\
\Delta t_\mathrm{det} &= \Delta t_\mathrm{vis} + \Delta\mathrm{lag}, \qquad \Delta x=x_B-x_A.
\end{aligned}
$$

The 0.5 s recall endpoint counts a confirmed first hit at most 0.5 s after emergence. A detection miss counts as a failure. Short follow-up is flagged. For 12 paired camera onsets the outcome counts were 12 jointly detected, zero A-only detections, zero B-only detections and zero missed on both. The 360 remaining camera pairs stay in frame metrics and censoring counts. Of these, 359 had neither onset and one had only a B onset, detected at the same 2.0 s tick. The output flag `censored` covers missing visibility and unconfirmed detection. Inspect `status` and `t_vis` before labeling a miss.

| Visibility and detection accounting | A | B |
|:---:|:---:|:---:|
| Observed onsets / all tracks | 12 / 372 | 13 / 372 |
| No measured onset | 360 | 359 |
| Confirmed detection within 0.5 s / measured onsets | 12 / 12 | 13 / 13 |
| No confirmed detection after measured onset | 0 | 0 |
| Target hits / frames with a visible target | 2,248 / 3,340 | 1,956 / 3,261 |
| Unmatched predictions / all images | 4,009 / 8,928 | 5,166 / 8,928 |

### Inference and denominators

The reported 95% confidence intervals use 1,000 paired multinomial bootstrap draws, seed 0, resampling whole parent drives with replacement. Each draw retains all sampled cameras, source pairs, roof variants and, for training contrasts, all three seeds. Ratios are recomputed within each draw. Undefined draws are excluded per metric. Timing resamples parents with paired onsets. All-image summaries and pooled training recall resample the full corresponding evaluation split. Joint detection time and lag require both detections. Percentage differences below use percentage points and unrounded rates.

| Metric | A [95% CI] | B [95% CI] | B − A [95% CI] |
|:---:|:---:|:---:|:---:|
| Visibility onset (s) | 1.217 [1.000, 1.450] | 1.275 [1.025, 1.536] | 0.058 [0.000, 0.150] |
| Joint detection onset (s) | 1.242 [1.018, 1.491] | 1.317 [1.055, 1.591] | 0.075 [0.000, 0.182] |
| Joint detection lag (ms) | 25.0 [0.0, 63.6] | 41.7 [0.0, 90.9] | 16.7 [0.0, 54.5] |
| Recall within 0.5 s (%) | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| FP/frame on paired onset tracks | 0.79167 [0.47913, 1.16667] | 0.90278 [0.65697, 1.21989] | 0.11111 [-0.22436, 0.33712] |
| Detection misses (%) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Follow-up below 0.5 s (%) | 8.33 [0.00, 27.27] | 8.33 [0.00, 27.27] | 0.00 [0.00, 0.00] |
| Visible-frame recall (%) | 67.31 [61.78, 72.95] | 59.98 [53.59, 66.11] | -7.32 [-10.91, -3.47] |
| FP/frame on all images | 0.44904 [0.38821, 0.51191] | 0.57863 [0.52058, 0.64296] | 0.12959 [0.09124, 0.16558] |

Mean detection time moved by +75.0 ms. The **+58.3 ms visibility delay** had a 95% interval [0, 150.0] ms. The remaining **+16.7 ms lag change** had interval [0, 54.5] ms. All 1,000 lag draws were defined. Only 960 had enough variation in visibility delay to fit a slope. The descriptive slope of Δlag on Δt_vis was 0.036 [−0.031, 2.000]. A general dose-response conclusion would exceed the evidence. The timing subset is selected on joint emergence and detection.

<details>
<summary>All 12 paired events at 50% visibility</summary>

| Drive | Camera | Vis A s | Vis B s | Δvis ms | Det A s | Det B s | Lag A ms | Lag B ms | Δlag ms |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0c8d205a | Left | 1.3 | 1.3 | 0.0 | 1.3 | 1.3 | 0.0 | 0.0 | 0.0 |
| 009bb512 | Left | 1.9 | 1.9 | 0.0 | 1.9 | 1.9 | 0.0 | 0.0 | 0.0 |
| 0dae986c | Right | 0.5 | 0.5 | 0.0 | 0.5 | 0.5 | 0.0 | 0.0 | 0.0 |
| 149a4390 | Front | 1.3 | 1.8 | 500.0 | 1.3 | 1.8 | 0.0 | 0.0 | 0.0 |
| 05ff231a | Right | 1.8 | 1.8 | 0.0 | 2.0 | 2.0 | 200.0 | 200.0 | 0.0 |
| 12293ff0 | Left | 1.1 | 1.1 | 0.0 | 1.1 | 1.1 | 0.0 | 0.0 | 0.0 |
| 1e4229f3 | Front | 1.4 | 1.4 | 0.0 | 1.4 | 1.4 | 0.0 | 0.0 | 0.0 |
| 07b2e448 | Right | 1.2 | 1.3 | 100.0 | 1.2 | 1.5 | 0.0 | 200.0 | 200.0 |
| 10f2b9f1 | Front | 0.9 | 0.9 | 0.0 | 1.0 | 1.0 | 100.0 | 100.0 | 0.0 |
| 08bc010a | Left | 0.9 | 0.9 | 0.0 | 0.9 | 0.9 | 0.0 | 0.0 | 0.0 |
| 0c8d205a | Left | 0.7 | 0.7 | 0.0 | 0.7 | 0.7 | 0.0 | 0.0 | 0.0 |
| 0f4217eb | Front | 1.6 | 1.7 | 100.0 | 1.6 | 1.7 | 0.0 | 0.0 | 0.0 |

Drive IDs are abbreviated. Two left-camera pairs belong to the same drive, `0c8d205a`.

</details>

Drive `149a4390` accounts for the 500 ms example in Figure 1. On `07b2e448`, the 100 ms visibility delay coincided with 200 ms of extra detection lag. That single observation accounts for the entire positive mean Δlag. Across the broader set of visible target frames, recall fell **7.32 percentage points** on B while false positives rose **0.12959 per image**. The intervention changes which frames contain a visible target and therefore changes the recall denominator.

A separate 256 × 256 synthetic smoke test illustrates why detection and visibility must be counted separately. The frozen detector missed both sides of all six toy pairs, making lag undefined. All 12 fine-tuned trials saturated 0.5 s recall on only three independent test parents. The measured 509.75 frames/s covered in-memory inference and prediction transfer at that smaller resolution. It is outside the production timing study.

## Matched four-arm training study

Before detector inference, parent drives were split once with seed 117, stratified by availability of hard, other or no paired emergence. Both roof variants, all cameras and any additional variants follow their parent. No test predictions or test distance bins were used to choose samples, thresholds or models. The validation split remained unused.

| Split | Drives | Source pairs |
|:---:|:---:|:---:|
| train | 40 | 74 |
| val | 10 | 23 |
| test | 16 | 27 |

All trials started from the same verified COCO checkpoint. The backbone stayed frozen in evaluation mode. The 4,946,016-parameter FCOS head trained for two epochs on 512 distinct RGB frames per seed, batch size 8, for 128 optimizer updates. AdamW used learning rate 0.0001 and weight decay 0.0001. No online augmentation was applied. Seeds 17, 23 and 41 vary optimization and selection on a single held-out split.

The training pool contains valid timestamps in the original mining camera. One of 40 training drives had no valid ticks. The other 39 supplied 1,378 original frames, 1,378 base swaps and 693 diverse swaps. Additional A/B rendering produced one accepted diverse variant per contributing training drive. The sampler's `l1_fixed` tier uses original procedural occluders with length/width factors of 0.92/0.95, 0.97/0.89 or 0.88/0.98 and changed paints. It preserves the base height, roof increment and contact anchor. This treatment tests procedural diversity. It cannot isolate the effect of repairing third-party defects.

| Arm | Training frames |
| :---: | :---: |
| A · `original_replay` | Random frames with the original roof. |
| B · `pass_only_random_swap` | Random base swaps with the assigned roof increment. |
| C · `repaired_diverse_random_swap` | Random base and diverse swaps, matching B's exact joint height and six-tick window quotas for each seed. |
| D · `occlusion_gap_targeted_swap` | Same expanded pool and count as C, giving priority to gaps in the training originals. |

D groups the fraction of the 24 timestamps that are valid and below 20% visibility into four equal-width bins. It combines them with 10 m range bins and 2 m absolute camera-lateral bins, filling the least represented combinations first. Its distribution need not match C's. D reached 148 training bins in every seed compared with C's 130–141, while drawing from fewer distinct drives (30–32 versus 38–39).

### Held-out results

Each trial evaluated the same 27 source pairs from 16 test drives in all three cameras. Only three camera pairs from three drives had paired 50% onsets. A hard case requires at least six consecutive valid A samples below 20% visibility. Only one paired onset from one test drive qualified. Here the letters A–D label training policies. Each model evaluates **both** roof variants.

![Four matched training policies with post-emergence recall, visible-frame recall, false positives per image and the D minus C contrast](assets/v1_1/four_arm_4d_eval.png)

*Figure 3. Recall within 0.5 s saturated on the overall and hard slices. Visible-frame recall was numerically highest with targeted swaps, while diverse random swaps produced fewer false positives. Whiskers show 95% intervals from paired resampling of test drives.*

Recall within 0.5 s pools both sides of paired emergence events and retains detection misses. Visible-frame recall divides matched target boxes by all frames with a visible target, including views without onset. FP/frame divides unmatched predictions by all test images. The lag column gives the raised-minus-original lag on jointly detected tracks within each policy. An adjacent-arm lag comparison requires all four detections for the same pair and seed. Percentage-point contrasts retain eligible pairs regardless of detection.

| Arm or difference | Hard 0.5 s (%) | Overall 0.5 s (%) | Visible frames (%) | FP/frame | Δlag (ms) | Lag draws |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 79.75 [71.97, 86.87] | 0.51089 [0.36625, 0.71264] | 11.1 [0.0, 33.3] | 1000 |
| B | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 81.95 [74.08, 88.80] | 0.37294 [0.26300, 0.54288] | 0.0 [0.0, 0.0] | 1000 |
| C | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 81.25 [73.90, 87.82] | 0.35502 [0.22837, 0.54588] | 0.0 [0.0, 0.0] | 1000 |
| D | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 82.62 [74.96, 89.11] | 0.42953 [0.30701, 0.58862] | 22.2 [0.0, 66.7] | 1000 |
| D − C | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.37 [-0.60, 3.13] | 0.07450 [0.00018, 0.15184] | 22.2 [0.0, 66.7] | 1000 |
| C − B | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.70 [-1.60, 0.31] | -0.01792 [-0.05448, 0.02508] | 0.0 [0.0, 0.0] | 1000 |
| B − A | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 2.20 [0.36, 4.14] | -0.13795 [-0.22299, -0.07815] | -11.1 [-33.3, 0.0] | 1000 |

Only 966 of 1,000 all-drive bootstrap draws contained a paired onset and 648 contained a hard paired onset. Every observed event succeeded, so every defined recall draw also reached 100%. A zero-width interval at that ceiling gives no precision about generalization from a single hard drive. Additional seeds do not increase the number of independent drives.

- **D − C** changed visible-frame recall by +1.37 pp [−0.60, +3.13]. The interval includes zero. FP/frame increased by +0.07450 [0.00018, 0.15184], and paired lag increased by +22.2 ms [0.0, 66.7]. Targeting yielded no observed improvement on the primary endpoint.
- **C − B** was inconclusive for both frame metrics. The comparison changes procedural appearance and dimensions together.
- **B − A** increased visible-frame recall by +2.20 pp [0.36, 4.14] and reduced FP/frame by 0.13795. Those results concern this specific held-out replay distribution.

<details>
<summary>All training seeds and detection outcomes on paired onsets</summary>

| Arm | Seed | Diverse frames | Gap bins | Mean loss | Joint / A only / B only / neither | 0.5 s (%) | FP/frame |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A | 17 | 0 | 124 | 0.86836 | 3 / 0 / 0 / 0 | 100.00 | 0.64635 |
| A | 23 | 0 | 120 | 0.86044 | 3 / 0 / 0 / 0 | 100.00 | 0.54964 |
| A | 41 | 0 | 118 | 0.86136 | 3 / 0 / 0 / 0 | 100.00 | 0.33668 |
| B | 17 | 0 | 133 | 0.87807 | 3 / 0 / 0 / 0 | 100.00 | 0.31996 |
| B | 23 | 0 | 142 | 0.87840 | 3 / 0 / 0 / 0 | 100.00 | 0.55993 |
| B | 41 | 0 | 138 | 0.86956 | 3 / 0 / 0 / 0 | 100.00 | 0.23894 |
| C | 17 | 158 | 141 | 0.86035 | 3 / 0 / 0 / 0 | 100.00 | 0.31507 |
| C | 23 | 158 | 136 | 0.87127 | 3 / 0 / 0 / 0 | 100.00 | 0.33745 |
| C | 41 | 166 | 130 | 0.86505 | 3 / 0 / 0 / 0 | 100.00 | 0.41255 |
| D | 17 | 164 | 148 | 0.89153 | 3 / 0 / 0 / 0 | 100.00 | 0.47505 |
| D | 23 | 175 | 148 | 0.90117 | 3 / 0 / 0 / 0 | 100.00 | 0.54630 |
| D | 41 | 165 | 148 | 0.90376 | 3 / 0 / 0 / 0 | 100.00 | 0.26723 |

The A-only and B-only columns refer to detections on the low and raised roofs. FP/frame covers the full held-out set.

</details>

These are exploratory comparisons across related outcomes without multiple-comparison correction. Independent drives with measured emergence are the limiting resource. The two-vehicle scenes omit other road users and reconstruct appearance. The study cannot establish generalization to natural camera imagery or a production-road safety benefit.

## Release inspection

The standalone checker examines tracked and unignored additions, binary strings, paths, JSON and JSON Lines, Parquet schema and metadata, PNG chunks and checksums, JPEG metadata, MP4 boxes, and ZIP and TAR members including nested archives. It validates public manifest rights and recursively checks embedded ancestry. Deep mode includes the index, commit identities and messages, and file versions introduced by reachable diffs, including versions later deleted. External deny rules can remain outside the checkout.

All 44 adversarial rejection cases passed. They include a disallowed address in Parquet metadata, a sensitive ZIP member name, a home path in PNG text, restricted ancestry inside a mixed manifest and unsafe versions found only in Git. A clean multiformat export serves as the acceptance control. The release plates use only 8-bit RGB PNG headers, compressed image data and end markers. The drawing code checks label collisions and rejects outputs of 1,500,000 bytes or larger.

```sh
python3 scripts/sanitize_check.py --deep --since v1.0.0
python3 scripts/sanitize_check.py --deep --root docs/assets
python3 scripts/sanitize_check.py --history
```

The first two commands cover the release range and current figures. A standalone archive scan uses `--deep --root` on the archive itself or its extracted tree. The last command intentionally includes all history reachable from HEAD. It reports five inherited findings and exits 1. The public v0.1.0 commit `4d46583` contains two old checker literals and two PNGs with Matplotlib software text. The v0.1.1 commit `cad581f` contains one such PNG. Public history remains intact. A zero-finding scan applies only to the inspected inputs and rules. It cannot verify the truth of source declarations or read arbitrary information encoded in image pixels.

## Replay the study

### Redraw and verify offline

From the source root, install `.[dev]` and run the commands in the [figure guide](benchmarks/v1_1/README.md). The published extracts include the measured frame index and all 12 lists of selected row indices. The release tests recompute the selections, check the scaling rates against the timers and derive the paired means from the 12 event rows. The rendered corpus and model weights are separate.

### Recreate the public subset

Use a fresh output directory and the pinned CDD archives. The example runs from the source root. The measured detector environment used PyTorch 2.9.0, Torchvision 0.24.0 and CUDA 12.8. Set `BLENDER_EXECUTABLE` to Blender 4.5.18 LTS or put it on the executable search path.

```sh
python -m pip install -e '.[dev,data]'
meshforge sequence-ingest outputs/cdd outputs/v11/inputs --download --limit 128
```

Omit `--download` for a previously fetched directory with its original manifest. The public runner writes all screened candidates to `mined_pairs.jsonl` and complete vehicle pairs to `pairs.jsonl`. The study selects a specific ordered subset of the former. Set `HDRI_MANIFEST` to a JSON Lines file with one matching `asset_id` of `furry_clouds`, `dataset_source` of `polyhaven`, `license` of `CC0-1.0`, `source_url` of `https://polyhaven.com/a/furry_clouds`, a resolvable `hdri_path` and `sha256` of `8a7c4965852b3fdb2d53a9656f0da2e7694d6c91b98c8da42969e9e44ac298c8`. The configuration paths below are relative to the YAML file. Node labels specify rank order.

```python
import hashlib
import json
import os
from pathlib import Path

import yaml

data = Path("docs/benchmarks/v1_1")
root = Path("outputs/v11")
qc = json.loads((data / "cdd_visibility_qc.json").read_text())
source = root / "inputs/mined_pairs.jsonl"
assert hashlib.sha256(source.read_bytes()).hexdigest() == qc["selection"]["candidate_sha256"]
index = {json.loads(s)["pair_id"]: s for s in source.read_text().splitlines()}
order = qc["selection"]["selected_order"]
selected = root / "selected.jsonl"
selected.write_text("".join(index[k] + "\n" for k in order))
assert hashlib.sha256(selected.read_bytes()).hexdigest() == (
    "037c3112c358fe28eb4b123b918c5a91db76663e832c418f4f8f852c527690b5"
)
config = {
    "nodes": ["first", "second", "third", "fourth"],
    "gpu_ids": [0, 1, 2, 3],
    "pairs": "selected.jsonl",
    "sequences": "inputs/sequences",
    "output": "rendered",
    "hdri_manifest": str(Path(os.environ["HDRI_MANIFEST"]).resolve()),
    "hdri_id": "furry_clouds",
    "render": {"samples": 8, "denoise": True, "blender_threads": 8, "hdri_strength": 1.35},
    "control_ids": qc["summary"]["controls"],
}
(root / "run.yaml").write_text(yaml.safe_dump(config))
```

Launch once on each of four hosts sharing the output directory. Each host supplies its own zero-based `RANK`.

```sh
meshforge sequence-render outputs/v11/run.yaml --node-rank "$RANK"
```

After all ranks succeed, merge once. Point `FCOS_CHECKPOINT` to the [Torchvision COCO_V1 weights](https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth). The loader checks the complete SHA-256 digest `99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7` before loading the file. Install a compatible PyTorch and Torchvision pair for the target GPU runtime.

```sh
meshforge sequence-render outputs/v11/run.yaml --merge
meshforge sequence-eval outputs/v11/rendered "$FCOS_CHECKPOINT" outputs/v11/frozen.json \
  --resolution 960 --height 540 --batch-size 8 --replicates 1000
```

The production evaluation used four independent frozen shards. A separate single-GPU CLI run reproduced all 372 camera records and both the overall and hard summaries after sorting by camera-pair ID. An independent readback also reproduced all 2,232 threshold-specific visibility outcomes, checked detection times against hit sequences and recomputed the paired frame-metric intervals.

### Recreate the training comparison

Use `split.augmentation` in the [study extract](benchmarks/v1_1/four_arm_eval.json) for the 39 additional training-only variants. Starting from each source pair's procedural replay, restrict to the recorded camera. Multiply the occluder length and width and both asset bindings' corresponding dimensions by the recorded factors. Apply the recorded paint. Keep the roof increment, seed and ground anchor. Suffix the pair ID with `-diverse`, render A/B with the same settings, run the same gates and retain the raised frames only. The base production command does not generate this extra training pool.

Build `outputs/v11/training_rows.jsonl` in [frame index](benchmarks/v1_1/frame_index.json) order. For each entry load the matching scene's `tracks.json` and select the camera, side and tick. Resolve `rgb_path` against the scene directory. Retain the visible object boxes, height and window buckets, occlusion, distance and lateral offset. Add the indexed `tier`, `parent_clip_id` and `split` set to `train`. Append one row containing only `parent_clip_id` and `split` per validation or test parent from `split.splits`. Verify the selected indices against `plans` before fitting. Held-out pairs come from the base merged directory.

```sh
meshforge sequence-eval outputs/v11/rendered "$FCOS_CHECKPOINT" outputs/v11/comparison.json \
  --training outputs/v11/training_rows.jsonl --frame-budget 512 --epochs 2 \
  --resolution 960 --height 540 --batch-size 8 --lr 0.0001 --replicates 1000
```

The CLI executes the comparison sequentially and returns paired summaries and track records. The measured study used independent processes for the 12 trials. Its public extracts add pooled all-frame estimates, bootstrap intervals, timings and selection records. Redrawing the figures requires none of these rerendering or fitting steps.
