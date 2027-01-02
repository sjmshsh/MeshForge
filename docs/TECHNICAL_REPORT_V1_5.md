# MeshForge v1.5.0 · Driving data quality and paired replay

**A small change to the scene can change the result at several stages.** Raising one roof by 0.8 m delayed visibility by 47.9 ms on average. A frozen detector took 35.4 ms longer *after visibility began*, and a virtual controller lost 25.9 cm of minimum gap. The change in first emergency brake time remained uncertain. These measurements come from 48 selected drives in fixed-camera replay.

The other three studies test the inputs to such experiments. Can a Gaussian asset be grounded without distorting its silhouette? Do six procedural hazards have consistent labels across cameras? Which faulty clips would reach a training split? Each study has a separate denominator.

[Gaussian repair](#1-dynamic-gaussian-assets) · [Road hazards](#2-synchronized-road-hazards) · [Paired replay](#3-kinematic-replay) · [Clip QC](#4-multi-view-clip-quality) · [Source credit](#sources-and-changes)

## Reproduce the summaries on a CPU

Run from the v1.5.0 checkout. The two replay commands read one scored pair per drive and recompute all 17 frozen metrics, including the paired intervals. No weights or Blender installation are needed for these commands.

```sh
python -m pip install -e '.[dev]'
meshforge ad-closedloop docs/benchmarks/v1_5/closedloop_eval.json
meshforge ad-closedloop docs/benchmarks/v1_5/closedloop_eval.json --delayed-only
python scripts/generate_v15_figures.py
python -m pytest -q tests/test_ad_*_v15.py tests/test_cli_v15.py tests/test_release_v15.py
```

The [figure script](../scripts/generate_v15_figures.py) redraws the numbers and charts from [four JSON files](benchmarks/v1_5/). Two RGB strips preserve the measured [car projections](benchmarks/v1_5/car_projection.png) and [aligned hazard crops](benchmarks/v1_5/hazard_views.png). Use `--output-dir` to rebuild elsewhere. The release used Python 3.11, NumPy 2.4.6, Matplotlib 3.11.2 and Pillow 13.0.0. Fonts, rasterization and compression can differ across environments. Rebuilding the figures reuses the original measurements and does not rerun rendering, detector inference or training.

## 1. Dynamic Gaussian assets

[Measurements](benchmarks/v1_5/3dgs_curation.json) · [Procedural fixtures](../tests/test_ad_gs_v15.py) · [API](../meshforge/ad_gs/)

We generated 15 damaged and 15 clean examples per family in order of car, van, truck and cyclist. Damaged seeds run from 15000 to 15059 and controls from 25000 to 25059. Odd seeds hover 0.4 m and grow 1.5% along each axis. Even seeds sink 0.3 m with axis multipliers of 1.02, 0.99 and 1.01. Each damaged cloud also contains detached points, low-opacity dust, extreme scales and invalid coordinates.

![Side projections before and after repair and minimum silhouette agreement for each of 60 proposed resizes](assets/v1_5/3dgs_curation.png)

**What survived repair.** The audit flags invalid parameters, alpha below 0.02, sigma above 0.5 m and aspect ratio above 60. The largest 26-connected voxel component defines the core. The difference between its 99th and 1st centre percentiles gives each dimension. Grounding moves its 1st Z percentile to zero. Out of 381,150 input splats, the delivered masks retained exactly 367,200 core rows. They removed 9,150 detached, 4,560 faint, 120 nonfinite and 120 extreme-scale rows. Median absolute ground error fell from 0.35 m to less than 10⁻¹⁰ m.

**Why the cyclist needs a retry.** A candidate must preserve at least 90% of the protected bounding-box volume and reach soft alpha IoU ≥ 0.92 in each of XY, XZ and YZ. The 96-pixel orthographic projections use full covariance and register only the road plane. Moving a thin bicycle tube even slightly costs silhouette overlap. The weakest view scored 0.8652–0.8809 on all 15 cyclists, versus 0.9571–0.9697 for the 45 other assets. Every cyclist resize rolled back. A separate prune-and-ground retry from the original succeeded, retaining up to 2.0% dimension error. The lowest accepted IoU was 0.9571 against the registered input core, but 0.8652 against the original metric fixture.

All 60 controls retained their arrays and row order. Separate proposals shrinking each clean axis by 25% all rolled back. Each of 60 damaged 24-state tracks triggered broken path, timestamp order, gap, dimension mismatch, scale jump and pose jitter checks. No clean track was flagged. These seeded defects measure sensitivity under controlled conditions.

### Audit an asset

Supply the actual storage conventions. For example, a linear, scalar-first, degree-zero metric asset in a Z-up object frame uses this `conventions.json`.

```json
{"scale_activation":"linear","opacity_activation":"linear","quat_order":"wxyz","sh_degree":0,"coord_frame":"object_z_up"}
```

```sh
meshforge ad-gs-audit vehicle.ply --conventions conventions.json --track states.jsonl
meshforge ad-gs-audit vehicle.ply --conventions conventions.json --repair-output grounded.ply
```

The reader accepts PLY or 32-byte `.splat`. For each ordered track state use `timestamp` in seconds, metric `x`, `y`, `z`, `heading` in radians and `lwh_m` as a three-element array. Use `--target-lwh-m L W H` only with verified dimensions. A rejected proposal prints its reasons, exits with status 1 and writes no asset. Omit the target to retry at the original scale.

## 2. Synchronized road hazards

[Measurements](benchmarks/v1_5/cornercase_conditioning.json) · [Generator](../meshforge/ad_cornercase/)

We selected 30 distinct CDD clips with lane and road boundary geometry and valid placements for both target types. Each family spans five clips. The first three 10 Hz ticks use source frames 0, 3 and 6. A standard 4.60 × 1.86 × 1.44 m car takes the same place in the control. Traffic, calibrated views and lighting stay fixed. The opening door rotates through 0°, 37.5° and 75°. Collision checks include its full hinge sweep against each sampled obstacle. Moving traffic is sampled at the recorded times.

![Six aligned hazards with per-family FCOS misses, RGB, optical depth, map and boxes, visible masks and bird’s-eye occupancy](assets/v1_5/cornercase_conditioning.png)

The first four image columns share a camera crop at 0.2 s. The last column shows a 20 × 12 m region from above, with forward at the top. It projects the highest occupied hazard cell in each column. The cargo tricycle uses the left cross camera, the other examples the front wide camera.

| Geometry check | Result |
| --- | ---: |
| Layouts with projected map lines | 270/270 |
| In frustum, visible, fully occluded | 104, 101, 3 |
| Outside the frustum | 166 |
| Unintended overlaps at sampled poses | 0/11,509 |
| Maximum contact error on the fitted road | < 0.001 mm |
| Blender vs OpenCV on 2,016 projectable corners | P95 0.00116 px, max 0.34822 px |
| Grids with hazard cells | 90/90 |

Blender 4.5.18 Cycles OptiX rendered 960 × 540 images at eight samples per pixel. Frozen torchvision 0.24.0 FCOS ResNet-50 FPN COCO V1 saw all 540 full frames. Each eligible pair needed at least 64 visible target pixels on both sides. Any predicted class counted with score ≥ 0.50 and IoU ≥ 0.50 against a tight visible box. The detector missed **74/101 hazards (73.3%)** and **8/101 cars (7.9%)**. At score 0.30 the counts fell to 44 and 2. Whole-vehicle localization can conceal a missed part. Separate tight boxes for doors and protruding loads missed in 9/9 and 15/15 eligible views. The detector lacks dedicated COCO classes for these parts. Views from the same clip are correlated, and target size and category familiarity differ.

### Build a local example

```sh
python -c 'from meshforge.sequence import fixture_gentle_curve as scene; print(scene()[0].to_jsonl(), end="")' > curve.json
meshforge ad-cornercase curve.json fallen_tire --frames 3 --seed 17 -o outputs/tire
meshforge ad-worldmodel-qc curve.json --budget 1
```

Choose a new output directory. The CPU export includes a manifest, per-view layouts and labels and a shared 0.5 m XYZ occupancy grid per tick. Hazard cells are class 4. Set `--distance-m` and `--lateral-offset-m` for an exact placement. An obstructed placement fails. The other family IDs are `cardboard_cargo_box`, `workzone_barrier_cluster`, `open_door_parked_car`, `flatbed_overhang_truck` and `cargo_tricycle_vru`. With Blender and a verified CC0 manifest, add `--light-manifest lights.jsonl --light-id wasteland_clouds` for Cycles passes including RGB, depth and masks in a sequence subdirectory.

## 3. Kinematic replay

[Measurements and compact drive pairs](benchmarks/v1_5/closedloop_eval.json) · [Scoring and planner](../meshforge/ad_closedloop/)

**Pairing.** From 256 CDD parent drives, projected box transitions produced 9,420 candidate windows. A silhouette approximation shortlisted 80 parents, favoring delays. We admitted one audited 18-tick event from each of 48 drives. Blender 4.5.18 Cycles OptiX rendered two cameras at 768 × 432 and six samples, giving 3,456 RGB images across both conditions. A keeps the foreground roof, B raises it by 0.8 m. The road fit, actor tracks, rig and analytic sky are shared.

**Timing.** Three hidden ticks below 20% visibility followed by three at or above 50% define emergence. Both sides need 600 ms of valid follow-up. Frozen FCOS uses score ≥ 0.35 and vehicle-group IoU ≥ 0.50. The first of two consecutive hits after or at onset scores detection. A hit at +500 ms can be confirmed at +600 ms. Capping lag at 500 ms keeps misses in the mean. Ten drives missed on both sides, one on B alone and 37 had two confirmed detections.

![Paired drive intervals for visibility, capped detection lag and braking above, minimum gap loss on the 30 held-out drives below](assets/v1_5/closedloop_eval.png)

| Frozen FCOS | Drives | A | B | B − A, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Visibility onset (ms) | 48 | 710.4 | 758.3 | +47.9 [33.3, 60.4] |
| Capped detection lag (ms) | 48 | 197.9 | 233.3 | +35.4 [10.4, 62.5] |
| Recall by 0.5 s | 48 | 75.0% | 72.9% | −2.1 pp [−10.4, 4.2] |
| Recall while visible in both | 48 | 70.0% | 62.7% | −7.3 pp [−11.2, −3.9] |
| False positives per frame | 48 | 0.634 | 1.022 | +0.388 [0.290, 0.481] |
| 3D localization error (m) | 41 | 4.309 | 4.061 | −0.248 [−0.605, 0.005] |
| First emergency brake (ms) | 15 | 1100.0 | 1106.7 | +6.7 [−72.7, 68.8] |
| Minimum gap (m) | 48 | 25.175 | 24.916 | −0.259 [−0.400, −0.136] |

**What the controller sees.** A fixed warm-color rule associates RGB vehicle detections. A calibrated bottom-box projection estimates range on the road. The controller acts on the second consecutive observation, retains a range for up to 0.3 s and updates its own longitudinal state at 10 Hz. Initial speed is 15 m/s. IDM limits routine braking to 4 m/s². Estimated time to contact ≤ 1.5 s latches 8 m/s² emergency braking. Scoring separately uses the fixed target trajectory with a 2.25 m rear offset. The video and other actors cannot react. The two virtual contacts per side provide little information about collision risk.

First brake time requires braking on both sides. Assigning 1,800 ms to non-braking runs gives +4.2 ms [−33.3, 43.8] over all drives. The 23 drives with measured 100 ms visibility delay lost 0.456 m [0.250, 0.709] of minimum gap. Front views account for 20/23 delayed cases and only 3/25 controls. Camera mix, selected events and a short horizon limit generalization to traffic.

### Equal training budgets

We reserved every delayed parent for test, including one discovered by a proposed augmentation before evaluation. We discarded that variant and rebuilt the split. The final split had 15 training, 3 validation and 30 test drives. Each trained arm used 192 frames per seed (17, 23, 41), two epochs and 48 AdamW updates on the FCOS head. The backbone stayed frozen. Gap targeting sampled sparse occlusion, distance and lateral-offset bins.

| Training arm | B lag (ms) | B recall | B false positives/frame | Minimum gap loss (cm) |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 213.3 | 80.0% | 1.007 | 36.0 |
| Original replay | 46.7 | 96.7% | 0.226 | 20.7 |
| Clean random swaps | 43.3 | 96.7% | 0.133 | 16.2 |
| Diverse random swaps | 47.8 | 96.7% | 0.121 | 14.1 |
| Gap-targeted swaps | 38.9 | 96.7% | 0.168 | 7.3 |

The table uses the 30 held-out drives. Gap loss reverses the sign of the gap change. On the 23 delayed test drives, targeting versus original replay changed B lag by −8.7 ms [−24.6, 2.9] and gap loss by −16.3 cm [−42.7, 0.6]. Both intervals include zero. All trained arms reached 100% B recall on that subset. We average paired results within drive and resample whole drives 1,000 times with seed 41. Percentile intervals describe this cohort and exclude between-training-seed uncertainty. Comparisons are exploratory, without a multiplicity correction.

For new scored pairs, supply JSONL rows from `evaluate_rendered_pair` to `ad-closedloop`. For one observed episode use `ad-closedloop steps.jsonl --steps` with strictly increasing `timestamp_s`, `route_completion`, `acceleration_mps2` and Boolean `collision`. This mode reports realized events separately from virtual gap scores.

## 4. Multi-view clip quality

[Measurements](benchmarks/v1_5/worldmodel_qc.json) · [Clip audit and sampling](../meshforge/ad_worldmodel/)

At 30 Hz, 128 CDD drives yielded 38,244 timestamps, 114,732 camera samples and 1,119,830 track states. We transferred 1,364,720 shared points in both directions between cameras. Transfer compares recorded geometry to the initial rig. A constant bias requires an independent rig or measured correspondences. Six procedural 384 × 216 renders per camera provided 2,304 baseline images. All were daylight views.

![Detection counts with and without clock and overlap checks, followed by the 128-clip selection funnel](assets/v1_5/worldmodel_qc.png)

The first 40 drives received five faults independently. Where a fault has two severities, a hit requires both. All **200/200** clip–fault pairs passed this test across 280 variants. Each corresponding detector had zero false alarms on 40 controls. Across the full set of checks, flicker flagged two of those controls. The same clips informed revisions to the flicker and overlap checks, so these are calibration results.

| Injected fault | Observation |
| --- | --- |
| Rotate one mount halfway through by 2° or 5° | Median worst camera-pair P95 transfer error reached 15.06 or 39.64 px. |
| Shift one clock by 1 or 3 frames | A 2 px threshold found 39/40 at each offset. Direct time checks found 40/40 at both. |
| Freeze ego and actor poses | All 40 moved to the low-motion tier. Moving traffic can still matter when ego stops. |
| Gaussian blur and overexposure | Both checks fired on all 40. Median Laplacian variance was 1.03 and 67.8% of pixels exceeded luma 245. |
| Overlap two 198-frame windows by 99 frames | Whole-clip search found 0/40, adding half-window signatures found 38/40 and drive-time comparison found 40/40. |

The full run rejected five clips for flicker. Selection cycled through motion, interaction, road-curvature and lighting strata, capped each drive at one and left 27 passing clips over budget. The selected 96 clips cover 13 strata with **77 training and 19 validation drives** and no overlap. The cap is exercised separately in procedural tests because the study has one source clip per drive.

`ad-worldmodel-qc` accepts one `SequenceRecord` JSON, JSONL or a directory of JSON records. Use `--budget 96 --max-per-drive 1 --validation-fraction 0.2` for the study limits. Without RGB, visual QC stays unset. An optional `--rgb-index frames.jsonl` supplies ordered `clip_id`, `sensor_id`, `timestamp_ns` and `path` rows with paths relative to the index. The CLI pools RGB thumbnails. The study passed DINOv2 Base CLS features to the Python API and used cosine verification at 0.9995.

## Sources and changes

NVIDIA, [PhysicalAI Autonomous Vehicle Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), revision `b405b5dea2a4e2e014d7c77d5ea5a28e77febf56`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge selected and resampled clips, converted geometry and calibration to local coordinates, fitted roads, assembled procedural scenes, inserted hazards, varied roofs, rendered views, injected faults and aggregated the measurements. CDD supplied geometry and calibration. The images use procedural appearance.

MeshForge contributors created the Gaussian fixtures, roads, actors, hazards, tracks for the controlled Gaussian tests and analytic replay sky under [Apache-2.0](../LICENSE). Hazard rendering used Poly Haven’s [Wasteland Clouds](https://polyhaven.com/a/wasteland_clouds) under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
