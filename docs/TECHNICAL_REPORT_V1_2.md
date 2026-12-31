# MeshForge-Eval v1.2.0 — Data quality and training recipes for 3D

[English guide](../README.md) · [中文指南](../README_CN.md) · [Benchmark aggregates](benchmarks/v1_2/) · [Offline replay](#offline-replay)

## Decisions for the next training run

**Keep the original mesh.** Give each defect a check that measures it directly. When training a retrieval probe, preserve real asset coverage and set the synthetic weight in the sampler. When training a generator, compare matched originals and repaired targets before making repair mandatory.

| Decision | Action | Result that drives it |
| --- | --- | --- |
| Can we reject an asset automatically? | Enforce the requirements of its intended use. Review style, semantics and uncertain geometry separately. | An open boundary caught 80/80 severe holes. The watertightness flag never changed under injected intersections. A style change alone failed 53/53 original passes at PickScore 0.30. |
| What should a retrieval run sample? | Keep all 180 real assets and add 40 random screened examples. At 360 steps use a 10% synthetic draw rate. At 440 steps sample uniformly from the 220 assets. | Against budget-matched real-only controls, overall R@1 rose 5.00 pp at 360 steps. Hard R@1 rose 6.40 pp at 440 steps. Validation-based targeting did not clear its adoption rule. |
| Is universal repair worth the training cost? | Keep selected originals and version their repairs. Retain a random-original control and score topology independently. | Repaired-target LoRA gained 3.653 pp over frozen TRELLIS.2-4B. Filtering and same-ID repair together gained 1.087 pp over random-original LoRA. The latter interval includes zero and the mean falls short of +2.0 pp. |

All changes in recall, F-score and rates marked **pp** are percentage points. The tables give the original reporting precision. The machine-readable files retain unrounded estimates. Compute contrasts before rounding. Each interval is a paired percentile bootstrap conditional on the stated sampling unit. A crossing of zero leaves the direction uncertain. It does not establish equivalence.

## 1. Which quality gates are defensible?

[Calibration aggregates](benchmarks/v1_2/calibration_v12.json) · [Calibration code](../meshforge/eval/calibration.py)

![Controlled alert counts, style rejections, human order swaps and distribution controls](assets/v1_2/judge_calibration_v12.png)

### Operating profiles

- **Closed solids.** Require zero open boundary edges, non-manifold edges and degenerate faces. When a valid oriented solid is required, inspect positive flipped-normal and intersection estimates, then reject confirmed errors. Permit intentional open sheets under a surface contract. A corpus-wide development cutoff of 500 open edges missed every severe hole. The 0.39146 intersection-ratio cutoff missed 71/80 severe cases.
- **Textured assets.** Require readable base color and UVs when promised. For nominally lossless operations, inspect changes above 1/255 in foreground RGB or two-light MAE. A difference establishes that something changed. Determining whether a change was intended still requires the source and task. On calibrated synthetic views with verified correspondences, require mean reprojection error ≤1 px at 256 px.
- **Retrieval and captions.** Require usable modalities and correct pairing. On this short-caption template, flag six-view mean SigLIP probability below 0.001053 or Uni3D-B/EVA cosine below 0.11932 for category review. Check part contradictions separately. Review unavailable readings and refusals explicitly. Missing error measurements must never count as zero.

These profiles are recommendations. The release leaves existing production gates unchanged. In particular, the historical screening policy used to build the recipe pool below is distinct from the operating points tested here.

### Design and coverage

The 4,000 records comprise **3,600 controlled observations and 400 human-rated turntables**. A selected set of 60 Objaverse and 60 Google Scanned Objects (GSO) meshes contributed 20 development and 40 held-out objects per source. A nearly black atlas was replaced within category before final scoring. The sample favors 650–16,000 faces, one instance, one readable atlas and finite UVs. Working copies preserve connectivity and corner UVs, use unit radius and cap atlas sides at 1,024 px. Development estimates and held-out evaluation are split by source object.

Each of 120 objects contributes a shared clean reference, three severities for eight defects and five controls. All 2,880 defect conditions passed the applicable checks. Two UV controls and three presentation changes account for 600 more observations. The 23,760 rendered images include seam and relighting controls. Blender 4.5.18 Cycles OptiX rendered six 256 × 256 views with 60° azimuth spacing, alternating 18° and 30° elevations, a 358.4 px focal length, eight samples and seed 120.

| Intervention | Mild / medium / severe | What is held fixed |
| --- | --- | --- |
| Holes, reversed winding or intersections | Remove, reverse, or add straddling tetrahedra over 0.5% / 2% / 8% of original surface area, within ±5% relative tolerance | A localized patch near the most visible triangle. Winding changes preserve UV corner order relative to the mesh. Added components limit generalization to foldovers. |
| UV drift or blur | Shift all islands in U by 1 / 4 / 16 working texels, or use wrapped Gaussian blur at nominal σ 1 / 2 / 4 | Geometry and cameras. Foreground MAE uses the union of masks. |
| Baked shadow | Modulate diffuse albedo by 10% / 30% / 60% on the negative side of a fixed normal test | Compare both assets under two additional sun directions. |
| Camera extrinsics | Rotate the three odd views about world Z by 5° / 15° / 45° | Pixels remain identical. Ray casting rejects occluded clean correspondences before measuring L2 projection error. |
| Caption mismatch | Swap an attribute, negate a visible part or substitute an unrelated category | Each edit starts from the same source caption and render. These are subtypes without an established human severity order. |

The study used PickScore v1 with three quality contrasts, DINOv2-base mean pairwise view cosine, SigLIP SO400M/14 at 384 px, Uni3D-B with 10,000 colored points and EVA02-E-14-plus text, and separate five-level questions on four-view sheets for the two VLMs. Unaffected image predictions were reused for camera and caption changes. There were 84,193 valid scalar observations and 527 unavailable entries (514 refusals, 13 malformed). Entries can share a model response. No failed observation was imputed.

### Held-out reliability

A value strictly above the threshold triggers an alert. The controls are original geometry, lossless seam-split renders for appearance or correct cameras. The 95% intervals resample source objects 1,000 times. A boundary interval such as [100%, 100%] describes the observed support and does not rule out population errors.

| Defect | Measure | Above | Control | Mild | Medium | Severe | Severe rate [95% CI] |
|---|---|---|---|---|---|---|---|
| Holes | open_boundary_edges | 0 | 26/80 | 80/80 | 80/80 | 80/80 | 100.00% [100.00%, 100.00%] |
| Winding reversals | flipped_normal_ratio | 0 | 3/80 | 80/80 | 80/80 | 79/80 | 98.75% [96.25%, 100.00%] |
| Intersections | self_intersection_ratio | 0 | 33/80 | 80/80 | 80/80 | 80/80 | 100.00% [100.00%, 100.00%] |
| UV translation | masked_rgb_mae | 1/255 | 0/80 | 64/80 | 76/80 | 80/80 | 100.00% [100.00%, 100.00%] |
| Albedo blur | masked_rgb_mae | 1/255 | 0/80 | 33/80 | 64/80 | 78/80 | 97.50% [93.75%, 100.00%] |
| Baked shadow | relight_mae | 1/255 | 0/80 | 75/80 | 79/80 | 79/80 | 98.75% [96.25%, 100.00%] |
| Extrinsics | reprojection_px | 1 | 0/80 | 78/80 | 79/80 | 80/80 | 100.00% [100.00%, 100.00%] |

The 26 open-edge and 33 intersection alerts on original meshes are baseline alerts, without independent false-positive labels. Closure stayed constant on 80/80 intersection series. DINOv2 likewise stayed constant for all camera corruptions because its inputs never changed. The JSON matrix contains direction-adjusted Spearman and Kendall statistics, ties, adjacent inversions, cutoffs and severe misses for each metric. Constant response series have undefined correlations and count as severe misses when tied.

For the UV stress test, U doubles and V halves. Relative triangle area is unchanged. Measure the surface fraction where the tangent-plane-to-texel Jacobian has singular-value ratio above 2. Its increase exceeded 10⁻⁶ on 79/80 equal-area stretches, while relative-area stretch increased on 0/80. Inspect affected surface above the development 95th percentile of 59.41% or a material increase against the source. Both derivative tests were constant on all 80 UV translations, so an absolute placement check still needs a reference.

### Style and semantic controls

At the six-view mean PickScore threshold of 0.30, unchanged geometry yielded the following results. New rejects are conditional on passing in the original style. They represent false rejections for a task that accepts the alternate presentation. There were no human acceptability labels for these source meshes. The transparent shader mix was 55% and sampling noise can contribute.

| Presentation | Rejected | Rejection [95% CI] | New rejects among original passes | Mean score change [95% CI] |
|---|---|---|---|---|
| clean | 27/80 | 33.75% [23.75%, 43.75%] | 0/53 | 0.0000 [0.0000, 0.0000] |
| clay | 80/80 | 100.00% [100.00%, 100.00%] | 53/53 | -0.2347 [-0.2523, -0.2171] |
| monochrome | 72/80 | 90.00% [82.50%, 96.25%] | 45/53 | -0.1429 [-0.1564, -0.1280] |
| transparent | 47/80 | 58.75% [47.50%, 68.75%] | 20/53 | -0.0385 [-0.0483, -0.0287] |

Use PickScore as a relative blur cue where appropriate. For one mug, removing 8% of the surface raised its score from 0.3061 to 0.3282. Adding intersections raised it to 0.3614.

For captions, each fraction below counts valid pairs in which the original outranked the mismatch. This is different from the absolute development cutoffs. The SigLIP cutoff flagged 2/80 originals and 80/80 wrong categories. Uni3D flagged 1/80 and 51/80 respectively.

| Caption judge | Attribute swap | Part contradiction | Wrong category | Complete 4-level series |
|---|---|---|---|---|
| Uni3D | 77/80 | 52/80 | 79/80 | 80/80 |
| SigLIP | 79/80 | 49/80 | 80/80 | 80/80 |
| Qwen2.5-VL-7B | 13/17 | 27/32 | 3/3 | 0/80 |
| InternVL3-8B | 68/77 | 61/76 | 78/78 | 73/80 |

### External human anchor

[DB-3DME](https://huggingface.co/datasets/nsjia/DB-3DME) provides three-level human ratings on separate geometry and prompt-alignment axes. After trimming and lowercasing prompts, 2,619 rows gave 736 groups. The sample used one pair per prompt, favoring disagreement on both axes with seeded tie breaks. The quotas were 120 strict wins on both axes, 36 geometry only, 32 alignment only and 12 ties on both. Of 836 candidate and reserve files, 184 were text pointers. Replacing 75 original pairs within strata gave 200 decodable pairs. This intentionally enriched sample cannot estimate prevalence or human agreement on MeshForge repairs.

VLMs saw four equally spaced frames, scored each GIF independently and judged A/B and B/A. Flip rates restore identity and count changes into or out of ties. Accuracy averages the two orders on strict human wins usable in both orders. A predicted tie is a miss. “Both” requires the human winner in both orders. PickScore averages fixed frame scores once. Its zero swap rate follows by construction. Intervals resample prompts.

| Judge | Axis | Ordinal n | τ-b [95% CI] | Human wins | Pair accuracy [95% CI] | Both | Swap flips [95% CI] | Pass |
|---|---|---|---|---|---|---|---|---|
| InternVL3-8B | alignment | 399 | -0.0971 [-0.1836, -0.0046] | 152 | 34.21% [30.49%, 37.92%] | 0/152 | 89.00% [84.50%, 93.50%] | No |
| InternVL3-8B | geometry | 400 | -0.0892 [-0.1726, -0.0018] | 156 | 60.90% [56.06%, 65.88%] | 54/156 | 50.00% [43.50%, 57.50%] | No |
| PickScore | alignment | 400 | 0.0989 [0.0319, 0.1649] | 152 | 57.89% [49.35%, 65.61%] | 88/152 | 0 by construction | No |
| PickScore | geometry | 400 | 0.0028 [-0.0702, 0.0758] | 156 | 62.82% [55.17%, 70.51%] | 98/156 | 0 by construction | No |
| Qwen2.5-VL-7B | alignment | 308 | — | 152 | 43.75% [37.50%, 50.32%] | 35/152 | 41.00% [34.49%, 48.00%] | No |
| Qwen2.5-VL-7B | geometry | 308 | — | 156 | 63.46% [57.67%, 68.83%] | 69/156 | 39.00% [32.00%, 45.50%] | No |

The gate required a lower 95% accuracy limit above 60%, flip rate ≤10% and strict-pair coverage ≥90%. **No judge passed.** Geometry choices flipped on 39% of Qwen2.5-VL swaps and 50% of InternVL3 swaps. Alignment flips reached 41% and 89% respectively. Pair coverage was 100%. Qwen2.5-VL gave the maximum ordinal rating on every answered GIF and refused 92/400, leaving τ-b undefined. InternVL3 returned one invalid alignment rating. Ordinal and paired denominators differ. These findings are specific to the tested prompts and checkpoints.

### Distribution blank control

Use matched reference, independent clean blank and test groups of 24 held-out objects each, balanced 12 per source. Eight unmatched objects stay in the single-object analysis. Pool six views into one vector per object. Use off-diagonal SigLIP MMD² × 1,000 on unit-normalized means with σ = 10 or the development median distance 0.915801306. Use unnormalized DINOv2 means with sample covariance for Fréchet distance (FID).

| Metric | Independent blank [95% CI] | Bootstrap mean minus point estimate |
|---|---|---|
| SigLIP σ=10 | -0.0978 [-0.0156, 0.3599] | 0.2304 |
| DINOv2 FID | 1767.4181 [1675.2224, 2256.4262] | 184.4486 |
| SigLIP dev σ | -7.7228 [1.1906, 35.5121] | 22.4204 |

Replace 0, 6, 12, 18 or 24 test objects by their severe versions, leaving the reference unchanged. Bootstrap matched triplets within each six-object increment. Rank flips count reversals over the ten pairs of contamination levels.

| Contamination | Metric | 0% | 25% | 50% | 75% | 100% | 100% minus 0% [95% CI] | Rank flips |
|---|---|---|---|---|---|---|---|---|
| Baked shadow | SigLIP σ=10 | -0.1002 | -0.1069 | -0.1108 | -0.1090 | -0.1064 | -0.0062 [-0.0500, 0.0255] | 29.36% |
| Baked shadow | DINOv2 FID | 1544.4143 | 1537.6702 | 1536.8607 | 1531.2686 | 1520.9674 | -23.4469 [-45.4734, -0.6126] | 11.91% |
| Baked shadow | SigLIP dev σ | -7.7764 | -8.3576 | -8.7206 | -8.6794 | -8.5471 | -0.7707 [-4.0328, 1.6144] | 26.09% |
| Albedo blur | SigLIP σ=10 | -0.1002 | -0.1137 | -0.1187 | -0.1082 | -0.0868 | 0.0135 [-0.0686, 0.0638] | 21.63% |
| Albedo blur | DINOv2 FID | 1544.4143 | 1529.1178 | 1520.3434 | 1524.4887 | 1528.0191 | -16.3951 [-93.8252, 14.8714] | 20.19% |
| Albedo blur | SigLIP dev σ | -7.7764 | -8.9262 | -9.4040 | -8.7307 | -7.1807 | 0.5957 [-5.6528, 4.3694] | 23.13% |
| UV translation | SigLIP σ=10 | -0.1002 | -0.1002 | -0.0996 | -0.0951 | -0.0796 | 0.0206 [-0.0352, 0.0616] | 37.40% |
| UV translation | DINOv2 FID | 1544.4143 | 1531.4247 | 1535.8499 | 1532.7002 | 1532.8042 | -11.6101 [-63.1850, 19.2724] | 37.76% |
| UV translation | SigLIP dev σ | -7.7764 | -7.8178 | -7.7625 | -7.5464 | -6.3908 | 1.3857 [-2.7419, 4.5550] | 40.31% |

All three fully contaminated FIDs fell below both their starting value and the independent clean blank. The covariance rank is at most 23. Repeated objects bias absolute bootstrap distances, and both blank MMD² intervals exclude their own point estimate. Keep negative unbiased estimates and inspect paired changes. These diagnostics cannot justify an individual-asset cutoff.

## 2. How much synthetic data should a retrieval probe see?

[Round-two aggregates](benchmarks/v1_2/round2_diagnosis_v12.json) · [Study lock verification and paired analysis](../meshforge/eval/round2_diagnosis.py)

![Equal-budget retrieval contrasts with gallery-level results](assets/v1_2/round2_data_recipe_v12.png)

### Training recipe

**Choose the sampler by budget.** With 360 updates per head, retain 180 real objects, add 40 randomly selected synthetic assets and allocate exactly eight synthetic slots every five batches of 16. Run separate shuffled streams and take one or two synthetic slots per batch. With 440 updates, shuffle the 220 assets uniformly. Keep the corresponding real-only control when moving to another domain.

| Regime | Real + synthetic IDs | Steps × batch | Real draws | Synthetic draws | Synthetic weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real baseline | 180 + 0 | 360 × 16 | 5760 | 0 | 0.00% |
| Replacement | 140 + 40 | 360 × 16 | 4480 | 1280 | 22.22% |
| Low-dose additive | 180 + 40 | 360 × 16 | 5184 | 576 | 10.00% |
| Real oversampled | 180 + 0 | 440 × 16 | 7040 | 0 | 0.00% |
| Equal-step additive | 180 + 40 | 440 × 16 | 5760 | 1280 | 18.18% |

An example is one asset for retrieval and one view for dense prediction. Replacement drops the same last 40 entries from each randomized real roster. The other whole-epoch samplers carry partial batches across boundaries. Fixed random and targeted synthetic selections are reused across regimes and seeds. The low-dose versus replacement comparison changes both real coverage and weighting.

### Sampling, isolation and validation lock

The production snapshot has 3,364 records. Of 409 globally accepted Objaverse objects, 88 were already in the old test gallery. To form three new galleries, the study expanded the real pool before fitting probes. An initial four-view rotation check on 635 repaired candidates was discarded in full. The final review used unrotated original views for 348 pose-only rejections and six views for 505 local successes from 632 new bake attempts. The Qwen2.5-VL-7B question covered support, openings and lettering. The historical global policy checked orientation, clutter, valid repair, quality ≥0.65, PickScore ≥0.20 and trimodal alignment ≥0.15. It admitted 236 newly reviewed originals and 339 new bakes before exclusions. These are machine-screened labels.

The lineage audit linked 5,061 scored versions and 3,331 stage records into 4,164 components. It used ancestry, source and effective mesh digests, shared files, DINOv2 similarity and joint DINOv2/Uni3D similarity at cosine 0.96. Keep one accepted representative per component and remove repeated normalized captions. Of 889 real assets, 329 remained eligible for testing after excluding known historical and concurrent exposures. With seed 1203, reserve three disjoint 100-item test galleries first, then three disjoint 100-item validation sets. No test component appeared in another gallery, training, validation or checked exclusion lists. The three real training rosters contain 267 distinct IDs, with pairwise overlaps of 112 / 116 / 112 (G1–G2 / G1–G3 / G2–G3).

For each split the counts below give original global passes / newly pose-reviewed passes / new bakes. The 300 test assets include 216 new bakes, 80 newly reviewed originals and only four original passes. Direct comparisons with the [v1 study](TECHNICAL_REPORT_V1.md) therefore require care.

| Gallery | Real train | Validation | Test |
| --- | ---: | ---: | ---: |
| G1 | 99 / 44 / 37 | 48 / 31 / 21 | 2 / 26 / 72 |
| G2 | 101 / 41 / 38 | 53 / 25 / 22 | 1 / 29 / 70 |
| G3 | 100 / 41 / 39 | 51 / 30 / 19 | 1 / 25 / 74 |

All synthetic arms use one generation batch of 512 proposals (64 names × eight materials, seeds 125000–125511). SDXL-Turbo used four steps at guidance 0. Hunyuan3D-2mini used 30 flow-matching steps, octree resolution 192 and a 35,000-face projection budget. The local filter required a watertight, single-component textured surface, six 320 × 320 renders at eight samples, reference alignment ≥0.55 and prompt fidelity ≥0.01. Of 375 local passes, 313 passed global review. The shared pool contained 310 after exclusions. The experiment tests selection from this pool. It does not test adaptive prompt generation.

Fit three real-only baselines per split. Use validation Text→3D misses (rank ≥2) across seeds to rank cells with at least ten distinct assets. The cells cross aspect ratio (elongated or flat at ≥2.5) with whether the material label contains “metal”. Select the two worst cells with lexical tie breaks. Random selection draws 40 without replacement from the pool. Targeted selection draws 40 without replacement from the matching cells. The selections may overlap.

| Gallery | Hardest cell (n, miss rate) | Second cell (n, miss rate) | Hard test n | Eligible targets | Random hits / 40 | Shared IDs / 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | elongated/flat / metal (14, 73.8% misses) | compact / other (30, 62.2% misses) | 61 | 194 | 28 | 10 |
| G2 | elongated/flat / other (29, 80.5% misses) | elongated/flat / metal (17, 74.5% misses) | 55 | 140 | 18 | 6 |
| G3 | elongated/flat / metal (26, 74.4% misses) | elongated/flat / other (28, 69.0% misses) | 46 | 140 | 25 | 6 |

The second and third cells differ by only 1.44 / 1.59 / 0.23 pp. One fewer miss in G3 would have changed its selection. The lock binds all 900 validation predictions, checkpoints, feature keys, asset and caption order, both selections and each hard-query mask before test scoring. Restore the nine baseline pairs and fit the other 63 after the lock. The 7,200 test predictions never inform mining.

### Estimands and paired intervals

The experiment crosses eight arms, three galleries and seeds 17 / 42 / 73. Each of **72 fits** pairs retrieval with a dense depth and normal probe. A common four-view 384 × 384 orbit supplies frozen DINOv2-base and SigLIP-SO400M features. Retrieval ranks the matching pooled view representation in the full 100-item gallery, including for hard queries. Depth AbsRel averages absolute relative error over valid pixels using canonical orbit-scaled depth. Training uses the v1 objectives and AdamW with learning rate 0.001 and weight decay 0.0001. Seeds vary initialization and training order within fixed rosters. Four GPUs each ran 18 fits, with 45 at 360 steps and 27 at 440 steps overall. The probe phase took 46.1 s. Charging the whole generation-through-test window gives an upper bound of 2.62 GPU·h.

Each gallery and seed has equal weight. SD is the sample standard deviation of the nine gallery–seed results (denominator eight). For each of 10,000 draws with seed 12003, resample query IDs within each fixed gallery and slice, retaining the matched predictions for every arm and seed. Recompute pixel-weighted ratios. Keep the original ranks against the complete gallery. This estimates query variation within the fixed galleries, conditional on the selected cells, rosters and fitted models. Shared training examples and the shared synthetic pool limit independence.

**Primary comparison.** Targeted minus random at 10% synthetic weight, 360 steps. Higher recall and lower depth error favor targeting.

| Gallery | Hard queries | Hard R@1 by seed 17 / 42 / 73 (pp) | Hard R@1 (pp) | Overall R@1 (pp) | Overall AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 61 | +4.92 / +3.28 / 0.00 | +2.73 [−3.28, +8.74] | +4.33 [−1.33, +10.00] | −0.00232 [−0.00398, −0.00071] |
| G2 | 55 | −7.27 / +5.45 / 0.00 | −0.61 [−6.67, +5.45] | −1.00 [−6.33, +4.33] | −0.00243 [−0.00374, −0.00108] |
| G3 | 46 | 0.00 / +6.52 / −6.52 | 0.00 [−6.52, +6.52] | −2.33 [−7.67, +2.67] | +0.00086 [+0.00017, +0.00153] |

Hard-query recall changed **+0.71 pp** (SD 4.98, 95% CI [−2.96, +4.30]). Four of nine fits won, three tied and two lost. The rule required consistent hard-query improvement across galleries, an interval supporting a gain and no overall harm. The first two conditions failed. The overall AbsRel change of −0.00130 reversed direction in G3. Validate depth-specific sampling independently.

**Absolute performance.** Each entry is mean ± sample SD. Recall is in percent.

| Training arm | Hard R@1 (%) | Overall R@1 (%) | Hard AbsRel | Overall AbsRel |
| --- | ---: | ---: | ---: | ---: |
| Real · 360 | 27.63 ± 6.22 | 29.67 ± 5.96 | 0.07006 ± 0.00390 | 0.07075 ± 0.00368 |
| Replace · random | 26.39 ± 4.60 | 29.67 ± 2.74 | 0.07312 ± 0.01027 | 0.07258 ± 0.00975 |
| Replace · targeted | 30.78 ± 7.98 | 32.33 ± 6.75 | 0.06952 ± 0.00395 | 0.06991 ± 0.00367 |
| 10% · random | 30.92 ± 5.25 | 34.67 ± 4.15 | 0.06947 ± 0.00350 | 0.06937 ± 0.00326 |
| 10% · targeted | 31.63 ± 6.08 | 35.00 ± 7.19 | 0.06775 ± 0.00321 | 0.06807 ± 0.00256 |
| Real · 440 | 28.96 ± 6.31 | 32.44 ± 5.43 | 0.06938 ± 0.00450 | 0.06880 ± 0.00331 |
| 440 · random | 35.36 ± 4.21 | 37.56 ± 4.25 | 0.06804 ± 0.00435 | 0.06830 ± 0.00217 |
| 440 · targeted | 33.27 ± 11.83 | 37.11 ± 9.60 | 0.06737 ± 0.00361 | 0.06803 ± 0.00236 |

**All paired differences.** Each entry is mean ± sample SD [95% CI]. The real-only baseline always has the same number of steps as its synthetic arm. Secondary contrasts are descriptive.

| Contrast | Hard R@1 (pp) | Overall R@1 (pp) | Overall AbsRel |
| --- | ---: | ---: | ---: |
| Replacement · random − real | −1.24 ± 7.15 [−5.87, +3.21] | 0.00 ± 6.44 [−3.78, +3.56] | +0.00183 ± 0.00736 [+0.00062, +0.00305] |
| Replacement · targeted − real | +3.15 ± 6.38 [−1.26, +7.70] | +2.67 ± 2.87 [−0.89, +6.33] | −0.00083 ± 0.00230 [−0.00183, +0.00019] |
| Replacement · targeted − random | +4.39 ± 9.99 [−0.24, +9.05] | +2.67 ± 7.75 [−0.89, +6.22] | −0.00267 ± 0.00809 [−0.00345, −0.00187] |
| 10% · random − real | +3.29 ± 5.95 [−1.03, +7.58] | +5.00 ± 5.61 [+1.67, +8.33] | −0.00137 ± 0.00308 [−0.00272, −0.00006] |
| 10% · targeted − real | +4.00 ± 5.28 [−0.57, +8.48] | +5.33 ± 5.87 [+1.78, +8.89] | −0.00267 ± 0.00239 [−0.00366, −0.00171] |
| **10% · targeted − random** | +0.71 ± 4.98 [−2.96, +4.30] | +0.33 ± 5.81 [−2.78, +3.44] | −0.00130 ± 0.00302 [−0.00204, −0.00056] |
| 440 · random − real | +6.40 ± 5.46 [+1.30, +11.33] | +5.11 ± 3.62 [+1.33, +8.89] | −0.00050 ± 0.00350 [−0.00159, +0.00055] |
| 440 · targeted − real | +4.30 ± 13.72 [−0.17, +8.76] | +4.67 ± 10.50 [+1.22, +8.22] | −0.00077 ± 0.00334 [−0.00177, +0.00024] |
| 440 · targeted − random | −2.09 ± 11.59 [−6.25, +2.15] | −0.44 ± 10.42 [−3.89, +3.00] | −0.00027 ± 0.00191 [−0.00099, +0.00051] |
| Random · 10% − replacement | +4.53 ± 7.62 [+0.25, +8.80] | +5.00 ± 4.39 [+1.44, +8.56] | −0.00321 ± 0.00761 [−0.00499, −0.00152] |
| Targeted · 10% − replacement | +0.85 ± 7.17 [−3.73, +5.37] | +2.67 ± 7.07 [−1.00, +6.22] | −0.00184 ± 0.00181 [−0.00323, −0.00047] |
| Real · 440 − 360 | +1.33 ± 5.19 [−2.54, +5.20] | +2.78 ± 4.15 [0.00, +5.56] | −0.00194 ± 0.00394 [−0.00317, −0.00065] |

**Hard-query recall by gallery.** Each cell gives a three-seed paired mean and its 95% interval. The aggregate file also contains each seed within every gallery for all four endpoints.

| Contrast (pp) | G1 | G2 | G3 |
| --- | ---: | ---: | ---: |
| Replacement · random − real | −8.20 [−15.85, −0.55] | −0.61 [−9.09, +7.88] | +5.07 [−2.90, +13.04] |
| Replacement · targeted − real | 0.00 [−8.74, +8.20] | +7.27 [−1.21, +15.76] | +2.17 [−4.35, +9.42] |
| Replacement · targeted − random | +8.20 [+1.64, +15.30] | +7.88 [−0.61, +15.76] | −2.90 [−11.59, +5.80] |
| 10% · random − real | −1.64 [−9.29, +6.01] | +7.88 [+1.21, +15.15] | +3.62 [−4.35, +11.59] |
| 10% · targeted − real | +1.09 [−6.56, +8.74] | +7.27 [0.00, +14.55] | +3.62 [−4.37, +12.32] |
| **10% · targeted − random** | +2.73 [−3.28, +8.74] | −0.61 [−6.67, +5.45] | 0.00 [−6.52, +6.52] |
| 440 · random − real | +2.73 [−5.46, +10.93] | +8.48 [0.00, +16.97] | +7.97 [−1.45, +16.67] |
| 440 · targeted − real | +7.10 [−0.55, +14.75] | +3.64 [−3.64, +11.52] | +2.17 [−5.80, +9.42] |
| 440 · targeted − random | +4.37 [−2.73, +11.48] | −4.85 [−12.73, +3.03] | −5.80 [−13.04, +0.72] |
| Random · 10% − replacement | +6.56 [0.00, +13.66] | +8.48 [0.00, +16.36] | −1.45 [−8.70, +5.80] |
| Targeted · 10% − replacement | +1.09 [−6.01, +8.74] | 0.00 [−8.48, +8.48] | +1.45 [−6.52, +9.42] |
| Real · 440 − 360 | −1.09 [−6.01, +3.83] | +3.64 [−3.03, +10.30] | +1.45 [−6.52, +9.42] |

Random low-dose addition recovered **+4.53 pp** [+0.25, +8.80] of hard recall compared with replacement. At 440 steps, uniform random addition won eight of nine fits against the 440-step real control and improved hard recall in all three galleries. Extra real-only steps themselves added +2.78 pp overall. The data support testing additive mixtures at these two budgets. They leave the optimal fraction, transfer to new pools and effects on generator training open. Changes in the population, generator pool and mining rule prevent a single-cause explanation of the earlier v1 replacement result.

## 3. Does filtering or repairing targets improve a real generator?

[Feasibility pilot](benchmarks/v1_2/pilot_metrics.json) · [Primary results](benchmarks/v1_2/trellis2_full_2560.json) · [Tiled sensitivity](benchmarks/v1_2/trellis2_tiled_sensitivity.json) · [Training and scoring](../meshforge/eval/gen3d_lora_bench.py) · [Geometry replay](../meshforge/eval/gen3d_replay.py)

![Two held-out scan examples, aggregate native F-scores, paired attribution and adoption rule](assets/v1_2/trellis2_lora_attribution_v12.png)

**Decision.** The means order as **G > S > R > Base**. G improved over the frozen checkpoint by **+3.653 pp** [+0.835, +6.641]. The full data recipe contributed **+1.087 pp** [−0.440, +2.683] relative to random-original training. The pre-registered adoption rule for G − R required a mean ≥+2.0 pp, a strictly positive lower 95% limit, failure increase ≤+1 pp and positive means at all three seeds. The last two conditions passed. Keep universal repair experimental.

### Matched arms and split

| Arm | Geometry targets | Interpretation |
| --- | --- | --- |
| Base | Frozen TRELLIS.2-4B | Shared reference, generated once for each scan and noise |
| R | 180 quota-matched random trainable originals | R − Base measures adaptation on random originals |
| S | 180 originals selected by global curation | S − R measures selection under one draw and coarse quotas |
| G | Final MeshForge geometry for exactly the S IDs | G − S isolates substitution of geometry. G − R measures the combined pipeline at equal asset budget. |

Seven of 2,736 Objaverse inputs were quarantined. The raw ledger contained 2,729 records and global acceptance retained 409/2,736 (14.95%). The lineage-safe training split held 2,534 IDs with 2,526 raw training records. Calibration-ID exclusions left 2,278 raw candidates and 197 accepted originals before final selection. The 180-object cap corresponds to 65.79 selected targets per thousand original inputs.

Use seed 42 for the training draw. Require readable meshes, at least four faces and at least 256 pixels above alpha 25 in the raw view. Two invisible R candidates were replaced within quota. Two translucent S/G pairs used a visible-support crop. S and G share raw image hashes, cameras, view indices, IDs, order and normalization. R shares no known family or conditioning image with S, although six of its controls also pass acceptance. The largest bin contains 66 objects, so residual within-bin differences are plausible.

| Source bin | R | S | G |
| --- | --- | --- | --- |
| other | 66 | 66 | 66 |
| food | 28 | 28 | 28 |
| wearable | 27 | 27 | 27 |
| housewares | 16 | 16 | 16 |
| home | 13 | 13 | 13 |
| animal | 11 | 11 | 11 |
| sport | 7 | 7 | 7 |
| transport | 7 | 7 | 7 |
| equipment | 5 | 5 | 5 |

The confirmation inventory retained 112 unused scans from the pilot list and substituted 16 fresh scans for the 16 exposed ones using the same deterministic rule. The 128 GSO scans form distinct known families. Checks against the pilot, 431 calibration candidates, actual calibration selections, 360 distinct LoRA training objects, eight alignment scans, 312 prior GSO records, production and the recipe inventory found no shared IDs, recorded mesh hashes or known families. Tests used source links, aliases, duplicate and lineage keys, normalized vertex fingerprints and GTINs (104/128 available). Unknown aliases and foundation-model pretraining exposure remain possible.

### Pilot and target preprocessing

One seed (17), 100 updates per stage, two inference noises and 16 independent scans tested feasibility. All 540 training targets encoded. Each of four arms exported 32/32 surfaces. All six adapter checkpoints reloaded exactly. Repeating the first output per arm reproduced the vertex and face arrays. Charging all four GPUs for the full 47-minute window gives **3.133333 GPU·h** (≤3.134 GPU·h). The measured-throughput projection for the full experiment was 27.504720 GPU·h for updates and exports.

Pilot native F@2% was Base 48.321%, R 48.035%, S 48.270% and G 47.363%. Average the two noises per scan and resample 16 paired scans 10,000 times with seed 42.

| Contrast | Interpretation | Δ pp | Paired 95% CI | Scan wins / 16 | Leave-one-scan-out range |
| --- | --- | --- | --- | --- | --- |
| G−R | Whole recipe | −0.672 | [−1.327, −0.027] | 4 | [−0.838, −0.492] |
| S−R | Filtering | +0.235 | [−0.566, +1.116] | 9 | [−0.087, +0.447] |
| G−S | Same-ID repair | −0.907 | [−1.909, −0.091] | 4 | [−1.061, −0.516] |
| R−Base | Random vs base | −0.286 | [−10.221, +10.316] | 10 | [−3.205, +2.128] |
| S−Base | Filtered vs base | −0.051 | [−10.288, +10.995] | 12 | [−3.292, +2.369] |
| G−Base | Repaired vs base | −0.958 | [−10.761, +9.541] | 7 | [−3.883, +1.412] |

The pilot justified a larger test of feasibility and uncertainty. Its negative G − S result is conditional on one training seed, one tenth of the updates and a separate test set. It is excluded from the confirmation intervals.

**What reaches the model?** Apply the same Z-up conversion, bounding-box centering and uniform longest-side scaling to 0.99999. Compare independently sampled original and final surfaces without a pair-specific fit. Encode 512³ O-Voxel flexible dual grids with byte coordinates and intersection flags. Mark occupied 8³ blocks to build the 64³ sparse-structure input. Compare the frozen 16³ latent and sparse 32³ shape coordinates. Match shape posterior means before standardization, zero-filling missing locations on their union.

| Support | Total S | Total G | Symmetric difference | Changed pairs | Mean IoU | Median IoU |
| --- | --- | --- | --- | --- | --- | --- |
| O-Voxel 512³ | 124,756,757 | 121,683,819 | 18,789,232 | 150/180 | 0.902673201 | 0.999979609 |
| SS input 64³ | 1,824,524 | 1,798,962 | 99,414 | 49/180 | 0.956000958 | 1.000000000 |
| Shape tokens 32³ | 421,927 | 418,066 | 16,097 | 43/180 | 0.968282257 | 1.000000000 |

Fine support changed on 150/180 pairs, sparse-structure latents on 49/180, shape-token locations on 43/180 and shape features on 180/180. Even the 30 identical fine supports had feature changes. The 28 L1B bakes account for 15,185 of 16,097 changed token coordinates (94.33%). Direct repaired-to-original F@2% averaged 94.331% for bakes and 99.943% for the other 152 finals. Inspect thin parts, silhouettes and removed components for high-displacement repairs. Re-encoding six matched control inputs reproduced both support and latents. This comparison cannot assign a downstream effect to baking alone.

### Training and geometry protocol

The experiment used the [TRELLIS.2 implementation](https://github.com/microsoft/TRELLIS.2/tree/75fbf0183001ed9876c8dbb35de6b68552ee08bd) and [TRELLIS.2-4B weights](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d). Frozen components include the [TRELLIS sparse-structure VAE](https://huggingface.co/microsoft/TRELLIS-image-large), O-Voxel shape encoder, decoders and DINOv3 ViT-L/16 features. The 512-resolution geometry run skips texture training. The pilot runtime used PyTorch 2.9.0+cu128, flash-attn 2.8.3, O-Voxel, CuMesh, FlexGEMM and nvdiffrast, with explicit GEMM.

Each of three arms at seeds 17, 42 and 73 uses two separately optimized attention LoRA stages. Sparse structure uses rank 8 (4,669,440 parameters), shape rank 16 (9,338,880). Each stage runs 1,000 AdamW updates at learning rate 0.0001, betas (0.9, 0.95), weight decay 0.01 and gradient clipping at 1.0. Transformers use bf16, activation checkpointing and fp32 adapter masters. Accumulate 16 single-object microbatches per update, giving 16,000 examples per stage with no token truncation. Seed controls example order, flow time, conditioning dropout and noise. All 18 stage checkpoints passed zero-and-reload equality. There was no early stopping or stage ablation.

Each scan supplies one textured 512 px view at azimuth 0° and elevation 18°. The frozen checkpoint fixed pitch 0° and yaw −90° on eight earlier development scans before held-out inference. The pilot alignment search compared 12 global rotations at 8,192 points per surface. Inference uses 12 guidance steps in each stage, checkpoint defaults and noise IDs 0 and 1 shared across arms. The nine adapted models plus one shared Base give **10 × 128 × 2 = 2,560 trials**.

Rotate predictions by the lock. Independently AABB-center each mesh and scan and scale its longest side uniformly to 0.99999. No per-scan pose search or ICP is allowed. Sample 50,000 triangle-area-weighted points per surface with deterministic scan-specific seeds shared across arms. For threshold τ equal to 1% or 2% of the normalized ground-truth bounding-box diagonal, precision is the fraction of predicted points within τ of a reference point. Recall reverses those roles. F is their harmonic mean, 2PR/(P+R). This protocol removes global scale and translation but remains sensitive to residual rotation.

Chamfer (CD) averages the two unsquared directional nearest-neighbor means and divides by the reference diagonal. Normal consistency (NC) averages absolute paired normal dot products in both directions and cannot detect winding. [Uni3D-B](https://github.com/baaivision/Uni3D) uses 10,000 gray points (RGB 0.4), centered and normalized to unit radius. EVA02-E-14-plus encodes the conditioning view and publisher description. Product text can be brief or clipped. The model never receives the descriptions or evaluation scores.

### Primary paired attribution

**Native F@2% includes zero for each failed export.** Within each scan, subtract the matched scores, average the two noise draws, then average the three training seeds equally. Shared Base outputs do not increase the sample size. With seed 42, resample 128 scan indices with replacement 1,000 times, carrying all models, seeds and noises together. The 2.5th and 97.5th percentiles give each interval. Compute per-seed and subset intervals with the same pairing and the appropriate scan count.

| Contrast | Mean [95% CI] | Seed 17 | Seed 42 | Seed 73 |
| --- | --- | --- | --- | --- |
| S − R | **+0.346 [−1.137, +1.745]** | +0.880 [−0.932, +2.494] | +0.341 [−1.267, +2.061] | −0.182 [−2.044, +1.599] |
| G − S | **+0.741 [−0.789, +2.502]** | +0.807 [−0.814, +2.860] | −0.066 [−2.122, +2.106] | +1.482 [−0.359, +3.562] |
| G − R | **+1.087 [−0.440, +2.683]** | +1.686 [−0.246, +3.826] | +0.275 [−1.531, +2.110] | +1.300 [−0.473, +3.120] |
| S − Base | **+2.912 [+0.250, +5.484]** | +3.000 [+0.179, +5.622] | +2.936 [+0.407, +5.463] | +2.801 [+0.042, +5.604] |
| G − Base | **+3.653 [+0.835, +6.641]** | +3.807 [+0.897, +6.952] | +2.869 [−0.068, +5.815] | +4.283 [+1.446, +7.169] |
| R − Base | **+2.566 [−0.180, +5.262]** | +2.120 [−0.649, +5.000] | +2.594 [−0.008, +5.230] | +2.983 [+0.183, +5.744] |

The filtering estimate reverses at seed 73. The repair estimate reverses at seed 42. The combined estimate favors G at all three seeds but all three intervals include zero. The +3.653 pp G − Base comparison includes adaptation. The incremental estimate for repair is **G − S = +0.741 pp**, conditional on these selected IDs and raw views. Use the direct contrasts to attribute effects.

**Absolute results.** F columns are percentages. Except for primary F@2%, measures condition on readable meshes. I and T denote image and text cosine.

| Arm · seed | Exports | F@2% | F@2% success | F@1% | CD / diag | NC | Uni3D-I | Uni3D-T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 254/256 | 40.465 | 40.783 | 27.522 | 0.062289 | 0.59772 | 0.21749 | 0.15037 |
| R · 17 | 254/256 | 42.585 | 42.920 | 29.159 | 0.061465 | 0.60020 | 0.20547 | 0.14997 |
| R · 42 | 254/256 | 43.059 | 43.398 | 29.613 | 0.060846 | 0.60393 | 0.20724 | 0.14900 |
| R · 73 | 254/256 | 43.447 | 43.789 | 30.209 | 0.060444 | 0.60557 | 0.21042 | 0.15319 |
| **R · mean** | 762/768 | 43.030 | 43.369 | 29.660 | 0.060918 | 0.60323 | 0.20771 | 0.15072 |
| S · 17 | 254/256 | 43.464 | 43.807 | 30.277 | 0.060016 | 0.61017 | 0.21792 | 0.15434 |
| S · 42 | 255/256 | 43.400 | 43.570 | 29.876 | 0.058613 | 0.60884 | 0.22018 | 0.15550 |
| S · 73 | 255/256 | 43.266 | 43.435 | 29.751 | 0.060194 | 0.60630 | 0.21759 | 0.15377 |
| **S · mean** | 764/768 | 43.377 | 43.604 | 29.968 | 0.059607 | 0.60843 | 0.21856 | 0.15453 |
| G · 17 | 256/256 | 44.271 | 44.271 | 30.325 | 0.058930 | 0.61218 | 0.22532 | 0.15703 |
| G · 42 | 255/256 | 43.334 | 43.504 | 29.753 | 0.059119 | 0.60872 | 0.22413 | 0.15495 |
| G · 73 | 256/256 | 44.747 | 44.747 | 30.764 | 0.058341 | 0.61623 | 0.22238 | 0.15447 |
| **G · mean** | 767/768 | 44.117 | 44.175 | 30.281 | 0.058796 | 0.61238 | 0.22394 | 0.15548 |

### Missing exports and sensitivity

All 13 primary failures (0.508%) were CUDA out-of-memory events on one scan, leaving 2,547 primary successes. A Base process crossed the 65 GiB reservation guard after 22 logged trials. After verification of all 22 prefix hashes, the unlogged trial reproduced the memory failure in a fresh process and was counted once. The exporter now records each result before cache cleanup and the residual reservation check. Primary successes had verified mesh digests, native and cleaned metrics and both Uni3D scores. All 35 generation spot checks reproduced the vertex and face arrays exactly.

**Failure rate changes (pp).** Positive is worse. G had five fewer failures than R.

| Contrast | Mean [95% CI] | Seed 17 | Seed 42 | Seed 73 |
| --- | --- | --- | --- | --- |
| S − R | **−0.260 [−0.781, +0.000]** | +0.000 [+0.000, +0.000] | −0.391 [−1.172, +0.000] | −0.391 [−1.172, +0.000] |
| G − S | **−0.391 [−1.172, +0.000]** | −0.781 [−2.344, +0.000] | +0.000 [+0.000, +0.000] | −0.391 [−1.172, +0.000] |
| G − R | **−0.651 [−1.953, +0.000]** | −0.781 [−2.344, +0.000] | −0.391 [−1.172, +0.000] | −0.781 [−2.344, +0.000] |
| S − Base | **−0.260 [−0.781, +0.000]** | +0.000 [+0.000, +0.000] | −0.391 [−1.172, +0.000] | −0.391 [−1.172, +0.000] |
| G − Base | **−0.651 [−1.953, +0.000]** | −0.781 [−2.344, +0.000] | −0.391 [−1.172, +0.000] | −0.781 [−2.344, +0.000] |
| R − Base | **+0.000 [+0.000, +0.000]** | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

**Complete pairs (pp).** Require both arms to have every required noise and seed before resampling. The pooled contrasts retain 127 scans. These paired estimates differ from the arm-specific success-only column above.

| Contrast | Mean [95% CI] | Seed 17 | Seed 42 | Seed 73 |
| --- | --- | --- | --- | --- |
| S − R | **+0.181 [−1.344, +1.553]** | +0.887 [−0.899, +2.507] | +0.087 [−1.537, +1.675] | −0.431 [−2.341, +1.200] |
| G − S | **+0.494 [−1.169, +2.135]** | +0.306 [−1.250, +2.017] | −0.067 [−2.222, +2.128] | +1.243 [−0.646, +3.209] |
| G − R | **+0.675 [−0.691, +2.260]** | +1.193 [−0.440, +3.149] | +0.020 [−1.750, +1.904] | +0.811 [−0.804, +2.506] |
| S − Base | **+2.767 [+0.163, +5.416]** | +3.023 [+0.236, +5.754] | +2.701 [+0.234, +5.397] | +2.575 [−0.193, +5.398] |
| G − Base | **+3.261 [+0.692, +5.998]** | +3.330 [+0.529, +6.151] | +2.634 [−0.215, +5.513] | +3.818 [+1.258, +6.461] |
| R − Base | **+2.586 [−0.192, +5.346]** | +2.137 [−0.650, +4.892] | +2.615 [−0.170, +5.277] | +3.006 [+0.205, +5.887] |

**Tiled recovery (pp).** Decode only the 13 missing surfaces separately with the same weights, inputs, resolution, noise and schedule. Split sparse convolution workspace into blocks of 262,144 output rows. Re-score all 2,560 surfaces under the full protocol. Among eight successful controls repeated both ways, 0/8 PLY files were byte-identical. Minimum direct F@2% was 99.9970% and the largest absolute score change against the scan was 0.1399 pp. The execution paths are distinguishable. The primary zeros remain intact.

| Contrast | Mean [95% CI] | Seed 17 | Seed 42 | Seed 73 |
| --- | --- | --- | --- | --- |
| S − R | **+0.231 [−1.227, +1.609]** | +0.947 [−0.881, +2.544] | +0.154 [−1.403, +1.839] | −0.408 [−2.343, +1.320] |
| G − S | **+0.498 [−0.941, +2.242]** | +0.302 [−1.188, +2.049] | −0.066 [−2.122, +2.107] | +1.259 [−0.507, +3.439] |
| G − R | **+0.729 [−0.691, +2.168]** | +1.249 [−0.492, +3.052] | +0.088 [−1.658, +1.907] | +0.851 [−0.796, +2.403] |
| S − Base | **+2.815 [+0.180, +5.363]** | +3.076 [+0.256, +5.761] | +2.774 [+0.265, +5.296] | +2.594 [−0.116, +5.266] |
| G − Base | **+3.313 [+0.596, +6.074]** | +3.377 [+0.618, +6.285] | +2.708 [−0.269, +5.649] | +3.853 [+1.269, +6.567] |
| R − Base | **+2.584 [−0.162, +5.262]** | +2.128 [−0.641, +5.024] | +2.620 [+0.018, +5.302] | +3.002 [+0.200, +5.746] |

With all 2,560 meshes the absolute means were Base 40.894%, R 43.478%, S 43.709% and G 44.207%. The G − R estimates of +0.675 pp on complete scans and +0.729 pp with recovery both leave the adoption decision unchanged.

### Secondary geometry and production usability

These comparisons use complete successful scan pairs. Smaller CD is better. Secondary metrics, regional slices and topology comparisons are exploratory and have no multiplicity correction.

| Contrast | Paired scans | F@1% pp | CD / diag | NC | Uni3D-I | Uni3D-T |
| --- | --- | --- | --- | --- | --- | --- |
| S − R | 127 | +0.283 [−0.816, +1.304] | −0.001203 [−0.003523, +0.001235] | +0.00509 [−0.00401, +0.01399] | +0.01075 [+0.00742, +0.01426] | +0.00387 [+0.00114, +0.00636] |
| G − S | 127 | +0.266 [−0.827, +1.492] | −0.000650 [−0.003378, +0.002053] | +0.00408 [−0.00704, +0.01550] | +0.00528 [+0.00240, +0.00827] | +0.00106 [−0.00140, +0.00321] |
| G − R | 127 | +0.549 [−0.542, +1.788] | −0.001853 [−0.004789, +0.000689] | +0.00917 [+0.00014, +0.01864] | +0.01603 [+0.01173, +0.02030] | +0.00493 [+0.00173, +0.00821] |
| S − Base | 127 | +2.421 [+0.326, +4.651] | −0.002574 [−0.006602, +0.001557] | +0.01061 [−0.00417, +0.02509] | +0.00097 [−0.00398, +0.00612] | +0.00422 [+0.00045, +0.00890] |
| G − Base | 127 | +2.687 [+0.563, +5.099] | −0.003224 [−0.007206, +0.000975] | +0.01469 [+0.00043, +0.02864] | +0.00625 [+0.00163, +0.01130] | +0.00528 [+0.00135, +0.00945] |
| R − Base | 127 | +2.138 [−0.118, +4.522] | −0.001371 [−0.005440, +0.002881] | +0.00551 [−0.00879, +0.01942] | −0.00978 [−0.01483, −0.00461] | +0.00035 [−0.00373, +0.00460] |

GT-only masks define rear points by negative normal dot camera direction. Thin points require an opposing inward-ray hit within 2% of the diagonal and normal dot product below −0.5. Detail requires at least four of the 16 nearest other GT samples to lie within 2% of the diagonal with unsigned normal directions differing by ≥30°. Regions overlap. Winding affects rear and thin masks, and noise or close sheets can trigger the detail heuristic. Omit unsupported regions. There are 110 complete paired scans for thin points and 127 for the other masks.

| Region | Scans with support | Mean GT area % | Base recall % | R recall % | S recall % | G recall % |
| --- | --- | --- | --- | --- | --- | --- |
| Front | 128 | 49.207 | 39.775 | 45.127 | 44.745 | 44.658 |
| Back | 128 | 50.793 | 42.122 | 47.348 | 46.655 | 46.059 |
| Thin | 111 | 8.684 | 36.847 | 40.705 | 40.422 | 41.274 |
| Detail | 128 | 19.684 | 40.011 | 46.388 | 46.259 | 45.813 |

| Contrast | Rear recall pp | Thin recall pp | Detail recall pp | Front recall pp |
| --- | --- | --- | --- | --- |
| S − R | −0.833 [−2.486, +0.630] | −0.463 [−2.639, +1.556] | −0.270 [−1.954, +1.411] | −0.484 [−2.099, +1.001] |
| G − S | −0.767 [−2.636, +1.005] | +0.587 [−1.220, +2.528] | −0.661 [−2.641, +1.034] | −0.259 [−1.924, +1.322] |
| G − R | −1.600 [−3.205, +0.042] | +0.124 [−1.475, +1.890] | −0.930 [−2.661, +0.890] | −0.743 [−2.231, +0.771] |
| S − Base | +4.393 [+1.615, +7.418] | +3.394 [−0.019, +6.832] | +6.108 [+3.044, +9.219] | +4.868 [+2.301, +7.786] |
| G − Base | +3.626 [+0.523, +6.511] | +3.981 [+0.370, +7.551] | +5.447 [+2.367, +8.339] | +4.609 [+2.062, +7.286] |
| R − Base | +5.226 [+2.071, +8.345] | +3.857 [+0.088, +7.538] | +6.377 [+3.059, +9.752] | +5.352 [+2.489, +8.322] |

The positive G − R Uni3D image change of +0.01603 [+0.01173, +0.02030] coexists with uncertain rear, thin and detail recall changes. Keep direct surface tests alongside embedding similarity.

**Native topology.** Closure requires two incident faces per edge. Edge and vertex manifoldness permit boundaries, with vertex manifoldness also requiring edge manifoldness. PyMeshLab selects self-intersecting faces (SI). The two SI columns report meshes with any selected face and the mean per-mesh percentage of selected faces. Floaters are vertex-connected islands under 1% of total surface area excluding the largest. All columns except failure rate use readable exports.

| Arm · seed | Fail % | Closed % | Edge % | Vertex % | SI mesh % | SI faces % | Any floater % | Mean floaters | Mean faces |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 0.781 | 0.787 | 0.787 | 0.787 | 98.031 | 0.357 | 70.472 | 23.45 | 1,900,389.9 |
| R · 17 | 0.781 | 1.575 | 1.969 | 1.969 | 96.850 | 0.390 | 80.315 | 411.52 | 2,791,009.4 |
| R · 42 | 0.781 | 0.394 | 0.394 | 0.394 | 98.031 | 0.436 | 80.709 | 169.50 | 2,664,954.2 |
| R · 73 | 0.781 | 0.394 | 0.394 | 0.394 | 98.425 | 0.365 | 80.709 | 227.98 | 2,589,334.4 |
| **R · mean** | 0.781 | 0.787 | 0.919 | 0.919 | 97.769 | 0.397 | 80.577 | 269.67 | 2,681,766.0 |
| S · 17 | 0.781 | 2.362 | 2.362 | 2.362 | 97.244 | 0.477 | 76.378 | 158.98 | 2,310,204.4 |
| S · 42 | 0.391 | 1.961 | 1.961 | 1.961 | 97.255 | 0.440 | 74.510 | 154.55 | 2,185,997.9 |
| S · 73 | 0.391 | 2.353 | 2.353 | 2.353 | 97.255 | 0.424 | 74.902 | 147.00 | 2,273,543.8 |
| **S · mean** | 0.521 | 2.225 | 2.225 | 2.225 | 97.251 | 0.447 | 75.262 | 153.50 | 2,256,511.9 |
| G · 17 | 0.000 | 1.172 | 1.172 | 1.172 | 97.656 | 0.307 | 67.188 | 203.81 | 2,079,848.9 |
| G · 42 | 0.391 | 1.961 | 1.961 | 1.961 | 97.255 | 0.240 | 61.961 | 72.45 | 1,982,799.0 |
| G · 73 | 0.000 | 1.562 | 1.562 | 1.562 | 97.266 | 0.222 | 67.578 | 193.76 | 1,964,479.2 |
| **G · mean** | 0.130 | 1.565 | 1.565 | 1.565 | 97.392 | 0.256 | 65.580 | 156.78 | 2,009,076.6 |

**Paired topology contrasts.** Rates are in pp. Counts use their original units.

| Contrast | Closed | Edge | Vertex | SI faces | Any floater | Mean floaters | Mean faces |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S − R | +1.44 [+0.26, +2.89] | +1.31 [+0.26, +2.62] | +1.31 [+0.26, +2.62] | +0.0471 [−0.0521, +0.1654] | −5.38 [−9.45, −1.31] | −116.13 [−209.21, −44.18] | −477185 [−656392, −323682] |
| G − S | −0.66 [−1.32, −0.13] | −0.66 [−1.32, −0.13] | −0.66 [−1.32, −0.13] | −0.1943 [−0.2995, −0.1180] | −9.84 [−14.44, −5.51] | −3.88 [−35.96, +31.38] | −298020 [−386344, −219327] |
| G − R | +0.79 [−0.13, +1.84] | +0.66 [−0.13, +1.71] | +0.66 [−0.13, +1.71] | −0.1472 [−0.2017, −0.0953] | −15.22 [−20.21, −10.37] | −120.01 [−209.73, −48.89] | −775205 [−990222, −588920] |
| S − Base | +1.44 [+0.39, +2.76] | +1.44 [+0.39, +2.76] | +1.44 [+0.39, +2.76] | +0.0869 [−0.0189, +0.2201] | +4.72 [−0.66, +10.76] | +130.09 [+16.38, +328.25] | +304191 [+184211, +423580] |
| G − Base | +0.79 [+0.00, +1.84] | +0.79 [+0.00, +1.84] | +0.79 [+0.00, +1.84] | −0.1074 [−0.1768, −0.0451] | −5.12 [−10.89, +0.92] | +126.21 [+7.66, +335.72] | +6171 [−136111, +139666] |
| R − Base | +0.00 [−1.05, +0.79] | +0.13 [−0.92, +0.92] | +0.13 [−0.92, +0.92] | +0.0398 [−0.0327, +0.1142] | +10.10 [+4.59, +16.14] | +246.22 [+80.44, +535.19] | +781376 [+581087, +986434] |

G − S reduced the share with floaters by 9.84 pp on complete pairs, yet only 1.565% of readable G meshes were closed compared with 2.225% for S. Fixed cleanup removes floaters, zero-area faces and unreferenced vertices. It left 97.392% of G meshes with detected intersections. Success-only G F@2% moved from 44.175% to 44.132%. Enforce topology independently before using these surfaces for solid operations.

### Compute ledger and limitations

Four nodes provided 16 RTX PRO 5000 72 GB Blackwell GPUs. Sixteen stages started first and the last two shape stages took the next available slots. Inference used all 16 GPUs. The 18,000 updates alone took 24.722811 GPU·h and timed primary exports took 3.244704 GPU·h. This 27.967515 GPU·h subtotal is comparable to the pilot projection. The ledger below includes startup, shutdown, verification and the interrupted process. It sums elapsed seconds per single-GPU process after checking for overlap on each slot. CPU scoring, idle gaps, pilot work and reused caches are excluded.

| Charged work | Processes | GPU seconds | GPU hours |
| --- | --- | --- | --- |
| Training | 18 | 89288.538458 | 24.80237179 |
| Conditioning | 1 | 7.407043 | 0.00205751 |
| Completed inference processes | 35 | 12699.952112 | 3.52776448 |
| Interrupted Base inference | 1 | 116.260885 | 0.03229469 |
| Primary Uni3D | 35 | 3073.945401 | 0.85387372 |
| Memory sensitivity and controls | 8 | 580.772455 | 0.16132568 |
| Sensitivity Uni3D | 8 | 625.749860 | 0.17381941 |
| **Primary including interruption** |  | 105186.103900 | 29.21836219 |
| **Total including diagnostics** | 106 | 106392.626215 | 29.55350728 |

The per-stage loss, token and memory records are in the [primary aggregates](benchmarks/v1_2/trellis2_full_2560.json). This experiment estimates performance for one training draw per arm, three optimization seeds, one view protocol and one checkpoint. Scan intervals do not cover fresh roster draws or the population of optimizer seeds. Selection combines gates with different objects and coarse quota matching. Same-ID substitution combines bakes, lighter repairs and re-export changes. To test a damage-triggered policy, repeat with independent draws and a separate arm that changes only targets with preclassified defects.

## Offline replay

### Public figures and tables

From the source tree, install the development dependencies and redraw the three plates without a GPU or network access during plotting.

```sh
python -m pip install -e '.[dev]'
python scripts/generate_v12_figures.py --output-dir outputs/v12-figures
```

[The script](../scripts/generate_v12_figures.py) reads the aggregates, places all marks and checks text bounding boxes. The attribution PNG also carries the two lossless rows of mesh renders. The script verifies their pixel digest and redraws every label, mean and interval. It can alternatively extract those rows from the original six-row montage with `--comparison trellis2_full_comparison.png`. Numeric aggregates alone cannot reconstruct meshes. For byte comparison use the release rendering environment (Python 3.12.16, Matplotlib 3.11.2, Pillow 13.0.0 and NumPy 2.6.0). Font and compression libraries can change output bytes.

Reference surfaces in the [attribution plate](assets/v1_2/trellis2_lora_attribution_v12.png) are from [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/google-scanned-objects), Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge normalized the scans and rendered them in clay with two-sided shading. The plate crops and resizes the shoe and basket rows of the six preselected examples. All models use the same camera and scale within a row. At seed 42, noise 0 the shoe scored 77.85% for S and 22.51% for G. The basket scored 86.96% for Base. These examples illustrate pose and detail errors. Only the pooled estimates enter the decision.

| Public file | Contents |
| --- | --- |
| [calibration_v12.json](benchmarks/v1_2/calibration_v12.json) | Development and held-out reliability matrices, controls, human anchor and distribution curves. No per-object series. |
| [round2_diagnosis_v12.json](benchmarks/v1_2/round2_diagnosis_v12.json) | Budgets, gallery-level mining summaries, all arm means, contrasts and individual seed summaries. |
| [pilot_metrics.json](benchmarks/v1_2/pilot_metrics.json) | Pilot arm and paired results, aggregate preprocessing and compute measurements. |
| [trellis2_full_2560.json](benchmarks/v1_2/trellis2_full_2560.json) | Frozen protocol, primary paired estimates, arm, model and slice statistics, training and cost summaries. |
| [trellis2_tiled_sensitivity.json](benchmarks/v1_2/trellis2_tiled_sensitivity.json) | Independent recovery analysis using the same scoring protocol. |

The next example reads paired estimates at full precision from the public files.

```python
import json
from pathlib import Path

root = Path("docs/benchmarks/v1_2")
primary = json.loads((root / "trellis2_full_2560.json").read_text())
for name in ("G-Base", "S-R", "G-S", "G-R"):
    pair = primary["comparisons"][name]
    print(name, pair["f2"], {s: v["f2"] for s, v in pair["by_seed"].items()})
```

### Recomputing statistics from authorized records

The public release excludes raw predictions, training histories, data locks and asset identifiers. The round-two item records lack public redistribution declarations. The following CPU commands require an authorized copy of the corresponding sealed inputs. Set `JUDGES`, `RECIPE` and `GEOMETRY` to those directories. Use fresh output paths. This step recomputes statistics from recorded observations. Repeating the original measurements requires the source assets, checkpoints and render or training runtimes.

```sh
mkdir -p outputs/replay
meshforge eval-calibrate "$JUDGES/items.jsonl" --output outputs/replay/judges.json
meshforge eval-round2 "$RECIPE/study_lock.json" "$RECIPE/item_predictions.jsonl" --output outputs/replay/recipe.json
meshforge eval-replay "$GEOMETRY/item_predictions_2560.jsonl" --output outputs/replay/primary.json
meshforge eval-replay "$GEOMETRY/item_predictions_tiled_sensitivity.jsonl" --output outputs/replay/tiled.json
cmp outputs/replay/judges.json "$JUDGES/calibration_v12.json"
cmp outputs/replay/recipe.json "$RECIPE/round2_diagnosis_v12.json"
cmp outputs/replay/primary.json "$GEOMETRY/trellis2_full_2560.json"
cmp outputs/replay/tiled.json "$GEOMETRY/trellis2_tiled_sensitivity.json"
```

Each replay matched the corresponding full study summary byte for byte in the release environment. Compare against those original summaries. Only the round-two summary was already aggregate-only and could ship unchanged. Numerical libraries may differ in floating-point reductions. The pilot has separate preprocessing and single-seed tables and does not use the confirmation stream.

For a fresh geometry study, `meshforge eval-gen3d-lora --help` lists the phase arguments. Use a new run directory and authorized assets. Prepare `split` with the production inventory, independent scans and exposure exclusions. Then run `voxelize`, `encode`, `diagnose` and `condition`. Run `train` separately for R, S and G with `--stage both --seeds 17 42 73 --steps 1000`. Lock the development rotation with `align` before held-out generation. Use `generate` with `--noises 0 1 --limit 128`, merge any shards before scoring, and run `score --regions` and `auxiliary`. The frozen Base is shared across seeds. With scored outputs and a frozen provenance record, seal and replay the study as follows.

```sh
meshforge eval-gen3d-lora seal --run "$RUN" --seeds 17 42 73 --noises 0 1 \
  --limit 128 --draws 1000 --provenance "$PROVENANCE" --items outputs/replay/new-study.jsonl
python -m meshforge.eval.replay outputs/replay/new-study.jsonl > outputs/replay/new-study.json
```

### Release audit scope

```sh
ruff check .
pytest -q
python3 scripts/sanitize_check.py --deep --since v1.1.0
python3 scripts/sanitize_check.py --deep --root docs/assets
python3 scripts/sanitize_check.py --deep --root docs/benchmarks/v1_2
```

The release gate covers the working tree, Git index and all new commits since v1.1.0. The wheel, source archive and figure files are checked separately. The three v1.2 PNGs contain only RGB image data in IHDR, IDAT and IEND chunks. No item-level predictions are distributed.

An unrestricted `python3 scripts/sanitize_check.py --deep` also traverses older public history. It reports **five inherited findings**. Commit `4d46583` contains two old PNG metadata chunks and two historical scanner pattern literals. Commit `cad581f` contains one old PNG metadata chunk. They remain in public v0.1.x history. No public commit was rewritten and no sanitizer rule was relaxed. Automated checks cover known patterns and structure. They cannot establish redistribution rights or the absence of unknown aliases.
