# MeshForge v1.4.0 · What should coding agents change in a 3D training set?

**Keep automated edits in shadow evaluation, use exact part labels for synthetic supervision, and retain fixed 10% for retrieval.** The three experiments test different decisions. Each one measures the output after a downstream check.

| Question | Evidence that sets the limit |
| --- | --- |
| Can a reusable operator admit rejected meshes? | Two unique shadow passes among 576 rejections. Zero passed a strict clean reimport. |
| Can an articulated program supply transferable labels? | Exact labels gained 21.37 pp on unseen templates and lost 8.54 pp on five physical objects against SAM2 on the same training geometry. |
| Can a search replace the retrieval recipe? | Random search led by mean. Neither challenger cleared the lower confidence bound. The coding agent also lost 2.42 pp on hard queries in gallery G2. |

All three studies used local Qwen2.5-Coder-14B-Instruct inference. The host supplies the permitted operations, the validation checks and the final decision. [Aggregate JSON files](benchmarks/v1_4/) retain the original precision. Differences use unrounded paired data, expressed in percentage points (pp). The model weights, generated replies, individual predictions and raw asset files remain outside the release.

## 1. Coding to operator · Separate exact restoration from admission

[Operator measurements](benchmarks/v1_4/coding_to_operator_v14.json) cover two mechanisms in indexed GLB meshes. The first removes triangles with exactly zero area. The second removes repeated index triples under cyclic rotation, preserving the original winding and primitive boundaries. Per mechanism, five examples informed the model, 15 files checked development behaviour and 80 locked cases measured restoration. The controlled defects inserted 2–20 triangles per mesh. A repeated endpoint is a narrow test for zero area.

Qwen proposed trigger conditions and actions in a restricted expression language. The host supplied geometry primitives and an independent verifier. The benchmark allowed at most a 1% face change and zero displacement. It rechecked retained corner order, channels, transforms, materials, image bytes and repeat stability before writing a separate candidate. The expert and generated operators produced identical bytes on all edits.

![Controlled restorations, matched L2 subset, negative controls and stages of the natural rejection sample](assets/v1_4/operator_shadow.png)

### Three denominators matter

- **160 controlled cases.** Both reusable operators exactly restored the canonical GLB on 160/160. Ordinary L1 retained geometry, UVs and textures on all 160 but all attributes on only 11. Small normal changes can break an exact match without a visible difference. On a matched subset of 20, production per-asset L2 accepted 0/20 edits. All 20 initial import audits saw empty defect lists.
- **300 separate controls.** Both operators attempted zero edits and changed zero accepted assets. Across both predicates each arm recorded 577 nontriggers and 23 explicit rejections. The one-sided 95% upper bound per independent control was 0.994%. The selected set contained only one thin sheet.
- **576 natural rejections.** A stratified sample of rejected Objaverse GLBs yielded 14 zero-area and eight repeated-triangle candidates on the surviving branches. Five abstentions left 17 eligible edits. These removed 46 zero-area and 700 repeated faces. None cleared geometry alone. After L1, three passed the in-memory geometry gate, two passed six-view scoring and deduplication, and **zero** passed strict clean reimport in Blender. L1 alone produced zero new unique passes.

The shadow gain was **+0.347 pp**, conservative paired 95% interval **[−0.729, +1.403]**. The interval subtracts simultaneous 97.5% exact binomial bounds on paired wins and losses. The 559 non-interventions keep their baseline decision. All three apparent geometry passes returned to L1 on disk due to flipped normals or coincident vertices. Keep the operator out of automatic production promotion.

A second application preserved all 177 edited files per reusable arm. The fixed qualification time was 33.769127531 s and matched replay averaged 0.0880801062 s per input. Full L2 averaged 18.8243959797 s on the matched subset. The cost per strict new admission remains undefined because that count was zero.

## 2. Coding to parametric family · Measure labels in both domains

The [family measurements](benchmarks/v1_4/parametric_family_v14.json) separate authored programs, guided coding and downstream fits.

**Authored library.** Twelve cabinet, drawer and lid templates generated 64 held-out variants each. All 768 passed geometric and motion checks. Seven near duplicates failed the normalized 0.02 diversity threshold, leaving **761/768**. The independent extreme-value sweep passed **1,392/1,392**. Joints, parent links, metric dimensions and part IDs survive assembly export. Flattened views carry one label per face.

**Guided coding.** A prompt pilot failed on three programs. After adding panel intervals, pivots and motion directions, three guided programs admitted **191/192** variants. Warm model time was 0.1243 s per valid variant for the guided run and **0.761 s** including the failed pilot. With the pilot charged, savings were 97.23% against serial planning plus coding and 66.04% against batched direct coding. The latter misses 80%. These costs exclude human specification, setup, validation, rendering and training. The experiment tests implementation from detailed specifications.

**Counterfactuals.** For each of 36 instances the cameras fit the union of three poses, giving **36 × 3 × 2 = 216** synchronized 384² Cycles OptiX frames. Persistent part indices identify moving components. No foreground touched the border. Across 11,143,898 interior pixels none exceeded 0.001 error against the assigned material factors. On 24 instances under two held-out lights, procedural, projected and fixed materials gave cross-view residual MAE of 0.03359, 0.07558 and 0.04927. The procedural arm knew the true parameters.

![Class-colored matched cabinet and drawer poses with paired segmentation results](assets/v1_4/family_transfer.png)

*The illustrations are CPU projections rebuilt from the measured programs, seeds and camera transforms. Colors distinguish body, moving panels and handles. The rendering measurements above use the original OptiX study.*

### Fixed-budget part segmentation

Six training sets × three fixed seeds (7, 42, 113) gave **18 fits**. Every arm used 192 shapes, 4,096 points per shape and 24 epochs. A PointNet-style head used local and global features with six projected depth and occupancy views. The final epoch was fixed. A second run reproduced all 18 checkpoint hashes, losses and per-object confusion matrices.

| Training data | Unseen synthetic templates, macro IoU | Physical depth, macro IoU |
| --- | ---: | ---: |
| Three held-out-template control programs, exact | 75.04% | 32.89% |
| One-shot PCG + SAM2 | 58.15% | 25.21% |
| Hunyuan3D-2mini + SAM2 | 46.28% | 27.83% |
| 12 × 16 family + SAM2 | 54.41% | 34.30% |
| 12 × 16 family + exact | 75.77% | 25.76% |
| 6 × 32 family + exact | 69.62% | 20.89% |

The direct label comparison holds all 192 training shapes fixed. On 84 instances from six unseen synthetic templates the paired change was **+21.37 pp [14.38, 28.89]**. On five [RBO](https://tu-rbo.github.io/articulated-objects/) objects it was **−8.54 pp [−16.47, −3.12]**. The largest physical gap was on moving panels. Increasing template breadth at fixed budget gave +6.15 pp [−0.20, 10.27] and +4.87 pp [−0.46, 13.10] respectively.

The analysis pools point confusion matrices by domain and seed, then averages supported class IoU. The 10,000 paired bootstrap resamples use entire templates or physical objects. The five physical examples use approximate analyst labels on one depth capture per object. Only two have reliable handle returns. No supervised real training arm was available. This small comparison warrants testing the sensor domain separately.

## 3. Coding to data recipe · Freeze the challenger before opening test galleries

The [search measurements](benchmarks/v1_4/recipe_search_v14.json) use 180 real assets, 310 screened generated candidates and 28 accepted procedural candidates. The fixed 10% comparator uses a locked 40-member Hunyuan subset. Its 5,760 draws per head include 5,184 real and 576 synthetic examples. Pure real retains all 180 real IDs. The common training roster differs from the per-gallery design of v1.2.

Both searches received 12 development fits. A bounded YAML parser and restricted arithmetic evaluator checked proposals. The agent saw only training summaries and prior development feedback. Trial 1 proposed infeasible caps, so a blind feasible random draw filled that slot. Eleven model proposals were feasible. Trial 3 selected 1,958 real, 2,304 Hunyuan and 1,498 procedural draws. Random trial 10 selected 3,600, 1,920 and 240.

![Development trial recalls and locked means with hard-query regression on gallery G2](assets/v1_4/recipe_search.png)

| Arm | Development R@1 | Locked R@1 ± sample SD | Hard R@1 | Depth AbsRel |
| --- | ---: | ---: | ---: | ---: |
| Pure real | 41% | 26.00 ± 7.23% | 23.08% | 0.06778 |
| Fixed 10% | 42% | 42.78 ± 2.95% | 37.47% | 0.06931 |
| Random | 52% | 45.78 ± 4.66% | 40.75% | 0.07183 |
| Agent | 50% | 44.67 ± 4.24% | 43.50% | 0.06773 |

The 26 development fits included two fixed controls. Each used one validation set of 100 items with 44 hard queries. Before test access the host froze all recipes and named random trial 10 the challenger. Twelve final fits evaluated four arms, three seeds and three previously used 100-item galleries. The 36 cells contain 3,600 query ranks. Each fit used frozen features and 360 steps × 16 examples per head.

Adoption requires at least +2.00 pp overall against fixed, a strictly positive lower 95% bound and no decline on the hard subset of any gallery. The 1,000 paired resamples vary queries within galleries at fixed ranks, averaging galleries and seeds equally.

- The agent gained **+1.89 pp [−2.67, +6.44]**. Its hard change averaged +6.03 pp, split **+8.20 / −2.42 / +12.32** across G1, G2 and G3. It missed all three checks.
- Random gained **+3.00 pp [−1.00, +7.44]** and failed the lower bound. The agent trailed random by 1.11 pp overall. Depth was secondary and could not change promotion.

Keep **fixed 10% for this retrieval setting**. The [v1.3 geometry experiment](TECHNICAL_REPORT_V1_3.md) separately supports retaining pure G for TRELLIS.2-4B.

## Local use and reproduction

Install the project with its development dependencies. From the checkout, regenerate all three figures with `python -m scripts.generate_v14_figures`. The [script](../scripts/generate_v14_figures.py) uses the shipped aggregates and parametric library. Run the small offline [CLI regressions](../tests/test_cli_v14.py) with `pytest -q tests/test_cli_v14.py`. Install PyTorch to exercise the feature-fit test.

| Command | Behaviour |
| --- | --- |
| `meshforge coding-op MESH.glb -o OUT --rule zero-area` | Run the expert predicate in shadow mode. Use `--rule repeated` or `--spec SPEC.json` for a serialized restricted operator. The decision records abstention or rollback. A separate candidate still requires independent scoring. |
| `meshforge parametric-family floor_cabinet --seed 17 -o OUT` | Use an empty directory. Validate the assembly, then write its source manifest, GLB, material script, three flattened states, face IDs and matched camera rig. |
| `meshforge recipe-search STUDY.json --cache CACHE -o RUN` | Fit both heads on pinned four-view feature bundles. Defaults to CPU and deterministic proposals. Supply `--checkpoint` for a local coder with transformers and `--device` for the intended device. |
| `meshforge recipe-search STUDY.json -o RUN --replay DIGEST` | Verify the journal and recompute the locked retrieval decision using the returned `history_sha256` without model weights, tensors or new fits. Use the same interpreter and adapter code. |

The study JSON contains `dev_train`, `dev_val`, `locked_test_galleries` and `features`. All split rows carry `asset_id`, `lineage_id`, `family_id` and `split`. Development training rows add `category`, `source`, `topology`, `uv_jacobian`, `trimodal_alignment` and `multiview_consistency`. Each quality score is in [0,1] with higher values preferred. Queries carry a boolean `hard` mask. The gallery mapping needs at least two disjoint sets with split `locked_test`.

Each asset ID maps to a feature descriptor with `key`, `caption` and the lowercase `sha256` of the matching `KEY.pt` bundle from the [frozen feature cache](../meshforge/eval/flywheel_v1.py). Optional fields include `steps`, `batch_size`, `trials`, `seed` and `fixed_synthetic_ids`. Use a fresh private directory for each run and retain the journal and digest together. The released aggregates regenerate the figures. Full experiment replay requires the original authorized inputs.
