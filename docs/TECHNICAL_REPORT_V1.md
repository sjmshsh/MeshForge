# MeshForge v1.0.0 technical report

**What survives 3D curation, and which survivors help downstream models?**

[Overview](../README.md) · [System architecture](ARCHITECTURE.md) · [Production runbook](production_v1.md) · [Figure data and credits](benchmarks/v1/README.md)

## Abstract

A mesh can be watertight, visually similar to its source and still unsuitable for training. MeshForge records these decisions separately. A four-node, 16-GPU run processed 3,048 real assets and 352 generation prompts in 2,210.018 seconds. The system scored 3,387 candidates, retained 3,364 unique records and accepted 546 for training. Among 298 real meshes that passed the texture-transfer gate, only 58 passed global curation. Both locally successful agent repairs failed the global checks.

Downstream experiments held membership fixed across three optimization seeds and held the number of assets, views and optimizer steps fixed across policies. In the five-way comparison, the full recipe reduced mean depth AbsRel by 15.0% relative to raw, while L1A led text-to-3D retrieval. In the mixture sweep, 0% generated data led depth, 15% led retrieval and 50% led normal prediction. Replacing 40 real examples with targeted generated examples worsened all seven headline means on the 39 matching test queries. These are observations from one split with frozen feature extractors.

## 1. Experimental design

The study separates **operator verification**, **production accounting** and **downstream utility**. Each answers a different question. Pilot studies selected cases to exercise particular capabilities. The production run measured coverage on a fixed manifest and explicitly screened subgroups. The downstream study compared data policies under a fixed training budget.

| Measurement | Population | Interpretation |
| :---: | :---: | :---: |
| Geometry pilot | 20 defective textured assets, eight representation exports | Matched appearance, topology and coordinate checks |
| Annotation pilot | 16 selected Objaverse assets, 96 views | Mask agreement and retrieval sanity checks |
| Synthesis pilot | 30 generated meshes, eight L2 candidates, six additional PCG prompts | Surface validity, visual review, simulation and rollback |
| Production | 2,736 Objaverse, 312 Google Scanned Objects (GSO), 224 bootstrap prompts, 128 coding prompts | End-to-end throughput, local gates and global acceptance |
| Evaluation | 180 training assets per arm, 100 validation and 100 test assets | Single-split optimization variability and paired interventions |

A real input here is an authored or scanned asset from a library. The reference pictures in the rendering study are renders. “Accepted” means an automated policy passed the row. It conveys neither human approval nor redistribution permission.

## 2. Six layers of evidence

### Layer 1 — Acquisition, integrity and provenance

Each source enters a typed record with an ID, content digest, size, format, license and attribution. The system distinguishes source bytes from the effective geometry selected for rendering. This lets an experiment vary mesh versions without losing ancestry.

| Library | Format | CC BY 4.0 | CC0 1.0 | Total |
| :---: | :---: | :---: | :---: | :---: |
| Objaverse | GLB | 2,722 | 14 | 2,736 |
| GSO | OBJ with MTL and PNG | 312 | 0 | 312 |
| All objects | Mixed | 3,034 | 14 | 3,048 |
| Poly Haven lighting | 1,024 × 512 HDR | 0 | 24 | 24 |

The manifest contained 3,048 unique primary digests. Six structurally valid GLBs contained only points, leaving 3,042 triangle-bearing inputs. Keeping those six in the production denominator exposes the difference between file validity and geometric usability. Among 500 legacy records, 488 were reused unchanged and 12 oversized sources were repacked to satisfy a 64 MiB cap. Four required position and UV quantization. Source files and provenance were retained. Raw in this report means the input manifest version, which can already include this repacking.

Acquisition verified GLB framing, sidecar hashes and texture decoding. Primary files totaled 16,327,951,127 bytes. Including GSO sidecars brought object storage to 20,100,731,869 bytes. An independent four-shard smoke test added two deliberately corrupted files to 100 valid assets. Both corrupt files went to quarantine, all 100 valid assets succeeded, and a second pass reused all 102 completion records. Five repeated upserts left 100 distinct rows.

### Layer 2 — Surface repair and appearance transfer

The L0 audit covers self-intersections, flipped normals, degeneracy, islands, watertightness, non-manifold and open edges, slivers, UV availability, stretch and overlap, canonical bounds, front axis and texture presence. Edge tests weld identical geometric positions across UV seams. A BVH estimates the fraction of faces intersecting nonadjacent triangles. Boundary closure does not guarantee freedom from intersections. UV overlap uses sampled coverage, and principal-axis orientation cannot determine a semantic front without additional evidence.

L1A preserves usable texture assignments while cleaning defects and normalizing the object. On the 3,041 renderable production inputs, the watertight counts were 1,063 before repair, 1,095 after L1A and 1,385 on the final real branch. The initial routing yielded 1,157 fixes and 1,884 unresolved cases. After branch selection the counts were 1,386 L1 fixes, two local L2 rescues and 1,653 unresolved cases.

**L1B reconstructs topology independently.** The worker fills boundaries on a proxy, adapts voxel size, decimates toward 20,000 faces, removes collapsed shells and packs UV islands. A Cycles selected-to-active cage transfers base color, tangent-space normal, roughness and metallic data to four 1,024 × 1,024 maps. The exported GLB contains embedded textures. Reimport catches failures that would be invisible in the live Blender scene.

Four matched cameras compare the source and readback. The pilot used 384 × 384 views, eight samples, a common studio and gray background, RGB PSNR and local 11 × 11 SSIM. The gate requires watertight geometry, usable UVs and texture, overlap no greater than 0.001, PSNR of at least 20 dB and SSIM of at least 0.80. Uniform background can dominate the score for thin objects.

![Matched textured inputs, bare proxies, exported GLBs and a seven-pass example](assets/v1/l1b_watertight_bake.png)

The pilot manually selected 20 of 127 eligible models in a 500-item manifest. Reimport eliminated all 10,700 open edges and 275 edges with more than two incident faces. All 20 outputs were watertight but five retained estimated self-intersections. The visual gate accepted 17. Across all 20, mean PSNR was 33.593729 dB, mean SSIM was 0.94589199 and mean elapsed time was 9.491091 seconds per asset. A separate round trip of the same hammer through GLB, OBJ, FBX, PLY, STL, USD, glTF, USDA, USDC and USDZ retained 6,956 triangles in each conversion. That checks format handling on one object.

**Production sampling matters.** The sampler drew 352 dirty textured assets from 1,543 early audited rows with UVs, 400–100,000 faces and one to ten materials. It stratified by source, defect, size and category. The cohort had 349 Objaverse and only three GSO models. One comparison lacked a visible surface. Of 351 measurable pairs, 341 became watertight (97.15%). Counting the missing measurement as a failure gives 96.88%. Mean self-intersection fraction fell from 0.141430 to 0.000205.

| Population | Mean PSNR (dB) | P05 / median / P95 | Mean SSIM | P05 / median / P95 |
| :---: | :---: | :---: | :---: | :---: |
| 351 measurable pairs | 32.46 | 17.30 / 33.71 / 46.07 | 0.9456 | 0.7884 / 0.9818 / 0.9979 |
| 298 passing bakes | 34.95 | 21.86 / 35.64 / 46.22 | 0.9684 | 0.8693 / 0.9851 / 0.9940 |

Rejections included 42 low PSNR, 21 low SSIM, ten topology failures and one missing comparison. Reasons overlap. A failed bake retains the prior branch. Only 58 passing bakes survived the additional global checks. Neither the pilot nor this screened cohort supports a library-wide repair rate.

### Layer 3 — Calibrated rendering and training representations

A persistent Blender process imports the scene once for compatible audit, L1A and render operations. The parent binds each worker slot to a device and recycles failed processes. Real and raw branches choose one of 24 environment maps using a hash of the asset ID. A separate seven-channel path exports RGB, albedo, world normals, optical-axis depth, roughness, metallic and mask. The production RGB path delivered 18,246 real views at 384 × 384 and eight samples per pixel. The two accepted L2 candidates subsequently supplied 320 × 320 views.

The representation exporter uses a shared Z-up unit frame with a recorded file transform. Each object has 16,384 surface points with normals and color. When sharp edges are available, the sampler allocates 15% to them. Of 32,768 distance queries, half are near the surface at σ = 0.02, a quarter use σ = 0.08 and a quarter are uniform in the unit cube spanning −1 to 1. Occupancy uses sparse indices on a 64³ grid.

The pilot verified 336 nonempty images across 48 views of eight assets. Minimum alpha-to-mask IoU was 0.990978. The largest per-view p99 depth back-projection distance was 2.0300282 × 10⁻⁵ in the unit frame. Independent surface checks gave maximum absolute residual 0.0003847711778. Production verified 14,742 channel files and 1,404 texture maps for the 351 measurable bakes. A separate sign-validity check produced 334 signed and 17 unsigned distance fields. Using an unsigned field as an inside/outside target would introduce incorrect supervision.

### Layer 4 — Face labels, alignment and selection

**From image masks to surface regions.** The pilot prompted SAM2.1 Hiera Small at occupied cells of a 10 × 10 foreground grid, requiring predicted IoU ≥ 0.68 and stability > 0.78 with suppression at mask IoU 0.72. First-hit rays at pixel centers transfer visible masks to triangles. A silhouette check catches mismatched cameras or meshes before labels propagate. The conversion respects glTF Y-up and Blender Z-up conventions.

Face adjacency across welded seams defines a graph. Repeated mask agreement strengthens edges, while boundaries and creases raise traversal cost. Area-based seeds absorb fragments by shortest paths. Reprojected IDs and isolated crops accompany the RGB views passed to Qwen2.5-VL. Validation checks the part ID set and view index. Bounding boxes are measured in mesh coordinates.

![First-hit projections and predicted part labels across cameras](assets/v1/sam2_3d_part_seg.png)

On the selected 16-object pilot, 851 two-dimensional regions became 88 surface regions. All 16 hierarchies passed schema checks. Eight materials were unknown. A forklift region near the forks was labeled as a seat. Selection and prompting were refined on these cases, and one candidate was replaced after a silhouette failure.

Production used an independent screen of 288 textured multi-component assets with 500–85,000 faces and aspect ratio below 12. Eight failed projection. The remaining 280 yielded 4,796,832 face assignments, mean silhouette IoU 0.9902 and 4.68 parts per object. The visible-area-weighted best IoU against exclusive SAM2 regions or residual foreground averaged 0.6591, with P05 / median / P95 of 0.3769 / 0.6639 / 0.9108. It measures consistency against the generating masks. One hierarchy never returned all five IDs. The other 279 contained 1,305 named parts. Forty segmented assets passed every global training check.

**Alignment.** Uni3D-B receives 10,000 area-weighted XYZ/RGB samples. EVA02-E-14-plus supplies aligned image and caption vectors. Each representation has 1,024 components. Six unit view vectors are averaged and normalized again. The harmonic score combines the three pairwise cosines and falls to zero on nonpositive evidence. Independent signals include SigLIP, 768-dimensional DINOv2 features and PickScore prompt contrasts.

| Pilot comparison | Mean matched | Mean mismatched | Margin | ROC AUC | Top 1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3D → text | 0.314986 | 0.094776 | +0.220210 | 0.998958 | 15/16 |
| 3D → image | 0.437098 | 0.139880 | +0.297218 | 1.000000 | 16/16 |
| Image → text | 0.530763 | 0.329192 | +0.201571 | 0.998958 | 15/16 |
| Harmonic, swapped captions | 0.407051 | 0.176402 | +0.230649 | 0.998437 | 15/16 |

The pilot compares 16 correct and 240 off-diagonal pairs. These in-sample checks differ from the 100-item downstream gallery. A separate 10,000-row clustering test used 16 real embeddings, 9,884 Gaussian distractors and 100 injected near-copies. Its median 24.7810 ms tests the implementation on that construction.

**Global policy.** Production validated 13,548 finite, nonzero embedding vectors and 20,322 view scores. The quality score weights geometry and alignment at 30% each, texture/materials and render heuristics at 20% each. Minimums were 0.65 overall, 0.15 harmonic alignment, 0.20 mean PickScore and 6/10 for the PCG judge. A failed generator gate, unresolved repair, invalid render, orientation flag or clutter could independently reject a candidate. Real rejection reasons included unresolved repairs (1,664), orientation (1,278), overall quality (951) and low PickScore (518). They overlap, and a nominal repair can still fail the post-audit.

The global duplicate search combines separately normalized DINOv2 and Uni3D vectors with equal weight. Cosine edges at 0.96 define connected components. The highest-quality accepted member takes precedence. Among 3,387 candidates, 16 links within Objaverse and seven within GSO removed 23 rows. No cross-library link met this threshold.

### Layer 5 — Generation, editing and simulation

Coverage analysis counts accepted examples against category, difficulty and material cells. Production observed 1,782 non-unknown category strings, with accepted assets spanning 391 categories. The report flagged 31,702 underfilled combinations across three difficulty bands and six materials. Caption synonyms inflate apparent gaps. A missing string is weak evidence for a missing concept.

**Image-conditioned bootstrap.** SDXL-Turbo produced a reference in four denoising steps. U²-Netp masked the foreground. Hunyuan3D-2mini sampled a shape in 30 steps at octree resolution 192. Decimation targeted 35,000 faces. Front-aligned orthographic projection added a PBR appearance, followed by cleanup, re-audit and six-view comparison. The rear can repeat the visible front. The local gate requires a valid connected surface, usable UVs and texture, reference cosine ≥ 0.55 and prompt score ≥ 0.01.

| Production measurement on 224 pairs | Raw | Processed |
| :---: | :---: | :---: |
| Mean faces | 268,873.3 | 34,843.9 |
| Single-component meshes | 122 | 195 |
| Watertight meshes | 223 | 223 |
| Textured with UVs | 0 | 224 |
| Mean six-view reference cosine | 0.6954 | 0.7805 |
| Mean SigLIP prompt score | 0.1510 | 0.7144 |
| Local passes | 0 | 159 |

The pilot admitted seven of the first 12 and 21 of all 30. The production run improved reference cosine for 218 of 224 outputs but increased measured self-intersection fraction for 45. Global curation retained 62. Color agreement alone can reward a visually convincing yet invalid projection.

**Programming agent.** Qwen2.5-Coder-14B plans components and writes a Blender program using generic geometric operations. The host applies an AST allowlist, runs with restricted builtins and Linux Bubblewrap isolation, and owns export. The pilot enforced 90 seconds, 16 GiB address space and a 512 MiB file limit. An execution failure could trigger up to two repairs. A Qwen2.5-VL-7B judge sees the prompt and rendered views without code or prior scores. Ties retain the earlier candidate.

![Paired bootstrap examples and changes after a second coding round](assets/v1/gen3d_and_agent_pcg.png)

The six additional pilot prompts produced 12 scored rounds with a mean drop from 8.00 to 7.67. Production produced 122 winners from 128 prompts. Among 118 cases scored in both rounds, 17 improved, 92 tied and nine deteriorated. Mean scores changed from 7.6949 to 7.7881. Four winners had a single valid score. All 122 passed a separate bake check, but only 30 survived the global policy. The luggage-cart tie illustrates a judge's limited sensitivity to structural completeness.

**L2 surgery.** A patch must eliminate at least one defect type without adding another, preserve existing UV and texture coverage, produce a loadable surface, and improve both blind visual score and prompt fidelity. Two of eight hand-selected pilot cases passed locally. The production cohort included 65 assets routed to L2 by the agent's own audit and 15 with L1-fixable defects. Of 146 attempts, 143 passed syntax checks. Only 48 of 80 assets yielded a rendered pair, and their mean critic score fell from 8.5625 to 8.1250. Two passed locally, 78 rolled back. Both local rescues subsequently failed orientation checks. One also failed quality, alignment and PickScore. **The net contribution of L2 to the accepted set was zero.**

**Physical checks.** Three pilot scenes dropped three normalized objects each onto a passive slab using convex hulls and a 2 mm tolerance. All three settled by frame 60 and passed post-export checks for support, overlap and drift. For a tighter contact stress test, one of three passed at frame 60 and all three at frame 120. These are bounded geometric checks using convex envelopes.

### Layer 6 — Snapshots and experimental identity

A production record stores source path and digest separately from the effective mesh and its digest. Verification rehashed all 3,387 effective meshes. For 2,783, the effective path differed from the source. An immutable Parquet snapshot and aligned JSONL index share an atomic generation pointer. Publication checks source content and reads back the full records before exposing the accepted projection.

The evaluation joins each raw, repaired and baked representation to its source before comparing policies. The leakage check recomputes graph connectivity over retained rows, removed duplicates and new generations. The job preserves rejected records for evaluation, while the training selector enforces the policy specific to each arm.

## 3. Four-node production study

### Scheduling and quarantine

Four hosts each ran four NVIDIA RTX PRO 5000 72 GB Blackwell GPUs. The real geometry path used 32 persistent Blender 4.5.18 LTS processes, two per device. Model stages used one rank per GPU. Each host launched its own ranks against a shared POSIX volume. The rank map and input fingerprint define the work assignment. Greedy largest-cost-first assignment places each item on the least-loaded rank. Geometry can use file size as a proxy. Annotation limits the contribution of mesh complexity because language generation dominates latency.

A rank lock prevents concurrent ownership. A child process isolates native failures, reports progress via its parent and can be recycled after a timeout. The parent records a heartbeat and atomically saves each success or quarantine outcome. Resume rejects changed input fingerprints and reuses completed outcomes. Corrected retries run in a separate stage on failed IDs. Merge checks coverage and rejects multiple successful versions of the same ID. Global curation waits for merged input inventories.

The first pass produced 3,032 real successes. Nine slow inputs succeeded on retry, including one that took 507.03 seconds. Six point-only files and one degenerate surface account for the seven terminal failures. Six PCG prompts had no valid output. Eight silhouette failures and one failed hierarchy affected optional evidence and do not subtract another nine objects from the scored inventory.

| Source | Inputs or prompts | Scored | Unique | Accepted |
| :---: | :---: | :---: | :---: | :---: |
| Objaverse | 2,736 | 2,729 | 2,713 | 409 |
| Google Scanned Objects | 312 | 312 | 305 | 45 |
| Image-conditioned bootstrap | 224 | 224 | 224 | 62 |
| Agent PCG | 128 | 122 | 122 | 30 |
| **Total** | **3,400** | **3,387** | **3,364** | **546** |

The 546 positives comprise 454 real and 92 generated examples. The generated acceptance rate among completed candidates was 92/346 (26.59%). The other 2,818 unique rows remain available for diagnostics and controlled ablations.

### Throughput and resource use

![Production counts by source and actual overlapping stage intervals](assets/v1/prod_16gpu_funnel.png)

The clock starts at the first geometry launch and stops at verified publication. The 2,210.018-second span corresponds to **5,479.8 unique rows per hour**, including rejected rows. Environment setup, later validation, downstream training and report preparation are outside this interval. Stage durations include startup, retries where indicated and rank waits. Their overlap prevents an additive interpretation.

| Stage | Work or outputs | Wall seconds | Outputs/hour |
| :---: | :---: | :---: | :---: |
| Real geometry including retries and concurrent baking | 3,041 | 1,353.477 | 8,088.5 |
| L1B attempts | 352 | 442.561 | 2,863.3 |
| Raw renders | 3,041 | 629.498 | 17,391.0 |
| Real multimodal curation | 3,041 | 642.164 | 17,048.0 |
| Successful SAM2 projections | 280 | 32.900 | 30,637.9 |
| Complete part workflows, including retries | 279 | 915.884 | 1,096.6 |
| L2 decisions | 80 | 640.399 | 449.7 |
| Bootstrap and purification | 224 | 295.477 | 2,729.1 |
| PCG winners | 122 | 958.546 | 458.2 |
| PCG rebakes | 122 | 133.535 | 3,289.0 |
| Synthetic curation | 346 | 166.684 | 7,472.8 |
| Matched rendering benchmark | 128 | 90.870 | 5,071.0 |

The maximum sampled device-wide allocation was 72,330 MiB. Polling at 500 ms can miss shorter peaks. Concurrent work contributes to sampled memory. The gap between SAM2 projection and complete labeling illustrates why one operator's throughput cannot predict throughput of a dependent workflow.

## 4. Sim2Real distribution experiment

Tier 0 uses uniform unlit emission. Tier 1 restores materials under HDRI lighting. Tier 2 adds contact shadows, lens distortion, exposure and color processing, vignetting, peripheral blur and noise. Each synthetic object retains its geometry and camera across tiers. The pilot used 30 processed meshes before eligibility filtering and 100 separate Objaverse references. Production paired 64 processed bootstrap meshes with 64 PCG winners before rebaking, then compared each tier against 240 Objaverse and 120 GSO renders. All 24 lighting environments appeared in production. After 58 seed-range errors in an initial run, all triplets were rerendered with bounded seeds. Only the corrected run contributes scores.

The **CMMD** variant uses unit SigLIP embeddings, a Gaussian kernel with bandwidth 10 and a scale factor of 1,000. For feature sets of sizes m and n the within-set means exclude diagonal pairs.

$$
\mathrm{CMMD}=1000\left[
\frac{\sum_{i\ne j} k(x_i,x_j)}{m(m-1)}
+\frac{\sum_{i\ne j} k(y_i,y_j)}{n(n-1)}
-\frac{2\sum_{i,j} k(x_i,y_j)}{mn}
\right].
$$

**DINOv2-FID** uses unnormalized 768-dimensional pooled embeddings. Let X and Y be feature matrices centered and divided by the square root of their respective sample counts minus one, with original means μ and ν. Summing singular values of their cross-product computes the covariance cross term even when the sample covariance is singular.

$$
D=\lVert\mu-\nu\rVert_2^2+\lVert X\rVert_F^2+\lVert Y\rVert_F^2-2\sum_i \sigma_i(XY^{\mathsf{T}}).
$$

| Tier | Pilot CMMD ↓ | Pilot FID ↓ | Production CMMD ↓ | Production FID ↓ |
| :---: | :---: | :---: | :---: | :---: |
| 0 · Unlit | 2.006042 | 2741.804776 | 1.64498205 | 2142.663035 |
| 1 · PBR and HDRI | 0.632910 | **2689.600410** | **0.35416674** | 1786.702646 |
| 2 · Shadows and camera processing | **0.552661** | 2699.209974 | 0.46449403 | **1772.826712** |

![Matched pilot views and separate CMMD and DINOv2-FID responses by study](assets/v1/sim2real_tiers_chart.png)

**The strongest shared result is the move from flat shading to PBR and HDRI within the primary cohorts.** In the pilot, all 30 leave-one-asset-out checks showed higher FID and lower CMMD at Tier 2 than Tier 1. A different matched camera gave FID 2834.8241 → 2939.2016 → 2949.1340. The apparent FID improvement over flat shading reversed. Development involved inspecting pilot scores.

In production, Tier 1 reduced CMMD by 78.47% and FID by 16.61% relative to Tier 0. Tier 2 lowered FID another 0.78% while increasing CMMD by 31.15%. Both generator groups followed that direction. An independent kernel and covariance replay differed by at most 0 for CMMD and 1.418 × 10⁻⁷ for FID. Across the 744 distinct production frames, the smallest reference foreground covered only 12 pixels above threshold. Sample composition, foreground size and camera choice can all affect these empirical distances. The two studies use different references and provide no direct test of transfer to photographs.

## 5. Downstream methods

### Split and supervision

The split builder used seed 42 and a minimum clean-real quality of 0.75. Of 310 eligible records, 100 entered validation and 100 entered test. Thirteen relatives were excluded, leaving 3,151 training candidates including 2,805 real examples. Validation contained 87 Objaverse and 13 GSO assets. Test contained 88 and 12 respectively. Each included three real bakes.

Identity checks combined original and effective digests, declared lineage, render references, DINOv2 similarity and the equal-weight DINOv2/Uni3D graph at 0.96. The final audit joined all 3,387 original scored records and 446 new candidates, with raw and baked versions attached by source ID. It found 200 independent holdout components, 180 distinct components in every training arm and zero train–holdout intersections. This graph checks known relationships and threshold matches. Semantic lookalikes and pretraining exposure remain possible.

**Slices.** A long-tail query has a normalized category string found at most once among real training candidates before arm selection. There were 65 such test assets. A hard-profile query matches one of three profiles mined exclusively on validation. There were 39, with 30 also in the long tail. The two slices overlap. Retrieval uses the full 100-item gallery in every slice.

The original RGB path lacked some dense targets. The experiment rerendered 1,048 distinct mesh versions using a shared three-point studio, Cycles OptiX, four calibrated 384 × 384 views and eight samples per pixel. Four versions had empty normal passes. Two training, one validation and one test object received opaque-material target passes under unchanged camera matrices while retaining the original RGB. The 4,192 RGB frames had distinct digests, with no byte-identical cross-split frames.

### Probes and units

- **Depth and normals.** A frozen DINOv2-base encoder at 224 × 224 supplies layers 3, 6 and 12 to a fresh width-64 feature pyramid decoder. It predicts positive depth and signed unit camera-space normals on a 112 × 112 grid. The loss adds smooth L1 on log depth to mean cosine loss on valid normals. The calibrated orbit is 3.4 object radii. Evaluation uses no prediction-dependent scale correction. The units describe normalized scenes, and a fixed orbit makes δ comparatively easy.
- **Retrieval.** Frozen SigLIP-SO400M patch14-384 supplies a unit vector per view. The pooled object descriptor is the renormalized mean of four view vectors. Detailed captions are case-folded and truncated to 64 tokenizer positions. Each side uses LayerNorm and a separate two-layer, 128-dimensional projection. Training uses symmetric multi-positive contrastive loss at temperature 0.07. Identical normalized captions share relevance. All 100 test captions were distinct. Stable one-based ranking gives R@1 and R@5 in each direction. “3D” here denotes the pooled renders of an object.
- **Budget.** Each head trains on 180 distinct assets and 720 views for 360 AdamW updates, batch 16, fixed learning rate 0.001 and weight decay 0.0001. Permutations carry partial batches across epochs. Every training view appears eight times in the dense task and every asset appears 32 times in retrieval. The optimization seeds 17, 42 and 73 change initialization and order only.

Depth uses 1,230,225 valid test pixels. The following statistics pool pixels rather than averaging asset means. The normal metric pools angular errors over 1,224,632 valid normal pixels.

$$
\mathrm{AbsRel}=\frac{1}{N}\sum_p\frac{|\hat d_p-d_p|}{d_p},
\qquad
\delta_{1.25}=\frac{1}{N}\sum_p \mathbf{1}\!\left[\max\left(\frac{\hat d_p}{d_p},\frac{d_p}{\hat d_p}\right)<1.25\right].
$$

### Training membership

| Arm | Objaverse | GSO | Real bakes included | Bootstrap | PCG |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | 174 | 6 | 0 | 0 | 0 |
| Drop only | 155 | 25 | 0 | 0 | 0 |
| L1A | 165 | 15 | 0 | 0 | 0 |
| L1B | 178 | 2 | 180 | 0 | 0 |
| Full / 30% | 119 | 7 | 30 | 40 | 14 |
| 0% / first round | 170 | 10 | 41 | 0 | 0 |
| 15% | 144 | 9 | 36 | 19 | 8 |
| 50% | 86 | 4 | 24 | 62 | 28 |
| Random replacement | 134 | 6 | 33 | 36 | 4 |
| Targeted replacement | 134 | 6 | 33 | 36 | 4 |

Raw requires visible views and no quality-score threshold. Eight raw candidates with blank views were removed before arm selection. Three selected raw files had prior source salvage flags. Strict canonical bounds left a single drop-only pass. Rechecking 407 candidates with loader normalization produced 405 additional passes, for 406 pre-split drop-only examples. The comparison uses that declared normalization policy.

L1A selects accepted real examples without successful L1B or L2 promotion. The L1B arm uses the separately screened bake-gated manifest. Only 58 promoted bakes cleared all global gates before splitting, so a globally accepted all-bake arm of 180 was infeasible. Original and baked variants share captions by source ID. A caption can describe the selected version better than the raw input. The experiment therefore compares policies and their eligible populations. It cannot identify the causal effect of rebaking identical objects.

The mixture sweep takes a category-balanced real order including eligible promoted bakes. A nested prefix of generated examples replaces a suffix of real examples. Generated counts are exactly 0, 27, 54 and 90. The predeclared full recipe is the 30% arm. Round one reuses the 0% checkpoints. No ratio was chosen on the test data.

## 6. Results under matched budgets

All entries below are means ± sample standard deviations over the three optimization seeds. δ and recall are percentages. T denotes text. Arrows give the preferred direction. Bold entries are the best observed means within a table. No significance test or cross-split confidence interval is implied.

![Fixed-budget depth, normal and retrieval measures with three-seed uncertainty](assets/v1/downstream_ablation_mixture_flywheel.png)

### Five-way ablation on 100 test assets

| Arm | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ |
| :---: | :---: | :---: | :---: |
| Raw | 0.07701 ± 0.00770 | 97.97 ± 0.37 | 20.55 ± 0.25 |
| Drop only | 0.06922 ± 0.00267 | 98.46 ± 0.15 | 19.42 ± 0.39 |
| L1A | 0.07281 ± 0.00792 | **98.71 ± 0.29** | 19.46 ± 0.11 |
| L1B | 0.07533 ± 0.00227 | 97.56 ± 0.79 | 21.32 ± 0.80 |
| Full | **0.06545 ± 0.00518** | 98.68 ± 0.12 | **19.30 ± 0.09** |

| Arm | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ | T→3D R@5 (%) ↑ | 3D→T R@5 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| Raw | 35.00 ± 3.61 | 35.67 ± 4.62 | 64.33 ± 5.03 | 64.67 ± 4.51 |
| Drop only | 37.00 ± 5.57 | **40.33 ± 0.58** | 69.33 ± 2.08 | 66.67 ± 1.15 |
| L1A | **45.33 ± 7.23** | **40.33 ± 2.52** | **77.00 ± 3.46** | **79.00 ± 3.46** |
| L1B | 26.33 ± 1.53 | 26.67 ± 7.02 | 56.67 ± 5.03 | 59.00 ± 3.46 |
| Full | 34.00 ± 9.85 | 37.00 ± 10.44 | 70.33 ± 5.51 | 69.00 ± 11.27 |

The full recipe lowered mean AbsRel by 15.0% relative to raw and lowered normal error by 1.25°. L1A led text-to-3D R@1 and tied drop-only on reverse R@1. The full recipe scored one percentage point below raw in text-to-3D R@1 with large seed variation. The independent L1B group had the highest mean normal error and the lowest retrieval means. A strong readback score measures local appearance retention and does not predict the utility of that group's training distribution.

### Equal-budget generated share on 100 test assets

| Generated | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ |
| :---: | :---: | :---: | :---: |
| 0% | **0.06349 ± 0.00133** | **98.83 ± 0.08** | 19.48 ± 0.09 |
| 15% | 0.06688 ± 0.00505 | 98.63 ± 0.12 | 19.65 ± 0.44 |
| 30% | 0.06545 ± 0.00518 | 98.68 ± 0.12 | 19.30 ± 0.09 |
| 50% | 0.06392 ± 0.00084 | 98.32 ± 0.30 | **19.15 ± 0.05** |

| Generated | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ | T→3D R@5 (%) ↑ | 3D→T R@5 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| 0% | 42.33 ± 3.79 | 38.67 ± 5.51 | 71.67 ± 1.53 | 68.67 ± 1.53 |
| 15% | **45.33 ± 4.04** | **43.33 ± 7.77** | **76.67 ± 6.11** | **75.33 ± 5.03** |
| 30% | 34.00 ± 9.85 | 37.00 ± 10.44 | 70.33 ± 5.51 | 69.00 ± 11.27 |
| 50% | 36.00 ± 10.00 | 31.00 ± 7.81 | 66.67 ± 9.29 | 62.67 ± 10.97 |

Replacing 27 real assets with generated assets raised mean R@1 by 3.00 percentage points for text-to-3D and 4.67 for 3D-to-text. Mean AbsRel rose from 0.06349 to 0.06688. The real-only arm had the best overall depth results. The 50% arm had the lowest overall normal error, but its reverse R@1 averaged only 31.00%.

### Long-tail mixture results on 65 queries

| Generated | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ |
| :---: | :---: | :---: | :---: |
| 0% | 0.06480 ± 0.00245 | **98.88 ± 0.17** | 19.98 ± 0.15 |
| 15% | 0.06831 ± 0.00396 | 98.52 ± 0.15 | 20.03 ± 0.41 |
| 30% | 0.06589 ± 0.00504 | 98.75 ± 0.13 | 19.68 ± 0.07 |
| 50% | **0.06456 ± 0.00080** | 98.62 ± 0.27 | **19.46 ± 0.04** |

| Generated | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ | T→3D R@5 (%) ↑ | 3D→T R@5 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| 0% | 39.49 ± 3.55 | 31.79 ± 7.59 | 73.33 ± 2.35 | 67.69 ± 1.54 |
| 15% | **42.56 ± 6.22** | **34.87 ± 9.89** | **75.38 ± 5.55** | **70.77 ± 5.55** |
| 30% | 29.23 ± 8.14 | 33.33 ± 9.01 | 68.21 ± 4.44 | 67.69 ± 12.02 |
| 50% | 34.87 ± 11.75 | 27.18 ± 7.11 | 66.67 ± 7.59 | 60.00 ± 10.77 |

The 15% arm also led both retrieval directions at both cutoffs on the long tail. At 50%, normal error declined from 19.98° to 19.46° relative to real-only, and mean long-tail AbsRel was 0.00024 lower. Results depend on which metric and slice drive the application. Free-form category labels can split synonyms across apparent tail categories.

## 7. Validation-driven hard-example mining

### Diagnostic policy and intervention

Each validation asset had a distinct caption category. To obtain repeated observations, the miner defined profiles from bounding-box aspect ratio ≥ 2.5, post-audit face count ≥ 10,000 and a case-insensitive “metal” substring in material tags. A thin local feature can occur on a compact object, and an absent tag does not prove a nonmetallic surface.

For each validation asset the miner took mean AbsRel a, mean depth accuracy δ and median text-to-3D rank r over the three real-only probes. It assigned the following error score.

$$
e=\frac{1}{3}\left(\frac{a}{1+a} + 1-\delta + 1-\frac{1}{r}\right).
$$

The miner ranked mean profile errors for groups with at least five validation examples, selected the highest three and allocated 40 slots by largest remainder. No validation image, mesh or caption became a generator input. The plan was fixed before new generation.

| Profile | Validation support | Error | Quota | Eligible | Targeted | Random |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Elongated/flat, detailed, metal | 5 | 0.224615 | 15 | 26 | 15 | 3 |
| Elongated/flat, simple, other | 18 | 0.222629 | 15 | 24 | 15 | 0 |
| Compact, detailed, other | 24 | 0.153866 | 10 | 40 | 10 | 25 |

The initial run yielded 76 exact matches, only 12 in the first profile. An additional 64 bootstrap requests addressed the observed shortage without changing the plan. Of 416 bootstrap requests, 251 passed the local gate. Of 32 PCG prompts, 30 produced winners and passed baking. The 446 completed candidates went through the original global policy. Of 116 accepted, 26 missed their requested profile, leaving 86 bootstrap and four PCG matches.

The provisional generator allocation was 19 bootstrap and 21 PCG examples. Only four matching PCG assets survived. The final intervention filled all profile quotas using 36 bootstrap and four PCG assets. The control matched this generator assignment slot by slot using the earlier accepted training pool. A fixed selection seed of 2026 preserved 140 real examples at identical indices in both arms. Both arms trained new heads from scratch at the original budget. The test gallery remained sealed until both interventions were fixed.

### Overall results on 100 queries

| Arm | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ |
| :---: | :---: | :---: | :---: |
| R1 real | **0.06349 ± 0.00133** | **98.83 ± 0.08** | 19.48 ± 0.09 |
| R2 random | 0.06826 ± 0.00461 | 98.64 ± 0.16 | **19.36 ± 0.33** |
| R2 targeted | 0.07073 ± 0.00630 | 98.32 ± 0.27 | 19.40 ± 0.09 |

| Arm | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ | T→3D R@5 (%) ↑ | 3D→T R@5 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| R1 real | **42.33 ± 3.79** | **38.67 ± 5.51** | **71.67 ± 1.53** | 68.67 ± 1.53 |
| R2 random | 40.00 ± 6.24 | 38.00 ± 8.72 | 71.33 ± 3.79 | 68.67 ± 6.66 |
| R2 targeted | 36.33 ± 7.02 | 35.67 ± 3.79 | 69.33 ± 4.51 | **69.67 ± 4.04** |

### Hard-profile results on 39 queries

| Arm | AbsRel ↓ | δ < 1.25 (%) ↑ | Normal (°) ↓ |
| :---: | :---: | :---: | :---: |
| R1 real | **0.06453 ± 0.00266** | **98.72 ± 0.25** | 20.48 ± 0.08 |
| R2 random | 0.06756 ± 0.00270 | 98.69 ± 0.07 | **20.41 ± 0.34** |
| R2 targeted | 0.07107 ± 0.00513 | 98.35 ± 0.41 | 20.64 ± 0.05 |

| Arm | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ | T→3D R@5 (%) ↑ | 3D→T R@5 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: |
| R1 real | **49.57 ± 7.83** | **39.32 ± 7.83** | **73.50 ± 6.45** | **72.65 ± 5.34** |
| R2 random | 39.32 ± 5.34 | 30.77 ± 6.78 | 70.09 ± 1.48 | **72.65 ± 3.92** |
| R2 targeted | 31.62 ± 10.36 | 33.33 ± 6.78 | 64.10 ± 10.26 | 65.81 ± 12.65 |

**Targeted replacement worsened every headline mean relative to round one on this slice.** Relative to random replacement it helped only reverse R@1. Subtracting within each seed before summarizing gives the following hard-profile differences. Positive changes in AbsRel and normal error indicate worse performance. Accuracy and recall differences are in percentage points.

| Targeted minus | AbsRel ↓ | δ ↑ | Normal (°) ↓ | T→3D R@1 ↑ | 3D→T R@1 ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Random | +0.00351 ± 0.00700 | −0.34 ± 0.41 | +0.23 ± 0.36 | −7.69 ± 7.69 | +2.56 ± 13.57 |
| Round one | +0.00654 ± 0.00479 | −0.37 ± 0.25 | +0.16 ± 0.08 | −17.95 ± 11.75 | −5.98 ± 10.36 |

Targeted minus random R@5 was −5.98 ± 10.36 points in text-to-3D and −6.84 ± 16.28 points in the reverse direction. The paired values use full-precision seed records. Subtracting rounded means can change the last displayed digit.

### Failure analysis

Three factors limit causal interpretation. First, five validation assets determined the leading group. Aspect ratio, face count and text tags summarize objects coarsely and may miss the visual feature that caused an error. Second, the random control already included 28 examples in the mined union, 25 in the compact group. Targeting shifted the balance toward slender objects. Third, generated pools differed in prompt vintage, face budgets and object mix. Matching the generator type does not equalize those properties.

The intervention measured **replacement at a fixed budget**. It cannot estimate what would happen if training grew by 40 examples or a second round continued optimizing an existing model. A follow-up would need independent splits, matched prompt and face-budget pools, and a separate expansion arm to isolate these explanations.

## 8. Replay and limits of the evidence

The first 24 checkpoint pairs cover eight distinct initial arms across three seeds. Six more pairs cover the two interventions. The 30 saved pairs were rescored with a different geometry evaluation batch size. Maximum differences were 2.78 × 10⁻¹⁷ for depth, 7.11 × 10⁻¹⁵ degrees for normals and 1.11 × 10⁻¹⁶ for recall. Independent NumPy reductions checked 1,050 per-seed and aggregate entries, with maximum deviation 1.07 × 10⁻¹⁴.

The [public benchmark extracts](benchmarks/v1/README.md) allow per-seed reduction, paired comparisons, count reconciliation and figure regeneration. The raw training corpus, per-asset result files, model weights and checkpoints are outside the release. Timing is a single observed run on a particular machine configuration. Full reruns require the relevant asset and model permissions, compatible runtimes and an independent experiment setup.

The probes use encoders related to the curation signals. Quality scores may favor examples recognizable in those feature spaces. The evaluation does not control for pretraining exposure, human semantic judgments, absolute physical depth, cross-split variability or transfer to photographs. For the measured setting, the practical conclusion is to evaluate the intended downstream task before selecting a repair policy or synthetic fraction.
