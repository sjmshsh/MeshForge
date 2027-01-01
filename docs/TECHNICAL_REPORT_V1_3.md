# MeshForge v1.3.0 · Which changes improve the training set?

Keep the original mesh, convert before auditing and measure each proposed replacement against the same gate. Six-view materials rescued three previously rejected objects but lost two earlier passes. Only 7 of 40 QuadriFlow and 18 of 40 native low-poly candidates qualified. Streaming held manifest memory near 125 MiB through 100,000 resampled records. For TRELLIS.2-4B, **keep pure G**. The retrieval recipe missed both generator adoption thresholds.

The [four aggregate extracts](benchmarks/v1_3/) retain the measured precision. Tables round for display. Paired effects use unrounded observations, so subtracting printed means can give a different last digit. Here pp means percentage points.

## 1. Convert first, then check replacement geometry

The same Blender torus entered through OBJ with MTL, FBX, PLY, STL, USD and GLB. Five files converted, one passed through, and all **6/6** loaded with 1,024 triangles each. The second run hit five cached conversions. Dispatch took 1.936 s cold and 0.002 s warm, excluding audit. The GLB bounds warning and the PLY and STL material findings survived. STL still lacked UVs. The other supported suffixes have unit coverage.

`meshforge audit` keeps the source identity and records conversion errors separately. Its JSON summary lists failures and its exit status is nonzero if any import failed. Successful rows go to the report. Cache identity includes the source content, axis setting and discovered sidecars. Supply additional dependencies through the Python API for external USD layers or unusual texture paths. Use `--extended` for Jacobian and atlas statistics in `extra.audit_v1`. The original texel density and raster overlap fields still feed the severity score.

### Rebuild only what passes

The [retopology comparison](benchmarks/v1_3/retopo_uv_v13.json) used 20 Google Scanned Objects (GSO) scans and 20 filtered Objaverse assets. The target was 2,000 polygons. Native low-poly enforced a triangle ceiling. QuadriFlow targeted quads in a packed Blender library. GLB triangulates them. Four matched 256² views measured appearance after round trip. All attempts contribute to these means.

| Profile | Accepted GSO | Accepted Objaverse | Accepted with zero detected intersections | Slivers | Sharp length retained | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | — | — | — | 13.53% | 100% | — |
| Old L1B, original gate | 19/20 | 14/20 | 24/33 | 7.70% | 53.9% | 29.89 dB |
| QuadriFlow | 5/20 | 2/20 | 7/7 | 0.80% | 41.0% | 28.33 dB |
| Native low-poly | 15/20 | 3/20 | 18/18 | 6.72% | 70.2% | 31.75 dB |

The 25 accepted candidates may overlap by input ID. One accepted native asset retained a source boundary. A welded-position BVH excludes triangle pairs sharing vertices. Zero means no intersections detected by that test. Seven old passes exceeded the new 0.1% intersection ceiling. The new gate also rejects increases in intersections, closure loss, degenerate faces, atlas failures and maximum bidirectional vertex-to-surface error above 5% of the source diagonal. It requires PSNR ≥20 dB and SSIM ≥0.8. QuadriFlow additionally requires closure and ≥80% quads.

The UV Jacobian condition number is the ratio of the two singular values. Collapsed UVs can make P95 unbounded, encoded as null. Six unbounded source P95 values became finite in both profiles. On the other 34 pairs the median relative P95 **rose** 11.6% for QuadriFlow and 15.8% for native. Both removed out-of-bounds corners. Atlas coverage uses 512 scanlines per material and can miss thin islands. The profiles were tuned on this sample, so these acceptance counts describe development data.

![Material and geometry gates, with separate cohorts for relighting and remeshing](assets/v1_3/surface_gates.png)

## 2. Treat generated PBR as a candidate

[Material measurements](benchmarks/v1_3/pbr_complete_v13.json) cover 24 untextured Objaverse meshes. A frontal clay render and category produced a shared SDXL-Turbo style image. Hunyuan3D-2.1 Paint predicted albedo, roughness and metallic from six 512² orthographic views with first-hit normals and positions. Baking used 768² charts, visible triangle IDs and orientation-aware filling. The six-view pass averaged 14.38 s warm including style preparation across 36 completions.

| Global replay | Original | Single projection | Six views |
| --- | ---: | ---: | ---: |
| Lighter defects | 4/12 | 2/12 | 5/12 |
| Mixed L2 defects | 0/12 | 0/12 | 0/12 |
| All passing | 4/24 | 2/24 | 5/24 |
| Directly observed atlas | 0% | 19.3% | 69.3% |
| Rear texels shared with front | — | 98.8% | 0.0% |
| PickScore | 0.1968 | 0.2075 | 0.2309 |
| DINOv2 consistency | 0.8070 | 0.7736 | 0.7700 |

Each arm replaced the same 24 IDs in a 3,387-row inventory, regenerated captions and scores, then reran fused deduplication at 0.96. The union of passing originals and completions covers seven IDs before a new combined deduplication pass. Repair geometry first on mixed failures. Zero measured front/rear UV collisions still permits repeated semantic features.

On **12 different masked objects**, geometry and a category were available while original texture pixels were withheld. Under two new lights the foreground RGB MAE fell from **0.2082 to 0.1945**. The paired change was −0.0138 [−0.0323, +0.0020]. Unseen-light LPIPS fell from 0.0923 to 0.0848, a change of −0.0075 [−0.0146, −0.0013]. The intervals resample 12 objects 10,000 times. The change-between-lights MAE moved only from 0.1620 to 0.1606. Keep generated-material provenance and review low-coverage fills.

## 3. Bound manifest memory and verify approximate matches

The [streaming study](benchmarks/v1_3/streaming_10k_v13.json) recovered **3,048 original IDs** after a forced exit between partition sync and SQLite commit. On restart 1,280 committed IDs were visible. The writer reprocessed 256 uncommitted rows, committed 1,768 additional originals and quarantined five intentionally truncated copies. A further replay skipped all 3,053 IDs. Use an immutable input and processor revision per lake. Processing must tolerate repeated calls before commit.

The expansion pilot stopped after seven valid responses in eight attempts. **100K is a scaling test on repeated metadata and perturbed features.** Each stream used 256-row groups and a disk-backed index. The full-table and streaming schemas differ. At fixed chunk and record size, writer RAM stayed bounded while index storage grew. The separate ANN search keeps linear memory for vectors and its index.

![Manifest RAM and paired search time over four sizes, with edge recall and matching component labels](assets/v1_3/streaming_ann.png)

Paired search began with 3,041 production embedding pairs (768 DINOv2 and 1,024 Uni3D dimensions). Deterministic permutations added 5% relative RMS noise. The two-thread CPU run used equal modality weights, 24 sorted random-hyperplane tables, at most 64 earlier neighbours per bucket and exact cosine verification at 0.96. At 100K, **3.33040 s vs 43.23680 s** gave **12.98×** speedup. Of 1,617,312 strict edges, 1,617,245 were recovered (**99.99586%**). Other paths preserved all component labels. DINOv2 alone recovered 99.91649% of strict edges.

Streaming peaked at **125.32 MiB** vs 937.47 MiB full-table. Paired ANN peaked at **1,511.07 MiB**. Sampled host load reached 1.743 on 256 logical CPUs, RAM 3.855% and GPU temperature 33°C with GPU compute disabled. `NodeHealthGuard` polls cooperatively and can throttle or trip. Keep independent limits around long native calls.

## 4. Test generator transfer at a fixed draw budget

The [v1.2 retrieval probes](TECHNICAL_REPORT_V1_2.md) gained 5.00 pp overall at 360 steps and 6.40 pp on hard queries at 440 steps with different mixtures. The [TRELLIS.2 study](benchmarks/v1_3/trellis2_synth_recipe_v13.json) tests a specific 10% draw weight on generated geometry. Base is frozen. R uses random original meshes, S uses curated originals and G uses the final geometry of those same 180 IDs.

The mix retained all 180 real IDs and added 40 of 62 eligible purified Hunyuan3D-2mini meshes. Each stage used 14,400 real and 1,600 synthetic draws. The synthetic share of shape tokens was 14.882%. Ranks 8 and 16 covered sparse structure and shape flow. Each of three seeds trained both stages for 1,000 updates at batch size 16. All six stages passed reload checks. Real and synthetic reference renders differed in resolution, so the intervention includes that change.

![Five native F-scores and paired mix-minus-G scan intervals by seed](assets/v1_3/trellis2_synth.png)

The 128 held-out GSO scans each used two inference noises. Native F@2% uses 50,000 area-weighted points per surface at 2% of the normalized reference diagonal, fixed pose and zero for failed exports. Paired differences average noises then seeds before 1,000 scan bootstrap draws. These scans had already been scored in v1.2.

| Comparison | Native F@2% change, pp | 95% paired interval |
| --- | ---: | ---: |
| Mix − G, primary | **−0.152** | **[−0.978, +0.565]** |
| Mix − G, tiled sensitivity | −0.241 | [−1.082, +0.478] |
| Mix − R | +0.935 | [−0.485, +2.449] |
| Mix − Base | +3.501 | [+0.714, +6.405] |

Pure G reached **44.117%** and the mix **43.966%**. Neither the +0.5 nor +1.0 pp bar was met. Both also require a strictly positive lower bound and at most +1 pp more failures. There were **0/768** mixed failures and 1/768 for G. On 127 complete pairs the share with floaters increased 4.331 pp [1.047, 7.746], an exploratory warning. The run used 9.77251 GPU·h with peak sampled VRAM 37,169 MiB (36.298 GiB) and temperature 74°C.

## Reproduce the public figures and use the CLI

With the development dependencies installed, the [figure script](../scripts/generate_v13_figures.py) reads only the four public JSON files.

```sh
python scripts/generate_v13_figures.py
meshforge audit --help
meshforge pbr-complete --help
meshforge retopo --help
meshforge stream-dedup --help
meshforge eval-gen3d-synth replay --help
```

| Command | Inputs and output |
| --- | --- |
| `audit SOURCE -o OUT --extended` | Mesh, mixed directory or JSONL. Blender writes a cached canonical GLB when conversion is needed. Inspect the JSON summary and report. |
| `pbr-complete MESH -o OUT.glb --reference IMAGE --weights PAINT --dino DINO` | Supply a style image and local Paint and DINOv2-giant checkpoints. Requires the upstream hunyuanpaintpbr package, CUDA, torch, diffusers, transformers and einops. Install xatlas for larger meshes. |
| `retopo MESH -o OUT --profile native_lowpoly` | Blender defaults to CPU. Use the returned `mesh_path` on rollback. Select `quad_flow` for a native quad library. |
| `stream-dedup DINO.npy --shapes UNI.npy -o LABELS.npy` | Row-aligned matrices. The output gives each component's minimum row index. The default is NumPy LSH. Use `--guard` to poll host health. |
| `eval-gen3d-synth replay --run RUN --baseline BASELINE` | Statistical replay requires the authorized original and supplemental item streams. Aggregates support figure regeneration only. |

No meshes, model weights, private predictions or per-asset exports ship with these measurements.
