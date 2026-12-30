# Running MeshForge v1 on a shared volume

The production launcher assigns one process per device slot on each host. The scheduler starts one launcher per host with its zero-based index in `nodes`. All hosts must see the same input and output paths. Use a new output root for each experiment and keep machine names and local model paths in an untracked YAML file.

## Install and check

Use Python 3.10 or newer for MeshForge. Check Python compatibility separately for Blender and optional model runtimes. Install the data extra in every stage environment for the sharded runner. The Blender operators launch an external process. Set `BLENDER_EXECUTABLE` or pass the executable in the stage settings.

```sh
python -m pip install -e '.[data,repair]'
meshforge --help
meshforge ingest chair.obj -o converted > ingest.json
mesh=$(python -c 'import json; print(json.load(open("ingest.json"))["output_glb"])')
meshforge watertight-bake "$mesh" -o baked --backend OPTIX
```

Use the path printed in the ingest result for the bake input. Blender creates a unique output directory for each conversion.

The base package and CLI help load without PyTorch, SAM2 or Diffusers. For model stages install the annotation extra and use a Transformers version with the Qwen2.5-VL and SAM2 classes. Bootstrap generation also needs the Hunyuan3D-2 `hy3dgen` package, Diffusers, ONNX Runtime and a local U2Netp model. PCG and surgery require Linux, Bubblewrap and the actual Blender executable for isolated code execution. Use separate environments as needed. Keep stage input schemas and the MeshForge revision aligned.

## Sample job

Save the following as `job.yaml` on shared storage. Set the working directory identically on all hosts if using relative paths. A real asset row needs `asset_id` and `mesh_path`. Each lighting row needs `hdri_path`. Use absolute asset and environment paths in production.

```yaml
root: outputs/run1
nodes: [worker-a, worker-b]
gpu_ids: [0, 1]
real:
  manifest: inputs/meshes.jsonl
  workers_per_gpu: 2
  timeout: 300
  options:
    hdri_manifest: inputs/lights.jsonl
    num_views: 6
    resolution: [384, 384]
    samples: 8
    timeout_sec: 240
    export_mask: true
bake:
  manifest: inputs/bake.jsonl
  options:
    num_views: 6
    resolution: [384, 384]
    bake_resolution: 1024
    target_faces: 20000
    render_blind: true
annotate:
  manifest: outputs/run1/real/report.jsonl
  timeout: 480
  options:
    batch_size: 4
    vlm: &vlm {model_path: models/qwen-vl, retries: 2}
    trimodal:
      uni3d_model_path: models/uni3d-b/model.pt
      eva_model_path: models/eva/open_clip_model.safetensors
      siglip_model_path: models/siglip
      dinov2_model_path: models/dinov2
    pickscore: {model_path: models/pickscore}
    gate: {min_quality: 0.65, min_pickscore: 0.20, min_trimodal: 0.15, min_judge: 6}
parts:
  manifest: inputs/parts.jsonl
  options:
    vlm: *vlm
    segment: {method: sam2, model_path: models/sam2, save_views: true}
publish:
  manifests: [outputs/run1/annotate/report.jsonl]
  threshold: 0.96
```

Run the first two commands on different hosts. Run the merge once both commands exit successfully. Repeat for each dependent stage. The first record in each shard includes model startup in its timeout.

```sh
# worker-a
meshforge prod-v1 job.yaml real --node-rank 0
# worker-b
meshforge prod-v1 job.yaml real --node-rank 1
# one host
meshforge prod-v1 job.yaml real --merge
```

The merged report, quarantine and summary are in `<root>/<stage>/`. Per-rank checkpoints, heartbeats and logs are kept alongside node timings and GPU telemetry. Repeating a stage with unchanged inputs reuses its completed records, including quarantined rows. For a corrected retry, write a new manifest of failed inputs and configure a new stage name with the original `kind`. Use `meshforge.runners.release.verified_union` to check coverage across the initial stage and retries. It rejects duplicate successes and missing IDs.

## Optional branches

- Use `select_cohort` from `meshforge.runners.cohorts` on the merged real report to select `bake` and `parts` inputs. Use independent cohorts for paired comparisons. The bake branch keeps failed candidates as evidence and only promotes passing candidates. Combine L1A, bake and L2 reports with `branch_records` and point `annotate.manifest` at the combined file. The parts input must use the exact same render as its global annotation.
- Set `kind: raw` for a six-view baseline without repair. Set `kind: audit` for a separate raw audit policy. Retain the original audit when comparing different canonicalization policies.
- For two-step parts processing, use `kind: parts` with `options.segment_only: true`, then a second stage with `options.labels_only: true` on the merged segment report. Use `wait_for` only when two stages have the same rank map and both input manifests already exist. Each worker waits for its corresponding prior rank.
- The commands `annotate-v1`, `synth-agent`, `bootstrap-3d` and `sim2real` launch individual node jobs. Use `prod-v1 ... --merge` with their stage names to verify all ranks.
- For `pcg` and `bootstrap`, each prompt record needs a simple unique ID, an empty `mesh_path`, and an `extra` object with a string `prompt` and integer `seed`. For `l2`, supply the original mesh and an optional `extra.subject` hint. Select prompts using the distribution gap report before evaluating generated candidates.
- For `pcg` or `l2`, set `options.coder.model`, `options.judge.model`, `options.sandbox.blender` and `options.sandbox.bwrap`. Set `options.siglip` for L2. The optional `max_objects` limits the hierarchy in the prompt. All scene objects remain in the sandbox. The PCG judge sees rendered candidates without the code.
- For `bootstrap`, configure `options.generator` with `model`, `studio`, `mask_model`, `steps` and `resolution`. Feed its merged report into `purify` with `options.siglip`. Run the generated and PCG branches through another stage of `kind: annotate`. Include its merged report in `publish.manifests`.
- The `sim2real` stage needs a synthetic `manifest`, an independent real `reference` manifest, `options.hdri_manifest`, `options.render` with `blender` and `view`, and `encoders` with `dinov2` and `siglip`. After merging, run `meshforge sim2real job.yaml --evaluate`. Files numbered 0, 1 and 2 contain the matched flat, PBR and ISP features. File number 3 contains the common real reference features.

## Publish and verify

Add `publish.parts` and `publish.raw` if paired evidence is available. Publish once after the complete global annotation reports are ready.

```sh
meshforge publish-v1 job.yaml
meshforge lakehouse outputs/run1/lakehouse --verify-content
```

The snapshot selected by `lakehouse/CURRENT` and `final_records_v1.jsonl` contain one representative per connected component, including rejected examples for ablation. Use `accepted_records_v1.jsonl` for the training projection. The full inventory and duplicate links are in `all_records_v1.jsonl` and `duplicates_v1.jsonl`. The gap report counts accepted examples. Keep source files, effective meshes, render bundles, embeddings and representation files with the snapshot.

Use `extra.effective_mesh_path` and `extra.effective_sha256` for the mesh that produced the selected render. The top-level path and digest identify the source record. Preserve the original training lineage in raw and baked ablations. Filter both side manifests to IDs in the training split before calling `plan_mixture_sweep` with the held-out validation and test records.
