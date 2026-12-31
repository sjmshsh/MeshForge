# Reproduce the MeshForge v1.1 figures

Run from the source root. Once the dependencies are installed, drawing the [three plates](../../assets/v1_1/) and checking the sampling plans work offline on a CPU.

```sh
python -m pip install -e '.[dev]'
python scripts/generate_v11_figures.py --output-dir outputs/v11-figures
python -m pytest -q tests/test_release_v11.py
```

Omit `--output-dir` to refresh the published PNGs. The [script](../../../scripts/generate_v11_figures.py) uses the v1 Matplotlib Agg layout and DejaVu Sans. It checks text bounds, overlaps, mask counts and the 1,500,000-byte limit. The release used Python 3.12.16, Matplotlib 3.11.2, NumPy 2.6.0 and Pillow 13.0.0. Font rendering and PNG compression can vary between environments.

## Measured inputs

| File | Contents and scope |
| :---: | :---: |
| [Scaling](scaling_4d_16gpu.json) | Six fixed-workload measurements, settings, rank timings and cold comparisons. |
| [Visibility and QC](cdd_visibility_qc.json) | Full production summaries, selection order, settings and injected control. The `pairs` array retains the filmstrip pair only. Per-pair channel hashes are omitted. |
| [Frozen detector](frozen_detector_causal.json) | All 12 paired events, hit timestamps, all-track totals, status counts, intervals and runtime. The 360 individual tracks without paired onset are omitted. |
| [Training](four_arm_eval.json) | Parent assignments, augmentation parameters, 12 sampling plans, per-trial summaries, pooled metrics and contrasts. Per-camera predictions are omitted. |
| [Frame index](frame_index.json) | Ordered training rows for `plans[].indices`. Each row keeps scene, camera, tick, side, parent, tier, quotas, measured occlusion, range, lateral offset and gap bin. |

The numbers retain the precision of the measured exports. The frame index joins each original plan row to its three measured gap coordinates. The [technical report](../../TECHNICAL_REPORT_V1_1.md) explains the different denominators and the steps to rerender. The source archives, full rendered corpus, HDRI and detector weights are separate.

## Pixel registration

[Emergence](emergence.png) and [masks](masks.png) share a 3 × 2 grid of 224 × 112 tiles. The rows are ticks 5, 13 and 18 of the front-wide camera in pair `61edec5b3c5682ad377d3c54`. The columns are the original and raised roofs. Each tile uses the half-open sensor crop x ∈ [460, 684), y ∈ [319, 431). The mask file uses red for the complete in-frame silhouette and green for the visible target, with zero in blue. Each active channel is 255. The plotted gold overlay and white contour use these channels independently.

The [control crop](control.png) is variant A at tick 19 in the cross-left camera of `1f30e016e29917f81853d870`. It spans x ∈ [380, 680), y ∈ [321, 431). The reference and shifted wireframes come from `injected_control` in the QC extract. The registration fault changes corner measurements only.

## Credits and modifications

NVIDIA, [PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56), revision `b405b5dea2a4e2e014d7c77d5ea5a28e77febf56`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MeshForge selected and resampled geometry, transformed poses and calibration, isolated two tracks, fitted the road surface and rendered paired interventions. Vehicle and road appearance is procedurally reconstructed using original MeshForge geometry ([Apache-2.0](../../../LICENSE)). Lighting uses [Furry Clouds by Poly Haven](https://polyhaven.com/a/furry_clouds) under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). These plates use rendered crops, mask overlays and measured statistics. No original camera video or LiDAR was used.
