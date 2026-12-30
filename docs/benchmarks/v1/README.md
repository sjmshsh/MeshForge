# v1 figure inputs and credits

From the repository root, render all six plates without downloading models, meshes or datasets.

```sh
python -m pip install -e '.[dev,data]'
python scripts/generate_v1_figures.py --output-dir outputs/v1-figures
python -m pytest -q tests/test_release_v1.py
```

Omit `--output-dir` to update [the published PNGs](../../assets/v1/). The [renderer](../../../scripts/generate_v1_figures.py) uses the Agg backend, DejaVu Sans and RGB PNG output. The release images used Python 3.11, Matplotlib 3.11.2 and Pillow 13.0.0. Rasterization and compression may vary with library versions. No generative model is involved in drawing the charts.

## Data contract

These JSON files are field-level extracts of measured runs. Values retain their original precision. The package omits machine configuration, per-asset training records, embeddings, checkpoints and meshes. The extracts suffice to recompute the displayed aggregates and redraw the charts. Repeating model training requires independent access to the assets and model runtimes.

| Inputs | Interpretation |
| :--- | :--- |
| [Five-way](ablation_5way.json), [mixtures](mixture_sweep.json), [two rounds](flywheel_2round.json) | `arms[name].per_seed[seed][slice]` contains one measurement per metric. `summary[slice]` stores mean and sample SD. The two-round file also stores seed-paired differences. |
| [Production](prod_v1_metrics.json) | Source and acceptance counts, launch times in UTC and measured seconds. Stage bars use launch offset from the pipeline start. Real geometry includes the concurrent bake cohort. |
| [Pilot](benchmark_w3.json), [production tiers](sim2real_v1_metrics.json) | `tiers` records distances in order from unlit through camera processing. Pilot values live under `sim2real`. Each study has its own synthetic and reference counts. |
| [Selected examples](examples.json) | Source and exported boundary counts, four-view PSNR and SSIM, and selected hierarchical part predictions. All pictured rebaked exports had zero open edges. |

Depth AbsRel is a ratio. The JSON stores δ and recall as fractions. Multiply the mean and SD by 100 for percentages, or multiply differences by 100 for percentage points. Normal error uses degrees. Hard and long-tail slices retain the full retrieval gallery. The 30% mixture and full recipe share one fit per seed. The 0% mixture supplies round one.

## Figure credits

The real meshes below came through [Objaverse](https://objaverse.allenai.org/). Each listed model is attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The plates crop and arrange recorded views. Geometry examples include normalized, remeshed and texture-transferred variants and derived render passes. Annotation examples add false-color masks, mesh projections, numbered regions and model-predicted text.

| Model | Creator | Figure input |
| :--- | :--- | :--- |
| [Stuffed Dragon](https://sketchfab.com/3d-models/c16b34e5bd4f435da55d88645766ec12) | kand8998 | `bakes.png`, `passes.png` |
| [Generic “Converse style” Sneakers](https://sketchfab.com/3d-models/f7858a5612504c4193ca4c61125d6244) | theunclerulez | `bakes.png` |
| [Low Poly Forklift](https://sketchfab.com/3d-models/fbfb59ffcdf64a708f4caef9c6d1afba) | Old_Man | `bakes.png` |
| [Office Chair](https://sketchfab.com/3d-models/407fb700210247f3981645d99fad53a4) | PKDMO | `masks.png` |
| [Hammer](https://sketchfab.com/3d-models/bdb663c8be5e43fbb23522e994ae52d4) | shuvalov.di | `masks.png` |
| [Microscope](https://sketchfab.com/3d-models/3f0350f0300c406581748105e81c3dc2) | TruePham | `parts.png` |
| [Open umbrella from Poly by Google](https://sketchfab.com/3d-models/18e104a6d4814913ab1a3bc4d00521fa) | IronEqual | `parts.png` |

`bootstrap.png` and `pcg.png` show selected generation outputs from the production run. `tiers.png` shows paired synthetic views from the smaller rendering study. Environment lighting came from [Poly Haven](https://polyhaven.com/license) under CC0. Generated meshes are outside this release. Check the separate terms of models, source assets and datasets before reusing their outputs.
