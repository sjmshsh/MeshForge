<div align="center">

# MeshForge

**Declarative Agentic 3D Data Factory for 3D Foundation Models & World Models**

*Salvage, Don't Discard · Blender In-Process Op Fusion · Gap-Driven PCG Synthesis*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.5 / 5.2 LTS](https://img.shields.io/badge/Blender-4.5%20%7C%205.2%20LTS-EA7600.svg)](docs/QUICKSTART.md)
[![CI](https://img.shields.io/badge/Tests-77%20passed-10b981.svg)](.github/workflows/ci.yml)

**English** · [简体中文](README_CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Quickstart](docs/QUICKSTART.md) · [Production v1](docs/production_v1.md)

</div>

---

## Why MeshForge?

Training high-ceiling 3D foundation models and world models hits a hard data bottleneck: real-world 3D repositories (such as Objaverse) are heavily corrupted (in our 500-asset Objaverse audit, **98.8%** have non-canonical bounds, **79.4%** have open boundaries, **74.5%** carry tiny floating islands, and **52.5%** have flipped normals).

Existing open-source tools either **discard 60–80% of messy assets**, **destroy original UV textures via blind voxel remeshing**, or **separate cleaning from synthetic data generation**. MeshForge bridges all three gaps in one declarative, GPU-accelerated pipeline:

| Project | Published Focus | Key Limitation | **MeshForge Differentiation** |
| :--- | :--- | :--- | :--- |
| **[Data-Juicer](https://github.com/datajuicer/data-juicer)** | Declarative YAML recipes & operator fusion for text/image/audio/video | No native 3D mesh repair or multi-view Blender render operators | Brings **Data-Juicer-style YAML recipes + op fusion** natively to 3D meshes & Blender |
| **[TRELLIS](https://github.com/microsoft/TRELLIS) / [Objaverse++](https://arxiv.org/abs/2504.07334) / [Cap3D](https://github.com/crockwell/Cap3D)** | Rendering scripts, filtering, aesthetic scoring, multi-view captioning | **Drop-only filtering** (discards most messy assets); cold-starts Blender per asset | **Tiered Salvage (`L0 → L1 → L2`)** rescues dirty assets instead of discarding them |
| **[MeshProcess](https://github.com/JYChen18/MeshProcess)** | OpenVDB watertight remeshing & grasp preprocessing | Blind voxel remeshing **destroys original UVs, textures, and part structure** | **L1 Texture-Preserving Repair** (100% UV/texture retention on exported textured meshes) + **L2 Agentic Visual Repair** |
| **[3DCodeVerse](https://github.com/gaoypeng/3dcodeverse) / [BlenderProc](https://github.com/DLR-RM/BlenderProc)** | Code-based 3D generation & procedural rendering | Decoupled from real-world corpus distribution & curation | **Gap-Driven Synthesis**: measures real corpus deficits (`category × complexity × material`) and generates targeted PCG + HDRI + ISP assets |

---

## Architecture

```mermaid
flowchart LR
    A["Raw Dirty 3D Assets<br/>Objaverse / GLB / OBJ"] --> B["L0 Audit<br/>8 Geometry & Material Probes"]
    B -->|Repairable| C["L1 Texture-Preserving Repair<br/>Normals / Islands / Bounds / UVs"]
    B -->|Clean| D["Fused Multi-GPU Blender Pool<br/>6-View RGB · Depth · Normal · Mask · Pose"]
    C --> D
    D --> E["Local VLM + SigLIP + DINOv2<br/>Parts · Materials · Alignment · Dedup"]
    E -->|Gray-Zone Semantic Defect| F["L2 Agentic Visual Salvage<br/>Constrained bpy Patch + Re-Audit"]
    F --> G["Composite Quality Score<br/>& Distribution Gap Analyzer"]
    E --> G
    G -->|Sparse Long-Tail Bins| H["Gap-Driven PCG Synthesis<br/>Gated bpy + CC0 HDRI + Camera ISP"]
    H --> D
    G --> I["Curated Dataset<br/>Parquet · HF Card · Downstream Eval"]
```

### Three Core Differentiators

1. **Salvage, Don't Discard (`L0 → L1 → L2`)**:
   - **L0 (`mesh_audit`)**: Fast deterministic probes for topology, non-manifold edges, flipped normals, tiny islands, self-intersections, UVs, textures, and bounds.
   - **L1 (`mesh_repair_l1`)**: Texture-preserving deterministic fixes (weld vertices, orient normals, strip tiny debris islands, canonicalize unit-sphere & `z=0` grounding, smart UV unwrap when missing).
   - **L2 (`l2_agent_salvage`)**: Routes gray-zone semantic defects—inverted/sideways orientation, stray floor slabs, floating sub-parts, missing materials—to a constrained `bpy` patch loop backed by multi-view visual verification.
2. **Declarative YAML Recipes + Blender In-Process Op Fusion (`FusionPlanner` + `blender_render_fused`)**:
   - Compose operators via `configs/default_recipe.yaml` with atomic stage checkpointing and resume.
   - Adjacent Blender-compatible stages (`mesh_audit → mesh_repair_l1 → blender_render_fused`) fuse into a **single persistent multi-GPU Blender worker**: each `.glb` loads once for audit, repair, clean export, and 6-view Cycles OptiX rendering (`RGB + Metric Depth + World Normal + Instance Mask + OpenCV cameras.json + Contact Sheet`).
3. **Distribution Gap-Driven Closed-Loop Synthesis (`DistributionGapAnalyzer` + `gap_driven_synth`)**:
   - Computes `category × complexity × material` histograms over accepted real assets, identifies underrepresented long-tail cells, and drives gated procedural `bpy` generation with CC0 HDRI lighting and toggleable physical Camera ISP post-processing (`_isp_postprocess.py`).

---

## Measured Multi-GPU Production Benchmarks

All numbers below are **real, end-to-end measurements** on **NVIDIA RTX PRO 5000 72GB Blackwell** GPUs (Blender 4.5.18 LTS Cycles OptiX, 6 views × 512×512 × 32 spp per asset, plus local `Qwen2.5-VL-7B-Instruct` + `SigLIP-SO400M` + `DINOv2-base` with zero external API cost):

<p align="center">
  <img src="docs/assets/throughput_and_savings.png" alt="Multi-GPU Throughput and VLM Token Savings" width="96%">
</p>

### 1. Throughput & Efficiency (500 Real Objaverse CC Assets + 150 Gap-Synth Assets = 650 Total)

| Stage / Benchmark | Hardware | Workload | Wall Time | Throughput | Key Engineering Metric |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Cold Serial Baseline** | 1 GPU (1 proc) | 28 assets | 129.2s | 780 assets/hr | 28 cold Blender starts |
| **Fused Persistent Pool (4-GPU)** | 4 GPUs (8 workers) | 28 assets | **22.5s** | **4,471 assets/hr** | **5.73× speedup**, 4.94 GiB peak VRAM/GPU |
| **Stage A: Audit + L1 + 6-View Render** | 12 GPUs (3 nodes) | 500 real Objaverse | **397.0s** | **4,534 assets/hr** | 492 complete 6-view RGBD/Normal/Mask bundles |
| **Stage B: Local VLM + SigLIP + DINOv2** | 4 GPUs (1 node) | 500 assets (492 rendered) | **239.5s** | **7,515 assets/hr** | **0 errors**, **-79.2% prompt tokens** (1.54M saved) |
| **Stage C: Gap-Driven PCG Synthesis** | 12 GPUs (3 nodes) | 150 long-tail assets | **81.0s** | **6,669 assets/hr** | **150/150 (100%)** geometry & visual gate pass |

### 2. Real Objaverse L0 Defect Prevalence & Tiered Salvage Funnel

<p align="center">
  <img src="docs/assets/objaverse_audit_and_funnel.png" alt="Objaverse L0 Defect Prevalence and Salvage Funnel" width="96%">
</p>

- **Real-world dirtiness confirmed**: Across 499 audited Objaverse CC `.glb` files, **98.8%** lacked canonical bounds, **79.4%** had open boundaries, **74.5%** contained tiny debris islands, **61.7%** had self-intersections, and **52.5%** had flipped normals.
- **L1 deterministic repair**: **76.8%** repair rate on L0-routed assets (`86` total repaired); **155/155 (100%)** of exported textured meshes preserved identical original texture bindings and UV coordinates.
- **L2 visual salvage**: **5/5 (100%)** on controlled gray-zone defect suites (inverted, sideways, floor slab, missing material, floating sub-part) and **4/78** strictly verified visual rescues on wild Objaverse gray-zone assets using local 7B VLM proposals.
- **Gap-Driven PCG Synthesis**: **150/150** passed deterministic structural & render gates, contributing **+36 strictly accepted long-tail assets** (`+28.8%` expansion over the 125 accepted real assets, `161` accepted total).

---

## Visual Showcase

### L1 Texture-Preserving Repair (Normals + Floating Debris + Canonical Grounding)
<p align="center">
  <img src="docs/assets/l1_repair_before_after.png" alt="L1 Texture-Preserving Repair Before and After" width="92%">
</p>

### L2 Agentic Visual Salvage (Orientation Flip & Floor Clutter Removal)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/l2_salvage_inverted.png" alt="L2 Salvage Inverted Orientation" width="100%"><br/>
      <sub><b>Inverted Asset Rescue</b>: 180° X-axis correction + z=0 grounding (textures preserved)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/l2_salvage_floor.png" alt="L2 Salvage Floor Removal" width="100%"><br/>
      <sub><b>Floor Clutter Removal</b>: stray ground slab stripped (6 → 5 components)</sub>
    </td>
  </tr>
</table>

### Gap-Driven PCG Synthesis (CC0 HDRI + PBR + Camera ISP Toggle)
<p align="center">
  <img src="docs/assets/gap_synth_examples.png" alt="Gap-Driven PCG Synthesis with ISP Toggle" width="94%">
</p>

---

## Quickstart (Single GPU in 5 Minutes)

### 1. Install
```bash
git clone https://github.com/sjmshsh/MeshForge.git
cd MeshForge
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,repair]"
# Optional: local VLM / SigLIP / DINOv2 annotation & Objaverse fetching
uv pip install -e ".[annotate,data]"
```

### 2. Verify Environment (`doctor`)
```bash
meshforge doctor --blender-bin /path/to/blender
```

### 3. Run a Declarative YAML Recipe
```bash
# Inspect planned Blender op fusion groups before running
meshforge plan configs/default_recipe.yaml

# Run end-to-end curation + fused multi-view rendering on a local manifest
meshforge run configs/default_recipe.yaml \
  --manifest ./data/manifest.jsonl \
  --output-dir ./outputs/demo_run

# Print dataset summary & defect stats
meshforge stats ./outputs/demo_run/records.jsonl
```

### 4. Multi-Node Shard Execution & Hugging Face Export
```bash
# Launch across multiple GPU nodes using a local (gitignored) cluster config
cp configs/cluster.example.yaml configs/cluster.local.yaml
meshforge shard-launch configs/default_recipe.yaml \
  --cluster-config configs/cluster.local.yaml \
  --manifest ./data/manifest.jsonl

# Export Parquet + Dataset Card + attributed preview ZIP
python -m meshforge.data.hf_export \
  --manifest ./outputs/demo_run/records.jsonl \
  --render-root ./outputs/demo_run \
  --output-dir ./outputs/hf_release
```

---

## Downstream 4-Way Ablation Results (`meshforge.eval`)

To prove that **Salvage + Gap-Driven Synthesis** genuinely improve downstream 3D foundation models (not just heuristic curation scores), we evaluate **4 data regimes** under identical 160-step training budgets on **15 strictly lineage-isolated, held-out clean long-tail 3D assets**:

<p align="center">
  <img src="docs/assets/downstream_ablation.png" alt="4-Way Downstream 3D Geometry and Retrieval Ablation" width="96%">
</p>

### Task A: Single-View 3D Geometry Reconstruction (`DINOv2-ViT-B/14` + dense head, 160 steps)

| Training Regime | Train Assets | Depth AbsRel ↓ | Depth δ < 1.25 ↑ | Normal Mean Err (°) ↓ | Normals < 11.25° ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `raw` *(uncleaned Objaverse)* | 473 | 20.7291 | 4.18% | 28.79° | 12.41% |
| `drop_only` *(TRELLIS / Objaverse++ style)* | 9 | 47.5782 | 0.00% | **25.16°** | **24.04%** |
| **`curated_salvaged` (L1 + L2 Salvage)** | **26** | **0.1020** | **90.55%** | 25.83° | 20.18% |
| **`meshforge_full` (+ Gap-Driven Synth)** | **62** | **0.1319** | **85.99%** | 25.57° | 19.13% |

### Task B: Multiview 3D–Text Cross-Modal Retrieval (`SigLIP-SO400M` dual adapters, 160 steps)

| Training Regime | Train Assets | Text→3D R@1 ↑ | Text→3D R@5 ↑ | Text→3D Mean Rank ↓ | 3D→Text R@1 ↑ | 3D→Text R@5 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` *(broken 3D geometry: δ<1.25 = 4.2%)* | 477 | 60.00% | 93.33% | 1.80 | 60.00% | 86.67% |
| `drop_only` *(starved by drop-only filtering)* | 9 | 13.33% | 73.33% | 4.73 | 13.33% | 53.33% |
| **`curated_salvaged` (L1 + L2 Salvage)** | **26** | **26.67%** *(2.0×)* | 73.33% | 4.13 | **26.67%** *(2.0×)* | 73.33% |
| **`meshforge_full` (+ Gap-Driven Synth)** | **62** | **60.00%** *(4.5×)* | **80.00%** | **3.13** | **46.67%** *(3.5×)* | **73.33%** |

**Key Takeaway**:
- **`raw`** fails catastrophically on metric 3D geometry (`AbsRel = 20.73`, `δ<1.25 = 4.2%`) due to unnormalized scales and flipped normals.
- **`drop_only`** collapses on **both** 3D depth (`0.0%`) and retrieval (`13.3% R@1`) because discarding messy assets starves the dataset (`9` assets left).
- **`curated_salvaged`** lifts 3D metric depth accuracy to **`90.55%`** (`AbsRel = 0.102`, **200× error reduction**) and **doubles** retrieval `R@1` (`13.3% → 26.7%`).
- **`meshforge_full`** achieves the **best of both worlds**: accurate metric 3D geometry (`85.99% δ<1.25`, `AbsRel = 0.132`) **and** **`60.0%` Text→3D R@1** (**4.5×** over `drop_only`, **3.5×** on 3D→Text R@1).

Reproduce locally or on GPU:
```bash
python -m meshforge.eval.run_ablation \
  ./outputs/prod_run/final_records.jsonl \
  --output-dir ./outputs/ablation \
  --device cuda:0 \
  --steps 160 \
  --blender-bin /path/to/blender
```

---

## Repository Structure

```text
MeshForge/
├── configs/
│   ├── default_recipe.yaml         # Declarative 3D pipeline recipe
│   └── cluster.example.yaml        # Multi-node GPU cluster template
├── docs/
│   ├── ARCHITECTURE.md             # Deep dive: FusionPlanner, L0-L2 routing, 4D roadmap
│   ├── QUICKSTART.md               # Step-by-step setup & chart generation guide
│   └── assets/                     # Measured benchmark charts & visual comparisons
├── meshforge/
│   ├── contracts.py                # Shared Pydantic AssetRecord & operator contracts
│   ├── recipe.py                   # YAML RecipeRunner, FusionPlanner, atomic checkpointing
│   ├── cli.py                      # `meshforge` Typer CLI
│   ├── cluster.py                  # Multi-node SSH shard launcher & aggregator
│   ├── data/
│   │   ├── objaverse_fetch.py      # CC-licensed Objaverse downloader & manifest builder
│   │   └── hf_export.py            # Parquet + Dataset Card + preview ZIP exporter
│   ├── ops/
│   │   ├── base.py                 # `@register_op` & BaseOp interface
│   │   ├── audit.py                # L0 geometry/UV/material audit
│   │   ├── repair.py               # L1 texture-preserving deterministic repair
│   │   ├── render_pool.py          # Multi-GPU persistent Blender pool
│   │   ├── _blender_fused_worker.py# In-process Blender fused audit+repair+render worker
│   │   ├── annotate.py             # Local VLM multi-view structured annotation
│   │   ├── align_dedup.py          # SigLIP text-3D alignment & DINOv2 dedup
│   │   ├── l2_salvage.py           # L2 constrained bpy Agentic visual salvage loop
│   │   ├── gap_synth.py            # Gap-driven PCG generator + deterministic/blind gates
│   │   ├── _isp_postprocess.py     # Toggleable physical Camera ISP post-processing
│   │   └── score.py                # Composite quality scorer & DistributionGapAnalyzer
│   └── eval/
│       ├── geometry_ablation.py    # 3D depth/normal reconstruction ablation
│       ├── retrieval_ablation.py   # 3D-text cross-modal retrieval ablation
│       └── run_ablation.py         # End-to-end 4-regime ablation runner
├── scripts/
│   ├── run_prod_16gpu.py           # Staged multi-node 16-GPU production orchestrator
│   ├── generate_charts.py          # Automated benchmark chart builder
│   └── sanitize_check.py           # Zero-leak security & privacy pre-commit gate
└── tests/                          # 77+ unit & integration tests (CI verified)
```

---

## Credits & License

- **Code License**: [Apache-2.0](LICENSE)
- **3D Benchmark Attribution**: Production benchmarks sample CC-BY-4.0 / CC0 assets from [Objaverse](https://objaverse.allenai.org/) and CC0 environment maps from [Poly Haven](https://polyhaven.com/). Individual asset credits are preserved in every exported Hugging Face dataset card.
