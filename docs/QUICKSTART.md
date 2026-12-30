# 单机单卡快速上手

> 在准备好的环境中，用一个内置生成的示例网格完成体检、L1 修复和多视角渲染。预留约 5 分钟，渲染时间取决于设备。

## 1. 检查环境

在仓库根目录执行以下命令。需要 Python 3.11 或更高版本，以及可从 `PATH` 调用的 Blender。GPU 示例使用单张支持 OptiX 的 NVIDIA GPU 和可用的 `nvidia-smi`。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[data]'
meshforge doctor
```

## 2. 生成示例和配方

```sh
mkdir -p outputs/quickstart
python - <<'PY'
import json
from pathlib import Path

import trimesh
import yaml

root = Path("outputs/quickstart")
trimesh.creation.icosphere(subdivisions=2).export(root / "demo.glb")
record = {"asset_id": "quickstart", "mesh_path": "demo.glb", "license": "CC0-1.0"}
(root / "input.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
recipe = {
    "project": "quickstart",
    "output_dir": str(root / "run"),
    "num_gpus": 1,
    "workers_per_gpu": 1,
    "blender_op_fusion": True,
    "pipeline": [
        {"op": "mesh_audit"},
        {"op": "mesh_repair_l1"},
        {
            "op": "blender_render_fused",
            "config": {
                "num_views": 3,
                "resolution": [256, 256],
                "samples": 8,
                "backend": "OPTIX",
                "save_contact_sheet": True,
            },
        },
    ],
}
(root / "recipe.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")
PY
```

## 3. 跑一轮并检查结果

```sh
meshforge plan -r outputs/quickstart/recipe.yaml
meshforge run -r outputs/quickstart/recipe.yaml -m outputs/quickstart/input.jsonl --gpu 0
meshforge stats outputs/quickstart/run/report.jsonl
```

GPU 参数使用 `nvidia-smi` 显示的物理编号。CPU 环境把 `--gpu 0` 改为 `--cpu` 即可。运行结束后查看 `report.jsonl` 中的 `audit`、`repair` 和 `render.rgb_paths`，再打开 `render.contact_sheet_path` 指向的预览图。配方默认从最后一个成功阶段恢复。如需重新执行，传入 `--no-resume`。

带 VLM 标注、去重、L2 修复和合成的完整配方见 [默认配置](../configs/default_recipe.yaml)。运行前按配方设置相应模型、视觉服务和渲染依赖。

## 导出 Hugging Face 数据集

把生产运行替换为自己的 `final_records.jsonl` 和审批过的渲染目录。以下命令可直接导出快速上手的 `report.jsonl`。

```sh
python -m meshforge.data.hf_export outputs/quickstart/run/report.jsonl outputs/quickstart/hf \
  --render-root outputs/quickstart/run
```

输出目录需为新目录。它包含 `data/train-*.parquet`、数据集卡片 `README.md` 和 `previews.zip`。Parquet 的 `views` 列包含内嵌图片和相对标识。预览包优先收录已验证的 L2 前后对照，其余位置收录最终视角拼图。默认最多 24 张，可用 `--preview-limit` 调整。

导出器复用 Objaverse 数据入口的 CC0 1.0 和 CC BY 4.0 许可范围。CC BY 4.0 行需要格式合规的 Sketchfab 来源链接，保留已提供的创作者署名和变更说明。渲染只有在指定目录内可读取时才会加入数据集。输入中的私密记录标记与明确未通过质量评分的记录会被过滤。

## 生成发布图表

```sh
python -m pip install matplotlib
python scripts/generate_charts.py \
  --prod-metrics outputs/production/prod_metrics.json \
  --ablation-results outputs/ablation/ablation_results.json
```

脚本默认写入 `docs/assets/`。用 `--output-dir` 可指定其他路径。生产指标和消融指标用 `status` 标明 `measured`、`smoke` 或 `mock`。图中会标注数据性质，项目主文档待生产实测后录入结果并附图。

生产脚本的原生输出可直接使用。把 `final_records.jsonl` 放在 `prod_metrics.json` 同目录，或通过 `--final-records` 指定。若已使用相同资产、设备、渲染配置和 `cold_start: true` 跑过配对实验，用 `--cold-start-metrics` 传入该轮生产报告。缺少配对结果时，吞吐图会将冷启动基准标为待测。

| 产物 | 输入与口径 |
| --- | --- |
| `throughput_fusion.png` | 原生报告使用 `stages.a.rendered_per_hour`。简化报告可在 `throughput` 中直接提供 `cold_start_assets_per_hour` 和 `fused_assets_per_hour`。 |
| `salvage_funnel.png` | 原生报告以 `l0.audited` 为基数，从最终清单按成功完成的分级统计通过质量评分的资产。简化报告可在 `salvage` 中提供整数 `audited`、`l0_retained`、`l1_salvaged`、`l2_salvaged` 和 `gap_synth`。三个真实资产阶段各计一次，合成数单独计入。 |
| `downstream_ablation.png` | 直接读取消融评估的 `schema_version: 1` 报告，绘制四组的整体深度 AbsRel、法线平均角误差，以及双向检索 Recall@1。自定义报告可在 `metrics.geometry` 和 `metrics.retrieval` 各提供 `label`（含单位）与 `better`（`higher` 或 `lower`），并在 `groups` 下为 `raw`、`drop_only`、`curated_salvaged`、`meshforge_full` 分别提供数值型 `geometry` 和 `retrieval`。 |
