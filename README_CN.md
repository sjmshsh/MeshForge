<div align="center">

# MeshForge

**面向 3D 基础模型与世界模型的声明式 Agentic 数据工厂**

*救活而非丢弃 · Blender 进程内算子融合 · 分布缺口驱动合成*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.5 / 5.2 LTS](https://img.shields.io/badge/Blender-4.5%20%7C%205.2%20LTS-EA7600.svg)](docs/QUICKSTART.md)

[English](README.md) · **简体中文** · [系统架构](docs/ARCHITECTURE.md) · [快速上手](docs/QUICKSTART.md)

</div>

---

## 为什么做 MeshForge？（与现有开源项目的三大差异）

我们在 500 个真实 Objaverse CC 许可资产上的实测体检显示：**98.8%** 尺度/位置未归一化、**79.4%** 存在开放边界（非水密）、**74.5%** 夹带悬浮碎岛、**52.5%** 存在法线翻转。现有工具要么直接丢弃 60–80% 的脏数据，要么暴力体素重网格毁掉原 UV 贴图，要么把“清洗”和“合成”完全割裂。

| 对比项目 | 核心定位 | 现有局限 | **MeshForge 的差异化设计** |
| :--- | :--- | :--- | :--- |
| **[Data-Juicer](https://github.com/datajuicer/data-juicer)** | 声明式 YAML 算子编排与融合 | 聚焦文/图/音/视频，缺原生 3D 修复与多视角渲染算子 | 将 **YAML Recipe + 算子融合** 原生引入 3D 网格与 Blender |
| **[TRELLIS](https://github.com/microsoft/TRELLIS) / [Objaverse++](https://arxiv.org/abs/2504.07334)** | 渲染脚本、质量过滤与多视角标注 | **只会丢弃不会修**；单样本冷启 Blender 吞吐受限 | **三级分级救活（`L0 → L1 → L2`）** + 常驻融合渲染池 |
| **[MeshProcess](https://github.com/JYChen18/MeshProcess)** | OpenVDB 水密重网格 | 盲目重网格**直接破坏原 UV、贴图与部件结构** | **L1 纹理无损修复**（导出带贴图资产 100% 保留原贴图）+ **L2 视觉救活** |
| **[3DCodeVerse](https://github.com/gaoypeng/3dcodeverse) / [BlenderProc](https://github.com/DLR-RM/BlenderProc)** | 代码生成 3D / 程序化渲染 | 与真实数据分布割裂，不管真实库缺什么 | **分布缺口驱动造血**：统计 `类别 × 复杂度 × 材质` 缺口，定向 PCG+HDRI+ISP 补齐 |

---

## 16 卡真实生产实测（500 Objaverse 真实脏资产 + 150 缺口合成资产）

全部数据均在 **NVIDIA RTX PRO 5000 72GB Blackwell** 集群实测获得（Blender 4.5.18 LTS Cycles OptiX，单资产 6 视角 × 512×512 × 32 spp；标注层采用本地 `Qwen2.5-VL-7B-Instruct` + `SigLIP-SO400M` + `DINOv2-base`，**零外网 API 费用**）：

<p align="center">
  <img src="docs/assets/throughput_and_savings.png" alt="多卡吞吐与 VLM Token 节省" width="96%">
</p>

| 阶段 / 基准项 | 硬件配置 | 资产规模 | 总耗时 | 实测吞吐 | 核心工程指标 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **传统冷启动串行基线** | 1 卡（1 进程） | 28 | 129.2s | 780 资产/时 | 冷启动 Blender 28 次 |
| **4 卡算子融合常驻池** | 4 卡（8 并发） | 28 | **22.5s** | **4,471 资产/时** | **5.73× 加速**，单卡峰值显存 4.94 GiB |
| **Stage A：体检 + L1 + 6 视角渲染** | 12 卡（3 节点） | 500 真实 Objaverse | **397.0s** | **4,534 资产/时** | 产出 492 套完整 RGB/Depth/Normal/Mask/Pose |
| **Stage B：本地 VLM + SigLIP + DINOv2** | 4 卡（1 节点） | 500（492 已渲染） | **239.5s** | **7,515 资产/时** | **0 标注报错**，Prompt Token **节省 79.2%**（省 154 万 Token） |
| **Stage C：缺口驱动 PCG 合成** | 12 卡（3 节点） | 150 长尾资产 | **81.0s** | **6,669 资产/时** | **150/150（100%）** 通过几何与渲染门禁 |

<p align="center">
  <img src="docs/assets/objaverse_audit_and_funnel.png" alt="Objaverse 缺陷分布与分级救活漏斗" width="96%">
</p>

- **L1 纹理无损修复**：L0 路由资产修复率 **76.8%**（总修复 86 个），**155/155（100%）** 带贴图导出资产完整保留原始 UV 与材质绑定。
- **L2 Agentic 视觉救活**：受控灰区四类缺陷套件 **5/5（100%）** 救活；真实野生 Objaverse 灰区队列通过本地 7B VLM 严格复检成功救活 4 个高难资产。
- **缺口驱动 PCG 合成**：150 个长尾合成资产全部过硬门禁，为严格准入池净增 **+36 个高质量长尾样本（+28.8%）**。

---

## 视觉对比效果

### L1 纹理无损修复（法线纠正 + 悬浮碎岛清理 + 贴地归一化）
<p align="center">
  <img src="docs/assets/l1_repair_before_after.png" alt="L1 纹理无损修复前后对比" width="92%">
</p>

### L2 Agentic 视觉救活（倒置翻转与多余地板剔除）
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/l2_salvage_inverted.png" alt="L2 倒置救活对比" width="100%"><br/>
      <sub><b>倒置朝向救活</b>：绕 X 轴自动旋转 180° 并贴地归零（贴图无损）</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/l2_salvage_floor.png" alt="L2 杂物地板剔除对比" width="100%"><br/>
      <sub><b>多余地板剔除</b>：自动识别并剥离背景杂物板（6 → 5 组件）</sub>
    </td>
  </tr>
</table>

### 缺口驱动 PCG 合成（CC0 HDRI + PBR + 物理相机 ISP 开关对比）
<p align="center">
  <img src="docs/assets/gap_synth_examples.png" alt="缺口驱动合成与 ISP 对比" width="94%">
</p>

---

## 5 分钟快速上手

完整安装、多卡分片调度、Hugging Face Parquet 导出与图表重建命令请见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

```bash
git clone https://github.com/sjmshsh/MeshForge.git && cd MeshForge
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,repair]"

meshforge doctor --blender-bin /path/to/blender
meshforge plan configs/default_recipe.yaml
meshforge run configs/default_recipe.yaml --manifest ./data/manifest.jsonl --output-dir ./outputs/demo
```

---

## 下游四组消融实测（650 资产清单 · 160 步严格对照）

在 15 个按资产谱系严格隔离的高质量留出长尾测试资产上，固定相同 160 步训练预算对比 4 组数据策略（**DINOv2 3D 几何重建 + SigLIP 多视角跨模态检索**）：

<p align="center">
  <img src="docs/assets/downstream_ablation.png" alt="四组下游消融对比图" width="96%">
</p>

| 数据策略 | 训练资产数 | 深度 AbsRel ↓ | 深度 δ < 1.25 ↑ | 法线角误差 ↓ | Text→3D R@1 ↑ | 3D→Text R@1 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw`（未清洗原数据） | 473–477 | 20.7291 | 4.18% | 28.79° | 60.00% | 60.00% |
| `drop_only`（纯丢弃过滤基线） | 9 | 47.5782 | 0.00% | **25.16°** | 13.33% | 13.33% |
| **`curated_salvaged`（L1+L2 救活）** | **26** | **0.1020** | **90.55%** | 25.83° | **26.67%** *(2.0×)* | **26.67%** *(2.0×)* |
| **`meshforge_full`（救活 + 缺口合成）** | **62** | **0.1319** | **85.99%** | 25.57° | **60.00%** *(4.5×)* | **46.67%** *(3.5×)* |

**核心结论**：
- **`raw`** 因 98.8% 资产尺度未归一化、52.5% 法线翻转，3D 几何重建几乎完全失效（`δ<1.25 = 4.18%`，`AbsRel = 20.73`）。
- **`drop_only`** 暴力丢弃脏资产导致训练样本锐减到 9 个，**几何与检索双崩**（`0.0%` / `13.3%`）。
- **`curated_salvaged`** 把 3D 深度精度一举拉到 **90.55%（误差降 200 倍）**，同时检索 R@1 **翻倍**。
- **`meshforge_full`** 叠加缺口驱动 PCG 合成后兼得鱼与熊掌：**保持 85.99% 高精度 3D 几何的同时，Text→3D R@1 飙升至 60.0%（较纯丢弃提升 4.5×，3D→Text 提升 3.5×）**。

---

## 协议与署名

- 代码采用 [Apache-2.0](LICENSE) 开源协议。
- 基准评测使用的 3D 资产与 HDRI 均来自公开 CC-BY-4.0 / CC0 数据源（Objaverse / Poly Haven），导出包中自动保留完整署名信息。
