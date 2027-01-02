<div align="center">

# MeshForge

**3D + 4D 数据与仿真生态系统 · 资产筛选、动态真值、具身与驾驶仿真、下游评测**

[![版本 v2.1.0](https://img.shields.io/badge/release-v2.1.0-00756d)](https://github.com/sjmshsh/MeshForge/releases/tag/v2.1.0)
[![CI](https://github.com/sjmshsh/MeshForge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sjmshsh/MeshForge/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab)](pyproject.toml)
[![Blender 4.5 LTS](https://img.shields.io/badge/Blender-4.5_LTS-c65d24)](docs/production_v1.md)
[![Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-525a9e)](LICENSE)

[English](README.md) · **简体中文** · [快速上手](#快速上手) · [v2.1 技术报告](docs/TECHNICAL_REPORT_V2_1.md) · [v2.0 技术报告](docs/TECHNICAL_REPORT_V2_0.md) · [行车数据实验](docs/TECHNICAL_REPORT_V1_5.md) · [编程智能体实验](docs/TECHNICAL_REPORT_V1_4.md) · [数据流水线报告](docs/TECHNICAL_REPORT_V1_3.md) · [数据配方报告](docs/TECHNICAL_REPORT_V1_2.md) · [4D 报告](docs/TECHNICAL_REPORT_V1_1.md) · [三维报告](docs/TECHNICAL_REPORT_V1.md) · [架构](docs/ARCHITECTURE.md) · [更新日志](CHANGELOG.md)

</div>

## 3D + 4D 数据实践指南 · Unified 3D + 4D Data-Centric Playbook

**先明确希望数据改善哪项任务。** MeshForge 从源网格或原始行程出发，记录许可和来源，保留修复前后的版本，再通过仿真和独立测试集验证效果。同一资产或行程的派生样本放在同一集合，比较配方时固定训练预算。

| 要做的决定 | 3D 资产 | 4D 序列 |
| --- | --- | --- |
| **哪些数据能通过质检？** | 独立检查边界和自交。[80 次注入测试](docs/TECHNICAL_REPORT_V1_2.md)中，水密性指标没有发现任何自交。 | 分开检查点的对应关系和动作质量。[30 个动画](docs/assets/v2_0/dynamic4d_tracks.png)都能准确导出轨迹，**17 个**仍有运动或几何告警。 |
| **哪些分数能用来剔除数据？** | 用已知缺陷标定阈值。仅改为白模渲染，PickScore 就把 53 个原本通过的样本全部拒绝。 | 按故障选指标。[五项检查](docs/assets/v2_0/meta_eval_4d.png)检出 **540/540** 例受控物理或视觉异常，**108 个**正常扰动对照中无误报。动作和文本冲突转人工复核。 |
| **什么值得修？** | 同一 ID 下保留原件与修复候选。[单独修复网格](docs/TECHNICAL_REPORT_V1_2.md)对生成保真度的收益仍有不确定性。 | 有可信源片时优先恢复。[恢复 10 段训练数据](docs/assets/v2_0/recipe_4d.png)后，26 段未见行程上的场景流误差从 **1.208 米降到 1.064 米**。 |
| **何时加入合成数据？** | [文搜三维](docs/TECHNICAL_REPORT_V1_2.md)保留 180 个真实资产，给筛过的合成样本 10% 抽样权重，等步数下 R@1 提高 **5.00 个百分点**。 | 在目标任务上重测比例。40 段行程外加 4 段合成数据，总体流误差变化 **+0.066 米** [−0.073, +0.201]，车辆像素误差上升 **0.272 米** [+0.086, +0.470]。 |
| **仿真能证明什么？** | 分别验证[材质转移](docs/TECHNICAL_REPORT_V1_3.md)后的外观和[部件标注](docs/TECHNICAL_REPORT_V1_4.md)在新样本上的效果。 | 用 [24 个物理场景](docs/assets/v2_0/coding_4d_scenes.png)核对几何、时钟和接触，再用[配对回放](docs/TECHNICAL_REPORT_V1_5.md)测量固定相机输入下单项干预的影响。 |

## v2.1.0 — 面向生产的三维与四维数据治理

**把同源衍生样本放在同一集合，逐列追踪发布数据的依赖。** 在 Google Scanned Objects 开发集上，跨模态检查合并了 **309/312** 对衍生样本，另 3 对待复核，**312 对困难负样本中零误合并**。代价是 3,177 对候选中有 1,394 对需要复核。注入 5% 污染时，只查文件哈希会让 Recall@1 从 53.58% 虚高到 55.90%。同时拦下已确认和待复核的样本后，分数保持在 53.58%。

![衍生样本识别、检索指标虚高与百万行模拟数据的局部重算](docs/assets/v2_1/lineage_contamination_v21.png)

在 1,000,000 行 SQLite 回放中，变更 1% 的源数据后，按分片需要重算 994,368 行，按列追踪依赖只需重算 10,000 行。八轮比对结果完全一致。权重和标定更新后没有命中过期缓存，撤销三个来源后图内可访问的撤销产物为零。图外副本和已训练模型仍需单独处理。

- **[单目视频只做诊断和分级](docs/assets/v2_1/wild4d_admission_v21.png)。** 在 TUM 上固定保留 70% 轨迹，按原生置信度、独立质检和质检加精修筛选时，未经真值对齐的三维错误率分别为 98.51%、98.18% 和 98.15%。提高分辨率后排序反转，两种质检方案都让下游预测变差。关闭自动丢弃，使用公制三维监督前必须独立验证尺度。
- **[标定修正先做影子验证](docs/assets/v2_1/calib_disentangle_v21.png)。** 120 段公开 CDD 数据中，1,560 次故障注入有 722 次修正通过检查，保留机动帧上的边界投影误差 P95 从 26.65 降至 0.50 像素。480 次负对照全部隔离，干净标定零改写，但有 64 次被隔离。PhysicalAI AV 返回 HTTP 401，尚未验证自然修订。
- **[保留完整训练验证](docs/assets/v2_1/collapse_curves_v21.png)。** 1,664 份 TRELLIS.2-4B 导出结果通过校验，第三代三组 F@2% 差值区间均跨零。全量替换后漂浮碎片出现率增加 18.75 个百分点，Uni3D 覆盖率下降 7.81 个百分点。单种子下，按 100 步和 300 步选配方分别损失 5.388 和 5.653 个百分点，两种预测均未通过。

[技术报告与署名](docs/TECHNICAL_REPORT_V2_1.md) · [CPU 命令和输入格式](docs/TECHNICAL_REPORT_V2_1.md#cpu-commands-and-input-formats) · [汇总数据](docs/benchmarks/v2_1/)

## v2.0.0 — 动态资产、评测指标标定、双域物理场景与四维训练配方

![三种动画在固定相机下的表面轨迹、可见性与下一帧位移](docs/assets/v2_0/dynamic4d_tracks.png)

*同一个采样点随物体表面运动，青色轨迹在遮挡处中断，黄色箭头表示到下一帧的投影位移。纸龙和工具箱分别由 Yanez Designs 与 hzsuywvbjndfrv 创作，采用 CC BY 4.0。风车由 MeshForge 创作，采用 CC0。[来源与修改说明](docs/TECHNICAL_REPORT_V2_0.md#sources-and-changes)*

- **导出运动真值。** `dynamic4d-export` 把采样点绑定到三角面，同步导出 RGB、光轴深度、掩码、轨迹和场景流。61,440 个绑定点生成了 983,040 个三维位置，15,360 次抽样可见性判断与独立射线检查全部一致。
- **标定评测指标。** `meta-eval-4d` 在 36 个基础序列上对比 9 个评测器。交换展示顺序后，Qwen 有 173/216 次改变选择。相机同步可查对应点，动作阶段应结合逐帧状态复核。
- **生成具身与驾驶场景。** `scene4d-gen` 各覆盖三类交互。24 个片段产生 1,152 组同步视图、1,080 张稠密场景流图和 380 次接触状态变化。
- **验证训练配方。** `recipe4d-eval` 按行程复算配对区间。恢复源片后流误差变化 **−0.144 米** [−0.269, −0.032]。替换 30% 的行程后，五步轨迹漂移增加 **0.279 米** [+0.059, +0.522]。实验使用渲染图像，实拍道路上的效果仍待验证。

[技术报告](docs/TECHNICAL_REPORT_V2_0.md) · [公开数据](docs/benchmarks/v2_0/) · [绘图脚本](scripts/generate_v20_figures.py) · [离线复算](docs/TECHNICAL_REPORT_V2_0.md#offline-reproduction)

## v1.5.0 — 自动驾驶数据质检与配对回放

**前车车顶升高 0.8 米，会让检测器晚多久发现目标？** 在选取的 48 段独立行程中，从目标可见开始计时，检测延迟按 500 毫秒封顶后，平均增加 **35.4 毫秒**。虚拟控制器与目标的最小间距平均减少 **25.9 厘米**。回放中相机画面和其他车辆的轨迹固定，首次紧急制动时间的变化仍不确定。

| 工具 | 实测结果 |
| --- | --- |
| [动态高斯资产质检](docs/assets/v1_5/3dgs_curation.png) | 60 个注入缺陷的程序化点云全部完成去噪和贴地，**45 个**恢复到目标尺寸。15 个骑行者模型缩放后轮廓偏差过大，回退后按输入尺寸修复。60 个干净对照均未改动。 |
| [道路难例生成](docs/assets/v1_5/cornercase_conditioning.png) | 六类难例共 101 组可见配对视图，冻结的 FCOS 漏检 **74 个难例、8 辆对照车**。同一片段内的视图存在相关性。 |
| [配对回放](docs/assets/v1_5/closedloop_eval.png) | 检测延迟增量的 95% 区间为 **10.4–62.5 毫秒**。在可见时刻推迟的 23 段行程中，针对遮挡难例采样相对原始回放使间距损失变化 −16.3 厘米，区间 [−42.7, +0.6]。 |
| [多视角片段筛选](docs/assets/v1_5/worldmodel_qc.png) | 在 40 段标定行程上，五项检查检出 **200/200** 组注入故障。单独的闪烁检查标记了两个干净对照。从 128 个片段中选出 **77 个训练样本、19 个验证样本**，两个集合没有共用行程。 |

![六类道路难例的对齐彩色图、深度、地图与投影框、可见掩码和占用栅格](docs/assets/v1_5/cornercase_conditioning.png)

安装后运行 `meshforge ad-closedloop docs/benchmarks/v1_5/closedloop_eval.json` 即可离线复算冻结检测器的配对区间。加上 `--delayed-only` 可单独查看可见时刻推迟的 23 段行程。

几何与标定来自 NVIDIA 的 [PhysicalAI Autonomous Vehicle Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56)，版本 `b405b5de`，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。MeshForge 进行了重采样、路面拟合、程序化建模、难例插入、渲染和统计。难例渲染采用 Poly Haven 的 [Wasteland Clouds](https://polyhaven.com/a/wasteland_clouds)（CC0）光照。

[实验设计和命令示例](docs/TECHNICAL_REPORT_V1_5.md) · [汇总数据](docs/benchmarks/v1_5/) · [绘图脚本](scripts/generate_v15_figures.py)

## v1.4.0 — 编程智能体能为三维训练集做什么？

**自动修复先做旁路评估，精确标签要在真实传感器数据上验证，检索任务保留固定 10% 配方。** 这次分别检验代码生成的算子、关节模型和训练配方，判断依据是最后有多少可用数据、模型在独立测试上表现如何。

| 方法 | 实验结论 |
| --- | --- |
| [写修复算子](docs/assets/v1_4/operator_shadow.png) | Qwen2.5-Coder 和专家算子各自精确还原 **160/160** 个受控网格，均未误改 **300** 个已通过质检的样本。576 个真实拒收件中，接上 L1 后 **2 个**通过旁路评分，严格重新导入后 **0 个**合格。生产 L2 在配对的 20 个受控样本上还原 **0 个**。 |
| [写参数化关节模型](docs/assets/v1_4/family_transfer.png) | 12 个模板通过 **761/768** 个变体。另有 3 个给定几何约束的程序通过 **191/192** 个，计入失败试验后每个有效变体用时 **0.761 秒**，仅计模型时间。18 次部件分割训练中，精确标签相对 SAM2 在未见模板上提升 **21.37 个百分点**，在 5 个真实物体的深度帧上下降 **8.54 个百分点**。 |
| [写训练数据配方](docs/assets/v1_4/recipe_search.png) | 智能体和随机搜索各试 12 次。在 3 个锁定图库上，纯真实、固定 10%、智能体、随机搜索的文本检索 R@1 分别为 **26.00%、42.78%、44.67%、45.78%**。智能体相对固定配方 **+1.89 个百分点**，95% 区间 [−2.67, +6.44]，G2 难例 **−2.42 个百分点**。两种搜索均未达到替换条件。 |

![同一关节模型的三种状态、216 帧 OptiX 反事实渲染统计和部件分割迁移结果](docs/assets/v1_4/family_transfer.png)

运行 `meshforge parametric-family floor_cabinet --seed 17 -o outputs/cabinet`，可在本地导出装配体、三种姿态及逐面标签。使用 `coding-op` 单独保存修复候选，用 `recipe-search` 搜索配方或离线复核选择结果。

[技术报告与命令参数](docs/TECHNICAL_REPORT_V1_4.md) · [汇总数据](docs/benchmarks/v1_4/) · [绘图脚本](scripts/generate_v14_figures.py)

## v1.3.0 — 从网格入库到生成模型验证

**保留原件，候选通过质检后再替换。TRELLIS.2-4B 继续使用纯 G。** 六视图补材质能救回部分样本，两条重拓扑路线都需要回退机制。检索任务上有效的合成数据配方，在生成模型上没有达到采用门槛。

| 数据环节 | 实测结果 |
| --- | --- |
| 先转换格式，再审计和重拓扑 | **6/6 种格式**成功加载。QuadriFlow 通过 **7/40**，原生低多边形通过 **18/40**，25 个通过的候选均未检出自相交。 |
| 对生成材质重新质检 | Hunyuan Paint 六视图方案把正反面 UV 重叠降到 0。原件、单视图投影、六视图补全分别通过 **4/24、2/24、5/24**。另取 12 个遮去材质的物体，两盏新光源下的前景 MAE 从 0.2082 降至 0.1945。 |
| 清单流式写入，近邻边逐条复核 | 10 万行重采样数据的写入峰值为 **125.32 MiB**。双模态 ANN 峰值为 1,511.07 MiB，加速 **12.98 倍**，找回 **99.99586%** 的精确阈值边。 |
| 在独立扫描件上验证生成质量 | 合成样本占抽样次数 10% 时，原生 F@2% 为 **43.966%**，纯 G 为 **44.117%**。配对差 **−0.152 个百分点**，95% 置信区间 [−0.978, +0.565]。混合组 768 次导出全部成功。 |

![材质补全与重拓扑的通过率和质量指标](docs/assets/v1_3/surface_gates.png)

用 `meshforge audit --extended` 检查混合格式和 UV。新增命令为 `pbr-complete`、`retopo`、`stream-dedup` 和 `eval-gen3d-synth`。

[技术报告与命令参数](docs/TECHNICAL_REPORT_V1_3.md) · [汇总数据](docs/benchmarks/v1_3/) · [扩展性](docs/assets/v1_3/streaming_ann.png) · [生成质量置信区间](docs/assets/v1_3/trellis2_synth.png) · [绘图脚本](scripts/generate_v13_figures.py)

## v1.2.0 — 数据质量与数据配方实战指南

**基于 4,000 条评测记录、72 组配方探针实验和 2,560 个 TRELLIS.2-4B 网格验证。** 保留原始网格，按下游任务设置准入条件，并在相同训练预算下比较配方。

| 决策 | 建议做法 | 实验依据 |
| --- | --- | --- |
| **哪些资产可以入库？** | 闭合实体要求开放边、非流形边和退化面数量均为零，另查自相交。若有可靠对应点，256 像素分辨率下的平均重投影误差应 ≤1 像素。美学和视觉语言模型的评分只用于辅助复核。 | 开放边检查检出 **80/80** 个严重破洞样本。仅改为白模渲染，原本通过的 **53/53** 个样本就被 PickScore 的 0.30 阈值拒绝。交换展示顺序后，Qwen2.5-VL 和 InternVL3 的几何偏好分别有 **39%** 和 **50%** 发生翻转。 |
| **合成数据怎么混、权重多大？** | 文本检索三维资产时，保留 **180 个真实资产**，从筛选合格的合成池中随机增加 **40 个**。训练 360 步时，合成样本占抽样次数的 **10%**。训练 440 步时，均匀抽取全部 220 个资产，合成占比 **18.18%**。 | 相对相同步数的纯真实组，360 步时整体首位召回率（R@1）提高 **5.00 个百分点**。440 步时困难查询提高 **6.40 个百分点**（95% 置信区间 [+1.30, +11.33]）。 |
| **是否默认修复全部训练网格？** | **原件和修复版同时保留。** 分别比较随机原件（R）、筛选后原件（S）和相同 ID 的最终修复版（G）。暂不默认全量修复。 | 原生网格 F@2% 均值呈 **G > S > R > Base**。**G − Base 为 +3.653 个百分点**，完整配方 **G − R 为 +1.087 个百分点**（95% 置信区间 [−0.440, +2.683]），区间跨零，均值未达预注册的 **+2.0 个百分点** 门槛。 |

[技术报告与分种子结果](docs/TECHNICAL_REPORT_V1_2.md) · [汇总数据](docs/benchmarks/v1_2/) · [离线复算](docs/TECHNICAL_REPORT_V1_2.md#offline-replay) · [绘图脚本](scripts/generate_v12_figures.py)

### 1. 按缺陷选择质量门槛

在 80 组自相交试验中，水密性标志始终不变。对预期无损的纹理处理，若相对干净参考图的前景 RGB 或双光照平均绝对误差超过 1/255，就应复核。在 DB-3DME 人工偏好评测中，三种评审模型均未同时达到准确率、顺序稳定性和覆盖率要求。分布指标只用于比较样本群体。

![缺陷检出矩阵、仅改变风格导致的误拒、人工偏好对照与独立空白组](docs/assets/v1_2/judge_calibration_v12.png)

### 2. 保留真实样本，按相同步数比较配方

每批 16 个样本，训练 360 步时，每个预测头的 **5,760 次抽样中分配 576 次给合成样本**。若随机替换 40 个真实资产，整体 R@1 变化为 **0.00 个百分点**，困难查询为 **−1.24 个百分点**。在 10% 权重下，定向采样相对随机采样的困难查询收益为 **+0.71 个百分点**（95% 置信区间 [−2.96, +4.30]），三个互不重叠的候选库方向不一致。冻结特征探针给出了检索任务的起始配方，尚无法推断全局最优比例或生成模型的训练收益。

![替换、低权重追加和等步数追加的配对召回率差异，以及各候选库困难查询的表现](docs/assets/v1_2/round2_data_recipe_v12.png)

### 3. 分开衡量模型适配、数据筛选和同 ID 修复的贡献

在 16 张 GPU 上，九个几何 LoRA 模型和共享的冻结基座分别使用两组推理噪声，评测对象为先导实验未用过的 **128 个 Google Scanned Objects（GSO）扫描件**。筛选（S − R）和同 ID 修复（G − S）的均值增益分别为 **+0.346** 和 **+0.741 个百分点**，两者的配对置信区间均跨零。主分析将 13 次导出失败计为零分。另行采用分块解码补齐 2,560 个网格后，**G − R 为 +0.729 个百分点**，采纳结论不变。

![GSO 扫描件与 Base、R、S、G 原生网格对比，以及配对几何指标、采纳门槛和显存敏感性分析](docs/assets/v1_2/trellis2_lora_attribution_v12.png)

*参考扫描件来自 Google LLC 的 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/google-scanned-objects)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。MeshForge 对表面做归一化和白模渲染。示例图展示一次噪声采样，统计结果汇总全部扫描件、种子和推理噪声。*

## v1.1.0 — 4D 自动驾驶反事实遮挡扩展

**前车变高后，检测器要晚多久才能发现后方车辆？** MeshForge 固定相机运动和两车轨迹，分别回放原场景与前车车顶抬高 0.4 或 0.8 米的场景。每个视角以 10 Hz 输出 960 × 540 的 RGB 图、米制深度、实例 ID 和两张目标掩码，分别记录可见区域与单独渲染时的完整轮廓。

![同一时刻的低车顶与高车顶对照，附目标可见率、FCOS 命中时间线和被质检拒绝的错位样本](docs/assets/v1_1/counterfactual_4d_showcase.png)

*在这个前向视角中，目标达到可见阈值的时间和检测时间都从 1.3 秒推迟到 1.8 秒。目标显现后，检测器没有额外延迟。另一个场景中，人为注入的 24 像素偏移未通过投影检查。*

**遮挡与检测。** 66 个行程的 124 对渲染场景全部通过质检。372 对相机视角中，只有来自 11 个行程的 12 对在干预前后都出现了可见率达到 50% 的显现事件。显现时间平均推迟 **Δt_vis = +58.3 毫秒**，中位数为 0。冻结权重的 FCOS-ResNet50-FPN 在显现后的额外检测延迟为 **Δlag = +16.7 毫秒**（95% 置信区间 [0, 54.5]），这一均值变化全部来自一个事件。统计所有视角时，可见帧召回率下降 7.32 个百分点，每帧误检数增加 0.12959。

**多机扩展。** 在固定的 1,152 组渲染任务上，四机 16 卡常驻 Cycles 进程达到**每秒 15.95189 组，扩展效率 65.85%**。从 12 卡增加到 16 卡的吞吐收益很小。另一次生产运行按场景对分配任务，连同对照组共输出 18,432 组结果。

![1、4、12、16 卡固定工作量的吞吐量和效率，冷启动对照，以及按行程配对估计的显现与检测延迟](docs/assets/v1_1/scaling_and_causal_lag_4d.png)

**四组等预算训练，每组三个随机种子。** 只有三个留出测试行程出现配对显现事件，其中仅一个满足困难遮挡条件。四组在显现后 0.5 秒内的召回率均为 100%。与多样化随机替换相比，定向替换（D − C）的可见帧召回率提高 **1.37 个百分点**（95% 置信区间 [−0.60, +3.13]），每帧误检数增加 **0.07450**。这项探索性实验尚不能证明对自然影像的泛化能力或道路安全收益。

![原始回放、基础随机替换、多样化随机替换与定向替换的召回率、每帧误检数和配对区间](docs/assets/v1_1/four_arm_4d_eval.png)

**公开数据与重建方式。** 数据来自 NVIDIA 的 [PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams/tree/b405b5dea2a4e2e014d7c77d5ea5a28e77febf56)，固定版本 `b405b5dea2a4e2e014d7c77d5ea5a28e77febf56`，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。MeshForge 在隔离环境中筛选、重采样公开几何数据，统一坐标并拟合路面。**车辆和道路外观均由 MeshForge 原创程序化资产重建**，照明使用 [Poly Haven 的 Furry Clouds](https://polyhaven.com/a/furry_clouds)（CC0），未使用原始视频或激光雷达数据。

**发布检查。** 加强后的多格式防泄漏工具检查文本、二进制字符串、媒体元数据、嵌套压缩包、Parquet 和 JSON 清单，并核验嵌套授权与来源记录。`python3 scripts/sanitize_check.py --deep --since v1.0.0` 覆盖当前工作树、暂存区及新增提交。[4D 技术报告](docs/TECHNICAL_REPORT_V1_1.md)区分了此次零命中的检查范围和早期公开版本中保留的五项历史记录。

[离线复现图表](docs/benchmarks/v1_1/README.md) · [运行 4D 流程](docs/TECHNICAL_REPORT_V1_1.md#replay-the-study) · [三维技术报告](docs/TECHNICAL_REPORT_V1.md)

## v1.0.0 — 三维数据筛选、合成与评测


MeshForge 将多来源三维资产整理为可追溯的训练集。它检测网格缺陷，在 Blender 中修复几何并转移纹理，把图像掩码反投影到网格面片，再用下游模型检验不同数据处理方案的效果。同一个资产 ID 关联源文件、最终选用的网格、多视角渲染、标注和拒绝原因。

**一次四机 16 卡实测**中，系统用 **36 分 50 秒**处理了 3,048 个真实资产和 352 条生成提示。校验后的快照包含 **3,364 条去重记录**，其中 **546 条通过训练筛选**。在固定测试集上，纯真实数据的深度预测表现最好，合成数据占 15% 时检索表现最好。按难例特征定向替换训练样本后，难例子集的表现反而弱于纯真实基线。

![原始网格、无纹理重建、L1B 材质重烘焙、外观保真度及七通道渲染](docs/assets/v1/l1b_watertight_bake.png)

*图中是通过局部检查的 Objaverse 样例。重烘焙后的运动鞋仍有明显黑斑，说明整帧指标达标后仍需目视检查。[图像来源与作者](docs/benchmarks/v1/README.md)*

## 快速上手

在 POSIX 环境中使用 Python 3.10 或更高版本。第一步无需下载模型权重或安装 Blender，即可生成本地 GLB，检查执行计划，并对照源文件验证 Parquet 快照。

```sh
git clone --branch v2.1.0 https://github.com/sjmshsh/MeshForge.git
cd MeshForge
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[data]'
mkdir -p outputs/demo
python - <<'PY'
import json
from pathlib import Path
import trimesh
root = Path("outputs/demo")
trimesh.creation.icosphere(subdivisions=2).export(root / "sphere.glb")
row = {"asset_id": "sphere", "mesh_path": "sphere.glb", "license": "CC0-1.0"}
(root / "input.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
PY
meshforge plan -r configs/quickstart.yaml
meshforge stats outputs/demo/input.jsonl
meshforge lakehouse outputs/demo/lake --manifest outputs/demo/input.jsonl --verify-content
```

在同一目录用 CPU 复算两种短程配方预测和两份 4D 评测记录。预测应返回 `"valid": false`。场景规划只写初始位姿和预设轨迹，完整仿真需安装 Blender 并去掉 `--blueprint`，输出指向一个新目录。

```sh
meshforge collapse-forecast docs/benchmarks/v2_1/collapse_curves_v21.json
meshforge scene4d-gen ad_pedestrian_crosswalk_cutin --blueprint -o outputs/demo/crosswalk.json
meshforge meta-eval-4d --replay docs/benchmarks/v2_0/meta_eval_4d.json
meshforge recipe4d-eval --replay docs/benchmarks/v2_0/recipe_4d.json
```

检查输出中是否包含 `"fused": true` 和 `"rows": 1`。网格相对路径以清单所在目录为基准。渲染前将 Blender 加入 `PATH`，或用 `BLENDER_EXECUTABLE` 指向可执行文件。实验使用 Blender 4.5.18 LTS。

```sh
meshforge doctor
meshforge run -r configs/quickstart.yaml -m outputs/demo/input.jsonl --cpu
meshforge stats outputs/demo/run/report.jsonl
```

在报告中查看 `render.rgb_paths` 和 `render.contact_sheet_path`。使用 OptiX 时，将 `--cpu` 替换为 `--gpu 0`。传入 `--no-resume` 可重新执行配方。[完整配方](configs/default_recipe.yaml)还需要视觉语言模型服务和本地编码器。多机运行见[生产配置与启动指南](docs/production_v1.md)。

| 可选工作负载 | 依赖 |
| :--- | :--- |
| 修复与距离场 | `python -m pip install -e '.[repair]'`，网格处理另需 Blender |
| 标注与下游评测 | `python -m pip install -e '.[annotate]'` 和兼容的模型权重。小规模标注实验使用 Transformers 4.57.6。 |
| 合成 | 图像引导生成需要 Hunyuan3D 的 `hy3dgen`、Diffusers、ONNX Runtime 和 U²-Netp。执行生成代码需要 Linux、Bubblewrap 和 Blender。 |
| 测试与绘图 | `python -m pip install -e '.[dev,data]'`。下游测试另需 PyTorch，集成测试另需 Blender。 |

## 与相关项目的分工

| 项目 | 公开工作的重点 | MeshForge 的处理方式 |
| :--- | :--- | :--- |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | 多模态数据处理算子 | 通过 YAML 配方融合兼容的网格检测、修复和渲染步骤，单个资产只导入一次 Blender。 |
| [Objaverse++](https://arxiv.org/abs/2504.07334) | 专家属性标注与学习式质量评估，形成精选 Objaverse 子集 | 在同一资产 ID 下对照原始网格、修复候选和筛选决策。 |
| [TRELLIS](https://microsoft.github.io/TRELLIS/) | 基于结构化潜变量的文本或图像条件三维生成 | 对合成与真实网格执行共同检查，再控制训练预算比较混合比例。 |
| [MeshProcess](https://github.com/JYChen18/MeshProcess) | 面向抓取任务的网格预处理和局部点云渲染 | 重建拓扑后转移材质，重新导入 GLB 并验证渲染外观。 |

上表比较各项目的工作范围。下文的实验只比较 MeshForge 内部的数据处理方案。

## 六层架构

```mermaid
flowchart TD
    A["1 · 数据采集与溯源<br/>源文件、许可、资产与行程 ID"] --> B["2 · 几何处理<br/>L0 检测、L1A 修复、L1B 重烘焙"]
    B --> C["3 · 渲染与三维表征<br/>标定视图、距离场、轨迹与场景流"]
    C --> D["4 · 标注与筛选<br/>部件、视觉语言模型、时序校验与去重"]
    D -->|分布缺口或修复候选| E["5 · 合成与 L2 编辑<br/>Blender、Gen3D、具身与驾驶仿真"]
    E -->|生成或编辑后的网格| B
    D -->|已评分记录| F["6 · 发布与评测<br/>Parquet、按来源划分、配对评测"]
    F -. 验证集难例特征 .-> E
```

六层描述系统职责，L0、L1A、L1B 和 L2 描述修复路径。合成候选也要经过几何和质量检查。[架构文档](docs/ARCHITECTURE.md)介绍了常驻进程、重试边界，以及如何区分输入网格和实际参与渲染的网格。

## 各环节实测

### 几何与外观

在 20 个问题资产的压力测试中，重新导入的 20 个 GLB 均达到边界闭合要求，**17 个通过**外观与拓扑联合检查。原始与导出网格采用四组相同相机参数进行比较。计入未通过的样例后，平均 PSNR 为 **33.593729 dB**，平均 SSIM 为 **0.94589199**。

生产批次尝试烘焙 **352 个**资产，**351 对**具备可测视图，**341 个**导出结果水密，**298 个**通过烘焙检查，最终只有 **58 个**通过全局筛选。六视角 G-buffer 共生成 **14,742 个文件**。351 份距离场中有 17 份无符号，使用有符号监督前应检查 `is_watertight_sdf`。

### 多视角部件标注

系统从六个标定视角发射射线，将 SAM2 掩码投票给最先命中的三角面，按邻接关系聚合面片，再将部件 ID 投回图像，交给 Qwen2.5-VL 预测名称和材质。生产批次的 288 个候选中有 280 个通过轮廓检查，得到 **279 份完整层级标注**和 **1,305 个命名部件**。平均掩码一致性为 **0.6591**。构建分割时使用了同一批掩码，因此该指标只衡量一致性。

![椅子和锤子的 SAM2 掩码及部件编号，以及显微镜和遮阳伞的跨视角投影](docs/assets/v1/sam2_3d_part_seg.png)

### 合成候选与智能体编辑

SDXL-Turbo 为 Hunyuan3D-2mini 生成参考图。经减面、外观投影和表面检查，**159/224** 个候选通过局部筛选，**62/224** 个通过全局筛选。另一条路径由编程智能体根据 **128 条**提示编写 Blender 程序，视觉模型盲评后得到 **122 个**候选，最终保留 **30 个**。下图两轮行李车的支撑结构明显不同，盲评分数却相同。

![参考图、原始生成形状、净化网格和开放词汇编程生成的两轮结果](docs/assets/v1/gen3d_and_agent_pcg.png)

### Sim2Real 渲染对照

在 30 个物体的小规模实验中，SigLIP CMMD 随渲染等级逐步下降，DINOv2-FID 在 Tier 1 最低。生产实验中，最后一步使 **FID 降低、CMMD 升高**。参照图来自真实资产库的渲染结果，向实拍图像的迁移效果仍待验证。

![无光照、PBR 加环境光、再叠加相机处理的对应视图，以及两项实验的距离曲线](docs/assets/v1/sim2real_tiers_chart.png)

## 四机 16 卡生产运行

每台主机配备四张 RTX PRO 5000 72 GB 显卡，集群共启动 32 个常驻 Blender 进程。计时从首次启动几何处理到快照发布并验证完成。多个阶段并行执行，时长存在重叠，不能直接相加。

![分来源处理漏斗与 2,210.018 秒内各阶段的重叠时间线](docs/assets/v1/prod_16gpu_funnel.png)

重试恢复了九个真实资产。六个纯点云文件和一个退化表面进入隔离区。**3,041 个**成功处理的真实资产与 **346 个**生成候选合计 **3,387 条**已评分记录。排除 **23 条**重复记录后，快照保留 **3,364 条**。其中 **454 个真实资产和 92 个生成资产**通过训练筛选，另有 **2,818 条**未通过的记录供分析。

## 下游评测

每组使用 **180 个独立资产**，每个资产四个视角，每个预测头训练 **360 步 AdamW**。深度与法线解码器使用冻结的 DINOv2 特征。检索映射头使用冻结的 SigLIP 文本特征与多视角池化特征。表中为固定划分下优化随机种子 **17、42、73** 的**均值 ± 样本标准差**。T 表示文本，深度 AbsRel 为比值，法线误差单位为度，召回率单位为百分比。箭头表示更优方向。

![五组数据处理消融、等预算混合比例与两轮难例替换，误差线为三个种子的样本标准差](docs/assets/v1/downstream_ablation_mixture_flywheel.png)

### 五组数据处理方案 · 100 个测试资产

| 方案 | AbsRel ↓ | δ < 1.25 (%) ↑ | 法线 (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 原始 | 0.07701 ± 0.00770 | 97.97 ± 0.37 | 20.55 ± 0.25 | 35.00 ± 3.61 | 35.67 ± 4.62 |
| 仅筛选 | 0.06922 ± 0.00267 | 98.46 ± 0.15 | 19.42 ± 0.39 | 37.00 ± 5.57 | **40.33 ± 0.58** |
| L1A | 0.07281 ± 0.00792 | **98.71 ± 0.29** | 19.46 ± 0.11 | **45.33 ± 7.23** | **40.33 ± 2.52** |
| L1B | 0.07533 ± 0.00227 | 97.56 ± 0.79 | 21.32 ± 0.80 | 26.33 ± 1.53 | 26.67 ± 7.02 |
| 完整方案 | **0.06545 ± 0.00518** | 98.68 ± 0.12 | **19.30 ± 0.09** | 34.00 ± 9.85 | 37.00 ± 10.44 |

完整方案的平均 AbsRel 比原始组低 **15.0%**。L1A 的文本到三维检索 R@1 最高。完整方案预设合成占比为 30%，该项得分 **34.00%**，比原始组低一个百分点。

### 等预算混合比例 · 100 个测试资产

| 合成占比 | AbsRel ↓ | δ < 1.25 (%) ↑ | 法线 (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | **0.06349 ± 0.00133** | **98.83 ± 0.08** | 19.48 ± 0.09 | 42.33 ± 3.79 | 38.67 ± 5.51 |
| 15% | 0.06688 ± 0.00505 | 98.63 ± 0.12 | 19.65 ± 0.44 | **45.33 ± 4.04** | **43.33 ± 7.77** |
| 30% | 0.06545 ± 0.00518 | 98.68 ± 0.12 | 19.30 ± 0.09 | 34.00 ± 9.85 | 37.00 ± 10.44 |
| 50% | 0.06392 ± 0.00084 | 98.32 ± 0.30 | **19.15 ± 0.05** | 36.00 ± 10.00 | 31.00 ± 7.81 |

**0%** 组的两项整体深度指标最优。**15%** 组在整体和 65 个长尾查询上，双向检索的 R@1、R@5 均最优。**50%** 组的平均法线误差最低。每增加一个生成样本，就替换一个真实样本。

### 两轮难例挖掘 · 39 个符合目标特征的查询

| 方案 | AbsRel ↓ | δ < 1.25 (%) ↑ | 法线 (°) ↓ | T→3D R@1 (%) ↑ | 3D→T R@1 (%) ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 首轮真实 | **0.06453 ± 0.00266** | **98.72 ± 0.25** | 20.48 ± 0.08 | **49.57 ± 7.83** | **39.32 ± 7.83** |
| 随机替换 | 0.06756 ± 0.00270 | 98.69 ± 0.07 | **20.41 ± 0.34** | 39.32 ± 5.34 | 30.77 ± 6.78 |
| 定向替换 | 0.07107 ± 0.00513 | 98.35 ± 0.41 | 20.64 ± 0.05 | 31.62 ± 10.36 | 33.33 ± 6.78 |

验证集误差确定了三类目标特征。第二轮两组替换相同的 40 个位置，各使用 36 个图像引导生成资产和四个程序生成资产。检索候选库始终保留全部 100 个测试资产。定向替换在**七项主要指标**上的均值全部弱于首轮。相较随机替换，文本到三维 R@1 低 **7.69 ± 7.69 个百分点**，反向高 **2.56 ± 13.57 个百分点**。[技术报告](docs/TECHNICAL_REPORT_V1.md)给出了 R@5、配对差值、划分方法和失败分析。

## 实验结论与局限

- **L2 修复通过局部检查后仍需全局筛选。** 80 个候选中有 48 个得到可比较的前后评分，两个通过局部检查，最终均因朝向等问题被拒绝。
- **重烘焙组的样本构成不同。** L1B 从有纹理且有缺陷的候选中筛选。全局通过的烘焙结果只有 58 个，无法独立组成 180 个样本的实验组。仅筛选组允许加载器统一尺度和位置。
- **渲染指标结论不一致。** 改变视角后，小规模实验中相对无光照基线的 FID 收益反转。生产实验的 Tier 2 比 Tier 1 的 CMMD 高 31.15%。
- **难例挖掘未显示普遍收益。** 误差最高的特征组合仅含五个验证样本。对照组匹配了生成方法与替换位置，提示集合及面数预算仍有差异。
- **v1.0 三维评测范围有限。** 标准差只反映固定划分下的优化波动。描述及材质为模型预测，深度以归一化物体半径为单位。实验没有测量真实物理尺度或基础模型预训练收益。

## CLI 命令参考

用 `meshforge COMMAND --help` 查看默认值。`JOB` 代表[生产 YAML](docs/production_v1.md)，`R` 为配方，`M` 为 JSONL 清单。

| 命令 | 用途 |
| :--- | :--- |
| `wild4d-admit JSON` | 为片段和每条轨迹分级，保留所有原始观测。 |
| `calib-revise JSON` | 用预留相机和机动帧检验共享时钟与旋转修正。 |
| `lineage-guard JSON` | 报告跨集合候选的合并、隔离和区分结果。 |
| `collapse-forecast JSON` | 根据完整配方得分表复算秩相关和选错配方的损失。 |
| `dynamic4d-export GLB --rights JSON -o DIR` | 审计和清理嵌入式 GLB，导出多视角轨迹和场景流。 |
| `meta-eval-4d --replay JSON` | 校验证据摘要，重建缺陷与评测器矩阵，复算换序结果。 |
| `scene4d-gen ARCHETYPE -o PATH` | 运行 Bullet 和 Cycles。加 `--blueprint` 可在 CPU 上只写场景规划。 |
| `recipe4d-eval --replay JSON` | 验证数据划分及训练抽样次数，按行程复算误差变化区间。 |
| `ad-gs-audit ASSET --conventions SPEC` | 检查高斯参数。加上 `--repair-output` 可另存通过质检的修复结果。 |
| `ad-cornercase SEQUENCE FAMILY -o DIR` | 按实际尺寸放置道路难例，导出同步视图布局和占用栅格。 |
| `ad-closedloop SOURCE` | 复算配对回放统计量，或通过 `--steps` 评估实际执行的单次轨迹。 |
| `ad-worldmodel-qc SOURCE` | 检查标定、同步和运动，选用 `--rgb-index` 增加画质检查，再按行程划分数据。 |
| `sequence-ingest SOURCE OUTPUT [--download]` | 校验固定版本的 CDD 输入并筛选候选对。 |
| `sequence-render CONFIG [--node-rank N]` | 按节点渲染、质检，或用 `--merge` 合并结果。 |
| `sequence-eval SOURCE CHECKPOINT OUTPUT` | 用冻结检测器评测，或传入 `--training` 执行四组对比。 |
| `doctor [--blender-bin PATH]` | 检测依赖、设备和算子。缺少 Blender 时返回非零退出码。 |
| `plan -r R` | 检查配方，显示可融合阶段。 |
| `run -r R -m M [-o DIR]` | 运行或续跑。使用 `--cpu` 或多次指定 `--gpu ID`。 |
| `audit SOURCE [-o DIR]` | 检查网格、目录或清单。 |
| `stats M` | 汇总许可、缺陷与筛选结果。 |
| `shard-launch -r R -m M -c CLUSTER` | 分发配方分片并合并报告。 |
| `ingest MESH -o DIR` | 将 OBJ、FBX、glTF/GLB、PLY、STL 或 USD 系列格式转换为 GLB。 |
| `watertight-bake MESH -o DIR` | 执行笼体投射烘焙与外观检查。`--backend` 默认使用 OptiX。 |
| `prod-v1 JOB STAGE --node-rank N` | 各主机启动对应阶段。全部退出后，在一台主机执行 `prod-v1 JOB STAGE --merge`。 |
| `annotate-v1 JOB [--parts]` | 执行全局标注或部件标注。 |
| `synth-agent JOB [--surgery]` | 执行程序化生成或 L2 编辑。 |
| `bootstrap-3d JOB [--purify]` | 生成网格，或净化已合并的生成结果。 |
| `sim2real JOB [--evaluate]` | 分层渲染，或计算合并后的分布距离。 |
| `publish-v1 JOB` | 跨来源去重并验证本地快照。 |
| `lakehouse ROOT [--manifest M] [--verify-content]` | 可选写入记录，再校验快照。 |

上述四个推理或渲染快捷命令均支持 `--node-rank N`。用 `python -m meshforge.data.multisource_fetch --help` 查看采集参数。v1 评测采用[等预算分组接口](meshforge/eval/mixture_flywheel.py)和[冻结编码器评测模块](meshforge/eval/flywheel_v1.py)。旧版 `run_ablation` 模块保留四组实验协议。

## 导出 Hugging Face 数据集卡片

渲染示例后，指定一个**尚不存在的目录**作为输出。生产数据应先从 `accepted_records_v1.jsonl` 选出允许公开的记录，并指定对应的渲染根目录。

```sh
python -m meshforge.data.hf_export outputs/demo/run/report.jsonl outputs/demo/hf \
  --render-root outputs/demo/run --rows-per-shard 128 --preview-limit 24
```

导出目录包含内嵌视图的 `data/train-*.parquet`、数据集卡片 `README.md` 和带署名信息的 `previews.zip`。导出器跳过私有、明确拒绝、许可不支持或缺少可读视图的记录。支持 CC0-1.0 和 CC-BY-4.0，后者需要可识别的 Sketchfab 来源。只有 Fuel 链接的 GSO 记录和许可未声明的生成资产会被排除。命令只写本地文件，上传前应复核预览和使用权限。

## 复现图表

以下脚本可重绘截至 v2.0 的图表。[v2.1 图表](docs/assets/v2_1/)附有汇总数据，未发布逐条观测。

```sh
python -m pip install -e '.[dev,data]'
python scripts/generate_v1_figures.py --output-dir outputs/v1-figures
python scripts/generate_v11_figures.py --output-dir outputs/v11-figures
python scripts/generate_v12_figures.py --output-dir outputs/v12-figures
python scripts/generate_v13_figures.py --output-dir outputs/v13-figures
python scripts/generate_v14_figures.py --output-dir outputs/v14-figures
python scripts/generate_v15_figures.py --output-dir outputs/v15-figures
python scripts/generate_v20_figures.py --output-dir outputs/v20-figures
ruff check .
python -m pytest -q
python scripts/sanitize_check.py --deep --since v2.0.0
```

[公开绘图输入](docs/benchmarks/v1/README.md)包含三个种子的各项结果、汇总统计、阶段计时和选定视图，无需访问训练语料即可重绘。网格、模型权重与训练检查点需另行准备。

## 许可与引用

使用数据治理与自训练实验结果时，请注明 [v2.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.1.0) 和[各项实验列出的来源](docs/TECHNICAL_REPORT_V2_1.md)。

引用动态资产、评测器标定、物理场景或配方结果时，请注明 [v2.0.0](https://github.com/sjmshsh/MeshForge/releases/tag/v2.0.0) 和[对应数据集、作者及修改方式](docs/TECHNICAL_REPORT_V2_0.md#sources-and-changes)。

代码采用 [Apache-2.0](LICENSE)。资产和模型各自适用其许可条款。参见[模型来源、作者与修改说明](docs/benchmarks/v1/README.md#figure-credits)。

使用数据质量、配方或生成模型评测结果时，请引用 [v1.2.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.2.0) 和[技术报告](docs/TECHNICAL_REPORT_V1_2.md)。

4D 扩展请引用 [v1.1.0](https://github.com/sjmshsh/MeshForge/releases/tag/v1.1.0) 和上述 NVIDIA CDD 数据版本。三维实验沿用以下引用。

```bibtex
@software{meshforge2026,
  author  = {{MeshForge contributors}},
  title   = {{MeshForge}: 3D Data Curation, Synthesis and Evaluation},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/sjmshsh/MeshForge/releases/tag/v1.0.0}
}
```
