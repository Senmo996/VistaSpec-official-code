# paper —— 写作模板、论文用图与关键数据

本目录存放后续论文写作直接要用的内容：用户指定的写作模板、两张预实验图，以及图中数字所依据的数据和验收结果。图表与数据是从原始运行复制的定稿副本，原始运行和生成脚本仍保留在 `outputs/`、`scripts/`，链接见下文。

## 写作模板

用户于2026-11-06提供的 [ACL 双栏 LaTeX 模板](template/README.md)已归档到 `template/`。正文入口为 [main.tex](template/main.tex)，版式预览为附件自带的 [main.pdf](template/main.pdf)，配套参考文献及样式文件同目录保存。原始[写作模板.zip](template/写作模板.zip)和[导入校验清单](template/import-manifest.json)一并保留。本次仅归档，尚未填充项目正文或重新编译。

## 与 idea 的对应

idea 原图见 [../idea.jpg](../idea.jpg)。第 1 步“验证通用方法下，文本 Agent 的表现好于多模态 Agent（出发点、证明必要性）”由两张预实验图支撑：

| 图 | 论证 |
| --- | --- |
| 图 1 | 基于文本的投机解码方法（EAGLE-3、DFlash）在文本输入上的收益高于多模态输入 |
| 图 2 | 专为多模态设计的投机解码方法（HiViS）在 Agent 场景下同样存在性能损失 |

第 2 步“找出原因”由图 3、图 4 支撑；下文“原因线索”是更早的补充证据。

## 图 1：同一任务去图后，投机解码收益更高

- **文件**：[figures/fig1-pilot1-image-ablation.pdf](figures/fig1-pilot1-image-ablation.pdf)（另有 `.svg`、`.png`）；图注全文在 [data/fig1/caption.txt](data/fig1/caption.txt)。
- **设置**：Gemma 4 12B（FP32），BALROG 固定 100 题，共 1051 轮冻结请求。每轮分别送入带图和去图（文本逐字不变）两种输入，测量 AR、EAGLE-3、DFlash。
- **关键数字**：解码加速比之比 = 去图加速比 ÷ 带图加速比，95% 区间来自按任务配对、按游戏分层的 bootstrap（10000 次）。

| 口径 | EAGLE-3 | DFlash |
| --- | --- | --- |
| 全部 1048 轮（图中所用） | 1.19 [1.16, 1.22] | 1.19 [1.16, 1.22] |
| 两种条件 AR 都正常结束的 896 轮 | 1.08 [1.06, 1.09] | 1.08 [1.06, 1.09] |
| 接受长度之比（全部轮次） | 1.23 [1.19, 1.27] | 1.23 [1.19, 1.27] |

- **数据**：[data/fig1/](data/fig1/) 下有汇总指标、各条件柱高、逐任务点和绘图数据。
- **来源**：
  - 绘图运行：[../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545](../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/README.md)；
  - 测量运行：[20261030-164930-image-ablation-fixed100-c656fc](../outputs/experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/README.md) 加上 [20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3](../outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/README.md)；
  - 方案文档：[../docs/research/balrog-image-ablation.md](../docs/research/balrog-image-ablation.md)；
  - 绘图脚本：[../scripts/image_ablation/plot_image_ablation_rich.py](../scripts/image_ablation/plot_image_ablation_rich.py)。
- **验收**：[data/evidence/image-ablation-acceptance.json](data/evidence/image-ablation-acceptance.json)。从原始记录重建全部 6306 条测量并逐条校验，区间可逐位复现。

## 图 2：Agent 任务中，HiViS 的接受率随任务进度下降

- **文件**：[figures/fig2-pilot2-acceptance-progress.pdf](figures/fig2-pilot2-acceptance-progress.pdf)（另有 `.svg`、`.png`）。
- **设置**：Qwen2.5-VL-7B + HiViS（FP32）。比较 4 个基准，各 100 题：多轮 Agent 任务 BALROG、Sokoban，单轮问答 ScienceQA、AI2D。横轴是任务内投机周期的累计进度，分 20 个区间；纵轴是相对第一个区间（0–5%）的变化，统计时去掉每次回复的最后一个周期。Agent 轨迹均为失败轨迹，Qwen2.5-VL 无法完成这些任务。
- **关键数字**：最后一个区间（95–100%）相对第一个区间的变化，95% 区间来自整任务 bootstrap（5000 次）。

| 基准 | 接受率变化（百分点） | 接受长度变化（token/周期） |
| --- | --- | --- |
| BALROG | −7.9 [−9.2, −6.5] | −0.67 [−0.80, −0.53] |
| Sokoban | −18.0 [−19.9, −16.2] | −2.00 [−2.14, −1.87] |
| ScienceQA | +8.8 [+4.3, +13.9] | +1.61 [+1.25, +1.97] |
| AI2D | +12.9 [+8.3, +17.8] | +2.15 [+1.90, +2.39] |

- **数据**：[data/fig2/bins.csv](data/fig2/bins.csv)（每个基准每个区间的计数、接受率、接受长度及区间）、[data/fig2/trends.json](data/fig2/trends.json)。
- **来源**：
  - 绘图运行：[../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de](../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/README.md)，其 `run.json` 列出上游分析运行；
  - 实验文档：[../docs/research/cross-turn-cache.md](../docs/research/cross-turn-cache.md)、[../docs/research/sokoban-agent-experiment.md](../docs/research/sokoban-agent-experiment.md)；
  - 绘图脚本：[../scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py](../scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py)。
- **验收**：[data/evidence/sokoban-acceptance.json](data/evidence/sokoban-acceptance.json)。Sokoban 12540 条测量从原始记录重建，结果可复现。

## 原因线索（idea 第 2 步）

- **同样的输出，后期更难预测**：BALROG 失败轨迹中，前 8 轮与最后 8 轮里输出 token 完全相同的 441 对回复（覆盖 70 个任务）：
  - HiViS 平均接受长度 4.86 → 3.59（−26%，95% 区间 [−29%, −24%]，63/70 个任务下降）；
  - 相对 AR 的解码加速比 2.45× → 1.76×（−28%，70/70 个任务下降）；
  - 用第 9–16 轮对比最后 8 轮（568 对、72 个任务），方向一致。

  输出文本相同而接受变差，说明问题出在不断变长的多模态历史上下文，而不是生成内容本身。数据见 [data/evidence/same-output-early-vs-late.json](data/evidence/same-output-early-vs-late.json)，来源运行为 [20261103-104812-pilot2-cached-trajectory-trends-cb297b](../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/README.md)。
- **跨轮 KV 缓存不改变结论**：BALROG 上缓存开/关的 14202 条响应逐 token 一致，接受率曲线几乎重合。见 [20261103-102659-pilot2-cached-versus-uncached-851f41](../outputs/experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/README.md)。

## 图 3 和图 4：收益下降的原因（论文 2.3）

- **文件**：[figures/fig3-token-sources.pdf](figures/fig3-token-sources.pdf)、[figures/fig4-history-and-window.pdf](figures/fig4-history-and-window.pdf)（另有 `.svg`、`.png`）；正文草稿见 [drafts/preliminaries-2.3-2.4.tex](drafts/preliminaries-2.3-2.4.tex)。
- **图 3**：有图时输出中“全新内容”更多（50.5% 对 46.8%），草稿对同类 token 的命中率不受图像影响。按构成差异推算，能解释约一半的接受率差距（EAGLE-3 48%，DFlash 47%）。
- **图 4**：
  - HiViS 在完整历史下接受长度随轮次下降 18.5%，无历史时不变；
  - 只让草稿看 4k 窗口（目标不变、输出不变），BALROG 后期接受长度从 3.61 回到 4.56（前期 4.57）；
  - Sokoban 上再去掉历史图片（155/160 输出不变），后期从 2.69 回到 4.21（前期 4.16）。
- **数据**：[data/fig3/](data/fig3/) 和 [data/fig4/](data/fig4/) 下是各图对应的分析结果与绘图数据。
- **来源**：[agent-sd-cause-analysis 归档](../outputs/experiments/formal/agent-sd-cause-analysis/20261106-224509-existing-data-analyses-794263/README.md)；全部结论与来源运行见 [docs/research/agent-sd-cause-analysis.md](../docs/research/agent-sd-cause-analysis.md)。

## 目录

- [drafts/](drafts/README.md)：章节正文草稿，目前有 2.3 / 2.4。

- [template/](template/README.md)：用户指定的 LaTeX 写作模板、示例 PDF、原始压缩包及导入记录。
- [figures/](figures/README.md)：两张图的 PDF、SVG、PNG。
- [data/](data/README.md)：图中数字对应的数据（`fig1/`、`fig2/`）和验收及原因证据（`evidence/`）。

新的论文用图放入 `figures/`，命名为 `figN-<内容>`；其数据放入 `data/figN/`；并在本页登记来源运行和关键数字。
