# 方法设计：面向长程多模态 Agent 的投机解码（idea 第 3 步）

2026-11-07 建立。对应 idea 第 3 步“针对原因设计方法”。问题与证据见 [原因分析](agent-sd-cause-analysis.md)（论文 2.3 / 2.4）。本文记录方法设计的全过程：候选想法、新颖性核查、分阶段筛选、当前方案与评测协议。实验产物统一归档在 `outputs/experiments/<run_type>/agent-sd-method/`，脚本在 [scripts/method/](../../scripts/method/README.md)。

## 1. 目标与约束

- **无损**：只改草稿侧，目标模型及其上下文不变，所有输出必须与 AR 逐 token 一致。
- **针对多模态 Agent**：每个组件都要对应 2.3 中一个多模态 Agent 特有的瓶颈，并用消融证明收益来自该机制。
- **不绑定 HiViS**：用户于 2026-11-07 明确方法可以另起新架构；HiViS 只是当前可用的多模态草稿模型和实验载体。
- **数据**：直接使用现有冻结轨迹评测。Qwen 的 BALROG / Sokoban 轨迹中后期回复大多逐字重复早先回复；用户于 2026-11-07 明确不需要处理这一点，不做重复分层，也不另行生成历史。

## 2. 工作流程（参照 ScientistTwo）

借鉴 [ScientistTwo](https://arxiv.org/abs/2609.19644) 的研究流程，按项目规范落地：

1. **局限核实**：列出现有方法的局限，并用受控实验核实。本项目已由 2.3 完成。
2. **种子想法与新颖性核查**：每个想法对照 [文献调研](../surveys/multimodal-agent-speculative-decoding.md) 与检索结果判断是否已有工作；只保留有新颖性的方向。
3. **小子集筛选**：CPU 离线模拟或少量 GPU 回放，判定为“好 / 差 / 需调参”；需调参最多两轮，仍不行即淘汰。
4. **扩大验证**：通过筛选的想法在完整固定数据上做 formal 运行。
5. **消融归因**：每个组件单独去掉，确认收益来自所声称的机制，而不是通用技巧。
6. **自审**：分数核验、协议合规、方法与代码一致；对照项目 AGENTS.md 的产物与无损要求。

## 3. 已核实的局限与候选想法

| 局限（2.3） | 候选组件 | 需训练 | 多模态针对性 | 新颖性核查 |
| --- | --- | --- | --- | --- |
| 回复中的画面描述无法从文本复制 | A1 视觉检索复制：按图像相似度检索历史轮次，复制当时的回复 | 否 | 检索键是图像 | 文本检索复制已有 SuffixDecoding、PLD；视觉键未见 |
| 同上 | A2 生成记忆复制：保留各轮完整输出（含被 Agent 框架删去的思考），作为复制来源 | 否 | 弱 | SuffixDecoding 已使用历史输出的全局后缀树，**不新颖**，只作基线 |
| 长历史稀释草稿注意力 | B1 轮次感知的草稿上下文：按轮次和模态决定草稿看哪些段 | 否 | 按观察 / 回复结构剪裁 | 位置窗口已有 StreamingLLM 类草稿；无历史草稿已有 DLite；按 Agent 轮次结构剪裁未见 |
| 历史图像通过目标特征拖累草稿 | C1 视觉历史特征校正：在草稿读取目标特征前去掉过时视觉历史造成的偏移 | 免训练常数偏移，或训练极小校正器 | 直接针对“看不见的视觉历史仍影响草稿”这一多模态特有机制 | 未见 |
| 草稿缺少当前画面证据 | D1 当前观察视觉摘要：把目标对当前图像的特征压缩成少量 token 交给草稿 | 是 | 直接提供视觉证据 | 已有 ViSpec、MSD 等多模态草稿，需突出 Agent 场景差异 |

**新颖性复查（2026-11-09 检索）**：
- [AsymSpec](https://arxiv.org/abs/2608.26004)（2026-08，EMNLP 2026）：方向与我们相反，草稿读完整上下文，验证器读压缩后的上下文，在 logit 层融合两份草稿分布；不保持目标分布（有损）。它的跨模态扩展让 VL 草稿看原图、文本验证器看图像描述，不涉及多轮历史图像，也不修改草稿读取的目标特征。
- [TraceSpec](https://arxiv.org/abs/2610.41177)（2026-10/11）：研究文本智能体（网页浏览、SWE）上的投机解码，贡献是按轨迹状态分配草稿训练预算；草稿与目标看同一历史，不处理图像，不校正特征。它的基线里有 DLite（无历史草稿），对应我们的“只看当前轮”基线。
- VLM 投机解码方向：[HiViS](https://arxiv.org/abs/2509.23928) 对草稿隐藏视觉 token，并用逐步偏置残差抵消草稿自身多步起草的漂移；[ViSpec](https://arxiv.org/abs/2509.15235)、FOVEA、TIGER、[Load-Adaptive SD for VLMs](https://arxiv.org/abs/2611.01617) 都针对单轮图像的视觉证据选择，不涉及多轮 Agent 历史。
- 结论：仍未见按 Agent 轮次与模态结构剪裁草稿上下文（无损）的工作，也未见对“历史图像经目标特征传给草稿的偏移”做校正的工作；HiViS 的偏置残差校正的是草稿多步起草的漂移，对象不同，论文中需明确区分。

## 4. 筛选结果

### 4.1 复制分支（A1、A2），CPU 离线模拟

- Qwen2.5-VL-7B 失败轨迹，[筛选运行](../../outputs/experiments/debug/agent-sd-method/20261107-145354-screen-copy-sources-347d3d/summary.json)：BALROG 后期 576 条回复**全部**与某条历史回复逐字相同，Sokoban 后期 160 条中 159 条相同；前期也大多重复。复制分支在这些数据上的收益主要来自 Agent 原地打转；在不重复的前期回复上，复制单独使用低于 HiViS，与 HiViS 合并时接受长度约提高 12%；视觉键与文本键几乎无差别。
- Gemma 4 12B 成功轨迹，[筛选运行](../../outputs/experiments/debug/agent-sd-method/20261107-145832-screen-generation-memory-0836d6/summary.json)：798 条带图回复无一逐字重复历史。生成记忆复制与草稿合并后，EAGLE-3 接受长度 2.84 → 3.39，DFlash 2.54 → 3.14，周期数减少 13%–15%；视觉键与文本键无差别，原因是 BALROG 的文本观察已完整描述画面。
- **判定**：A1 视觉检索作为新颖贡献为“差”，淘汰；A2 有效但不新颖，作为强基线保留。

### 4.2 轮次感知的草稿上下文（B1），GPU 回放

**实现更正（2026-11-11）**：此前所有轮次感知上下文的测量都用注意力掩码实现，被隐藏的历史行仍在草稿缓存里，草稿每一步仍对全部历史做注意力。接受长度不受影响，但方法的草稿耗时被高估、加速比偏低。已改为裁剪实现，见 [问题解答 2.5 节](issue-diagnosis.md)：后端 `qwen-agent-rectifier-crop`、`qwen-agent-msd-crop`，Qwen3-VL 用 `draft_turn_crop`。单层草稿下裁剪与掩码逐周期等价，所以本节及之后的接受长度结论不变，只有加速比需要重测。

实现为 HiViS 后端的 `draft_turn_policy`：按 Qwen 对话模板把草稿的提示切成系统、过去观察、过去回复和当前轮，只屏蔽被丢弃段的注意力，不改动缓存与目标模型。

- [smoke](../../outputs/experiments/smoke/agent-sd-method/20261107-150550-context-policy-screen-6a8ce8/summary.json)：BALROG、Sokoban 各 1 题后期 4 轮，64/64 条完成，7 个变体全部与 AR 逐 token 一致。保留最近 2 个完整轮次时，接受长度 BALROG 3.82 → 4.65、Sokoban 2.44 → 3.85，高于最好的位置窗口 4.42 和 3.41；只保留历史观察或只看当前轮都明显变差。样本只有 2 题，且多为重复回复，仅作方向信号。
- [扩大筛选](../../outputs/experiments/debug/agent-sd-method/20261107-160835-context-policy-screen-8bbda4/summary.json)：BALROG、Sokoban 各 12 题后期 4 轮，共 960 条回复，0 失败，9 个变体全部 96/96 与 AR 逐 token 一致。

  | 草稿上下文 | BALROG 接受长度 / 解码加速 | Sokoban 接受长度 / 解码加速 |
  | --- | --- | --- |
  | 原版 HiViS | 3.63 / 1.54× | 2.78 / 1.40× |
  | 位置窗口 2k / 4k | 4.51 / 4.55，最高 1.83× | 3.29 / 2.98，最高 1.58× |
  | 最近 1 / 2 / 4 个完整轮次 | 4.59 / **4.88** / 4.81，最高 1.91× | 3.67 / **3.73** / 3.35，最高 1.72× |
  | 全部历史回复，不含观察 | 3.62 | 2.75 |
  | 全部历史观察，不含回复 | 1.42 | 1.37 |
  | 只看当前轮 | 2.35 | 1.93 |

  最近 2 轮相对原版的逐任务平均提升为 BALROG +29.8%（11/12 题提升）、Sokoban +34.9%（12/12），比最好的位置窗口分别高约 10 和 17 个百分点；每周期草稿耗时增加约 10%。只保留回复或只保留观察都无效，说明草稿需要的是最近几个**完整轮次**，而不是某一种模态的全部历史。
- **判定**：好，晋级，默认 K = 2。

### 4.3 视觉历史特征偏移（C1），GPU 强制喂入

取 Sokoban 后期请求的完整历史版与去掉历史图像版，把同一段输出强制喂给目标模型，比较草稿读取的目标特征，并离线统计草稿逐 token 的 top-1 命中率。

- [48 对筛选](../../outputs/experiments/debug/agent-sd-method/20261107-151411-feature-drift-d8aa80/summary.json)：去掉历史图像后，特征平均变化约为其范数的 33%；每个请求的平均偏移解释约 42% 的差异能量；不同请求的平均偏移方向余弦相似度平均 0.97、最低 0.89。
- 在 9 个评估任务的 36 对请求上，草稿 top-1 命中率：完整历史 72.2%，扣除 3 个校准任务算出的全局偏移 75.7%，扣除请求自身真实偏移 76.0%，去掉历史图像 81.0%。单个全局向量几乎达到逐请求校正的效果，补回约 40% 的差距；其余差距与内容相关，需要可学习的校正器。
- **判定**：好，晋级。

### 4.4 偏移校准与可学习校正器（C1 / C2）

- [校准运行](../../outputs/experiments/debug/agent-sd-method/20261107-185705-feature-offset-calibration-080c54/summary.json)：BALROG、Sokoban 各 12 个留出任务，每题 5 个轮次，共 120 个请求。这些任务与筛选和评测任务按任务严格不重叠，运行器启动时会自动检查。各请求偏移与平均方向的余弦相似度平均为 0.88（BALROG）和 0.87（Sokoban）。偏移在平均方向上的投影随历史图像数增长并逐渐放缓：BALROG 8 张时 18、60 张时 52；Sokoban 4 张时 16、30 张时 63，符合 log(1 + n) 缩放。
- [校正器训练](../../outputs/experiments/debug/agent-sd-method/20261107-194822-rectifier-rank64-852333/summary.json)：rank 64 的低秩网络，用校准得到的逐 token 特征对训练，按任务划分出 6 个验证任务。验证集上可解释的偏移能量为 **68%**，常数偏移只有 21%；分基准为 BALROG 63% 对 17%、Sokoban 72% 对 24%。训练集上为 77%，有轻微过拟合。
- 实现：常数偏移为 `sdbench/backends/agent_draft.py`，校正器为 `sdbench/backends/agent_rectifier.py`；两者都只改草稿读到的特征，推理公式与训练网络的一致性由 `tests/test_agent_rectifier.py` 检查。
- 秩扫描（同一数据与划分）：验证集解释比例 rank 16 为 59%、rank 64 为 69%、rank 256 为 73%；rank 256 训练集达 87%，过拟合更明显，暂用 rank 64。见 [rank16](../../outputs/experiments/debug/agent-sd-method/20261107-211931-rectifier-rank16-6f0e2c/summary.json)、[rank256](../../outputs/experiments/debug/agent-sd-method/20261107-211932-rectifier-rank256-090b2b/summary.json)。
- 常数偏移的解码实测，[20261107-194759-method-screen-offset-7b4e2a](../../outputs/experiments/debug/agent-sd-method/20261107-194759-method-screen-offset-7b4e2a/summary.json)：只校正生成位置时，接受长度 BALROG +3.0%、Sokoban +4.4%（各 48 轮，全部无损）；全部位置都校正反而变差。判定为“需调参”，由校正器接替；该运行在完成此变体后按计划提前停止，已完成部分见 `results/partial-comparison.json`。
- 校正器 [smoke](../../outputs/experiments/smoke/agent-sd-method/20261107-211918-method-screen-rectifier-94d312/summary.json)：BALROG、Sokoban 各 1 题后期 4 轮，40/40 完成且全部无损。接受长度 BALROG 3.81 → 4.42，与最近 2 轮叠加后 5.05，解码加速 1.67× → 2.02×；Sokoban 2.44 → 2.66，叠加后 4.29，加速 1.28× → 1.90×。两个组件可以叠加。
- [校正器扩大筛选](../../outputs/experiments/debug/agent-sd-method/20261107-215143-method-screen-rectifier-730e88/summary.json)：各 12 题后期 4 轮，480 条，0 失败，全部无损。

  | 变体 | BALROG 接受长度 / 解码加速 / 逐任务平均提升 | Sokoban 接受长度 / 解码加速 / 逐任务平均提升 |
  | --- | --- | --- |
  | 原版 HiViS | 3.63 / 1.54× / — | 2.78 / 1.39× / — |
  | 只用校正器 | 3.76 / 1.58× / +3.2%（6/12） | 2.92 / 1.44× / +5.1%（10/12） |
  | 只用最近 2 轮 | 4.88 / 1.91× / +29.8%（11/12） | 3.73 / 1.72× / +34.9%（12/12） |
  | 最近 2 轮 + 校正器 | 4.99 / 1.94× / +32.0%（11/12） | **4.37 / 1.92× / +57.3%**（12/12） |

  校正器单独使用收益有限，与轮次感知上下文组合后在视觉更重的 Sokoban 上再提高约 22 个百分点；BALROG 每张图只有约 81 个视觉 token，叠加收益很小。这与 2.3 的发现一致：Sokoban 上只缩短上下文不够，历史图像的影响需要单独去除。
- **判定**：好，晋级。方法定为“最近 2 轮 + 校正器”，超参数（K = 2、rank 64、只校正生成位置）全部在筛选任务上确定。

### 4.6 正式验证（留出任务）

[20261108-012118-method-screen-final-2616c8](../../outputs/experiments/formal/agent-sd-method/20261108-012118-method-screen-final-2616c8/summary.json)：BALROG、Sokoban 各 24 个留出任务的后期 4 轮，与筛选任务和校准任务均不重叠，超参数全部沿用筛选结果。1344/1344 条完成，0 失败，6 个变体全部 192/192 与 AR 逐 token 一致。注：该运行 `run.json` 的 purpose 文字沿用筛选模板写作“feature offset”，实际评测的是校正器，以 `variants` 字段为准。

| 变体 | BALROG 接受长度 / 解码加速 / 逐任务提升（提升任务数） | Sokoban 接受长度 / 解码加速 / 逐任务提升（提升任务数） |
| --- | --- | --- |
| 原版 HiViS | 3.62 / 1.58× / — | 2.64 / 1.34× / — |
| 位置窗口 2k | 4.70 / 1.88× / +27.8%（22/24） | 3.09 / 1.50× / +16.7%（19/24） |
| 无历史草稿（DLite 式） | 2.34 / 1.19× / −36.5%（0/24） | 1.87 / 1.08× / −29.0%（0/24） |
| 只用最近 2 轮 | 4.88 / 1.94× / +32.1%（22/24） | 3.61 / 1.67× / +35.9%（23/24） |
| 只用校正器 | 3.65 / 1.58× / +1.0%（10/24） | 2.79 / 1.39× / +5.9%（15/24） |
| **完整方法** | **5.01 / 1.97× / +35.7%**（22/24） | **4.13 / 1.84× / +55.4%**（24/24） |

结论与筛选一致：完整方法在两个基准上都最好；校正器单独作用小，但与轮次感知上下文组合后，在视觉更重的 Sokoban 上多带来约 20 个百分点；不读历史的草稿明显变差。

### 4.7 组件的多模态针对性（2026-11-08 完成）

用户指出轮次感知上下文本身与模态无关。据此安排两项工作：

1. **等长对照**：把历史图像换成同尺寸纯灰图，长度和位置不变，只去掉视觉内容，检验校正器去除的偏移是否来自图像内容而非上下文长度。第一次运行因与另一任务抢占同一组 GPU 而 OOM，已在 GPU 2、3 重跑：[20261108-094542-blank-image-control-b801ad](../../outputs/experiments/debug/agent-sd-method/20261108-094542-blank-image-control-b801ad/summary.json)。
   **结果**（筛选任务后段各 32 个请求，与校正器校准任务不重叠）：

   | | BALROG | Sokoban |
|---|---|---|
   | 偏移能量中内容部分 A−C 占比 | 72% | 49% |
   | 偏移能量中长度部分 C−B 占比 | 18% | 38% |
   | 草稿 top-1：真实历史图 A / 灰图 C / 去掉历史图 B | 84.6% / 84.4% / 85.5% | 72.4% / 71.4% / 80.9% |
   | 校正器解释的总偏移 / 内容部分 | 60% / 41% | 79% / 8% |

   结论：内容在特征偏移能量中占多数，但真正降低草稿准确率的是历史中图像 token 的存在：Sokoban 中灰图与真实图造成的下降几乎相同。校正器去除的主要也是这部分（Sokoban 中对内容部分只解释 8%）。因此校正器针对的是“历史中插入的图像 token 改变后续文本特征”这一多模态历史特有的结构效应，而不是图像内容；论文中不能写成“去除视觉内容带来的偏移”。
2. **按视觉检索补充历史轮次**：在最近 2 轮之外，再保留 1 个与当前画面最相似的历史轮次，以按文本观察检索为对照；用户要求有小幅提升即可。实现为 `sdbench/backends/agent_select.py`，已于 11-11 随淘汰方案删除，见 git 6e75218，smoke：[20261108-095048-method-screen-select-a30061](../../outputs/experiments/smoke/agent-sd-method/20261108-095048-method-screen-select-a30061/summary.json)。debug 筛选（筛选任务后段，BALROG 48 个、Sokoban 48 个请求）：[20261108-104249-method-screen-select-47e6bc](../../outputs/experiments/debug/agent-sd-method/20261108-104249-method-screen-select-47e6bc/summary.json)。
   - 该运行的 AR worker 在第 5 个请求时出现 CUDA unspecified launch failure，之后 worker 的 CUDA 上下文失效，其余 92 个 AR 请求全部失败；草稿变体不受影响，接受长度照常比较，但没有加速比。同一组 GPU（0、1）此前多次运行均无此错误，属于偶发故障。已修改 `run_method_screen.py` 与 `rollout_agent.py`：遇到 CUDA 错误或 worker 丢失时重启 worker 并重试该请求（轨迹则从第 0 轮重放该回合），每个变体最多重启 2 次、每条轨迹 lane 最多 3 次，重启的日志与原始结果另存为 `.restartN` 文件；汇总时接受长度只要求所有草稿变体齐全，加速比只在同时有 AR 的请求上计算并记录条数。重新汇总：[comparison-drafters.json](../../outputs/experiments/debug/agent-sd-method/20261108-104249-method-screen-select-47e6bc/results/comparison-drafters.json)。
   - **结果**（接受长度，各 12 个筛选任务、48 个请求；所有变体都含校正器）：

     | | HiViS | 最近 2 轮 | + 按画面检索 1 轮 | + 按文本检索 1 轮 |
     |---|---|---|---|---|
     | BALROG | 3.63 | 4.99 | 4.99 | 4.99 |
     | Sokoban | 2.78 | 4.37 | 4.25 | 4.25 |

     两种检索在 96 个请求中有 88 个选中同一历史轮次，多为刚滑出最近窗口的那一轮：轨迹后段反复回到几乎相同的状态，最相似的历史轮次与已保留的最近 2 轮内容重复。逐请求看，BALROG 42/48 不变、升降各 3；Sokoban 31/48 不变、15 降 2 升。
   - **结论**：检索不带来提升（BALROG 持平，Sokoban 降 2.7%），淘汰；方法保持“最近 2 轮 + 校正器”。组件的多模态针对性由 1 的等长对照支撑：校正器去除的是历史中图像 token 的存在造成的特征偏移。

### 4.8 扩展正式实验的范围（用户 2026-11-08 确定）

- **模型**：Qwen2.5-VL-7B 再加 ViSpec、MSD 两种多模态草稿（校正器只依赖目标模型，可直接复用）；新增 Qwen3-VL-8B 配社区 EAGLE-3 草稿（AQ-MedAI 版本用 ALLaVA-4V 多模态数据训练，taobao-mnn 版本备选）。LLaVA 系列上下文只有 4k，不适用；Qwen3.5 的混合线性注意力难以在树形验证中回滚，未采用。
- **benchmark**：新增 BALROG 的 Crafter，以及离线的手机 GUI 数据集 GUI-Odyssey。后者平均 15.4 步，但长尾充足（≥ 30 步 298 条、≥ 40 步 52 条），且每张截图约 330 个视觉 token，30 步时上下文已与 BALROG、Sokoban 后期相当；只取 ≥ 30 步的轨迹，在后段测量。全部数据下载后离线实验。
- 下载运行：[20261108-093941-fetch-models-and-gui-data-a3ca3a](../../outputs/experiments/debug/agent-sd-method/20261108-093941-fetch-models-and-gui-data-a3ca3a/summary.json)；第一次因启动器设置了离线模式而立即失败，已记录。
- 下载第二次失败：hf-mirror 把草稿权重重定向到 HF 的 xet 存储，单连接约 0.27 MB/s（直连与代理相同）且中途断开，留下残缺文件。已改为 32 段字节区间并行下载，已校验文件跳过：[20261108-103138-fetch-models-and-gui-data-bd95f2](../../outputs/experiments/debug/agent-sd-method/20261108-103138-fetch-models-and-gui-data-bd95f2/summary.json)。
- **Qwen3-VL 的接入方式**（用户要求不用 DeepSpec，与其他模型同一框架）：后端 `qwen3vl-eagle3` 复用 Qwen2.5 实验的树形解码循环、接受规则、周期记录与 AR 基线，树 59/5/10，FP32，按 token 核对无损。目标前向为项目内逐层实现，CPU 单测确认与 Hugging Face 原生前向逐位一致；EAGLE-3 草稿使用目标的三维 mRoPE 位置，读取 HF 隐状态第 2、18、33 层（DeepStack 叠加前，与训练所用 transformers 4.57.1 的约定一致）。社区草稿未写明特征层，smoke 中用 `qwen3vl-diag` 变体集比较层号与图像行置零，以接受长度判定。
- **Qwen3-VL 接入的 smoke 与诊断**（日志 `outputs/logs/profile/debug/20261108-qwen3vl-eagle3-*.log`）：
  - 第一次 smoke 中 worker 无法加载（transformers 5 的 `device_map` 需要 accelerate），第二次元数据未通过 JSON 校验，均已修复。第三次 [20261108-112632](../../outputs/experiments/smoke/agent-sd-method/20261108-112632-method-screen-qwen3vl-diag-d10142/summary.json) 中 AR 全部正常，但 EAGLE-3 在 warmup 之后的长请求 prefill 中报 CUDA unspecified launch failure；该错误只在先处理过其他请求时出现，同步执行（`CUDA_LAUNCH_BLOCKING=1`）时消失，判定为异步跨卡拷贝的竞争，改为每次跨卡拷贝后同步两卡后消失。第四次 [20261108-114742](../../outputs/experiments/smoke/agent-sd-method/20261108-114742-method-screen-qwen3vl-diag-c5da41/summary.json) 32/32 完成，24 个 EAGLE-3 输出全部与 AR 一致。
  - 特征层：在不重复的早期轮次上，读取第 2、18、33 层时接受长度 3.20，高于第 1/17/32 层（3.15）和第 3/19/34 层（2.78）；图像行置零为 3.18。沿用第 2、18、33 层、不置零。
  - 速度：朴素 FP32 注意力下，1.4 万 token 上下文验证 59 节点树需 202 ms，AR 单步 65 ms，其中约 120 ms 花在注意力上。（作为对照，MMSpec 的 Qwen2.5 实现中同一请求验证 210 ms、AR 单步 111 ms：验证同样慢，只是其 AR 基线更慢。）改为多查询时用 PyTorch 内存高效 SDPA（FP32，强制该内核）、单查询保留矩阵乘实现后，在 12 个不重复请求上 59/5/10 树接受 3.86、解码加速 2.03×，30/4/8 为 3.32、2.10×，16/4/4 为 3.01、2.04×，全部与 AR 一致。树形差别不大，保持各模型统一的 59/5/10。
- **MSD 的移植**：原 MSD 适配器一次性 prefill 并一次编码所有图片，草稿首轮也整段 eager 计算，1.5–2 万 token 时显存不足。新后端 `qwen-agent-msd`（`sdbench/backends/agent_msd.py`）沿用 MSD 的草稿、树和验证，只做三处有界化：目标分块 prefill、逐图视觉编码、按图像 span 对齐的草稿分块 prefill（MSD 只在块内含 `<|vision_start|>` 时才把图像行当作图像处理）。两个组件的语义与 HiViS 相同；校正器只依赖目标模型，直接复用 Qwen2.5 的校正器。筛选变体集 `msd`。ViSpec 的上下文上限为 8192，需另做长上下文改造，暂缓。smoke [20261108-142930-method-screen-msd-d48aac](../../outputs/experiments/smoke/agent-sd-method/20261108-142930-method-screen-msd-d48aac/summary.json)：40/40 完成，32 个 MSD 输出全部与 AR 一致。仅 1 个任务、4 个请求，数值只作参考：原版 MSD 接受长度 BALROG 2.25、Sokoban 1.69（Sokoban 解码加速 0.96×，比 HiViS 弱得多）；最近 2 轮 + 校正器为 2.42、3.20。
- **同策略轨迹**：`scripts/method/rollout_agent.py` 让 Qwen3-VL 在 BALROG（Qwen2.5 队列的同一批任务，按原顺序）和 Sokoban 上各跑 60 个任务的闭环（BF16 AR，每卡一路），smoke 通过后正式运行：[BALROG](../../outputs/experiments/formal/agent-sd-method/20261108-125608-rollout-qwen3vl-balrog-b8dd1f/summary.json)、[Sokoban](../../outputs/experiments/formal/agent-sd-method/20261108-125609-rollout-qwen3vl-sokoban-da0fca/summary.json)。前 12 个可用任务用于筛选，随后 24 个用于正式评测，再往后的任务用于 Qwen3-VL 校正器的校准。Crafter 将对两个模型都用该脚本生成（Qwen2.5 复用其原有的 FP32 跨轮缓存设置）。
- **Qwen3-VL 的 BALROG 可用任务不足**：BALROG 的测量轮次为第 56–62 轮，只有跑满 64 轮的回合可用。前 35 个回合中 11 个提前成功（3–8 轮）、2 个在第 1 轮复读到 8192 token 后终止，只有 22 个可用，60 个任务预计约 38 个，少于所需的 48 个（筛选 12、正式 24、校准 12）。前 60 个任务最终 36 个跑满 64 轮；18:14 用 `rollout_agent.py extend` 在同一运行目录中续跑同一队列的第 61–100 个任务（队列共 100 个，新 LAUNCH_ID 20261108-181451-e2f4dd）。run.json 的 `config_changes` 记录了与首次启动相比改动过的源码（含 `qwen3vl_eagle3.py` 等后端文件），后 40 个任务的轨迹由改动后的代码生成；轨迹只作为回放历史，测速在冻结请求上以 FP32 重新生成，不受影响。续跑于 21:25 完成：100 个回合中 59 个跑满 64 轮（48 个环境步数上限、11 个轮数上限），35 个提前成功，6 个复读到 token 上限。导出 [outputs/data/balrog-qwen3vl/20261108-125608-rollout-qwen3vl-balrog-b8dd1f](../../outputs/data/balrog-qwen3vl/20261108-125608-rollout-qwen3vl-balrog-b8dd1f/manifest.json) 有 59 个可用任务，各任务导出轮数与回合轮数一致。（第一次导出时，过滤原始结果文件的条件误排除了文件名带启动标识的续跑结果，只得到 36 个可用任务；修正后删除该错误导出并重新导出。）Sokoban 的测量轮次为第 28–31 轮，回合都跑满 64 轮，不受影响。Sokoban 轨迹于 2026-11-09 06:29 完成：60 个回合全部跑满 64 轮（45 个环境步数上限、15 个轮数上限），无成功回合，已导出 [outputs/data/sokoban-qwen3vl/20261108-125609-rollout-qwen3vl-sokoban-da0fca](../../outputs/data/sokoban-qwen3vl/20261108-125609-rollout-qwen3vl-sokoban-da0fca/manifest.json)。
- **Qwen3-VL 上的多模态投机解码现状（2026-11-09 检索）**：Qwen 官方没有发布专用草稿。可用或已发表的有：社区 EAGLE-3 头（本项目所用 AQ-MedAI、taobao-mnn；SpecForge 支持 Qwen3-VL 的 EAGLE-3 训练，SGLang 有 EAGLE3-VL 配置）；GLANCE（arXiv 2609.00355，读目标已融合视觉语言特征的块扩散草稿，主目标 Qwen3-VL-8B，代码 github.com/js-lee-AI/GLANCE，草稿权重尚未发布，只评测单图任务、最多 256 个新 token）；TIGER（arXiv 2607.11131，Qwen3-VL-4B 作独立草稿模型，按文本状态稀疏选取视觉 token 并用接受长度做强化学习，代码随投稿、无公开链接）；综述 2608.20743 自训了 Qwen3-VL-8B 的 DFlash 式草稿（未发布），并报告 EAGLE-3 在 SGLang 上对 Qwen3-VL 不加速。三者都没有多轮 Agent 或长历史评测。开源情况（2026-11-09 经 GitHub API、Hugging Face API 核对）：Qwen3-VL 的 EAGLE-3 头有多家公开权重（AQ-MedAI 8B 与 235B，MIT；taobao-mnn 2B/4B/8B；AngelSlim 2B/4B/30B-A3B；RedHatAI 235B 等）；SpecForge（MIT）可训练 EAGLE-3，但 configs 中多模态只有 Qwen2.5-VL 7B/32B；GLANCE 代码已开源（MIT，含推理与实验代码，块头依赖 z-lab 的 dflash 包），README 与 HF 上均无草稿权重；DREAM-R 代码已开源（Yunhai-Hu/DREAM-R），是推理链级的投机推理，不是 token 级草稿；TIGER 与综述的 Qwen3-VL 草稿未公开。Qwen2.5-VL 上 MSD（代码 Lyn-Lucy/MSD）、ViSpec（Apache-2.0）、HiViS 的权重本项目均已下载使用。可能的补充基线：GLANCE 权重发布后加入；Qwen3-VL-2B 作独立草稿（只适用轮次感知上下文，不适用校正器）。
- 现有 BALROG、Sokoban 冻结历史中的回复由 Qwen2.5-VL 生成，对 Qwen3-VL 是离策略的，因此按上条重新生成。GUI-Odyssey 历史动作为人工标注，对所有模型相同。

## 5. 当前方案

方法 ReTurn 由三个只作用于草稿的组件构成，都不改变目标模型、目标上下文和验证，因此输出与 AR 逐 token 一致。依据见 [issue-diagnosis.md](issue-diagnosis.md) 3.5–3.9 节。

- **适用范围**（用户 2026-11-11 确定）：读取目标模型特征的草稿头。本文覆盖 Qwen2.5-VL 上的 HiViS、MSD，以及 Qwen3-VL 上的 EAGLE-3（taobao-mnn）。三个组件对每个草稿用同一规则、同一训练配方。
- **实现**：Qwen2.5-VL 上为 [agent_return.py](../../sdbench/backends/agent_return.py)；Qwen3-VL 上为 [qwen3vl_return.py](../../sdbench/backends/qwen3vl_return.py)。
- **论文报告方式**（用户 2026-11-11）：主表每个草稿只列原版与“+ReTurn 完整方法”；组件拆分放消融或附录。校正器消融只与旧校正器比较，突出视觉门控的作用。

1. **C1 轮次感知的草稿上下文**（对应“长历史稀释草稿注意力”）。
   - 草稿只读系统提示、最近 K = 2 个完整轮次（观察与回复）和当前轮。
   - 与按位置开窗相比，它不会把轮次从中间切断。与无历史草稿（DLite 式）相比，它保留了最近的观察与回复。
   - 实现上直接裁掉隐藏行，而不是加注意力掩码（[agent_crop.py](../../sdbench/backends/agent_crop.py)）。单层草稿下两者给出相同的树（命题 2），但裁剪后草稿耗时不再随历史增长。
2. **C2 视觉位置压缩**（对应“历史图像通过占用的位置拖累草稿”）。
   - 灰图对照表明，历史图像的损害主要来自长度和位置，而非像素内容。
   - 多模态草稿（HiViS）剪掉图像行时保留原位置，每张历史图像都在草稿的旋转位置中留下几百个位置的空洞；C1 裁掉旧轮次又多出一段空洞。草稿只在连续位置上训练过。
   - **统一规则**：草稿看到的每一行，取“草稿看不到的行从未出现在序列中”时它应有的位置，用草稿自己的位置编码方式。不需要训练。
     - HiViS（只保留文本行）：0..n−1 连续编号。
     - MSD（位置取缓存槽位）：保留行的槽位本身就是连续编号。
     - Qwen3-VL EAGLE-3（三维 mRoPE，保留图像行）：每段连续保留行在三个轴上整体平移，接在上一段的最大位置之后；图像内部的 (t, h, w) 布局不变。生成行和树节点沿用最后一段的平移量。这正是目标模型对裁剪后序列计算的 mRoPE 位置，单测逐位核对（[test_qwen3vl_return.py](../../tests/test_qwen3vl_return.py)）。
   - **离线结果**（最近 2 轮，草稿 top-1）：
     - HiViS：4 个基准提升 1.1–2.9 点（3.8 节）。
     - Qwen3-VL：Crafter +6.75、Sokoban +1.85、BALROG +0.27 点，通过预定规则（debug 运行 d27f14）。
   - **解码检查**（debug，2026-11-11 23:07 结束，均通过）：判定规则事先写在各自 run.json：按整轨迹加权平均接受长度，每个基准下降不超过 2% 且输出与 AR 一致即保留 C2；只在提升至少 2% 的基准上称其有帮助。两次各 72 次对比全部与 AR 一致。
     - [024a2a](../../outputs/experiments/debug/agent-sd-method/20261111-215642-method-screen-msd-compact-check-024a2a/summary.json) MSD：BALROG 3.23 → 4.31（+33.4%），Crafter 2.89 → 3.66（+26.5%），Sokoban 2.71 → 3.02（+11.6%）；解码加速 1.78× → 2.26×、1.61× → 1.95×、1.44× → 1.62×；9 个任务全部提升。
     - [7eb1e9](../../outputs/experiments/debug/agent-sd-method/20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9/summary.json) Qwen3-VL：BALROG 5.28 → 5.28（0.0%，12 个请求中 11 个逐周期相同），Crafter 4.38 → 4.93（+12.6%），Sokoban 4.39 → 5.09（+15.9%）；解码加速 2.38× → 2.39×、1.65× → 1.84×、1.60× → 1.83×。
     - **结论**：C2 在三个草稿上都保留，ReTurn 只有一条位置规则。
   - 此前 smoke 7cd941 中“MSD 加压缩接受长度下降”的结论作废：下降来自后端 bug（后续周期的树行位置没有减去裁剪量），已修复，由 024a2a 重测，压缩在三个基准上都提升了接受长度。
3. **C3 视觉条件校正器**（对应“看不见的历史图像仍通过目标特征影响草稿”，用户 2026-11-11 选方案 B）。
   - 门控信号：目标模型最后一个提示行对草稿看不到的历史图像 token 和文本 token 的注意力质量，逐层取值。
   - 校正：h' = h − [U (g ⊙ V LayerNorm(h)) + g0 · c]，其中 g = sigmoid(W z + b)，z 为上述信号标准化后的对数。
   - 训练：冻结草稿，在方法的草稿上下文下最小化目标下一 token 的交叉熵（[train_visual_rectifier.py](../../scripts/method/train_visual_rectifier.py)）。
   - 每个草稿只有一组参数，不用基准编号。图像有帮助时可以学到不校正。
   - **正式方法用视觉门控**（用户 2026-11-11 决定）。常数门控不进入任何报告。
   - 消融只与旧校正器比较：旧校正器按基准缩放、回归“去图特征”（`agent_rectifier.py`，Qwen2.5 为 68f179，Qwen3-VL 为 7b2d8c）。
   - Qwen2.5 HiViS 的结果（运行 415752）：验证集草稿 top-1 宏平均，不校正 92.8，旧校正器 94.4，视觉门控 98.6。
   - Qwen3-VL taobao-mnn 的结果（运行 b0a805，数据 1f0b58）：不校正 94.2，旧校正器 7b2d8c 93.9，视觉门控 94.6（BALROG 持平，Crafter +0.4，Sokoban +0.8）。比不校正高 0.40 点，低于事先写定的 1.0 点线；**用户 2026-11-12 决定“有提升就采用”，C3 用于 Qwen3-VL**，三个草稿的完整方法都是 C1+C2+C3。正式主表 e0cf2a（只有 C1+C2）因此中止，bee47d 复用其已测行重启。
   - MSD 的结果（运行 d02b6b，数据 2f9a47）：不校正 92.4，旧校正器 68f179 91.6，视觉门控 98.8，采纳。
   - **待排查（2026-11-12）**：HiViS 的 Crafter 正式主表 e28c5d 中，完整方法（C1+C2+C3）接受长度 4.36，低于 C1+C2 的 4.64（−6%），24 个任务中 18 个变差，每周期草稿耗时不变。离线 top-1 的提升没有转化为解码收益；BALROG、Sokoban、OSWorld 的同一对比随主表陆续给出。解码日志显示 C3 使第 1 层条件接受率 0.992→0.999、第 2 层持平，第 3 层 0.931→0.820。离线诊断（debug 941b8e，验证集贪心链）复现此现象：校正历史行后第 3–6 层条件 top-1 下降（宏平均第 4 层 −2.0，Crafter 第 4 层 83.9→79.1），原因是校正器只用第 1 层预测训练，而更深层读取的是草稿自身的输出特征；再校正草稿输出则更差。修复（用户 11-12 同意试训）：多深度训练目标，沿草稿链展开，第 1..6 层的损失一起训练，历史行校正、草稿输出不校正，与解码一致（`train_visual_rectifier.py --depth 6`，正式 070f36，smoke 787e86）。离线（debug 6efe8e）每一层都高于不校正：条件 top-1 宏平均第 1..6 层 98.1/97.6/96.4/95.9/94.9/94.5，对比 92.8/86.7/85.2/84.0/82.2/81.5；贪心链长 3.76→5.17（旧 C3 4.02），Crafter 3.46→5.06。HiViS 的 C3 自 BALROG/Sokoban 主表起改用 070f36；解码验收（完整方法接受长度高于 C1+C2）待主表给出；Crafter、OSWorld 的完整方法行需用 070f36 补测；用户 11-12 要求三个草稿统一改用多深度目标：`rectifier_drafters.py` 为 MSD、Qwen3-VL 增加链式评估（Qwen3-VL 训练改用只加载草稿与词嵌入的单卡探针 `Qwen3DraftProbe`），判定规则 DECISION_CHAIN 在脚本内计算。MSD smoke cb11b8 通过（复现 d02b6b 第 1 层 92.4/98.8；贪心链长不校正 2.80、旧 C3 3.32、一轮后 4.08），正式 ffaf50 训练中；Qwen3-VL 待 GPU 4 空出后训练。OSWorld 主表 6d2cea 于 14:22 停止，以 070f36 重启为 8b2085（复用已测行）。
   - MSD 与 Qwen3-VL 用同一配方训练：MSD 作用于草稿融合前的目标末层特征，Qwen3-VL 作用于草稿 fc 输出，都只校正生成行（[rectifier_drafters.py](../../scripts/method/rectifier_drafters.py)）。草稿上下文与解码一致：最近 2 轮、裁剪，位置用 C2 解码检查通过后的方案。
   - 推理端：HiViS 与 MSD 共用 `agent_return.py` 中同一实现（`VisualRectifierMixin`），Qwen3-VL 在 `qwen3vl_return.py`。加载时核对校正器文件的草稿、位置方案和变体，常数门控不再接受。MSD 的筛选变体为 `msd-return-check`（C1+C2 与完整方法），主表 `main-return` 中 MSD 只列原版与完整方法 `msd_return`，校正器由 `--msd-visual-rectifier` 指定。

### 5.1 形式化与理论依据（论文第 3 节与附录 A）

用户 2026-11-09 要求：即插即用与训练简单作为卖点，数学论证必须严谨。论文中的陈述分为两类：严格证明的命题，以及依赖假设、由实验支撑的部分。证明见 [paper/drafts/appendix-a-proofs.tex](../../paper/drafts/appendix-a-proofs.tex)。

| 陈述 | 类型 | 前提 | 支撑 |
|---|---|---|---|
| 命题 1：任何草稿（包括被掩码或特征被改写的草稿），贪心树验证都输出目标模型的贪心结果 | 严格证明 | 树注意力与顺序解码在精确算术下一致 | 每个实验逐 token 与 AR 比对 |
| 链式草稿每周期期望提交 token 数为 1 + Σ_k Π_{j≤k} α_j，随每步一致率单调增 | 严格（标准结论） | 链式草稿 | 用作优化目标的依据，不声称树形草稿的同等结论 |
| 命题 2（11-12 改）：单层草稿加 C1 裁剪与 C2 位置压缩，输出等于只含保留行的短请求上的输出（目标特征相同时）；不压缩时裁剪等价于掩码 | 严格证明 | 草稿只有一层（HiViS、MSD、EAGLE-3 均为 1 层，已核对）；压缩后的位置等于短请求的位置（Qwen3-VL mRoPE 由单测逐位核对） | — |
| 引理 1：注意力输出与相关位置读出的偏差为 (1 − m_C)‖o_R − o_{C∖R}‖；缩小上下文且包含 R 时相关质量不减；无关分数有下界时 m_C 随上下文增长趋于 0 | 严格证明 | 单个注意力头；R 为预测所需位置 | “R ⊆ C_K”是经验假设：只看当前轮的草稿明显变差（R 不在其中），K = 2 在筛选任务上最好 |
| 命题 3（11-12 改）：若 2L‖δ − r‖ < γ，校正后草稿的 top-1 与读 h̄ 时相同；不保持的概率 ≤ Pr[γ ≤ τ] + 4L²E‖δ − r‖²/τ² | 严格证明（局部） | 草稿 logits 对当前位置特征 L-Lipschitz，其余输入固定；L 不估计 | C3 不回归 δ，而是通过冻结草稿以交叉熵训练；命题只说明特征校正为何能恢复预测 |
| 误差分解：草稿与目标不一致的概率 ≤ 读 h̄ 时的误差 + 命题 3 的概率 | 严格（并集界） | — | Sokoban 灰图对照：读 h̄ 80.9%，读 h 72.4%，差距落在校正器针对的一项 |
| （11-12 删除）常数偏移是旧校正器特例的陈述 | — | 旧校正器已被 C3 取代 | — |
| 历史图像注意力质量随图像数凹增长 | 动机推导，非定理 | 单头、分数近似为两档常数 | 11-12 起只作为 C3 直接读取各层注意力质量（而非 n 的固定函数）的动机 |
| C3 代价约为草稿层乘加的 0.2%，约 0.47M 参数；门控信号为预填充时每层一行查询的注意力，约占预填充注意力的 1/N | 计算 | HiViS/MSD：d = 3584、中间层 18944、秩 64 | — |

待补的验证实验（GPU 空出后运行，均为 debug 分析）：

1. 命题 3 的直接检验：在留出的校准对上，比较草稿读 h、h − r、h − 常数偏移时与读 h̄ 时 top-1 一致的比例，看一致率是否随 η 提高。
2. 引理 1 的直接检验：测量草稿在完整上下文与 C_K 下对最近 K 轮的注意力质量，确认稀释随轮次增加。

**新颖性**：现有多模态 SD（MSD、ViSpec、HiViS 等）针对单轮图文生成，处理的是视觉 token 冗余；现有 Agent SD（DLite、SuffixDecoding、AgentSpec 等）只处理文本工作负载。本方法首次针对“多轮交互中不断累积的视觉历史”设计草稿侧机制，并揭示和利用了一个此前未被报告的现象：草稿即使看不到图像，历史图像仍通过目标特征的系统性偏移损害草稿，而这种偏移可以被一个很小的校正器在无损前提下去除。

**尚未覆盖**：视觉内容瓶颈（2.3.1）。视觉检索复制与视觉词表先验两个免训练候选都已淘汰，需要训练草稿读取当前观察的视觉摘要（D1），留作后续工作；论文 2.4 中“视觉依据”这一方向需要据此调整表述或补充训练实验。

## 6. 评测协议

- **数据**：Qwen + HiViS 的 BALROG / Sokoban 冻结长轨迹。三类任务严格不重叠：校正器校准与训练任务（BALROG 第 40–51 题、Sokoban 第 40 题之后的 12 题）、筛选与调参任务（各基准前 12 题）、正式评测任务（其余任务）。运行器启动时自动检查与校准任务不重叠。
- **基线**：AR、原版 HiViS、按位置开窗（2k）、无历史草稿（只看当前轮，DLite 式）。
- **消融**（只在主配置上）：C1、C1+C2、C1+C2+C3；校正器只与旧校正器比较（用户 2026-11-11），K 的取值。主表每个草稿只列原版与完整方法。
- **指标**：接受长度、解码加速比、每周期草稿耗时；逐任务配对的相对变化与提升任务数；只纳入 formal 运行。
- **无损检查**：每个变体与 AR 逐 token 比较。
- **主表口径：整条轨迹平均（用户 2026-11-09 确定）**。冻结轨迹的每一轮都是独立请求，投机解码无损，所以回放第 t 轮与从头运行到第 t 轮得到同一请求。主表报告整条轨迹上的平均投机性能，而不是只报后期轮次。做法：每条长 T 轮的轨迹把第 0 至 T−1 轮均分为 8 段，测每段的中点轮（T = 64 时为第 4、12、…、60 轮），每个测量轮代表 T/8 轮；接受长度与解码加速比都按这个权重对已测轮次求加权和，估计整条轨迹的总量（加速比 = 加权 AR 解码时间之和 ÷ 加权方法解码时间之和）。中点抽样对随轮次线性变化的量无偏，任务与原后期正式运行完全相同。GUI-Odyssey 的最后一步是 COMPLETE/IMPOSSIBLE，没有冻结请求，轨迹取第 0 至 L−2 步；每一步的请求由该回合最后一个冻结请求截取，与原冻结请求逐字节核对一致。主表变体集 `main`：AR、HiViS、HiViS + 本方法（最近 2 轮 + 校正器 4a8041）、MSD、MSD + 本方法；MSD 的相对变化以原版 MSD 为基线。同一批数据按轮次分组，画出加速随历史变长的曲线。
- **后期轮次的角色**：原后期正式运行（012118：BALROG、Sokoban 第 56–62 / 28–31 轮）保留为长历史下的组件消融，消融只在这一主配置上做；Crafter、GUI-Odyssey 的后期消融运行 008813 在完成 AR、HiViS、2k 窗口与大部分“只看当前轮”后手动停止（[summary](../../outputs/experiments/formal/agent-sd-method/20261109-040321-method-screen-final-008813/summary.json)，749 条全部无损），已测行在整轨迹运行中按复用规则复用。
- **整轨迹运行安排**：smoke [20261109-154513-method-screen-main-c60ca9](../../outputs/experiments/smoke/agent-sd-method/20261109-154513-method-screen-main-c60ca9/summary.json)（四个基准各 1 个筛选任务、每条轨迹 2 个抽样轮，5 个变体，GPU 0-1）：40/40 完成，0 失败，全部与 AR 一致，约 25 分钟。只有 2 轮，数值只作方向参考：接受长度 HiViS → +本方法 BALROG 5.19 → 4.91、Sokoban 3.10 → 4.55、Crafter 2.75 → 4.00、GUI-Odyssey 2.11 → 1.55；MSD → +本方法 2.33 → 2.71、1.73 → 3.20、1.65 → 2.60、0.87 → 1.00。GUI-Odyssey 与 BALROG 上 HiViS + 本方法低于原版，正式结果出来后需逐轮检查（样本过少，不据此改方法）。正式运行拆成两个：Crafter + GUI-Odyssey [20261109-161124-method-screen-main-13008f](../../outputs/experiments/formal/agent-sd-method/20261109-161124-method-screen-main-13008f/summary.json)（GPU 0-1，16:11 启动，1920 条中复用 96 条）；BALROG + Sokoban 在 EAGLE-3 smoke 结束后自动启动于 GPU 2-3。
- **Crafter + GUI-Odyssey 整轨迹正式结果**（13008f，2026-11-10 05:18 完成，1824 条实测 + 96 条复用，0 失败，384 个请求上四个投机变体全部与 AR 一致）。整轨迹平均（接受长度 / 解码加速 / 比原版快的任务数）：Crafter HiViS 2.98 / 1.23×，+本方法 4.13 / 1.60× / 24 of 24；MSD 1.74 / 0.87×，+本方法 2.55 / 1.09× / 24 of 24（21 个请求超过 MSD 的 32768 位置，限内 171 个请求上 0.89× → 1.12×）。GUI-Odyssey HiViS 2.60 / 1.37×，+本方法 2.33 / 1.26× / 1 of 24；MSD 1.69 / 0.87×，+本方法 1.80 / 0.90× / 15 of 24。按轮次：Crafter 上 HiViS 加速从第 4 轮 2.01× 降到第 60 轮 1.04×，本方法稳定在 1.45×–1.97×，第 4 轮基本持平（1.97× 对 2.01×）；GUI-Odyssey 上 HiViS 没有明显的后期退化（第 31 步仍 1.07×），本方法在第 6 步之后的每个阶段都低于原版。
- **GUI-Odyssey 诊断（debug，筛选任务）**：正式数据不用于调整方法。在 GUI-Odyssey 的 12 个筛选任务上以整轨迹抽样运行 `final` 变体集（AR、HiViS、2k 窗口、只看当前轮、最近 2 轮、校正器、两者），区分最近 2 轮与校正器各自的影响：[20261110-125436-method-screen-final-c36b9c](../../outputs/experiments/debug/agent-sd-method/20261110-125436-method-screen-final-c36b9c/summary.json)。假设：GUI 回复只有动作，相同坐标隔多步重复出现，最近 2 轮删掉了可复制的历史动作；GUI 上校正器只解释 28% 的偏移。原计划：Crafter + GUI-Odyssey 在 GPU 0-1（复用 008813 同对 GPU 上的已测行），BALROG + Sokoban 在 GPU 2-3（复用 012118 同对 GPU 上的已测行），各 24 个正式任务 × 8 轮 × 5 个变体。离线核对：新输入中 47 个（BALROG、Sokoban）与 48 个（Crafter、GUI-Odyssey）请求与原后期运行逐字节相同。Sokoban 第 60 轮约 4 万 token，MSD 超过声明的 32768 位置，按 2026-10-28 规则单独标注为外推。 **2026-11-10 13:52 中断**（239/672 行）：用户决定用 OSWorld 替换 GUI-Odyssey，本诊断不再影响决策，部分结果保留。
- **BALROG + Sokoban 整轨迹正式结果**（[fee0a7](../../outputs/experiments/formal/agent-sd-method/20261109-193345-method-screen-main-fee0a7/summary.json)，2026-11-10 14:21 完成，1874 条实测 + 46 条复用，0 失败，384 个请求上全部与 AR 一致）。合并汇总见正式分析运行 [24e76a](../../outputs/experiments/formal/agent-sd-method/20261110-142325-trajectory-summary-24e76a/results/trajectory-summary.json)（四个基准各 192 个请求，768 次比较全部一致）。整轨迹平均（接受长度 / 解码加速 / 比原版快的任务数，每个基准 24 个任务）：

  | 基准 | HiViS | HiViS + 本方法 | MSD | MSD + 本方法 |
  | --- | --- | --- | --- | --- |
  | BALROG | 4.39 / 1.89× | 5.04 / 2.13× / 22 | 2.79 / 1.38× | 3.12 / 1.49× / 23 |
  | Sokoban | 2.74 / 1.29× | 4.04 / 1.77× / 24 | 1.46 / 0.83× | 2.32 / 1.13× / 24 |
  | Crafter | 2.98 / 1.23× | 4.13 / 1.60× / 24 | 1.74 / 0.87× | 2.55 / 1.09× / 24 |

  MSD 超出 32768 位置的请求：Sokoban 46 个（加权占 24%），限内 0.92× → 1.16×；Crafter 21 个，限内 0.89× → 1.12×；BALROG 没有。按轮次（8 个分段中点）：BALROG 上 HiViS 从 2.50× 降到 1.57×，本方法 2.56× → 1.97×；Sokoban 上 HiViS 2.23× → 1.15×，本方法 2.21× → 1.69×；首段两者持平，差距随轮次扩大。曲线图预览由 [plot_turn_curve.py](../../scripts/method/plot_turn_curve.py) 生成，第四个基准换成 OSWorld 后再收入论文图。
- **GUI-Odyssey 换成 OSWorld（用户 2026-11-10 决定）**：GUI-Odyssey 历史轮只放标注动作，模型照此只输出动作，平均每轮约 29 个 token，多为坐标，回复文本几乎没有可预测的结构；加速在第一段后骤降而非随轮次递减。用户要求换成带思考过程、后期递减明显、尽量离线的基准，并要求每轮输出至少 200 个 token。OSWorld 需要虚拟机，本机没有 /dev/kvm 和 docker，因此改用 OSWorld 官方发布的 OSWorld-Verified 录制轨迹（UI-TARS-1.5-7B，50 步上限，[build_osworld.py](../../scripts/method/build_osworld.py)）：截图按录制轨迹推进，Qwen2.5-VL 每轮写观察、进展、推理再给动作（[osworld_replay.py](../../sdbench/osworld_replay.py)），这些回复作为后续轮的历史，与 BALROG、Sokoban 一样是模型自己的回复。局限：模型的动作不被执行，后续截图来自原智能体的动作，回复与画面可能不一致。烟测 rollout [a03594](../../outputs/experiments/smoke/agent-sd-method/20261110-135255-rollout-qwen25-osworld-a03594/summary.json)（4 条筛选任务，GPU 0-1）第一条轨迹 50 轮输出 181–258 个 token，平均约 220；后期出现连续重复回复，按用户约定不处理。判定标准（运行前写定）：整条轨迹平均每轮输出至少 200 个 token，且 HiViS 在最后两个分段的加速明显低于前两个分段；通过后用正式构建（36 条评测含 12 条筛选，加 12 条校准）做正式 rollout 与主表测速。
- **OSWorld 烟测进展（2026-11-10 17:00）**：正式数据 [dfb607](../../outputs/experiments/formal/agent-sd-method/20261110-142439-build-osworld-dfb607/summary.json) 完成（48 条，10 个领域，1 条缺任务 JSON 跳过）；正式 rollout [cd4c2e](../../outputs/experiments/formal/agent-sd-method/20261110-153128-rollout-qwen25-osworld-cd4c2e/run.json) 在 GPU 2-3 运行（36 条，可用 `rollout_agent.py extend --change-gpus` 扩到 4 卡）。烟测 rollout 4 条平均输出约 228 token（单条 198–273），但 3 条中 24–38/49 轮与上一轮回复逐字相同（截图 43–50/50 不同，模型不再看新画面）。测速烟测 [ce99f3](../../outputs/experiments/smoke/agent-sd-method/20261110-154049-method-screen-main-ce99f3/summary.json) 中 ReTurn 变体全部失败：校正器 4a8041 只有 balrog、crafter、gui-odyssey、sokoban 的分基准缩放与偏置，`agent_draft.benchmark_key` 不认识 `osworld`；AR、HiViS、MSD 行可用于判断后期退化。**待办**：在 OSWorld 筛选任务（正式 rollout 的前 12 条，正式评测跳过）上运行 calibrate_feature_offset.py（需加 `TURNS['osworld']`）；保持 4a8041 的共享低秩部分不变，只按最小二乘拟合 OSWorld 的缩放与偏置，写出新校正器文件，其余基准参数逐元素相同；`BENCHMARKS` 加入 `osworld`，后端改动集中做一次后再烟测。
- **OSWorld 校正器适配与组件烟测（2026-11-10 晚）**：标定 [f9db38](../../outputs/experiments/debug/agent-sd-method/20261110-175244-feature-offset-calibration-f9db38/summary.json)（4 条烟测轨迹 × 6 轮）显示偏移投影随历史图像增长（8 张约 2–12，40–48 张约 25–46）。[train_rectifier.py](../../scripts/method/train_rectifier.py) 新增 `adapt`：固定 4a8041 的共享低秩映射，只按最小二乘拟合新基准的 c、d，原基准参数逐元素核对不变（[92c3a5](../../outputs/experiments/debug/agent-sd-method/20261110-181544-rectifier-adapt-92c3a5/results/metrics.json)）。OSWorld 留出任务上共享映射不迁移：解释能量仅共享部分 −58%，加拟合项 −45%，常数偏移 +10%（4a8041 联合训练的 GUI-Odyssey 为 28%）。组件烟测 [02f3ea](../../outputs/experiments/smoke/agent-sd-method/20261110-181654-method-screen-rectifier-02f3ea/summary.json)（同 4 条轨迹，AR/HiViS 复用 ce99f3，128 次比较全部无损）：HiViS 1.45× / 2.79，+校正器 1.45× / 2.78，+最近 2 轮 2.07× / 4.24，两者 2.06× / 4.21；最近 2 轮在第 9–40 轮稳定于约 2.1×，而 HiViS 降到 1.3×。按“本轮输出与上一轮回复逐字相同”分组：非重复 17 个请求 1.45× → 1.98×，重复 15 个 1.45× → 2.18×，收益不只来自抄写。注意烟测任务即标定任务，校正器数字偏乐观，仍然无效。**决定**：OSWorld 也用完整方法，校正器为“4a8041 + osworld 项”（对其他基准与 4a8041 完全相同），论文中说明校正器在 OSWorld 上贡献约为零、增益来自轮次感知上下文。正式流程由后台衔接脚本自动完成（20:55 起改用 `20261110-205500-osworld-qwen3vl-chain/chain.sh`（临时目录已于 11-11 清理），同时承担下条 Qwen3-VL 重新标定；旧脚本停止时仍在等待 rollout，未执行任何步骤）：rollout cd4c2e（19:48 起扩到 GPU 0-3 两条 lane，前 9 条已完成）→ 冻结 → 12 条筛选任务正式标定 → 正式适配 → 24 条评测任务 `main` 整轨迹测速（两组 GPU）。
- **OSWorld 正式标定与适配（2026-11-11 凌晨，衔接脚本自动执行）**：rollout cd4c2e 01:59 完成，36 条中 35 条回放满 50 步、1 条第 3 步复读到 token 上限；冻结为 [outputs/data/osworld-qwen25/20261110-153128-rollout-qwen25-osworld-cd4c2e](../../outputs/data/osworld-qwen25/20261110-153128-rollout-qwen25-osworld-cd4c2e/manifest.json)（输出中 `full_length: 0` 按游戏的 64 轮计，对 50 步的 OSWorld 无意义）。正式标定 [8cad5b](../../outputs/experiments/formal/agent-sd-method/20261111-020008-feature-offset-calibration-8cad5b/summary.json)（12 条筛选任务 × 6 轮，72 条请求）：偏移方向余弦平均 0.75（游戏基准 0.9 以上），随历史图像增长的斜率 8.0。正式适配 [68f179](../../outputs/experiments/formal/agent-sd-method/20261111-030608-rectifier-adapt-68f179/summary.json)：留出 3 个任务上解释能量为校正器 −4%、只用共享映射 −11%、常数偏移 +8.5%，原基准参数逐元素不变。与烟测结论一致：共享映射不迁移到桌面截图，校正器在 OSWorld 的特征空间里略增误差，烟测中对速度无影响；按既定决定，OSWorld 主表仍用完整方法，论文中说明其增益来自轮次感知上下文。

### 6.1 扩展正式实验的运行清单（2026-11-08 制定）

同一套筛选与计量脚本（`scripts/method/run_method_screen.py`），同一棵树（59/5/10）、FP32、逐 token 无损检查。每个“模型 × 基准”都比较：AR、原版草稿、+轮次感知上下文、+校正器、两者组合。任务划分沿用上面的规则：每个基准前 12 个可用任务用于筛选，随后 24 个用于正式评测，再往后的任务用于校准；GUI-Odyssey 的校准用其独立的 12 条校准轨迹。

| 模型与草稿 | 轨迹来源 | BALROG | Sokoban | Crafter | GUI-Odyssey | 依赖 |
|---|---|---|---|---|---|---|
| Qwen2.5-VL + HiViS | Qwen2.5 原有轨迹；Crafter 新生成 | 待用合并校正器重跑 | 待用合并校正器重跑 | 正式运行中 | 正式运行中 | 合并校正器 4a8041 已训练 |
| Qwen2.5-VL + MSD | 同上 | 待运行 | 待运行 | 待运行 | 待运行 | 四个基准的 smoke 均已通过 |
| Qwen3-VL + EAGLE-3 | Qwen3-VL 新生成 | 轨迹已导出 | 轨迹已导出 | 轨迹生成中 | 待运行 | Qwen3-VL 校正器需在其轨迹上重新校准、训练 |

Qwen2.5 的 Crafter 轨迹：smoke [20261108-145818](../../outputs/experiments/smoke/agent-sd-method/20261108-145818-rollout-qwen25-crafter-7cc87e/summary.json) 跑满 64 轮、约 8 分钟，导出正常；正式 60 个任务 [20261108-150752-rollout-qwen25-crafter-d0b9e7](../../outputs/experiments/formal/agent-sd-method/20261108-150752-rollout-qwen25-crafter-d0b9e7/summary.json)（GPU 0、1，约 8.5 小时，2026-11-08 23:35 结束）：60 个回合中 57 个跑满 64 轮，3 个因环境判负提前结束（24、56、61 轮），可用任务 57 个，满足 48 个的需要；已导出到 [crafter-qwen25](../../outputs/data/crafter-qwen25/20261108-150752-rollout-qwen25-crafter-d0b9e7/manifest.json)。

Qwen2.5 的 Crafter、GUI-Odyssey 校准：Crafter 取第 40 个可用任务之后的 12 个，测量轮次 8、16、32、48、60；GUI-Odyssey 用独立的 12 条校准轨迹，无现成回复，由目标模型现场生成后再强制喂入。smoke [20261108-233844](../../outputs/experiments/smoke/agent-sd-method/20261108-233844-feature-offset-calibration-6e59c3/summary.json) 各 1 个任务通过；正式 [20261108-234702-feature-offset-calibration-e09f50](../../outputs/experiments/formal/agent-sd-method/20261108-234702-feature-offset-calibration-e09f50/summary.json) 共 108 条请求，约 1.5 小时。偏移方向与均值的余弦平均为 Crafter 0.78、GUI-Odyssey 0.68，每 log(1 + 历史图像数) 的投影斜率为 9.6 和 5.4，与 BALROG、Sokoban 的现象一致。

**校正器的统一**：原有 BALROG、Sokoban 的校准（080c54）和校正器（852333）都是 debug 运行，而正式结果只能使用正式运行的产物。因此用当前代码以同一配置正式重跑 BALROG、Sokoban 的校准（[20261109-011735-feature-offset-calibration-efa445](../../outputs/experiments/formal/agent-sd-method/20261109-011735-feature-offset-calibration-efa445/summary.json)），再合并两个正式校准，训练一个覆盖四个基准的 Qwen2.5 校正器（正式运行）。Qwen2.5 的全部正式评测，包括 HiViS 的 BALROG、Sokoban，都改用这个校正器重跑，使同一目标模型的所有结果使用同一个校正器；此前用 852333 得到的 HiViS 正式结果（20261108-012118）保留，作为早期结果引用。

- 正式重跑的 BALROG、Sokoban 校准与 080c54 的统计逐项相同（斜率 12.28、16.40，余弦均值 0.881、0.868），说明校准过程可复现。
- 合并训练的 smoke 第一次失败（[2b752e](../../outputs/experiments/smoke/agent-sd-method/20261109-011809-rectifier-rank64-2b752e/summary.json)）：smoke 校准里 Crafter、GUI-Odyssey 各只有 1 个任务，按任务划分时被整个分到验证集，训练集没有这两个基准的数据，常数偏置为 NaN。已改为只有 1 个任务的基准全部用于训练，并在出现 NaN 时报错；多于 1 个任务时划分不变。重跑 [cb6d6f](../../outputs/experiments/smoke/agent-sd-method/20261109-011940-rectifier-rank64-cb6d6f/summary.json) 通过。
- 正式校正器 [20261109-020600-rectifier-rank64-4a8041](../../outputs/experiments/formal/agent-sd-method/20261109-020600-rectifier-rank64-4a8041/summary.json)：四个基准合并训练，验证任务上可解释的偏移能量为 59%（常数偏移 18%），分基准为 BALROG 60% 对 17%、Sokoban 69% 对 26%、Crafter 50% 对 10%、GUI-Odyssey 28% 对 4%。GUI-Odyssey 的偏移最难预测。
- 评测运行器读取合并校正器时，第一次 smoke 在准备阶段失败（[023d0b](../../outputs/experiments/smoke/agent-sd-method/20261109-020600-method-screen-final-023d0b/summary.json)）：`train_rectifier.py` 把合并的校准列表以字符串写入 rectifier.pt，运行器把它当成单个路径。为不改动正在运行的正式训练所用的源码，在运行器一侧解析该字符串。
- HiViS 在 Crafter、GUI-Odyssey 上的 smoke [20261109-020639](../../outputs/experiments/smoke/agent-sd-method/20261109-020639-method-screen-final-533b37/summary.json)（smoke 校正器 cb6d6f）：56/56 完成，全部与 AR 一致。各 1 个任务、4 个请求，数值只作参考：Crafter 上下文约 3.3 万 token，HiViS 接受长度 1.95，最近 2 轮 4.29（加速 1.48×）；GUI-Odyssey 的回复是很短的动作，各变体接受长度都在 1.6–1.8，只看当前轮降到 0.63。由于 HiViS 草稿不读图像，GUI-Odyssey 的文本历史短于 2k，2k 窗口与原版完全相同。
- MSD 在 Crafter、GUI-Odyssey 上的 smoke 第一次失败（[e8cf80](../../outputs/experiments/smoke/agent-sd-method/20261109-030317-method-screen-msd-e8cf80/summary.json)）：Crafter 的 16 个请求全部超过 MSD 声明的 32768 位置上限（约 3.15 万 token 提示加 8192 输出预留），GUI-Odyssey 24/24 完成且与 AR 一致。MSD 草稿的 mRoPE 没有长度截断，32768 只是其配置中声明的训练长度，因此 Agent 实验用的 `qwen-agent-msd` 后端放宽到 65535（与 HiViS 相同），原有 MSD 实验仍限制在 32768。草稿在超出训练长度的位置上工作，本身就是长历史问题的一部分，论文中需说明。重跑 [0533b9](../../outputs/experiments/smoke/agent-sd-method/20261109-032235-method-screen-msd-0533b9/summary.json)：40/40 完成，全部与 AR 一致。1 个任务的参考值：Crafter 上 MSD 接受长度 1.47（加速 0.73×，比 AR 慢），最近 2 轮 2.91（1.02×），校正器在 Crafter 上确认已生效但接受长度不变；GUI-Odyssey 上各变体为 1.24–1.31，加速约 0.7×。
- **Qwen3-VL 的校准**：Crafter 只有 49 个可用任务，按第 40 个之后取不够 12 个，因此 Qwen3-VL 的四个基准都从第 36 个可用任务之后取 12 个（正式评测用第 13–36 个，仍不重叠）。smoke [20261109-100407](../../outputs/experiments/smoke/agent-sd-method/20261109-100407-feature-offset-calibration-qwen3vl-6556e2/summary.json) 各 1 个任务通过：四个基准都出现同样的系统性偏移，偏移方向与均值的余弦平均 BALROG 0.98、Sokoban 0.92、Crafter 0.88、GUI-Odyssey 0.73。偏移量在 EAGLE-3 融合特征的尺度上，与 Qwen2.5 的数值不可直接比较。正式校准 [20261109-101817-feature-offset-calibration-qwen3vl-7c137d](../../outputs/experiments/formal/agent-sd-method/20261109-101817-feature-offset-calibration-qwen3vl-7c137d/summary.json)，GPU 2、3。
- Qwen3-VL 校正器训练 smoke 第一次失败（[6f4678](../../outputs/experiments/smoke/agent-sd-method/20261109-101824-rectifier-rank64-6f4678/summary.json)）：smoke 校准每个基准只有 1 个任务，全部进入训练，验证集为空。已改为没有验证集时保留最后一步并不报告验证指标，同时合并校准列表改为按列表保存（评测运行器两种格式都能读）；重跑 [8c3228](../../outputs/experiments/smoke/agent-sd-method/20261109-101851-rectifier-rank64-8c3228/summary.json) 通过，训练集解释 72%（常数 19%）。这两处修改只影响验证集为空的情况和元数据格式，Qwen2.5 正式校正器 4a8041 的训练过程不受影响。
- Qwen3-VL 正式校准 [7c137d](../../outputs/experiments/formal/agent-sd-method/20261109-101817-feature-offset-calibration-qwen3vl-7c137d/summary.json)：228 条请求，约 2 小时；偏移方向余弦平均 BALROG 0.91、Sokoban 0.83、Crafter 0.85、GUI-Odyssey 0.59。正式校正器 [0f2e8b](../../outputs/experiments/formal/agent-sd-method/20261109-122549-rectifier-rank64-0f2e8b/summary.json)（rank 64，与 Qwen2.5 相同）：验证集解释 36%（常数 16%），分基准 BALROG 46%、Crafter 35%、Sokoban 30%、GUI-Odyssey 9%，明显低于 Qwen2.5 的 59%；训练集同为 36%，属于欠拟合而非过拟合。
- Qwen3-VL 校正器容量扫描（debug，只用校准任务内的验证划分）：rank 64 / 12000 步 36%（与 3000 步相同）、rank 256 40%、rank 256 / 12000 步 40%、rank 1024 / 12000 步 40%。步数无影响，说明验证最优点出现在训练早期；更高的秩只多 4 个百分点。为保持各目标模型使用同一套超参数（即插即用），Qwen3-VL 沿用 rank 64。运行：[971271](../../outputs/experiments/debug/agent-sd-method/20261109-122750-rectifier-rank64-steps12000-971271/summary.json)、[5c03e6](../../outputs/experiments/debug/agent-sd-method/20261109-122751-rectifier-rank256-5c03e6/summary.json)、[b6f427](../../outputs/experiments/debug/agent-sd-method/20261109-122752-rectifier-rank256-steps12000-b6f427/summary.json)、[4740c9](../../outputs/experiments/debug/agent-sd-method/20261109-122754-rectifier-rank1024-steps12000-4740c9/summary.json)。`train_rectifier.py` 为此新增 `--steps`，默认 3000 不变。
- Qwen3-VL 评测 smoke 第一次 [ef2182](../../outputs/experiments/smoke/agent-sd-method/20261109-122738-method-screen-qwen3vl-method-ef2182/summary.json) 手动中止：Qwen3-VL 的 Sokoban 导出没有 `game` 字段，计量代码读取它时报 KeyError，Sokoban 请求全部失败。已在 `run_method_screen.py` 中缺省取基准名；重跑 [697238](../../outputs/experiments/smoke/agent-sd-method/20261109-124756-method-screen-qwen3vl-method-697238/summary.json)。
- **Qwen3-VL 评测 smoke 结果与反常**：重跑 [697238](../../outputs/experiments/smoke/agent-sd-method/20261109-124756-method-screen-qwen3vl-method-697238/summary.json) 80/80 完成，全部与 AR 一致。各 1 个任务的参考值（接受长度）：

  | | EAGLE-3 | 最近 2 轮 | 校正器 | 两者 |
  |---|---|---|---|---|
  | BALROG | 5.25 | 3.92 | 5.25 | 4.00 |
  | Sokoban | 5.27 | 4.88 | 5.41 | 4.64 |
  | Crafter | 4.92 | 4.07 | 4.92 | 3.98 |
  | GUI-Odyssey | 1.68 | 1.24 | 1.68 | 1.24 |

  与 HiViS、MSD 相反，最近 2 轮在四个基准上都降低接受长度，校正器几乎没有作用。排查：轮次掩码与 Qwen2.5 共用同一函数，Qwen3-VL 分词器中 `<|im_start|>` 与 user/assistant/system 的 token id 与 Qwen2.5 相同，掩码正确。回复复用统计（各基准前 12 个可用任务的后期 4 轮）：Qwen3-VL 的回复几乎都逐字复制最近 2 轮中的某条回复（BALROG 48/48、Sokoban 43/48、Crafter 36/48），8 词 n-gram 有 91%–96% 出现在最近 2 轮，因此最近 2 轮并没有删掉复制来源。初步判断：这个 EAGLE-3 草稿在后期没有长历史退化（后期接受长度约 5.2，高于早期不重复轮次的 3.2–3.9），完整历史中的多次重复反而帮助复制；引理 1 的前提（稀释是瓶颈）对它不成立。为此在筛选任务上比较上下文策略：[20261109-134720-method-screen-qwen3vl-context-634f13](../../outputs/experiments/debug/agent-sd-method/20261109-134720-method-screen-qwen3vl-context-634f13/summary.json)（debug，四个基准各 4 个筛选任务，变体：完整历史、最近 2 轮、最近 8 轮、只保留最近 2 个观察而保留全部回复、不保留历史观察而保留全部回复）。
- **Qwen3-VL + EAGLE-3 是否存在后期退化（用户 2026-11-09 提出：若没有后期退化，把它放进实验没有说服力）**：上下文策略筛选 634f13 在只跑完 AR（49 条、0 失败）后手动停止并保留。改为直接检验退化：同一批筛选任务（BALROG、Sokoban、Crafter 各 4 个），分别测前期轮次（BALROG、Crafter 第 0、2、4、6 轮，Sokoban 第 0–3 轮）与后期轮次，变体为 AR、AQ-MedAI EAGLE-3、taobao-mnn EAGLE-3（SpecForge 在 EagleChat 上训练，配置与 AQ-MedAI 相同）。前期 [20261109-142454-method-screen-qwen3vl-drafters-9d585d](../../outputs/experiments/debug/agent-sd-method/20261109-142454-method-screen-qwen3vl-drafters-9d585d/summary.json)，后期运行在其结束后自动启动。`run_method_screen.py` 为此新增 `--phase early`（只用于 rollout 导出的数据）与变体集 `qwen3vl-drafters`。
  - **结果**：后期 [20261109-144139-method-screen-qwen3vl-drafters-9e55b3](../../outputs/experiments/debug/agent-sd-method/20261109-144139-method-screen-qwen3vl-drafters-9e55b3/summary.json) 144/144 完成，全部无损。前期 → 后期（接受长度 / 解码加速）：AQ-MedAI 在 BALROG 3.47 / 2.09× → 5.25 / 1.60×，Sokoban 3.32 / 1.96× → 5.17 / 1.47×，Crafter 2.84 / 1.69× → 5.00 / 1.05×；taobao-mnn 在 BALROG 4.17 / 2.45× → 4.19 / 1.38×，Sokoban 3.23 / 1.95× → 3.61 / 1.15×，Crafter 2.99 / 1.75× → 1.53 / 0.53×。前期请求约 1.2k–2.7k token，后期 15k–35k；AR 每 token 解码时间 58–59 ms → 71–88 ms。
  - **判定（按运行前写定的规则）**：两个草稿的加速都随历史变长明显下降；AQ-MedAI 的接受长度反而升高（后期回复逐字复制最近轮次），下降来自验证变慢，草稿侧方法无从改善；taobao-mnn 在 Crafter 上接受长度减半、加速低于 1，属于草稿侧退化。因此 Qwen3-VL 改用 taobao-mnn 头筛选本方法：变体集 `qwen3vl-mnn-method`（AR、mnn、+最近 2 轮、+校正器 0f2e8b、两者），同一批 4 个筛选任务的后期轮次，复用 9e55b3 的 AR 与 mnn 行。判定标准（运行前确定）：完整方法在三个基准中至少两个上加速高于原版 mnn，则 Qwen3-VL + mnn 进入主表的整轨迹评测；否则 Qwen3-VL 只作为边界情况在分析中报告。
  - **mnn 筛选结果**：[20261109-172653-method-screen-qwen3vl-mnn-method-947c05](../../outputs/experiments/debug/agent-sd-method/20261109-172653-method-screen-qwen3vl-mnn-method-947c05/summary.json) 240/240 完成（复用 96 行），全部无损。接受长度 / 解码加速，依次为 mnn、+最近 2 轮、+校正器、两者：BALROG 4.19 / 1.38×、4.96 / 1.54×、1.22 / 0.65×、1.34 / 0.68×；Sokoban 3.61 / 1.15×、4.62 / 1.36×、0.97 / 0.54×、1.19 / 0.59×；Crafter 1.53 / 0.53×、2.43 / 0.67×、0.82 / 0.39×、1.39 / 0.50×。**判定**：完整方法在三个基准上都慢于原版 mnn，按事先的标准 Qwen3-VL 不进入主表，作为边界情况在分析中报告。两点发现：只用最近 2 轮在三个基准上都提高接受长度（+18% 至 +59%）和加速；校正器 0f2e8b 对 mnn 有害、对 AQ-MedAI 几乎无作用（见 697238），说明在 Qwen3-VL 上按目标模型训练一个校正器、多个草稿共用的假设不成立，论文中“每个目标模型一个校正器”的即插即用表述需限定在已验证的 Qwen2.5（HiViS、MSD）上。
  - **校正器有害的原因：草稿不匹配（2026-11-10 复查发现）**。EAGLE-3 的校正在草稿自己的 fc 投影之后进行（`Qwen3Probe` 与后端 `_rectify` 都作用在 `draft.fc` 的输出上），而 fc 是每个草稿头各自训练的。校准 [7c137d](../../outputs/experiments/formal/agent-sd-method/20261109-101817-feature-offset-calibration-qwen3vl-7c137d/run.json) 的 `worker_config.draft_path` 是 AQ-MedAI，校正器 0f2e8b 因此学的是 AQ-MedAI 特征空间里的偏移；947c05 把它加到 taobao-mnn 的 fc 输出上。两者维度相同（4096），后端的形状检查没有拦下。这解释了接受长度从 4.19 跌到 1.22 的幅度，也解释了它对 AQ-MedAI 本身（697238）几乎无害。上面“每个目标模型一个校正器、多个草稿共用”不成立的结论因此作废：在 Qwen2.5 上校正器作用于目标最后一层特征，HiViS、MSD 可以共用；在 EAGLE-3 上校正器作用于草稿 fc 之后，必须按草稿标定。**修正**：`calibrate_feature_offset.py` 新增 `--draft {aq-medai,mnn}`（只对 qwen3vl，主题名带 `-mnn`）；`run_method_screen.py` 在准备阶段比对校正器标定所用草稿与变体草稿，不一致直接报错（两文件都不在复用哈希列表中，既有测量仍可复用）。**重测**（衔接脚本 `20261110-205500`（临时目录已于 11-11 清理），OSWorld rollout 结束后在 GPU 2、3 上自动执行）：mnn 草稿标定 smoke（每基准 1 个任务）→ 正式标定（BALROG、Sokoban、Crafter 各 12 个任务，跳过前 36 个，与 7c137d 相同；GUI-Odyssey 已换掉，不再标定）→ rank 64 校正器 → debug 重新筛选 `qwen3vl-mnn-method`（同 4 个筛选任务的后期轮次，AR、mnn、最近 2 轮复用 947c05/9e55b3，只新测两个校正器变体）。判定沿用上条事先写定的标准：完整方法在三个基准中至少两个上快于原版 mnn，则 Qwen3-VL + mnn 进入整轨迹评测；否则作为边界情况报告。
  - **重测结果（2026-11-11）**：mnn 草稿标定 smoke [ce7df7](../../outputs/experiments/smoke/agent-sd-method/20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7/summary.json) 通过；正式标定 [f9cb39](../../outputs/experiments/formal/agent-sd-method/20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39/summary.json)（180 条请求）；校正器 [7b2d8c](../../outputs/experiments/formal/agent-sd-method/20261111-035357-rectifier-rank64-7b2d8c/summary.json) 留出解释 39%（常数 17%；BALROG 47%、Crafter 37%、Sokoban 26%）。重新筛选 [f55f56](../../outputs/experiments/debug/agent-sd-method/20261111-035558-method-screen-qwen3vl-mnn-method-f55f56/summary.json) 240/240 完成，192 次比较全部无损。接受长度 / 解码加速，依次为 mnn、+最近 2 轮、+校正器、两者：BALROG 4.19 / 1.37×、4.96 / 1.53×、4.13 / 1.35×、4.81 / 1.50×；Sokoban 3.61 / 1.14×、4.62 / 1.36×、3.56 / 1.14×、4.43 / 1.32×；Crafter 1.53 / 0.52×、2.43 / 0.67×、1.57 / 0.53×、2.26 / 0.65×。**结论**：草稿匹配后校正器不再有害，但在 Qwen3-VL 上也几乎没有增益（单独使用 −1% 至 +2%，与最近 2 轮叠加时略低于只用最近 2 轮）；完整方法在三个基准上都快于原版 mnn，12/12 个任务改善。按事先写定的标准（至少两个基准快于原版），Qwen3-VL + mnn 进入整轨迹评测。Crafter 上即使加了方法仍慢于 AR（0.65×），原因是 mnn 草稿本身在 3.5 万 token 的长请求上很弱，论文中如实报告。复用说明：本次未能复用 947c05 的 AR、mnn、最近 2 轮行，因为 11-10 为 OSWorld 在 `agent_draft.py` 中加了基准键，执行代码哈希变化，复用规则正确地拒绝；重测值与 947c05 一致（如 BALROG mnn 4.19 / 1.37× 对 4.19 / 1.38×），可作为测量可复现的旁证。
  - **Qwen3-VL 整轨迹评测（2026-11-11 取消，待用裁剪实现重排）**：`run_method_screen.py` 新增变体集 `qwen3vl-mnn-main`（AR、mnn、mnn + 完整方法，与 Qwen2.5 主表相同，不做消融）。衔接脚本 `20261111-071500-qwen3vl-trajectory-chain`（临时目录已于 11-11 清理） 在 OSWorld 主表测速 e563fa 结束后，先跑 smoke（每基准 1 个任务、2 个采样轮），通过后跑正式评测（每基准 24 个评测任务，整轨迹 8 个采样轮，两组 GPU）。

- **Qwen2.5-VL 上加测 EAGLE-3 与 PLD（用户 2026-11-09 要求，“如果在多数任务上效果不佳则删去”）**。判定标准（运行前确定）：在 Qwen2.5 的筛选任务后期轮次上，四个基准中至少三个解码加速 ≤ 1.0× 即删去；保留下来的 EAGLE-3 再做前期/后期退化检查，决定是否进入方法实验。EAGLE-3 用 MMSpec 发布的 Cloudriver/EAGLE3-Qwen2.5-VL-7B-Instruct（Apache-2.0，声明 32768 位置；与 MMSpec 训练一致，读目标的嵌入输出与前两层输出的拼接，图像行置零；超过 32768 的请求属外推，单独标注）；PLD 按 MMSpec 规则（最后 4 个 token 查找，取最近匹配，最多 10 个 token，跳过含图像 token 的查询和续写）。两者都实现在 `sdbench/backends/agent_baselines.py`，复用 `agent_msd.py` 的目标分块预填充与树验证，与 HiViS、MSD 计时可比；EAGLE-3 草稿首轮分块计算，支持轮次感知上下文，校正器未接入（它读浅层融合特征，需另行校准）。CPU 单测 `tests/test_agent_baselines.py`（PLD 规则、分块首轮与整段一致、加轮次掩码后分块一致）4 项通过。权重由 `fetch_resources.py --only` 下载。变体集 `q25-drafters`：AR、HiViS、EAGLE-3（PLD 后经用户决定移出，见下文）。
- **压缩实验时长（用户 2026-11-09 要求）**：`run_method_screen.py` 新增 `--reuse RUN_DIR`，从同类型的早先运行中复制本次运行会完全重复的测量行，不再重跑。复用条件全部满足才复用：输入请求逐字节相同（规范化 JSON 的 SHA-256）、worker 配置相同、该后端的执行代码（共用运行时、计量函数及该后端所依赖的后端文件，见 `EXEC_FILES`）哈希未变、该任务在本次运行中分到的 GPU 对与原测量相同（保证计时可比）。复用行写入 `results/reused-measurements.jsonl` 并带 `reused_from`，run.json 记录来源、行数和核对过的文件，汇总给出 `reused` 条数。只允许同类型运行之间复用（formal 不复用 smoke/debug）；smoke 用的是筛选任务，与正式任务不重叠，本来就没有可复用的正式数据。用 11 月 8 日 HiViS 正式运行做的离线核对：BALROG、Sokoban 合并校正器重跑的 1344 条回复中，960 条（AR、HiViS、2k 窗口、只看当前轮、最近 2 轮）可复用，只需重跑两个校正器变体 384 条。此外：MSD 正式评测改为变体集 `msd-main`（AR、原版 MSD、完整方法），组件消融只在 HiViS 上做；EAGLE-3/PLD 筛选去掉 MSD，只保留 AR、HiViS、EAGLE-3、PLD。Qwen2.5 worker 保持两卡分层放置不变（用户 2026-11-09 确认），以免改变计时条件、失去与已有正式结果的可比性和可复用性。
- **PLD 离线精确模拟（2026-11-09，`scripts/method/simulate_pld.py`，已于 11-11 随淘汰方案删除，见 git 6e75218）**：贪心投机解码提交的正好是 AR 输出，PLD 只从已提交 token 查找，所以每个周期的草稿与接受长度可由请求和 AR 输出在 CPU 上精确算出；GPU 只用于计时。两个计时界：乐观界设链式验证等于一步 AR，保守界设其等于同一请求上 59 节点的 HiViS 树验证；两者都不含 PLD 在 CPU 上查找的开销。[筛选任务运行](../../outputs/experiments/debug/agent-sd-method/20261109-151511-pld-offline-3eeb48/summary.json)（来源 730e88 后期轮次，用于去留判定）：BALROG 接受长度 7.48，加速界 3.94×–7.57×；Sokoban 10.04，5.03×–10.04×。同一批请求上 HiViS 4.54 / 1.54×、最近 2 轮加校正器 5.87 / 1.94×（BALROG），3.73 / 1.39×、5.30 / 1.92×（Sokoban）。[正式任务运行](../../outputs/experiments/debug/agent-sd-method/20261109-151500-pld-offline-8cdf04/summary.json)只作参考、不参与决策：BALROG 8.22、Sokoban 9.41、Crafter 7.39、GUI-Odyssey 2.99（只有一半周期找到匹配）。原因与 4.1 一致：后期回复几乎全部逐字重复历史回复，文本复制在这些轨迹上远强于任何草稿模型。**决定（用户 2026-11-09）**：PLD 移出实验，不做 GPU 计时，不进入论文对比。理由是它的收益来自失败轨迹中 Agent 原地打转造成的逐字重复，而不是草稿对当前请求的预测能力，与草稿模型方法比较不公平。`q25-drafters` 只保留 AR、HiViS、EAGLE-3；PLD 后端、单测和两次离线模拟保留存档。风险：审稿人可能问及复制类方法，届时可引用上述离线结果，说明其收益来源。
- **Qwen2.5 EAGLE-3 的 smoke 与排查（2026-11-09）**：smoke [20261109-163300-method-screen-q25-drafters-ecab2f](../../outputs/experiments/smoke/agent-sd-method/20261109-163300-method-screen-q25-drafters-ecab2f/summary.json) 24/24 完成且无损，但 EAGLE-3 在 BALROG、Sokoban 后期的接受长度只有 0.16、0.41，加速 0.49×、0.57×（同请求 HiViS 3.81 / 1.68×、2.44 / 1.28×）。随后的筛选 [c38e0b](../../outputs/experiments/debug/agent-sd-method/20261109-165412-method-screen-q25-drafters-c38e0b/summary.json) 在 AR 阶段（31 行）手动停止：这个数值更像接入问题，筛选结果没有意义。CPU 排查：检查点的 d2t/t2d 词表映射齐全；MMSpec 的目标代码与我们使用的目标代码都把嵌入输出记为 hidden_states[0]，三层拼接一致；树掩码设在同一个语言模型对象上。找到的唯一差异是 MMSpec 在草稿前把图像 token id 换成 pad id，已在 `agent_baselines.py` 补上（`pad_drafter_image_ids`，单测 6 项通过）。另一个可能是检查点只在 MMSpec 的短样本（约 1k token、单图）上训练，对 1.4 万 token、几十张图的历史失效。为区分两者，在 Qwen3-VL 筛选之后于 GPU 2-3 跑一个短请求 smoke（Qwen2.5 Crafter 1 个任务第 0、2、4、6 轮，AR、HiViS、EAGLE-3）：短请求上正常则接入无误、属长上下文失效，再按原判定标准在后期轮次筛选；仍接近 0 则继续排查接入。
  - **结果与决定**：短请求 smoke [20261109-192912-method-screen-q25-drafters-b349f2](../../outputs/experiments/smoke/agent-sd-method/20261109-192912-method-screen-q25-drafters-b349f2/summary.json)（已含 pad 修正）中 EAGLE-3 接受长度仍为 0.17、加速 0.57×（同请求 HiViS 3.36 / 1.75×，约 2.6k token），排除长上下文失效。再用 MMSpec 自己的 EAGLE-3 推理代码（`spec_model.specgenerate`，transformers 4.51.3 与其要求一致）在 CPU 上、按 MMSpec 评测的提示格式（其系统提示、单图、一个问题）检查同一检查点：[20261109-193946-eagle3-reference-check-f9b3a9](../../outputs/experiments/debug/agent-sd-method/20261109-193946-eagle3-reference-check-f9b3a9/summary.json)（`scripts/method/check_eagle3_reference.py`；只去掉了其 KV 缓存分配中“必须是 CUDA”的断言），第一个提示 96 个 token 用了 95 个周期，几乎每个周期接受 0 个草稿 token。参考实现同样失效，问题在检查点（或其发布版本与 MMSpec 代码不匹配），不在我们的接入。（第一次检查 [0023a6](../../outputs/experiments/debug/agent-sd-method/20261109-193744-eagle3-reference-check-0023a6/summary.json) 因该断言在 CPU 上失败。）**决定**：Qwen2.5 上的 EAGLE-3 按用户“在多数任务上效果不佳则删去”的要求删去，不进入主表；论文中可说明公开的 MMSpec EAGLE-3 检查点在原版代码下即不能工作。
- 正式评测：HiViS 在 Crafter、GUI-Odyssey 上 [20261109-040321-method-screen-final-008813](../../outputs/experiments/formal/agent-sd-method/20261109-040321-method-screen-final-008813/summary.json)，各 24 个评测任务、后期 4 轮、7 个变体，共 1344 条回复，GPU 0、1，预计约 20 小时；与两个正式校准的任务不重叠（已检查）。之后在同一对 GPU 上依次运行 MSD 的四个基准和 HiViS 的 BALROG、Sokoban 重跑。

GPU 排期（总数不超过 4 张）：GPU 2、3 跑 Qwen3-VL 的 BALROG、Sokoban 轨迹（约 8 小时）；GPU 0、1 在检索筛选结束后依次跑 MSD smoke、Qwen2.5 的 Crafter 轨迹与 GUI-Odyssey 评测；Qwen3-VL 轨迹结束后，GPU 2、3 跑 Qwen3-VL 的 Crafter 轨迹、校准和正式评测。
