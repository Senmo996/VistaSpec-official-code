# 多模态 Agent 任务的投机解码加速：现状调研

- **状态**：进行中（首轮文献调研，2026-10-20）
- **范围**：面向"多模态 Agent 任务"的投机解码（speculative decoding, SD）/ 投机执行加速
- **排除**：Vision-Language-Action（VLA）具身/机器人操作方向（经确认不作为本课题主线）
- **相关文档**：[文档索引](../README.md) · [调研目录说明](./README.md)

---

## 1. 结论摘要

1. **精确交叉点基本空白。** 现有工作分成两条互不相交的线：*多模态模型自身的 SD*（VLM/视频，成熟）与 *面向 Agent 工作负载的 SD / 投机执行*（几乎全为纯文本、tool-calling、coding agent）。把二者结合、真正针对多模态 Agent 任务的 SD，几乎没有。
2. **可对照的基准缺失。** 多模态侧有 `MMSpec`（VLM 单轮生成），Agent 侧有 `OSWorld`/`WebVoyager`/`MM-BrowseComp`（多步任务），但**没有针对多步视觉 Agent 任务（尤其长程）的 SD 评测协议**。
3. **难点已被间接指出。** `MMSpec` 发现：当模型生成"vision-informative"（强依赖图像）的 token 时，draft 接受率显著下降。这恰好是多模态 Agent 场景下 SD 的核心痛点。
4. **不是"没人做所以做不了"，而是"两条线各自成熟、尚未接上"** —— 因此是一个有真实切入空间的方向。

---

## 2. 术语与两个正交维度

调研中容易混淆的两组概念：

**维度 A：加速发生在哪一层**

| 层级 | 含义 | 典型对象 |
| --- | --- | --- |
| token 级投机解码 | draft 模型提议多个 token，target 一次前向并行验证，无损接受最长前缀 | 单次前向生成 |
| action/tool 级投机执行 | 预测并提前执行后续动作 / 工具调用 / API 请求 | Agent 交互循环 |

**维度 B：任务形态（是否与环境交互 + 步数规模）**

| 形态 | 环境交互 | 步数规模 | 说明 |
| --- | --- | --- | --- |
| 单次多模态推理 | 否 | 1 | 一次 VLM 前向（VQA、caption、文档解析），输出即结果 |
| 多步视觉推理（非 Agent） | 否 | 多（模型内部推理链） | 多跳 VQA、图表多步推理；名字相近但**无环境交互**，不属本课题 |
| 多步视觉 Agent 任务 | 是 | ≥2（**含**长程；短程约 2 ~ 10） | perceive-act 循环，观测为截图 / 图像；**本课题的父类** |
| 长程多模态 Agent 任务 | 是 | 多（几十到上百，episode 可达小时级） | 上者的**子集**，额外要求跨步记忆、误差累积下自纠正、上下文不漂移 |

> **术语边界（重要）**：本文档中 **"多步视觉 Agent 任务"是含短程与长程两层的父类**；"长程多模态 Agent 任务"仅指其中规模大、episode 长的那一层，**不等于**"多步"。
> "多步"描述形状（>1 步），"长程"描述规模。长程的判据采用：步数多 **+** 单任务人类耗时显著 **+** 必须跨步记忆/纠错（不设唯一固定阈值）。
> 文献惯例用 **long-horizon (multimodal / GUI) agents** 指代长程这一层，避免用模糊的"多步视觉任务"涵盖全部。

**交叉矩阵（本课题关注右下角；"多模态 Agent"指上表后两类，含短程与长程）：**

| | token 级 SD | action 级投机执行 |
| --- | --- | --- |
| 纯文本 Agent | 多（见 §4.3） | 多（见 §4.2） |
| **多模态 Agent** | **几乎空白（目标位置）** | 少量（见 §4.4） |

---

## 3. 相邻线一：多模态模型自身的投机解码（成熟，但非 Agent 任务）

2024 起爆发，已有专门综述与图谱仓库（见 §8）。加速对象是**一次多模态前向生成**，与 Agent 循环无关，因此只能作为方法来源，不能直接等同于本课题。

| 方向 | 代表工作 | 说明 |
| --- | --- | --- |
| VLM（图像+文本） | MSD、DREAM、MASSV、AASD、ViSpec、SpecVLM、HiViS、FLASH、FastVLM、SAGE、HSD、TABED | 核心在 vision-aware draft、视觉 token 压缩、树式验证 |
| 视频 LLM | SpecVLM-video、Sparse-to-Dense、HIPPO、ParallelVLM、Sparrow | 处理长视频 KV 与视觉 token 冗余 |
| VLA（本课题排除） | Spec-VLA、SpecPrune-VLA、KERV、HeiSD | 仅在此登记，不展开 |
| 评测基准 | **MMSpec**（+ ViSkip） | 首个 VLM SD 系统基准；给出"视觉相关 token 接受率下降"的关键结论 |

> 对本课题的价值：`MMSpec` 的"vision-informative token 接受率下降"结论，是多模态 Agent SD 设计 draft 策略时必须面对的约束。

---

## 4. 相邻线二：Agent 方向的投机加速

### 4.1 总览

| 子方向 | 层级 | 模态 | 代表工作 |
| --- | --- | --- | --- |
| 投机执行（动作/工具） | action | 文本为主 | Speculative Actions、SPORK、Skim、LEAP、TClone、UFO2 |
| 面向 Agent 工作负载的 SD | token | 文本 | DLite、AgentSpec、AsymSpec、AgSpec、SuffixDecoding、ToolSpec、SchemaFill、EdgeAgent |

### 4.2 action / tool 级投机执行（动作级，非 token 级）

- **Speculative Actions**（ICLR'26 Oral）——把每个 Action / 工具调用 / MCP 请求 / 人类响应都视为可预测并行的 API，用 Speculator–Actor 做无损投机；覆盖棋类、电商、web 搜索。
- **SPORK** ——模型自己当预测器，fork 一个 probe 提前派发工具调用；GAIA P95 降 18%，正交于 token 级 SD。
- **Skim** ——web agent 的**站点结构化**投机执行（直接 URL、HTTP-only 检索、schema 约束抽取）；评测包含多模态 `WebVoyager`。
- **LEAP** ——训练小 drafter 预测 target 的 action，端到端 wall-clock 最高提速 60%。
- **TClone** ——为 computer-use agent 提供实时 GUI 工作区快照/fork/回滚，支撑投机执行与并行搜索（KVM/CRIU 对比降低任务延迟 1.5–1.9×）。
- **UFO2** ——桌面 CUA，明确使用 "speculative multi-action planning" 降低每步 LLM 开销（重点是 OS 集成，非 token 级）。

### 4.3 面向 Agent 工作负载的 token 级 SD（全文本）

- **DLite** ——history-free SD：agentic 长上下文中现有 draft 接受长度退化可达 80%，DLite 复用 target 上下文隐状态做局部预测。
- **AgentSpec** ——batch 场景下的结构隔离 draft + 冗余感知预算分配。
- **AsymSpec** ——上下文非对称：drafter 读全量、verifier 读压缩视图。
- **AgSpec / SuffixDecoding** ——coding / 多智能体流水线的检索式投机（SuffixDecoding 面向多智能体自精炼循环，SWE-Bench 提速最高 5.3×）。
- **ToolSpec / SchemaFill** ——tool-calling 的结构/槽位感知投机。
- **EdgeAgent** ——端侧多智能体系统的投机预算调度。

> 关键观察：4.2、4.3 全部以**文本/结构化输出**为对象，**没有一个把视觉观测纳入投机设计**。

### 4.4 最接近交叉点的工作

| 论文 | 接近之处 | 差距 |
| --- | --- | --- |
| **Tandem** | 同时涉及 GUI Agent + 截图输入 + SD rollback 状态（移动 NPU；截图任务提速 16%） | 是 runtime/系统论文，SD 只作为"开销"被讨论，非多模态 Agent 的 SD 方法 |
| **Skim** | web agent 投机执行，含多模态 WebVoyager | 站点结构投机，非 token 级 SD，视觉输入非核心 |
| **UFO2** | 桌面 CUA + speculative multi-action planning | 动作级、非 token 级 |
| **TClone** | CUA + 投机执行基础设施 | 系统层 fork，非解码算法 |
| **Intern-S2** | 多模态 Agentic 基础模型训练中使用 online SD | 用于 RL rollout 训练效率，非推理期 Agent 任务加速 |
| **Fast-dDrive** | VLA + Scaffold Speculative Decoding | 自动驾驶专用，非通用；且属 VLA 范畴 |

---

## 5. 候选切入方向与评测分层（已排除 VLA）

### 5.1 方向 A / B 对比

| 维度 | 方向 A：截图型 GUI / CUA Agent | 方向 B：多模态 web / 深度研究 Agent |
| --- | --- | --- |
| 观测 | 桌面/移动截图、UI 元素、accessibility tree | 网页渲染截图、图文混合页面、PDF |
| 输出结构 | 高度结构化：动作类型、坐标、元素引用、参数 | 半结构化：导航动作 + 抽取文本 + 推理链 |
| 可投机机会 | 动作模板/坐标/参数高度可预测；相邻步截图前缀大量重复 | 站点结构可预测；跨页抽取模式重复 |
| 主要难点 | 关键 token 强依赖当前截图 → 接受率掉（MMSpec 结论）；视觉 KV 复用 | 视觉观测差异大，draft 需理解页面语义；长程推理跨度大 |
| 可对照基准 | OSWorld / OSWorld-G / ScreenSpot 系列 | WebVoyager / MM-BrowseComp / WebWatcher |
| 与现有工作重叠 | Tandem 最近，但非 SD 方法 | Skim 最近，但非 token 级 SD |

### 5.2 评测必须分两层（短程 ↔ 长程）

两类任务对 SD 的难点不同，直接决定贡献能否成立：

| | 短多步视觉 Agent 任务（2 ~ 约 10 步） | 长程多模态 Agent 任务（几十步以上） |
| --- | --- | --- |
| 主要收益 | 每步输出高度结构化 + 相邻步视觉前缀重复 → 接受率高 | 同上，但 |
| 额外难点 | 基本没有 | ① 上下文持续增长 → draft 接受长度退化（DLite 在 agentic 场景观察到最多 80%）② 重复截图的视觉 KV 膨胀与陈旧 ③ 跨步误差累积 ④ "token 级无损"是否等价于"轨迹级无偏"，尚无实证 |
| 评测代价 | 低，适合快速迭代 | 高（环境搭建、单任务耗时长） |

**判断（决定了必须做长程）**：只做短程能拿到漂亮的 speedup 数字，但会被质疑不代表性；而"SD 对真实多模态 Agent 有没有用"这一主张，**只有在长程上才能成立或证伪**——接受率退化、视觉 KV 膨胀、误差累积都是长程才显现的。反过来，长程一开始就把所有难点压上，早期难以调通。

### 5.3 建议

分两层推进，而非二选一：

1. **短程层（快速迭代）**：验证 draft 设计、接受长度、跨步视觉前缀复用是否 work（WebVoyager 短任务 / ScreenSpot 类）。
2. **长程层（正式结论）**：产出可写进论文的结果（OSWorld / 长程 GUI 类），同时报三条口径 —— **接受长度、端到端 wall-clock、任务成功率**。

两个方向的共性产出（面向多步视觉 Agent 任务的 SD 评测协议 + 基线复现）**对 A/B 都复用**，第一阶段不区分 A/B；待评测跑通再据结果选择深入方向。

---

## 6. 开放问题（研究机会）

1. **vision-aware draft 设计**：多模态 Agent 的输出高度结构化但关键 token 强依赖当前观测，如何在"结构化可预测"与"视觉信息密集"之间自适应投机长度。
2. **跨步骤投机与视觉前缀复用**：相邻步骤（截图→动作→新截图→新动作）存在大量重复视觉前缀，现有 agentic SD（DLite/AgentSpec）完全不考虑视觉 token 的 KV/前缀复用与丢弃。
3. **多智能体 + 多模态**：多个 Agent 共享同一批视觉观测时的投机预算分配与视觉前缀共享，目前基本无工作。
4. **评测协议缺失**：需要面向多步视觉 Agent 任务的 SD 评测（接受长度、端到端 wall-clock、任务成功率三条口径同时报告），并区分短程与长程两层。
5. **无损性与任务成功率的关系**：token 级无损 SD 是否等价于 Agent 任务级无偏？跨步误差累积是否改变轨迹？尚无实证。
6. **扩散 / 块并行 drafter 尚未进入多模态 Agent**：文本侧已有成熟的 block-diffusion drafter 家族（DFlash/DSpark/DFlow 等，见 [`refs/papers/diffusion-draft/`](../../refs/papers/README.md)），能在**一次前向**内并行草拟整块 token，与"每步输出结构化、块内可并行"的 Agent 行动生成天然契合；但尚无工作把它用于多模态 Agent 的动作/坐标输出或视觉观测密集场景。

---

## 7. 检索方法与可复现性（2026-10-20）

**来源**：arXiv API 精确检索 + web 检索 + 两个 awesome/code 仓库。

**arXiv API 查询与命中数：**

| 查询 | 命中 |
| --- | --- |
| `abs:"speculative" AND abs:"GUI agent"` | 1（Tandem） |
| `abs:"speculative" AND abs:"multimodal agent"` | 1（Intern-S2） |
| `abs:"speculative decoding" AND abs:"vision-language" AND abs:"agent"` | 1（Fast-dDrive） |
| `abs:"speculative" AND abs:"visual reasoning" AND abs:"agent"` | 0 |
| `abs:"speculative decoding" AND abs:"multi-agent"` | 7（均文本/系统层） |
| `abs:"speculative decoding" AND abs:"agent"`（近 40 条抽样） | 47 |

**未覆盖**：非 arXiv 的工业界工作（vLLM/SGLang 集成、厂商博客）、非英文文献。领域进展快，本结论有**时效性**，建议每季度复核 §8 的索引源。

---

## 8. 关键资源索引

- 多模态 SD 综述 + 图谱：<https://github.com/zyfzs0/Multimodal-Models-Speculative-Decoding-Survey>
- 多模态 SD 综述（preprints）：<https://www.preprints.org/manuscript/202603.2344>
- SD 全量论文库（含 `app-agents` / `app-multimodal` 分类）：<https://github.com/DngBack/awesome-speculative-decoding>
- GUI Agent 论文列表：<https://github.com/OSU-NLP-Group/GUI-Agents-Paper-List>
- 长程 Agent 路线图：<https://github.com/RUC-NLPIR/Awesome-Long-Horizon-Agents>
- vLLM SD 文档：<https://docs.vllm.ai/en/latest/features/speculative_decoding>

---

## 9. 参考文献（按 arXiv ID）

> 本节所列论文的本地 PDF 副本见 [`refs/papers/`](../../refs/papers/README.md)（91 篇，按 `text-sd` / `agent-spec` / `multimodal-sd` / `diffusion-draft` 分类，权威清单为其 `manifest.tsv`）。VLA 方向仅在本节登记，不收录本地副本。

**多模态模型 SD**

| ID | 标题 | 备注 |
| --- | --- | --- |
| [2505.14260](https://arxiv.org/abs/2505.14260) | Speculative Decoding Reimagined for Multimodal LLMs (MSD) | |
| [2505.19201](https://arxiv.org/abs/2505.19201) | DREAM | 跨注意力融合 |
| [2509.15235](https://arxiv.org/abs/2509.15235) | ViSpec | NeurIPS'25，vision-aware |
| [2509.11815](https://arxiv.org/abs/2509.11815) | SpecVLM | 弹性视觉压缩 |
| [2509.23928](https://arxiv.org/abs/2509.23928) | HiViS | 对 drafter 隐藏视觉 token |
| [2505.12728](https://arxiv.org/abs/2505.12728) | FLASH | 半自回归 |
| [2510.22641](https://arxiv.org/abs/2510.22641) | FastVLM | 自投机 |
| [2602.00523](https://arxiv.org/abs/2602.00523) | SAGE | 熵引导自适应 |
| [2602.12957](https://arxiv.org/abs/2602.12957) | HSD | 文档解析，训练无关 |
| [2603.14989](https://arxiv.org/abs/2603.14989) | **MMSpec** | 首个 VLM SD 基准（+ViSkip）★ |

**视频 LLM SD**

| ID | 标题 |
| --- | --- |
| [2508.16201](https://arxiv.org/abs/2508.16201) | SpecVLM (video) |
| [2505.19155](https://arxiv.org/abs/2505.19155) | Sparse-to-Dense |
| [2601.08273](https://arxiv.org/abs/2601.08273) | HIPPO |
| [2603.19610](https://arxiv.org/abs/2603.19610) | ParallelVLM |

**Agent 投机执行（action 级）**

| ID | 标题 | 备注 |
| --- | --- | --- |
| [2510.04371](https://arxiv.org/abs/2510.04371) | Speculative Actions | ICLR'26 Oral ★ |
| [2607.03333](https://arxiv.org/abs/2607.03333) | SPORK | 自投机 fork |
| [2605.16565](https://arxiv.org/abs/2605.16565) | Skim | web agent（含多模态） |
| [2610.02670](https://arxiv.org/abs/2610.02670) | LEAP | 学习 action 提议 |
| [2605.17320](https://arxiv.org/abs/2605.17320) | TClone | CUA 工作区 fork |
| [2504.14603](https://arxiv.org/abs/2504.14603) | UFO2 | 桌面 CUA AgentOS |

**面向 Agent 的 token 级 SD（文本）**

| ID | 标题 | 备注 |
| --- | --- | --- |
| [2610.23787](https://arxiv.org/abs/2610.23787) | DLite | history-free，agentic 退化问题 ★ |
| [2608.24004](https://arxiv.org/abs/2608.24004) | AgentSpec | batch 场景 |
| [2608.26004](https://arxiv.org/abs/2608.26004) | AsymSpec | 上下文非对称 |
| [2610.01108](https://arxiv.org/abs/2610.01108) | AgSpec | coding agent |
| [2411.04975](https://arxiv.org/abs/2411.04975) | SuffixDecoding | 多智能体自精炼，NeurIPS'25 |
| [2604.13519](https://arxiv.org/abs/2604.13519) | ToolSpec | tool calling |
| [2610.07086](https://arxiv.org/abs/2610.07086) | SchemaFill | 槽位并行 |
| [2610.03394](https://arxiv.org/abs/2610.03394) | EdgeAgent | 端侧多智能体 |

**最接近交叉点**

| ID | 标题 | 备注 |
| --- | --- | --- |
| [2610.26660](https://arxiv.org/abs/2610.26660) | Tandem | GUI Agent + 截图 + SD rollback（最近）★ |
| [2608.13505](https://arxiv.org/abs/2608.13505) | Intern-S2-Preview | 多模态 Agentic，训练期 online SD |
| [2605.23163](https://arxiv.org/abs/2605.23163) | Fast-dDrive | VLA/driving（登记，不展开） |

**VLA（登记，本课题排除）**：[2507.22424](https://arxiv.org/abs/2507.22424) Spec-VLA、[2509.05614](https://arxiv.org/abs/2509.05614) SpecPrune-VLA、[2603.01581](https://arxiv.org/abs/2603.01581) KERV、[2603.17573](https://arxiv.org/abs/2603.17573) HeiSD

**方法设计阶段补充（2026-11-09 检索，用于新颖性核查与相关工作）**

| ID | 标题 | 备注 |
| --- | --- | --- |
| [2610.41177](https://arxiv.org/abs/2610.41177) | TraceSpec | 文本 Agent（浏览、SWE）SD，按轨迹状态分配草稿训练预算；草稿与目标看同一历史，不涉及图像 |
| [2611.01617](https://arxiv.org/abs/2611.01617) | Seeing What Matters, Verifying What Pays | VLM 上按负载自适应的 SD，单轮图像 |
| [2608.22883](https://arxiv.org/abs/2608.22883) | FOVEA | 按状态动态选择视觉证据、对缓存友好的多模态 SD，单轮 |
| [2607.11131](https://arxiv.org/abs/2607.11131) | TIGER | 文本条件的视觉门控路由加接受对齐，单轮 |
| [2608.20743](https://arxiv.org/abs/2608.20743) | Is Multimodal SD Ready for Diffusion-Based Parallel Drafting? | 多模态 SD 综述与扩散并行草稿的实证诊断 |
| [2603.23483](https://arxiv.org/abs/2603.23483) | SpecEyes | 对 Agent 式多模态 LLM 做感知与规划层面的投机，非 token 级 |
| [2605.20104](https://arxiv.org/abs/2605.20104) | Draft Less, Retrieve More | 草稿与检索混合建树，文本 |
| [2609.24150](https://arxiv.org/abs/2609.24150) | Acceptance-Aware Draft Model Training | 面向接受率的草稿训练，文本 |
| [2608.26004](https://arxiv.org/abs/2608.26004) | AsymSpec（已列于上表） | 草稿读完整上下文、验证器读压缩上下文，有损；跨模态扩展为 VL 草稿看图、文本验证器看描述，与本课题方向相反 |

已核查但未单独登记：HiViS 的逐步偏置残差校正的是草稿多步起草的漂移，与本课题“历史图像经目标特征造成的偏移”不同（见[方法设计](../research/agent-sd-method.md)第 3 节新颖性复查）。


### 评测平台检索补充（2026-11-10）

为替换只输出动作、缺少推理文本的 GUI-Odyssey，检索了可离线回放、带推理过程的桌面 Agent 轨迹。OSWorld 本身需要虚拟机，本机没有 /dev/kvm 和 docker，无法在线运行；OSWorld 官方另在 Hugging Face 发布了各模型的 OSWorld-Verified 评测轨迹 xlangai/ubuntu_osworld_verified_trajs（15/50/100 步，含截图与推理，非论文，未登记 manifest）。

| ID | 标题 | 与本课题的关系 |
| --- | --- | --- |
| [2508.09123](https://arxiv.org/abs/2508.09123) | OpenCUA: Open Foundations for Computer-Use Agents | AgentNet：22.6K 条人工标注桌面轨迹（Ubuntu 5K），每步有观察、思考、动作和反思；可离线回放，平均 18.6 步 |
| [2511.04307](https://arxiv.org/abs/2511.04307) | GUI-360: A Comprehensive Dataset and Benchmark for Computer-Using Agents | Windows Office 桌面轨迹，含中间推理与成功、失败轨迹，可作备选离线平台 |

