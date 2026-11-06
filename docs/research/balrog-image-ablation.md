# BALROG 去图对照：同任务下文本与图文输入的投机解码收益

2026-10-30 建立。用于检验“同一 Agent 任务中，去掉图像输入后投机解码收益是否更好”。实验一的 ALFWorld/BALROG 对比混杂了任务、提示与输入输出长度，不能回答模态问题（见[加速差距诊断](success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)）；本实验只改变一个因素：是否把图片送入模型。

## 设计

| 项目 | 固定设置 |
| --- | --- |
| 模型与方法 | Gemma 4 12B IT；AR / EAGLE-3 / DFlash，worker 配置与实验一成功子集完全相同（FP32 目标与草稿、BF16 视觉、16/32 双卡层放置、sliding_rollback、thinking 开启） |
| 数据 | 实验一 BALROG 三方法均成功的固定 100 题，AR 源轨迹全部 1051 轮生成前请求；来源与核验见[成功子集专题](success-conditioned-agent.md) |
| 条件 | `with_image`：原请求不变；`text_only`：删除所有轮次（含历史）的图片块，系统提示与全部文本逐字不变 |
| 历史 | 两种条件都使用源轨迹（带图运行）的真实历史，冻结回放，不重新运行游戏环境 |
| 生成 | temperature=0、repetition_penalty=1、每轮最多 8192 输出 token、65536 上下文；逐轮全量 prefill，不启用跨轮缓存；2026-10-30 起两种条件统一启用精确循环停止规则（见下节） |
| 调度 | 实验一的双卡组（默认 4 组；2026-10-30 起跳过含 GPU 4 的一组，用 3 组），任务按序号模组数固定卡组；每组每方法一个持久 worker，方法顺序按卡组轮换；同一请求的两种条件按任务序号+轮次+卡组交替先后 |

文本观察本身包含完成任务所需的信息（BabyAI 的物体及相对位置、Baba Is AI 的生效规则与方位），提示词不提及图片；BALROG 也支持纯语言评测。图片为 112×112 或 256×256，每张 256 视觉 token，源请求平均每轮 2571 输入 token 中 1931 为视觉 token。

## 指标与事先固定的判定规则

主要指标（每种 SD 方法分别报告，不挑选方法）：

1. **解码加速比之比** `R_decode = (text_only 的 AR 解码时间 / SD 解码时间) ÷ (with_image 的同一比值)`。
2. **每次验证接受长度之比**（`accepted_committed / verification_cycle_count`，不含 root）。

统计：10000 次按任务配对、按游戏分层的 bootstrap，报告 95% 区间。判定：区间整体高于 1 记为“文本条件更好”；整体低于 1 记为“图文条件更好”；包含 1 记为“未观察到可分辨差异”。两种方法结论不同时如实分别报告。

辅助指标：模型总加速比（prefill+decode）、接受率、输出长度、prefill 占比、合法动作比例、按游戏分层结果。**注意**：去图后输入缩短约 75%，而这些方法几乎不加速 prefill，所以模型总加速比会因输入变短而机械性上升；这属于长度效应，不能单独作为“文本条件草稿更好”的证据。

正确性门槛：同一条件内三方法输出逐 token 及停止原因一致，不一致的轮次整体排除并计入 1% 排除上限（见“故障隔离”）；`with_image` 输出与源轨迹逐 token 对照，单独报告复现率。格式错误、截断和循环停止的响应都是正常完成的测量，保留在指标中；worker 层面失败（崩溃、卡死、后端报错）的单元没有可用计时，按故障隔离规则排除并逐条报告。

## 精确循环停止规则（2026-10-30 加入，正式数据产生前）

smoke 显示去图后贪心解码常陷入逐字重复的循环，写满 8192 token，既拖长耗时，又让草稿模型轻易猜中、抬高加速比。用户选择在生成时检测循环并停止。

- **规则**（[sdbench/repetition.py](../../sdbench/repetition.py)，请求字段 `generation.repetition_stop`）：每提交一个 token，检查是否存在周期 p≤256，使输出末尾至少 8 份完全相同的 p-token 片段首尾相接，且重复部分≥256 token。满足即在该 token 处停止，`stop_reason=repetition`。EOS 优先于本规则，本规则优先于 8192 上限。
- **三种方法停在同一位置**：规则只依赖已提交的 token，三种方法输出逐 token 一致，停止位置也就一致。SD 的接受块中途触发时，只提交到触发点。响应验证会复算规则，要求恰好停在首次触发处，且 eos/length 输出此前从未触发。AR/SD 一致性、截断和协议检查见 `tests/test_repetition_stop.py`。
- **阈值依据**（[CPU 标定](../../outputs/experiments/debug/balrog-image-ablation/20261030-150646-repetition-stop-calibration/summary.json)，零模型调用）：去重后 1552 条正常结束的 AR 输出零触发，包括固定 100 题的带图源输出、实验一 BALROG 和开发集；开发集 5 条去图循环全部捕获，停在第 1198–6443 token；实验一带图写满上限的 65 条中捕获 31 条。更宽松的阈值（4–6 份）会误伤正常输出：模型如实罗列"左转/右转"交替的历史时，会出现 4–6 次重复。标定只用了开发集和实验一已有的带图输出，未接触固定集的去图结果。
- **不能处理的情况**：非逐字的"语义循环"（换说法反复绕圈）不会被捕获，仍会写满 8192。所以写满上限的比例和 `repetition` 停止的比例要分条件报告。
- **计时影响**：检测器约 11 µs/token，在解码计时内对各方法按相同 token 数计入，不到解码时间的 0.04%。
- **对已有结论的影响**：带图条件的源输出全部零触发，带图复现预期不变。预注册的敏感性口径改为"两种条件 AR 都以 eos 结束的轮次"，`repetition` 与 `length` 一样排除在外。主口径仍纳入全部轮次。

## 解释边界

- 冻结回放测的是同一前缀下的生成速度，不是去图 Agent 的闭环成功率；`text_only` 的历史来自带图运行，是离线信息消融。
- 去图同时改变输入长度和输出分布（模型可能写出不同长度的思考），结论需结合输出长度一起解读。
- 只覆盖低视觉信息量的 BALROG 游戏；若无差异，只能说明该任务上图片对 SD 影响不大，不能推广到视觉依赖强的任务。

## 预算与运行

| 运行 | 规模 | 资源与上限 |
| --- | --- | --- |
| CPU 数据冻结 | 100 题 / 1051 轮，及 4 个队列外开发任务 | 零模型调用 |
| smoke | 4 个开发任务（不在 100 题内）各前 2 轮，2 条件×3 方法共 48 响应 | 8 张 A40；单请求 1800 秒超时；不重启 worker；不允许任何排除轮次 |
| formal | 1051 轮×2 条件×3 方法 = 6306 响应 | 8 张 A40 四组；原按实验一估计约 93 卡组小时、约 24 小时墙钟，smoke 后重估为 200–330 卡组小时、约 2–4 天（见状态）；无墙钟时限；单请求 3600 秒仅用于发现卡死（最长的正常请求约 17 分钟）；每组卡 worker 最多重启 3 次，同请求最多重试 1 次；排除轮次不超过 1% |

### 故障隔离（2026-10-30 起）

原运行器任一请求出错或三方输出不一致，会停下全部四组卡且无法续跑。现改为逐请求隔离：

- **单条请求失败**：崩溃、卡死超时或显存不足时，换新 worker 重试 1 次；仍失败就记入 `results/group?-failures.jsonl` 并跳过，同组卡继续下一条。后端返回的普通错误不重试，直接记录。
- **方法输出不一致**：记入对照文件，不再中止。
- **重启预算**：每组卡最多重启 3 次 worker。用完后，该组卡上这个方法剩下的请求记为跳过，下一个方法照常开始。
- **组间互不影响**：一组卡出现致命错误（例如启动时卡被占用），其他组照常跑完，最后用已有数据汇总。
- **进入分析的条件**：某一轮的 2 条件 × 3 方法共 6 个单元全部测到、且两种条件下三方法逐 token 一致，才进入分析，否则该轮在两种条件中整体排除。排除数和原因写入 summary 与 comparison.json。
- **验收**：正式运行要求四组卡都正常结束，且排除轮次不超过计划的 1%（1051 轮中最多 10 轮），否则状态为 `completed_with_gaps` 或 `partial`，不算通过，需要逐条看失败记录再决定。smoke 不允许任何排除。
- **未覆盖**：机器宕机或手动中断后仍不能续跑，只能新建运行。

formal 需在 smoke 通过、用户确认预算后启动。入口脚本见 [scripts/image_ablation/](../../scripts/image_ablation/README.md)。

## 状态

- 2026-10-30：数据冻结完成（固定集 1051 轮，原始记录与图片哈希逐条核对通过；开发集 4 任务×2 轮），均为零模型调用。
- 2026-10-30 smoke [`20261030-113758-image-ablation-development-72da78`](../../outputs/experiments/smoke/balrog-image-ablation/20261030-113758-image-ablation-development-72da78/summary.json) 通过：48/48 响应，退出 0；同条件三方法 32 组对照逐 token 一致；带图条件 24/24 逐 token 复现源轨迹；去图请求不含图片，输入平均 755→368 token。用时约 82 分钟墙钟、2.93 卡组小时模型时间。
- **smoke 暴露的混杂：去图后贪心解码大量陷入重复循环。** 8 轮去图中 5 轮写满 8192 token 未停止（带图 0 轮），这 5 条输出的最后 2000 token 全部由重复片段构成（如反复输出 “Wait, let me try `turn right`.”）；合法动作比例 0.75→0.25，平均输出 1520→5354 token。重复文本对草稿极易预测，因此全量口径的 `R_decode`（EAGLE-3 1.47、DFlash 1.50）主要反映循环，不能解释为“文本输入更利于投机解码”。排除这 5 轮后剩 3 轮，AR/SD 解码加速比带图 1.98/2.27、去图 2.19/2.60，样本太少，不作结论。开发集只有 4 个任务、每个游戏 1 个，smoke 的 bootstrap 区间退化为单点，仅用于验证流程。
- 按 smoke 实测重估正式预算：去图条件的输出长度约为原估计的 3–4 倍，预计 200–330 卡组小时、约 2–4 天墙钟（原估计 93 卡组小时、约 24 小时），超过原预算，用户已于 2026-10-30 确认新预算，正式运行仍不设墙钟时限。
- 2026-10-30 14:28 启动正式运行 [`20261030-142830-image-ablation-fixed100-5736d4`](../../outputs/experiments/formal/balrog-image-ablation/20261030-142830-image-ablation-fixed100-5736d4/summary.json)；14:44 按用户要求暂停（用户要从头整理实验框架），以中断信号停止，状态为 `failed`、退出码 1，GPU 已释放。保留的 28 条响应只是部分数据，不能作为结果引用。运行器不支持续跑，恢复时需新建正式运行。
- 2026-10-30：按用户选择的"办法 1"实现精确循环停止规则，阈值标定和 CPU 测试已完成（见上节）。改动涉及公共解码与协议代码，正式运行前须先在开发集上重新通过 GPU smoke（含 AR/SD 一致性与 `repetition` 停止），再按 smoke 实测重估预算。按用户要求所有实验暂停中，smoke 尚未启动。
- 2026-10-30：按用户要求改为故障隔离（见“故障隔离”一节），逐请求失败、方法不一致和单组卡故障都不再中止全部运行；CPU 测试覆盖失败隔离、崩溃后重试成功、重启预算耗尽与部分结果汇总。同样需要随下次 GPU smoke 一起验证。
- 2026-10-30：用户要求直接开始正式实验。因代码已改，按规定先跑开发集 smoke，再自动接正式运行（[smoke_then_formal.py](../../scripts/image_ablation/smoke_then_formal.py)）；smoke 不通过则不启动正式运行。正式运行现在会核对 smoke 的代码哈希与当前完全一致。启动时 GPU 4 被外部作业占用（约 10 GB、利用率 100%），串联脚本会等所有预留卡空闲后再启动，避免计时被干扰。
- 2026-10-30 15:27：用户要求跳过 GPU 4，用六张卡运行。GPU 4 与 GPU 3 同属一个双卡组，因此整组不用；smoke 和 formal 都只用实验一的另外 3 组卡（GPU 0+5、1+2、6+7），组内配对不变。运行器新增 `--exclude-gpus`，按序号模 3 分配任务，三组分别为 339/333/379 轮；三方法顺序在三组间轮换。正式运行要求所引用的 smoke 使用完全相同的卡组。墙钟时间预计比四组长约 20%，以 smoke 实测为准。等待中的旧串联进程在启动任何运行前已停止。
- 2026-10-30 16:49：六卡 smoke [`20261030-152904-image-ablation-development-b510ba`](../../outputs/experiments/smoke/balrog-image-ablation/20261030-152904-image-ablation-development-b510ba/summary.json) 通过：48/48 响应，0 失败、0 排除、0 方法不一致；带图 24/24 复现源轨迹且循环规则零误触发；去图 5 轮按规则停止（1199–6444 token），三方法停在同一 token。去图平均输出由 5354 降到 2057 token。开发集 8 轮的解码加速比之比降为 EAGLE-3 1.11、DFlash 1.10（未加规则时为 1.47、1.50），样本太少，只作流程验证。串联脚本随即在同样三组卡上启动正式运行 [`20261030-164930-image-ablation-fixed100-c656fc`](../../outputs/experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/run.json)。按 smoke 用时粗估约 1.5–3 天，取决于固定集去图的循环比例。

### 补充预注册：重复循环的处理（2026-10-30 用户确认，正式运行启动前）

预注册规则要求截断响应保留在指标中，这一条不变。smoke 之后、正式数据产生之前，补充以下两项（依据仅为开发集，未接触固定集结果）。固定集不按去图表现另行筛选，以免按结果挑样本。正式运行的代码与 smoke 相同；敏感性分析在运行结束后作为独立分析运行归档。

1. 敏感性分析：只保留两种条件 AR 输出均以 eos 结束的轮次，重算主要指标；同时报告每种条件写满上限的比例、`repetition` 停止的比例和末段重复率。
2. 结论规则：只有全量口径与敏感性口径的区间都整体高于 1，才记为“文本条件更好”；两者不一致时报告为“差异由输出退化驱动，未确认”。

## 2026-11-01 剩余 EAGLE-3 的四组并行续跑

用户要求让另外六张空闲卡一起完成剩余测量，因此本次明确将资源改为 GPU 0+5、1+2、3+4、6+7 四组。沿用目标/草稿 FP32、16/32 分层、原始请求、8192 输出/65536 上下文、循环停止规则和无总墙钟时限；仅补缺失的 EAGLE-3 响应，已有 AR/DFlash/EAGLE-3 结果保持只读，不追加目标任务或重新筛选。

[续跑检查](../../outputs/experiments/smoke/balrog-image-ablation/20261101-105547-image-ablation-rebalance-check-abc7c5/summary.json)已通过：6项CPU调度/去重/比较检查及三组新卡共6条开发请求的64-token精确前缀核验，3个worker均退出0。原 GPU 6+7 在检查期间继续工作。控制器在一条完整响应保存后停止原运行，再创建独立正式续跑；原运行的中断状态与所有产物保留。交接失败时原任务不会被未经验证的分配器接管。

分配粒度为源轨迹的一轮，两种条件在同一组卡上连续测量，保持原条件顺序。若某轮一个条件已完成，另一个条件固定回原物理卡组。以已有 AR 耗时和已测 EAGLE/AR 比例估算剩余工作量，做确定性的负载平衡。全局剩余异常重启上限3次、每请求最多重试1次；正常重新分配和加载不计故障重试。

**计时协议修订**：迁移的 EAGLE-3 与继承的 AR/DFlash 不再全部位于同一物理卡组。新结果逐响应保存 GPU UUID，比较仍严格核对输入指纹、输出token和停止原因；同时单列 `same_physical_pair`，绝不把不同物理卡组伪装成相同条件。最终同时报告全部完整轮次、三方法同物理卡组轮次、两种条件 AR 均 EOS 的轮次，以及后二者交集；所有排除与原始结果保留。跨卡和运行时段变化可能影响计时，不能将其直接归因于模态。新入口为[rebalance_remaining.py](../../scripts/image_ablation/rebalance_remaining.py)。


2026-11-01 11:01：[四组并行正式续跑](../../outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/README.md)已启动，继承5800条已完成响应，新增预算仅506条EAGLE-3响应，四组分别126/128/126/126条。原运行于11:01:11在完整响应保存后按用户的资源重分配要求退出1，原产物保留；[交接检查](../../outputs/experiments/debug/balrog-image-ablation/20261101-105825-image-ablation-safe-handoff-b4f928/summary.json)退出0。首次交接尝试因同时匹配bash launcher和Python控制器而安全拒绝，未发送停止信号；修正进程识别后才完成交接，失败记录保留。

## 2026-11-01 正式完成与结果

[四组并行续跑](../../outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/README.md)于 **12:38:43 +08:00退出0**，从11:01:18起用时约1小时37分钟。6306/6306响应全部完成，AR/EAGLE-3/DFlash各2102；四组与四个新增worker均正常退出，无请求失败、跳过或异常重启。原运行的中断是已记录的资源重分配，5800条结果完整继承。

[独立完成核验](../../outputs/experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/summary.json)退出0，零新增推理；核对冻结文件哈希、继承/新增结果一致性、6306个单元无重复无缺失、4204次方法对照、逐阶段耗时总和、同卡组/EOS子集及真实退出状态。所有3153条带图响应逐token复现源输出。3个去图轮次出现方法输出差异（0.285%，低于事先1%上限），在两种条件中整轮排除，1048轮进入主分析。

| 统计口径 | 轮数 | EAGLE-3 去图/带图解码加速比之比（95%区间） | DFlash 同指标（95%区间） |
| --- | ---: | ---: | ---: |
| 全部完整且方法一致 | 1048 | 1.1928 [1.1612, 1.2220] | 1.1911 [1.1584, 1.2222] |
| 两种条件AR均EOS | 896 | 1.0767 [1.0591, 1.0944] | 1.0758 [1.0583, 1.0932] |
| 三方法同物理卡组 | 859 | 1.2027 [1.1671, 1.2346] | 1.2010 [1.1639, 1.2345] |
| 同物理卡组且两条件AR均EOS | 726 | 1.0788 [1.0597, 1.0978] | 1.0775 [1.0580, 1.0967] |

在均EOS的896轮中，EAGLE-3纯解码加速比为带图2.038×、去图2.195×；DFlash为2.517×、2.708×。接受草稿长度（不含root）分别从2.812增至3.046、从2.527增至2.718，对应提升8.35%/7.57%，区间同样支持去图较高。模型总加速比则为EAGLE-3 1.926→2.164×、DFlash 2.318→2.654×，包含去图减少prefill的收益。

全量约19%的解码优势受重复/长输出放大，应同时报告更保守的均EOS结果约7.6%–7.7%。全部原始1051轮中，带图AR全部EOS；去图AR有897轮EOS、123轮精确循环停止、31轮达到8192上限。排除3个方法不一致轮次后，对应896/121/31轮。EOS仅表示生成正常结束，不代表闭环Agent任务成功，也不能排除规则未捕获的语义重复。

两种方法的全量与均EOS区间均整体高于1，符合事先固定的“本次回放中去图条件更有利”判定；同卡组敏感性分析方向一致。**结论范围是同一批BALROG源历史的图文信息消融，不能直接推广为所有纯文本任务优于所有多模态任务。** 去图同时改变输入长度与输出分布；一次计时和按任务bootstrap不能排除全部硬件/时段效应。完整结果见[comparison.json](../../outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/results/comparison.json)，核验与原始文件对应关系见[completion-verification.json](../../outputs/experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/completion-verification.json)。

2026-11-06 [独立验收](../../outputs/experiments/debug/balrog-image-ablation/20261106-115747-image-ablation-independent-acceptance/summary.json)（零推理）从原始 worker 记录重建全部 6306 条测量：逐条按冻结请求和循环停止规则重新校验，0 问题；与续跑合并行逐字段一致；带图源复现 3153/3153；方法不一致仍是上述 3 轮。重新做了 10000 次 bootstrap，四种口径的区间与此前核验逐位一致，结论成立。另按预注册报告了末段重复率（末 2000 token 中重复 32-gram 的占比）：带图均值 0.007、无一条≥0.5；去图均值 0.074，≥0.5 的 53 条全部是 `repetition` 或 `length` 停止，均 EOS 口径中没有高重复输出。


## 2026-11-01 全量双面板图

布局为 1×2，使用全部100任务、1048个可比轮次，保留重复停止和长度截断；仅按原协议对称排除3个方法不一致轮次。2026-11-02按用户要求下移子图标题并精简图内说明后，最新[简洁双面板图归档](../../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/README.md)已生成；[先前简版](../../outputs/experiments/formal/balrog-image-ablation/20261101-151210-image-ablation-two-panel-figure-ace2c4/README.md)保留。各版本都是独立分析，无新增推理。历史[表格式增强图](../../outputs/experiments/formal/balrog-image-ablation/20261101-152302-image-ablation-detailed-figure-26f42f/README.md)仍保留供追溯。

左图横轴为AR、EAGLE-3与DFlash，每种方法均画带图、去图两根柱，颜色在所有方法间统一表示输入条件。左轴柱高定义为 `100 × 方法吞吐率 / 相同输入条件下的AR吞吐率`。因同条件下三方法输出token数一致，它严格等于100倍纯解码加速比；AR两根柱固定100。200表示达到对应AR的两倍，不是提升200%。图a恢复完整高度，只保留速度柱及吞吐率折线；接受长度移到图b。模型加速比仍不展示。

| 方法 | 带图（AR=100） | 去图（AR=100） |
| --- | ---: | ---: |
| AR | 100.0 | 100.0 |
| EAGLE-3 | 205.2 | 244.7 |
| DFlash | 253.3 | 301.7 |

折线仍显示带图/去图实际解码吞吐率，读取右轴token/s：AR为8.49/8.82，EAGLE-3为17.41/21.60，DFlash为21.50/26.63。两个纵轴均从0开始；两种单位不能互换。折线只引导跨方法比较，不表示连续或时间趋势。柱形误差线按原种子20261030、相同游戏分层和任务配对的10000次抽样，重新计算每种条件的归一化区间；AR固定100，不显示抽样误差线。原有相对效应区间仍复算核对；接受长度区间使用同一批分层任务抽样。完整数据、六根柱及四个接受长度点的定义见配套JSON/CSV。

[上一版相对提升柱图](../../outputs/experiments/formal/balrog-image-ablation/20261101-155901-image-ablation-dual-axis-ar-e4cafe/README.md)与[四指标版](../../outputs/experiments/formal/balrog-image-ablation/20261101-153709-image-ablation-grouped-bars-055ab7/README.md)保留。

右图改为**平均接受草稿长度**对照：每个点代表一个任务，横轴为带图条件、纵轴为去图条件，数值为该任务的接受草稿token总数除以验证总次数，不含root。EAGLE-3/DFlash分别保留全部100个点；上方和右方为相同等宽分箱的任务分布，不平滑、不删除离群点。两轴等比例、共同范围1.5–5.5 token，仅保留表示相等的对角虚线；20%辅助线及文字已移除。AR没有草稿，不参与接受长度散点。

全部200个接受长度点和统计均从原始计数重新计算，不能沿用此前加速比图的87%/90%等标注。现EAGLE-3有90%任务的去图接受长度更长，任务相对增幅中位数14.9%；DFlash为89%和14.8%。这是任务等权统计；按全部验证次数加权的总体接受长度仍为EAGLE-3的2.831→3.493、DFlash的2.544→3.131 token，相对提高23.4%/23.1%，两者口径不同。主分析仍包含去图896个EOS、121个重复停止、31个长度截断及带图1048个EOS；这些信息保存在配套图注和数据中，图内不再放置底部说明。

最新文件：[PDF](../../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/figures/pilot1-image-ablation-1x2-rich.pdf) · [SVG](../../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/figures/pilot1-image-ablation-1x2-rich.svg) · [PNG预览](../../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/figures/pilot1-image-ablation-1x2-rich.png) · [数据及图注](../../outputs/experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/results/README.md)。

解读沿用上一节的范围与限制：这里是冻结历史的图文消融，去图也会改变输入长度和输出分布；任务bootstrap不包含系统性的硬件/时段误差。新版绘图入口为 [plot_image_ablation_rich.py](../../scripts/image_ablation/plot_image_ablation_rich.py)，简版仍由 [plot_image_ablation.py](../../scripts/image_ablation/plot_image_ablation.py)复现。

此前[不含AR的双轴版](../../outputs/experiments/formal/balrog-image-ablation/20261101-155049-image-ablation-dual-axis-d1f06d/README.md)保留供追溯。

[未显示接受长度的上一版](../../outputs/experiments/formal/balrog-image-ablation/20261102-093047-image-ablation-ar100-conditions-99aa24/README.md)保留供追溯。

[带左侧接受长度小图的旧版](../../outputs/experiments/formal/balrog-image-ablation/20261102-150331-image-ablation-speed-and-acceptance-77dab1/README.md)保留供追溯；本次只移除图内子图，不删除旧产物。

当前样式将(a)/(b)标题居中放在子图下方，删除顶部副说明、底部样本说明、右图任务统计框和20%辅助线，保留坐标轴、必要图例与数值标签；图b上方及右方边缘直方图均保留 Task counts 标注和计数刻度，使用相同计数范围。左图的柱/线图例按输入条件合并，所有绘图数据和统计量均与[上一版](../../outputs/experiments/formal/balrog-image-ablation/20261102-152002-image-ablation-acceptance-scatter-1957cc/README.md)完全一致。

本次仅恢复边缘分布的计数标注，绘图数据与[上一版精简样式](../../outputs/experiments/formal/balrog-image-ablation/20261102-155706-image-ablation-clean-labels-04c7bf/README.md)完全一致。
