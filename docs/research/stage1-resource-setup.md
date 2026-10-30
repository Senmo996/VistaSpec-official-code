# 第一步资源准备与兼容性检查

## 第二组启动前的决策盘点（2026-10-28）

本次用户已确认Qwen2.5-VL-7B-Instruct＋AR/ViSpec/HiViS；不再要求第二组原生thinking，改为显式说明后解析最终动作；沿用BALROG，重新筛选100成功任务；保留常规单轮图文基准、完整历史回放及去历史消融。当前权威方案移至[多模态专用SD的Agent迁移实验](multimodal-agent-transfer.md)，在该页维护未冻结参数、数据口径、容量检查和实际运行入口，避免重复维护。

本机已启动固定版本的权重、代码和独立环境恢复，尚未进行第二组正式推理。目标/HiViS配置声明128000位置，ViSpec草稿声明8192；软件保护与显存实测容量需分别验证。下文早期thinking、任务选择和旧服务器资源记录保留为历史，不代替当前本机验收。

## 第一组恢复与输出预算更新（2026-10-21）

用户决定优先推进第一组 Gemma 4 12B + EAGLE-3 / DFlash，第二组现成多模态 SD 草稿选型暂缓。目标仍是同一模型、同一方法在 SWE-bench 与 InterLV Level 2 两个场景的收益比较；正式任务清单、重复次数、精度与时间预算尚未冻结。

用户要求显著放宽 512 token 的单轮上限，并要求比最初建议的 8192 更多；本次采用 **32768 个新 token / 轮**，上下文总预算 **65536 token**。新 token 额度包含全部生成内容（开启 thinking 后包含思考与最终动作），不设置最短输出、不强制填满。上下文额度包括实际输入与生成预留；越界明确报告，不静默截断历史。

本次修改范围与检查：

- [x] 公共 Agent 循环允许最多 32768 新 token；SWE、InterLV 新准备请求使用该上限，快照上下文改为 65536。
- [x] 固定观察回放同步接受该额度并支持 `--max-context-tokens 65536`，保留完整请求与来源哈希。
- [x] CPU 验证大额度可用、提前结束不补齐、超额拒绝及新配置冻结；旧归档配置与数据不回写。
- [x] 同步脚本和专题入口，归档 CPU 检查与真实退出状态。

本次只调整 token/上下文额度；既有轮数、时间、重试和轨迹预约上限不自动扩大，也不自动启动 GPU。输出上限不保证每次能用完，实际生成仍受 EOS 与任务/请求超时约束。Gemma thinking 开关、动作解析和 InterLV 第一组目标接入的后续进度见下节；单独的预算检查不能作为其验收证据。

CPU 验证：关联模块共 **80 项通过**，退出码 0；[运行与汇总](../../outputs/experiments/debug/agent-action-policy/20261021-220347-agent-output-budget-32k/README.md)保留 RED、首次检查失败及修正后的日志。首次扩展检查使用系统解释器缺少 NumPy，且一处旧断言未同步；改用已有 `envs/interlv-retriever` 并更新断言后通过。此次没有模型生成，不证明 32k 输出已通过 GPU 容量或耗时验收。

## Gemma 原生 thinking 接入实施（2026-10-21 继续）

用户已确认第一组模型、两个 Agent 场景、原生 thinking 及 32768/65536 额度，并要求继续。沿用现有离线数据、模型和检索索引；不训练新草稿、不更换任务、不启动 formal。实现采用配置开关与严格通道解析，保留原协议以便历史回放；不修改模型输出文本来伪造思考，也不从任意正文中搜索动作 JSON。

**接口设计。** `GemmaBackend` 从布尔配置 `enable_thinking` 读取开关（旧配置缺失仍为 false），四条 Gemma 路径共同经过同一模板；比较元数据记录实际开关。公共 `parse_action(text, allow_thinking=False, allow_native_tools=False)` / `run_agent(..., allow_thinking=False, allow_native_tools=False)` 显式允许 Gemma 的 `<|channel>thought\n...<channel|>`；必须完整闭合，动作只来自通道后的单个 JSON 或完整原生工具调用，具体兼容边界见下述实测修正。保留原始 token、完整文本、逐周期 trace 和全部生成耗时。历史请求仍保存全文，下一轮目标输入遵循原生模板默认的历史思考剥离行为，所有方法一致。

**实施与检查。** 根目录没有 Git 元数据，使用源码摘要和独立运行记录追溯，不创建空 Git 仓库或提交。

- [x] 后端与动作解析：先补充 true/false 开关、非布尔拒绝、闭合思考、未闭合/嵌套通道拒绝、思考内伪动作不执行、完整历史和计数测试；记录 RED 后实现。修改 `sdbench/backends/gemma.py`、`sdbench/agent.py`；回放入口增加 `--gemma-thinking`，Qwen-only 使用时拒绝。
- [x] 两个 Agent 驱动：SWE 新准备配置开启 thinking 并绑定 GPU3；InterLV 增加 `--gemma-thinking` 选择固定已验收 Gemma AR 源配置及 `envs/gemma`，不改历史 Qwen 配置。提示允许原生思考、最终内容仍为一个 JSON 动作。InterLV 保留已有状态感知工具、图片排除、输入哈希和离线约束。
- [x] 新 smoke 预算（两条均已执行，原始Agent均退出1，见实测记录）：SWE 1 条（4 轮、300 秒任务、600 秒总运行），InterLV 1 条（7 轮、600 秒单请求、1200 秒任务、1800 秒总运行）；均为已有开发题、GPU3、最多 32768 新 token/轮、65536 总上下文、0 自动重试。InterLV thinking 用独立的一次性预约，旧 Qwen 预约不覆盖。失败消耗本轮名额；不自动追加第三条。
- [x] CPU 回归与独立规格/质量复核：使用 `envs/interlv-retriever/bin/python -B -m unittest`，覆盖 Agent、Gemma 模板/精度、两个驱动、固定回放及 InterLV 状态工具；每阶段 CPU 上限 180 秒。正式模型调用前冻结源码和配置。原生处理器的合成文本/图片检查不读取测试集。
- [x] GPU 执行及证据归档（固定回放已通过；原Agent失败与修复后尚未重跑的边界见下文）：CPU 通过后顺序启动上述两条 smoke；固定请求四路径回放只使用已生成历史，按各场景 turn_id 顺序取前 4 个已完成模型请求（每场景最多 4 个，共最多 8 个；选择不依据接受率或任务正确性），在新的 run.json 中固定每路径 600 秒、总 3600 秒、0 重试。若任一场景未验证非空 thinking 与工具反馈，先诊断，不自动进入双场景性能回放。验收核对 thinking 标记、非空思考输出、动作后续执行、图片使用以及同目标 AR/SD 一致性和可复算接受统计；若预算或协议未通过，先诊断而非无界续跑。smoke 结果不作为正式加速结论。

CPU 与复核证据：[核心119项及预算追加18项](../../outputs/experiments/debug/agent-action-policy/20261021-220958-gemma-thinking-core/README.md)、[驱动/Agent/工具77项与独立复核](../../outputs/experiments/debug/agent-action-policy/20261021-220915-gemma-thinking-drivers/README.md)、[真实处理器6项](../../outputs/experiments/smoke/decode-consistency/20261021-221122-gemma-thinking-template/README.md)。模块间有重叠，不累加为独立测试数。

**实测结果与格式兼容修正。** 两个场景各运行原定1条开发轨迹，无自动重试。SWE 4轮输出132/540/45/477 token，共1194；2次bash成功，末2轮原生调用被旧JSON接口拒绝。InterLV 7轮输出672/32/35/36/23/24/24 token，共846；3次检索成功，3轮新增图片得到后续使用；4次格式错误中前3次已恢复，末次在轮数上限处未恢复。两条Agent原始验收均退出1，模型worker均退出0，未出现OOM；原始状态保留。

当前v4解析仅在显式开启thinking及原生工具兼容后接受：最多2段连续完整thought、至多1段非空（另一段必须精确为空）；一个完整原生调用、已知动作及唯一预期字符串参数，可识别固定`action:`别名；参数键可带或不带引号，值为JSON字符串或Gemma专用分隔字符串。仍拒绝嵌套、正文隔开的通道、多动作、重复/额外参数和截断。InterLV首轮含多余闭合标记和通道间正文，继续正确拒绝，不能通过删除任意正文掩盖错误。

[兼容修复](../../outputs/experiments/debug/agent-action-policy/20261021-222012-gemma-native-tool-parser/README.md)通过128项CPU及独立规格/质量复核；[驱动隔离检查](../../outputs/experiments/debug/agent-action-policy/20261021-220915-gemma-thinking-drivers/README.md)最新76项通过。11条已保存输出中10条现在可解析、1条保持拒绝，2040个原始token未改写，也未补执行此前被拒绝的动作。解析修复没有新增真实Agent轨迹，不能将CPU通过写成修复后的Agent已验收。

[输入审计](../../outputs/experiments/smoke/decode-consistency/20261021-222354-gemma-thinking-agent-input-audit/README.md)确认两场景均有非空思考和真实工具反馈，InterLV包含实际图像输入；保留格式错误，按预定顺序各取前4个已完成请求，共8个，进入[四路径固定回放](../../outputs/experiments/smoke/decode-consistency/20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay/README.md)。该回放不执行工具，不能测得SD完整Agent端到端加速比。精度为文本/草稿FP32、视觉BF16、eager，用于一致性和指标链路检查，非正式性能配置。

**输出长度观察。** SWE 3/4轮含非空thought；InterLV仅首轮含非空thought，后6轮只有23–36 token且thought为空。开启thinking和提高上限不会强制长推理。本次InterLV轨迹包含格式纠错，后续正常任务输出长度仍需用修复后的新轨迹检查；不通过最短生成长度或填充文本拉长输出。65536是输入加生成的预算，此次实际输出远未达到32768，尚未完成满长度显存验收。

**短输出原因复核。** [7轮真实输入CPU诊断](../../outputs/experiments/debug/agent-action-policy/20261021-230158-interlv-short-thinking-diagnosis/README.md)确认后6轮是模型自行生成空thought后正常EOS，不是预算、开关、截断或计数问题；第2/4/6轮仅重发上一轮动作的JSON形式。当前工具转user和content历史思考剥离未使用Gemma原生工具思考续接，需作为协议对照验证；尚未证明其造成短输出，不能归因于任务固有难度。本次0次新生成。

**首轮thinking固定回放结果。** [独立复算与完整限制](../../outputs/experiments/smoke/decode-consistency/20261021-223427-gemma-thinking-replay-analysis/README.md)。

| 场景 | 方法 | 接受率 | 平均接受长度 | 模型耗时（秒） | 相对公共AR加速比 |
| --- | --- | --- | --- | --- | --- |
| SWE-bench | AR | — | — | 114.21 | 1.00× |
| SWE-bench | EAGLE-3 | 41.99% | 2.90 | 57.22 | 2.00× |
| SWE-bench | DFlash | 40.82% | 2.86 | 50.74 | 2.25× |
| InterLV Level 2 | AR | — | — | 70.21 | 1.00× |
| InterLV Level 2 | EAGLE-3 | 25.76% | 1.79 | 51.98 | 1.35× |
| InterLV Level 2 | DFlash | 22.80% | 1.60 | 45.34 | 1.55× |

32条响应、24/24一致，所有逐周期指标可复算；模型耗时含prefill与decode，不含工具。两个方法均呈现InterLV收益较低的现象，但每场景仅1个任务/4次请求，尚无显著性或因果结论。原生AR参考下的加速比、完整原始数值及格式错误记录见上述分析。后续正式实验需先冻结修复后的Agent协议、确认图像反馈后的实际思考长度，再确定独立任务样本、轮换重复运行与正式精度；本轮不追加轨迹。

**解释边界。** DeepSpec 已下载草稿由 non-thinking 数据训练（本地 `third_party/DeepSpec/README.md` 第 55、65 行）；本轮测量它们直接迁移到 thinking Agent 的表现，不能把草稿训练分布不匹配造成的下降直接归因于多模态。原有时间限制未扩大，长思考可能先触发超时；届时报告实际失败点，不隐式缩短思考或延长运行。

## 当前选型约束（2026-10-21 更新）

用户要求长程 Agent 统一使用原生推理模型、开启 thinking，并明确：**必须已有与目标匹配的公开草稿权重，可以直接推理；本轮不新增草稿训练。** 选型优先已有 ViSpec 适配，撤回为了兼顾 EAGLE-3 而优先选择 Qwen3-VL-4B-Thinking 的建议。

截至本次核验，**Qwen3-VL + ViSpec 尚不满足这一准入条件，不启动其下载、训练或 GPU 试跑。** 证据与边界如下：

- [ViSpec 作者权重表](https://github.com/KangJialiang/ViSpec#weights)及 Hugging Face 的 ViSpec 模型名称检索中，核验到的配套权重仍为 Qwen2.5-VL 与 LLaVA；尚未找到 Qwen3-VL-Thinking 对应的 ViSpec 草稿。检索未覆盖私有或未标明方法的仓库，不据此断言不存在。
- [NeMo Automodel PR #3173](https://github.com/NVIDIA-NeMo/Automodel/pull/3173)已合入 ViSpec 训练支持，合并提交为 `eec041fcebf92ec2feeac55d6cc891e1c6a7b9e0`。公开 GPU 验证对象是 **Qwen3-VL-30B-A3B-Instruct**，不是 Thinking 版本；训练接口支持不等于公开了可直接推理的配套草稿。
- 官方 [30B-A3B-Instruct 配置](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/blob/main/config.json)与 [30B-A3B-Thinking 配置](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Thinking/blob/main/config.json)在本次读取时相同，可作为复用架构接口的线索，但不能证明草稿权重可直接互换或 Thinking 版本已经验收。

历史 Qwen2.5-VL-Instruct 及关闭 thinking 的 Gemma 工程 smoke 保留，仅证明当时配置下的链路与解码一致性，不能作为新 thinking 协议的验收。Gemma thinking 执行入口已接入，原生输出与真实轨迹验收按上节推进；后续多模态专用 SD 仍需配套权重核验。新的多模态专用 SD 目标尚未选定，不自动替换为普通 Instruct，也不将通用 SD 改称多模态专用方法。

下文模型矩阵与资源准备记录为此前非 thinking 阶段的方案与历史证据，涉及新长程 Agent 运行时以上述约束为准。

> 2026-10-21 最新任务选择：多模态主任务改为 [InterLV-Search Level 2](interlv-level2-smoke.md)，先做离线试跑；Level 3 后续加入。下文 MMBC 记录保留为历史证据，新的 benchmark 验收按 Level 2 计划执行。

状态：**两组目标模型与方法、纯文本场景 SWE-bench、多模态主场景 MM-BrowseComp 图像检索子集已确认；用户已授权下载资源、复用共享模型并搭建统一测试环境。** VisualWebArena 与 OSWorld 作为备用。工程任务、预算与完成验收以 [实施计划](unified-sd-implementation-plan.md) 为准，实际资源和运行状态查看清单与产物索引。最近修订：2026-10-20。

首轮按两个问题分组，每组固定目标模型并设置对应 AR 对照，再接入真实 Agent 轨迹。研究目标与阶段关系见 [三步研究规划](long-horizon-multimodal-agent-sd-plan.md)。任务范围不限定为电脑操作。

## 基线选择

首轮确定 **EAGLE-3、DFlash、ViSpec、HiViS** 四种方法，允许采用社区训练发布的草稿。DREAM 保留为后续扩展，不再列入首轮。两组分别支撑 `idea.jpg` 中关于通用 SD 和多模态专用 SD 的两个问题，不要求两组共用目标模型。

| 实验组 | 固定目标模型 | 方法与对照 | 要检验的问题 |
| --- | --- | --- | --- |
| 第一组：通用 SD | `google/gemma-4-12B-it` | AR、EAGLE-3、DFlash | 同一模型、同一 SD 方法在独立的纯文本 Agent 场景与多模态 Agent 环境中，投机结果是否存在显著差异？ |
| 第二组：多模态 SD | `Qwen/Qwen2.5-VL-7B-Instruct` | AR、ViSpec、HiViS | 多模态专用 SD 从常规多模态生成迁移到短程、长程 Agent 后，是否出现收益下降？ |

第一组分别选取一个真实纯文本 Agent 场景和一个多模态 Agent 环境，允许任务、动作空间与观测形式不同；不要求同一环境提供文本、图文两种观测，也不要求将任务或观测信息一一配对。先检验两个场景中的表现差异，原因分析留给第二步。第二组先核对单轮表现，再分析交互步数增加时的变化。

两组各自相对同目标、同配置的 AR 计算加速比；不能跨组直接排名方法或据此断言退化原因相同。后续可在 Qwen 上增加 EAGLE-3，补充通用与多模态 SD 的同目标比较，暂非首轮必选。

第一组的比较约定：

- 两个场景均使用完整的同一 Gemma 目标模型；纯文本场景仅输入文本，不另换文本模型。对 EAGLE-3 和 DFlash 分别固定各自的草稿权重、精度、采样与投机配置，并保持硬件和计时口径可比。
- 每个场景分别运行 AR、EAGLE-3、DFlash。主比较是 EAGLE-3 在两个场景之间的差异，以及 DFlash 在两个场景之间的差异；各 SD 方法相对本场景 AR 的加速比用于比较收益，不能直接拿两个环境的原始总耗时判断哪边加速更好。
- 保留场景自身的任务分布，记录交互步数、上下文长度、视觉输入量与输出长度。这些变量可用于后续分层解释，不将强制匹配长度作为首轮纳入条件。
- 每个场景采集多个任务实例，分别汇总接受率、平均接受长度、模型推理加速比和完整任务加速比，同时报告任务成功率。比较差异大小与不确定性，显著性检验、主要指标及正式样本规模在预实验后、正式评测前确定。
- 统计分析以任务实例/轨迹为单位，重复运行同一任务与轨迹内多个交互步骤属于相关记录，不把它们全部当作独立样本。两个环境的任务不配对；同一环境内 AR 与 SD 的任务评测保持可比。首轮结论对应所选场景，视觉输入、任务分布或其他因素的具体作用由后续控制实验区分。

| 类别 | 方法选择 | 本阶段的用途 |
| --- | --- | --- |
| 常规解码 | 目标 VLM 的 AR | 衡量模型推理与完整 Agent 任务的加速比 |
| 通用 SD：自回归草稿 | EAGLE-3 | 检查逐步生成草稿的方法在长程交互中的收益变化 |
| 通用 SD：扩散并行草稿 | DFlash 系列 | 检查块内并行生成能否维持收益，以及接受情况与草稿开销的关系 |
| 多模态专用 SD | ViSpec、HiViS | 比较视觉压缩与隐藏视觉 token 等设计在长程交互中的收益变化 |
| 扩展对照，暂非首轮必选 | DREAM | 补充目标特征融合路线，需另选匹配目标或适配训练 |
| 扩展对照，暂非首轮必选 | DSpark | 补充半自回归路线，研究并行生成与块内依赖建模的权衡 |

[EAGLE-3 官方实现](https://github.com/SafeAILab/EAGLE) 区分 EAGLE-3 与旧 EAGLE 权重，并分别列出官方与第三方草稿。此前清单中的 `Cloudriver/EAGLE-Qwen2.5-VL-7B-Instruct` 不再作为通用 SD 主基线，不能改名当作 EAGLE-3。第一轮不要求额外复现 EAGLE-2。

[DFlash 官方仓库](https://github.com/z-lab/dflash) 已提供 DFlash 与 DFlash 2 的权重入口。规划纳入整个系列；具体版本由共同目标模型、CUDA 后端和多模态输入支持决定，确定后单独记录，不能混写版本。扩散的是草稿模型，目标模型仍采用自回归生成与验证。

[DSpark](https://arxiv.org/abs/2607.05147) 属于半自回归草稿路线，作为扩展对照单独标注，不与纯块扩散草稿混为一类。

## 任务场景与 Agent 协议

**第一组的纯文本场景为 SWE-bench，多模态主场景为 MM-BrowseComp 图像检索占主导的子集；第二组复用该多模态主场景。** VisualWebArena 与 OSWorld 作为备用，无需与 SWE-bench 配对任务。

多模态子集规则、Agent 图像输入与历史协议、指标、推进顺序及备用启用条件统一维护在 [多模态 Agent 主任务与备用任务规划](multimodal-agent-benchmark-plan.md)。子集尚未生成，常规多模态生成对照的数据集与正式样本预算仍需细化。

[SWE-bench](https://www.swebench.com/SWE-bench/) 提供真实软件问题、代码仓库与补丁评估工具。实验需另接固定版本的 coding Agent，由 Gemma 4 12B 根据问题描述、代码和终端文本反馈进行多轮操作，最终提交补丁；不能只对 issue 提示词做一次生成就作为长程 Agent 实验。

| 项目 | 当前安排 |
| --- | --- |
| 模型与方法 | Gemma 4 12B；AR、EAGLE-3、DFlash 使用相同 Agent 框架、提示协议与任务清单 |
| 数据版本与子集 | 待定；可选 [Verified](https://www.swebench.com/verified.html)（500 个经人工筛选的实例）或 [Lite](https://www.swebench.com/lite.html)（300 个测试实例，另有 23 个开发实例），具体范围按预算确定 |
| Agent 框架 | 待定；[mini-SWE-agent](https://mini-swe-agent.com/latest/) 可作为候选，需核对版本、动作解析/工具调用方式及本地 SD 模型接口 |
| 任务质量 | 使用 SWE-bench 评估工具记录问题解决率，保留失败、超时和提前结束的轨迹；不能只汇总成功任务的加速结果 |
| 计时 | 分开记录模型推理、Agent 内命令与测试执行、完整交互耗时；容器准备与最终补丁评测另外记录，不混入模型推理时间 |

正式运行前固定任务 ID、数据与代码版本、Agent 历史策略、最大步数、单次生成上限、命令超时和失败处理方式。调试、超参数选择与正式测试实例保持隔离；Lite 与 Verified 可能存在实例交集，须按任务 ID 检查，不能仅凭子集名称不同就视为独立数据。当前授权覆盖资源准备、环境搭建与工程验证；全量正式评测按独立协议执行。

## 目标模型与可复用资源

**目标模型按上表分为 Gemma 4 12B 和 Qwen2.5-VL-7B。** 四种首轮方法都有对应目标的公开草稿资源，具体版本和运行后端尚未锁定，也尚未通过本项目 smoke。此前“在 Gemma 上适配并训练 HiViS，以统一目标”的方案退出首轮；Qwen 上也不再需要为首轮适配 DREAM。下表保留其他资源的检索结果，用于追溯和后续扩展。

### 公开权重交集核对（2026-10-20）

下表只表示公开资源核对结果，所有方法均尚未在本项目加载或通过多轮 Agent smoke。“未找到”是本轮检索结论，不表示算法无法适配。

| 目标模型 | EAGLE-3 | DFlash | ViSpec | DREAM | HiViS |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-VL-7B-Instruct | 社区权重 | 未找到 | 作者权重 | 未找到 | 作者权重 |
| LLaVA-1.6-Vicuna-7B | 未找到 | 社区流程验证权重，尚不足以作正式基线 | 作者权重 | 作者仓库链接的 demo 权重 | 作者权重 |
| LLaVA-1.5-7B | 社区权重 | 未找到 | 作者权重 | 未找到 | 作者权重 |
| LLaVA-1.6-Vicuna-13B | 未找到 | 未找到 | 作者权重 | 未找到原版 DREAM；检索中的 DREAM-S 属于另一方法 | 作者权重 |
| Gemma-4-12B-it | DeepSpec 第三方权重 | DeepSpec 第三方权重；另有 z-lab 权重 | 未找到 | 未找到 | 未找到；不列入首轮适配 |
| Gemma-4-31B-it | RedHatAI 第三方权重 | z-lab 权重 | 未找到 | 未找到 | 未找到；需要适配 |

ViSpec 与 HiViS 的目标对应关系见各自的 [ViSpec 权重表](https://github.com/KangJialiang/ViSpec#weights) 和 [HiViS 权重表](https://github.com/lnn-ops/HiViS#1-evaluation)。DREAM 作者仓库目前仅列出 LLaVA-1.6-Vicuna-7B 草稿；[评估入口](https://github.com/SAI-Lab-NYU/DREAM/blob/main/dream/evaluation/eval_llava.py) 使用 HF 格式的 LLaVA-1.6 目标。论文实验覆盖其他模型，不等于这些模型的草稿已经公开。

已核对模型仓库文件列表中的权重文件，以及关键草稿配置、模型卡和对应脚本。主要入口如下：

| 目标 | 方法 | 可复用草稿入口与证据 |
| --- | --- | --- |
| Qwen2.5-VL-7B | EAGLE-3 | [Cloudriver/EAGLE3-Qwen2.5-VL-7B-Instruct](https://huggingface.co/Cloudriver/EAGLE3-Qwen2.5-VL-7B-Instruct)，有权重和 [MMSpec 评估脚本](https://github.com/killthefullmoon/MMSpec/blob/main/scripts/Qwen2.5-VL-7B/eval_eagle3_mmspec.sh)；另有 [Rayzl/qwen2.5-vl-7b-eagle3-sgl](https://huggingface.co/Rayzl/qwen2.5-vl-7b-eagle3-sgl)，模型卡提供多模态训练来源和 SGLang 用法 |
| Qwen2.5-VL-7B | ViSpec | [JLKang/ViSpec-Qwen2.5-VL-7B-Instruct](https://huggingface.co/JLKang/ViSpec-Qwen2.5-VL-7B-Instruct) |
| Qwen2.5-VL-7B | HiViS | [Irisssme/HiViS-Qwen2.5-VL-7B-Instruct](https://huggingface.co/Irisssme/HiViS-Qwen2.5-VL-7B-Instruct) |
| LLaVA-1.6-Vicuna-7B | ViSpec | [JLKang/ViSpec-llava-v1.6-vicuna-7b-hf](https://huggingface.co/JLKang/ViSpec-llava-v1.6-vicuna-7b-hf) |
| LLaVA-1.6-Vicuna-7B | DREAM | [HideonBed12138/DREAM-llava-v1.6-vicuna-7b](https://huggingface.co/HideonBed12138/DREAM-llava-v1.6-vicuna-7b)，由作者代码仓库链接，模型卡称为 demo |
| LLaVA-1.6-Vicuna-7B | HiViS | [Irisssme/HiViS-llava-v1.6-vicuna-7b-hf](https://huggingface.co/Irisssme/HiViS-llava-v1.6-vicuna-7b-hf) |
| LLaVA-1.5-7B | EAGLE-3 | [Cloudriver/EAGLE3-LLaVA1.5-7B](https://huggingface.co/Cloudriver/EAGLE3-LLaVA1.5-7B)，目标对应关系由 [MMSpec 评估脚本](https://github.com/killthefullmoon/MMSpec/blob/main/scripts/LLaVA-1.5-7B/eval_eagle3_mmspec.sh) 确认 |

LLaVA-1.6 的两个社区 DFlash 草稿需要单独处理：

- [vlm-clean-overfit](https://huggingface.co/arunmadhusudh/llava-v1.6-vicuna-7b-dflash-vlm-clean-overfit)：模型卡说明只在 50 条 MMStar 图文样本上训练，用于验证流程；另记录了部分训练答案截断问题。
- [text-pretrain-verify](https://huggingface.co/arunmadhusudh/llava-v1.6-vicuna-7b-dflash-text-pretrain-verify)：只在 11 条文本样本上训练 6 个优化步骤，作者明确限定为流程验证用途。

两者有实际权重文件，但缺少充分训练后的基线证据；模型卡链接的训练分支与项目入口在本轮访问时返回 404。可作为适配线索，不能直接用其低接受率证明 DFlash 在长程任务中退化。MMStar 中已用于训练的样本也不能再作为独立测试证据。

### 第一组资源与接入工作

**Gemma 4 12B + EAGLE-3 + DFlash，另设 AR 对照。**

[google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) 支持图像输入、多轮对话和工具调用。它采用 encoder-free 的统一解码器结构，原始图像块通过轻量投影进入语言模型，没有独立视觉编码器。下面两份 DeepSpec 草稿由同一项目发布，目标对应关系由其 [权重表](https://github.com/deepseek-ai/DeepSpec) 和配置交叉核对；已检查实际权重文件存在，尚未下载。

| 方法 | 草稿资源 | 核对记录 |
| --- | --- | --- |
| EAGLE-3 | [deepseek-ai/eagle3_gemma4_12b_ttt7](https://huggingface.co/deepseek-ai/eagle3_gemma4_12b_ttt7) | revision `0bc24c312350910419cf371e54082f040d65cc82`；权重约 4.72 GB；配置明确指定 `google/gemma-4-12B-it` |
| DFlash | [deepseek-ai/dflash_gemma4_12b_block7](https://huggingface.co/deepseek-ai/dflash_gemma4_12b_block7) | revision `7490ce60c7630107917fe558e2bbe3dcec6195cb`；权重约 6.59 GB；使用 DeepSpec 的共享 DSpark 模型类，`markov_rank=0`，应按其 DFlash 配置加载 |
| DFlash 另一资源 | [z-lab/gemma4-12B-it-DFlash](https://huggingface.co/z-lab/gemma4-12B-it-DFlash) | revision `541d351de6dc9cd698fc348612bd5cdf03c636d0`；权重约 1.46 GB；与 DeepSpec 草稿的结构、块大小不同，后端和训练来源须另记 |

主要接入工作：

1. 将目标模型完整的图像预处理与多模态 prefill 接入 SD 循环，核对图像位置、文本位置和隐状态对齐。[DeepSpec 的 EAGLE-3](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/eval/eagle3/evaluator.py) 与 [DFlash/DSpark](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/eval/dspark/evaluator.py) 当前评估入口采用 `AutoModelForCausalLM`、tokenizer 和文本 token 路径，不能仅凭草稿权重存在就认定图文输入已经打通。
2. 验证 Gemma 的混合注意力、位置编码以及候选验证后的缓存回退。多轮新增图像时必须维护正确的特征与位置对应关系。
3. 同一方法在文本和多模态条件下保持目标、草稿及解码配置一致，记录草稿训练数据与推理模式。先验证单轮正确性与基本接受水平，再进入 Agent 评估；若需要额外训练，另行制定预算与数据隔离协议。

### 第二组资源与接入工作

**Qwen2.5-VL-7B-Instruct + ViSpec + HiViS，另设 AR 对照。** 使用上表中的 JLKang ViSpec 与 Irisssme HiViS 作者草稿作为首选资源。先复现有限的单轮图文输入，再验证多图、多轮历史、停止条件、动作输出和指标记录。公开草稿存在不等于原实现已能处理所需的完整 Agent 轨迹。

选择常规多模态生成、短程 Agent 与长程 Agent 三类条件，并记录同一轨迹中的阶段变化；核对各草稿的训练长度、视觉输入形式与测试条件，避免把输入不兼容或训练不足直接解释为长程机制。不同后端先各自建立 AR 对照，统一后端可行性在准备阶段核对。

### 更新模型与扩展资源的核对记录

2026-10-20 再查作者仓库、Hugging Face 方法名称与论文标签后，尚未找到比 Qwen2.5-VL 更新、且同时具备 ViSpec、HiViS、原版 DREAM 中任意两种可用草稿资源的共同目标。用户据此确认第二组仍采用 Qwen2.5-VL。

- **Qwen3-VL**：[NeMo 的 ViSpec 实现](https://github.com/NVIDIA-NeMo/Automodel/issues/3172) 明确支持 Qwen2.5-VL、Qwen3-VL 及 Qwen3-VL MoE，并记录了 Qwen3-VL-30B-A3B 的两阶段 GPU 训练验证；这是训练实现证据，不是发布可用草稿或 Agent 评测的证据。本轮未找到配套 HiViS 或原版 DREAM 资源，换用它仍需移植与训练。
- **Gemma3-12B、Pixtral-12B、SmolVLM-2B**：在 [DREAM 论文](https://arxiv.org/abs/2505.19201) 中有实验，见 [本地 PDF](../../refs/papers/multimodal-sd/2505.19201-dream.pdf)；尚未找到与另外两种方法构成可用资源交集的证据，也未找到这些目标对应的 DFlash 权重。`planethunter98/eagle3-head-gemma3-12b-it` 名称命中，但文件列表没有权重和 `config.json`，不能计作可用草稿。
- **Gemma 4 31B**：有 [RedHatAI EAGLE-3](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.eagle3) 和 [z-lab DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash)，参数规模更大，暂不替换第一组。EAGLE-3 模型卡标记为 preliminary release，使用前需验证基本接受水平。
- **LLaVA-1.6-Vicuna-7B**：已有 ViSpec、DREAM、HiViS，作为后续复现 DREAM 的资源线索保留。

检索中的 DREAM-R、DREAM-S 不是此处选定的原版 DREAM；`HiVis-critic` 也不是 HiViS 投机草稿，均不计入资源交集。

不把 LLaVA-1.5 的 EAGLE-3 权重直接视为 LLaVA-1.6 的配套草稿，也不把文本 Qwen2.5 或 Qwen3 的 DFlash 权重视为 Qwen2.5-VL 的配套草稿。LLaVA 原生格式与 HF 转换格式还需核对权重、词表、图像预处理和位置编码的一致性。

检索范围包括五个方法的作者仓库、MMSpec、Hugging Face 模型名与论文标签、模型卡及文件列表；DFlash 名称查询分页检查了当时返回的 1067 个模型条目。未覆盖私有仓库、未标明方法的上传或尚未公开资源。仅读取元数据与文本源码，未下载权重或运行代码。

### 执行前仍需核对

在上述资源表基础上，继续补全“方法 × 目标模型 × 草稿权重 × 推理后端”兼容性，逐项检查：

1. 草稿是否针对完全相同的目标模型训练；版本、tokenizer、特征层与词表是否匹配。
2. 图像预处理、视觉 token、位置编码以及多图、多轮历史能否经过完整推理路径。
3. 是否支持所需的停止条件、动作格式与上下文长度；是否有可用于 Agent 任务的目标模型能力。
4. 是否能使用可比的后端、精度与缓存策略；若无法统一，分别给出后端内 AR 对照并标明差异。
5. 区分“公开权重存在”“代码支持输入”“本项目 smoke 通过”三种状态。

[DeepSpec](https://github.com/deepseek-ai/DeepSpec) 的配套草稿使用对应目标的 non-thinking 输出训练；该清单本身不能证明实现已支持本项目的多模态 Agent 输入。使用其中的 EAGLE-3 时应注明其第三方复现来源，不能标为 EAGLE 作者官方权重。

分别验证两组目标的任务能力与方法兼容性；若出现阻塞，先记录缺口与工作量，再讨论替换方案。跨目标模型的结果分别支撑各组问题，不能直接归因于 SD 方法差异。

如需训练草稿，训练数据与 Agent 测试任务必须隔离，并区分现成草稿迁移结果与适配后结果；不能把训练数据差异直接解释为算法机制差异。

## 环境与资源草案

前次只读检查发现 4 张 A800 80GB 均有其他进程占用，GPU 0 当时可用显存约 39GB。这是资源快照，不代表当前空闲情况；启动前重新检查，不能将低利用率视为设备无人占用。

曾考虑复用 `/data4/zhuhengjie/.conda/vispyid/` 的 Python 3.10、PyTorch 2.7.1+cu126 与 torchvision 0.22.1+cu126。现有 [依赖草案](../../scripts/stage1/requirements-stage1.txt) 仅针对旧 MMSpec/ViSpec 组合，不能视为 EAGLE-3 或 DFlash 的已验证环境。新方法确定后重新核对依赖，原环境保持只读；若需多个环境，分别记录实际版本。

前版“3 组权重、2 个仓库、40GiB、2 小时”是旧组合估算，不覆盖现在的两组模型与四种方法；当前资源准备预算与具体执行约束见实施计划。本轮先复用现成草稿，不启动训练。

兼容性 smoke 的初始建议仍为单卡、单请求，最多 3 个请求、每个请求最多 64 个输出 token，仅检查加载、正确性与指标接口。完整多轮交互检查需另行定义样本与步数。正式计时使用负载稳定的设备，共享设备上的 smoke 耗时不能作为正式加速结果。

## 首轮需要保留的分析

- 按交互步数、上下文长度、视觉观测更新及单次输出位置观察接受情况，不预设所有方法都会退化。
- 同时记录接受率、平均接受长度、每轮实际提交 token 数与草稿生成、目标验证耗时。树形与块状草稿需写明接受率分母，避免直接混比不同统计口径。
- 区分模型推理耗时与完整任务耗时，后者包含观测处理、环境执行等环节；同时保留任务成功率与质量约束。
- 对扩散草稿额外记录块大小及实际去噪/前向次数，判断接受变化能否被并行生成的成本优势抵消。块大小和其他超参数在验证数据上选择。

## 执行顺序与验收

以下为具体方案与预算确认后的执行顺序：

1. 按已确认的两组目标与四种方法完成兼容性表，确定各方法版本、推理后端、任务环境、指标与预算；DREAM 保留为扩展。
2. 固定模型 revision 与代码 commit，更新清单并记录文件大小及可用的 SHA256。
3. 按项目规范在具名 tmux 会话中准备资源与环境，保留运行记录、日志与退出状态。
4. 分别对 Gemma 的 AR、EAGLE-3、DFlash，以及 Qwen 的 AR、ViSpec、HiViS 进行有限 smoke，核对输入、输出正确性、停止条件与计时接口。
5. 检查真实 Agent 的多图、多轮交互流程，再按独立的正式协议比较加速收益。

下载完整与静态加载通过只能说明资源已就绪；GPU smoke、真实交互和性能评测分别记录验收状态。

## 入口

- [模型候选元数据](../../models/manifest.json)：保留旧方案来源用于追溯，不是当前可执行下载清单。
- [外部代码候选元数据](../../third_party/manifest.json)：尚未包含新方法的固定提交。
- [旧组合依赖草案](../../scripts/stage1/requirements-stage1.txt)：待兼容性核对后更新。
- [实验与准备记录](../../outputs/README.md)

## Gemma原生工具协议修复（2026-10-21）

Gemma两场景新增统一原生模式：SWE准备使用`--native-tools`，InterLV与冻结回放使用`--gemma-native-tools`。结构化`reasoning/tool_calls/tool_call_id`进入本地目标模板；实际预填的thought前缀只用于解析视图，不计作生成token。原始worker输出、trace和耗时不改。细节及预算见[InterLV修复计划](interlv-level2-smoke.md#原生工具与思考续接修复实施计划2026-10-21)。

旧SWE/InterLV content-only轨迹和回放均保留为历史工程结果。后续正式第一组必须让SWE与InterLV使用同一原生协议、thinking开关及目标精度；不能把旧SWE轨迹与新InterLV轨迹的性能差异直接归因于模态。本次修复只新跑一条InterLV开发轨迹，没有追加SWE真实轨迹。

2026-10-22用户将当前InterLV单轮生成期限改为120秒，并要求超时整条重试最多3次；原生工具准备入口已接入独立重试组，成功选中且保留所有失败与总成本。详见[权威配置与运行入口](interlv-level2-smoke.md#两分钟请求超时与整条重试)。本次仅119项CPU回归与独立复核，无新GPU轨迹；SWE/固定回放的时间策略未变，正式比较前仍需统一冻结。
