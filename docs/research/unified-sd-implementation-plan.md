# 统一投机解码测试环境实施计划

> 2026-10-28 第二组更新：用户允许非原生thinking模型，要求显式说明后解析最终动作；选择Qwen2.5-VL＋ViSpec/HiViS、BALROG重新筛选100成功任务及三组对照。最新约束、资源恢复与上下文边界统一见[迁移实验方案](multimodal-agent-transfer.md)。下文10月21日的thinking选型限制不再作为第二组阻塞项，历史验收不能代替本机检查。

> 2026-10-21 后续要求：长程 Agent 改用原生 thinking 模型，且必须有现成配套草稿，不新增训练。当前选型及 Qwen3-VL + ViSpec 的权重缺口统一见 [资源规划](stage1-resource-setup.md)。下文已完成项属于此前非 thinking 工程验收；Gemma thinking 已接入，新增[四路径固定回放](../../outputs/experiments/smoke/decode-consistency/20261021-223427-gemma-thinking-replay-analysis/README.md)通过32响应/24项一致性及指标复算；两条原Agent的末轮格式错误仍保留failed，解析修复尚未新轨迹复验。当前CPU/GPU进度以资源规划为准。

> 2026-10-21 最新任务选择：多模态主任务改为 [InterLV-Search Level 2](interlv-level2-smoke.md)，先做离线试跑；Level 3 后续加入。下文 MMBC 记录保留为历史证据，新的 benchmark 验收按 Level 2 计划执行。

状态：2026-10-20 用户已授权开始资源下载、共享模型复用、环境搭建与解码验证。此前“执行暂停”已解除；本轮属于工程准备与 smoke/debug 验证，不启动正式全量性能评测。

**目标：** 在统一 benchmark 接口下运行 Gemma 4 12B 的 AR、EAGLE-3、DFlash，以及 Qwen2.5-VL-7B 的 AR、ViSpec、HiViS，核对输出一致性并保存指标和完整 trace。

**架构：** 项目公共层定义请求、响应、逐轮 trace 与汇总格式。模型后端通过独立 Python worker 接入；使用各方法真实草稿与验证代码，允许上游依赖使用独立环境。各后端暴露 AR 对照；额外对照原生目标模型，避免只证明两个有共同错误的路径一致。

2026-10-21 用户明确要求统一推理架构：两组均采用 Transformers + PyTorch，公共 worker 负责请求、输出、计时和 trace，方法适配层保留真实投机流程。Gemma 使用 Transformers 的原生目标模型；Qwen 树形 SD 使用其 Transformers 自定义目标模块并对照原生 AR。当前依赖版本隔离，不将“统一架构”误报为同一版本环境已经兼容。

**技术：** Python、PyTorch、Transformers、上游 SD 实现、JSON/JSONL、tmux。共享模型目录只读，项目内用软链接复用。当前根目录不是 Git 仓库，因此直接维护项目文件，以源码哈希和上游提交标识变更，不初始化或提交其他项目。

任务与子集协议以 [多模态任务规划](multimodal-agent-benchmark-plan.md) 为准；模型选择以 [资源规划](stage1-resource-setup.md) 为准。本计划维护工程验收与执行记录。

## 验收要求

| 要求 | 必须提供的证据 |
| --- | --- |
| 两组全部方法可加载 | 六条模型/方法组合的实际加载与解码退出状态，目标/草稿路径和版本 |
| 真实投机执行 | SD trace 中的草稿提议、目标验证、接受与纠正记录；禁止静默退回 AR 后仍标记 SD 成功 |
| 输出一致 | 固定请求、greedy、相同生成限制与 logits 处理下，逐 token 比较 SD 与 AR；报告首个差异位置、EOS 和截断状态 |
| 多模态多轮 | 单图、同轮多图、历史图片加新图片、工具文字反馈等请求通过，记录实际图像内容标识 |
| benchmark 接入 | SWE-bench文本任务与InterLV-Search Level 2离线图像检索进入统一请求管线；真实交互与固定观测回放分开标记。MMBC保留历史证据 |
| 指标和 trace | 每次运行有 run.json、summary.json、逐请求输出和逐投机周期 trace；JSONL 可独立读取，指标可从 trace 复算 |
| 可复现入口 | 固定环境、上游提交、模型版本、配置与实际命令；记录必要补丁及其影响 |

输出一致指同一个目标模型下各解码方法一致，不要求 Gemma 与 Qwen 输出相同。随机采样的分布等价不能替代本轮 greedy 的逐 token 验收；任何不一致都进入 debug，不修改判定标准使检查通过。

2026-10-21用户明确：目标是投机解码速度和接受率，动作错误若在后续工具调用中恢复，不判整条轨迹失败；错误、纠错生成和耗时全部保留。该说明取代历史零工具错误门槛，不改变逐token一致性、真实SD、资源完整性和指标trace要求。当前交付证据见[恢复验收与全矩阵核验](../../outputs/experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/README.md)。

## 文件与接口

- `sdbench/`：公共请求、输出、trace、指标、runner、worker 和后端适配。
- `tests/`：接受与纠正、EOS/长度截断、trace 统计、CLI 错误退出以及适配回归检查。
- `configs/`：两组方法矩阵、资源准备与 smoke 配置；每次运行保留快照。
- `scripts/`：资源准备、环境安装、GPU 等待、具名任务启动和 benchmark 入口。
- `envs/`：项目独立运行环境，README 说明基础解释器与创建方式；自动生成的内部文件不逐层维护文档。
- `third_party/`：固定提交的上游代码，原始 README 和独立 Git 信息保留。
- `outputs/`：按项目规范归档资源准备、测试、真实轨迹和回放验证；工具缓存也放在项目内。

公共请求至少含 `request_id`、`benchmark`、`task_id`、`turn_id`、`messages`、生成配置和图像路径；图像使用本地内容哈希追溯。响应包含 `output_token_ids`、`output_text`、`stop_reason`、模型/草稿/环境标识和计时。trace 记录周期号、候选、接受数量、纠正或 bonus token、提交 token、相应耗时及上下文/视觉输入量；指标缺失用显式状态表示，不填造零值。

## 任务清单

- [x] **1 资源盘点与准备。** 六份权重与六个代码仓库已准备，退出码 0；共享模型只读复用，上游版本与文件哈希已固定。证据见 [资源准备汇总](../../outputs/experiments/smoke/resource-setup/20261020-235730-prepare-sd-resources/summary.json)、[模型清单](../../models/manifest.json) 和 [代码清单](../../third_party/manifest.json)。
- [x] **2 环境隔离。** 三个独立环境安装与 import 检查通过；Gemma 为 Torch 2.9.1 / Transformers 5.10.2，Qwen 两环境为 Torch 2.7.1 / Transformers 4.51.3、4.54.0。共享 `vispyid` 环境只读，包清单与证据见 [环境汇总](../../outputs/experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/summary.json)。这一步不代表完整模型已通过 GPU 测试。
- [x] **3 公共测试协议。** schema、runner、CLI、逐周期统计及持久 worker/client 已实现并通过独立规格与质量复核。错误不能伪装成功，EOS/截断、逐请求 SD 证据、完整输入与指标复算均有 CPU 回归；计时用 `math.fsum` 消除跨 Python 内置求和差异。真实 GPU/Agent 证据另属任务 6、7。
- [x] **4 Qwen 适配。** ViSpec/HiViS真实投机过程与多图/多轮已接入，CPU复核通过。显式FP32下基础三请求及扩展四请求通过35项对照；Gemma生成的[四轮SWE固定观察回放](../../outputs/experiments/smoke/decode-consistency/20261021-020805-qwen-fp32-decode-matrix-replay/summary.json)通过20项对照。默认BF16分歧保留，BF16性能另行评测，实际InterLV Agent证据见任务6。
- [x] **5 Gemma 适配。** Transformers 原生目标与 EAGLE-3/DFlash 真实草稿已接入；原生 AR、公共循环 AR 与两种 SD 在文本、单图、图片历史三请求上通过 9 项逐 token 对照，见 [GPU smoke 汇总](../../outputs/experiments/smoke/decode-consistency/20261021-003851-gemma-decode-matrix/summary.json)。CPU 边界检查及两轮代码复核已通过；扩展发现全BF16数值分歧、纯FP16视觉溢出，均保留失败记录；显式文本/草稿FP16与视觉BF16的[七请求后续检查](../../outputs/experiments/smoke/decode-consistency/20261021-014215-gemma-fp16-vision-bf16-decode-matrix/summary.json)通过21项对照。随后真实SWE四轮交互与固定回放通过，Gemma回放新增12项逐token对照；后续实际InterLV覆盖及当前验收见任务6、7。
- [x] **6 benchmark 请求与 Agent。** SWE四轮真实交互已通过；两条InterLV轨迹均7轮正常解码，各6次成功工具调用，分别3/5次新图反馈及3/4次后续使用；首轮动作错误均在下一轮恢复。按用户明确的新口径独立重评通过，原failed/exit1及全部错误时间保留。状态感知工具与纠错反馈另通过69项CPU及独立复核，见[离线计划](interlv-level2-smoke.md)。
- [x] **7 GPU smoke 与 debug。** SWE四请求和InterLV七请求均覆盖十条路径；[跨运行核验](../../outputs/experiments/smoke/decode-consistency/20261021-152647-two-benchmark-coverage-audit/README.md)共110响应、88/88逐token/停止/处理器条件一致、44条真实SD、2576周期指标复算通过。Qwen文本/草稿FP32，Gemma文本/草稿FP32与视觉BF16；两组当前解码核心源码与对应证据匹配，历史低精度失败保留。真实Agent按当前恢复口径单独列于任务6。
- [x] **8 独立复核与交付。** [最新核验](../../outputs/experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/README.md)重新计算全部88/88对照、110响应、44条真实SD及2576周期指标；两条InterLV轨迹按恢复顺序和原始耗时重评通过。资源、环境、来源哈希、CPU改动及独立复核均已归档；新工具提示尚无额外GPU运行，不据此声称错误率改善或正式性能结论。

## 初始资源预算与运行约束

资源准备不使用 GPU；新增下载与环境占用初始上限 120 GiB，单次资源准备最长 6 小时，每个资源最多 2 次尝试。复用文件不复制权重。磁盘空间不足、文件校验失败或持续网络错误时先记录并诊断，不盲目重试。

工程 smoke 首先为单设备、单请求、最多 64 个新 token；每条组合先检查不超过 3 个请求。后续多图、多轮用新的有限运行明确上限。GPU 等待选择显存足够的设备，保留安全余量；不停止或修改他人进程，共享设备的耗时只作功能诊断。

AR Agent 开发轨迹沿用任务规划的总计 5 条、每条最多 30 次决策/20 分钟的建议上限。暂不启用付费搜索或评估服务；需要外部账户或付费服务时先完成不依赖它的工作并说明具体缺口。备用 VisualWebArena/OSWorld 的大型镜像待备用条件触发后准备。

截至2026-10-21上午的历史预算记录：已使用3条SWE开发轨迹（均进一步限制为四轮、每轮512token、任务300秒、全程600秒）：前两条动作格式失败保留；[第三条](../../outputs/experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/summary.json)通过四次模型/工具调用、三轮观察反馈和零解析错误的链路检查，未评判修复质量。之后已运行一条Gemma MMBC轨迹，8轮解码成功但搜索未获得新图像；最后一条Qwen多模态开发轨迹因第四轮预填充OOM结束，五条名额已用满；用户已授权在GPU3追加一条Qwen重跑，总上限6条。固定观察回放单独归档，不计为新的在线Agent轨迹，也不作为端到端Agent耗时。

MMBC 97个自动候选已全部离线复核，尚无充分证据满足原两次独立题外取图门槛；具体证据和已批准的v0.2修订见 [子集可行性记录](mmbrowsecomp-subset-feasibility.md)。开发ID77已被Gemma试跑，原题、答案及工具证据仍按私有协议保存。工程检查已接触的附图2、4另有开发使用记录，后续不纳入未接触的正式样本。

不依赖子集冻结的[网页与图片观测工具](web-observation-tools.md)已通过30项离线检查、独立规格/质量复核和四次真实公开样例调用；原始/解压字节与图片载荷去重均已核验。首次DNS与后续gzip失败完整保留。另补齐共用预算的Bing区域网页/图片搜索回调，13项回归及独立规格/质量复核通过；后续在线驱动12项回归通过，[实际搜索工具链](../../outputs/experiments/smoke/web-observation/20261021-032602-public-search-chain/summary.json)完成搜索、访问、搜图和取图四次调用，并保存四份完整工程请求与图片载荷。启动配置和区域重定向失败保留，成功结果经过独立字节、来源和历史核验。本轮无模型调用，不消耗Agent轨迹预算；MMBC候选来源访问和真实模型交互仍待验证。

资源准备、安装与每次 GPU 启动均使用唯一 RUN_TAG/LAUNCH_ID、具名 tmux、项目内日志、真实退出状态和 summary.json。正式性能比较另建 formal 计划，本轮 smoke/debug 不能转标签作为正式结果。

## MMBC阶段接入事项（历史记录，当前状态见任务清单）

MMBC真实Agent入口的冻结清单契约、工具接线、预算与验收统一见[入口说明](mmbrowsecomp-agent-smoke.md)。不依赖子集冻结的46项CPU检查、三份实际AR配置只读检查及独立复核均已通过；已执行Gemma原题轨迹但未获得新图片。DuckDuckGo网页搜索适配及独立复核已完成。Gemma原轨迹的回放为Qwen 40/40一致、Gemma 22/24一致；FP16数值分歧已定位，完整FP32回放24/24对照已通过。最后一条Qwen真实轨迹在第四轮预填充OOM，三次工具调用成功但无新图像；相同四请求随后在GPU3回放20/20一致。现有证据不满足完整benchmark验收，任务6、7、8保持未完成。

- 本地 Qwen 与 ViSpec 权重已核对哈希后复用；Gemma、HiViS 与其余草稿已下载并校验。
- Gemma 官方仓库可匿名读取；DeepSpec 与 Qwen 方法的依赖版本不同，采用统一协议、独立环境。
- HiViS 上游单图 mask 使用单个 `vision_start` 位置，多图需要明确修复并验证。
- AR 与 SD 的 generation config 必须显式统一；例如 Qwen 默认采样与 repetition penalty 不能与 SD 手写 argmax 混用。
- Docker 当前用户无 daemon socket 访问权限；这影响 SWE-bench 的容器执行，需要在接入阶段处理，不影响权重准备和模型解码验证。

## 2026-10-21精度与工具链补验

- Gemma文本/草稿FP32、视觉BF16、TF32关闭下，实际MMBC八请求[24/24一致](../../outputs/experiments/smoke/decode-consistency/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json)，实际SWE四请求[12/12一致](../../outputs/experiments/smoke/decode-consistency/20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json)。逐请求输出及逐周期指标已独立复算，未改宽比较规则。
- Qwen实际MMBC四请求在GPU3、65000MiB空闲门槛下[20/20一致](../../outputs/experiments/smoke/decode-consistency/20261021-094928-qwen-fp32-decode-matrix-replay/summary.json)，包含在线共享GPU0曾OOM的第四条输入。原八请求Qwen40/40也已通过。
- DuckDuckGo Lite网页搜索、PDF整页图像工具与通用动作参数说明均通过独立复核。两条实际MMBC轨迹仍无新增图像反馈；Qwen重复查询的工具历史已核对完整，不能用回放结果替代在线验收。
- 原5条在线开发预算已用满，用户已授权在GPU3追加1条Qwen在线重跑，总上限6条，具体配置与验收见[MMBC入口](mmbrowsecomp-agent-smoke.md#已批准的gpu3追加在线检查)。任务6、7、8仍未全部完成。

同一Gemma FP32模式的[文本/单图/历史图像加新图像三类基础检查](../../outputs/experiments/smoke/decode-consistency/20261021-095448-gemma-fp32-vision-bf16-decode-matrix/summary.json)补验9/9一致。四条worker均零退出，图像计数0/1/2与实际精度已核对；这些工程输入不能替代在线新图像反馈。


2026-10-21后续：[Qwen内存诊断](mmbrowsecomp-agent-smoke.md#qwen显存检查)显示原OOM请求在GPU3峰值活跃张量37.304GiB，单次加载、重复请求未见累积；AR草稿驻留和全段预填充输出存在额外开销。已授权的[GPU3第六条在线轨迹](mmbrowsecomp-agent-smoke.md#gpu3追加运行结果)完成8轮无OOM、worker退出0，但重复搜索未产生新图像，Agent验收仍失败。当前在线预算6/6已使用；任务6、7、8保持未完成，不把资源问题解决视为整个研究环境验收完成。


## MMBC阶段剩余验收与执行顺序（历史记录：2026-10-21上午）

独立只读审计确认资源/环境已齐备、抽查84条响应的token与指标可复算，但仍需完成以下工作：

1. 最新Qwen八轮完整请求的[十路径固定回放](../../outputs/experiments/smoke/decode-consistency/20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay/README.md)已通过：64/64项比较、80条响应、32条真实SD响应；token、指标及源码快照核验完成，十个worker与launcher退出0。
2. JSONL边界修复已通过[55项CPU回归与双审查](../../outputs/experiments/smoke/trace-integrity/20261021-111419-jsonl-record-integrity/README.md)：输入按LF边界读取，输出使用可逆ASCII转义，完整保留Unicode文本、token及失败证据。已验证输入/输出/嵌入请求、失败后继续、矩阵集成和现有保护；解码逻辑及指标未变。
3. Gemma最终文本/草稿FP32、视觉BF16模式[四条扩展输入](../../outputs/experiments/smoke/decode-consistency/20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay/README.md)已通过12/12比较：同轮两图、显式EOS、token抑制与原SWE初始请求；16响应/8SD，trace复算通过，不占在线名额。
4. [Qwen离线动作诊断](../../outputs/experiments/debug/agent-action-policy/20261021-105651-qwen-search-loop-policy/README.md)已结束：一个通用提示增量在早期历史转为访问真实结果URL，但晚期仍重复搜索；两例均正常解码/EOS。没有工具调用或生产提示修改，不认定循环问题已解决，也不算新图像反馈通过。
5. 新图像进入后续模型请求的真实MMBC验收仍缺失，6条在线预算已用满。完成可独立推进的修复与诊断后，依据具体结果提出有限追加运行；预算未增加前不启动第7条，也不降低验收条件。

用户追问结果页访问后，额外做两次有界工具诊断（不调用模型）：选中URL在原配置下本地DNS失败，单独显式配置该精确主机代理解析后返回HTTP200和可提取PDF。独立[离线证据复核](../../outputs/experiments/debug/web-network/20261021-112601-result-access-evidence-review/README.md)确认真实PDF文字。原代理诊断脚本只识别HTML导致失败误判，原退出状态保留。此结果揭示现有精确主机配置不能覆盖所有搜索候选；不据此自动放开其他主机或将无访问动作的原模型循环归因于访问失败。


## 默认入口与已验收配置同步（2026-10-21）

继续执行既有统一环境目标时发现：`prepare_decode_smoke.py` 的默认参数及 `configs/decode-matrix.json` 仍保留早期 BF16/GPU0，而当前已验收配置和用户资源选择均已变化。这会让文档里的默认命令重新生成未通过扩展一致性检查的配置。

设计沿用已经通过真实权重检查的设置：十条路径默认文本/草稿 FP32，Gemma 视觉 BF16；物理 GPU3 的固定 UUID，最少空闲65000MiB。保留显式精度/GPU参数用于诊断。无需新增推理算法，也不改变请求预算、缺图门槛、模型权重或历史运行。相比要求每次填写全部参数，修正默认入口可直接避免复用旧配置；相比删除BF16选项，保留显式诊断入口便于追溯已有数值问题。

执行位置：更新 `scripts/decode/prepare_decode_smoke.py`、`configs/decode-matrix.json`；回归放入已有 `tests/test_fixed_request_replay.py`，不新增独立文档目录。项目根目录非Git仓库，继续用源码哈希归档，不初始化或提交其他项目。

- [x] 先补充失败回归：默认gemma/qwen/all生成正确GPU与精度；矩阵默认值对应已验收设置；显式BF16及GPU覆盖准确写入；无关模型组的显式参数在创建归档前拒绝。
- [x] 将CLI精度参数的“未传入”与显式值区分；默认采用上述已验收设置。所有Qwen路径均覆盖精度和对应显存门槛，避免基础矩阵改为FP32后显式BF16仍遗留FP32。运行名称只包含实际选中的模型组精度。
- [x] 运行 `PYTHONPATH=tests python -B -m unittest tests.test_fixed_request_replay tests.test_decode_launcher tests.test_runner -v`，保留RED/GREEN日志与配置生成证据。该命令只验证CPU与合成输入，不加载模型或执行Agent。
- [x] 同步脚本/配置/测试README，检查默认命令与元数据一致；把完成与尚缺真实InterLV视觉交互证据分别记录，不将CPU检查当作完整benchmark通过。

证据：[修改前失败回归](../../outputs/experiments/debug/decode-consistency/20261021-141025-decode-defaults-regression/README.md)保留原始配置；[修改后23项CPU检查](../../outputs/experiments/smoke/decode-consistency/20261021-141141-decode-defaults-cpu/README.md)与独立复核均通过。首次组合调用未设置测试辅助模块搜索路径的[导入失败](../../outputs/experiments/smoke/decode-consistency/20261021-141111-decode-defaults-cpu/README.md)单独保留。本次没有GPU、模型、网络或真实Agent调用。

历史接入过程：InterLV后续按[当前图片排除规则](interlv-level2-smoke.md)执行：用户已允许排除唯一缺图Q5628230的题目依赖，58项CPU检查和独立复核通过，图像编码修复与1024批量检查通过，新版全文本/图片索引已在GPU3禁网完成并通过核验。原始KB不变，保留missing=1统计；没有直接命中的题目，运行中若文本检索命中该实体则停止并排除。真实Agent已完成7轮解码和3次新图反馈，但1次工具动作错误使严格smoke失败；完整7请求的Qwen六路径固定回放已通过35/35对照，42响应/14条真实SD，651周期指标已复算；Gemma的InterLV扩展随后也通过21/21；严格Agent追加轨迹仍failed，任务6及整体交付验收尚未通过。

15:31的[历史完成性审计](../../outputs/experiments/smoke/decode-consistency/20261021-152647-two-benchmark-coverage-audit/completion-audit.json)因零工具错误门槛保留未完成。用户随后明确恢复后的动作错误不应影响解码评测验收，当前以[新口径审计](../../outputs/experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/completion-audit.json)为准；历史记录不改写。
