# 项目文档索引

**实验一诊断（2026-10-30）**：[加速差距复核](research/success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)已完成，零新增推理。ALFWorld的长输入/短输出与逐轮全量prefill解释了大部分模型总加速差距；统一双卡放置后结论不变，纯解码收益接近。统计、诊断图及因果解释边界见该专题，跨轮缓存修改仍暂停。

**第二组最新进度（2026-10-30）**：[固定100题正式历史对照](../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/README.md)于01:21:21 +08:00退出0：28404响应、18936精确方法对照全部完成，无重试；[完成核验](../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/completion-verification.json)已通过。ScienceQA100与BALROG完整/去历史三条件的正式测量均已完成；模型总耗时加速比约为静态1.53–1.54×、完整历史1.176×、去历史1.572–1.574×。源任务28成功/72失败，统计口径与限制见[权威方案](research/multimodal-agent-transfer.md)。

**最新进度（2026-10-28）**：[成功任务扩充实验](research/success-conditioned-agent.md)已于**10月27日02:32:31 +08:00正常完成**，BALROG、ALFWorld各100题三方法全部成功，共600条选中正式轨迹（含继承结果）。[独立完成核验](../outputs/experiments/debug/success-conditioned-agent/20261028-095226-completed-success-subset-audit-7eb812/summary.json)已退出0，原始指标、环境成功事件及全部14个作业/worker退出记录通过；无待续跑任务，8张GPU空闲。[正式完成入口](../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/completion-verification.json)。

**历史进度（2026-10-26 09:10 +08:00）**：成功任务扩充已筛得BALROG累计100题、ALFWorld累计80题，新增题的三方法复核尚未完成。原扩充运行因ALFWorld同一长输入在新worker中仍OOM于08:47退出1；[恢复检查](../outputs/experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/summary.json)通过后，[正式续跑](../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/README.md)于09:10启动。保留339条已完成的新候选结果和3条中断前缀，重复OOM单列资源失败，FP32、样本/token预算和剩余2次OOM重试不变。口径及入口见[成功子集专题](research/success-conditioned-agent.md#2026-10-26-容量故障与续跑)。

当前主线是 [BALROG 跨服务器复现](research/cross-server-reproduction.md)：五种离线游戏、100 个固定种子、三种解码方法。可移植输入见 [repro/](../repro/README.md)，仓库发布计划见 [实施记录](research/repository-reproduction-plan.md)。

**本机进度（2026-10-24 19:32 +08:00）**：用户已明确取消今后的固定实验运行时限，见[项目规则](../AGENTS.md)与[8×A40双卡复现](research/a40-paired-reproduction.md)。[新正式续跑](../outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/README.md)已启动，继承280/300条终止轨迹，仅处理剩余20条；正式控制器、卡组及恢复监督器均无固定截止时间，保留FP32、贪心参数、样本/token/轮次和最多3次OOM恢复限制。44项CPU回归、100初态/动作、48个GPU短响应及全部精确比较通过，2个中断状态回放通过。四组已启动并进入预热/正式生成，已产生新响应；进度见[最新汇总](../outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/summary.json)。旧运行因原24小时时限退出75的记录保留。

以下旧阶段的“当前状态”描述属于当时的研究记录；实际最新本地状态以 outputs 索引和对应 run.json/summary.json 为准。历史本地产物未随 Git 发布，clone 后相关历史链接需要原服务器归档。

**SWE本机测试（2026-10-24 20:13）**：[启动预检](../outputs/experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/summary.json)退出1，namespace创建被系统拒绝，bwrap、容器执行入口及SWE数据/工具环境缺失，尚未调用模型或进行官方评分。下一步需要平台提供支持隔离执行的环境，详细证据与复检命令见[SWE本机环境说明](research/swe-dev-environment.md)。BALROG续跑未中断。

本目录保存研究参考、环境与操作说明以及实验专题文档。项目约束以根目录的 [AGENTS.md](../AGENTS.md) 为准。

**当前运行（2026-10-22 18:54）**：[BALROG五任务正式实验](research/balrog-easy-games.md)已重新启动；5类各20题交叉，共100题×AR/EAGLE-3/DFlash，64轮/8192 token/temperature0/rep1.0/GPU3。使用同一100样本建立独立新运行，历史2048运行与旧InterLV/SWE保持停止。进度见实时状态（本机待恢复：`../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/live.json`）和汇总（本机待恢复：`../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/summary.json`）。

## 项目目录导航

| 目录入口 | 内容 | 查阅时机 |
| --- | --- | --- |
| [docs 文档目录](README.md) | 文档索引、论文写作参考及后续专题说明 | 查找项目说明或新增文档时 |
| [refs 参考资料目录](../refs/README.md) | 外部参考资料；[papers/](../refs/papers/README.md) 为论文 PDF 本地语料（91 篇，含清单） | 精读论文、核对方法与数字时 |
| [scripts 脚本目录](../scripts/README.md) | 工具脚本（论文抓取）与后续实验启动脚本 | 抓取论文、启动实验时 |
| [outputs 产物目录](../outputs/README.md) | 按 formal、smoke、debug 分类的实验产物索引 | 启动实验、查找结果或整理产物时 |
| [models 模型权重](../models/README.md) | 目标与草稿权重、共享模型入口及文件校验清单 | 选择模型或核对权重版本时 |
| [third_party 外部实现](../third_party/README.md) | 固定提交的上游评测与方法代码 | 接入基线或核对实现时 |
| [configs 运行配置](../configs/README.md) | 资源清单及后续方法矩阵与 smoke 参数 | 检查运行输入或添加测试配置时 |
| [envs 推理环境](../envs/README.md) | 按上游依赖隔离的推理环境及共享基础环境说明 | 安装依赖或选择实际解释器时 |
| [sdbench 公共测试代码](../sdbench/README.md) | 请求、逐周期 trace、指标与输出一致性协议 | 接入解码后端或核对指标定义时 |
| [tests 回归检查](../tests/README.md) | 公共协议和适配逻辑的 CPU 检查 | 修改实现、验证错误处理与统计时 |

## 研究与写作参考

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [writing/ 论文写作](writing/README.md) | 论文结构、论证组织、语言风格及稿件修改参考 | 学习写作方法或新增写作主题文档时 |
| └ [AI 实验论文的整体架构与写作风格参考](writing/ai-paper-structure-and-style-guide.md) | 论证结构、章节职责、段落衔接、英文表达、降低防御性写作、图表、提纲和自查清单 | 起草论文、组织实验叙事或修改稿件时 |
| [surveys/ 文献调研](surveys/README.md) | 外部研究现状与相关工作梳理（当前：多模态 Agent 投机解码） | 确定课题方向、查找相关工作和参考文献时 |
| └ [多模态 Agent 投机解码调研](surveys/multimodal-agent-speculative-decoding.md) | 交叉矩阵、候选切入方向、开放问题、检索方法与参考文献 | 同上 |
| [research/ 研究规划](research/README.md) | 本项目的研究定位、研究问题与分阶段推进规划 | 明确研究重点或细化实验方案时 |
| └ [长程多模态 Agent 投机解码三步研究规划](research/long-horizon-multimodal-agent-sd-plan.md) | 目标定位、现有方法的收益评估、退化原因分析与针对性算法设计 | 推进研究或组织论文贡献时 |
| └ [第一步资源准备与兼容性检查](research/stage1-resource-setup.md) | 第一组32768输出/65536上下文预算、thinking接入状态、现成草稿约束及历史资源矩阵 | 细化首轮实验、核对模型和后端或准备资源前 |
| └ [多模态 Agent 主任务与备用任务规划](research/multimodal-agent-benchmark-plan.md) | MM-BrowseComp 图像检索子集筛选、Agent 协议与评测；VisualWebArena、OSWorld 备用条件 | 构建任务子集、接入检索工具或制定正式评测协议前 |
| └ [统一投机解码测试环境实施计划](research/unified-sd-implementation-plan.md) | 已授权的资源准备、后端适配、输出一致性、指标与 trace 验收 | 推进工程实现或核对是否完成用户目标时 |
| └ [Benchmark 数据与初始请求契约](research/benchmark-data-contract.md) | 固定 SWE dev、MMBC 初筛候选、评分字段隔离与数据检查证据 | 构建 Agent 输入或核对数据可用范围时 |
| └ [MM-BrowseComp 子集可行性复核](research/mmbrowsecomp-subset-feasibility.md) | 候选复核证据与已批准的v0.2视觉依赖门槛 | 冻结MMBC开发集前 |
| └ [SWE真实Agent smoke](research/swe-agent-smoke.md) | 单任务模型与工具交互、预算及原始轨迹归档 | 准备或检查真实文本Agent轨迹时 |
| └ [MM-BrowseComp真实Agent入口](research/mmbrowsecomp-agent-smoke.md) | 冻结开发清单、图像工具反馈、启动预算和完整轨迹验收 | 准备或检查真实多模态Agent轨迹时 |
| └ [持久 worker 与 Agent 客户端](research/persistent-worker-client.md) | 同一模型进程的逐轮请求、输出trace、超时和错误处理 | 接入Agent驱动与固定观测回放时 |
| └ [SWE开发仓库与工具环境](research/swe-dev-environment.md) | 固定源码、CPU依赖、隔离与证据 | 接入SWE工具执行时 |
| └ [网页与图片观测工具](research/web-observation-tools.md) | 静态网页、图像观测、搜索回调的接口、预算及验证证据 | 接入多模态Agent观察时 |

## 实验入口

Gemma原生工具与thinking续接已接入两场景驱动，并通过126项CPU与独立复核。新InterLV轨迹前4轮均有非空思考、无动作错误，第5次请求600秒超时，完整轨迹仍failed；前2条请求的四路径回放8响应、6/6一致。状态与限制见[InterLV专题](research/interlv-level2-smoke.md)，资源选择见[资源规划](research/stage1-resource-setup.md)。当前主任务为InterLV-Search Level 2与SWE-bench；多模态专用SD的现成推理草稿仍有选型缺口，历史失败证据保留。

2026-10-22：[InterLV超时重试策略](research/interlv-level2-smoke.md#两分钟请求超时与整条重试)已接入当前原生工具准备入口，单轮120秒，首次加最多3次整条重试，成功作为最终选中结果并保留失败记录及成本。119项CPU与独立复核通过；GPU3的新重试组（本机待恢复：`../outputs/experiments/smoke/interlv-agent/20261022-000940-interlv-gemma-timeout-retry-bba4f0df/README.md`）已结束：共4次均在第五轮120秒超时，达到重试上限停止，selected_run=null；组总墙钟1340.53秒，原超时原因仍未确定。

| 项目 | 入口与当前状态 |
| --- | --- |
| 环境与版本 | [环境说明](../envs/README.md)、[模型清单](../models/manifest.json)、[代码清单](../third_party/manifest.json) |
| 解码与trace协议 | [公共API和指标](../sdbench/README.md)、[持久worker](research/persistent-worker-client.md) |
| 实际benchmark回放 | 最新原生协议核验（本机待恢复：`../outputs/experiments/smoke/decode-consistency/20261021-233845-gemma-native-tools-validation/README.md`）：2条InterLV请求、四路径8响应、6/6一致；旧两场景thinking 24/24及非thinking 88项对照保留 |
| 真实Agent | [InterLV](research/interlv-level2-smoke.md)新原生轨迹前4轮思考与调用正常，第5轮超时，完整验收未通过；[SWE](research/swe-agent-smoke.md)只更新驱动，本次没有新增真实轨迹 |
| 工具状态与纠错 | 初始不声明以图搜图，真实图片返回后按状态提供；Gemma使用结构化reasoning/tool_calls及关联tool反馈，解析仅补入实际预填thought前缀，原始token/耗时不改 |
| 可复用检索索引 | InterLV索引v2（本机待恢复：`../outputs/data/interlv-search/mkgw-qwen3-index-v2/README.md`）：14943文本/12372图片向量，读取前核对版本与哈希 |
| smoke准备命令 | `python scripts/decode/prepare_decode_smoke.py --family gemma`；family可选qwen/all，实际配置及GPU3入口见[脚本说明](../scripts/README.md) |
| 正式评测与训练 | [当前2048/rep1.08配置](../configs/stage1-formal-gemma-200-interlv-first-2048-rep108.json)：每集200题，InterLV优先，三种方法；该8192运行已停止；最新2048运行也于15:01:44按用户要求停止，当前无正式任务运行；全部已有指标保留 |
| 总体完成状态 | [实施计划](research/unified-sd-implementation-plan.md)维护任务清单；[产物索引](../outputs/README.md)维护结果、日志与真实退出状态 |

## 文档组织

本目录根层维护文档索引，专题内容按用途归入以下子目录：

- [writing/](writing/README.md)：论文结构、论证与语言风格等写作参考。
- [surveys/](surveys/README.md)：文献调研，一个研究主题一个文件。
- [research/](research/README.md)：研究定位与阶段规划，按研究主题组织。

新增内容优先补入已有同主题文档；需要独立文档时放入对应分类，并同步更新该目录 README 与本索引。环境与操作类说明按实际内容建立分类目录，并维护其 README。移动文档时，在所属分类的 README 记录旧路径与新入口。

网络补充：[公开结果HTTPS DNS接入计划](research/web-dns-resolution-plan.md)记录当前结果页DNS问题的修复规格与验收，不增加在线模型轨迹预算。

当前多模态任务为 [InterLV-Search Level 2 离线试跑](research/interlv-level2-smoke.md)，Level 3 延后。12,372张图片及14,943条文本的索引已持久化，唯一缺图Q5628230按用户授权排除。当前解码环境与恢复验收结果见上表；历史MMBC、低精度失败和原始Agent退出状态继续保留。

正式规模工作已获授权：[第一组正式规模实验](research/stage1-formal-evaluation.md)维护各200个SWE-bench Verified和InterLV正式任务（共400题/1200个运行项）、抽样规则与正式启动状态。

环境实施：[官方SWE OCI环境](research/swe-oci-environments.md)记录无管理员镜像准备和沙箱检查要求。

正式运行入口：[批量控制器](research/formal-runner.md)记录配置、恢复及逐次失败成本；真实启动仍须先完成GPU和工具环境检查。

工具实现：[正式Agent工具资源](research/formal-tools.md)记录官方SWE沙箱与共享InterLV索引的接口、预算和验收。

正式准备进展：500个SWE镜像digest全部固定；官方开发rootfs已解包并通过两次独立沙箱检查（本机待恢复：`../outputs/experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/README.md`）。长上下文容量和GPU检索回迁（本机待恢复：`../outputs/experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/README.md`）已通过；首次完整控制器smoke保留两次超时后主动中断，新的4轮集成检查（本机待恢复：`../outputs/experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/acceptance.json`）已6/6通过；长输入后目标闲置CUDA缓存归还已通过24K联合检索复验（本机待恢复：`../outputs/experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/summary.json`），固定输入回放（本机待恢复：`../outputs/experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/summary.json`）也已8响应/6组比较通过；首次准备使用[旧正式配置](../configs/stage1-formal-gemma.json)；最新授权的预算与运行状态见[正式计划](research/stage1-formal-evaluation.md)。

控制器开发集成：六个task-method的冻结smoke（本机待恢复：`../outputs/experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/README.md`），GPU启动状态以该目录launches与summary为准。

长上下文容量：32K四路径检查（本机待恢复：`../outputs/experiments/smoke/decode-consistency/20261022-004750-gemma-32k-capacity/README.md`）已通过，8条响应、6/6一致。此为容量与一致性smoke，不能当作正式速度结果，也不代表全部请求可在120秒内完成。

当前运行状态：rep1.08正式运行（本机待恢复：`../outputs/experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/README.md`）已开始真实推理，首题InterLV AR返回655 token/EOS，逐请求指标有效，后续轮次继续。旧8192/rep1.0运行已停止并保留32条响应及全部指标。

当前正式策略：[8192配置](../configs/stage1-formal-gemma-200-interlv-first-8192.json)取消请求/轨迹时限，截断或普通任务失败后保留解码指标并进入下一题；[控制器说明](research/formal-runner.md)维护统计口径与实现记录。

当前正式运行：[Gemma重复查询防护与2048配置](research/gemma-greedy-repetition.md)通过执行防护及指标保留验收。新运行 `20261022-145628-stage1-gemma-2048-queryreuse` 已于15:01:44按用户要求停止，温度0、rep1.08、每轮2048；旧8192运行保留。思考文本循环仍可能发生，达到上限后保存指标并进入下一题。

2026-10-22 15:01:44 +08:00：按用户要求停止；控制器退出130，所属worker和tmux会话均已退出。已开始1个运行项，完成0个；已有输出、日志和指标保留，未经重新授权不续跑。

- [BALROG/Crafter 与 SGLang 接入](research/balrog-sglang-integration.md)：替代环境与推理框架接入，当前环境准备/兼容性阶段；旧正式实验保持停止。

- [BALROG基础游戏部署](research/balrog-easy-games.md)：低难度BabyAI/Baba Is AI与Crafter备用；部署、环境入口及状态。

- [本机8×A40双卡复现](research/a40-paired-reproduction.md)：本机部署、四组并行、网络诊断与验收入口。

- [ALFWorld文本接入](research/alfworld-text-experiment.md)：用户选择的纯文本Agent场景，沿用BALROG模型与解码条件；环境、数据、开发检查及可比范围。

2026-10-24 20:32：[ALFWorld文本版](research/alfworld-text-experiment.md)环境与游戏包已部署，六类任务CPU动作检查通过；[三方法GPU开发检查](../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/README.md)已在空闲GPU0/5启动。既有BALROG继续运行，未更改其核心源码或冻结配置。

2026-10-24 20:35：ALFWorld三方法短解码6响应、4组精确比较通过，[开发Agent运行](../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/README.md)已自动进入完整轨迹阶段，尚未结束。

2026-10-24 20:52：ALFWorld三方法完整开发轨迹均成功结束。按用户授权，[100任务×三方法正式运行](../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/README.md)的自动衔接控制器已启动；CPU准备100个初态，随后等待BALROG全部成功退出，每5秒检查，满足条件后使用四组双卡启动300条正式轨迹。协议见[ALFWorld专题](research/alfworld-text-experiment.md)。

2026-10-24 20:55：ALFWorld正式100个任务初态已全部冻结；自动控制器已进入等待状态，确认ALFWorld三方法测试通过，BALROG仍为294/300。满足BALROG完整退出门槛后自动启动，不需再次授权。

2026-10-25 16:58：[BALROG正式结果](../outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/summary.json)已300/300退出0，三方法各25/100成功；ALFWorld正式299/300，最后一条AR继续。各方法任务结果和98个同可见轨迹任务的模型计时见[阶段复核](../outputs/experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/summary.json)，仍有1条8-token思考差异待复核。

2026-10-25 17:04：[成功轨迹与全部轨迹分组分析](../outputs/experiments/debug/alfworld-text/20261025-170403-success-vs-all-performance-b08015/summary.json)已退出0，零新增模型调用。ALFWorld 98个可比任务的EAGLE-3/DFlash模型加速比为2.08/2.46倍，其中56个成功任务为1.71/1.98倍；BALROG按可见输出和分层配置严格配对后也呈相同趋势。统计边界、分组数量与限制见[ALFWorld专题](research/alfworld-text-experiment.md)和[BALROG专题](research/a40-paired-reproduction.md)。

2026-10-25 19:02：原ALFWorld于17:39:03退出0，已300/300，三方法各56成功、41输出上限、3轮次上限。按用户新授权，[成功任务扩充运行](../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/run.json)已启动：DFlash单方法筛选BALROG至多300个新候选、ALFWorld剩余34 unseen＋140 seen，目标各累计100个成功任务；只有入选新题补跑AR/EAGLE-3。持久worker调度、上限和筛选偏差见[专题说明](research/success-conditioned-agent.md)。

2026-10-26 09:19：[筛选历时复核](../outputs/experiments/debug/success-conditioned-agent/20261026-091951-balrog-alfworld-screening-workload-7afda5/summary.json)已核对339条原始DFlash轨迹并退出0。ALFWorld单题平均模型耗时约BALROG的1.64倍，主要额外开销来自多轮历史prefill；此前三组对一组的资源分配放大了进度差距。详见[成功子集专题](research/success-conditioned-agent.md#筛选历时差异复核2026-10-26-0919)。

2026-10-26 11:09：[剩余工作估时](../outputs/experiments/debug/success-conditioned-agent/20261026-110904-remaining-work-eta-bc425e/summary.json)已归档：当前83个ALFWorld成功任务，BALROG AR/EAGLE-3分别16/75、15/75；按现有四组调度估计剩余约18小时，条件与不确定性见[成功子集专题](research/success-conditioned-agent.md)。

第二组当前进展：MSD筛选45个候选/8成功记录保留；已授权HiViS与HiViS＋ViSkip全部重新运行，统一65535总上下文。实时入口与验收边界见[实验二专题](research/multimodal-agent-transfer.md)。


日志维护：[2026-10-28过期日志清理](../outputs/logs/index/20261028-194447-obsolete-log-cleanup/README.md)记录授权范围、逐文件删除映射和验证；查询历史日志缺失原因时查阅，正式原始结果及当前运行日志保持。


实验二阶段性分析：[HiViS成功/失败任务对比](../outputs/experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/summary.json)冻结224个已结束候选，以同一修复实现的39成功/176失败任务比较接受率、接受长度和吞吐；无新增推理，不是AR配对加速比。
