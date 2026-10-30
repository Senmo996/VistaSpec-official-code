# InterLV-Search Level 2 离线接入与试跑

2026-10-21 用户决定：先尝试 Level 2，网络问题解决后再加入 Level 3。SWE-bench 文本任务、两组目标模型和 SD 方法保持现有选择；本轮不启动 Level 3、MM-BrowseComp 在线模型轨迹或 DNS 修复。

最新变更（2026-10-22）：新InterLV单轮生成期限为120秒，当前Gemma原生工具准备入口默认生成“首次+最多3次超时重试”的运行组，详见[两分钟请求超时与整条重试](#两分钟请求超时与整条重试)。尚未用新策略启动GPU轨迹，下文600秒为历史预算。

2026-10-21 输出预算更新：新准备请求采用每轮 32768 新 token、65536 总上下文，详见[当前预算与接入状态](stage1-resource-setup.md#第一组恢复与输出预算更新2026-10-21)。新快照先验证历史源配置，再覆盖副本的上下文额度，原配置不改写；当时7 轮、600 秒单请求、1200 秒轨迹等限制保持不变。驱动新增 `--gemma-thinking`：使用固定 Gemma AR 配置和 `envs/gemma`，提示允许原生思考、最终输出单个 JSON；解析器另兼容单个原生函数调用，原始文本/计时不改写，并使用独立一次性预约。未指定该选项时保留历史 Qwen 路径；本轮 GPU 验证单独归档。下文原始运行预算及历史配置保留。

## 目标与范围

**2026-10-21 用户最新验收说明：研究目标是投机解码速度和接受率，工具动作出错后若后续调用成功，不判整条轨迹失败。** 本说明取代下文历史“零工具错误”门槛。错误、纠错生成和工具耗时保留在完整轨迹及端到端时间中；模型/worker失败、资源排除、无实际图像反馈或未恢复的动作错误仍单独报告。旧运行的退出码与旧汇总不改写，按新口径另建评估记录。

先验证真实的“模型生成检索动作 → 本地检索 → 返回图片 → 模型继续生成”闭环，再固定实际请求，比较同一目标模型的 AR 与 SD 输出。Level 2 的论文协议为 7 次交互；它提供多轮视觉检索场景，本轮少量任务不作为长程退化或加速显著性的统计证据。

依据：[论文](https://arxiv.org/html/2605.07510v1)、[官方代码](https://github.com/hbhalpha/InterLV-Search-Bench)、[Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)。InterLV 代码固定为 `307187ff12ce86c2329c81708424f80abf850d14`。论文包含 225 道 Level 2 题目，使用 14,943 个实体的本地知识库。

**当前图片规则（2026-10-21 用户后续调整）：无法恢复最后一张时，排除需要该图的题目后继续。** 原先“全部12,373张齐全后再试跑”规则已被这一明确授权替代。只允许公开KB实体Q5628230这一项例外；其他新增缺图、损坏或来源变化仍阻止运行。重建图单独标注，不报告原始基准准确率。

## 实施顺序与验收

1. **资源审计与冻结。** 获取固定代码和加密 Level 2，记录文件哈希；仅在本地私有文件解密，模型输入与答案分开。检查所有 KB 图像引用、原始图片与映射文件来源。缺图不得静默变成零向量或按答案筛掉检索干扰项。无法恢复的原始图片作为资源缺口报告；重建图片必须另标数据版本，不能声称复现原始基准。
2. **本地检索。** 复用官方 Qwen3-VL-Embedding-2B，冻结权重、处理器、指令、索引与排序规则。文本检索、文本搜图、图像搜图均只能访问本地文件；不允许运行时下载、远程工具或外部裁判。完整知识库用于检索，开发题划分只影响问题集合。
3. **统一 Agent 适配。** 接入现有持久 worker，保存完整消息及实际图片哈希；检索耗时与生成耗时分开。工具与历史窗口差异相对上游明确记录，所有解码方法使用相同协议。CPU 回归覆盖缺图、无网络、答案隔离、工具反馈及预算终止，再做独立规格与质量检查。
4. **有界 GPU 试跑。** 首先使用 Qwen2.5-VL AR（用户指定 GPU 3）完成一条开发轨迹；成功后优先回放该轨迹的 Qwen 请求，检验 ViSpec、HiViS 的输出一致性和真实 SD trace。Gemma 组留到这一步通过后的统一矩阵扩展。没有新图片反馈不算闭环验收成功；不自动换题追求成功。
5. **归档。** 每次运行先写 run.json，保存命令、配置、数据版本、日志、退出状态与 summary.json，更新产物索引。本轮全部属于 smoke/debug，不汇报为正式性能结果。

## 原始 smoke 预算（已执行）

- 资源准备：CPU 下载，新增磁盘暂定不超过 20 GiB，最长 2 小时，每资源最多 2 次尝试；先核实体积再下载大文件。若原始图片包超过范围，先报告实际体积。
- 开发任务：用固定种子或稳定 ID 哈希选 1 道，不依据答案、难度或模型成功率挑选；在解码前冻结，退出后不自动重试。正式评测排除该开发题。
- Agent：最多 7 次交互，每轮最多 512 个新 token，单次生成最多 600 秒，整条轨迹硬上限 1200 秒。图片/上下文上限须在启动配置冻结，越界明确失败，不悄悄丢弃历史。
- GPU：仅物理 GPU 3，UUID `GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7`；各目标 worker 串行。沿用已验收的正确性精度：Qwen FP32；Gemma 文本/草稿 FP32、视觉 BF16，TF32 关闭。
- 裁判：首轮不调用外部付费裁判；任务答案质量与运行管线验收分开，暂不提供官方语义正确率。
- 固定观测回放：仅在真实视觉反馈闭环通过后启动 Qwen 六路径，最多 7 个请求、每路径 600 秒、总计 1 小时，不重试；本轮不自动启动 Gemma。

## 当前状态

截至 2026-10-21 13:09，本轮完整审计已结束：**12,372 / 12,373 张声明图片可解码且哈希已记录，缺 1 张、损坏 0 张**。14,943 个实体及原始 KB 文本逐字节保留，原始无图的 2,570 个实体仍保留文本。来源构成为原始 ZIP 匹配 7,692 张、Wikimedia 恢复 4,649 张、人工核对公开来源 31 张。

**当前：可复用索引v2已完成；InterLV十路径回放56/56一致，与SWE合计88/88。用户明确允许动作错误恢复后继续计入解码评测，两条真实轨迹经[独立重评](../../outputs/experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/README.md)均通过：各7轮正常解码、6次成功工具调用，首轮动作错误均在下一轮恢复；所有错误、耗时和原始failed/exit1记录保留。状态感知工具与纠错反馈已实现，69项CPU检查及独立复核通过；未新增GPU轨迹，也未测量新提示的错误率改善。** 唯一缺图仍是公开KB的H. Fowler Mear（row_index=10405）；按已授权排除规则处理，现有图片与索引继续复用。

- [完整审计与运行汇总](../../outputs/experiments/smoke/interlv-resources/20261021-130351-interlv-full-image-audit/summary.json)：资源合并/审计程序退出 0，但 `check_conclusion=failed`、`ready_for_index=false`；不能算试跑通过。
- [重建快照 v6](../../outputs/data/interlv-search/mkgw-reconstructed-v6/README.md)：完整 KB、实际图片、逐文件哈希与来源链；[缺图清单](../../outputs/data/interlv-search/mkgw-reconstructed-v6/missing-assets.json)记录唯一未恢复项。
- [来源调查与拒绝记录](../../outputs/experiments/smoke/interlv-resources/20261021-130351-interlv-full-image-audit/results/source-investigation.json)：记录占位图、同名人物、错配画面和历史页面检查。人工补图曾拒绝一张目录标题正确但画面不可信的电影图片，改用 DIF/filmportal 的明确档案来源。

代码、冻结开发划分、独立检索环境与编码权重已就绪。原始 MKG-W ZIP 已完整下载并校验（6,422,519,900 字节），15,000 条实体映射覆盖全部 KB。图片版本通过硬链接复用已验证字节；本轮数据、检索权重和新增环境合计约 12.5 GiB，未超过 20 GiB 资源预算。

官方仓库未附图片目录，缺少 README 引用的 ent_links.txt 和 examples/build_local_kb.py。已从 [MMRNS 原始发布](https://github.com/quqxui/MMRNS) 找回映射和图片包。原始包同实体多张图片的选择、Wikipedia/Wikidata 补图、[Beyond Images 公开图片元数据](https://huggingface.co/datasets/pengyu3/beyond-images-enriched) 及人工公开来源均记录独立证据；无法证明与 InterLV 原选图相同，因此即使补齐，本版本也不报告官方语义正确率。

首次并发补图在原图 URL 上出现越来越多的 HTTP 429，已停止并归档；后续使用两个下载线程、全局请求间隔并遵守 Retry-After。标准缩略图尺寸和限流处理依据 [Wikimedia 缩略图说明](https://www.mediawiki.org/wiki/Common_thumbnail_sizes) 与 [请求限流说明](https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits)。本轮下载任务均已结束；索引与 Agent 后续运行必须禁网。

所有来源与候选版本见 [数据索引](../../outputs/data/interlv-search/README.md)，历次成功、失败、中断及最终门槛未通过的记录见 [产物索引](../../outputs/README.md)。

### 首轮实现参数

首轮是统一接口工程 smoke：复用项目 JSON 单动作 Agent 协议和完整历史，最多 7 轮；相对上游多动作/截断观察窗口的差异显式记录。每次检索 top-k=2、每条文本最多 400 字符，目标模型图片 max_pixels=131072，上下文上限 8192，生成上限仍为 512 token；保持原图文件只读，处理器缩放可追溯。任何预算溢出都终止，不静默删除历史。任务运行上限收紧为现有 Agent 支持的 1200 秒，不扩大通用执行器。

本地检索提供 text→text（可附图）、text→image、image→image；图像查询只能引用已返回的图片句柄。首轮使用完整 KB，原始无图实体继续保留文本。索引排序同分按固定行序，所有内容/向量文件带哈希。Qwen3-VL-Embedding-2B 使用独立 `envs/interlv-retriever`，只读复用 Gemma 的 Torch/Transformers，新增轻量视觉依赖，不修改已有解码环境。其上游图像处理异常会退到 NULL 输入，项目适配必须改为报错。

运行入口通过 Linux 独立 network namespace 禁网，且设置 HF/Transformers 离线模式；本机已验证可创建禁网 namespace。资源下载在该入口外完成。索引构建与目标模型运行均显式使用 GPU 3，先验证少量检索编码，再构建完整索引。

历史 MM-BrowseComp 规划和失败证据继续保留，原有冻结清单的协议文档不改写。当前多模态任务入口以本文为准；Level 3 后续另立联网协议与预算。

### 已完成检查

数据准备 6 项、检索 19 项、Agent 入口 17 项，共 [42 项 CPU 检查](../../outputs/experiments/smoke/interlv-resources/20261021-122324-interlv-driver-cpu-check/summary.json)通过，三个组件均完成独立规格/质量复核。Agent 入口在模型加载前检查真实图片和索引，绑定输入及共享模型路径，并强制 1200 秒轨迹硬超时。GPU 3 上的 [四输入编码器检查](../../outputs/experiments/smoke/interlv-resources/20261021-120457-interlv-encoder-gpu/summary.json)通过，输出 4×2048、归一化正常，峰值显存 4.158 GiB；不包含 Level 2 题目或 Agent 调用。初始原始包映射为 7,683 张，随后额外恢复 9 张精确别名/编码对应图片；[PageImages API](https://www.mediawiki.org/wiki/Extension:PageImages#API) 补图采用 pilicense=any，所有来源均保留独立重建快照。最终图片审计结果以上方“当前状态”为准。

### 可复用入口

- `python -B scripts/stage1/prepare_interlv_data.py --help`：仅使用系统 Python 准备冻结数据，输出到新版本目录。
- `envs/interlv-retriever/bin/python -B scripts/stage1/build_interlv_index.py --help`：完整图片通过后，在 GPU 3、禁网 namespace 中建立全 KB 索引；外层 launcher 先归档运行信息。
- `envs/interlv-retriever/bin/python -B scripts/stage1/run_interlv_agent_smoke.py --help`：`--prepare` 绑定完整索引、图片来源与配置，不消耗轨迹预算；生成的 `launch.sh` 用具名 tmux 启动。`--run` 在开始时独占本轮 1 条轨迹预算，失败亦计入，禁止自动换题或重试。
- `python -B -m unittest tests.test_interlv_data tests.test_interlv_retrieval tests.test_interlv_agent_driver -v`：42 项合成 CPU 检查。真实问题、评分答案不得打印至工具输出。

## 已授权的单项图片排除与实施计划

用户明确允许“实在没有就算了，把需要这张图的题目排除即可”。原始225题仅有id、question、answer和entity_qid，没有完整的逐题图片依赖清单。程序仅检查标注目标entity_qid，以及题面中的精确QID/人物名引用，不使用答案内容、难度或模型结果筛题；当前直接命中0题，既有开发ID169保留。不能据此宣称所有间接依赖都已排除。

设计：原始14943实体KB和12373个声明引用逐字节保留，12372张现有图片进入图片索引；缺图实体保留文本向量，缺失状态和用户授权的唯一例外单独入manifest。图片检索仅使用已校验图片；文本检索若命中缺图实体，立即终止并标记资源依赖排除，不把这条轨迹纳入解码对比。严格完整图片检查仍保留原结果，另报告“排除规则下可建索引”，避免把缺图统计改成0。所有方法使用同一索引、过滤与输入。

实现继续复用现有目录及解释器，根目录不是Git仓库，用源码哈希留证。按writing-plans和TDD流程执行，用户已批准单项排除，无需再次申请同一范围授权。

- [x] 在`sdbench/interlv_data.py`增加纯函数题目筛选及显式缺图例外校验；合成测试覆盖目标QID、题面引用、无答案泄漏、无额外缺图/损坏放行。
- [x] 在`sdbench/interlv_retrieval.py`和索引CLI绑定例外策略，保持完整文本行和图像候选分离；测试验证默认严格拒绝、显式例外、检索命中缺图实体终止。
- [x] 在`run_interlv_agent_smoke.py`绑定题目排除记录及资源manifest；准备和启动时复验，例外仅限Q5628230，原有轨迹/时间/GPU预算保持不变。
- [x] RED/GREEN CPU检查与独立复核后，新建派生manifest保存授权、过滤统计、来源哈希，历史v6不改动。
- [x] 建立全KB索引：GPU3、禁网、batch_size=8，初始上限60分钟（含60秒资源等待）、新增索引磁盘不超过1GiB、无自动重试；使用原已通过的编码器，无新下载。先完成数据校验，再开始编码并保存真实状态。
- [x] 执行唯一Qwen AR开发轨迹，保留严格smoke失败状态；实际取得3次新图反馈及后续使用。独立回放完整7请求，Qwen六路径35/35一致、trace复核通过。
- [x] Gemma的InterLV固定请求扩展已在独立后续阶段通过21/21。
- [x] 用户将验收明确为投机解码工程有效性：恢复后的动作错误允许保留并继续评测；两条已授权轨迹在新口径下通过，旧零错误门槛下的失败记录保留。

前序记录：[单项排除冻结](../../outputs/experiments/smoke/interlv-resources/20261021-142302-interlv-authorized-exclusion/README.md)、[58项CPU与独立复核](../../outputs/experiments/smoke/interlv-resources/20261021-142218-interlv-exclusion-cpu/README.md)、[全KB索引构建](../../outputs/experiments/smoke/interlv-resources/20261021-142358-interlv-full-local-index/README.md)。首次索引已中断（exit137），后续大batch修复与新版重建见下节。


### 图像批量与patch投影诊断（14:37后用户授权）

用户要求扩大batch，尽量使用GPU3的80GB。首次索引的14943文本向量已计算，但旧实现尚未落盘即随中断丢失；新实现先持久化文本阶段，再处理图片，最终manifest仍最后提交，半成品不能供Agent使用。

单patch Conv3d在GPU3的BF16输入上连续两次约16秒；禁cuDNN也需16–18秒，线性映射预热后约0.00021秒。两者数学等价但浮点累计可能不同。只修改项目检索适配器，保留原权重和共享依赖只读；用CPU精确算术和完整公开图片embedding对照验证，版本入索引元数据。不是目标解码模型的改动，不据此宣称原始基准复现。

实施顺序：先增加单patch几何/数值、独立图片batch和中断保留文本的回归检查；实现后检查CPU与独立review，再在GPU3禁网用公开图片验证完整embedding并逐档试8/32/128/256/512/1024。诊断总上限10分钟，显存预算为当时可用容量减2GiB，按测得峰值预测下一档，预测超限则不启动该档；吞吐量和峰值落盘，选已验证大batch。文本保持batch8，图片独立配置（CLI最多2048，本轮按实测追加1120，禁止直接使用未测上限）。最后用新版本重建，扣除首次472秒后，保留剩余整库预算3120秒；无自动重试，Agent预算不变。


批量检查已通过8至1024，1024峰值allocated61.65GiB/reserved69.93GiB、33.17图/秒。随后1120的分离bias诊断达到allocated67.05GiB/reserved74.74GiB，约29.55图/秒；其完整embedding cosine比原融合bias略低，因此不采纳分离bias。保留融合bias线性实现，最终用当前源码单独复验1120。数值验收为两张公开图完整embedding cosine>=0.999；融合bias实测最小0.999419、最大绝对差0.006637，明确不承诺与原Conv3d逐位相等。本轮检索变体固定给所有目标解码方法使用，不作为官方检索准确率复现。上述诊断实际总耗时仍在10分钟内，后续不得无限加大/反复调参。


最终采用图片batch1024（文本batch8）。当前生产融合bias在1120上发生CUDA OOM：已有allocated62.30GiB，另有13.75GiB reserved但未分配，无法再分配3.56GiB。附加allocator诊断仍失败，记录保留，不再尝试扩大。全库运行按已通过1024检查的条件，在每次图片batch前gc/empty_cache，保留模型及正在使用的张量；此策略只属于资源构建，不混入目标模型性能计时。适配器相对1024 GPU检查只扩大参数验证上限，已通过还原源码哈希确认数值计算路径未改。

[新版全库构建](../../outputs/experiments/smoke/interlv-resources/20261021-144745-interlv-batched-local-index/README.md)在GPU3禁网运行，RUN_TAG为20261021-144745-interlv-batched-local-index，会话interlv-index-20261021-144745-interlv-batched-local-index。产物为outputs/data/interlv-search/mkgw-qwen3-index-v2，先落盘文本阶段，再保存完整图片向量及manifest。新launcher第一次存在换行转义语法错误，未加载模型或处理数据即退出1，已独立归档；修复后通过语法预检才启动当前运行。

完整索引可在Qwen/Gemma及不同SD方法之间复用，前提是检索编码器、适配器、处理器、图片和KB版本匹配；目标模型每轮接收图片时的视觉编码另计，不能把本索引视为所有目标模型的视觉缓存。

后续Qwen固定请求回放必须显式传`--max-context-tokens 8192 --qwen-max-pixels 131072`，否则默认262144会与Agent图片预处理不同。准备入口的配置传递及比较/launcher共28项CPU检查已通过。

2026-10-21 15:01新版索引成功退出0，耗时842.17秒，峰值allocated57.67GiB；实际14943文本/12372图片向量已落盘，数组形状、非零行、归一化、来源和文件哈希独立核验通过。索引manifest SHA256为15267109b92ffd1155725906cf84153d58eee3727baddef8dc9eac09a6b8c4e8。下一步按既有预算启动唯一Qwen AR开发轨迹。

2026-10-21 15:02已启动唯一Qwen AR轨迹，RUN_TAG=20261021-150233-interlv-agent-qwen-ar-1156421b，GPU3禁网。全局单次预约已写入；后续只能监控本次，不能自动换题/重试。

15:05唯一Agent轨迹结束：7轮解码/worker退出0，3次真实新图反馈和后续模型使用，parse_errors=0；首轮在没有图片句柄时调用local_image_search，被工具正确拒绝，tool_errors=1，因此严格smoke保持failed/exit1。为独立完成同模型AR/SD一致性目标，后续在已定六路径1小时预算中回放完整7轮请求（包括错误反馈），不删失败轮、不新增轨迹、不报告任务成功；任务质量与固定输入解码一致性分别记录。

15:12[六路径固定回放](../../outputs/experiments/smoke/decode-consistency/20261021-150709-qwen-fp32-decode-matrix-replay/README.md)结束，所有worker及launcher退出0。35/35比较通过，42条响应、14条真实SD响应，651周期的指标复算和输出重建通过；AR回放与源Agent7条输出一致。图片数量按轮为0/0/2/3/4/4/4，全部请求保留。可复用索引已持久化，后续相同检索配置可直接加载。以上仍是工程smoke，不提供正式加速显著性或任务成功率。

## Gemma固定请求后续阶段（2026-10-21 15:14）

前一轮Qwen索引、单条Agent和六路径回放均已终止。继续原定全部模型/方法环境搭建目标，按“Qwen先通过，再扩展Gemma”的顺序验证[Gemma四路径](../../outputs/experiments/smoke/decode-consistency/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay/README.md)。此阶段单独归档预算：7个既有完整请求，每请求仍最多512新token，每路径600秒，总3600秒，GPU3资源等待60秒，不自动重试；不追加Agent轨迹、不扩大已用尽的Qwen单轨迹预算。

首先用实际Gemma处理器在CPU禁网检查全部历史、图片数量、有限张量和8192上下文上限，最多180秒；通过后执行原生AR/公共AR/EAGLE-3/DFlash四路径。沿用已验收的文本/草稿FP32、视觉BF16，目标和草稿权重只读。验收为28响应、21/21同模型逐token与停止/预处理条件一致，14条SD响应真实提议、指标和trace可复算。原始Agent的严格failed记录保留，不能以回放成功证明任务质量或严格Agent通过。

## 严格Agent验收的有限追加方案（2026-10-21已获授权）

唯一现有轨迹的首轮在没有返回图片句柄时调用local_image_search；工具按协议拒绝，之后模型自行恢复。失败是动作使用错误，已有证据未显示模型解码或工具实现异常。旧运行的failed/exit1及所有7轮请求保持原样。

若授权追加1条，继续同一冻结开发ID169、Qwen AR FP32、GPU3、相同图片/KB/检索索引与工具协议；不换题，不使用答案。唯一提示调整是在原工具说明前明确初始可用状态：

> Initially, no image handles have been returned. The handle kb_1 shown below is only an example, not an available image. To obtain an image handle, first use local_text_search or local_text_to_image_search. Use local_image_search only with a handle actually returned by a successful tool call.

新增轨迹上限1条（累计最多2条），7轮、每轮512新token、任务1200秒、外层1800秒、GPU等待60秒、无自动重试。索引直接复用，不重新编码整库。提示在Agent驱动层拼接并写入新run.json快照，不修改检索编码器文件或使已存向量失效；追加预算以新授权记录和独占预约文件落实，旧预约保留。先做CPU协议与预算检查，再启动新RUN_TAG。严格验收继续要求零解析/工具错误、至少两次新图反馈及后续模型使用，失败则保留并停止，不再自动追加。

用户已明确同意追加1条。按原方案执行，固定请求Gemma回放先完成，随后串行启动。

实施清单（复用本专题，不新增同主题文档）：

- [x] 在tests/test_interlv_agent_driver.py先验证：默认仍只有一次；有绑定旧预约/汇总的授权才允许追加一次；重复追加拒绝；授权或提示快照变化在启动前拒绝。
- [x] 在scripts/run_interlv_agent_smoke.py增加显式--additional-trajectory准备选项，读取固定授权记录，冻结其哈希和完整提示；执行使用独占追加预约，不删除旧预约。提示在驱动层构建，检索适配器不变。
- [x] 运行现有驱动、Agent和排除规则CPU检查及独立复核；对授权、提示、入口和预算做交叉检查。
- [x] 新建真实运行目录并执行，绑定现有v2索引、v7例外策略和同一开发输入；GPU3禁网，保存原始轨迹和严格failed汇总，不自动重试。

15:20 Gemma四路径实际InterLV回放已通过21/21一致，28响应/14条SD/513周期核验通过。15:25用户授权的唯一追加Agent启动，RUN_TAG=20261021-152528-interlv-agent-qwen-ar-f5dcbb2e；新预约独占，终态见下段。追加代码37项CPU与独立复核通过，授权绑定原run、输入、配置、索引和预算；更换合法新索引的漏洞已先以失败回归复现后修正。

15:28追加轨迹结束：7次正常解码、worker退出0，5轮新图反馈、4次后续使用，parse_errors=0、tool_errors=1。错误仍发生在首轮无任何图片句柄时使用local_image_search，新增提示已实际送入模型；旧/新严格结果均保留failed。37项CPU与独立复核验证入口，实际源代码/输入哈希、提示、历史扩展、图片反馈及指标已再次核对。两条轨迹额度已用尽，不能把修改提示视为此问题已解决。总体[完成性审计](../../outputs/experiments/smoke/decode-consistency/20261021-152647-two-benchmark-coverage-audit/completion-audit.json)仅剩此严格门槛，不标记整体完成。

15:37[CPU输入诊断](../../outputs/experiments/debug/agent-action-policy/20261021-153736-interlv-input-provenance-check/README.md)进一步排除了提示丢失和漏传初始图片两种原因：原始/追加首轮分别277/337个输入token，复算哈希均与真实worker记录完全一致；完整系统提示及追加说明均保留在处理后的输入中，无截断。固定上游入口只传入问题文本，Agent以空图片库开始，不要求初始图片。诊断未加载目标权重、未初始化CUDA、未生成新轨迹。现有证据指向模型动作选择错误，不能据此宣称提示修复有效；两条轨迹预算已用尽，进一步模型验证须先确定新的协议修改和预算。

## 工具状态与错误恢复实施计划

用户已批准按状态展示工具和明确纠错反馈，并明确恢复后的工具错误不作为整条解码评测失败。复用writing-plans/TDD流程，在本专题维护唯一方案；当前目录没有Git仓库，以源码快照和哈希留证，不创建额外工作树。

目标：以真实检索器已经提交的图片编号生成工具状态；初始不展示以图搜图或虚构编号，成功或失败的工具反馈附当前可用动作。包装现有ToolExecutor，不修改检索编码器、索引或解码后端；保持完整历史和一次模型动作对应一次工具尝试，不添加隐藏重试或强制改写动作。

文件：新增`sdbench/interlv_agent.py`和`tests/test_interlv_agent_tools.py`；修改`scripts/stage1/run_interlv_agent_smoke.py`与`tests/test_interlv_agent_driver.py`。Agent包装器从现有`stats.provenance`读取已提交编号，成功反馈追加JSON工具状态，异常反馈保留原类型/信息并追加可执行建议；资源排除等终止反馈原样传递。初始系统消息说明以最新工具状态为准，后续状态随工具观测追加，不删除或替换过去消息。

```python
# 新模块接口及恢复判定：仅后续成功工具调用能清除待恢复错误。
initial_instructions() -> str
StatefulInterLVTools(executor).tool_state() -> dict
StatefulInterLVTools(executor).__call__(action, remaining_seconds) -> dict
recovery_evidence(events) -> dict
```

- [x] 先添加失败测试：初始无图片工具、成功取图后合法编号、无效编号反馈、失败不产生编号、资源终止保留、实际Agent循环保留错误/历史/时间；驱动测试恢复后可通过、未恢复或缺失恢复证据不通过、协议快照漂移拒绝。
- [x] 运行`python -B -m unittest tests.test_interlv_agent_tools tests.test_interlv_agent_driver -v`保存RED记录；实现最小包装层和驱动接线，新增协议及验收版本写入run.json，绑定源码。旧追加授权不能跨协议复用，旧预约不变。
- [x] 运行上述测试及`tests.test_agent tests.test_interlv_exclusion tests.test_interlv_retrieval`；每次CPU检查上限180秒，无GPU、网络、真实问题生成或自动重试；独立代码复核后修正发现的问题。
- [x] 新建独立smoke分析运行，程序读取两条既有完整事件/请求/worker证据，核对恢复顺序、图像反馈、模型状态、指标trace与耗时；保存新口径结论及源文件哈希，不改旧运行的failed/exit1。
- [x] 同步导航、当前验收清单和交付审计。既有88/88回放仅证明其冻结请求上的一致性；新工具提示是否降低模型动作错误率尚需后续真实实验，不能由CPU检查推断。

执行证据：[首次RED](../../outputs/experiments/debug/interlv-resources/20261021-212512-interlv-stateful-tools-red/README.md)、[执行故障分类RED](../../outputs/experiments/debug/interlv-resources/20261021-212802-interlv-stateful-fault-red/README.md)、[最终69项CPU](../../outputs/experiments/smoke/interlv-resources/20261021-212841-interlv-stateful-fault-green/README.md)、[独立复核与新口径评估](../../outputs/experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/README.md)。复核发现并修复了“后续成功掩盖MemoryError/图片哈希故障”的问题：仅检索前明确动作校验错误可恢复；资源/编码器故障标记tool_execution_failed，公共Agent循环保存事件和耗时后终止。检索编码器、KB、图片与索引文件均未修改。

## Gemma thinking 首条轨迹（2026-10-21）

[真实运行](../../outputs/experiments/smoke/interlv-agent/20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f/README.md)使用GPU3、32768新token/轮和65536总上下文，7次正常模型输出、846 token，3次检索成功，3轮新图反馈及后续使用；模型worker退出0，原始Agent验收退出1。4次格式错误中前3次在下一轮成功调用后恢复，末次到轮数上限未恢复。保留所有错误、输出和耗时，不将原始failed改成passed。

最终v4解析的只读审计接受其中6条输出；首轮有额外闭合标记和通道间正文，仍拒绝。该解析错误已在原轨迹下一轮恢复。其余3次错误来自原生调用的无引号参数键与普通JSON字符串，现在兼容。只完成CPU修复与历史输出审计，未追加真实轨迹。

首轮672 token含思考，后6轮23–36 token且thought为空。完整记录、解析边界、固定请求回放与后续限制统一见[第一组资源规划](stage1-resource-setup.md#gemma-原生-thinking-接入实施2026-10-21-继续)。索引及图片原件均复用，不重新编码。

## thinking短输出复核（2026-10-21 23:02）

[只读诊断](../../outputs/experiments/debug/agent-action-policy/20261021-230158-interlv-short-thinking-diagnosis/README.md)重建7轮实际模型输入，哈希全部匹配；thinking开关和32768预算未丢失，也无截断/超时。后6轮原始输出主动生成空thought后给出单动作，其中按1起算的第2/4/6轮只是把上一轮被拒绝动作改写为JSON，参数完全不变。

当前content-only工具历史转为user消息、历史thought被模板剥离，没有走原生结构化tool_calls/reasoning的工具续接路径；CPU合成对照已确认该差异。该差异是否造成短思考仍需模型对照，不能由模板结构直接推断；SWE在相同转换和纠错反馈后仍有非空长思考。本次没有新增模型生成，也未修改生产协议。不能把这一条受格式纠错影响的轨迹当作“InterLV不需要长推理”的证据。

## 原生工具与思考续接修复实施计划（2026-10-21）

用户在上述诊断后明确要求“诊断并修复”，按已提出的原生工具交互方案实施，不重复申请日常实现授权。采用writing-plans、TDD及subagent-driven-development的实现/规格/质量复核流程；当前根目录无Git元数据，以源码哈希和独立产物追溯，不初始化Git或建立无依据工作树。

**目标：** 修复Gemma工具反馈被当作新user轮次、当前工具回合思考丢失，以及原生thought续接无法解析的问题。修复协议本身与“是否增加实际思考”分别验收；不设置最短输出、不修改已生成token或EOS、不训练草稿。

**方案：** 继续沿用旧JSON协议处理历史/Qwen请求；Gemma增加显式native_tool_protocol配置。Agent保存原始worker文本及raw_content证据，同时把有效输出解析成reasoning+tool_calls，实际工具观察以匹配tool_call_id的tool消息返回。原生工具声明随合法动作状态提供；原生模板决定是否打开续接thought，后端把实际前缀记录到响应元数据。解析只在该前缀被实际预填时补入解析视图，不计作生成token，不篡改输出。坏通道仍拒绝，不从任意正文中挖动作；格式错误作为显式用户纠错轮次反馈，原错误保留。

接口与文件：

```python
# sdbench/gemma_agent.py
split_response(text, *, thought_open=False) -> tuple[dict, str]
assistant_message(text, action_id, *, thought_open=False) -> tuple[dict, dict]
tool_schemas(actions) -> list[dict]
# sdbench/agent.py：原参数保持，追加显式开关与动态schema提供者
run_agent(..., native_tool_protocol=False, tool_schema_provider=None)
# GemmaBackend配置
{"enable_thinking": True, "native_tool_protocol": True}
```

- [x] 核心RED：在tests/test_gemma_agent.py、tests/test_agent.py、tests/test_gemma_messages.py或test_gemma_precision.py验证：两轮真实结构化工具/图片顺序、reasoning保留、无user转换、已预填thought的补全解析、原始token/时间不变、错误不派发、旧默认行为不变、非法开关拒绝。
- [x] 核心GREEN：新增sdbench/gemma_agent.py；修改sdbench/agent.py与sdbench/backends/gemma.py。先完成核心CPU和规格复核，再做质量复核；不修改目标权重或第三方模板。
- [x] 驱动RED/GREEN：修改scripts/stage1/run_swe_agent_smoke.py、scripts/run_interlv_agent_smoke.py及对应tests；Gemma新配置启用原生协议和匹配提示，SWE只接线不新增轨迹，InterLV使用单独native-tools一次性预约，旧额度不可复用。scripts/prepare_decode_smoke.py增加--gemma-native-tools参数并让四路径一致；旧默认不变。
- [x] CPU实际模板检查：完整工具回合的原生思考续接、原始图片顺序和输入预算；旧请求与派生请求分开记录。每个CPU阶段最多180秒，0GPU，保留RED和所有失败。
- [x] 有界GPU诊断：固定旧InterLV turn_id=2和4两个有图观察，各做旧协议/原生协议对照，共最多4请求；GPU3，32768输出/65536上下文，单请求600秒、总1800秒、0重试。旧错误历史保留为显式纠错消息，不把畸形首轮提取成有效动作。记录思考token、动作/格式状态、输出上限和停止原因，不把prompt差异藏入性能比较。
- [x] 新协议真实smoke：当前修复范围新增1条InterLV开发轨迹，7轮、600秒/请求、1200秒任务、1800秒全程、GPU3、60秒资源等待、0重试。冻结独立预约和源码，复用索引。是否出现非空后续思考、真实图像反馈及错误恢复都按原始结果报告；失败不得自动追加。
- [x] 一致性回放：若新轨迹产生可用原生请求，按轮次选第1个请求和第1个实际有图请求（无有图请求时不宣称多模态通过），最多2个完整请求；Gemma四路径各最多600秒、总3600秒、0重试，固定同样工具声明/历史/开关。通过后复算指标，保留工程性质。
- [x] 汇总与导航：在各独立run中保存run.json、summary.json、原始输出、日志及真实状态；更新本专题、资源规划和outputs索引。报告协议修复和实际思考效果，明确单任务限制。

新诊断/轨迹预算由本次修复任务单独记录，不修改此前已消耗的预约、failed状态或回放结果。若实际模型仍立即关闭thought，报告该结果及剩余可定位因素，不以延长输出或隐藏重试制造修复成功。

核心[49项CPU](../../outputs/experiments/debug/agent-action-policy/20261021-231247-gemma-native-tool-core/README.md)与驱动[77项CPU](../../outputs/experiments/debug/agent-action-policy/20261021-231722-gemma-native-driver-tdd/README.md)均通过，规格及质量独立复核通过。入口显式选择：SWE `--native-tools`，InterLV/固定回放 `--gemma-native-tools`，旧默认保留。固定回放要求完整合法的tools与关联历史；初始无图句柄时不声明image_search。

[固定观察对照](../../outputs/experiments/debug/agent-action-policy/20261021-232025-gemma-native-tools-paired/README.md)完成4次正常EOS生成：旧协议输出35/23 token，原生协议26/21 token，两个上下文均为空thought。旧协议与原轨迹token逐个一致；原生协议确实使用thought预填与关联tool角色。说明协议缺陷并非短思考的充分解释，需独立报告从第一轮采用原生协议的新轨迹。

### 新协议轨迹结果与未解决项

[新轨迹](../../outputs/experiments/smoke/interlv-agent/20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b/README.md)从首轮采用原生协议，前4轮完整输出如下：

| 轮次 | 生成token（原始ID计数） | thought正文token（重新分词） | 输入图片数 |
| --- | --- | --- | --- |
| 1 | 180 | 149 | 0 |
| 2 | 116 | 95 | 2 |
| 3 | 77 | 55 | 3 |
| 4 | 128 | 106 | 3 |

4轮均正常EOS，4次工具调用均成功，无格式/工具错误；2轮新图反馈均得到后续使用。完整七轮验收未通过：第5次请求超过600秒，worker退出-15，Agent failed/exit1保留。未返回该轮完整token记录，因此不能判断其长度、空思考或循环，也没有重试或扩大预算。

协议缺陷已修复，已完成轮次恢复了非空后续思考；不宣称模型每轮必须长输出或整条任务已恢复。新旧轨迹的系统格式要求、历史表示及后续动作均变化，不能单独归因到其中一个组件，更不能作为模态性能结论。只读[输入审计](../../outputs/experiments/smoke/decode-consistency/20261021-232300-gemma-native-trajectory-audit/README.md)保留第5条缺失响应并按轮次选择前2条做四路径回放。

[四路径回放](../../outputs/experiments/smoke/decode-consistency/20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay/README.md)完成8条响应，6/6逐token、停止原因及处理器元数据对照一致；AR两条输出也与真实轨迹原始token一致。126项CPU源码核对、trace复算及5轮输入重建见[综合核验](../../outputs/experiments/smoke/decode-consistency/20261021-233845-gemma-native-tools-validation/README.md)。前4轮输入哈希全部匹配；第5轮为4060输入token/3图，历史reasoning保留、原生thought续接存在，4060+32768小于65536。该轮缺少worker完整输出，尚无法判断长耗时来自正常生成、重复输出或其他执行问题。完整Agent超时仍是未解决项；回放通过不覆盖这个失败。

### 两分钟请求超时与整条重试

用户要求：单轮模型请求120秒，超时从头重试整条轨迹，最多3次重试，后续成功取代此前失败作为最终结果。次数按首次1次加重试最多3次（最多4条）实现。成功采用现有工程验收，不代表回答正确。失败原始产物保留；最终汇总通过引用选择成功尝试，不覆盖失败文件。

范围是当前Gemma原生工具InterLV入口；新准备的单次InterLV请求统一120秒，原始历史运行快照不改。零token模型加载仍单独允许600秒，加载失败不触发轨迹重试。每次最多7轮、32768输出token/轮、65536上下文、1200秒任务、1800秒启动全程；重试组全程最多7200秒，GPU3串行，无新增题目。仅明确的模型请求超时允许重试；配置、资源、加载、数值、协议或验收失败直接停止。外部取消与清理失败也禁止继续。

实现采用独立进程重新执行完整单次驱动：每次新RUN_TAG/LAUNCH_ID，重新加载worker，重新建立工具状态与首轮输入；复用只读模型和检索索引，不沿用旧对话、KV缓存、图片句柄或工具调用计数。外层重试组记录每次路径、真实退出码、累计墙钟时间和最终选中路径；成功立即停止，全部超时则失败。所有尝试保持同一输入、配置、代码和生成策略，greedy重试可能重复同一故障，不承诺重试一定成功。

重试子运行在原禁网隔离之外增加独立PID namespace（`unshare --pid --fork --kill-child=KILL --mount-proc`）；终止namespace时一并回收独立session的worker。组收尾保护TERM/HUP/INT/ALRM，取消后不重试。组内`controller-claim.json`与每次独占预约防止重复控制器；`results/attempt-NN.json`冻结子运行路径/哈希，`attempts.jsonl`保存开始和结束记录。汇总分别列出已启动与有完整退出记录的次数；缺失耗时记null，保留组总墙钟时间。

准备入口仍为：

```bash
envs/interlv-retriever/bin/python -B scripts/stage1/run_interlv_agent_smoke.py --prepare --gemma-native-tools \
  --index-dir outputs/data/interlv-search/mkgw-qwen3-index-v2 \
  --kb-file outputs/data/interlv-search/mkgw-reconstructed-v6/kgdb.jsonl \
  --image-root outputs/data/interlv-search/mkgw-reconstructed-v6/images \
  --asset-manifest outputs/data/interlv-search/mkgw-exclusion-v7/manifest.json
```

准备阶段不启动GPU也不消耗预约；输出运行组`launch.sh`入口，实际长任务仍通过具名tmux启动。组目录和子运行都是新的smoke记录；旧的一次性预约、旧失败轨迹和正式实验配置不改。`selected_run`/`selected_summary`指出最终成功轨迹；全部失败时为null。这里只实现当前InterLV入口，SWE与固定请求回放的时间/重试规则尚未变更，正式跨场景比较需另行统一冻结。

实施计划（该实现阶段先完成CPU验证；正式规模授权后的GPU验收记录见下）：

- [x] 先添加合成CPU回归：120秒与加载期限分开；超时后新首轮、新工具状态；成功停止；最多4次；非超时不重试；失败原件不变；预算与输入漂移拒绝。
- [x] 将单次驱动请求期限改为预算字段，新增冻结重试组编排与一次性组预约；当前原生工具CLI准备入口自动准备重试组。
- [x] 执行新检查及相关Agent/驱动/worker回归（每组CPU最多180秒，GPU0），保留RED/GREEN日志；独立代码复核后修复问题。
- [x] 更新文档与目录索引，核对链接及汇总；明确CPU通过不代表第五轮真实超时已解决。

正式性能比较必须单列完成率、超时次数与所有重试耗时。选中成功轨迹的解码指标与含重试的任务总成本分别统计，不能用成功替换隐藏失败成本。120秒可能截断正常长推理，这属于本次用户指定的运行策略。

实施验收：[119项CPU检查及独立复核](../../outputs/experiments/debug/agent-action-policy/20261021-235757-interlv-timeout-retry/README.md)通过；包括真实unshare正常退出码、取消时清理独立session worker、ALRM与取消同时发生的收尾、重复控制器拒绝及中断成本恢复。中间失败检查也完整保留。后续GPU验收已完成：新PID namespace中的实际模型加载正常，结果见下一段；旧失败原件保留。

2026-10-22实际[重试组](../../outputs/experiments/smoke/interlv-agent/20261022-000940-interlv-gemma-timeout-retry-bba4f0df/README.md)已结束，exit=1、stop_reason=retry_limit。首次加3次重试均在第五轮触发120秒超时；每次前4轮共501个生成token、原生调用正常。4次全部留证，selected_run=null，没有成功结果覆盖失败。组总墙钟1340.53秒，单次驱动耗时合计1316.14秒。此运行验证重试上限与清理，不代表第五轮根因已解决。正式两场景的统一策略见[正式规模计划](stage1-formal-evaluation.md)。
