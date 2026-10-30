# 第一组正式规模实验：SWE-bench与InterLV

当前正式规模为两个benchmark各200个任务：共400道独立题目、1200个题目×方法运行项，不含重试。最新状态：用户授权修复连续同一查询的重复执行后，以每轮2048 token启动新正式运行；temperature0、rep1.08和全部指标保留策略不变。此前8192运行已暂停并保留。本计划承接[第一步规划](stage1-resource-setup.md)及[120秒超时与重试规则](interlv-level2-smoke.md#两分钟请求超时与整条重试)；当前执行边界以本段及文末最新授权为准。

## 任务范围与数据边界

- 文本：从官方SWE-bench Verified test的500个任务中固定抽取200题。原有Lite dev单题仅供工程调试，不进入正式子集。固定官方版本、原始文件哈希、任务ID清单和环境元数据；模型只收到problem_statement及实际工具反馈，gold patch、test_patch和评分脚本隔离。
- 多模态：InterLV Level2共225题，已反复调试的开发题169不进入正式结果，从剩余224题中固定抽取200题。沿用Q5628230缺图排除规则；目前静态筛选直接命中0题，运行中若访问缺图依赖仍单独标记资源排除。不混入Level3，不重复同题伪装样本量。
- 两个正式清单在模型运行前冻结；不得根据模型表现、接受率或超时情况筛选任务、调参或更换提示。所有失败与资源缺失必须保留，完成数和进入各指标的记录数分别报告。

## 共同协议

目标为现有Gemma4-12B，方法为公共AR、EAGLE-3和DFlash；三者使用相同原生工具/thinking协议、提示规则、生成参数与计时边界。原生HF AR用于一致性与基线参考检查。最大32768新token、65536总上下文，不强制最短思考或静默裁剪历史。

最新授权的正式Agent协议为每次尝试3600秒、不设轮数上限；SWE取消独立的单次生成超时，请求只受轨迹剩余时间约束；InterLV每个生成请求仍限120秒。模型加载及真实CUDA预热单独计时。2026-10-22上午的实现与验证状态见[控制器变更计划](formal-runner.md#一小时轨迹与不限轮数2026-10-22-用户变更实施计划)。超时从首轮及干净工具环境重新开始，首次加最多3次重试；成功立即停止。非超时基础设施/协议/数值错误先归档并诊断，禁止无限重试。各次尝试采用独立身份、日志和可追溯产物，最终成功选择不得覆盖失败成本。

在GPU3串行执行，使用已有目标及草稿权重，不训练新草稿。正式精度与attention实现必须通过下述GPU门槛后冻结；既有FP32文本/草稿、BF16视觉是已验证的参考起点，不称作低精度生产部署性能。草稿原始非thinking训练与当前thinking使用的迁移条件需明确记录。

SWE环境必须提供对应任务的真实仓库和依赖，优先复用官方实例镜像。当前Docker daemon无用户访问权限，检查OCI解包加现有bwrap的无管理员运行路径；不能用空仓库或仅文本检索替代代码Agent环境。镜像/工具准备在模型计时外完成，运行时禁网。

## 检查与实施顺序

1. 数据准备：新增`prepare_stage1_formal_data.py`，以合成CPU测试验证白名单导出、官方版本绑定、dev与正式隔离；导出`requests.jsonl`与独立`tasks.jsonl`，原件及评分资料不进入模型工作区。
2. 最新运行协议GPU检查：使用独立smoke重试组，在开发题169验证120秒、PID/network隔离、真实模型加载、完整思考/工具反馈、超时清理及尝试留证。当前组为[20261022-000940](../../outputs/experiments/smoke/interlv-agent/20261022-000940-interlv-gemma-timeout-retry-bba4f0df/README.md)，预算最多4次、GPU3、组上限7200秒；其结果不转为正式结果。
3. 正式解码检查：降低可选计时/trace输出的开销；检查eager的长上下文二次方分数内存问题，验证适合80GB显存的attention/cache实现。对文本和真实多图开发输入做AR/EAGLE-3/DFlash及原生参考的一致性、停止原因、计数与容量检查，出现差异先定位。零token模型加载不作为实际CUDA预热。
4. SWE环境检查：固定官方image digest，分批准备根文件系统，验证base commit、Python/依赖入口、可写任务副本及进程/网络/评分数据隔离。共享镜像层与可再生缓存设定磁盘上限；不得将准备失败伪装为无任务可用。
5. 正式运行器：独立formal入口读取冻结完整清单；持久worker避免每轮重载，任务与重试隔离KV、对话、工具句柄、仓库修改和请求ID。方法执行顺序按预定块轮换，模型加载、工具、生成、任务和重试成本分开。断点续跑保留完成记录、使用新LAUNCH_ID，禁止重复计入样本。
6. 验收与启动：在开发输入/合成任务上通过新增CPU测试、实际GPU与工具检查及独立规格/质量复核，然后创建全新的formal运行。保存run.json、配置/源码/模型/数据版本、完整任务矩阵、预算、日志/status、汇总；具名tmux启动并验证进程、GPU、日志及实际结果进展。

## 指标与完成判定

按任务、请求、解码周期保存可追溯指标。接受率使用接受的已提交草稿token总数除以提出路径token总数；平均接受长度使用相应接受总数除以验证周期数，不能平均请求百分比。报告模型时间、请求时间、任务端到端时间、模型加载与全部重试总时间，并明确单位和计时范围。

报告每种方法的任务覆盖、完成、超时、资源排除和其他错误数；共同完成任务上的配对速度比与包括失败尝试的总成本分开。120秒造成的方法相关截断不可隐藏；完整请求输入不同的live-Agent结果不宣称严格相同工作量。正式规模为200个SWE任务和200个InterLV任务，每题三种方法，共1200个运行项；失败题不从清单移除，也不补抽替代题。

阶段记录（首次formal之前）：正式数据已冻结500/224条，InterLV采用只读source-v2与formal-v2。120秒重试smoke已用尽4次并保留全部超时；高效attention、滑动KV和选定特征的50项CPU通过，四路径开发回放16条响应、12/12一致。32K输入容量矩阵已通过：2条输入×4路径=8条响应，6/6输出/停止/处理条件一致，无OOM；原生文本约115秒、三图约170秒，证明内存可容纳但不保证满足120秒。SWE500个镜像摘要已全部固定，开发镜像已解包，并通过[两次独立官方沙箱检查](../../outputs/experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/README.md)。[首次控制器smoke](../../outputs/experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/README.md)已按下述预算调整主动中断，有限轮次集成检查6/6通过，正式运行尚未启动。

正式SWE按每块1题轮换三种方法，InterLV每块16题，复用每个运行专用的单任务OCI bundle，并将保留的工作副本纳入20GiB预算。模型加载、环境准备和预热单列，不并入纯解码时间。

正式启动前的控制器集成smoke固定使用现有SWE开发题marshmallow-1359和InterLV开发题169，各运行AR/EAGLE3/DFlash，共6个task-method；数据入口为outputs/data/stage1-gate/dev-v1。首次完整长度检查已验证120秒请求超时和25轮后1200秒轨迹deadline，随后为分配剩余预算主动中断，退出130，不能算通过。后续另建4轮smoke，验证六个单元的真实多轮工具、图片反馈和归档，仍保留120秒请求与初次加3次重试；正式仍30轮。两次检查合用原7200秒预算，原始截止时间为2026-10-22T03:16:23+08:00，新检查最多3600秒且必须在该截止前结束。来源和旧源码保存在[scope-decision.json](../../outputs/experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/scope-decision.json)。GPU3串行，无答案评分，不读取正式题面调参；完整任务完成率不能由有限轮次smoke推出。

检索内存策略：32K三图EAGLE容量检查采样76559 MiB，设备空闲上限81136 MiB。正式InterLV启用明确的offload_between_calls，检索模型只在工具查询时在GPU运行，随后回CPU；向量索引、权重、精度与计算接口不变。权重迁移计入工具和端到端耗时。[GPU检索回迁检查](../../outputs/experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/README.md)已通过：两次向量逐元素相同，文本搜图与以图搜图均成功；空闲GPU allocated由4,265,697,280字节降至9,568,768字节。完整Agent共存行为由控制器smoke继续验证。

有限轮次控制器检查已启动：[20261022-015550-stage1-bounded-controller-gate](../../outputs/experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/README.md)。运行上限3600秒，启动时距原检查截止尚有4688秒；六个单元完成与否以summary/status为准，不能将准备成功当作GPU验收通过。

2026-10-22 02:17集成smoke结束：6/6完成，控制器和6个worker退出0，无超时/资源排除/工具错误。SWE每方法1次解析错误后恢复，均归档相同407字节补丁；InterLV每方法4次成功工具调用、3次新图片反馈。见[acceptance.json](../../outputs/experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/acceptance.json)。正式前补充[合成长输入显存交接debug](../../outputs/experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/README.md)：最多900秒、12步2K至24K/每步8token、一次联合图片编码查询、无重试；共用原03:16:23截止预算。仅检查目标worker保留显存与检索模型迁入是否冲突，不读取正式题面。

显存交接debug在2026-10-22 02:24失败并保留：18491-token生成成功后，目标进程仍占76980 MiB，设备仅空闲3613 MiB；Qwen检索权重迁入CUDA时OOM。问题位于请求间跨进程allocator资源交接，不能把检索offload的单进程成功当作长目标共存验收。修复计划见[持久worker请求结束清理](persistent-worker-client.md#请求结束后的gpu资源交接2026-10-22实施计划)，正式尚未启动。

显存交接修复已通过[同阶梯GPU复验](../../outputs/experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/summary.json)：12档直到24635 input tokens，目标空闲占用55234 MiB，设备空闲25359 MiB；同512图联合编码成功，向量逐元素相同，CPU回迁成功。旧失败点18491 tokens的空闲显存由3613升至25359 MiB，12条共有响应token/stop/input-count不变。75项CPU及独立规格、质量复核通过；[两输入四路径回放](../../outputs/experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/README.md)正在进行，完成后冻结formal配置。该合成复验不证明任意长度/长输出均无OOM。

首次启动前门槛通过。2026-10-22 02:46开始准备正式运行20261022-024608-stage1-gemma-live-agent，配置为[stage1-formal-gemma.json](../../configs/stage1-formal-gemma.json)，冻结500/224任务、三方法、72小时累计预算；准备阶段逐文件校验模型与数据后启动；该运行随后在首题环境准备时失败，见下文。

首次formal运行20261022-024608在首题环境准备阶段退出1，未产生正式题面模型响应。官方Astropy安装提交含文件执行位变化和setuptools构建依赖固定，旧same-tree前提过严；见[环境诊断](../../outputs/experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/environment-diagnosis.json)。按[工具层修复计划](formal-tools.md#官方安装提交归一化修复计划2026-10-22)修复、复核和仅环境smoke后另建formal，原run/失败副本/费用留证均保留。

2026-10-22 03:03，官方安装提交归一化修复已通过38项CPU、独立规格/质量复核及两次真实沙箱smoke。新正式运行`20261022-030353-stage1-gemma-setup-normalized`已冻结完整500/224×3矩阵，配置为[修复后正式配置](../../configs/stage1-formal-gemma-setup-normalized.json)。从原72小时预算保守扣除首次准备以来全部已用时间及630秒准备/核验/清理预留，新控制器上限257505秒；旧失败运行和成本保留。

历史启动状态（2026-10-22T03:12:10.829840+08:00）：[修复后运行](../../outputs/experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/README.md)已在GPU3进入真实题目推理并产生正常响应与工具事件，批量继续运行。见[启动验收](../../outputs/experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/startup-verification.json)。这仅确认正式启动，尚未完成2172个单元；summary在每次attempt结束后更新，首条轨迹进行中可能仍显示prepared。

2026-10-22 10:14:20，按用户修改超时与轮数要求，20261022-030353旧运行受控退出130。已结束44次尝试（1正常结束、42超时、1主动中断），涉及12个任务方法组合。最新规则将另建完整500/224×3 formal矩阵，旧数据不并入新规则结果，全部已用成本保留且原72小时预算不重置。

2026-10-22 最新状态：一小时轨迹、正式不限轮数、SWE 取消独立请求超时的修改已保存。按用户“无需验证，修改好了即可”的要求，停止后续验证，本次未重新启动正式实验。InterLV 请求仍为最多120秒；初次加最多3次整条超时重试不变。

## 2026-10-22：两个任务集统一为 200 题

用户将两个 benchmark 的正式规模均改为 200 题，总计400道独立题目，三种方法共1200个运行项，不含重试。执行范围仍为只修改、不验证、不启动。

实施方案：从既有500题SWE和224题InterLV公开输入导出独立的200题版本，原始文件不变；固定seed=42，按SHA256(seed、benchmark、task_id)排序取前200个唯一ID，再按原清单顺序保存。选择只依赖ID，不使用题面、评分、模型结果或历史超时；三种方法复用同一子集。InterLV开发题169继续排除，缺图运行时规则沿用。评分文件留在原版本，派生清单仅记录引用。

- [x] 固定两个200题清单及来源、算法和文件摘要，补充数据目录导航。
- [x] 正式控制器数量约束和默认输入路径切换至200/200；同步现有测试fixture，按用户要求不执行测试或smoke。
- [x] 更新当前实验范围与文档入口，保留旧500/224运行及其历史配置；一小时、不限轮数、各benchmark请求超时和重试规则不变。

当前冻结子集：[SWE 200题](../../outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1-n200-seed42-v1/README.md)、[InterLV 200题](../../outputs/data/interlv-search/307187ff12ce-level2-formal-v2-n200-seed42-v1/README.md)。清单见各自manifest，导出脚本为[prepare_stage1_subset.py](../../scripts/stage1/prepare_stage1_subset.py)。只完成离线数据导出及配置/文档修改，未运行测试、smoke或正式推理；原实验累计预算不增加。

2026-10-22后续授权：开始正式运行，InterLV的200题先于SWE的200题执行。创建新的配置和RUN_TAG；三方法按块轮换，原72小时预算不重置。执行现有正式准备、加载和预热流程，不追加验证实验。

2026-10-22 10:31:52：[200题InterLV优先运行](../../outputs/experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/README.md)已提交tmux启动，准备退出0。冻结顺序InterLV→SWE，共1200个运行项，控制器累计预算230776秒（原72小时余量）。当前等待首个正式响应，尚不能报告任务完成。

历史启动状态（2026-10-22T10:38:15.018753+08:00）：GPU3上的首题InterLV AR已返回2次正式响应，进程与tmux会话仍在运行；[启动观察记录](../../outputs/experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/startup-verification.json)保存请求身份、token数量与原始文件前缀摘要。仅确认已开始真实推理，尚未完成1200个运行项；实时summary在每次attempt结束后更新。

2026-10-22 10:44:27：用户要求停止，控制器受控退出130。首题InterLV AR共3次尝试：前两次各返回681/31 token后在第3次生成超时；第三次在第1次生成返回前中断。正式任务完成数为0，已保存4条响应共1424 token，未保存部分的token数未知。查看[完整中间输出](../../outputs/experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/results/assistant-outputs.md)；保持停止，不自动重启。

2026-10-22后续参数变更：两任务集每次输出上限8192 token，取消单次生成/单条轨迹时限，轮数仍不限；长度截断和上下文超限等普通任务问题归档全部已测指标后进入下一题，零整条重试。主指标汇总覆盖所有attempt，不按任务成功筛选。当前实现与缺失值口径见[批量控制器](formal-runner.md)，配置为[8192版本](../../configs/stage1-formal-gemma-200-interlv-first-8192.json)。原累计资源预算保留；未执行新增测试或推理，停止状态不变。

2026-10-22 11:00:48：用户明确要求开始正式实验，使用8192配置新建`20261022-110048-stage1-gemma-200-8192`，先InterLV后SWE，每集200题，三方法共1200运行项。正在执行准备，控制器预算228890秒（原72小时余量，另扣630秒准备/清理预留），不追加测试或smoke。启动状态以新run的launch/summary为准。

2026-10-22T11:09:48.563375+08:00：[8192正式运行](../../outputs/experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/README.md)已在GPU3开始真实推理，首题InterLV AR返回647/31 token两条响应，第三次请求进行中；model-metrics.jsonl两条记录有效。见[启动观察](../../outputs/experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/startup-verification.json)。这只确认正式启动，1200运行项尚未完成；当前summary在轨迹结束后更新。

2026-10-22 13:24:59+08:00：按用户要求暂停8192正式运行，受控退出130。11条轨迹启动，10条达到长度上限，1条主动中断；32次已保存响应共89,858 token。诊断在开发输入上确认贪心重复循环，用户明确要求temperature=0。[修复与验收](gemma-greedy-repetition.md)采用开发集选择的rep1.08，正式运行保持暂停；旧结果、配置及72小时原截止时间保留，后续新参数需新formal RUN_TAG。

2026-10-22 13:53:48+08:00：用户明确要求开始正式实验。rep1.08修复通过122项CPU及8响应/6组GPU一致性对照，采用[新配置](../../configs/stage1-formal-gemma-200-interlv-first-8192-rep108.json)，RUN_TAG `20261022-135348-stage1-gemma-rep108`。温度0，输出8192，无请求/轨迹时限，零重试；两个200题集、三方法共1200项，InterLV优先。正在冻结准备；控制器218510秒来自原72小时余量，旧rep1结果不混入新运行。

2026-10-22T14:02:13.168819+08:00：[新正式运行](../../outputs/experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/README.md)已确认真实推理。首题InterLV AR返回655 token/EOS，实际temperature0/rep1.08/output8192及指标均已核对；[启动观察](../../outputs/experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/startup-verification.json)保留证据。任务继续运行，尚未完成1200项。

2026-10-22T14:56:28.762992+08:00：重复查询执行防护通过真实回归，已创建正式启动准备 `20261022-145628-stage1-gemma-2048-queryreuse`，使用[2048配置](../../configs/stage1-formal-gemma-200-interlv-first-2048-rep108.json)。InterLV200→SWE200，三方法1200项，GPU3；旧结果不混入新配置。真实启动以对应run和launch状态为准。

2026-10-22 15:01:44 +08:00：按用户要求停止；控制器退出130，所属worker和tmux会话均已退出。已开始1个运行项，完成0个；已有输出、日志和指标保留，未经重新授权不续跑。
