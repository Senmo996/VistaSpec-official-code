# ALFWorld 文本 Agent 接入与实验一控制条件

用户于 2026-10-24 选择 ALFWorld 文本版，用于沿用 BALROG 的交互框架、模型和解码设置，替代当前被容器权限阻塞的 SWE 场景。开发 smoke 已通过。用户随后明确授权：BALROG全部完成且ALFWorld测试通过后，立即启动100个ALFWorld任务的三方法正式实验，见文末自动衔接入口。

## 研究问题与可比范围

比较同一文本任务、初态、目标模型和预算下 AR / EAGLE-3 / DFlash 的输出、任务结果、prefill/decode 时间、接受率和平均接受长度。原始输出、动作失败、token 截断均保留，不通过成功率选择样本。模型加载与预热不计入模型计时；环境、落盘和请求墙钟另列。

当前固定 BALROG 上游包含 TextWorld，不直接包含 ALFWorld；已跑的五类任务来自 BabyAI 与 Baba Is AI。因此 ALFWorld 是同类交互环境的扩展，不是现有图像任务只删除图片的消融。跨环境比较包含任务难度、动作空间和观察内容的差异；如研究模态的因果影响，另需同任务同初态的 text-only / text+image 配对。

## 固定条件与开发预算

- 目标 Gemma 4 12B IT，三种解码方法复用现有 worker；目标/草稿 FP32、TF32 关闭、16/32 层双卡切分、efficient SDPA、thinking 开启。视觉模块保留原加载设置，但请求中没有图片。
- 沿用 BALROG 的 temperature=0、repetition_penalty=1、每轮最多8192输出 token、65536上下文、每条最多64次决策。完整历史，不悄悄截断；从最终回答解析 `<|ACTION|>...<|END|>`，不从思考中执行动作。
- 不设固定实验墙钟截止时间；保留样本、轮次、token、资源与失败边界。下载连接故障和进程退出检测不等于实验总时限。
- 独立 CPU 环境 `envs/alfworld-text`，不修改 `envs/balrog-games` 或 `envs/gemma`。准备阶段最多5 GiB新增环境与缓存，游戏压缩包36,507,267字节，解压预算1 GiB，CPU线程目标2。
- CPU smoke：官方 train split 六种任务类型各一个固定开发样本，按路径稳定排序选择，检查重置确定性、文本观察和真实动作反馈；不调用模型，不把专家计划交给模型。
- GPU smoke：先在独立开发任务冻结请求做三方法短输出一致性检查，通过后做同一开发任务的三条完整、有64轮/8192上限的 Agent 轨迹。使用空闲 GPU 0/5，串行方法避免与现有 BALROG 争抢显存；不报告正式速度或成功率。
- 开发样本不进入正式评估。正式任务拟用官方未见场景评估 split；待开发检查通过后按明确样本清单和协议新建 formal 运行。

## 数据与接口

来源：[ALFWorld 官方项目](https://github.com/alfworld/alfworld)、[0.4.2文本游戏发布包](https://github.com/alfworld/alfworld/releases/tag/0.4.2)。固定 PyPI `alfworld==0.4.2`、`textworld[pddl]==1.7.0`；仓库 master 的0.5.0尚非本次PyPI可安装版本，首次解析失败保留。

只下载预生成 `json_2.1.3_tw-pddl.zip`，不下载视觉检测器、训练权重或演示。原始文件解压到 `outputs/data/alfworld/tw-pddl-2.1.3/`，逐文件哈希与归档SHA256写入manifest。上游无公开SHA256，须区分HTTPS来源/大小/ZIP CRC检查和本地内容身份记录。

模型只接收任务说明、当前文本观察、环境允许的动作以及自己的历史响应。胜负、奖励、内部状态、专家轨迹或规划器输出不得进入模型请求。任务成功以环境 `won` 判定，不能把中间奖励当作成功。

## 操作入口与当前记录

在项目根目录运行：

```bash
python3 -B scripts/alfworld/prepare_alfworld.py prepare
python3 -B scripts/alfworld/prepare_alfworld_data.py prepare
```

以上入口创建唯一smoke目录与tmux会话，拒绝覆盖已有环境/数据，日志位于outputs/logs/other或data/smoke。已有资源应先检查对应summary与manifest，不重复运行准备入口。

- [首次环境解析失败](../../outputs/experiments/smoke/alfworld-text/20261024-202448-alfworld-environment-e9834a/summary.json)：0.5.0不在PyPI，未安装依赖；空环境与脚本快照保留。
- [固定0.4.2的环境准备](../../outputs/experiments/smoke/alfworld-text/20261024-202508-alfworld-environment-c7de2a/README.md)：实际状态见summary及退出状态。
- [文本数据准备](../../outputs/experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/README.md)：实际状态见summary及退出状态。

完整接入验收要求：环境确定性与动作检查通过；三方法同输入短解码一致；真实模型至少完成一次合法动作→新观察→下一次模型请求；三条轨迹产物、真实退出状态和汇总完整。任务成功与管线验收分列；触及token上限且没有工具闭环不能声称已通过。

## 本机文件系统适配

官方Fast Downward会在共享库仍被加载时删除其临时副本。本机NFS会保留`.nfs`文件，导致`TemporaryDirectory`清理时报ENOTEMPTY。[首次CPU失败](../../outputs/experiments/smoke/alfworld-text/20261024-202945-alfworld-cpu-check-fc7442/summary.json)保留完整证据。适配仅在当前进程的fast_downward模块中为临时目录设置`ignore_cleanup_errors=True`，保持每个环境独立库副本、原始库字节和函数调用不变；不改全局tempfile或已安装依赖文件。临时目录仍在对应outputs/tmp运行目录，环境关闭卸载共享库后才可清理。后续CPU检查验证实际初始化和动作结果。

环境与数据已准备成功：4027个原始文本游戏文件，解压数据约361 MiB；实际版本锁、逐文件SHA256及来源在上述归档。下一阶段入口：

```bash
envs/alfworld-text/bin/python -B scripts/alfworld/check_alfworld_text.py prepare
envs/alfworld-text/bin/python -B scripts/alfworld/run_alfworld_text.py prepare \
  --cpu-run <已通过的CPU运行目录> \
  --baseline-run outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21 \
  --pair 0,5
```

GPU开发运行先执行2个固定请求×3种方法的32 token检查，4组AR对照必须精确一致，然后执行同一开发任务的三条真实轨迹。启动前冻结源码、输入、数据和worker配置；成功退出和闭环验收分列。已授权的CUDA OOM恢复在真实轨迹阶段最多3次：保持当前环境与历史，重启所属worker并重发未完成请求，保留全部失败原始记录和耗时；其他基础设施错误停止诊断。

## 2026-10-24 20:32 状态

[CPU检查](../../outputs/experiments/smoke/alfworld-text/20261024-203036-alfworld-cpu-check-4dce3d/summary.json)退出0：六类任务、12次真实动作、6组重复初始化与3个思考/动作解析用例通过。原始split包含train3553、valid_seen140、valid_unseen134，另有200个未纳入开发选择的其他路径游戏；这些是压缩包文件数，不代表过滤后的正式任务数。

[GPU开发运行](../../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/README.md)已启动，使用GPU0/5；当前状态见[live](../../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/live.json)与[summary](../../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/summary.json)。先短输出检查，再三方法同一开发任务的真实闭环；尚无正式ALFWorld结果。

数据包来源元数据另存于[官方release快照](../../outputs/experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/official-release-metadata.json)，对应字节数与下载后记录一致。

2026-10-24 20:35：[实际ALFWorld输入短解码检查](../../outputs/experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/results/decode-check.json)已通过，6条响应、4组AR与投机方法逐token精确比较全部一致。三个worker正常退出。控制器已自动进入真实开发轨迹阶段，AR正在加载/预热；尚未完成三条轨迹，最终验收以summary和退出状态为准。

## 100任务正式实验与自动衔接（2026-10-24）

用户明确授权等待BALROG和ALFWorld测试结束后立即开始正式实验，也是100条。沿用现有矩阵口径：**100个独立任务，AR/EAGLE-3/DFlash各执行一次，共300条正式轨迹**。不把开发smoke改名或并入正式结果。

### 固定样本与协议

从官方`valid_unseen`的134个可用任务中，按六类任务占比用最大余数法分配100个名额；类内按`SHA256(20261024:relative_path)`排序取样，类别交错执行。选择过程不读取模型结果、不按成功与否筛选；样本与源文件SHA256在任何正式模型调用前冻结。正式结果注明100任务子集，不能称为完整134题官方成绩。

| 任务类型 | 官方可用数 | 本次样本 |
| --- | --- | --- |
| 拾取并放置 | 24 | 18 |
| 借助照明观察物体 | 18 | 13 |
| 清洗后放置 | 31 | 23 |
| 加热后放置 | 23 | 17 |
| 冷却后放置 | 21 | 16 |
| 拾取两个物体并放置 | 17 | 13 |

模型、目标/草稿FP32、16/32层双卡切分、thinking、贪心、rep1、8192输出token、65536上下文、64轮均与通过的ALFWorld开发协议一致。没有固定墙钟或单轮时限。正式前只做100个初态的CPU准备，不调用模型；预热使用开发输入，计时单独排除。

四组为`0/5、1/2、3/4、6/7`。每5个任务构成一个方法工作块，共60块，块的方法顺序轮换；四组动态独占领取，逐任务结果目录拒绝覆盖。每块复用持久worker，完整输入、原始token/周期、模型计时、任务成功、无效动作和截断均保留。不同历史或未完成工作量不可直接当作等工作量加速。

### 启动门槛与异常处理

控制器每5秒检查前置条件，满足后自动启动四组，无需再次确认：

1. BALROG实际最终运行退出0，summary为completed，共300条终止轨迹且每方法100条；如原CUDA OOM监督器产生续跑，跟踪其最新active_run。
2. ALFWorld开发运行真实退出0，短解码检查通过，三方法完整闭环均通过。此条件已满足：AR/EAGLE-3/DFlash均成功完成同一开发任务，各13轮、12次实际动作。
3. 正式控制器CPU验收通过，等待期间源码、CPU/GPU环境、数据、模型配置与冻结输入未变化。

前置实验失败或会话消失且无退出状态时，停止推进并归档错误，不把进程消失当成完成。正式CUDA OOM最多3次全局恢复：保留当前环境和消息历史，重启所属worker，重发尚未完成的请求；同一输入经新worker仍失败则停止诊断。全部失败尝试及成本保留。其他基础设施错误或连续三次普通模型错误停止任务组，控制器停止同次正式运行的其他组并保留产物。

### 运行与验收入口

- [正式运行](../../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/README.md)，RUN_TAG=`20261024-205201-alfworld-100-paired-formal-77a5df`；会话`alfworld-20261024-205201-alfworld-100-paired-formal-77a5df`。
- [实时状态](../../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/live.json)、[汇总](../../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/summary.json)、[抽样审计](../../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/sampling-audit.json)；日志、等待记录及最终status见[run.json](../../outputs/experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/run.json)。
- [控制器CPU验收](../../outputs/experiments/smoke/alfworld-text/20261024-205131-alfworld-formal-controller-check-e982fc/summary.json)：100任务/300运行项唯一性、完成门槛、加权指标、13条真实AR输入与动作完整回放、截断不执行动作、同输入OOM停止策略共6类检查通过，零新增模型调用。回放中的原始计时不可视为新性能测量。
- [运行脚本](../../scripts/alfworld/run_alfworld_formal.py)、[采样/轨迹/汇总实现](../../scripts/alfworld/alfworld_formal.py)、[CPU验收入口](../../scripts/alfworld/check_alfworld_formal.py)。现有BALROG和ALFWorld开发脚本保持冻结。

2026-10-24 20:55：100个初态均已归档，控制器已进入`waiting_prerequisites`，实际检测ALFWorld测试通过、BALROG为294/300；尚未启动正式GPU worker。最终完成必须四组退出0、300条唯一正式终止记录与结构化汇总齐备。


## 2026-10-25阶段结果

正式控制器于2026-10-24T22:40:21.186704+08:00在前置完成后自动启动。截至本次[诊断复核](../../outputs/experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/summary.json)，已完成299/300：AR99条、56成功；EAGLE-3和DFlash各100条、各56成功、41条输出上限、3条轮次上限。最后一条AR仍在生成，没有最终退出状态。

99个共同完成任务中98个的可见思考/回答、动作、停止原因和逐响应token数一致；这98个累计模型时间对应EAGLE-3约2.08倍、DFlash约2.46倍AR耗时比，排除加载及预热。此为debug阶段统计，不能替代全部100题最终报告或证明token-ID逐项一致。另1个任务`alfworld-1b4e49ebc9ae4cb4`第41轮AR较两种投机方法少一行思考`Target: garbagecan 1.`、少8个token，动作不变；已从该耗时比较排除，差异原因尚未复核。

### 成功轨迹与全部轨迹的速度差异（2026-10-25 17:04）

按用户要求完成[独立分组分析](../../outputs/experiments/debug/alfworld-text/20261025-170403-success-vs-all-performance-b08015/summary.json)，退出0，零新增模型调用。原始响应条数、有效token数与模型时间均回查episode-summary；保存来源快照和响应文件SHA256。三方法成功任务集合完全相同。此时仍为299/300，未结束的AR任务及1条可见输出差异任务不进入严格配对比较。

| ALFWorld统计范围 | 任务数/方法 | EAGLE-3模型加速比 | DFlash模型加速比 |
| --- | --- | --- | --- |
| 全部可比轨迹，包含失败 | 98 | 2.0812 | 2.4583 |
| 其中任务成功 | 56 | 1.7074 | 1.9768 |
| 其中任务失败 | 42 | 2.3397 | 2.8026 |

加速比为同一任务集合累计AR模型秒数/方法模型秒数，包含prefill和decode，排除加载、预热；不是四组并行运行的总墙钟比。成功组相对全部组下降17.96%/19.58%。成功组平均每任务4792.55个输出token，全部组8402.26；EAGLE-3接受率从全部组51.63%降至成功组41.08%，DFlash从47.22%降至36.74%。成功组prefill占比也更高，符合更小的模型加速收益；这种事后分组不能证明重复输出或任务成功本身的因果作用。

仅decode计时，全部组EAGLE-3/DFlash为2.4170/3.0233倍，成功组2.0123/2.4977倍。成功组平均模型耗时AR702.53秒、EAGLE-3 411.47秒、DFlash355.38秒。保留全部正式结果作为主口径，成功组作为补充，避免将选择成功任务后的性能当作完整评估表现。运行尚未全部结束，仍为阶段统计。

## 原始正式实验完成与后续扩充

2026-10-25 17:39:03，原100题×三方法正式控制器真实退出0，summary为completed、300/300；逐任务核对三方法各56成功、41条output_token_limit、3条turn_limit，所有GPU已释放。上述17:04分析仍保留当时299/300快照，不覆盖为最终分析。

用户随后授权额外筛选剩余34个valid_unseen和140个valid_seen，并指定筛题只用一种方法。新阶段的[DFlash成功条件子集](success-conditioned-agent.md)独立归档，复用56个旧成功任务，旧100题评估及其抽样口径保持可追溯。
