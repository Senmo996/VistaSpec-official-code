# 成功任务筛选与条件性能比较

## 目的与授权

2026-10-25，用户要求扩充BALROG和ALFWorld，使分析样本中的任务成功；随后明确筛题只使用一种方法，并优先缩短整个流程。新运行统一使用最快的DFlash筛选，只有入选的新任务才补跑AR/EAGLE-3，直接复用筛选时的DFlash轨迹。原来的100题随机/固定种子正式结果保留。

这是**以DFlash成功为条件的性能子集**，不是无条件benchmark成功率。只用一种方法筛选不能预先保证另外两种方法一定成功。此前三方法成功任务集合一致，但存在少量输出差异；后续验证结果独立记录。如果AR/EAGLE-3失败，保留在冻结清单中并报告差异，不悄悄换题、不反复重试成功。

研究问题：成功任务上的prefill/decode及模型耗时、接受率和接受长度；DFlash筛选后其他解码方法能否保留任务结果。筛选阶段的失败及成本全部保留，不混入成功任务计时。

## 候选预算与数据边界

| 环境 | 已有三方法成功任务 | 新候选上限 | 目标 |
| --- | --- | --- | --- |
| BALROG | 25 | 300，五类各60个新种子 | 累计100个DFlash成功任务 |
| ALFWorld | 56 | 剩余34个valid_unseen＋140个valid_seen | 累计100个DFlash成功任务 |

BALROG种子由`SHA256(20261025:screen:game:index:nonce)`确定，排除原始100题种子和开发种子42/43/44/4242，五类交错。初始化时排除与原始样本或本批先前样本初始观测签名相同的候选，排除记录保留；不追加未授权候选。当前300个候选中有10个初始观测重复，实际进入模型筛选290个。

ALFWorld使用官方原始PDDL文件及SHA256，排除原100题和train。先按固定顺序遍历剩余valid_unseen，再遍历valid_seen；每个split内部按任务类型交错，类内按`SHA256(20261025:relative_path)`排序。两种split的选中数和指标单列，不能将合并结果标为unseen成绩。

上限为474条DFlash筛选轨迹、238条AR/EAGLE-3复核轨迹，共最多712条新轨迹，去重和提前达标会减少实际工作量。目标不足时在候选耗尽后停止，并报告缺口；不会无限追加或重试。继承25/56条已有成功结果不重复调用模型。旧BALROG存在24/24与16/32层历史混合放置，旧计时保留来源，新的统一16/32计时单列。

## 模型与执行

沿用通过验收的Gemma、EAGLE-3、DFlash模型和权重版本、目标/草稿FP32、视觉模块BF16、TF32关闭、efficient SDPA、16/32层双卡放置、thinking、贪心temperature0、repetition_penalty1、每轮8192输出token、65536上下文和64轮。消息、环境、动作解析和停止条件直接复用原始正式episode函数。

- GPU配对为0/5、1/2、3/4、6/7。每组使用持久worker连续处理同一环境/方法；每个worker只加载、预热一次，无逐题模型加载。
- 调度按剩余工作量及方法耗时权重分配空闲组；空闲组可转向另一环境，或补做已冻结子集的AR/EAGLE-3。
- 只在DFlash筛选成功的任务上运行另外两种方法。复核与另一环境的筛选可以并行。
- 选中的是固定候选顺序中最早的75/44个成功任务；必须等待更早的在途任务结束后才能冻结，避免由完成快慢决定入选。少量已经开始的额外任务正常结束并保留，不因凑满数量而强杀。
- 无总墙钟、单轮或轨迹时限。CUDA OOM最多3次全局恢复，续跑继承已用次数；同一请求在新worker中继续OOM则停止重试该请求，单独标记`resource_exhausted`、`not_evaluated_due_to_resource_limit`，保留原始错误及成本，再处理其他候选。资源失败不能解释为模型未完成任务；报告时单列。其他基础设施异常、连续3次模型错误或连续3次资源失败停止诊断。
- 初始化使用各环境4个CPU进程，不调用模型；实际解释器、依赖列表和样本签名在各环境initialization.json记录。

模型计时包含prefill/decode，排除加载和预热；请求/轨迹墙钟另存，不把四组并行总历时当作单方法加速比。成功子集按结果筛选，运行顺序与共享负载变化亦可能影响计时，均属于报告边界。

## 验收与入口

[运行脚本](../../scripts/success_subset/screen_success_tasks.py)有独立的scheduler smoke、候选冻结、初始化、持久worker和控制器入口。当前[CPU调度检查](../../outputs/experiments/smoke/success-conditioned-agent/20261025-190152-success-screen-scheduler-check-d02aa3/summary.json)退出0，检查固定候选与旧题不重叠、先完成不优先入选、候选耗尽停止、失败题不进入额外方法、并发领取不重复。模型和episode实现未变化，复用已有三方法GPU验收，不重新跑完整模型检查。

正式完成须满足：控制器和所属worker真实退出；目标达成或预算耗尽的原因明确；所有已领取任务有终止记录；选中新增任务AR/EAGLE-3复核完整；summary、筛选清单、失败记录、日志状态和索引齐全。工作流结束不等于两个环境都凑满100题，也不等于已证明三种方法全部成功。

首次扩充运行（已失败，保留原档）：

- RUN_TAG：`20261025-190202-dflash-success-screen-and-verify-e9dd47`。
- tmux：`screen-20261025-190202-dflash-success-screen-and-verify-e9dd47`。
- [运行与预算](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/run.json)、[实时状态](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/live.json)、[汇总](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/summary.json)。
- [产物导航](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/results/README.md)分开保存两环境、三方法的原始轨迹、持久worker、调度和最终选择。
- 启动日志与最终status均由run.json引用；本轮2026-10-25 19:02启动并行CPU初始化，随后自动进入四组GPU筛选。

19:07:24，两环境初始化完成，冻结BALROG 290个无重复初始观测的候选及ALFWorld全部174个候选；初始化记录包含各自实际解释器和依赖。19:07:29，四个持久worker已启动加载，初始分配为三组BALROG、一组ALFWorld，均为DFlash。后续按剩余任务动态分配，实际阶段见live.json。

19:09，四组均通过8-token预热并进入真实DFlash筛选，BALROG已保存实际模型响应并执行到后续决策，ALFWorld进入第一轮生成；8张GPU均已加载。证据见[启动验收](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/startup-verification.json)，不代表候选筛选或目标100题已完成。

19:18，用户要求停止进一步GPU利用率优化、让原任务继续。[有限CPU亲和性诊断](../../outputs/experiments/debug/success-conditioned-agent/20261025-191549-gpu-utilization-cpu-affinity-b36845/summary.json)已于19:17:50退出0并恢复原设置；随后逐线程核对103个线程的亲和性均恢复，没有后台调优进程。正式运行未重启、未修改模型或生成参数。诊断涉及第0组的两个30秒区间，见[计时分段记录](../../outputs/experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/timing-diagnostic-segments.json)，后续性能比较应单独处理这些区间。

启动命令：

```bash
python3 -B scripts/success_subset/screen_success_tasks.py check-prepare
python3 -B scripts/success_subset/screen_success_tasks.py prepare --check-summary <当前通过的smoke目录>/summary.json
```

已有运行正在执行时不要重复prepare；查看上述live/summary即可。停止使用所属tmux会话，控制器会清理自己的worker并保留全部产物。

## 2026-10-26 容量故障与续跑

08:47:10，首次扩充运行退出1。ALFWorld任务`alfworld-2c7335926ac27ff1`第64轮约27.7K输入token的prefill申请2.85GiB显存失败；自动更换worker后，同一请求再次OOM。全局3次重试中已用1次。原控制器将此异常传播到所有卡组，中断了另外两条ALFWorld DFlash和一条BALROG AR轨迹。原始失败目录、日志、状态和指标保持不变。

停止时BALROG已完成282个候选：75成功、203输出上限、4环境步数上限，结合继承的25题已冻结100题清单。ALFWorld正常终止57个候选：24成功、30输出上限、3轮次上限，加继承56题累计80个成功；另1题资源失败、2题中断。新增任务的AR/EAGLE-3完整复核尚未完成，因此这里的100/80是DFlash筛选成功数量。

[恢复smoke](../../outputs/experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/summary.json)于09:10:11退出0：3项故障隔离检查通过，3条真实环境回放通过，下一次模型请求与原待处理请求一致，保留8＋23＋4条模型响应，零新增模型调用。解码后端、模型权重、FP32、16/32放置、8192/65536/64预算和环境代码未变化，沿用此前GPU一致性记录。

09:10:27，[独立正式续跑](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/README.md)启动；RUN_TAG为`20261026-091026-screening-capacity-recovery-cd0dc3`，tmux为`screen-20261026-091026-screening-capacity-recovery-cd0dc3`。[run.json](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/run.json)引用实际启动日志、状态文件和恢复来源；[summary.json](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/summary.json)与[live.json](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/live.json)记录进度。

续跑复用全部339条正常终止的新候选结果和已有初态，只重新执行中断请求及后续步骤。已确认两次OOM的候选单列资源失败，候选池、顺序和总预算不增加；剩余全局OOM重试2次。初始分配为两组BALROG AR、一组BALROG EAGLE-3、一组ALFWorld DFlash，随后由原调度策略动态调整。旧GPU利用率诊断的计时区间在续跑元数据中引用，未恢复性能调优。

恢复入口为[resume_success_screen.py](../../scripts/success_subset/resume_success_screen.py)，ALFWorld状态恢复实现为[screening_recovery.py](../../scripts/success_subset/screening_recovery.py)。仅在原运行已失败且源文件未变、恢复smoke成功时允许创建新运行；已有任务在运行时不要再次启动。

```bash
python3 -B scripts/success_subset/resume_success_screen.py prepare-check --source <失败的运行目录>
python3 -B scripts/success_subset/resume_success_screen.py resume --source <同一失败目录> --check-run <通过的恢复smoke目录>
```

09:12，续跑四组均完成预热并进入正式生成，EAGLE-3已保存新响应；BALROG AR从第9轮、ALFWorld DFlash从第24轮接续。339条已完成轨迹的源汇总与恢复证据哈希保持不变。[启动验收](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/startup-verification.json)保留进程、实际卡组与日志入口。


## 筛选历时差异复核（2026-10-26 09:19）

[独立debug分析](../../outputs/experiments/debug/success-conditioned-agent/20261026-091951-balrog-alfworld-screening-workload-7afda5/summary.json)退出0，核对中断前BALROG 282条、ALFWorld 57条已终止DFlash轨迹的响应数、token和模型耗时；未新增模型调用。BALROG/ALFWorld平均交互8.29/25.16轮，生成11047/11987 token，模型498.81/820.45秒，其中prefill66.57/290.69秒。平均单题模型耗时相差1.64倍，额外321.64秒中约69.7%来自prefill；成功子集75/24题分别369.89/756.16秒，相差2.04倍。此前大部分阶段为三组BALROG与一组ALFWorld，累计DFlash卡组占用39.84/14.54组小时，使完成候选数差异放大。BALROG有124题首轮输出触顶终止，ALFWorld有9题，较快完成计数也包含较早失败。口径排除在途和资源失败，属于当前不同题型/划分下的描述性分析；不能当作纯算法加速比或整个benchmark的固有难度比较。


## 剩余历时估算（2026-10-26 11:09）

[独立debug估时](../../outputs/experiments/debug/success-conditioned-agent/20261026-110904-remaining-work-eta-bc425e/summary.json)退出0，零GPU/模型调用。当时BALROG新增75题的AR已16题、EAGLE-3已15题；ALFWorld累计83个成功任务，还差17题。BALROG逐题DFlash已有耗时配合当前16/15个配对方法比值估算剩余负载；ALFWorld使用已结束的29个seen候选联合抽样成功/耗时，其他方法比例来自原56个共同成功任务。按持久四卡组及现有工作量权重模拟1,000次，剩余总时间中位17.40小时、P10/P90为15.81/19.00小时；BALROG复核约7.55小时，ALFWorld筛选中位8.53小时，随后补跑新增44题的AR/EAGLE-3。中心预计北京时间10月27日04:33完成。规划可按约18小时、保守至27日上午9点；经验分位数不等于校准置信区间，后续任务难度、方法比值变化和额外故障可能延后。不设置任何强制截止时间，也不修改运行配置。


## 正式完成与核验（2026-10-28）

[正式续跑汇总](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/summary.json)显示控制器于**2026-10-27 02:32:31 +08:00退出0**。BALROG新增75题的AR/EAGLE-3各75/75完成，与继承25题合并为100题三方法全部成功；ALFWorld新增44题的AR/EAGLE-3各44/44完成，与继承56题合并为100题三方法全部成功，包含72 unseen、28 seen。共200个选中任务、600条成功的正式方法轨迹，含复用的历史结果。

ALFWorld实际筛选105个候选，45成功、46输出上限、13轮次上限、1资源失败；冻结其中44个新成功任务，另1个为达标时已经在途的额外成功任务，未替换冻结样本。BALROG282个已筛选候选和所有失败成本保留。两个环境均达成目标，不追加候选。

2026-10-28用户要求恢复中断任务时，[独立debug完成核验](../../outputs/experiments/debug/success-conditioned-agent/20261028-095226-completed-success-subset-audit-7eb812/summary.json)确认：600条选中轨迹的summary哈希、请求关联、响应数、token及计时指标均与原始记录一致，环境终止事件确认任务成功；14个GPU作业和14个worker全部退出0。正式运行已完成，因此本次未重启推理；8张GPU均空闲。完成入口见[completion-verification.json](../../outputs/experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/completion-verification.json)。此核验不宣称三种方法逐token相同；速度比较仍须遵守前文分层与配对口径。

## 2026-10-30 实验一加速差距诊断

[独立debug诊断](../../outputs/experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/README.md)于09:55:55 +08:00退出0，零新增模型调用，缓存修改继续暂停。600条正式轨迹/9918次响应的原始token、输入及处理后图像张量哈希、周期计数和计时通过核验；全部200题三方法输入输出一致。统一16/32双卡放置后保留ALFWorld 100题、BALROG 89题，11个历史配置不一致任务在全样本结果中继续保留。

主要发现：全100题中ALFWorld每轮平均4274输入/267输出token，BALROG为2571/685；每题平均22.55/10.51轮。两者均逐轮全量prefill，其AR耗时占比分别20.35%/4.96%。因此EAGLE-3的模型总加速比为1.65/1.96，而纯解码为1.99/2.06；DFlash为1.91/2.35与2.49/2.54。统一放置及仅新增任务的敏感性分析方向不变。草稿接受率、接受长度在ALFWorld略高，当前数据不支持将总加速差距解释为跨模态接受能力差异。

[中文诊断报告](../../outputs/experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/results/diagnosis.md)是本次解释与统计边界的权威入口，含输入构成、计时定义、任务bootstrap区间、描述性耗时分解、源码依据及下一步建议；[图表目录](../../outputs/experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/figures/README.md)提供PDF/SVG/PNG。这是对正式数据的debug事后诊断，不是新增正式性能测量，也不能把去掉prefill的时间当作真实跨轮缓存结果。两个环境任务及长度不同，尚不能识别模态的因果影响。
