# Sokoban 图像 Agent：100题缓存配对实验

用户于2026-11-03将新增基准改为推箱子100题，要求可见决策说明和可解析动作全部计入输出token，其余限制与BALROG一致；验证通过后立即启动正式实验。迷宫8题不再启动，其准备和失败协议检查保留，见[迷宫记录](maze-agent-pilot.md)。

## 目的、对照与边界

在另一图像Agent环境中，测量HiViS相对AR的解码吞吐、模型耗时、接受长度/接受率及沿任务累计投机周期的变化。目标模型为Qwen2.5-VL-7B，FP32双卡一组，4组并行。完整历史、跨轮目标/草稿KV与图像缓存开启，greedy、图像processor和HiViS参数沿用[缓存BALROG实验](cross-turn-cache.md)。主实验只运行AR和HiViS。

每组交替AR或HiViS驱动环境，另一方法在同一组卡上回放完全相同的冻结图像、文本历史与请求。逐token、停止原因和比较配置必须一致；首任务前两轮还用独立namespace检查冷/热缓存逐token一致，warmup与这些复核不进入性能统计。不同环境之间不强行对齐图像尺寸或真实解题长度。

正式100题全部保留，包括失败、无效动作和触及限制的轨迹；不进行模型成功率筛选。指标只纳入formal原始结果。短成功与反复无效操作应分别解释，不能预设接受率必然下降，不能将失败循环直接解释为一般Agent现象。

## 环境、地图与动作

- [VAGEN](https://github.com/mll-lab-nu/VAGEN)固定提交 `41df5e7dc4cd6d75b1d38244208d6931382d7bca`，底层[gym-sokoban](https://github.com/mpSchrader/gym-sokoban)固定提交 `8e06e44e8bf3bb8bc73eeb1e7f0354508ce3fc89`。两份上游源码均不修改。VAGEN仅稀疏获取推箱子与公共环境入口；通过独立模块命名空间导入其原始地图生成器，避免加载训练栈。
- 6×6、1箱、最短可解长度5–64步。布局与状态由VAGEN生成器生成；正式候选种子从20000递增，验证从90000递增。只按环境可解性和完整初始布局去重，两个集合互不重叠；不看任何模型输出。100个正式地图实际使用种子20000–20105，排除6个重复初态；4个验证地图为90000–90003。实际最短解5–9步。
- 版本数据在[固定地图目录](../../outputs/data/sokoban/vagen-6x6-box1-min5-v1/README.md)，`samples.json`、`provenance.json`和`states/`记录种子、来源、SHA256、参数及重复排除。求解器路径保存在CPU验收结果中，仅供核验，不提供给模型。
- 原始像素图96×96，固定最近邻放大4倍到384×384后送模型，两方法每轮处理一致；同时保存原始图。不加入隐藏地图、坐标、状态数组、奖励或正确路径。输入含公开规则、颜色图例、当前图像、动作是否移动/推箱/受阻的反馈及完整历史。
- 模型输出`Explanation: ... <|FINAL|>up/down/left/right中的一个<|END|>`；非空说明包含可见状态与决策依据，没有最低长度或固定篇幅。解析器只执行单个合法方向，不能从错误格式中猜测或补全动作。方向对应上游push动作1/2/3/4，无箱时即普通移动；完成推箱后按上游规则自动结束。
- 成功依据官方`all_boxes_on_target`，不以形状奖励阈值代替。保留原始奖励、位移、推箱次数、完整状态转移和终止原因作为审计输出。

## 预算与运行规则

| 项目 | 正式设置 |
| --- | --- |
| 任务 | 100个固定独立初态，全部保留 |
| 方法 | AR＋HiViS，同卡组配对 |
| 卡数 | 8张A40，4组双卡 |
| 精度 | FP32 |
| 轮次 | 最多64次模型回复，每轮一个动作；无效回复也计轮次 |
| 单次输出 | 最多8192token，说明和动作一起计数 |
| 总上下文 | 65535token |
| 历史/KV | 完整历史＋跨轮复用 |
| 时限 | 无实验总墙钟截止、无正式请求超时 |
| 重试 | 全局最多3次worker恢复，每失败请求1次；恢复核对上一回复 |

这是按BALROG对齐后的Sokoban协议，不是原封不动的VAGEN排行榜：原VAGEN评估支持每回复多个动作、更小轮次/输出预算和不同难度配置；这里单动作、64轮、8192输出及指定最短解范围均在run中记录。正式模型权重和解码参数不随任务表现调整。

## 验收、启动与产物

1. [prepare_sokoban.py](../../scripts/multimodal_transfer/prepare_sokoban.py)：独立CPU环境`envs/sokoban`，固定104个初态；核对原生图与恢复图一致、四方向位移及推箱反馈、最短解逐步重放和自然成功终止。首次准备缺少上游间接依赖requests，失败归档保留；补齐后已通过。
2. [run_sokoban.py](../../scripts/multimodal_transfer/run_sokoban.py)：`prepare --run-type smoke --environment-check <run>`，4个独立开发任务、每题最多8轮，AR/HiViS配对、冷/热缓存复核。要求EOS、严格说明/动作解析及错误拒绝、各题存在合法动作、跨任务真实位移/推箱、所有输出配对一致与缓存复用；模型失败和偶发不完整回复保留，不能把通路验收当作100题成功保证。
3. [start_sokoban_pipeline.py](../../scripts/multimodal_transfer/start_sokoban_pipeline.py)：`prepare --environment-check <run>`，用tmux运行上一步，读取其真实退出状态；通过后立即新建formal100运行。失败则保留日志并不启动formal，避免将未验收接入用于正式报告。
4. [sokoban_agent.py](../../sdbench/sokoban_agent.py)负责图像输入、严格解析、冻结初态与完整历史；[CPU回归](../../tests/test_sokoban_agent.py)核对动作边界、隐藏信息隔离、推箱终止、图像尺寸和跨轮历史。

run.json固定实际命令、配置/源码哈希、上游版本、种子、资源、日志/状态路径和验收；每次新运行独立归档。结果含原始完整worker响应/逐周期trace、配对统计、请求、图像、事件、summary和live状态。正式结束自动生成周期图，删除每回复末周期后沿整条任务累计周期归一化为10区间，同时保存未删除末周期的审计结果与逐任务计数。

**当前记录**：16:35:01，[CPU验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-163443-sokoban-environment-map100-83a1b5/summary.json)退出0，104/104地图通过。16:36:03启动[自动验证→正式100流程](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-validate-then-formal100-c53361/README.md)；实际子运行由其[children.json](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-validate-then-formal100-c53361/children.json)进入，流程退出0只表示formal已发起，正式完成应查看formal自身summary和退出状态。

## 2026-11-03正式启动

4题原[smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-cached-agent-4-20dafa/summary.json)因最初额外设置的“每题至少移动一次、所有回复均合法”门槛退出1，自动启动器因此正确停止，未绕过门槛启动正式。全部4个worker实际均退出0，32条源回复对应64条方法测量、32项配对和16项冷/热缓存复核均一致；31/32源动作合法，另1条EOS不完整输出被正确拒绝且未执行动作；共5次真实移动、4次推箱，4题均在8轮开发预算内未解出。

随后明确将环境/解码接入验收与模型求解表现分开：保留原失败记录，使用独立只读审计核对所有配对、缓存、动作/拒绝记录、状态变化和源码/输入哈希；推理、提示、模型和轨迹代码未改变，只修订验收谓词及说明，不新增GPU调用。首个审计仍要求全合法而失败，记录保留；最终[通路审计](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-164250-sokoban-pipeline-qualification-audit-47eed9/summary.json)于16:42:52退出0，明确记录0/4成功、1条拒绝和平均81.3125输出token，不能称为模型求解能力通过。

16:43:09立即启动独立[formal100](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/README.md)。[run与日志/状态](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/run.json)、[实时进度](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/live.json)、[最终汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/summary.json)。会话`stage2-20261103-164309-sokoban-cached-agent-100-745826`；4组双卡、100固定地图、64轮、8192输出、65535上下文，全部结果保留。若正式中重复受阻占主导，须单独分析失败循环，不能直接解释为正常Agent性能退化。

## 2026-11-04回放中断与复核

正式运行于03:29:27退出1：任务sokoban-s20030的turn53（第54轮）AR/HiViS在输出索引55开始不同，配置/输入相同、停止原因相同；控制器按严格配对协议停止其他回放。100条源闭环均已采集，0通关，52turn_limit、32environment_limit、16token_limit，共6270回复；AR4505、HiViS4189，合计8694/12540方法响应。已配对2424项，其中2423一致、1不一致，35题配对完整。没有触发worker重试，当前不能报告formal100完成。

09:15启动[独立冷/热缓存诊断](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60/README.md)，8卡四组、8个请求：AR/HiViS各做turn53冷缓存重复，以及从turn52重建缓存后生成turn53；8192输出和65535上下文不变，不自动修改或覆盖正式结果。原始计数与失配项见[进度审计](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60/results/source-progress-audit.json)。当前尚未定位数值差异与缓存累积的贡献，正式暂未续跑。

## 2026-11-04允许输出差异并继续

用户明确要求“不一致也没关系，继续跑”。停止独立诊断并保留[停止说明](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60/user-stop.json)。后续只对输入/模型配置/卡组不同保持硬失败；输出token或停止原因差异保留并计数，不再作为中断条件，不宣称逐token无损等价。

新增[续跑脚本](../../scripts/multimodal_transfer/resume_sokoban.py)从原始100条冻结轨迹规划缺失回复，复用8694条既有测量，只补3846条：原卡组0–3分别补1024、756、1057、1009条。原失败运行和原始输出不覆盖；续跑在独立formal运行中引用原始formal数据，最终汇总两部分。中途恢复按同一任务第0轮至断点前一轮的冻结请求逐轮重建KV（每次仅2个预生成token、不计测量、不执行环境动作），再处理完整的当前原始请求；原始历史文本保留，恢复后的第一条回复单独标记，新增轮次继续正常跨轮缓存。正式8192输出/65535上下文/64轮、FP32与同卡组对照不变。

3项CPU检查通过：只选择缺失的方法/轮次、拒绝重复记录、保留输出差异而仍拒绝输入/配置/卡组差异，以及逐轮恢复不改写原始请求。原模型校验回执及20项权重文件身份未变。[首个恢复smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261104-092220-sokoban-resume-prefix-check-19aa42/README.md)在冷启动完整长历史预填充时触发CUDA unspecified launch failure并失败归档；独立诊断也出现过相同错误。改为逐轮增长缓存后，09:26:55启动[增量缓存恢复smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261104-092654-sokoban-resume-prefix-check-62d58b/README.md)，AR/HiViS各验证1个缺口及其前缀恢复（8token短输出仅用于smoke），通过后启动正式剩余回放。恢复调用不进入性能指标；若正式过程中再次发生可恢复的worker/CUDA错误，遵循原全局3次、单请求1次恢复预算。

增量恢复smoke于09:30:23退出0：HiViS恢复至turn51后复用34299个target token、24148个draft token，52张历史图均命中缓存；AR恢复至turn55后复用36986个target token、56张历史图均命中缓存。两项短回复完成，未再触发冷启动长历史的CUDA错误；这只验证恢复路径，不证明输出逐token一致。

09:30:41启动独立[正式续跑](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/README.md)，会话`stage2-20261104-093039-sokoban-continue-allow-differences-87eb85`。资源为原四组双卡；配置、预算与日志/退出状态入口见[run.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/run.json)，实时计数见[live.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/live.json)，结束后在[summary.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/summary.json)核对合并12540条响应、6270项配对及100条任务覆盖。原失败结果保留；新增差异单独汇总，不能据此宣称严格无损解码。

## 2026-11-04接受率中期分析

按09:34:49冻结快照做独立[debug分析](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/README.md)，不调用模型、不改写运行中结果。快照共8696条方法回复，其中HiViS4190条；仅使用已经完整采集的65条HiViS轨迹、4084条回复，排除两条只采集到52/64、54/64轮的部分轨迹，其余33条HiViS尚未开始。完整指测量覆盖完整，65题源任务均未通关。

主要口径与此前累计周期图一致：删除每次回复的最后一个投机周期，按整条任务剩余周期归一化为10区间；接受率为accepted_committed / proposed_path_tokens，按任务聚类bootstrap5000次，种子20261103。共105101个周期。前20%接受率85.1181%，后20%72.6708%，差值−12.4473个百分点，95%区间[−14.7433,−10.3361]；63/65题后段低于前段。平均接受草稿长度由3.9856降至2.5245 token/周期。10区间接受率依次为87.78、82.17、79.74、76.43、75.47、74.11、73.05、73.01、73.17、72.15%；形状是前段下降、后段接近平台，并非每一段严格单调。

稳健性检查：各任务等权的前后差为−13.8559个百分点，95%区间[−15.3255,−12.3566]；保留回复末周期仍下降9.9637个百分点。排除10条token_limit任务后55/55题下降，整体85.9037%→69.8995%，差值−16.0042个百分点。由HiViS驱动的50题下降12.1557个百分点，回放AR历史的15题下降13.4679个百分点。[详细统计](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/results/trends.json)、[逐任务变化](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/results/task-deltas.json)、[图及矢量导出](../../outputs/experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/figures/README.md)均已归档，分析09:35:03退出0。

这是未完成formal100的中期现象诊断，存在已完成任务选择与失败轨迹适用范围限制；支持当前Sokoban失败轨迹中HiViS接受率随后程下降，不能单独归因于多轮机制或视觉token裁剪，也不代替最终100题结果。

## 2026-11-04正式100题完成

正式续跑于15:05:05正常退出0，四个卡组均退出0且无worker重试，8张GPU全部释放。复用原8694条回复，新增3846条，合并为AR/HiViS各6270条、合计12540条方法回复；100题全部覆盖、无重复request/method键，6270项配对的输入/配置/卡组条件均一致，6266项输出一致、4项输出差异按用户授权保留。完整测量不代表任务通关：源任务成功0/100，52题turn_limit、32题environment_limit、16题token_limit。方法回复层面AR17次length、HiViS16次length；两方法输出长度存在差异，不宣称严格无损等价。

[正式汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/summary.json)包含全量性能与周期统计；[退出状态](../../outputs/logs/eval/formal/20261104-093039-sokoban-continue-allow-differences-87eb85.20261104-093039-c64a49.status)已核对。总输出token为AR672379、HiViS664293，纯解码吞吐6.0819、8.8320 token/s；总解码耗时比1.4698×、含完整worker请求耗时比1.3884×，这些时间比包含4条不同输出。全周期平均接受长度2.9078 token，接受率75.8728%。

全100题累计周期趋势延续中期结果：排除每次回复末周期后共有163723周期，前20%接受率85.3412%，后20%72.2650%，下降13.0762个百分点；任务bootstrap95%差值区间[−14.8084,−11.4048]。保留全部169993周期仍下降10.6364个百分点。上述为失败轨迹的观测现象，尚不能单独识别多轮或视觉裁剪的因果贡献。[PNG图](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/figures/cycle-progress.png)、[PDF图](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/figures/cycle-progress.pdf)、[原始周期分箱](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/results/cycle-counts.json)均已验证存在，旧中期debug分析继续保留。

## 2026-11-06 独立验收

[独立验收](../../outputs/experiments/debug/multimodal-agent-transfer/20261106-120651-sokoban-independent-acceptance/summary.json)（零推理）：

- **完整性**：从原始 worker 记录重建全部 12540 条测量，每条都按源请求重新校验通过；合并结果与原运行加续跑逐字段一致。6270 项配对的输入、配置和卡组全部相同。
- **输出差异**：仍是 4 项，均在第 49/53 轮的长缓存上下文中，其中一条 AR 写满 8192 token。冷/热缓存复核 16/16 一致。
- **复现**：解码耗时比 1.4698×、接受率 75.87%、前后 20% 接受率 85.34%→72.27%（−13.08 个百分点，独立 bootstrap 区间 [−14.84, −11.41]）均逐位复现。只用输出一致的轮次时，解码耗时比为 1.446×；再排除 4 条恢复后的首条回复，为 1.441×。
- **局限**：100 题全部未解出。每题约 54 个环境步中，成功移动的中位数只有 2 格（最多 4 格），16 题从未移动，轨迹以重复的受阻动作为主。所以结果描述的是失败循环中的投机解码表现，不代表正常推箱子过程。跨轮缓存只在 BALROG 上做过缓存开/关逐 token 验证，在长 Sokoban 历史上没有做过；那 4 项差异的成因也未诊断。

