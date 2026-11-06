# multimodal_transfer —— 第二组：多模态专用 SD 的 Agent 迁移

## 用途

实验二 Qwen2.5-VL-7B + AR / HiViS / HiViS＋ViSkip（历史上也包含 MSD）：资源准备、后端一致性与容量检查、ScienceQA 静态对照、BALROG 筛选与完整/去历史回放。权威方案见[多模态SD迁移方案](../../docs/research/multimodal-agent-transfer.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/multimodal_transfer/<脚本>.py`；脚本之间按包路径导入（`from scripts.multimodal_transfer import ...`）。

## 关键入口

- [stage2_runs.py](stage2_runs.py)：本主题运行归档与 tmux 启动工具（其他脚本共同导入）。
- [run_stage2_history.py](run_stage2_history.py)：固定100题完整/去历史三方法正式回放；[run_stage2_static.py](run_stage2_static.py)：ScienceQA test100。
- [stage2_history.py](stage2_history.py)：两种历史条件的请求构造、一致性核对与统计。
- [analyze_history_acceptance.py](analyze_history_acceptance.py)：解释完整/去历史接受长度差距的只读debug分析，核对相同首轮、拆分路径长度和接受率、比较轮次/任务成败/任务等权及跨轮回复重复。运行 `envs/qwen-msd/bin/python -B scripts/multimodal_transfer/analyze_history_acceptance.py prepare` 后执行返回目录的 `launch.sh`；保留全部4734对请求，零新增推理，探索性分组不视为因果验证。
- [summarize_pilot2.py](summarize_pilot2.py)：只读汇总已完成的 ScienceQA 100题与 BALROG 完整/去历史100题，保留全部任务结局。重算计时、吞吐率、接受长度、质量与 ViSkip 触发次数，核对原始汇总；提供10000次任务配对bootstrap区间与JSON/CSV。运行 `envs/qwen-msd/bin/python -B scripts/multimodal_transfer/summarize_pilot2.py prepare`，再执行返回目录下的 `launch.sh`；零新增模型调用，来源与源码哈希写入独立formal分析归档。

## 新增内容

- [analyze_cycle_progress_cache_compare.py](analyze_cycle_progress_cache_compare.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/analyze_cycle_progress_cache_compare.py prepare` 对共同72条完整64轮BALROG轨迹比较完整历史下的冷/暖KV接受率；核对4608回复及逐周期差异，继承ScienceQA/AI2D静态曲线，导出单图PNG/PDF/SVG。无缓存保留历史；不添加模型调用。

- [analyze_cycle_progress_current.py](analyze_cycle_progress_current.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/analyze_cycle_progress_current.py prepare` 使用已完成的BALROG失败100、ScienceQA100、AI2D100生成三基准单幅HiViS周期进度图；统一排除回复末周期，保留原始未过滤审计。BALROG按来源/游戏分层整任务bootstrap，静态集按同图题目聚类，5000次抽样；输出三种图格式、CSV、JSON与源码快照，零推理。

- [prepare_stage2_ai2d.py](prepare_stage2_ai2d.py)：冻结AI2D固定版本test100、发布者SHA和独立评分，开发验证引用现有ScienceQA validation8。`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/prepare_stage2_ai2d.py prepare`启动零推理数据检查。
- [run_ai2d_experiment.py](run_ai2d_experiment.py)：`prepare --data-run <已通过AI2D数据运行>`先执行共享静态入口的独立验证8题×AR/HiViS，再自动启动正式100题×2方法；GPU0–5三组双卡，保持另一组BALROG。父运行指向子运行日志和实时状态，正式无限时。
- `run_stage2_static.py`现支持 `--benchmark ai2d --methods ar hivis`，正式AI2D必须提供同源码 `--runner-check`；保持ScienceQA默认入口兼容。静态任务可在OOM/worker退出后续跑未完成题，最多全局3次、同请求1次，原失败记录保留。

第二组的新准备、检查、运行或分析脚本放在本目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

- [prepare_multimodal_stage2.py](prepare_multimodal_stage2.py)：第二组Qwen/ViSpec/HiViS资源恢复，固定版本、哈希验证、独立环境；`python3 -B scripts/multimodal_transfer/prepare_multimodal_stage2.py prepare`创建并启动归档运行。仅做资源准备，不启动正式模型评测。

- [stage2_runs.py](stage2_runs.py)：第二组`multimodal-agent-transfer`主题的独立run、日志、状态与tmux归档工具。协议和容量边界见[实验方案](../../docs/research/multimodal-agent-transfer.md)。

- [check_multimodal_stage2.py](check_multimodal_stage2.py)：`python3 -B scripts/multimodal_transfer/check_multimodal_stage2.py prepare`归档并运行第二组协议CPU检查，零模型调用，独立保存源码摘要、日志和退出状态。

- [prepare_msd_viskip.py](prepare_msd_viskip.py)：下载固定MMSpec MSD草稿并核对SHA-256；`prepare --resume-from <已失败资源运行>`保留aria2分段续传、另建归档与日志，不改变模型或精度。

- [check_msd_backend.py](check_msd_backend.py)：第二组完整7B的16请求GPU一致性与显式输出解析smoke；等待已冻结的资源/CPU验收，检查全部权重与源码补丁，在四张指定GPU并行原生AR、自定义AR、MSD与MSD＋ViSkip。正式性能不使用该并行smoke耗时。

`check_msd_backend.py prepare --reuse-resource-run <已完成资源校验的GPU运行>`可复用固定SHA验收；要求每个权重文件的ctime/mtime早于验收回执，并在新启动时核对inode、大小和时间戳。任何变更明确拒绝复用，不在每次诊断时重复全量读取权重。

- [check_stage2_agent.py](check_stage2_agent.py)：`envs/balrog-games/bin/python -B scripts/multimodal_transfer/check_stage2_agent.py prepare --previous <已完成双卡矩阵目录> --launch`，并行三方法上下文阶梯与五游戏开发轨迹，再严格回放完整/去历史输入；共同短输出一致后实际生成8192 token检查容量。它是有限smoke，不会把开发题改作正式题。

`check_msd_backend.py prepare --paired`在四组双卡检查原生AR、自定义AR、MSD与MSD＋ViSkip；当前分界第8层。模型资源验收复用规则不变。

- [prepare_stage2_scienceqa.py](prepare_stage2_scienceqa.py)：冻结官方test100和validation8，只准备数据；`prepare --reuse-raw <已有raw目录>`复用经SHA核验的下载。相同文本的不同图像用官方ZIP中ID路径进行字节核对，原样本不替换。

- [check_stage2_format.py](check_stage2_format.py)：在开发观测上检查明确最终行示例，等待原卡组空闲后执行三方法9响应；当前已通过，之后仍需多轮检查。

- [check_stage2_static.py](check_stage2_static.py)：八题ScienceQA validation的三方法显式说明、最终值和逐token一致性检查；不调用test数据，不作为正式性能统计。

- [run_stage2_static.py](run_stage2_static.py)：同一运行器先做validation3 smoke，再运行ScienceQA test100；三组双卡固定分题并轮换三方法顺序，排除validation预热、保留全部test质量/格式失败与原始计时。formal请求及墙钟时限均为None。

- [screen_stage2_balrog.py](screen_stage2_balrog.py)：新Qwen目标的单方法成功筛选（当前HiViS）；固定最多300个候选，按候选前缀选前100个成功任务。四游戏进程隔离，前三卡组等待静态正式run完成后加入；文件锁分配与原始失败记录防止按完成速度筛题。

- [HiViS权重续传](prepare_hivis.py)、[完整模型一致性](check_hivis_backend.py)、[65535容量与Agent检查](check_hivis_agent.py)：实验二HiViS替换及正式前验收。

- [run_hivis_experiment.py](run_hivis_experiment.py)：持久接续65535容量/Agent验收、独立validation检查、ScienceQA test100和全新BALROG成功100筛选。通过真实退出状态解锁下一步，正式运行无墙钟时限。

- [prepare_stage2_gemma_priority.py](prepare_stage2_gemma_priority.py)：核对实验一Gemma成功100任务及当前初态，冻结优先100＋去重补充200的候选清单。

- [check_hivis_vision_recovery.py](check_hivis_vision_recovery.py)：逐图FP32编码的7项实际小模型检查、原生短请求对照、真实44图故障请求及64图容量检查，三方法共21响应；仅为smoke，不作成功筛选或性能结论。

- [resume_stage2_balrog.py](resume_stage2_balrog.py)：`audit-prepare --previous-run <失败run>`先归档CPU恢复检查；通过后`resume --previous-run <失败run> --vision-check <视觉smoke> --prefix-check <恢复smoke>`新建正式续跑，保留已完成候选和原始成本。检查失败时拒绝续跑，不循环盲目重试。

- [stage2_recovery.py](stage2_recovery.py)：从冻结Qwen响应重建游戏历史，核对每轮输入图片哈希、文本和环境事件；恢复后才调用新模型，原始推理计时与新计时分别保留。

- [analyze_hivis_screening.py](analyze_hivis_screening.py)：`prepare --current-run <HiViS正式筛选续跑目录>`冻结已终止任务及worker文件字节前缀，逐响应重算投机计数并核对环境事件；以修复后同一实现为主口径比较成功/失败任务、首轮及游戏/输入/输出分层，按任务bootstrap。零新增模型调用，归档为debug；没有AR配对时不报告加速比。

- [prepare_stage2_history.py](prepare_stage2_history.py)：`prepare --source-run <已结束筛选run>`冻结原Gemma成功100题对应的全部Qwen轨迹，保留Qwen成功与失败；`prepare --development`准备独立五游戏首末轮开发输入。核对原始请求、输出、事件、图片SHA和历史前缀，生成两条件数据，零新增推理。

- [stage2_history.py](stage2_history.py)：完整/去历史请求、严格输出/输入一致性及累计耗时/接受率统计；源答案只供核对，不进入模型提示。

- [run_stage2_history.py](run_stage2_history.py)：`prepare --run-type smoke --data-run <开发数据检查> --cpu-check <CPU检查>`执行四组双卡60响应验收；通过后`prepare --run-type formal --data-run <100题数据检查> --cpu-check <CPU检查> --runner-check <GPU验收>`启动固定100题两条件三方法正式回放。每任务固定物理卡组、方法顺序轮换，复用持久worker；正式无请求或总时限，OOM/进程退出最多全局3次重启，同请求最多重试1次。结果提供全体及源成功/失败子组、源轨迹复现和ScienceQA对照。

- [check_round_cache.py](check_round_cache.py)：由历史回放的smoke入口调用，对连续开发轮次和44图合成长输入做暖缓存/重置逐token对照。`run_stage2_history.py prepare ... --cross-turn-cache` 仅测完整历史，并记录缓存复用量；formal必须引用同源码GPU smoke，恢复时先重建上一轮缓存。完整协议见[缓存专题](../../docs/research/cross-turn-cache.md)。

- [compare_round_cache.py](compare_round_cache.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/compare_round_cache.py prepare` 将固定完整历史的冷/暖缓存结果逐响应配对，单列去历史/ScienceQA参考，保留全部任务；零新增推理，独立formal分析保存JSON/CSV与代码快照。计数差异按字段记录。

- [analyze_cached_trends.py](analyze_cached_trends.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/analyze_cached_trends.py prepare` 分析跨轮缓存下的轮次/上下文趋势；保留全量100任务与固定72长轨迹两种口径，整任务bootstrap、同输出配对、同worker任务重置检查，并导出PNG/PDF/SVG与CSV。全部分析只读，零新增推理。

- [extend_cached_failures.py](extend_cached_failures.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/extend_cached_failures.py prepare` 保留已有72条64轮失败轨迹，从旧候选池按原排序补28条失败轨迹；独立CPU、数据和两方法GPU检查通过后，四组双卡仅测AR/HiViS，自动归并100题及原72/新28两个来源分层。正式无墙钟时限。复用回放入口的 `--methods ar hivis`，数据入口支持已冻结的 `--selection-file`；详细口径见[缓存专题](../../docs/research/cross-turn-cache.md)。

- [analyze_cycle_progress.py](analyze_cycle_progress.py)：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/analyze_cycle_progress.py prepare` 只读已完成的BALROG/ScienceQA正式HiViS原始周期，以整条任务累计投机步数归一化，输出十等分接受率、接受长度、整任务bootstrap和两种数据均删除每次回复末周期的敏感性分析。保留全量100题及固定72失败题，导出CSV/JSON和PNG/PDF/SVG，不新增推理。

  `prepare-replot --source-run <已有分析目录>` 仅读取已冻结统计，单独导出原b图；原双图保持不变，新图另行归档，保持三组曲线、置信区间与坐标范围。

- [prepare_miniwob.py](prepare_miniwob.py)、[check_miniwob_pages.py](check_miniwob_pages.py)、[run_miniwob_pilot.py](run_miniwob_pilot.py)：依次准备独立CPU网页环境、实际验证页面/资源/交互、运行8条AR/HiViS缓存Agent开发轨迹并绘制周期图；[协议](../../docs/research/miniwob-agent-pilot.md)。

- [check_miniwob_protocol.py](check_miniwob_protocol.py)：在4类独立开发截图上并行检查AR/HiViS显式Observation/Progress/Decision及严格动作解析，核对8条回复、4项逐token一致性；通过后才启动新提示词的8任务试跑。


- [diagnose_miniwob_clicks.py](diagnose_miniwob_clicks.py)：对已停止试跑逐回复审计图像哈希、完整历史与动作解析，在独立真实浏览器重放错误点击，捕获可信事件坐标并以DOM定位作诊断正对照；DOM不送入模型，结果归debug。

- [check_miniwob_native.py](check_miniwob_native.py)：固定四类截图的首轮/第六轮，用未修改的Transformers目标forward及每请求新KV核对8次原始输出；另用4次首轮请求检查只改变图像处理分辨率的影响。不是性能评测或新正式任务。

- VisGym Maze 2D：[prepare_maze.py](prepare_maze.py)安装和验证CPU环境，[check_maze_protocol.py](check_maze_protocol.py)验收显式说明与配对输出，[run_maze_pilot.py](run_maze_pilot.py)运行8条缓存轨迹及周期统计。详见[专题](../../docs/research/maze-agent-pilot.md)。

- Sokoban：[prepare_sokoban.py](prepare_sokoban.py)固定地图及CPU验收，[run_sokoban.py](run_sokoban.py)运行smoke/formal配对，[start_sokoban_pipeline.py](start_sokoban_pipeline.py)验收通过后自动启动formal100；见[专题](../../docs/research/sokoban-agent-experiment.md)。

- [qualify_sokoban_smoke.py](qualify_sokoban_smoke.py)：对已有推箱子smoke做只读通路审计，保留任务失败与错误格式拒绝，不将模型求解失败等同于动作链路错误；资格变更及源码一致性检查写入独立运行。

- [diagnose_sokoban_mismatch.py](diagnose_sokoban_mismatch.py)：针对冻结的第54轮AR/HiViS失配，比较冷缓存重复与恢复上一轮缓存；8请求独立debug，无正式结果覆盖。

- [resume_sokoban.py](resume_sokoban.py)：按已保存的request/method键只补缺失回复；先验证KV前缀恢复，输出差异按用户授权保留，输入/配置差异仍中断；合并原始formal和新formal形成全量统计/图。

- [analyze_sokoban_interim.py](analyze_sokoban_interim.py)：冻结进行中正式测量的字节前缀与已保存回复，仅以完整HiViS轨迹分析累计投机进度；按任务bootstrap、等任务权重和非token截断子组复核，归档为debug中期分析，不改变运行中的实验。

- [plot_cycle_progress_four_benchmarks.py](plot_cycle_progress_four_benchmarks.py)：将已完成Sokoban100加入原BALROG/ScienceQA/AI2D累计周期单图；复用已验收统计和置信区间，核对逐任务计数与原曲线不变，导出PNG/PDF/SVG、CSV/JSON，无新增推理。

- [plot_cycle_progress_delta.py](plot_cycle_progress_delta.py)：四基准接受率减去各自首个进度桶，按百分点展示变化；`prepare --bins 20`从原始周期细分为每桶5%，默认10桶。复现原10桶统计、核对细桶合并还原后，在同次聚类bootstrap抽样内相减并重算95%区间；记录每桶实际覆盖，不插值或填造缺失接受率。保持样本与末周期排除规则，导出PNG/PDF/SVG、CSV/JSON，无新增推理。

- [plot_cycle_progress_dual_axis.py](plot_cycle_progress_dual_axis.py)：在已验收20桶相对接受率图上增加平均接受草稿长度变化右轴；两个指标均按首5%归零。默认以实/虚线区分指标；`prepare --length-style bars`复用已验收双轴统计，将接受长度改为桶内四根并列柱；加`--hide-rate-ci`仅隐藏接受率置信带，保留柱体误差棒；再加`--compact`删除图内说明、合并单行图例并紧裁剪四周留白。校验零点像素对齐、柱体位于原分桶内、实际置信带数量及精简版统计不变，完整CSV保留全部区间；每次生成独立正式分析归档。
