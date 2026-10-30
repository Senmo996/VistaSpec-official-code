# multimodal_transfer —— 第二组：多模态专用 SD 的 Agent 迁移

## 用途

实验二 Qwen2.5-VL-7B + AR / HiViS / HiViS＋ViSkip（历史上也包含 MSD）：资源准备、后端一致性与容量检查、ScienceQA 静态对照、BALROG 筛选与完整/去历史回放。权威方案见[多模态SD迁移方案](../../docs/research/multimodal-agent-transfer.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/multimodal_transfer/<脚本>.py`；脚本之间按包路径导入（`from scripts.multimodal_transfer import ...`）。

## 关键入口

- [stage2_runs.py](stage2_runs.py)：本主题运行归档与 tmux 启动工具（其他脚本共同导入）。
- [run_stage2_history.py](run_stage2_history.py)：固定100题完整/去历史三方法正式回放；[run_stage2_static.py](run_stage2_static.py)：ScienceQA test100。
- [stage2_history.py](stage2_history.py)：两种历史条件的请求构造、一致性核对与统计。

## 新增内容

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
