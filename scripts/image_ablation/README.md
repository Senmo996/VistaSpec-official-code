# image_ablation —— BALROG 去图对照

## 用途

在同一批冻结的 BALROG 请求上，分别送入带图和去图（文本不变）两种输入，用 Gemma 4 12B 的 AR / EAGLE-3 / DFlash 测量投机解码收益，检验图片输入本身对 SD 的影响。协议、指标和事先固定的判定规则见[实验方案](../../docs/research/balrog-image-ablation.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 冻结输入，`run_` 执行回放，其余为库模块。从项目根目录运行；脚本之间按包路径导入（`from scripts.image_ablation import ...`）。

## 关键入口

- [prepare_image_ablation.py](prepare_image_ablation.py)：CPU 冻结输入，零模型调用。`python3 -B scripts/image_ablation/prepare_image_ablation.py prepare [--development]` 创建并启动归档运行；`execute` 由 launcher 用 `envs/balrog-games/bin/python` 调用（从游戏读取合法动作）。固定集取实验一 BALROG 100 题全部 1051 轮 AR 源请求，逐条核对原始记录与图片哈希；`--development` 取 4 个不在队列内的开发任务的前 2 轮。
- [run_image_ablation.py](run_image_ablation.py)：实验一的双卡组并行回放（默认四组，可跳过）。`prepare --run-type smoke --data-run <开发数据运行>`；正式运行用 `prepare --run-type formal --data-run <固定100题数据运行> --runner-check <已通过的smoke>`；`--exclude-gpus 4` 跳过含该卡的整组双卡，正式运行与所引用的 smoke 必须卡组相同。worker 配置、卡组和预热请求复制自实验一成功子集运行；同一条件内三方法逐 token 对照，带图条件另核对源轨迹复现。
- [smoke_then_formal.py](smoke_then_formal.py)：串联启动。等 8 张预留卡都空闲（每张≤500 MiB，每 60 秒检查一次，写等待日志），运行开发集 smoke；smoke 通过才再次等卡并启动正式运行。由 `scripts/launch_job.sh` 在具名 tmux 会话中执行，用法见文件头；第二个参数可列出要跳过的 GPU（序号或 UUID），其所在的整组双卡不用，smoke 与 formal 一致。正式运行只接受代码哈希与当前完全一致、且已通过的 smoke。
- [image_ablation.py](image_ablation.py)：去图请求构造（保留全部文本、校验两条件文本逐字一致）、逐响应测量、方法对照、汇总矩阵和按任务配对的分层 bootstrap。
- [ablation_runs.py](ablation_runs.py)：本主题的运行目录、launcher 与索引登记。
- [plot_image_ablation.py](plot_image_ablation.py)：从已完成、已核验的正式结果生成 1×2 论文图，零模型调用。左图合并解码加速比和平均接受草稿长度的去图/带图比值及95%任务 bootstrap 区间，右图叠加两种方法全部100个任务的配对散点。运行 `envs/qwen-msd/bin/python -B scripts/image_ablation/plot_image_ablation.py prepare` 创建独立分析归档，再执行返回目录下的 `launch.sh`；导出 PDF/PNG、绘图数据和图注。
- [plot_image_ablation_rich.py](plot_image_ablation_rich.py)：双坐标轴的 1×2 版本。`render()` 的 `layout` 参数默认 `'wide'` 为原横排版；`'stacked'` 为论文用的单栏上下版，由 [plot_paper_figures.py](../paper/plot_paper_figures.py) 调用。左侧每种方法均有带图/去图两根柱，以相同输入条件下的AR吞吐率为100归一化，柱高等于100倍纯解码加速比，误差线为95%按任务配对bootstrap区间；AR两根柱均固定100。两条折线保留实际吞吐率（右轴，token/s），两轴均从0开始。图a下方不再添加小图。右图改为两种SD方法的逐任务平均接受草稿长度散点及边缘直方图：每任务接受草稿token总数除以验证总次数，不含root；横轴带图、纵轴去图，AR没有草稿不参与。任务占比、中位数、分箱和坐标范围均从接受长度重新计算，保留全部200点。最新样式将(a)/(b)标题放在各子图下方，图内保留坐标轴、合并图例、数值标签及相等参考线，图b上方与右方边缘直方图均保留 Task counts 标注和计数刻度；叙述性小字、统计框和20%辅助线移至配套图注与数据。模型加速比不纳入。`envs/qwen-msd/bin/python -B scripts/image_ablation/plot_image_ablation_rich.py prepare --run-type formal` 创建独立归档，再执行返回目录中的 `launch.sh`；`--run-type debug` 用于排版预览。附六根柱的数据、四个接受长度估计及区间、原始指标、完整图注和源码快照。
- [rebalance_remaining.py](rebalance_remaining.py)：在原运行已有全部 AR/DFlash 结果时，仅将未完成的 EAGLE-3 单元分配到四组双卡。`prepare --run-type smoke --source <原正式运行>` 对三组空闲卡做开发请求64-token精确前缀检查；原控制器在响应完成处停止并保存真实状态后，使用 `prepare --run-type formal --source <原运行> --check <通过的smoke>` 创建独立续跑。原结果只读继承；按轮次分配，两条件同卡组，半完成轮次固定在原卡组。新增计时记录物理GPU UUID，汇总单列全部完整轮次与同物理卡组敏感性结果，不将跨卡计时伪装成原固定卡组协议。

两种条件、三种方法统一使用 `REPETITION_STOP`（[image_ablation.py](image_ablation.py)，阈值依据见实验方案），由运行器在读取冻结请求时注入并写入 run.json；没有该字段的旧运行保持原行为。

故障隔离：单条请求失败记入 `results/group?-failures.jsonl` 后跳过，方法不一致只记录，单组卡故障不影响其他组；汇总只用 6 个单元齐全且三方一致的轮次，规则见[实验方案](../../docs/research/balrog-image-ablation.md)“故障隔离”一节。

测试：`python3 -B -m unittest tests.test_image_ablation -v`（21 项，CPU，含用假 worker 注入故障的运行器测试）；停止规则本身见 `tests/test_repetition_stop.py`。

## 新增内容

本实验的补充分析或闭环去图 Agent 运行放在本目录，并在此登记；同步更新 [scripts/README.md](../README.md) 的目录表。
