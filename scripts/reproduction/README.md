# reproduction —— BALROG 复现主线

## 用途

实验一 Gemma 4 12B（AR / EAGLE-3 / DFlash）在五类 BALROG 游戏上的公开复现入口，以及本机 8×A40 双卡复现、恢复与诊断。新服务器流程见[跨服务器复现指南](../../docs/research/cross-server-reproduction.md)，本机流程见[8×A40双卡复现](../../docs/research/a40-paired-reproduction.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/reproduction/<脚本>.py`；脚本之间按包路径导入（`from scripts.reproduction import ...`）。

## 关键入口

- [bootstrap_reproduction.py](bootstrap_reproduction.py)：新服务器安装计划与资源恢复（`python3 scripts/reproduction/bootstrap_reproduction.py plan`）。
- [reproduce_balrog.py](reproduce_balrog.py)：CPU 初态检查、正式运行准备与源码哈希核对；[check_reproduction_decode.py](check_reproduction_decode.py)：有限 GPU 一致性检查。
- [reproduce_balrog_parallel.py](reproduce_balrog_parallel.py)：本机双卡卡组并行运行器；[run_balrog_formal.py](run_balrog_formal.py)：五任务正式矩阵控制器。

## 新增内容

同属 BALROG 复现的安装、检查、恢复和输出分析脚本放在本目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

新服务器使用 [bootstrap_reproduction.py](bootstrap_reproduction.py)、[reproduce_balrog.py](reproduce_balrog.py) 和 [check_reproduction_decode.py](check_reproduction_decode.py)。完整命令见 [复现指南](../../docs/research/cross-server-reproduction.md)。本目录其余脚本服务于原服务器和本机 A40 部署，部分包含原机路径或默认 GPU，不用于新服务器安装。

- [check_balrog_game_installation.py](check_balrog_game_installation.py)：CPU部署检查，每种任务一次reset及最多2个手动动作，保存图片与状态，不调用模型。

- [run_balrog_formal.py](run_balrog_formal.py)：冻结五任务各20题及AR/EAGLE-3/DFlash矩阵，或执行既有formal运行。正式协议与命令见[BALROG专题](../../docs/research/balrog-easy-games.md)。

### 本机A40复现入口

[双卡并行运行器](reproduce_balrog_parallel.py)负责独立GPU卡组的smoke/formal运行；[CPU代码检查](check_reproduction_cpu_units.py)归档回归结果。[主机准备](prepare_reproduction_host.py)、[并行模型下载](download_reproduction_models.py)、[中断源码恢复](repair_reproduction_sources.py)用于本次部署。参数与验收顺序统一见[本机说明](../../docs/research/a40-paired-reproduction.md)。

- [cache_reproduction_torch.py](cache_reproduction_torch.py)：从国内镜像缓存固定CUDA wheels，按官方SHA256校验，供离线安装复用。

- [check_paired_placement.py](check_paired_placement.py)：GPU0/5上的有限随机模型检查，验证FP32逐层放置、真实Gemma解码器及KV回滚，不加载完整权重。

- [run_paired_reproduction.py](run_paired_reproduction.py)：等待指定安装/模型运行成功后串联CPU、双卡一致性与正式重跑；任何验收失败即停止，不自动重试。各阶段独立归档。

- [check_paired_capacity.py](check_paired_capacity.py)：从正式失败记录提取57图请求，并另建64图诊断输入；单组双卡、三方法共6响应、每次32输出token、30分钟上限，验证调整层分配后的容量与输出一致性。诊断不会改写正式输入或结果。

- [check_balrog_recovery.py](check_balrog_recovery.py)：仅用CPU回放已保存的游戏动作，逐步核对观察、奖励及待生成轮次；不重复调用模型，检查摘要绑定来源运行与当前代码。

- [run_balrog_auto_recovery.py](run_balrog_auto_recovery.py)：具名tmux监督正式续跑，显式CUDA OOM后最多自动恢复3次，沿用300条唯一轨迹。新正式运行默认无固定时限；取消旧运行继承的截止时间使用用户已授权的`--no-time-limit`，并在新记录中保留变更来源。同一输入在新worker中继续OOM、非OOM错误或验收不通过时保留诊断并停止。启动参数见[本机说明](../../docs/research/a40-paired-reproduction.md)。

- [analyze_balrog_outputs.py](analyze_balrog_outputs.py)：CPU只读检查已结束BALROG轨迹的8192截断、重复片段、思考闭合与跨方法原始token一致性；`prepare --source-run <formal目录>`建立独立debug快照，不修改正式配置或重新生成。

- [check_balrog_native_generation.py](check_balrog_native_generation.py)：独立开发初态上的原生 Transformers `generate`/标准 DynamicCache 与当前 AR/回滚缓存对照；先检查4条32-token响应，再执行4条最多8192-token响应，总预算100分钟、无自动重试。保存原始token、文本、输入一致性和重复统计。

- [run_balrog_reserved_pair.py](run_balrog_reserved_pair.py)：为上述有限诊断暂留第0组GPU，沿用原正式运行器及最多3次OOM恢复策略；另外三组立即继续，诊断子进程结束后第0组自动归队。独立封存适配器与资源预约，不改动已经验证的解码源码。交接与运行入口见[本机说明](../../docs/research/a40-paired-reproduction.md)。

- [check_gemma_official_sampling.py](check_gemma_official_sampling.py)：使用固定版本官方 `generation_config.json` 的采样值（temperature1、top_p0.95、top_k64），在同样两个开发输入上运行原生generate。保留FP32、thinking和8192预算，固定随机种子1234，每64 token存文本快照；两条32-token smoke后执行两条debug长响应，长阶段60分钟、总65分钟。可由独立formal预约提供GPU，结束后归还；不会改动生产的贪心解码契约。实际环境和冻结产物按控制/推理进程角色分别核对，兼容Transformers未指定默认参数为None的表示。
