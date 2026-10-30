# success_subset —— 成功任务筛选与条件性能比较

## 用途

实验一扩充：DFlash 单方法筛选成功任务、选中任务的 AR/EAGLE-3 复核、续跑恢复，以及成功/全部轨迹的性能分析与加速差距诊断。协议与结果见[成功子集专题](../../docs/research/success-conditioned-agent.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/success_subset/<脚本>.py`；脚本之间按包路径导入（`from scripts.success_subset import ...`）。

## 关键入口

- [screen_success_tasks.py](screen_success_tasks.py)：筛选与复核主入口；[resume_success_screen.py](resume_success_screen.py)：故障后的续跑。
- [analyze_pilot1.py](analyze_pilot1.py)：2026-10-30 加速差距诊断（bootstrap 区间、prefill/decode 分解、诊断图）。

## 新增内容

针对成功子集的新筛选、恢复或分析脚本放在本目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

- [summarize_agent_results.py](summarize_agent_results.py)：只读归档BALROG/ALFWorld结果快照、任务终止统计和共同完成且可见输出一致任务的模型计时。`python3 -B scripts/success_subset/summarize_agent_results.py prepare`创建独立debug分析，不调用模型；未完成运行的分析必须注明阶段性与配对范围。

- [analyze_success_performance.py](analyze_success_performance.py)：`python3 -B scripts/success_subset/analyze_success_performance.py prepare`只读比较成功轨迹与全部已完成轨迹，归档共同任务、可见输出匹配、逐响应分层配置匹配三种口径及固定分层敏感性检查。计时和token数回查原始响应，接受率按token计数汇总；不新增模型调用，结果为独立debug分析。

- [screen_success_tasks.py](screen_success_tasks.py)：DFlash单方法筛选固定候选池，复用成功轨迹，只对入选新题补跑AR/EAGLE-3；四组双卡持久worker动态分配，冻结选择不受完成顺序影响，达到目标或候选耗尽后停止。包含有限CPU调度smoke；实际预算、命令、来源与验收见[成功子集专题](../../docs/research/success-conditioned-agent.md)。

- [profile_running_gpus.py](profile_running_gpus.py)：120秒GPU遥测及单个所属worker的可恢复CPU亲和性试验，结束恢复原设置，零新增模型调用。用户于2026-10-25取消继续优化，当前没有运行中的调优任务；既有诊断仅用于后续计时分段追溯。

- [resume_success_screen.py](resume_success_screen.py)：核对失败的成功任务筛选运行，先做零GPU故障隔离检查及真实环境前缀回放，再创建独立正式续跑；完成记录引用原档、候选池和全局重试预算不重置。[screening_recovery.py](screening_recovery.py)负责ALFWorld动作、观察与下一轮请求的严格恢复。命令及资源失败的统计口径见[成功子集专题](../../docs/research/success-conditioned-agent.md#2026-10-26-容量故障与续跑)。

- [analyze_pilot1.py](analyze_pilot1.py)：读取冻结成功子集及原始worker记录，核验三方法输入/输出、统一双卡放置，计算任务分层bootstrap与prefill/decode耗时分解，导出诊断图。用 `envs/qwen-msd/bin/python -B scripts/success_subset/analyze_pilot1.py prepare` 创建独立debug运行，再执行该目录的 `launch.sh`；零GPU、零新增推理。口径与最新结果见[成功子集专题](../../docs/research/success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)。
