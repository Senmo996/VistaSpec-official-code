# scripts/method —— 方法设计实验（idea 第 3 步）

面向长程多模态 Agent 的投机解码方法设计：候选组件的离线筛选、GPU 回放筛选、特征分析，以及后续的正式验证与消融。设计思路、筛选判定与结果见 [docs/research/agent-sd-method.md](../../docs/research/agent-sd-method.md)。产物统一写入 `outputs/experiments/<run_type>/agent-sd-method/<RUN_TAG>/`，日志写入 `outputs/logs/profile/<run_type>/`。

当前没有子目录，按用途一个脚本一个文件：

- [runs.py](runs.py)：运行目录、launcher 与产物索引的公共函数，主题名 `agent-sd-method`。
- [screen_copy_sources.py](screen_copy_sources.py)：CPU 离线模拟，在 Qwen + HiViS 的失败轨迹上估计“从历史回复复制”的分支能给草稿带来多少接受长度，并比较时间、文本、图像三种检索键；按回复是否逐字重复历史分层。
- [screen_generation_memory.py](screen_generation_memory.py)：CPU 离线模拟，在 Gemma 4 12B 成功轨迹上估计“生成记忆”复制分支对 EAGLE-3 / DFlash 的增益，并比较检索键。
- [run_context_policy.py](run_context_policy.py)：GPU 回放，比较 HiViS 草稿的各种上下文策略，包括按位置开窗和按轮次结构剪裁，并逐 token 检查无损。草稿侧实现见 [sdbench/backends/hivis.py](../../sdbench/backends/hivis.py) 的 `turn_draft_attention`，单元测试为 [tests/test_turn_policy.py](../../tests/test_turn_policy.py)。
- [calibrate_feature_offset.py](calibrate_feature_offset.py)：GPU 强制喂入，在与评测任务不重叠的留出任务上为 BALROG、Sokoban 分别估计视觉历史特征偏移的方向和随历史图像数量的缩放，并保存逐 token 特征对。
- [train_rectifier.py](train_rectifier.py)：用校准得到的特征对训练低秩视觉历史校正器（组件 C2），按任务划分验证集，并与常数偏移比较。
- [run_method_screen.py](run_method_screen.py)：通用 GPU 筛选运行器，变体由 run.json 定义，可组合上下文策略与特征偏移（后端 `qwen-agent-draft`，见 [sdbench/backends/agent_draft.py](../../sdbench/backends/agent_draft.py)）；启动时检查评测任务与校准任务不重叠。
- [sampling_worker.py](sampling_worker.py)、[rollout_sokoban_sampled.py](rollout_sokoban_sampled.py)：用采样生成 Sokoban 历史的工具。**已停用**：2026-11-07 用户明确不需要处理回复重复问题，唯一一次 smoke 已按要求中止并保留记录。
- [analyze_feature_drift.py](analyze_feature_drift.py)：GPU 强制喂入，测量历史图像对目标特征造成的偏移，以及去掉偏移后草稿 top-1 命中率的变化。

运行方式：每个脚本先 `prepare --run-type <smoke|debug|formal>` 创建并在 tmux 中启动运行，launcher 再调用 `execute --run-dir`。GPU 脚本使用 `envs/qwen-msd/bin/python`，Gemma 筛选使用 `envs/gemma/bin/python`。新增方法实验脚本放在本目录，并在此登记。
