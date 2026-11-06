# VisGym Maze 2D 图像 Agent 小规模接入

用户于2026-11-03选择迷宫图，替代MiniWoB++并排除象棋。当前授权为少量试跑，不自动扩大为100题正式实验。目标是核对另一图像Agent环境的闭环行为，以及HiViS接受率随累计投机周期的初步趋势；不预设下降结论。

## 固定协议

- 使用[VisGym官方源码](https://github.com/visgym/VisGym)提交 `927271d107ad0196ad6aa597095ca57d01c6ddbb`；`maze_2d/easy`为9×9网格、225×225原始RGB图像。源码不修改，独立CPU环境通过`.pth`引用该checkout；不安装3D、浏览器或GPU训练依赖。
- 使用[官方推理数据](https://huggingface.co/datasets/VisGym/inference-dataset)版本 `3a95b428e1870c283125bfb05002aa4e5afcf11c`。固定easy清单前8条为pilot、随后2条为开发协议检查，保留原始initial_state和SHA256，不按求解成功、轨迹长度或接受率筛选。完整easy清单有70条。
- 模型仅接收公开规则、原始截图、官方`env_feedback`、完整历史与自己的历史回复。隐藏网格、位置、奖励和最短路径只进入审计产物，不进入请求。蓝色圆为Agent、红色方块为目标、灰色为墙。
- 每轮显式输出`Explanation:`及Observation／Progress／Decision，最后为`<|FINAL|>right/up/left/down/stop中的一个<|END|>`。方向词严格映射到上游move 0/1/2/3；`stop`映射到上游停止动作。到达目标不会自动结束；必须显式stop且官方reward为1才算成功。
- 沿用官方easy的20步评测预算，本接入按20次模型回复计数（含stop和无效回复）。保留8192单次输出、65535总上下文；没有总墙钟截止或正式请求时限，不人为补步。连续3次格式失败时停止并排查。所有失败和上限事件保留。
- Qwen2.5-VL-7B＋AR/HiViS，FP32、greedy、目标/草稿权重与图像处理参数沿用实验二；完整历史和跨轮目标/草稿KV、视觉缓存开启。4组双卡并行，每组两题，交替AR/HiViS先驱动环境，另一方法在同一组卡上回放完全相同的冻结请求。逐token与停止原因必须相同。
- worker首任务前两轮额外在独立namespace复核冷/热缓存逐token一致性；这部分及warmup不计性能。最多3次全局worker恢复，每个失败请求最多重试1次，恢复时核对上一回复完全一致。

## 入口与验收

1. [prepare_maze.py](../../scripts/multimodal_transfer/prepare_maze.py) `prepare`：固定源码/依赖/数据；对10个初态检查重复渲染、四方向实际位移与撞墙反馈、提前stop失败、独立BFS最短路径加一次stop成功。求解器仅CPU验收，不提供模型提示。
2. [check_maze_protocol.py](../../scripts/multimodal_transfer/check_maze_protocol.py) `prepare --environment-check <run>`：2张独立开发图、AR/HiViS各2回复；512token有限检查，验证EOS、显式说明、动作格式及逐token一致。
3. [run_maze_pilot.py](../../scripts/multimodal_transfer/run_maze_pilot.py) `prepare --environment-check <run> --protocol-check <run>`：独立8轨迹smoke。GPUworker仍使用`envs/qwen-msd/bin/python`；CPU控制器使用`envs/visgym-maze/bin/python`。
4. [maze_agent.py](../../sdbench/maze_agent.py)负责公开输入、严格动作和轨迹归档；[test_maze_agent.py](../../tests/test_maze_agent.py)检查解析边界、无隐藏信息的输入、到达后显式stop及完整历史。

产物入口见[outputs索引](../../outputs/README.md)，每次启动的run、真实退出状态、完整请求、截图、状态转移、原始逐周期输出和summary分别保留。原始数据在`outputs/data/visgym/<revision>/`，不覆盖上游；逐运行结果在`outputs/experiments/smoke/multimodal-agent-transfer/<RUN_TAG>/`。

## 分析边界

沿用已有周期图口径：去掉每次回复末周期，整条任务跨回复拼接投机周期并分成10个进度区间，统计实际提交草稿token／被选择路径提议token。另存未去末周期统计、每区间覆盖数和逐任务计数；样本过短时不报告不可靠的bootstrap区间。

该环境仍属于网格导航，与BALROG部分任务同类；8题smoke不构成跨领域或长上下文的普遍结论。任务表现不佳、反复撞墙、提前stop与短成功轨迹须分别解释，不能把循环行为直接视为正常Agent性能退化。后续正式实验需另行确定范围，不能把本smoke重新标为formal。

## 2026-11-03接入记录

16:23:18，[CPU环境验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-162100-visgym-maze-environment-08e176/summary.json)退出0：10/10初态渲染可复现，40/40方向位移和撞墙检查通过，10次提前stop失败及10条最短路径stop成功均符合上游规则；8条pilot最短解含stop为13–17步，均不超过20。3项CPU协议/历史回归检查通过。16:23:52启动[独立GPU协议验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-162352-maze-visible-rationale-paired-check-1c0a72/README.md)，目前尚未据此宣称模型能成功求解。

首轮[GPU协议检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-162352-maze-visible-rationale-paired-check-1c0a72/summary.json)配对输出一致，但4条回复均缺少Observation标题，且第一轮虚构上一轮动作，因此未通过显式说明协议。v2只加强图片后的规则/格式提醒，并标明第一轮尚无动作；不修改环境或提供正确方向。16:25:12启动[第二轮协议检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-162512-maze-visible-rationale-paired-check-be46e6/README.md)。CPU渲染/转移代码未变，复用已有环境验收。

用户随后改为推箱子100题正式实验，迷宫8题未启动。第二轮[协议检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-162512-maze-visible-rationale-paired-check-be46e6/summary.json)输出仍配对一致但未通过Observation标题检查；保留全部失败记录与代码，不继续调试或启动迷宫GPU任务。
