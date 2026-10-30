# BALROG 基础游戏环境部署

用户要求部署多个游戏环境，难度不要太高。环境部署已完成；5种主选任务各20局、每局最多64轮，开展AR/EAGLE-3/DFlash实验。2026-10-22 18:50停止旧实验后，18:54按新授权启动独立8192 token正式运行。下面部署记录保留原口径，最新协议见文末。

## 选型

- BabyAI：官方MixedTrainLocal的goto、pickup、open，num_dists=0。goto/pickup为单房间单目标；open是两房间的找钥匙开锁任务，列为稍进阶；暂不启用putnext和组合任务。
- Baba Is AI：官方单房间env/goto_win、env/make_win，无干扰物/额外规则，不启用two_room及break_stop组合。
- Crafter：保留已部署环境作稍复杂的备用；完整22成就任务不标作低难度。正式规划上限2000步，自然终止可提前结束，5/8步属于已结束的工程检查。
- TextWorld官方默认关卡为高难度且仅文本，本次不纳入图像游戏部署；NetHack、MiniHack也不在本轮范围。

“低难度”按单房间、单目标、无干扰及少量规则选择，不承诺目标模型成功率，也不依靠模型测试筛选样本。

## 环境与实施

建立独立envs/balrog-games，Python3.10，保留NumPy1.23.5、Gym0.23.1、Gymnasium0.29.1兼容组合。复用固定BALROG包装，另固定其指定Minigrid分支和Baba Is AI提交。已有Gemma、Crafter和SGLang环境保持原状态。

1. 固定获取两个上游源码，检查AGENTS.md，登记manifest及目录入口。
2. 安装独立CPU依赖并导出实际版本；配置无显示窗口的渲染。
3. 保存易任务清单和统一环境打开入口，使用seed42做每种任务reset与最多2步动作，归档图片、文本与结束标志，不运行模型。
4. 保存部署状态、实际命令、退出码、summary和文档入口。部署阶段正式局数/seed清单另行规划；现已按文末授权冻结。旧任务不自动恢复。

部署预算：最多3600秒、5GiB新增磁盘、2个CPU线程、零自动重试。最多6种任务各2步环境初始化检查（3种BabyAI、2种Baba Is AI、Crafter备用1种），不新增模型测试。

## 来源与任务口径

[BALROG官方配置](https://github.com/balrog-ai/BALROG/blob/b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5/balrog/config/config.yaml)；[BabyAI说明](https://github.com/balrog-ai/BALROG/blob/b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5/docs/envs/babyai.md)；[Baba Is AI](https://github.com/nacloos/baba-is-ai)。原始源码和许可证保留；依赖安装与检查不代表正式性能结果。

本次[部署运行](../../outputs/experiments/smoke/environment-setup/20261022-154011-balrog-easy-games-setup/README.md)。

## 已部署入口

配置：[balrog-easy-games.json](../../configs/balrog-easy-games.json)；解释器：[envs/balrog-games](../../envs/balrog-games/README.md)；环境打开函数：[balrog_games.py](../../sdbench/balrog_games.py)。

| key | 任务 | 难度选择 | 当前每局步数上限 |
| --- | --- | --- | --- |
| babyai-goto | 到达目标物体，单房间、无干扰物 | 入门 | 64 |
| babyai-pickup | 拾取指定物体，单房间、无干扰物 | 入门 | 64 |
| babyai-open | 找钥匙并开门，两房间、无干扰物 | 稍进阶 | 128 |
| baba-goto | 接触已有WIN目标，单房间、无干扰 | 入门 | 100 |
| baba-make-win | 移动规则块组成WIN规则，单房间、无干扰 | 稍进阶 | 100 |
| crafter | 采集、制作、生存 | 已有备用，非低难度主选 | 2000 |

BabyAI上限来自环境reset后的任务配置；Baba上限来自其底层环境。Crafter的2000是BALROG评估循环预算，调用者应使用返回metadata中的max_steps控制循环；不是把所有游戏统一为2000步。达到目标、死亡或环境终止时提前结束。任务种类不等于样本数，正式样本按固定seed创建新环境；部署时尚未抽样；文末新实验已冻结100个样本、300个运行项。

在项目根目录使用已有解释器导入：

```python
from sdbench.balrog_games import open_game

env, observation, metadata = open_game("babyai-goto", seed=42)
try:
    image = observation["image"]           # PIL RGB image
    text = observation["text"]
    instructions = metadata["instructions"]
    legal_actions = metadata["actions"]
    max_steps = metadata["max_steps"]
    # Agent选择合法动作后使用：
    # observation, reward, terminated, truncated, info = env.step(action)
    # 最多max_steps次决策，terminated或truncated时停止。
finally:
    env.close()
```

环境入口无网络与模型调用；默认无窗口渲染。每个seed重新open_game，避免Crafter内部episode计数影响配对初始化。三种解码方法应复用同一任务、seed和历史策略。图片/文本处理保持官方语言包装；Baba新版通过reset(seed=...)初始化，避开旧兼容层的seed接口差异。

## 部署结论

6种任务各一次reset和两次手动动作均通过，共18张观察截图、12步CPU动作、0模型请求。BabyAI图片112×112；Baba与Crafter图片256×256。新增环境与两个源码checkout合计约495MiB（不含可复用下载缓存）。未进行Agent成功率或解码速度测试。

固定BALROG的wrappers/__init__.py会强制导入未使用的NetHack。项目入口单独加载其原始gym_compatibility.py文件，再组合官方Baba/Crafter语言包装；不修改上游文件、不伪造nle模块，也不安装NetHack。首次失败与后续3种环境的检查分开保留；已通过的BabyAI未重复运行。

较短的基础任务有利于先开展稳定的多轮交互；正式研究仍需按实际输入token、图像数与交互阶段分析，不能仅凭任务名称推断长程程度。本次选择不是完整BALROG排行榜协议。

## 五任务交叉正式实验（2026-10-22）

用户授权：5种任务各20题，共100题；每题最多64轮；重复惩罚恢复默认1.0；5种任务交叉执行。

固定顺序为babyai-goto、babyai-pickup、babyai-open、baba-goto、baba-make-win，循环20次。每个任务用独立固定seed创建新环境，正式seed避开部署seed42；不按模型成功率筛选。三种方法共享100个任务，每种方法各100条轨迹，共300个运行项。环境步数和模型决策次数均上限64，提前成功、自然终止、输出或上下文上限均结束当前轨迹。

本次运行使用GPU3、Gemma-4-12B-it、thinking、temperature=0、repetition_penalty=1.0、每轮8192 token（思考与最终回答合计）、上下文65536；目标float32/视觉bfloat16，沿用现有Gemma worker。历史运行的单轮上限为2048，其冻结记录不变。5种游戏每20题形成一个混合块（每种4题），块内各方法复用一个模型进程；方法顺序按块轮换AR/EAGLE-3/DFlash，块内任务始终按上述5种交叉。模型仅在切换方法时加载，预热单独归档且不计正式指标。

保留全部观察图片、请求、原始思考/回答、动作、错误及逐周期解码记录。完整图文历史送入同一模板，历史思考按Gemma模板处理；不悄悄裁剪上下文。动作只从最终回答解析，格式错误反馈后继续；重复合法动作照常执行。长度截断、上下文不足及普通任务错误不丢弃已测指标，进入下一题，零自动重试；加载/协议错误、NaN与设备故障停止诊断。无独立单轮或轨迹时间限制；总预算沿用原72小时保守截止时间2026-10-25 02:46:08.954052+08:00，计入等待与准备，不重置。

主要指标为所有已测响应的输出token、prefill/decode/model/worker耗时、接受数/草稿路径数、平均接受长度，以及按任务/方法配对的轨迹耗时。接受率按计数聚合，AR无草稿接受率记null。任务成功仅为辅助字段；不以任务成功筛选解码统计。请求墙钟与不含模型加载的worker/model时间分列，轨迹墙钟包含环境处理与落盘。轨迹不同或未配对时不直接称为等工作量加速。

### 实施入口与验收

- [x] `sdbench/balrog_games.py`支持显式64步和冻结环境配置；冻结100个seed、初始图片/文本哈希。
- [x] 新增`sdbench/balrog_formal.py`和`scripts/reproduction/run_balrog_formal.py`：持久worker、20题混合块、轮换方法、全量指标、逐轮状态、异常与总预算退出。
- [x] 有限CPU集成检查覆盖5类环境初始化和真实动作、截断保留、错误处理与64轮边界，不新增探索性GPU模型测试；复用已有解码一致性及Crafter图文thinking检查。
- [x] 保存独立formal运行、配置/代码/来源版本、日志与状态入口；启动后确认GPU进程与实际响应，更新索引。完成状态以summary和退出码为准。

正式运行：[20261022-155851-balrog-gemma-100-interleaved-64](../../outputs/experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/README.md)，会话`balrog-20261022-155851-balrog-gemma-100-interleaved-64`。100个初始状态已冻结，每种任务20个不同初始状态；[样本审计](../../outputs/experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/sample-audit.json)、[实时状态](../../outputs/experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/live.json)、[汇总](../../outputs/experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/summary.json)。

历史启动命令：`tmux new-session -d -s balrog-20261022-155851-balrog-gemma-100-interleaved-64 -c /data4/zhuhengjie/Project/multi_agent_spec bash /data4/zhuhengjie/Project/multi_agent_spec/outputs/experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/launch.sh`。该运行已停止，不重复执行此命令。其run.json所列logs.status已记录退出130；再次启动时须另建8192配置的新运行。

有限CPU检查16项通过（含5类环境各两次seed4242初始化和手动动作），没有新增GPU探索性测试；[检查记录](../../outputs/experiments/smoke/balrog-agent/20261022-155754-balrog-formal-controller-cpu/summary.json)。首次测试模块路径错误及其退出1日志单独保留。

### 停止与输出预算调整（2026-10-22 18:50）

用户要求停止当前所有任务并调高token上限。通过tmux向当前控制器发送中断，控制器退出130并回收所属worker，会话消失，GPU3恢复17MiB空闲基线。25条轨迹已结束、另1条被中断；149个已返回响应、123030个token及相应指标保留。中断时正在生成、尚未返回的响应不补造token或计时数据。

[当前配置](../../configs/balrog-formal-gemma-100.json)和准备脚本已统一将单轮生成上限改为8192，对AR/EAGLE-3/DFlash同时生效。每题最多64轮；温度0、重复惩罚1.0、上下文65536和原总预算截止时间保留。预热仍为8 token，单独归档。18:50调整时没有重启，也未改写历史运行；18:54的新启动见下节。调高长度仅放宽截断预算，不代表重复思考已经解决。

### 8192 token正式重跑（2026-10-22 18:54）

用户明确授权重新开始正式实验。新运行[20261022-185417-balrog-gemma-8192](../../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/README.md)，会话`balrog-20261022-185417-balrog-gemma-8192`。每轮8192 token、每题64轮，AR/EAGLE-3/DFlash各100条轨迹，5种任务交叉；温度0、重复惩罚1.0、GPU3。

100个任务的seed、顺序和初始图像与旧运行逐字节一致，三种worker配置相同；旧结果不合入新汇总。[重启核对](../../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/restart-audit.json)记录来源、验证复用和实际启动命令。解码与环境实现没有变化，复用既有CPU/图文thinking/32K容量记录，未新增探索性GPU试跑。总预算仍截止2026-10-25 02:46:08.954052+08:00。

运行状态见[live.json](../../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/live.json)，统计见[summary.json](../../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/summary.json)。日志、最终退出状态路径与完整冻结参数见[run.json](../../outputs/experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/run.json)。
