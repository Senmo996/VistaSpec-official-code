# 跨轮 KV 缓存：现状核查与后续方案

2026-10-30 核查。两组实验都显示 Agent 场景的总收益主要被逐轮全量 prefill 吃掉（实验一 ALFWorld AR prefill 占模型时间 20.4%；实验二完整历史下 AR 约 68%、HiViS 约 80%），跨轮复用历史 KV 是最直接的改进方向。本页记录当前代码状态、已发现的问题和验收要求；在验收完成前，任何正式结果都不得使用跨轮缓存。

## 当前代码状态

| 后端 | 状态 | 证据 |
| --- | --- | --- |
| Qwen2.5-VL / HiViS（实验二） | 已有实现，**从未验收或在运行中启用**：[round_cache.py](../../sdbench/backends/round_cache.py) 按轨迹复用已验证的输入前缀 KV、逐图视觉特征和草稿前缀 KV | 文件创建于 2026-10-30 09:41；`outputs/` 中没有任何运行记录包含 `cross_turn_cache` 统计；无对应测试 |
| Gemma 4（实验一） | 未实现，每轮 `full_request_prefill` | 实验一全部 9918 条原始记录的 `history_policy` |

实验二已发表的结果不受影响：正式历史对照封存的源码哈希中 `sdbench/backends/hivis.py`、`qwen.py` 与当前版本不同，且封存集合里没有 `round_cache.py`，即当时的代码还没有这一功能。

## 已发现的问题

1. **HiViS 后端默认开启。** `HivisBackend` 的默认配置是 `cross_turn_cache=True`（[hivis.py](../../sdbench/backends/hivis.py) 构造函数），而现有运行器复制的 worker 配置都不含这个键。现在重跑实验二任何入口都会悄悄启用这个未验收的缓存，AR 基线也一样。建议先把默认值改为 `False`，验收后由配置显式开启。
2. **输出一致性未验证。** 复用点之后的 prefill 分块边界与全量 prefill 不同，FP32 下注意力的累加顺序可能变化，贪心输出可能偏离。需要在冻结请求上做“缓存开 vs 缓存关”的逐 token 对照。
3. **与现有回放运行器不兼容。** 实验二回放在同一轮交替送入完整历史/去历史两种条件，但不设置 `cache_namespace`；`RoundCache.begin` 遇到同一轮会清空会话，下一轮又从另一条件的会话匹配前缀。复用量会随条件先后顺序变化，计时被顺序混淆。启用前必须按条件设置独立命名空间。
4. **计时口径需要重定义。** 开启后 `prefill_seconds` 只覆盖未复用的后缀，必须同时报告复用 token 数，并对 AR 与 SD 同时开启，否则加速比不可比。

## Gemma 实现要点

- **sliding 层**：`sliding_window_with_7_token_rollback` 缓存只保留最近“窗口−1+7”个位置（[gemma_memory.py](../../sdbench/backends/gemma_memory.py)）。上一轮生成的输出（BALROG 平均 685 token）会挤掉前缀末端的窗口，所以不能直接复用解码结束时的缓存，需要在 prefill 结束时保存 sliding 层窗口和 full 层前缀的快照。
- **聊天模板**：Gemma 模板会剥离历史轮的思考内容。前缀匹配到上一轮的生成提示为止，上一轮回答与新观察需要重新计算；`safe_prefix` 式的逐 token 校验仍然适用。
- **草稿**：EAGLE-3 / DFlash 的 `_init_context` 依赖整个前缀的目标隐状态，而且这一步在 decode 计时内。要复用就得缓存所选层的隐状态，否则节省会集中在 AR 侧，SD 的相对收益反而下降。

## 预期收益（按公式推算，未实测）

令 AR prefill 占比为 `f`、prefill 加速比约为 1、decode 加速比为 `d`，复用掉比例 `r` 的 prefill 后，总加速比约为 `1/(f'+(1-f')/d)`，其中 `f'=f(1-r)/(f(1-r)+1-f)`。

| 场景 | 当前总加速比 | r=0.9 时推算 | decode 上限 |
| --- | ---: | ---: | ---: |
| 实验二 BALROG 完整历史，HiViS | 1.18× | 约 1.6× | 1.86× |
| 实验一 ALFWorld，EAGLE-3 | 1.66× | 约 1.95× | 2.00× |

这只是代数推算，假设草稿初始化成本和输出不变。实际收益以验收后的实测为准。

## 验收顺序

1. 默认值改为 `False`，补 `RoundCache` 的 CPU 单元测试（命名空间、回退、图片键、前缀安全边界）。
2. 在冻结请求上做缓存开/关的逐 token 与停止原因对照，AR 与 SD 各自比较，按条件设置独立命名空间。
3. 通过后，再把同一冻结请求上的缓存版本作为新的正式对照条件；旧的全量 prefill 结果保留，作为基线。
