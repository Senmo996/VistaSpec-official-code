# 运行配置

新服务器当前协议使用 [repro/balrog/config.json](../repro/balrog/config.json)，GPU 和总预算在准备时注入。下方配置保留历史实验证据，其中原机路径、GPU UUID 和截止时间不得原样搬作新运行。

保存可追溯的资源准备清单和统一解码测试配置。目前无子目录。

- [resources.json](resources.json)：共享模型、需要下载的模型和上游代码。
- [decode-matrix.json](decode-matrix.json)：Gemma/Qwen 原生 AR、方法 AR 与 SD 对比矩阵；独立解释器、权重版本和有界 smoke 预算。默认文本/草稿FP32、Gemma视觉BF16、65000MiB空闲门槛，与已验收配置一致。

通过 [prepare_decode_smoke.py](../scripts/decode/prepare_decode_smoke.py) 生成运行配置，默认选择用户指定的物理GPU3 UUID；显式精度/GPU参数可用于独立诊断。完整验证范围与历史数值分歧见实施计划（文档已删除，见 git 提交 93e419b）。这些默认值用于工程正确性检查，不能据此报告正式性能。

新增方法矩阵或 smoke 参数放在本目录，并在运行时复制到对应 `run.json`。


stage1（SWE / InterLV）实验已于 2026-11-06 删除，其余 stage1 配置一并移除。


- [stage1-formal-gemma-200-interlv-first-2048-rep108.json](stage1-formal-gemma-200-interlv-first-2048-rep108.json)：原 stage1 配置。仅因实验一 BALROG 正式运行器 `scripts/reproduction/run_balrog_formal.py` 从中读取预热请求而保留，请勿改名或删除。

- [balrog-easy-games.json](balrog-easy-games.json)：BALROG 游戏配置，无模型或自动启动设置。
  - **原有：** BabyAI/Baba Is AI 五种基础任务，以及 Crafter 备用配置。每局上限由环境决定，Crafter 为 2000 步。
  - **2026-11-12 新增 17 个**，参数照 BALROG config.yaml：BabyAI putnext、pick_up_seq_go_to；6 个 Baba Is AI 官方任务；8 个 MiniHack 官方任务；NetHackChallenge。需要 [envs/balrog-nle](../envs/balrog-nle/README.md)。
  - **不进采集队列的游戏：** 在 `queue_note` 字段注明，原因是上下文超限。

- [balrog-formal-gemma-100.json](balrog-formal-gemma-100.json)：当前8192正式运行的参数：五类任务交叉、各20题、64轮、8192 token、temperature=0、默认重复惩罚1.0；历史2048运行保留原冻结快照。

[qwen35-9b-main.json](qwen35-9b-main.json) 固定 Qwen3.5-9B 主表的 FP32 精度、思考模式、草稿版本和留出任务数。`collection_method` 与 `collection_prefix_cache` 控制采集。测速时，每个双卡组按 `measurement_shard_requests` 领取冻结请求，四种方法各自从冷提示开始。[运行协议](../docs/research/qwen35-feasibility.md#history-shards)

Qwen3.5 当前将 `enable_thinking`、`task_prompt_only` 和 `final_action_line` 均设为 `false`。采集与四种测速方法关闭原生思考，使用各基准原有的可见说明和末行动作格式。[各基准提示](../docs/research/qwen35-feasibility.md#task-prompts)
