# 运行配置

新服务器当前协议使用 [repro/balrog/config.json](../repro/balrog/config.json)，GPU 和总预算在准备时注入。下方配置保留历史实验证据，其中原机路径、GPU UUID 和截止时间不得原样搬作新运行。

保存可追溯的资源准备清单和统一解码测试配置。目前无子目录。

- [resources.json](resources.json)：共享模型、需要下载的模型和上游代码。
- [decode-matrix.json](decode-matrix.json)：Gemma/Qwen 原生 AR、方法 AR 与 SD 对比矩阵；独立解释器、权重版本和有界 smoke 预算。默认文本/草稿FP32、Gemma视觉BF16、65000MiB空闲门槛，与已验收配置一致。

通过 [prepare_decode_smoke.py](../scripts/decode/prepare_decode_smoke.py) 生成运行配置，默认选择用户指定的物理GPU3 UUID；显式精度/GPU参数可用于独立诊断。完整验证范围与历史数值分歧见[实施计划](../docs/research/unified-sd-implementation-plan.md)。这些默认值用于工程正确性检查，不能据此报告正式性能。

新增方法矩阵或 smoke 参数放在本目录，并在运行时复制到对应 `run.json`。


stage1（SWE / InterLV）实验已于 2026-11-06 删除，其余 stage1 配置一并移除。


- [stage1-formal-gemma-200-interlv-first-2048-rep108.json](stage1-formal-gemma-200-interlv-first-2048-rep108.json)：原 stage1 配置。仅因实验一 BALROG 正式运行器 `scripts/reproduction/run_balrog_formal.py` 从中读取预热请求而保留，请勿改名或删除。

- [balrog-easy-games.json](balrog-easy-games.json)：BabyAI/Baba Is AI五种基础任务与Crafter备用配置；每局上限由环境决定，Crafter为2000步。无模型或自动启动设置。

- [balrog-formal-gemma-100.json](balrog-formal-gemma-100.json)：当前8192正式运行的参数：五类任务交叉、各20题、64轮、8192 token、temperature=0、默认重复惩罚1.0；历史2048运行保留原冻结快照。
