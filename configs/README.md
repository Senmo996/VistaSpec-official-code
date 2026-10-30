# 运行配置

新服务器当前协议使用 [repro/balrog/config.json](../repro/balrog/config.json)，GPU 和总预算在准备时注入。下方配置保留历史实验证据，其中原机路径、GPU UUID 和截止时间不得原样搬作新运行。

保存可追溯的资源准备清单和统一解码测试配置。目前无子目录。

- [resources.json](resources.json)：共享模型、需要下载的模型和上游代码。
- [decode-matrix.json](decode-matrix.json)：Gemma/Qwen 原生 AR、方法 AR 与 SD 对比矩阵；独立解释器、权重版本和有界 smoke 预算。默认文本/草稿FP32、Gemma视觉BF16、65000MiB空闲门槛，与已验收配置一致。

通过 [prepare_decode_smoke.py](../scripts/decode/prepare_decode_smoke.py) 生成运行配置，默认选择用户指定的物理GPU3 UUID；显式精度/GPU参数可用于独立诊断。完整验证范围与历史数值分歧见[实施计划](../docs/research/unified-sd-implementation-plan.md)。这些默认值用于工程正确性检查，不能据此报告正式性能。

新增方法矩阵或 smoke 参数放在本目录，并在运行时复制到对应 `run.json`。

- [stage1-development-gate.json](stage1-development-gate.json)：两条既有开发题的三方法控制器smoke配置，使用已验收的高效attention/cache；验收未完成前不可当正式配置。

- [stage1-development-bounded-gate.json](stage1-development-bounded-gate.json)：相同两条开发题、三种方法的4轮工具接线smoke；历史配置：当时仅缩短smoke循环，formal为30轮。完整轨迹超时与中断证据见原运行，不把该配置作为formal配置。

- [stage1-formal-gemma.json](stage1-formal-gemma.json)：三方法正式配置，绑定通过的检查证据、500题官方OCI pins及InterLV索引；历史配置：当时正式30轮/120秒请求/初次加3次整条重试。当前预算以正式控制器文档为准，不用旧配置追溯项描述新运行。

- [stage1-formal-gemma-setup-normalized.json](stage1-formal-gemma-setup-normalized.json)：官方安装提交归一化修复后的正式配置，追加38项CPU、独立复核和两次真实沙箱证据；保留原失败运行与72小时预算扣减。旧配置保留供失败运行追溯。

当前正式任务范围为SWE和InterLV各200题，seed=42；默认数据路径及数量约束分别位于[正式入口](../scripts/stage1/run_stage1_formal.py)和[控制器](../sdbench/formal_run.py)，具体清单见[正式计划](../docs/research/stage1-formal-evaluation.md)。上列历史workers配置只记录原运行，不改写旧冻结证据；此前200题变更时未准备或启动新运行；用户后续授权的启动使用下列InterLV优先配置。

- [stage1-formal-gemma-200-interlv-first.json](stage1-formal-gemma-200-interlv-first.json)：已停止运行的200/200题、InterLV优先历史配置；沿用三模型worker，记录用户跳过新增验证的授权及原72小时预算余量。

- [stage1-formal-gemma-200-interlv-first-8192.json](stage1-formal-gemma-200-interlv-first-8192.json)：已暂停的8192正式运行历史配置；请求/轨迹无时限、每次8192 token、零重试，截断或普通任务错误后保留解码指标并进入下一题。旧冻结配置保留，原累计资源预算不重置。

- [stage1-formal-gemma-200-interlv-first-8192-rep108.json](stage1-formal-gemma-200-interlv-first-8192-rep108.json)：重复修复正式配置，temperature=0、rep=1.08、8192输出；已绑定CPU与四路径GPU验收，用户已授权新正式运行。

- [stage1-formal-gemma-200-interlv-first-2048-rep108.json](stage1-formal-gemma-200-interlv-first-2048-rep108.json)：最新授权配置，单轮2048 token、temperature0、rep1.08，含工具图片边界修正和连续成功检索复用；已绑定156项CPU、43项2048接线检查、四路径回放和真实重复检索回归。

- [balrog-easy-games.json](balrog-easy-games.json)：BabyAI/Baba Is AI五种基础任务与Crafter备用配置；每局上限由环境决定，Crafter为2000步。无模型或自动启动设置。

- [balrog-formal-gemma-100.json](balrog-formal-gemma-100.json)：当前8192正式运行的参数：五类任务交叉、各20题、64轮、8192 token、temperature=0、默认重复惩罚1.0；历史2048运行保留原冻结快照。
