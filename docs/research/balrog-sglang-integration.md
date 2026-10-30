# BALROG/Crafter 与 SGLang 接入实施计划

> 按已获授权的方案在当前会话执行；根目录无 Git，以固定上游提交、源码哈希和独立运行留证。实现步骤遵循 writing-plans、executing-plans 和 test-driven-development。

**Goal:** 在 GPU3 接入离线 Crafter 与 SGLang，验证 Gemma 4 12B thinking、现有 EAGLE-3/DFlash 草稿及逐轮指标。

**Architecture:** BALROG 提供 Crafter 环境和原始语言包装；独立 Python 客户端调用本地 SGLang，保存原始图像、完整请求/响应、reasoning、终止原因和原生投机计数。SGLang 负责三种解码，现有自写后端保持只读参考。

**Tech Stack:** GPU Python3.12 / Crafter Python3.10 独立环境；固定 BALROG 与 SGLang 提交；CUDA12.8 PyTorch；现有只读 Gemma12B 和两份草稿。

## 授权与边界

用户已同意接入，先完成兼容性及少量 smoke。旧 InterLV 正式实验保持停止；不自动续跑旧矩阵，不将新 smoke 作为正式结果。temperature=0、repetition_penalty=1.08、每轮最多2048输出，原生 thinking 开启，无最短输出。若后端不支持惩罚或现有草稿，记录明确失败原因，不静默换权重或算法。

环境准备最多3600秒、磁盘新增45GB、无GPU生成、0自动重试。后续GPU smoke单独建立run.json，GPU3，累计最多3600秒：最多12条固定请求回放（每条最多2048），最多1个Crafter开发seed/8步；模型重复、无动作、截断均保留指标。不开展200题正式矩阵；正式验收需三方法同框架、同精度、同输入和缓存策略。

## 实施步骤

- [ ] 固定下载 BALROG/SGLang，登记 third_party/manifest.json，逐层检查上游 AGENTS.md；选择驱动兼容依赖，保存pip清单及实际安装命令。先做AR支持检查和草稿模型/权重映射审计，现有weights只读。
- [ ] 建立独立 envs/sglang（Python3.12）与 envs/balrog（Python3.10），分别隔离GPU和旧Gym依赖。环境安装、导入和设备检查写入独立smoke。只接Crafter，避免无关NetHack/TextWorld依赖影响第一轮。
- [ ] 为 sdbench/balrog_sglang.py 写 tests/test_balrog_sglang.py：验证thinking启用、完整输出保留、仅thinking+length不重试、投机零分母为null、动作严格解析、请求/图像可追溯。先观察RED，再实现客户端与记录协议。不把服务端请求统计伪装为逐周期token trace。
- [ ] 新建 scripts/balrog_sglang/run_balrog_sglang_smoke.py：固定seed、保存每次图像、串行生成与环境step；动作失败与输出截断保留全部有效解码指标。原始JSONL写入results，计时只包含约定模型请求范围，图像导出在外。
- [ ] 新建独立GPU smoke，通过项目launcher与具名tmux运行；先一条文本和一条图像+thinking AR请求，验证真实模型/temperature/输出上限，再核验已支持的草稿路径。同输入AR/SD对照失败时保留差异并停止该路径，不虚构接受率。未支持的草稿仅做明确、可审计的接口适配，不改权重。
- [ ] Crafter真实8步以内验收：每步有实际图像、完整思考/动作/结束原因；至少一个有效动作造成环境状态改变；所有输出含失败和截断均保留。核对投机计数定义、请求延迟与端到端耗时区别，记录实际限制。
- [ ] 汇总可运行组合、真实退出码与下一步建议，更新各README和索引。环境通过、解码通过与完整三方法矩阵通过分别记录。

## 运行与验收入口

CPU测试：`envs/balrog/bin/python -m unittest discover -s tests -p test_balrog_sglang.py -v`。
环境检查必须验证 `torch.cuda.get_device_name(0)` 与GPU3 UUID对应，服务只绑定127.0.0.1。SGLang+Transformers版本和加载参数固定在run.json。

SGLang现有投机统计中接受长度可能包含bonus；保留原始计数和公式，不直接混入旧backend的accepted_committed口径。设置单请求并发，三方法统一缓存策略；速度结论来自各自同框架AR基线。

## 初始证据

BALROG：b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5。SGLang当前主分支已有Gemma4Unified及EAGLE3/DFlash，但默认CUDA13依赖超出575驱动的常规兼容范围。先检查v0.5.15.post1与PyTorch2.11.0+cu128；如依赖组合无法成立，保留安装诊断并选择兼容发布组合，不升级系统驱动。

进展：Crafter本地生成图像及连续相同动作改变状态已通过；11项客户端/循环CPU检查通过。SGLang依赖已安装，GPU验收按用户要求暂缓。固定版本原生支持目标Gemma4Unified，但现有DeepSpec两份Gemma草稿没有注册，不能通过修改architecture名称当作兼容；详见环境运行的results/draft-compatibility-source-audit.json。

## 用户调整：先独立运行 Crafter

2026-10-22 用户要求暂缓SGLang接入，先用现有Gemma后端运行Crafter。复用同一GPU smoke预算：1个seed、最多8轮、每轮2048 token、最多3600秒、零自动重试，不与SGLang GPU试跑并行。GPU3，thinking，temperature=0，rep=1.08；已有FP32文本/BF16视觉配置保持一致。Crafter动作使用官方动作标记，无函数工具schema；因此native_tool_protocol=false，每轮仍启用原生thinking，历史思考按默认模板从后续输入移除，原始输出完整保存。已有SGLang预备运行标记deferred，不改标签复用。

本次入口：[独立Crafter运行](../../outputs/experiments/smoke/balrog-agent/20261022-152240-gemma-crafter-native-ar/README.md)。安装已退出0，Crafter环境检查通过；SGLang GPU运行尚未验收。

首条独立轨迹中Gemma连续输出`<|ACTION>`，与规定`<|ACTION|>`相差一个竖线，严格解析未执行。兼容该单一格式别名，且只解析final、限制合法动作且必须恰好一个；原始思考/文本/token/指标不改。前次3个请求留存后停止，新建[修复验收](../../outputs/experiments/smoke/balrog-agent/20261022-152722-crafter-action-parser/README.md)，最多5请求，与前次共用8请求/原1小时预算。

独立运行结果：修复后5轮均正常EOS并实际执行，2715 token，collect_wood=1，exit0，15:32:25结束。用户15:32:38要求不再测试，未追加。完整结果见上述修复验收目录。

## 正式轮数的官方依据（仅协议参考，未授权启动）

固定BALROG提交的[config.yaml](https://github.com/balrog-ai/BALROG/blob/b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5/balrog/config/config.yaml)设置Crafter每局最多2000个Agent决策步、默认10局。`eval.max_steps_per_episode=null`时[evaluator](https://github.com/balrog-ai/BALROG/blob/b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5/balrog/evaluator.py)使用`env.max_steps`，不会使用语言wrapper的未参与该路径的`default_steps=10000`。Crafter底层自身默认length=10000，角色死亡也会结束，BALROG评估层2000步先约束。

建议正式解码实验采用2000步上限并允许环境自然结束；局数/seed数量与单局轮数分开确定，不能将此前200条样本解释为200步。所有方法保持同seed、同结束与历史策略；按实际累计输入token、图像数和交互位置分析投机指标，保留无效动作及截断输出指标。5/8轮仅本次工程smoke预算，未修改正式实验配置。

后续方向：[多个基础游戏部署](balrog-easy-games.md)已完成，BabyAI/Baba Is AI为低难度主选，Crafter作备用；所有模型实验仍停止。Crafter后续正式规划采用2000步上限，环境自然终止时提前结束。
