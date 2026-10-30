# 项目文档索引

本目录保存研究参考、环境与操作说明以及实验专题文档。项目约束以根目录的 [AGENTS.md](../AGENTS.md) 为准；查阅顺序为 AGENTS.md → 本页 → 当前任务的专题文档 → 关联源码。

## 当前状态（2026-10-30）

- **没有运行中的实验。** 研究处于[三步规划](research/long-horizon-multimodal-agent-sd-plan.md)的第一步“现象验证”，两组现象实验均已完成。
- **实验一**（Gemma 4 12B + AR / EAGLE-3 / DFlash）：BALROG、ALFWorld 各 100 个三方法均成功的任务，共 600 条正式轨迹已于 10-27 完成并通过核验。10-30 的[加速差距诊断](research/success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)（零新增推理）显示，ALFWorld 总加速比偏低主要来自长输入/短输出和逐轮全量 prefill，纯解码收益两环境接近；跨轮缓存修改暂停。
- **实验二**（Qwen2.5-VL-7B + AR / HiViS / HiViS＋ViSkip）：固定 100 题正式历史对照于 10-30 01:21 完成。模型总耗时加速比为 ScienceQA 静态约 1.54×、BALROG 完整历史 1.18×、去历史 1.57×；完整历史下 prefill 约占 80%。口径与限制见[多模态SD迁移方案](research/multimodal-agent-transfer.md)。
- **进行中**：[BALROG 去图对照](research/balrog-image-ablation.md)，在同一批请求上比较带图与去图的 SD 收益；数据已冻结，smoke 运行中。[跨轮 KV 缓存](research/cross-turn-cache.md)：Qwen/HiViS 已有未验收实现且默认开启，重跑实验二前需先处理。
- **公开复现主线**：[BALROG 跨服务器复现](research/cross-server-reproduction.md)（五种离线游戏、100 个固定种子、三种解码方法），可移植输入见 [repro/](../repro/README.md)。
- **2026-10-30 脚本整理**：`scripts/` 已按实验主题分子目录，旧路径映射见 [scripts/README.md](../scripts/README.md#2026-10-30-目录整理与路径映射)。旧的 CPU/GPU 检查记录与新源码路径不再对应，下一次正式启动前需要重新运行检查。
- 按时间排列的历次进度记录见[项目进度记录](research/progress-log.md)；实际本地状态以 [outputs 索引](../outputs/README.md)和对应 run.json/summary.json 为准。

## 项目目录导航

| 目录入口 | 内容 | 查阅时机 |
| --- | --- | --- |
| [docs 文档目录](README.md) | 本索引、论文写作参考、文献调研与研究专题 | 查找项目说明或新增文档时 |
| [refs 参考资料目录](../refs/README.md) | 外部参考资料；[papers/](../refs/papers/README.md) 为论文 PDF 本地语料（91 篇，含清单） | 精读论文、核对方法与数字时 |
| [repro 可移植复现输入](../repro/README.md) | BALROG 固定协议、初态、依赖锁、上游补丁与历史配方 | 在新服务器复现或核对固定输入时 |
| [scripts 脚本目录](../scripts/README.md) | 按实验主题分组的安装、准备、检查、运行与分析脚本，以及共用 launcher | 启动实验、查找入口或新增脚本时 |
| [sdbench 公共测试代码](../sdbench/README.md) | 请求、worker、解码后端、Agent 控制器、逐周期 trace 与指标 | 接入解码后端或核对指标定义时 |
| [tests 回归检查](../tests/README.md) | 公共协议和适配逻辑的 CPU 检查 | 修改实现、验证错误处理与统计时 |
| [configs 运行配置](../configs/README.md) | 资源清单、方法矩阵与历史正式配置 | 检查运行输入或添加测试配置时 |
| [models 模型权重](../models/README.md) | 目标与草稿权重、共享模型入口及文件校验清单 | 选择模型或核对权重版本时 |
| [third_party 外部实现](../third_party/README.md) | 固定提交的上游评测与方法代码 | 接入基线或核对实现时 |
| [envs 推理环境](../envs/README.md) | 按上游依赖隔离的推理环境及共享基础环境说明 | 安装依赖或选择实际解释器时 |
| [outputs 产物目录](../outputs/README.md) | 按 formal、smoke、debug 分类的实验产物索引 | 启动实验、查找结果或整理产物时 |

## 研究与写作文档

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [research/ 研究专题](research/README.md) | 研究规划、各组实验的协议与记录、工程基础设施；按实验分组的完整清单 | 推进研究、设计或核对实验时 |
| └ [多模态SD迁移方案](research/multimodal-agent-transfer.md) | 实验二权威方案与结果 | 解释实验二或继续第二组工作时 |
| └ [成功任务筛选与条件性能比较](research/success-conditioned-agent.md) | 实验一成功子集、正式完成核验与加速差距诊断 | 解释实验一速度差异时 |
| └ [跨服务器复现](research/cross-server-reproduction.md) | 新服务器安装、资源校验、有限检查与正式启动 | 在新机器复现时 |
| └ [项目进度记录](research/progress-log.md) | 2026-10-22 至 10-30 的历次阶段进度 | 追溯某次运行的当时状态时 |
| [surveys/ 文献调研](surveys/README.md) | 外部研究现状与相关工作；当前为[多模态 Agent 投机解码调研](surveys/multimodal-agent-speculative-decoding.md) | 确定课题方向、查找相关工作时 |
| [writing/ 论文写作](writing/README.md) | 论文结构、论证与语言风格；[AI 实验论文架构与写作风格参考](writing/ai-paper-structure-and-style-guide.md) | 起草或修改论文时 |

## 常用入口

| 项目 | 入口 |
| --- | --- |
| 环境与版本 | [环境说明](../envs/README.md)、[模型清单](../models/manifest.json)、[代码清单](../third_party/manifest.json) |
| 解码与 trace 协议 | [公共 API 和指标](../sdbench/README.md)、[持久 worker](research/persistent-worker-client.md) |
| 长任务启动 | [launch_job.sh 与运行约定](../scripts/README.md#运行与导入约定)；规则见 [AGENTS.md](../AGENTS.md) 第 5–6 节 |
| 结果与日志 | [产物索引](../outputs/README.md)；[2026-10-28 过期日志清理记录](../outputs/logs/index/20261028-194447-obsolete-log-cleanup/README.md) |

## 文档组织

本目录根层只维护本索引，专题内容按用途归入以下子目录：

- [writing/](writing/README.md)：论文结构、论证与语言风格等写作参考。
- [surveys/](surveys/README.md)：文献调研，一个研究主题一个文件。
- [research/](research/README.md)：研究定位、阶段规划、实验专题与进度记录，按研究主题组织。

新增内容优先补入已有同主题文档；需要独立文档时放入对应分类，并同步更新该目录 README 与本索引。阶段性进展写入对应专题文档，本页“当前状态”只保留一句话摘要，较早的摘要移入[项目进度记录](research/progress-log.md)。环境与操作类说明按实际内容建立分类目录，并维护其 README。移动文档时，在所属分类的 README 记录旧路径与新入口。
