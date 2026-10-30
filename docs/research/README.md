# 研究规划

第二组已选择AR、MSD、MSD＋ViSkip，共用Qwen2.5目标和同一草稿。参数、来源限制及实施状态统一见[多模态SD迁移方案](multimodal-agent-transfer.md)；ViSpec/HiViS/DREAM仅保留调研记录。

- [跨服务器复现](cross-server-reproduction.md)：新服务器安装、资源校验、有限 CPU/GPU 检查和当前 BALROG 正式启动的权威入口。
- [仓库发布实施计划](repository-reproduction-plan.md)：本次发布的范围、实施单元与验收边界。

本目录保存本项目的研究定位、研究问题和分阶段推进规划，用于将研究想法细化为可执行的实验方案。外部研究现状与参考文献统一维护在 [文献调研目录](../surveys/README.md)。

2026-10-28：[多模态专用SD迁移实验](multimodal-agent-transfer.md)是第二组当前权威入口：Qwen＋MSD/MSD＋ViSkip、显式说明协议、ScienceQA/BALROG完整历史/去历史三种条件、重新筛100成功任务与容量检查边界。设计、实现或启动第二组时先读此页；[资源盘点](stage1-resource-setup.md#第二组启动前的决策盘点2026-10-28)保留历史导航。

## 内容与入口

当前没有子目录，按研究主题组织文件。

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [长程多模态 Agent 投机解码三步研究规划](long-horizon-multimodal-agent-sd-plan.md) | 目标定位、收益评估、原因分析与针对性方法设计 | 确定研究重点、细化实验方案或组织论文贡献时 |
| [第一步资源准备与兼容性检查](stage1-resource-setup.md) | 当前第一组32768输出/65536上下文预算、thinking接入状态、现成草稿约束及历史资源矩阵 | 细化首轮实验、核对模型和后端或准备资源前 |
| [多模态 Agent 主任务与备用任务规划](multimodal-agent-benchmark-plan.md) | MM-BrowseComp 图像检索子集筛选、Agent 协议、评测与预算建议；VisualWebArena、OSWorld 备用条件 | 构建任务子集、接入检索工具、设计评测或决定是否启用备用时 |
| [统一投机解码测试环境实施计划](unified-sd-implementation-plan.md) | 已授权的资源复用与下载、统一接口、环境隔离、输出一致性与 trace 验收 | 搭建环境、适配方法、检查目标完成情况时 |
| [Benchmark 数据与初始请求契约](benchmark-data-contract.md) | SWE dev 与 MMBC 候选的固定版本、评分字段隔离、限制与检查证据 | 构建请求、接入 Agent 或核对数据边界时 |
| [MM-BrowseComp 子集可行性复核](mmbrowsecomp-subset-feasibility.md) | 原97候选的离线判断、v0.2规则修订与新复核进度 | 冻结开发集或调整子集规则前 |
| [SWE真实Agent smoke](swe-agent-smoke.md) | 单任务模型与工具交互、预算、原始轨迹及差异归档 | 准备或核对真实文本Agent轨迹时 |
| [MM-BrowseComp真实Agent入口](mmbrowsecomp-agent-smoke.md) | 冻结清单、原题输入隔离、图像工具反馈、预算与验收 | 准备或核对真实多模态Agent轨迹时 |
| [持久 worker 与 Agent 客户端](persistent-worker-client.md) | 逐轮解码API、独立进程与结果留证、超时和错误处理 | 接入真实Agent或固定观测回放时 |
| [SWE开发仓库与工具环境](swe-dev-environment.md) | 固定源码、CPU依赖、bwrap隔离和验证限制 | 接入SWE真实工具执行时 |
| [网页与图片观测工具](web-observation-tools.md) | 静态页面、图片观测、搜索接入、共用预算与工程检查 | 接入多模态Agent工具或核对网络观察证据时 |

## 新增内容

同一主题的定位与阶段规划优先更新现有文档；独立研究主题在本目录新建文件，并同步更新本索引与 [项目文档索引](../README.md)。实际实验记录与产物按 [项目规范](../../AGENTS.md) 归入 `outputs/`，通过路径引用。

- [公开结果HTTPS DNS接入计划](web-dns-resolution-plan.md)：本地DNS不可用时的有界解析、网络预算与MMBC入口接线；维护网络工具时查阅。

- [InterLV-Search Level 2 离线接入与试跑](interlv-level2-smoke.md)：当前多模态主任务、离线接口、原生工具/thinking修复、固定回放、第5轮超时记录及120秒整条重试策略；准备新轨迹时查阅。Level 3 延后。

- [第一组正式规模实验](stage1-formal-evaluation.md)：各200个SWE-bench Verified与InterLV Level2正式任务，统一协议、资源/正确性检查与正式批量启动计划；启动formal前查阅。

- [正式规模评测](stage1-formal-evaluation.md)：200/200任务范围、指标、检查门槛与启动状态。
- [官方SWE OCI环境](swe-oci-environments.md)：镜像摘要、下载/解包预算、取消处理及沙箱身份约束。

- [正式批量控制器](formal-runner.md)：冻结400题三方法（1200个运行项）、8192输出/无请求与轨迹时限、零重试及全部指标保留。

- [正式Agent工具资源](formal-tools.md)：官方SWE沙箱、缓存与共享InterLV检索的接线；准备正式工具检查时查阅。

- [Gemma贪心重复修复](gemma-greedy-repetition.md)：temperature=0下的重复循环、工具图片边界与重复检索防护、因果前缀惩罚及一致性验收；正式实验保持暂停。

- [BALROG/Crafter 与 SGLang 接入](balrog-sglang-integration.md)：已授权的本地游戏环境、现有草稿兼容性、thinking与投机指标验收。

- [BALROG基础游戏部署](balrog-easy-games.md)：多个离线游戏的简单任务选择、独立CPU环境、五类各20题交叉的64轮正式协议与运行入口。

- [本机8×A40双卡复现](a40-paired-reproduction.md)：保持FP32精度的双卡适配、四组调度与验收进度；本机重跑时查阅。

- [ALFWorld文本Agent](alfworld-text-experiment.md)：实验一的文本环境扩展、固定条件、数据边界与开发smoke；准备新任务或比较环境时查阅。

- [成功任务筛选与条件性能比较](success-conditioned-agent.md)：DFlash单方法筛选、固定候选预算、持久worker并行、选中任务的AR/EAGLE-3复核及统计边界；扩充成功任务或检查当前运行时查阅。

  [实验一加速差距诊断](success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)补充原始token核验、统一双卡配置、输入输出负载与阶段计时分解；解释ALFWorld/BALROG速度差异时查阅。
