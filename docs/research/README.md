# 研究规划

> 2026-11-06 产物整理：只保留论文用图（[../../paper/README.md](../../paper/README.md)）的来源链路，其余运行已删除，下列文档中指向已删运行的链接因此失效。删除清单见 [../../outputs/logs/index/20261106-130223-paper-focused-cleanup/README.md](../../outputs/logs/index/20261106-130223-paper-focused-cleanup/README.md)。

本目录保存本项目的研究定位、研究问题、分阶段规划与各组实验的专题文档，用于把研究想法细化为可执行的实验方案。外部研究现状与参考文献统一维护在[文献调研目录](../surveys/README.md)；实际实验记录与产物按[项目规范](../../AGENTS.md)归入 `outputs/`，专题文档通过路径引用。

## 组织方式

当前没有子目录，一个研究主题一个文件。下表按研究阶段和实验分组，组内先列当前权威入口。设计、实现或启动某组实验时，先读该组第一篇文档。

## 规划与总览

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [长程多模态 Agent 投机解码三步研究规划](long-horizon-multimodal-agent-sd-plan.md) | 目标定位、现有方法的收益评估、退化原因分析与针对性算法设计 | 确定研究重点或组织论文贡献时 |
| [项目进度记录](progress-log.md) | 2026-10-22 至 10-30 历次阶段进度，按实验分组、原文保留 | 追溯某次运行当时的状态时 |
| [跨服务器复现](cross-server-reproduction.md) | 新服务器安装、资源校验、有限 CPU/GPU 检查和当前 BALROG 正式启动的权威入口 | 在新机器复现时 |
| [仓库发布实施计划](repository-reproduction-plan.md) | 公开发布的范围、实施单元与验收边界 | 准备再次发布或核对发布范围时 |

## 实验一：Gemma 4 12B + AR / EAGLE-3 / DFlash

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [成功任务筛选与条件性能比较](success-conditioned-agent.md) | DFlash 单方法筛选、选中任务的 AR/EAGLE-3 复核、正式完成核验；[2026-10-30 加速差距诊断](success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)含原始 token 核验、统一双卡配置与阶段计时分解 | 扩充成功任务或解释 ALFWorld/BALROG 速度差异时 |
| [本机 8×A40 双卡复现](a40-paired-reproduction.md) | 保持 FP32 的双卡适配、四组调度、网络诊断与验收 | 本机重跑 BALROG 时 |
| [ALFWorld 文本 Agent](alfworld-text-experiment.md) | 纯文本环境扩展、固定条件、数据边界与开发 smoke | 准备新任务或比较环境时 |
| [BALROG 基础游戏部署](balrog-easy-games.md) | 低难度 BabyAI / Baba Is AI 任务选择、独立 CPU 环境、五类各 20 题交叉的 64 轮正式协议 | 核对 BALROG 协议来源时 |

## 实验二：多模态专用 SD 的 Agent 迁移

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [多模态专用 SD 迁移实验](multimodal-agent-transfer.md) | 第二组权威方案：Qwen2.5-VL + HiViS / HiViS＋ViSkip（MSD 已取消）、显式说明协议、ScienceQA 与 BALROG 完整历史/去历史三种条件、容量检查与正式结果 | 设计、实现、启动或解释第二组时 |

资源盘点保留第二组启动前的历史决策；ViSpec/HiViS/DREAM 的选型记录见迁移方案。

## 模态对照与跨轮缓存

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [原因分析（论文 2.3/2.4）](agent-sd-cause-analysis.md) | 投机解码在多模态 Agent 中收益下降的两个瓶颈：图像改变输出构成、累积历史让草稿退化；草稿注意力窗口干预；收束到研究问题 | 写论文 2.3/2.4 或设计方法时 |
| [BALROG 去图对照](balrog-image-ablation.md) | 同一冻结 BALROG 请求带图/去图的 AR/EAGLE-3/DFlash 回放；事先固定的主要指标与判定规则、预算 | 检验图片输入对 SD 收益的影响时 |
| [跨轮 KV 缓存](cross-turn-cache.md) | Qwen/HiViS 已有但未验收的实现、默认开启风险、Gemma 实现要点、收益推算与验收顺序 | 减少 Agent 逐轮 prefill、或重跑实验二之前 |

## 第一组：SWE-bench / InterLV / MM-BrowseComp

已停止，相关代码与文档已于 2026-11-06 删除，可从 git 提交 `63a7532` 及更早版本找回。

## 工程基础设施

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [统一投机解码测试环境实施计划](unified-sd-implementation-plan.md) | 已授权的资源复用与下载、统一接口、环境隔离、输出一致性与 trace 验收 | 搭建环境、适配方法、检查目标完成情况时 |
| [持久 worker 与 Agent 客户端](persistent-worker-client.md) | 逐轮解码 API、独立进程与结果留证、超时和错误处理 | 接入真实 Agent 或固定观测回放时 |

## 新增内容

同一主题的定位、规划与阶段进展优先更新现有文档；独立研究主题在本目录新建文件，放入上表对应分组，并同步更新[项目文档索引](../README.md)。跨专题的阶段摘要追加到[项目进度记录](progress-log.md)。


- [Sokoban图像Agent100题](sokoban-agent-experiment.md)：VAGEN地图、BALROG对齐协议、四题独立验收及自动启动formal100；查阅新增推箱子实验时使用。
