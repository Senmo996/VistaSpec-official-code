# 研究专题

本目录保存论文所用各组实验的专题文档：实验协议、运行记录与结果解释。外部研究现状与参考文献维护在[文献调研目录](../surveys/README.md)；实验产物按[项目规范](../../AGENTS.md)归入 `outputs/`，专题文档通过路径引用。

> 2026-11-06 产物整理：只保留论文用图（[../../paper/README.md](../../paper/README.md)）的来源链路，其余运行已删除，2026-11-07 已把下列文档中指向已删运行的链接改为纯文字，只由这类链接组成的行已删除。删除清单见 [../../outputs/logs/index/20261106-130223-paper-focused-cleanup/README.md](../../outputs/logs/index/20261106-130223-paper-focused-cleanup/README.md)。
>
> 2026-11-07 文档清理：删除了早期研究规划、统一测试环境实施计划、仓库发布计划、项目进度记录、实验一的三篇文档（成功任务筛选、ALFWorld 文本 Agent、8×A40 双卡复现）以及 BALROG 跨服务器复现指南和游戏部署说明，共 9 篇，可从 git 提交 `93e419b` 找回。保留的文档中仍有提到它们的历史文字，不再是链接。

## 组织方式

当前没有子目录，一个研究主题一个文件，按论文中的用途分组。

## 原因分析（论文 2.3 / 2.4）

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [原因分析](agent-sd-cause-analysis.md) | 收益下降的两个瓶颈：图像改变输出构成、累积历史让草稿退化；草稿注意力窗口与去历史图片干预；收束到研究问题 | 写论文 2.3 / 2.4 或设计方法时 |

## 方法设计（idea 第 3 步）

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [方法设计](agent-sd-method.md) | 参照 ScientistTwo 的设计流程：候选组件、新颖性核查、分阶段筛选结果、当前方案与评测协议 | 设计、实现或评测新方法时 |

## 现象实验（论文图 1、图 2）

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [BALROG 去图对照](balrog-image-ablation.md) | 图 1：同一冻结 BALROG 请求带图 / 去图的 AR、EAGLE-3、DFlash 回放；事先固定的指标、判定规则与预算 | 检验图片输入对 SD 收益的影响时 |
| [多模态专用 SD 迁移实验](multimodal-agent-transfer.md) | 图 2 的方案：Qwen2.5-VL + HiViS / HiViS＋ViSkip，ScienceQA、AI2D 单轮与 BALROG 完整历史 / 去历史条件 | 解释或继续实验二时 |
| [跨轮 KV 缓存](cross-turn-cache.md) | Qwen / HiViS 跨轮缓存的实现与验收、BALROG 100 题缓存运行、接受率随任务进度变化的各版图 | 核对图 2 的 BALROG 数据或减少逐轮 prefill 时 |
| [Sokoban 图像 Agent](sokoban-agent-experiment.md) | 图 2 的 Sokoban 100 题：VAGEN 地图、与 BALROG 对齐的协议、验收与正式结果 | 核对 Sokoban 数据时 |

## 工程基础设施

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [持久 worker 与 Agent 客户端](persistent-worker-client.md) | 逐轮解码 API、独立进程与结果留证、超时和错误处理 | 接入真实 Agent 或固定观测回放时 |

## 新增内容

同一主题的进展优先更新现有文档；独立研究主题在本目录新建文件，放入上表对应分组，并同步更新[项目文档索引](../README.md)。
