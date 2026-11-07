# 项目文档索引

本目录保存研究专题、论文写作与作图规范以及文献调研。项目约束以根目录的 [AGENTS.md](../AGENTS.md) 为准；查阅顺序为 AGENTS.md → 本页 → 当前任务的专题文档 → 关联源码。

## 当前状态（2026-11-07）

- **论文进度**：idea 第 1、2 步已完成，论文图 1–4、图中数据与验收见 [paper/](../paper/README.md)。第 2 节 Preliminaries 的 2.1–2.4 已写完，[当前 PDF](../paper/drafts/current-draft.pdf) 共 4 页，[编译入口与记录](../paper/README.md#当前正文-pdf)。第 3 步“针对原因设计方法”已于 11-07 开始，进展见[方法设计](research/agent-sd-method.md)。
- **写作与作图规则**：论文遵循[论文写作硬性规则](writing/paper-writing-rules.md)，统计图遵循[作图规范](writing/figure-guidelines.md)，只导出 PDF 和 PNG。论文图 1–4 已于 11-07 [统一重绘](../outputs/experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/README.md)，数据不变；图 1 已改为上下两个子图的单栏版。
- **文档清理**：11-07 删除了 9 篇过时文档，包括早期规划、实验一和 BALROG 复现指南，清单见 [research/README.md](research/README.md)，可从 git 提交 `93e419b` 找回；实验产物与脚本未改动。
- **运行状态**：没有正在运行的实验，GPU 全部空闲。实际本地状态以 [outputs 索引](../outputs/README.md)和对应 run.json / summary.json 为准。

## 项目目录导航

| 目录入口 | 内容 | 查阅时机 |
| --- | --- | --- |
| [paper 写作模板、论文用图与关键数据](../paper/README.md) | [用户指定的 LaTeX 模板](../paper/template/README.md)、论文图 1–4、图中数字的数据与验收、正文草稿与 PDF | 写论文、引用图和数字时，优先从这里开始 |
| [docs 文档目录](README.md) | 本索引、论文写作参考、文献调研与研究专题 | 查找项目说明或新增文档时 |
| [refs 参考资料目录](../refs/README.md) | 外部参考资料；[papers/](../refs/papers/README.md) 为论文 PDF 本地语料（91 篇，含清单） | 精读论文、核对方法与数字时 |
| [repro 固定输入](../repro/README.md) | BALROG 固定协议、初态、依赖锁、上游补丁与历史配方 | 核对 BALROG 固定输入时 |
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
| [research/ 研究专题](research/README.md) | 论文所用各组实验的协议与记录、工程基础设施 | 推进研究、设计或核对实验时 |
| └ [方法设计](research/agent-sd-method.md) | idea 第 3 步：候选组件、筛选结果与当前方案 | 设计或评测方法时 |
| └ [原因分析](research/agent-sd-cause-analysis.md) | 论文 2.3 / 2.4：图像改变输出构成、累积历史让草稿退化 | 写论文或设计方法时 |
| └ [BALROG 去图对照](research/balrog-image-ablation.md) | 论文图 1 的实验 | 解释图 1 时 |
| └ [多模态 SD 迁移](research/multimodal-agent-transfer.md)、[跨轮 KV 缓存](research/cross-turn-cache.md)、[Sokoban 图像 Agent](research/sokoban-agent-experiment.md) | 论文图 2 的实验 | 解释图 2 时 |
| [surveys/ 文献调研](surveys/README.md) | 外部研究现状与相关工作；当前为[多模态 Agent 投机解码调研](surveys/multimodal-agent-speculative-decoding.md) | 确定课题方向、查找相关工作时 |
| [writing/ 论文写作](writing/README.md) | [论文写作硬性规则](writing/paper-writing-rules.md)、[作图规范](writing/figure-guidelines.md)、[AI 实验论文架构与写作风格参考](writing/ai-paper-structure-and-style-guide.md) | 起草或修改论文、作图时 |

## 常用入口

| 项目 | 入口 |
| --- | --- |
| 环境与版本 | [环境说明](../envs/README.md)、[模型清单](../models/manifest.json)、[代码清单](../third_party/manifest.json) |
| 解码与 trace 协议 | [公共 API 和指标](../sdbench/README.md)、[持久 worker](research/persistent-worker-client.md) |
| 长任务启动 | [launch_job.sh 与运行约定](../scripts/README.md#运行与导入约定)；规则见 [AGENTS.md](../AGENTS.md) 第 5–6 节 |
| 结果与日志 | [产物索引](../outputs/README.md)；[2026-11-06 论文导向产物整理记录](../outputs/logs/index/20261106-130223-paper-focused-cleanup/README.md) |

## 文档组织

本目录根层只维护本索引，专题内容按用途归入以下子目录：

- [writing/](writing/README.md)：论文写作规则、作图规范与写作风格参考。
- [surveys/](surveys/README.md)：文献调研，一个研究主题一个文件。
- [research/](research/README.md)：实验专题，一个研究主题一个文件。

新增内容优先补入已有同主题文档；需要独立文档时放入对应分类，并同步更新该目录 README 与本索引。阶段性进展写入对应专题文档，本页“当前状态”只保留当前有效的一句话摘要，过时的摘要直接删除。移动文档时，在所属分类的 README 记录旧路径与新入口。
