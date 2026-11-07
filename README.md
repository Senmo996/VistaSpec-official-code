# Multimodal Agent Speculative Decoding

研究 token 级投机解码在长程多模态 Agent 任务中加速收益下降的现象、原因和对策，面向一篇论文。研究构想见根目录 `idea.jpg`，分三步：

1. **证明问题存在**：通用投机解码 EAGLE-3、DFlash 在同一任务去图后收益更高；多模态专用方法 HiViS 在 Agent 轨迹中接受率随任务推进下降。已完成，对应论文图 1、图 2。
2. **找出原因**：图像改变了输出构成；不断累积的多模态历史让草稿退化。已完成，对应论文图 3、图 4。第 2 节 Preliminaries 的 2.1–2.4 已写完。
3. **针对原因设计方法**：尚未开始。

| 实验 | 模型与方法 | 数据 |
| --- | --- | --- |
| 图 1 去图对照 | Gemma 4 12B + AR / EAGLE-3 / DFlash | BALROG 固定 100 题的 1051 轮冻结请求，带图与去图各测一次 |
| 图 2 接受率随任务进度变化 | Qwen2.5-VL-7B + AR / HiViS | BALROG、Sokoban、ScienceQA、AI2D 各 100 题 |
| 图 3、图 4 原因分析 | 复用上述数据，另加草稿窗口和去历史图片干预 | BALROG、Sokoban |

图、数据、正文与 PDF 见 [paper/](paper/README.md)；原因分析的完整证据见 [docs/research/agent-sd-cause-analysis.md](docs/research/agent-sd-cause-analysis.md)。

## 项目入口

- [paper/](paper/README.md)：LaTeX 写作模板、论文图 1–4、图中数字的数据与验收、正文草稿；写论文从这里开始。
- [docs/](docs/README.md)：研究专题、写作与作图规范、文献调研；先读这里。
- [sdbench/](sdbench/README.md)：统一请求、worker、解码后端和 Agent 控制器。
- [scripts/](scripts/README.md)、[configs/](configs/README.md)、[tests/](tests/README.md)：运行与分析入口、历史配置与检查。
- [models/](models/README.md)、[third_party/](third_party/README.md)、[envs/](envs/README.md)：资源版本与本地恢复位置。
- [repro/](repro/README.md)：BALROG 固定协议、初态、依赖锁和上游补丁。
- [outputs/](outputs/README.md)：本地运行索引；结果按 formal/smoke/debug 独立保存。
- [refs/](refs/README.md)：参考文献来源清单。

依赖项目和模型遵循各自上游许可与访问条款。仓库不包含其模型权重或第三方 Git 工作树。实验协作、归档与统计规则见 [AGENTS.md](AGENTS.md)。
