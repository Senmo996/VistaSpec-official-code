# cause_analysis —— 投机解码收益下降的原因分析

对应论文 2.3 / 2.4：解释投机解码在多模态 Agent 中收益下降的原因。结论和每个数字的来源见 [docs/research/agent-sd-cause-analysis.md](../../docs/research/agent-sd-cause-analysis.md)。

本目录没有子目录，按文件名前缀区分：`run_` 是 GPU 实验入口，`analyze_` 是只读已有结果的 CPU 分析（零模型调用），`plot_` 生成论文用图，`runs.py` 负责运行目录、launcher 和索引登记。

## GPU 实验

- [run_draft_window.py](run_draft_window.py)：BALROG 草稿注意力窗口实验。使用实验二的完整历史冻结请求（Qwen2.5-VL-7B + HiViS，冷启动预填充），比较 AR、HiViS 原样、草稿只看开头 1024 + 最近 3072 或 1024 个位置。目标模型不变，输出必须与 AR 逐 token 一致。用法：`python3 -B scripts/cause_analysis/run_draft_window.py prepare --run-type smoke|formal`。
- [run_draft_window_sokoban.py](run_draft_window_sokoban.py)：同一设计在 Sokoban 上的复现（每张图 196 个视觉 token）。准备阶段把冻结输入写入运行目录，用法同上。

- [run_hidden_history_features.py](run_hidden_history_features.py)：实验 E6（[原因分析 2.3.7](../../docs/research/agent-sd-cause-analysis.md)）。草稿只读系统提示、最近 2 轮和当前轮时，比较“完整历史算出的目标特征”与“目标模型也只看这几轮时的特征”，强制喂入、不解码；请求很短，可用 `--device cpu` 在没有空闲 GPU 时运行，`--device cuda` 用单卡。formal f39b18 已完成（判定不是根因）。
- [run_root_cause_probes.py](run_root_cause_probes.py)：实验 E1、E2、E3、E5（[原因分析 2.3.7](../../docs/research/agent-sd-cause-analysis.md)），只在 CPU 上运行（FP32，与 E6 共用后端）。每条轨迹做一次目标预填充，按前缀切出各轮特征；E1 草稿注意力去向、E2 加回旧轮次的剂量–反应、E3 特征替换（A/S1/S2/灰图/去图）、E5 逐 token 翻转与间隔。`prepare --run-type smoke|formal --shards N --threads-per-shard N` 建运行目录并在 tmux 中启动，分片按 NUMA 节点绑核；结果写入 `results/root-cause.json`。解释器 `envs/qwen-msd`。

草稿窗口本身由 [sdbench/backends/hivis.py](../../sdbench/backends/hivis.py) 的 `window_draft_attention` 实现（worker 配置 `draft_attention_window`，默认关闭）。CPU 测试见 [tests/test_draft_window.py](../../tests/test_draft_window.py)。

## CPU 分析

[analyze_all.py](analyze_all.py) 一次运行下列全部分析并归档：`python3 -B scripts/cause_analysis/analyze_all.py prepare`。每个脚本也可以单独运行：`python -B <脚本> OUTPUT_JSON`。

| 脚本 | 内容 | 解释器 |
| --- | --- | --- |
| [analyze_token_sources.py](analyze_token_sources.py) | 去图对照中，按“从提示复制 / 复制自身 / 全新内容”统计草稿命中率，并计算构成差异能解释的比例 | `envs/gemma` |
| [analyze_visual_words.py](analyze_visual_words.py) | 去图对照中，带图时明显多出的用词 | `envs/gemma` |
| [analyze_image_turn_trend.py](analyze_image_turn_trend.py) | 去图对照中，接受长度随轮次的变化 | `python3` |
| [analyze_history_ablation.py](analyze_history_ablation.py) | 实验二 HiViS：完整历史与无历史下接受长度随轮次的变化 | `python3` |
| [analyze_late_token_sources.py](analyze_late_token_sources.py) | 实验二 HiViS：前期与后期各类 token 的占比和命中率 | `envs/qwen-msd` |
| [analyze_overhead.py](analyze_overhead.py) | 输出相同的前后期回复：加速比损失分解为接受长度与单周期开销 | `python3` |
| [analyze_draft_window.py](analyze_draft_window.py) | 草稿窗口运行：按任务配对的接受长度与加速比变化及 bootstrap 区间（参数为运行目录） | `python3` |
| [analyze_method_links.py](analyze_method_links.py) | 根因分析用的已有数据统计（论文 2.3.5、2.3.6）：最近 K 轮对输出 n-gram 的覆盖率、由草稿树记录归类的出错位置（无歧义可抄 / 旧轮次冲突等）、起草与验证开销、注意力质量与特征偏移；`prepare --run-type formal` 只读 formal 运行，`--run-type debug` 读 debug 诊断（合拢位置空洞、注意力与草稿准确率，供方法章节用）。不在 `analyze_all.py` 的列表里，单独运行 | `envs/qwen-msd` |
| [analyze_gemma_trajectory.py](analyze_gemma_trajectory.py) | 实验一 Gemma EAGLE-3/DFlash：BALROG 与 ALFWorld 轨迹上的接受率变化 | `python3` |

## 论文用图

- [plot_root_cause_figures.py](plot_root_cause_figures.py)：图 5（C1 根因链：回复文本来源、草稿对最近轮次的注意力、可抄位置的未命中率、加回旧轮次的剂量–反应）和图 6（C3 根因链：特征偏移随历史图像增长、只换特征的草稿 top-1、按偏移与间隔之比分档的翻转率）。参数为输出目录、`analyze_method_links.py` 的运行目录、`run_root_cause_probes.py` 的运行目录。


- [plot_cause_figures.py](plot_cause_figures.py)：由归档结果生成图 3（token 来源）和图 4（历史效应与草稿窗口），样式遵循[作图规范](../../docs/writing/figure-guidelines.md)；论文用图统一通过 [scripts/paper/plot_paper_figures.py](../paper/plot_paper_figures.py) 重绘。用法：`envs/qwen-msd/bin/python -B scripts/cause_analysis/plot_cause_figures.py 输出目录 分析运行 BALROG窗口运行 [Sokoban窗口运行]`。

新增的原因分析脚本放在本目录，并在此登记。
