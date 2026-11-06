# cause_analysis —— 投机解码收益下降的原因分析

对应论文 2.3/2.4 节：解释投机解码在多模态 Agent 中收益下降的原因。实验与结论汇总见 [docs/research/agent-sd-cause-analysis.md](../../docs/research/agent-sd-cause-analysis.md)。

本目录没有子目录，按文件名区分：`run_` 是 GPU 实验入口，`analyze_` 是只读已有结果的 CPU 分析，`runs.py` 负责运行目录、launcher 和索引登记。

- [run_draft_window.py](run_draft_window.py)：草稿注意力窗口实验。用实验二 BALROG 完整历史的冻结请求，只让 HiViS 草稿看开头 1024 个和最近 3072/1024 个位置，目标模型不变，检验后期接受率能否恢复。用法：`python3 -B scripts/cause_analysis/run_draft_window.py prepare --run-type smoke|formal`。
- [runs.py](runs.py)：本主题的运行归档辅助函数。

新增的原因分析脚本放在本目录，并在此登记。
