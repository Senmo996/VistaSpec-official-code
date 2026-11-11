# drafts —— 论文正文草稿

按章节存放可直接粘进 [../template/main.tex](../template/main.tex) 的 LaTeX 正文草稿。所有草稿须遵循[论文写作硬性规则](../../docs/writing/paper-writing-rules.md)，包括第 4 条的范例论文写作风格（不写 `95% CI [a, b]` 类区间、不用 `\texttt`、尽量不用括号插入内容），编译时自动检查。每节的证据和数字来源在对应的研究文档里。

- [current-draft.pdf](current-draft.pdf)：第 2 节 Preliminaries（2.1–2.4）、第 3 节方法草稿、附录 A 证明及图 1–4 的 ACL 双栏预览，共 7 页，2026-11-09 10:08 编译。未包含模板占位正文。
- [method-3.tex](method-3.tex)：第 3 节方法草稿，方法暂名 ReTurn（宏 `\method` 定义在 `draft-preview.tex`，改名只改一处）。2026-11-09 改为形式化版本：记号与无损性（命题 1）、轮次感知上下文（命题 2、引理 1）、视觉历史校正器（命题 3 及误差界）、即插即用的适用条件与标定成本；校正器数字已换成正式合并校正器 4a8041。依据见 [docs/research/agent-sd-method.md](../../docs/research/agent-sd-method.md)；实验章节待正式验证完成后再写。注意 2.4 中“视觉依据 / 多模态历史管理”两个方向与当前方法的两个组件尚未对齐，待用户确认。
- [appendix-a-proofs.tex](appendix-a-proofs.tex)：附录 A，第 3 节命题 1–3 与引理 1 的证明，以及历史图像注意力质量随 n 凹增长的推导（只作为 log(1 + n) 的动机）。各陈述的前提与实验支撑见 [agent-sd-method.md 5.1 节](../../docs/research/agent-sd-method.md)。
- [preliminaries-2.1-2.2.tex](preliminaries-2.1-2.2.tex)：第 2 节开头的测试平台说明、2.1（通用草稿在 Agent 看到图像时收益降低，图 1）和 2.2（多模态专用草稿随交互推进退化，图 2）。数字见 [paper/README.md](../README.md) 和 `paper/data/fig1/`、`paper/data/fig2/`；方法与基准的参考文献引用待补。
- [preliminaries-2.3-2.4.tex](preliminaries-2.3-2.4.tex)：2.3（收益下降的两个瓶颈与草稿窗口干预）和 2.4（收束到研究问题）。证据见 [docs/research/agent-sd-cause-analysis.md](../../docs/research/agent-sd-cause-analysis.md)；引用的图 3、图 4 来自 [figures/](../figures/README.md)。

当前无子目录。新的章节草稿放在本目录，命名为 `<章节>-<内容>.tex`，并在此登记。

预览主文件为 [../draft-preview.tex](../draft-preview.tex)。从项目根目录执行 `python3 -B scripts/paper/build_preview.py`；依赖及产物说明见 [编译工具](../../scripts/paper/README.md)。每次编译独立归档，成功后更新本目录的 PDF；原始模板与示例 PDF 保留在 `template/`。
