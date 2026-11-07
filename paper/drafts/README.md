# drafts —— 论文正文草稿

按章节存放可直接粘进 [../template/main.tex](../template/main.tex) 的 LaTeX 正文草稿。所有草稿须遵循[论文写作硬性规则](../../docs/writing/paper-writing-rules.md)，包括第 4 条的范例论文写作风格（不写 `95% CI [a, b]` 类区间、不用 `\texttt`、尽量不用括号插入内容），编译时自动检查。每节的证据和数字来源在对应的研究文档里。

- [current-draft.pdf](current-draft.pdf)：第 2 节 Preliminaries（2.1–2.4）及图 1–4 的 ACL 双栏预览，共 4 页，2026-11-07 14:24 编译。未包含模板占位正文。
- [preliminaries-2.1-2.2.tex](preliminaries-2.1-2.2.tex)：第 2 节开头的测试平台说明、2.1（通用草稿在 Agent 看到图像时收益降低，图 1）和 2.2（多模态专用草稿随交互推进退化，图 2）。数字见 [paper/README.md](../README.md) 和 `paper/data/fig1/`、`paper/data/fig2/`；方法与基准的参考文献引用待补。
- [preliminaries-2.3-2.4.tex](preliminaries-2.3-2.4.tex)：2.3（收益下降的两个瓶颈与草稿窗口干预）和 2.4（收束到研究问题）。证据见 [docs/research/agent-sd-cause-analysis.md](../../docs/research/agent-sd-cause-analysis.md)；引用的图 3、图 4 来自 [figures/](../figures/README.md)。

当前无子目录。新的章节草稿放在本目录，命名为 `<章节>-<内容>.tex`，并在此登记。

预览主文件为 [../draft-preview.tex](../draft-preview.tex)。从项目根目录执行 `python3 -B scripts/paper/build_preview.py`；依赖及产物说明见 [编译工具](../../scripts/paper/README.md)。每次编译独立归档，成功后更新本目录的 PDF；原始模板与示例 PDF 保留在 `template/`。
