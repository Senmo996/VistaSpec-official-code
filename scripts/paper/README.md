# 论文编译工具

本目录保存论文 PDF 的编译与验收入口，目前无子目录。

- [build_preview.py](build_preview.py)：使用系统 pdfLaTeX 编译当前已写的第 2 节（2.1–2.4）及图 1–4，编译前检查写作规则和第 4 条风格规则中可自动检查的部分。入口为 [paper/draft-preview.tex](../../paper/draft-preview.tex)，正文和原模板分别保留。
- [plot_paper_figures.py](plot_paper_figures.py)：按[作图规范](../../docs/writing/figure-guidelines.md)从已验收的来源运行统一重绘论文图 1–7，检查绘图数据与 `paper/data/` 一致、PDF 宽度等于排版宽度、字体统一、同类文字字号统一且文字不重叠、无 SVG，全部通过后更新 `paper/figures/`。用法：`envs/qwen-msd/bin/python -B scripts/paper/plot_paper_figures.py [--run-type formal|smoke|debug]`，只有 formal 会更新 `paper/figures/`；运行归档于 `outputs/experiments/<run_type>/paper-figures/`，日志写入 `outputs/logs/other/<run_type>/`，不调用模型或占用 GPU。

在项目根目录执行 `python3 -B scripts/paper/build_preview.py`。依赖 Ubuntu 包 `texlive-latex-base`、`texlive-latex-recommended`、`texlive-fonts-recommended`、`poppler-utils`。编译运行按 `debug/paper-build` 独立归档，日志写入 `outputs/logs/other/debug/`，辅助文件写入对应 `outputs/tmp/debug/`；成功后更新 [当前草稿 PDF](../../paper/drafts/current-draft.pdf)。每次运行保留源文件校验和、实际命令、编译日志及 PDF，不调用模型或占用 GPU。编译前先按[论文写作硬性规则](../../docs/writing/paper-writing-rules.md)检查 `paper/draft-preview.tex` 与 `paper/drafts/*.tex`（注释行除外），发现 `95% CI [a, b]` 类区间或 `\texttt` 等等宽命令即失败退出；另把子图编号以外的全部括号列入 `summary.json` 的 `parentheticals_to_review`，供人工复核，不影响退出码。

新增论文编译或导出工具放在本目录，正文和图表继续放在 `paper/`，并更新本索引。
