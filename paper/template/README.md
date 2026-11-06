# AI Paper LaTeX Template（人工智能领域论文写作模板）

一个面向**人工智能领域**论文写作的、可直接编译复用的 LaTeX 模板。基于一篇已发表的
ACL 双栏格式论文（*Beyond Simply Environment Scaling: Designing Effective
Environment Distributions for Multimodal Agent Learning*）整理提炼而成：
保留了其经过实战检验的章节结构、排版宏和写作技法，将论文特定的内容全部替换为
**中文写作指南注释 + 英文占位符**。

## 目录结构

```
template/
├── main.tex          # 主模板(核心):章节骨架 + 写作指南 + 可复用宏
├── custom.bib        # 参考文献骨架:条目模板 + 命名规范
├── acl.sty           # ACL 双栏样式(原论文同款,已含)
├── acl_natbib.bst    # 著者-年份参考文献样式(原论文同款,已含)
└── figures/          # 放置你的图表文件
```

## 快速开始(三步)

1. **替换标题与作者**：搜 `<YOUR TITLE>`、`<First Author>` 等占位符；
2. **写作**：按 `main.tex` 每小节的【写作指南】注释逐节填充。
   占位符一律是 `<...>` 形式，全文搜索即可定位未完成部分；
3. **编译**：

   ```bash
   pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```

   Overleaf 用户：上传整个 `template/` 目录，编译引擎选 **pdfLaTeX**，
   确认主文档为 `main.tex` 即可。

> 模板默认使用 `mwe` 包的内置示例图（`example-image-a/b/c/golden`），
> 因此**不放入任何图片也能编译成功**，方便先写文字再补图。

## 写作流程建议

AI 论文推荐的写作顺序（模板章节即按此设计）：

1. **Experiments 先行**：先把实验表和结果数字做出来（Table 骨架、指标、
   基线、消融），正文所有结论都从表格反推；
2. **Preliminaries 次之**：补上"发现问题"的证据（现象图、对照实验、
   错误分析），这是论文说服力的来源；
3. **方法两章**：每个方法 = 动机段 + 表示定义 + 目标函数/算法，
   公式用到的每个符号首次出现都要解释；
4. **引言最后写**：引言是全文的"路由器"，把摘要、发现、方法、结果串起来；
5. **投稿前清理**：删除所有 `\todo{}`、`\draftnote{}` 和【写作指南】注释。

## 内置可复用宏速查

| 宏 | 用途 | 示例 |
|---|---|---|
| `\methodA{}` / `\methodB{}` | 统一高亮自己方法的名称(修改定义处即可全文生效) | `\methodA{} achieves ...` |
| `\poschg{21.0}` / `\negchg{2.3}` | 表格里标注相对基线的涨/跌(绿/红小字) | `72.9 \poschg{31.2}` |
| `\acell{...}` `\hcell{...}` `\fcell{...}` | 单元格底色,分别突出方法A/方法B/完整方法 | 主结果大表 |
| `\rowcolor{gray!12}` | 行高亮(完整方法行) | 消融表 |
| `\todo{...}` / `\draftnote{...}` | 待办与给合作者的注释(红色/蓝色) | `\todo{补K=50实验}` |
| `\textcolor{myred}{...}` `\textcolor{myblue}{...}` | 正文中给两个评估维度/方法上色 | `\textcolor{myred}{\textbf{diversity}}` |

表格排版要点（已内置为模板）：
- 双栏页面内用 `table` 单栏宽度；宽表用 `table*` 横跨双栏；
- 大表自动缩放：`\resizebox{\textwidth}{!}{ \begin{tabular}... }`；
- 表注必须解释**所有**缩写（`ST`、`MT`、`Rel.`、`ID`、`OOD`…）。

## 章节结构与写作指南索引

| 章节 | 作用 | 指南位置 |
|---|---|---|
| Abstract | 四句式:背景→发现→方法→结果 | `main.tex` 摘要处 |
| 1. Introduction | 五段式:背景→问题→研究问题→方法(1)(2)→结果 | `\section{Introduction}` |
| 2. Preliminaries | 3~4 个诊断实验,收敛到研究问题 | `\section{Preliminaries}` |
| 3/4. Method | 每章:动机→表示→目标函数;中间放双栏总览图 | `\section{Method for ...}` |
| 5. Experiments | Setup / 主结果(每方法一段) / 消融 | `\section{Experiments}` |
| 6. Related Works | 3~5 主题聚类,每段"做法+批评+引回本文" | `\section{Related Works}` |
| 7. Conclusion | 反向摘要 3~4 句 | `\section{Conclusion}` |
| Limitations / Ethics | 各 3~4 条,ACL 强制要求 | `\section*{...}` |
| 附录 | 相关工作/实验细节/方法细节/更多结果/Prompt | `\appendix` 起 |

## 常见问题

**投别的会?** 模板基于 ACL 双栏样式（`acl.sty`）。简历：
| 目标 | 做法 |
|---|---|
| ACL 系(ACL/EMNLP/NAACL/COLING) | 直接用,切换 `review`:匿名投稿 / `final`:正式版 / `preprint`:带页码版本 |
| arXiv 初稿 | 保持 `preprint` 即可 |
| ICML/NeurIPS/ICLR | 换对应的官方 `.sty`(如 `icml2026.sty`),正文章节骨架通用 |
| 数字式引用(如 ACM) | 换 `\bibliographystyle{...numeric...}` 及对应 `.bst`,引用命令 `\citep/\citet` 兼容 natbib |

**附录里的跨页长表怎么排版?** 模板附录已给出路径:
`\clearpage\onecolumn` → `longtable`（记得写全 `endfirsthead/endhead/endfoot/endlastfoot`
四段）→ `\clearpage\twocolumn` 恢复双栏。参见正文 `\section{Details of \methodB{}}`
处的注释。

**没有 LaTeX 环境?** 直接上传 Overleaf;或安装 TeX Live 2025+ / MiKTeX。

## 从原论文中提炼的最佳实践清单

整理时从原论文归纳出的、可迁移到其他 AI 论文的写作技法：

1. **用对照实验证明"问题存在"**：视觉→文本的受控对照,把"多模态负迁移更严重"
   这样的论断做成 1 张小表(正文) + 完整转移矩阵(附录);
2. **核心数字只报一次,报在最显眼处**：摘要和引言末尾各出现一次
   "143.2% average relative gain",实验章不再重复;
3. **Takeaway 化分析**：Preliminaries 每小节结尾一句话结论,审稿人直接可用;
4. **chapter 高度结构化**：方法名全称+缩写首次出现给足,之后用 `\methodA`
   统一引用;正文只放核心公式,推导和配置进附录;
5. **消融与主结果同构**：主结果按方法分段(Effect of X.),消融按组件分段,
   一一对应;
6. **AI 使用声明要具体**：明确区分"标注用 LLM、写作润色用 LLM、结果未变"三类。

## 本项目归档入口（2026-11-06）

用户指定的论文写作模板，供本项目后续起草使用。本目录保留压缩包中的 LaTeX 正文骨架、参考文献、ACL 样式及示例 PDF；当前没有子目录。上文是随附件提供的模板说明，以下为本项目增加的文件导航。

| 文件 | 用途 |
| --- | --- |
| [main.tex](main.tex) | LaTeX 主文件，包含章节骨架、中文写作注释和英文占位符 |
| [custom.bib](custom.bib) | 参考文献条目骨架 |
| [acl.sty](acl.sty)、[acl_natbib.bst](acl_natbib.bst) | 随附件提供的版式和参考文献样式 |
| [main.pdf](main.pdf) | 附件自带的示例 PDF，便于查看模板版式 |
| [写作模板.zip](写作模板.zip) | 用户提供的原始压缩包，逐字节保留 |
| [import-manifest.json](import-manifest.json) | 附件来源、导入时间、原始文件大小与 SHA-256 |

本次只归档模板，尚未将项目内容写入正文，也未重新编译；`main.pdf` 为附件原有文件。`main.tex`、`custom.bib`、两份样式及 PDF 与原压缩包一致；本 README 仅追加本节，原说明仍保留。

论文材料总入口为 [paper/README.md](../README.md)，定稿图放在 [paper/figures/](../figures/README.md)，具体统计及来源见 [paper/data/](../data/README.md)。上文目录示意中的 `figures/` 是模板建议位置，附件不含此目录；本项目现有论文图统一放在 `paper/figures/`，从本目录引用时使用 `../figures/`。新增模板配套文件放在本目录并登记，项目图表和实验数据继续分别归入现有 `figures/`、`data/`。
