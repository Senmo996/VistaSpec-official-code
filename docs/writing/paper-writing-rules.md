# 论文写作硬性规则

用户为本项目论文规定的要求,适用于论文中的所有内容:正文、图注、表格、脚注和附录。起草、修改或编译论文之前查阅本页。

本页规则优先于[通用写作风格参考](ai-paper-structure-and-style-guide.md)中的一般建议。作图要求见[作图规范](figure-guidelines.md)。编译入口 [build_preview.py](../../scripts/paper/build_preview.py) 会自动检查:违反第 1、2 条,或违反第 4 条中“不用段内小标题、小节标题不用问句”时编译失败;第 3 条只列出括号,供人工复核;第 4 条其余要求按第 5 节人工自查。

## 1. 不写置信区间的方括号表述(2026-11-07,强制)

- **永远不要**在论文中写出 `95% CI [−22.3, −14.5]` 这类表述,包括以下各种变体:
  - 在数字后括注 `95\% CI $[a, b]$`;
  - 单独写 `CI $[a, b]$`;
  - 在点估计后附 `[a, b]` 形式的区间。
- 正文只报告点估计,例如 "falls by 18.5%"。需要说明结果稳健时,用文字描述一致性或覆盖范围,例如 "with all 39 tasks improving"。在图中可以用误差棒表示不确定性。
- 区间仍照常计算并归档,保存在运行目录的 `summary.json` 和 `paper/data/`,以及项目文档(如 [paper/README.md](../../paper/README.md))中,供核对数字。项目文档不是论文,不受本条约束。

## 2. 不使用 `\texttt`(2026-11-07,强制)

- 论文中不使用 `\texttt{...}`,也不改用其他等宽字体命令(`\tt`、`\verb`、`verbatim` 环境等)替代。
- 引用模型生成的词语或 token 时,用 LaTeX 英文引号:``` ``image'' ```、``` ``triangle'' ```。术语首次出现时如需强调,用 `\emph{...}`。
- 用户提供的模板 [paper/template/main.tex](../../paper/template/main.tex) 中,作者邮箱占位符使用了 `\texttt`。该文件作为原始附件保持归档原样,不做修改;填写作者信息时不要沿用 `\texttt`。

## 3. 尽量不用括号插入内容(2026-11-07,除特殊需要外遵守)

- 不要把数字、对比、计数或补充说明塞进句中括号。例如 ``` ``image'' (1{,}685 vs.\ 0 occurrences) ```、`(48\% for EAGLE-3, 47\% for DFlash)`、`(82\% early)`、`(about 14k input tokens)` 都应避免。
- 改写成完整的句子或从句,例如:
  - "The word ``image'' appears 1,685 times with images and never without them";
  - "accounts for about half of the gap: 48% for EAGLE-3 and 47% for DFlash";
  - "compared with 82% early";
  - "On late turns, whose inputs reach about 14k tokens, …"。
- 图表和章节引用尽量融入句子,例如 "as Figure 3b shows"、"the replay of Section 2.1"。术语定义写成 "which we call the *4k window*",不写成 "(*4k window*)"。
- **特殊需要**时可以保留括号:
  - 图注中的子图编号 (a)、(b,c);
  - 句子无法自然容纳的图表引用;
  - 首次出现缩写时的全称或简称;
  - 公式编号和文献引用格式本身带有的括号。

  拿不准时优先改写。

## 4. 写作风格统一参照范例论文(2026-11-07,强制)

用户指定的范例为 [Beyond Simply Environment Scaling](../../refs/papers/writing-reference/README.md),重点参照其第 2 节 Preliminaries。全文各章节都按下列要求写,已写章节修改时同步改正。英文措辞自行组织,不照抄范例句子。

**标题与章节结构**

- 节和小节标题写成**结论陈述**,不用问句。例如范例的 "Multimodal Environments Are More Prone to Negative Transfer";本项目写成 "Multimodal Drafters Also Degrade over Agent Trajectories" 这类。收束小节可用 "From X to Y" 的形式。
- 诊断类章节开头用一段交代共同的测试平台:模型、任务、对比方法和主要指标,并说明随后各小节依次检验什么。其余设置细节放到附录。
- 正文不使用 `\paragraph{...}` 等段内小标题。一个小节有多项发现时,先用一句话概括发现数量,再用 "The first is ... The second is ..." 或 "First, ... Second, ..." 依次展开。

**每个诊断小节的推理顺序**

1. **问题**:用一句问题或 "To study / To determine whether ..." 引出本节要回答什么。
2. **设置**:说明改变了什么、固定了什么,让读者知道比较是否可控。
3. **结果**:用 "As shown in Figure N, ..." 引出,只给支撑结论的一到三个关键数字,同类数字写成 "from A to B" 成对给出。
4. **结论**:用 "This indicates / suggests that ..." 说明结果意味着什么。只有受控干预的结果才用 "shows"。
5. **过渡**:最后一句说明下一步要检验什么,或为何转入下一小节。

**句子与用词**

- 一句只讲一件事,句子短而平实;设计和实验操作用 "we" 的主动语态。
- 不用 "novel"、"significant"、"remarkable"、"dramatically" 等修饰性评价词,用数字和条件说明强弱。
- 术语全文固定:target model、drafter、turn、speculative cycle、accepted length、acceptance rate、decode speedup、autoregressive decoding。首次出现时定义,之后不换说法。
- 结论范围写进结论句本身,例如 "on BALROG turns where both conditions end normally";不在后文追加免责声明。

**收束小节**

- 先用一句话总结前面的初步实验:关键不只是 X,而是 Y。
- 再给出加粗的研究问题,并列出方法将沿着的两个维度。
- 最后一句指向后续章节。

**图注**

- 首句说明图展示什么。之后只补读图必需的信息:坐标含义、条件、子图分工、误差棒含义。
- 不在图注中重复正文结论,也不写统计实现细节,例如随机种子、重采样次数。这些内容放在附录或项目文档。

## 5. 自查

第 1、2 条及第 4 条中的标题和小标题要求:在项目根目录执行以下命令,应当没有任何输出(`paper/template/` 不在检查范围内):

```bash
grep -nP '\\texttt|\\tt\b|\\verb|\\begin\{verbatim\}|\bCI\b|\[\s*\$?[-+−]?\s*\d+(\.\d+)?\s*,\s*\$?[-+−]?\s*\d' paper/draft-preview.tex paper/drafts/*.tex
grep -nP '^[^%]*(\\paragraph\{|\\(sub)*section\*?\{[^}]*\?\})' paper/drafts/*.tex
```

第 3 条:每次编译后,打开该次编译运行的 `summary.json`,查看 `parentheticals_to_review` 字段。它列出草稿中除子图编号外的全部括号,每一处都应属于上面的"特殊需要",否则改写。

第 4 条其余要求:每写完或改完一节,逐个小节核对“问题 → 设置 → 结果 → 结论 → 过渡”是否齐全,每个结果句是否只给关键数字,术语是否与第 4 条列出的固定说法一致,图注是否只有读图必需的信息。

## 6. 执行记录

- 2026-11-07:按第 1、2 条修改 [preliminaries-2.3-2.4.tex](../../paper/drafts/preliminaries-2.3-2.4.tex):
  - 删去正文中的 3 处 `95% CI [a, b]`(第 2.3 节历史长度、4k 窗口与去掉历史图片三处);
  - 5 处 `\texttt` 改为 ``` ``…'' ```。

  被删去的区间仍可在 [docs/research/agent-sd-cause-analysis.md](../research/agent-sd-cause-analysis.md) 和 `paper/data/fig4/` 中查到。
- 2026-11-07:按第 3 条改写同一文件。正文和图注中原有 18 处括号,除子图编号外全部改写为句子成分,数字与结论不变。改写后 `parentheticals_to_review` 为空。见编译记录 [20261107-133424-paper-draft-preview-799fe7](../../outputs/experiments/debug/paper-build/20261107-133424-paper-draft-preview-799fe7/summary.json)。
- 2026-11-07:新增第 4 条写作风格。按该条新写 [preliminaries-2.1-2.2.tex](../../paper/drafts/preliminaries-2.1-2.2.tex),并改写 [preliminaries-2.3-2.4.tex](../../paper/drafts/preliminaries-2.3-2.4.tex):
  - 去掉 4 个 `\paragraph` 小标题,2.3 标题由问句改为结论陈述,每段补齐问题、设置、结果、结论和过渡;
  - 2.4 改为“先总结、再给研究问题、再列两个维度、最后指向后续章节”的顺序;
  - 图 3、图 4 图注删去重复正文结论的句子。全部数字不变。

  编译记录 [20261107-142425-paper-draft-preview-f8ae69](../../outputs/experiments/debug/paper-build/20261107-142425-paper-draft-preview-f8ae69/summary.json):写作与风格检查通过,待复核括号为空。
