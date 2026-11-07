# 作图规范

本项目所有统计图(论文用图与实验分析图)的统一要求,由用户于 2026-11-07 规定。新建或修改作图脚本、重绘图表、向 [paper/figures/](../../paper/figures/README.md) 收录图片之前查阅本页。

样式只在 [scripts/common/figures.py](../../scripts/common/figures.py) 中定义,作图脚本不得各自设置字体、字号或导出格式。论文用图统一由 [scripts/paper/plot_paper_figures.py](../../scripts/paper/plot_paper_figures.py) 重绘并做自动检查。

## 1. 字体统一，字号按文字用途统一

- 所有文字统一使用 **DejaVu Serif、常规字重**，数学符号使用配套的 `dejavuserif` 字体集。同一文字用途在所有图中保持相同字号，按论文印刷尺寸执行下表：

  | 文字用途 | 代码配置键 | 字号 |
  | --- | --- | --- |
  | 子图标题 | `panel_title` | 8 pt |
  | 坐标轴标题 | `axis_title` | 7.5 pt |
  | 坐标刻度 | `tick` | 7 pt |
  | 图例 | `legend` | 7 pt |
  | 图内数值与注释 | `annotation` | 6.5 pt |

- 字体依据:用户于 2026-11-07 指定,所有作图字体效仿写作范例 [Beyond Simply Environment Scaling](../../refs/papers/writing-reference/2608.03571v2-beyond-simply-environment-scaling.pdf) 的 Figure 3(第 3 页)。经 `pdffonts` 核实,该图的图内文字为 DejaVu Serif,正文为 Times 类字体 NimbusRomNo9L。该图各处字号不一:按字形高度换算,图标题约 10.2 pt、轴标题约 8.9 pt、刻度约 8.2 pt、图例约 7.5 pt。本项目参考其字体与文字层级，实际字号统一采用上表，不直接复制参考图中的字号。
- 不加粗,也不为个别文字单独放大或缩小。作图代码调用 `apply_style()`,文字调用中不得传入 `fontsize`、`fontweight` 或 `fontfamily`。
- 字号指论文印刷尺寸。为此,图按实际排版宽度绘制,LaTeX 插入时不再缩放:

  | 排版位置 | LaTeX 宽度 | 绘图宽度 | 常量 |
  | --- | --- | --- | --- |
  | 单栏 `figure` | `\columnwidth` | 7.7 cm(3.03 in) | `SINGLE_COLUMN` |
  | 通栏 `figure*` | `\textwidth` | 16.0 cm(6.30 in) | `DOUBLE_COLUMN` |

  宽度来自用户指定的 ACL 模板:A4 纸,2.5 cm 页边距,栏间距 0.6 cm,见 [acl.sty](../../paper/template/acl.sty)。高度按内容确定。
- 字体与分级字号的唯一配置入口为 `figures.py` 中的 `FONT_FAMILY` 和 `FONT_SIZES`。调整时同步更新本表，再重绘全部论文用图并检查重叠、裁切和排版宽度；单张图不得自行覆盖字号。

## 2. 布局紧凑,四周不留多余空白

- 使用约束布局(`apply_style()` 默认开启,间距已调小),不要用 `subplots_adjust` 手工留边。
- 导出时裁剪到实际内容,只保留 0.01 in 边距(`save_figure()`)。
- 图例和注释放在数据之间的空白处,或放在本来就会空出的位置。图内不写叙述性的副标题、脚注或样本数说明,这些内容放进图注。
- 标签放不下时,优先缩短标签文字或调整各子图的宽度比例,不要缩小字号。

## 3. 导出格式:只要 PDF 和 PNG

- 每张图导出 **PDF**(矢量,供排版)和 **PNG**(300 dpi,预览),**不导出 SVG**。统一使用 `save_figure(fig, stem)`。
- PDF 嵌入 TrueType 字体(`pdf.fonttype: 42`)。
- 2026-11-07 之前各运行目录中的 SVG 属于历史产物,按 [AGENTS.md](../../AGENTS.md) 第 3 节保留,不删除;`paper/figures/` 不再收录 SVG。

## 4. 多子图:子图标题放在子图底部

- 每个子图的标题都放在**该子图下方**,位于刻度和坐标轴标签之下,水平居中;同一行子图的标题对齐在同一基线上。
- 标题以 `(a)`、`(b)`、`(c)` 编号,按从左到右、从上到下排列。不要用 `ax.set_title(...)`。
- 绘图完成后调用 `panel_titles_below(fig, axes, titles)`。标题会参与约束布局,不会与下一行子图重叠。
- 只有一个子图的图不受本条约束。

## 5. 坐标轴标题:每个数值轴都要有

- 每个显示数值刻度的坐标轴都必须有标题,写明所表示的量和单位,例如 `Accepted length (tokens)`、`Share of tokens (%)`。不能只写 `%` 这样的单位。双纵轴图的两侧都要有标题。
- 多子图中,每个子图的纵轴都要单独写标题,即使与相邻子图相同。
- 标题不能长于对应的坐标轴。放不下时,先精简措辞:子图标题或图例已经说明的部分可以省略,例如散点图写 `With image (tokens)`。仍然放不下时改为两行,不要缩小字号。
- 例外:分类横轴的刻度标签本身就是类别名时,可以不写横轴标题。边缘直方图等附属小轴可以用旁边的文字说明刻度,例如图 1 的 `Task counts`。

## 6. 示例与自动检查

```python
from scripts.common.figures import (DOUBLE_COLUMN, apply_style, check_axis_titles, check_no_text_overlap,
                                    check_text_style, panel_titles_below, save_figure)

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.0))
...  # 绘图;文字调用中不传 fontsize/fontweight
panel_titles_below(fig, axes, ['(a) ...', '(b) ...'])
check_text_style(fig)       # 每段可见文字的字体、字号、字重都与统一样式一致
check_no_text_overlap(fig)  # 刻度、标签、图例、注释、标题两两不重叠
check_axis_titles(fig)      # 有刻度的纵轴都有标题,且标题不长于坐标轴
save_figure(fig, out / 'figN-name')
```

`plot_paper_figures.py` 还会检查以下几项:

- 绘图数据与 `paper/data/` 中已验收的副本完全一致;
- 每个 PDF 的宽度与排版宽度相差不超过 1 pt;
- 输出目录中只有 PDF 和 PNG。

全部通过后,才更新 `paper/figures/`。

## 7. 现有图的合规情况(2026-11-07)

以下记录为统一 7 pt 阶段的历史重绘记录，不代表新的分级字号已验收。2026-11-07 本规范已同步代码中的 `FONT_SIZES` 分级规则；新版图的验收以对应重绘运行的汇总为准。历史版本来自正式运行 [20261107-134415-paper-figures-unified-style-98c81a](../../outputs/experiments/formal/paper-figures/20261107-134415-paper-figures-unified-style-98c81a/README.md)。首次统一重绘为 [20261107-132319-paper-figures-unified-style-222432](../../outputs/experiments/formal/paper-figures/20261107-132319-paper-figures-unified-style-222432/README.md),之后按用户要求调整了图 3 的间距和纵轴范围,补齐坐标轴标题,并把字体由 DejaVu Sans 改为 DejaVu Serif:

| 图 | 宽度 | 子图 | 变化(数据不变) |
| --- | --- | --- | --- |
| 图 1 | 通栏 | 2 | 由 14.4 in 宽、10.5–13 pt 改为通栏 7 pt;图例移到 (a) 上方;边缘直方图随子图 (b) 定位;(b) 坐标轴标题精简为 `With image (tokens)` / `Text only (tokens)` |
| 图 2 | 通栏 | 1 | 由 8.2 in 宽、9–10.5 pt 改为通栏 7 pt;右轴补画轴线,右轴标题精简为 `Length change (tokens/cycle)` |
| 图 3 | 单栏 | 2 | 由 1×2 改为 2×1,以适应单栏宽度;标题移到子图下方;(b) 纵轴为 50–100%;纵轴标题由 `%` 改为 `Share of tokens (%)` / `Predicted by draft (%)`,各分两行 |
| 图 4 | 通栏 | 3 | 标题移到子图下方;窗口柱的刻度标签简化为 `4k`/`2k`(子图标题已注明 window);三个子图均有纵轴标题 `Accepted length (tokens)` |

同日早些时候的 [20261107-131127-fig3-fig4-panel-titles-below-908d4d](../../outputs/experiments/formal/agent-sd-cause-analysis/20261107-131127-fig3-fig4-panel-titles-below-908d4d/README.md) 只调整了标题位置,尚未统一字号,已被上述运行取代。

`scripts/` 中其他历史分析脚本生成的图(实验二进度曲线的各个早期版本、实验一差距诊断等)不在论文中使用,目前只去掉了 SVG 导出,并把顶部的子图标题移到底部。字体和画幅仍是原样。今后重新运行或复用这些脚本时,应按本规范改用 `apply_style()` 和 `save_figure()`。

## 8. 自查清单

- [ ] 脚本调用 `apply_style()`,文字调用中没有 `fontsize`、`fontweight`;`check_text_style` 通过。
- [ ] 图按 `SINGLE_COLUMN` 或 `DOUBLE_COLUMN` 绘制,LaTeX 用对应的 `\columnwidth` 或 `\textwidth` 插入。
- [ ] 四周没有多余空白,文字之间没有重叠;`check_no_text_overlap` 通过。
- [ ] 多子图的标题都在对应子图下方,同一行对齐。
- [ ] 每个数值坐标轴都有写明量和单位的标题,且不长于坐标轴;`check_axis_titles` 通过。
- [ ] 只导出了 `.pdf` 和 `.png`;运行目录中 `figures/README.md` 的说明与实际文件一致。

## 分级字号重绘验收（2026-11-07）

论文图 1–4 已按上述分级字号重新生成，数据一致性、文字样式、文字重叠及排版宽度检查通过：[重绘记录](../../outputs/experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/summary.json)。当前正文 PDF 已重新编译为 2 页，图 3、图 4 页面检查无裁切或重叠。

同日按用户要求把图 3 的 (a)(b) 两个子图合并为一个双纵轴图：柱子为输出 token 占比，对应左轴 `Share of tokens (%)`；菱形点为被草稿预测的比例，对应右轴 `Predicted by draft (%)`。左轴取 0–100%；右轴随后按用户要求改为 50–100%，每 10 个百分点一个刻度，两轴都是 5 格，网格线同时适用于两轴，"Novel" 的菱形点落在柱子内；菱形点不连线，因为三个来源类别没有先后顺序。图高由 2.57 in 降为 1.9 in，数据不变。
