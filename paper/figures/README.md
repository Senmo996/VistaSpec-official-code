# figures —— 论文用图

`figN-<内容>.{pdf,png}`：PDF 是按排版宽度绘制的矢量版，用于 LaTeX 排版（图 1、图 3 用 `\columnwidth`，图 2、图 4 用 `\textwidth`）；PNG 用于预览。不收录 SVG。全部文件由 [scripts/paper/plot_paper_figures.py](../../scripts/paper/plot_paper_figures.py) 按[作图规范](../../docs/writing/figure-guidelines.md)统一重绘，当前版本来自 [20261107-140256-paper-figures-unified-style-132153](../../outputs/experiments/formal/paper-figures/20261107-140256-paper-figures-unified-style-132153/README.md)；数据来源和关键数字在 [../README.md](../README.md) 登记。没有子目录。

2026-11-07 移除了 `fig1`–`fig4` 的 `.svg` 副本（可从 git 提交 `93e419b` 找回），原始绘图运行目录中的 SVG 保留。

2026-11-07：图 3 增大 (a)/(b) 的上下间距，(b) 纵轴改为 50–100%，每 10 个百分点一个刻度；数据不变。论文预览已重新编译。

2026-11-07：按作图规范第 5 条补齐坐标轴标题。图 3 纵轴由 `%` 改为 `Share of tokens (%)` / `Predicted by draft (%)`，图 4 (b)(c) 加上 `Accepted length (tokens)`，图 1 (b) 与图 2 右轴的过长标题已精简；当前版本来自 [20261107-135627-paper-figures-unified-style-bcb155](../../outputs/experiments/formal/paper-figures/20261107-135627-paper-figures-unified-style-bcb155/README.md)，数据不变。

2026-11-07：图内字体由 DejaVu Sans 改为 DejaVu Serif，效仿写作范例 Figure 3；当时字号为统一的 7 pt（历史记录；现行规范已改为按文字用途分级，见作图规范），图 4 (c) 略加宽以分开末尾两个刻度标签。数据不变。

2026-11-07：图 3 的 (a)(b) 两个子图合并为一个双纵轴图，柱子为 token 占比（左轴），菱形点为被草稿预测的比例（右轴），两轴均为 0–100%；图高 2.57 in → 1.9 in，数据不变。来自 [20261107-140110-paper-figures-unified-style-3d5cb2](../../outputs/experiments/formal/paper-figures/20261107-140110-paper-figures-unified-style-3d5cb2/README.md)。

2026-11-07：按用户要求把图 3 右轴（被草稿预测的比例）改为 50–100%，每 10 个百分点一个刻度；左轴仍为 0–100%。"Novel" 的两个菱形点因此落在柱子内，标注仍清楚。数据不变，来自 [20261107-140256-paper-figures-unified-style-132153](../../outputs/experiments/formal/paper-figures/20261107-140256-paper-figures-unified-style-132153/README.md)。

2026-11-07：图 1 (a) 补充横轴标题 `Decoding method`，沿用统一字体和轴标题字号。数据与排版检查通过：[重绘记录](../../outputs/experiments/formal/paper-figures/20261107-140553-paper-figures-unified-style-02908c/summary.json)。

2026-11-07：图 4 (b)/(c) 补充横轴标题 `Context setting`，与 (a) 的 `Interaction turn` 对齐，三处底部子图标题另行对齐。[重绘检查](../../outputs/experiments/formal/paper-figures/20261107-141130-paper-figures-unified-style-58526b/summary.json)通过，论文预览同步重新编译。

2026-11-07 14:35：按用户要求把图 1 改为上下两个子图，按单栏宽度 `\columnwidth` 绘制，子图 (a) 在上、(b) 在下。为适应窄栏，(a) 不再标注 AR 柱上的两个“100”（虚线和纵轴标题已说明 AR＝100），右轴吞吐率上限由 35 提到 40 tokens/s，使折线不压住柱顶数字。绘图数据不变。重绘运行：[20261107-143529-paper-figures-unified-style-cbe6c6](../../outputs/experiments/formal/paper-figures/20261107-143529-paper-figures-unified-style-cbe6c6/README.md)；原横排版本仍可用 `render(..., layout='wide')` 生成。

2026-11-07 14:38：按用户要求拉伸图 1 子图 (b)，使其坐标框左右边界与子图 (a) 对齐。单栏版不再保持横纵等比例，对角线仍为 y = x；横排版仍保持等比例。数据不变。重绘运行：[20261107-143808-paper-figures-unified-style-a4b774](../../outputs/experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/README.md)。
