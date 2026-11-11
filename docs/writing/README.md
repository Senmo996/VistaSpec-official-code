# 论文写作参考

本目录保存论文结构、论证组织、语言风格及稿件修改方面的通用参考。按写作主题组织文件，当前没有子目录。具体领域的研究现状与相关工作梳理放入 [文献调研目录](../surveys/README.md)。

## 文档入口

| 文档 | 内容 | 查阅时机 |
| --- | --- | --- |
| [当前正文 PDF 与编译入口](../../paper/README.md#当前正文-pdf) | 已写第 2 节（2.1–2.4）及图 1–4 的双栏 PDF；可重复编译命令及检查记录 | 预览或更新论文排版时 |
| [用户指定的 ACL 双栏 LaTeX 模板](../../paper/template/README.md) | 主文件、参考文献骨架、ACL 样式、示例 PDF 和原始附件；归档于 `paper/template/` | 开始起草论文或查看排版模板时 |
| [论文写作硬性规则](paper-writing-rules.md) | 用户规定的强制要求：论文中不写 `95% CI [a, b]` 类区间表述、不使用 `\texttt`、尽量不用括号插入数字与补充说明；写作风格统一参照范例论文：结论式标题、“问题 → 设置 → 结果 → 结论 → 过渡”的段落顺序、短句与固定术语；自查方法与执行记录，编译时自动检查 | 起草、修改或编译论文之前 |
| [作图规范](figure-guidelines.md) | 所有统计图统一 DejaVu Serif 字体，字号按文字用途分级（子图标题 8 pt、轴标题 7.5 pt、刻度和图例 7 pt、数值注释 6.5 pt），效仿写作范例 Figure 3，按排版宽度绘制、紧凑布局、子图标题在底部、只导出 PDF/PNG；共用实现、自动检查与论文用图合规情况 | 新建或修改作图脚本、重绘或收录论文用图时 |
| [AI 实验论文的整体架构与写作风格参考](ai-paper-structure-and-style-guide.md) | 论证结构、章节职责、段落衔接、英文表达、降低防御性写作、图表安排、全文提纲和自查清单 | 起草论文、组织实验叙事或修改稿件时 |

## 阶段性汇报模板

[蓝白学术汇报模板](../../paper/presentations/README.md)：用户指定的可编辑 PowerPoint 模板，创建阶段性汇报 PPT 时使用，原始文件与导入校验一并归档。

## 用户指定的论文范例

- [Beyond Simply Environment Scaling（Kejian Zhu 等）](../../refs/papers/writing-reference/README.md)：本地 PDF 与来源信息；2026-11-07 指定为写作和作图参考。

## 新增内容

已有主题优先补充对应文档；独立的写作主题在本目录新增描述性文件名的文档，并同步更新本索引与 [项目文档索引](../README.md)。内容需要进一步分类时再建立子目录，并补充其 README。

## 路径迁移记录

下表中的旧路径相对于项目根目录，用于追溯历史引用。

| 原路径 | 归档入口 | 原因 |
| --- | --- | --- |
| `docs/ai-paper-structure-and-style-guide.md` | [ai-paper-structure-and-style-guide.md](ai-paper-structure-and-style-guide.md) | 按用途归入 `docs/writing/`，文档内容保持不变 |
