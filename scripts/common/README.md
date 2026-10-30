# common —— 共享运行工具

## 用途

跨实验复用、本身不是实验入口的辅助模块。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/common/<脚本>.py`；脚本之间按包路径导入（`from scripts.common import ...`）。

## 关键入口

- [alfworld_runs.py](alfworld_runs.py)：独立运行目录、run.json/summary.json、日志与状态文件、tmux launcher 及哈希等通用归档函数。名称沿用 ALFWorld 阶段的来历，现被 ALFWorld、成功子集和第二组实验共同导入（`from scripts.common.alfworld_runs import ...`）。

## 新增内容

只放被两个及以上实验目录导入的辅助模块；单一实验专用的工具放回对应实验目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。
