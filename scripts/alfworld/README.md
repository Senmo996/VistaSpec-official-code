# alfworld —— ALFWorld 文本 Agent

## 用途

实验一的 ALFWorld 文本环境扩展：环境与数据准备、文本观察/动作封装、开发检查和 100 任务正式运行。协议见[ALFWorld专题](../../docs/research/alfworld-text-experiment.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/alfworld/<脚本>.py`；脚本之间按包路径导入（`from scripts.alfworld import ...`）。

## 关键入口

- [alfworld_text.py](alfworld_text.py)：文本观察与动作接口；[alfworld_formal.py](alfworld_formal.py)：固定抽样、完成门槛、轨迹与汇总（成功子集脚本也复用）。
- [run_alfworld_formal.py](run_alfworld_formal.py)：100任务×三方法正式运行入口。

## 新增内容

ALFWorld 相关的新准备、检查或运行脚本放在本目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

- [prepare_alfworld.py](prepare_alfworld.py)创建独立CPU环境；[prepare_alfworld_data.py](prepare_alfworld_data.py)下载官方文本游戏；[alfworld_runs.py](../common/alfworld_runs.py)提供独立归档与tmux启动。流程见[ALFWorld计划](../../docs/research/alfworld-text-experiment.md)。

- [check_alfworld_text.py](check_alfworld_text.py)验证六类官方文本任务；[alfworld_text.py](alfworld_text.py)封装文本观察与动作接口；[run_alfworld_text.py](run_alfworld_text.py)复用现有Gemma worker做三方法一致性与完整开发轨迹检查。参数和验收见[接入计划](../../docs/research/alfworld-text-experiment.md)。

- [run_alfworld_formal.py](run_alfworld_formal.py)：等待BALROG和ALFWorld开发测试成功后自动启动100任务×三方法；四组双卡动态领取5任务块，保持原模型协议及有限OOM恢复。[alfworld_formal.py](alfworld_formal.py)负责固定抽样、完成门槛、轨迹与汇总；[check_alfworld_formal.py](check_alfworld_formal.py)以已有真实AR响应做CPU协议回放检查。实际参数和启动记录见[ALFWorld正式计划](../../docs/research/alfworld-text-experiment.md)。
