# balrog_sglang —— BALROG/Crafter 与 SGLang 早期接入

## 用途

BALROG Crafter 与 SGLang 推理框架的早期接入 smoke，当前不在主线使用。背景见[BALROG/Crafter 与 SGLang 接入](../../docs/research/balrog-sglang-integration.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/balrog_sglang/<脚本>.py`；脚本之间按包路径导入（`from scripts.balrog_sglang import ...`）。

## 新增内容

仅保留历史入口；新的 BALROG 工作放在 [reproduction/](../reproduction/README.md)。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

- [run_balrog_sglang_smoke.py](run_balrog_sglang_smoke.py)：按已有smoke run.json执行最多8步Crafter/SGLang交互，不自动启动服务或正式矩阵。

- [manage_balrog_sglang_smoke.py](manage_balrog_sglang_smoke.py)：启动并拥有单个本地SGLang服务、文本探针与有限Crafter客户端；结束/中断时回收其进程组并保存真实状态。

- [run_crafter_agent_smoke.py](run_crafter_agent_smoke.py)：独立Crafter + 现有Gemma AR有限交互，不依赖SGLang。
