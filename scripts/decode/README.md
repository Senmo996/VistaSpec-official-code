# decode —— 通用解码矩阵与诊断

## 用途

与具体 benchmark 无关的解码执行入口：资源与环境准备、固定请求回放、AR/SD worker 矩阵，以及 Gemma/Qwen 数值诊断。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/decode/<脚本>.py`；脚本之间按包路径导入（`from scripts.decode import ...`）。

## 关键入口

- [run_decode_matrix.py](run_decode_matrix.py)：串行等待显存、启动独立 worker 并核对 AR/SD 输出；其他实验的运行器也复用它的等待和 worker 函数。
- [prepare_decode_smoke.py](prepare_decode_smoke.py)：三请求解码检查或固定请求回放的准备入口。

## 新增内容

新增的跨实验解码工具或数值诊断放在本目录；只服务单个实验的检查放到对应实验目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

| 脚本 | 用途 | 用法 |
| --- | --- | --- |
| [prepare_resources.py](prepare_resources.py) | 克隆固定版本代码、校验共享权重并下载缺失模型 | `python scripts/decode/prepare_resources.py RUN_DIR`；先创建含配置的 run.json |
| [prepare_environments.py](prepare_environments.py) | 创建独立推理环境并保存安装命令、包清单和 import 检查 | `python scripts/decode/prepare_environments.py RUN_DIR` |
| [prepare_decode_smoke.py](prepare_decode_smoke.py) | 创建三请求解码检查，或回放1至8条固定完整请求，保存输入、配置与源码摘要，输出 tmux 启动命令 | `python scripts/decode/prepare_decode_smoke.py --family qwen`；family 也可为 gemma/all。默认物理GPU3、文本/草稿FP32、Gemma视觉BF16，65000MiB空闲门槛；`--gpu UUID`、`--qwen-dtype`、`--gemma-dtype`、`--gemma-vision-dtype` 可显式覆盖用于诊断；`--requests-jsonl PATH --max-context-tokens 8192` 回放实际Agent请求。当前InterLV试跑须先通过[单项缺图排除规则](../../docs/research/interlv-level2-smoke.md) |
| [run_decode_matrix.py](run_decode_matrix.py) | 串行等待显存、启动独立 worker、保存真实状态并核对 AR/SD 输出 | `python scripts/decode/run_decode_matrix.py RUN_DIR`；先运行上面的准备入口 |
| [diagnose_qwen_logits.py](diagnose_qwen_logits.py) | 固定失败请求的 AR/tree logits 与 hidden 对照；额外 FP32 head 仅供诊断 | `envs/qwen-vispec/bin/python scripts/decode/diagnose_qwen_logits.py RUN_DIR`；debug 配置和预算须先归档 |
| [diagnose_gemma_logits.py](diagnose_gemma_logits.py) | Gemma相同前缀的logits/隐藏状态精度诊断 | `envs/gemma/bin/python scripts/decode/diagnose_gemma_logits.py RUN_DIR`，先归档debug配置 |
| [diagnose_gemma_nonfinite.py](diagnose_gemma_nonfinite.py) | 定位单图预填充首个非有限参数/模块 | `envs/gemma/bin/python scripts/decode/diagnose_gemma_nonfinite.py RUN_DIR`，先归档debug配置 |

- [probe_gemma_attention.py](probe_gemma_attention.py)：GPU3有限合成FP32 attention内核检查，不执行真实任务。
