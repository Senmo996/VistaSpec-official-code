# Benchmark 数据与初始请求契约

2026-10-21 工程准备已生成 SWE-bench Lite 的 23 条官方 dev 请求，以及 MM-BrowseComp 的 97 条自动候选请求。该数据准备运行只验证数据来源、格式、原始附图和评分字段隔离，不执行Agent或评分。后续SWE交互见 [真实Agent检查](swe-agent-smoke.md)，MMBC最新审阅进度见 [子集可行性](mmbrowsecomp-subset-feasibility.md)。

## 数据与证据

| 数据 | 固定版本 | 本地入口 |
| --- | --- | --- |
| SWE-bench/SWE-bench_Lite | HF `b0dde1093fe417d83b7184254edf8199c1f0dff5`，仅 `dev` | [dev 数据说明](../../outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/README.md) |
| MM-BrowseComp 400 | Git `cf82a2390aa7a7ed3d96f72969d22548eff3e101` | [候选说明](../../outputs/data/mmbrowsecomp/cf82a2390aa7-candidates-v0.1/README.md) |

SWE 官方[固定版本数据卡](https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/blob/b0dde1093fe417d83b7184254edf8199c1f0dff5/README.md)定义 dev 为 23 条、test 为 300 条。本次只下载官方数据卡和 dev Parquet，共 221,139 字节，未下载 test、实例代码仓库或 Docker 镜像。原件在 `raw/` 中设为只读；SHA-256、任务 ID 与执行环境所需仓库基础提交写入 manifest。原始 Parquet 含 patch 等评分字段，不能直接交给 Agent。

MMBC 原件和附图复用上游 checkout，不改写、不重复下载。每个候选初始请求含原题允许的问题文本与附图；76 张不同附图完成存在性、Pillow 解码和 SHA-256 检查。原题没有附图的候选允许纯文本初始请求，后续是否需新图必须另行复核。

运行记录：[通过的 smoke](../../outputs/experiments/smoke/benchmark-data/20261021-004911-benchmark-data-contract/summary.json)、[启动日志](../../outputs/logs/data/smoke/20261021-004911-benchmark-data-contract.20261021-004911-prepare.launcher.log)、[真实退出状态](../../outputs/logs/data/smoke/20261021-004911-benchmark-data-contract.20261021-004911-prepare.status)。首次尝试在下载前因记录命令时解析了 venv 解释器软链接，落到缺少 pyarrow 的基础 Python；[失败汇总](../../outputs/experiments/smoke/benchmark-data/20261021-004613-benchmark-data-contract/summary.json)保留，后续使用原始 venv 可执行路径。

## MMBC 候选的限制

真实字段名为 `checklist_property`，不是 `checklist_labels`。400 条均为逗号分隔字符串，标签与 checklist 长度一致。本次暂按 `0=text, 1=image, 2=video` 解释，条件为至少两个 image 项、image 比例至少 0.6、无 video 项。

**数字编码映射尚未获得明确官方文档确认。** 已检查官方 README、HF 数据卡与 `src/eval.py`：它们没有给出数值到模态的映射；[论文 v1 附录 7](https://arxiv.org/html/2508.13186v1#A7)给出文本/图像/视频统计，但没有数字编码。旧 224 条文件的标签总数与该表亦不完全一致，因此不能用近似计数宣称已确认映射。清单与统计明确写入 `mapping_status=unconfirmed`。

| 数据准备运行结束时的统计 | 数量 |
| --- | ---: |
| 输入 | 400 |
| 自动候选 | 97 |
| 自动排除 | 303 |
| 标签无效/长度错位 | 0 |
| 已完成人工外部图像复核 | 0 |

候选类别为 Geography 28、Technology 32、Society 14、Academics 6、Media 17；level 1 为 87、level 2 为 10。level 是官方检索广度标签，不代表实际交互长度。

这 97 条只能称自动候选。原派生版本保留准备时的 `pending` 状态和 `split=unassigned`，后续97题离线依赖复核另记在 [可行性记录](mmbrowsecomp-subset-feasibility.md)，不改写旧版本。在任何MMBC Agent调试或任务超参数选择前，须确认映射、完成来源检查及开发/正式划分。当前MMBC请求文件未被模型执行。

工程图像输入的开发使用另行记录：`MMBC_images/2.png` 和 `4.png` 已用于通用描述、图像历史和数值诊断，例如 [Gemma七请求检查](../../outputs/experiments/smoke/decode-consistency/20261021-014215-gemma-fp16-vision-bf16-decode-matrix/run.json)。这些输入没有包含对应MMBC原题、答案或checklist，但图像已参与适配验证；以后冻结正式清单时，任务ID **2、4及其近重复组须保留在开发侧或排除出正式评测**，不能标成未接触的正式样本。当前候选中只有4包含这两张图之一；2不在97个自动候选中。

## 请求接口与评分隔离

[sdbench/benchmarks.py](../../sdbench/benchmarks.py) 使用标准库，调用公共 `validate_request`，不导入模型框架，不初始化 GPU、不访问网络。返回值只包含公共请求的六个字段：`request_id`、`benchmark`、`task_id`、`turn_id`、`messages`、`generation`。

- `build_swe_request(row, split="dev", dev_task_ids=locked_ids)`：仅将 `problem_statement` 写入用户消息。必须提供固定 dev manifest 的 ID；test/train、ID 越界、显式冲突的 row.split 均拒绝。patch、test_patch、hints_text、测试名、未知未来字段均不复制。
- `build_mmbrowsecomp_request(row, repository_root=...)`：只按上游公开 XOR/SHA-256 算法解密 question；answer/checklist 不解密，不复制 source、canary、标签或分类。附图只映射官方原图 URL 到已有本地文件；拒绝其他来源、路径穿越、缺图和越界软链接。
- `select_tasks(rows, task_ids, id_field=...)`：按明确 ID 顺序取题，缺失、重复、空任务清单均报错，避免空跑或部分选题伪装成功。
- `screen_mmbrowsecomp(rows)`：仅离线读取模态标签与 checklist 长度，输出 ID、计数和复核状态；不解密答案或推理路径。

请求构建器不承担操作系统沙箱隔离。coding Agent的工作目录不能包含原始Parquet或MMBC评分数据；实际隔离实现见 [SWE环境](swe-dev-environment.md)。

按照[官方 README](https://github.com/MMBrowseComp/MM-BrowseComp/blob/cf82a2390aa7a7ed3d96f72969d22548eff3e101/README.md)，解密问题不能公开发布。MMBC 的 `requests.local.jsonl` 以权限 0600 保存，仅本地使用；公共说明仅提供 ID、规则、哈希和统计，不展示题目、答案、checklist 明文或 canary。

## 执行与检查

准备入口为 [prepare_benchmark_data.py](../../scripts/stage1/prepare_benchmark_data.py)，使用项目已有的 Gemma 环境读取 Parquet/Pillow；模型库不参与执行。运行前按项目规范新建唯一 smoke `run.json`，包含 log/status、预算与命令，并由 `launch_job.sh` 启动。脚本拒绝覆盖已有数据版本目录；重新下载必须在明确的新版本配置下另建目录，不能删掉现有原件重跑。

`budget.max_seconds` 必须为正的有限数值，上限为 600 秒，从进入 `main` 起计算。Linux 父进程监督独立进程组，预算覆盖导入、下载、Parquet、图像检查、哈希、请求写入和 CPU 测试；不依赖 Python 信号处理器及时中断原生扩展。git 与测试进程分别使用 `min(剩余预算, 30秒)`、`min(剩余预算, 60秒)`；预算已耗尽时不再启动子进程。超时终止准备进程组及其仍在运行的后代，回收监督子进程，由父进程写 `exit_code=1`、`timed_out=true`、`error_type=RunBudgetExceeded` 和实际耗时。终止与汇总落盘有少量收尾开销；已写数据及部分文件保留，不在超时路径删除。

```bash
envs/gemma/bin/python -B -m unittest discover -s tests -p 'test_benchmark*.py' -v
```

测试使用人工构造的文本、密文及路径，不含真实 benchmark 题目或答案。覆盖字段白名单、输入不变性、dev 边界、缺失/重复任务、原图 URL 与本地路径、无初始图像、模态筛选、非法标签及长度错位，以及错误信息不回显私有内容。[test_benchmark_budget.py](../../tests/test_benchmark_budget.py) 另用短时模拟检查下载后的慢 CPU 阶段、剩余预算、子进程及后代终止、失败汇总、部分文件保留和成功路径；不下载数据、不调用模型。临时测试文件位于项目 `outputs/tmp/smoke/<唯一时间戳名称>/`，结束后删除。

2026-10-21用户批准v0.2视觉依赖规则。新的复核与冻结工作另存[独立版本](../../outputs/data/mmbrowsecomp/cf82a2390aa7-review-v0.2/README.md)，旧自动候选不改写，不能直接作为已冻结开发清单。
