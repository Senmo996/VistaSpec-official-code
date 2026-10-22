# scripts —— 脚本

新服务器使用 [bootstrap_reproduction.py](bootstrap_reproduction.py)、[reproduce_balrog.py](reproduce_balrog.py) 和 [check_reproduction_decode.py](check_reproduction_decode.py)。完整命令见 [复现指南](../docs/research/cross-server-reproduction.md)。下列旧准备入口保留历史用途，部分包含原机路径或默认 GPU，不用于新服务器安装。

## 用途

存放项目工具脚本与后续的实验启动/运行脚本。脚本应以项目根目录为工作目录运行，路径基于脚本自身位置解析（`BASH_SOURCE`）。

## 现有脚本

| 脚本 | 用途 | 用法 |
| --- | --- | --- |
| [`fetch_papers.sh`](./fetch_papers.sh) | 按 [`refs/papers/manifest.tsv`](../refs/papers/manifest.tsv) 从 arXiv 批量下载论文 PDF（幂等） | `bash scripts/fetch_papers.sh [DELAY秒]` |
| [launch_job.sh](launch_job.sh) | 执行任务并在退出时保存真实状态，拒绝覆盖旧状态 | `bash scripts/launch_job.sh RUN_TAG STATUS_FILE COMMAND...` |
| [prepare_resources.py](prepare_resources.py) | 克隆固定版本代码、校验共享权重并下载缺失模型 | `python scripts/prepare_resources.py RUN_DIR`；先创建含配置的 run.json |
| [prepare_environments.py](prepare_environments.py) | 创建独立推理环境并保存安装命令、包清单和 import 检查 | `python scripts/prepare_environments.py RUN_DIR` |
| [prepare_decode_smoke.py](prepare_decode_smoke.py) | 创建三请求解码检查，或回放1至8条固定完整请求，保存输入、配置与源码摘要，输出 tmux 启动命令 | `python scripts/prepare_decode_smoke.py --family qwen`；family 也可为 gemma/all。默认物理GPU3、文本/草稿FP32、Gemma视觉BF16，65000MiB空闲门槛；`--gpu UUID`、`--qwen-dtype`、`--gemma-dtype`、`--gemma-vision-dtype` 可显式覆盖用于诊断；`--requests-jsonl PATH --max-context-tokens 8192` 回放实际Agent请求。当前InterLV试跑须先通过[单项缺图排除规则](../docs/research/interlv-level2-smoke.md) |
| [run_swe_agent_smoke.py](run_swe_agent_smoke.py) | 单个SWE开发任务的真实模型、命令执行、观察反馈与差异归档 | `python scripts/run_swe_agent_smoke.py --prepare --config PROJECT_CONFIG_PATH` 显式选择Gemma AR精度配置；推荐命令、预算和验收见[说明](../docs/research/swe-agent-smoke.md) |
| [run_mmbrowsecomp_agent_smoke.py](run_mmbrowsecomp_agent_smoke.py) | 已冻结MMBC开发任务的真实AR模型、搜索和图像反馈入口 | `envs/gemma/bin/python -B scripts/run_mmbrowsecomp_agent_smoke.py --help`；冻结清单、显式模型/GPU配置与预算见[说明](../docs/research/mmbrowsecomp-agent-smoke.md)，当前Gemma原题已执行但无新增图像，Qwen待验收 |
| [run_decode_matrix.py](run_decode_matrix.py) | 串行等待显存、启动独立 worker、保存真实状态并核对 AR/SD 输出 | `python scripts/run_decode_matrix.py RUN_DIR`；先运行上面的准备入口 |
| [prepare_benchmark_data.py](prepare_benchmark_data.py) | 固定 SWE dev 下载、MMBC 候选筛选、白名单请求与来源检查 | `envs/gemma/bin/python scripts/prepare_benchmark_data.py RUN_DIR`；详见 [数据契约](../docs/research/benchmark-data-contract.md) |
| [prepare_stage1_formal_data.py](prepare_stage1_formal_data.py) | 固定SWE Verified test全部500题与InterLV Level2的224题正式输入；隔离评分字段 | `envs/gemma/bin/python -B scripts/prepare_stage1_formal_data.py RUN_DIR`；只用于新版本，先记录预算；见[正式实验计划](../docs/research/stage1-formal-evaluation.md) |
| [diagnose_qwen_logits.py](diagnose_qwen_logits.py) | 固定失败请求的 AR/tree logits 与 hidden 对照；额外 FP32 head 仅供诊断 | `envs/qwen-vispec/bin/python scripts/diagnose_qwen_logits.py RUN_DIR`；debug 配置和预算须先归档 |
| [prepare_swe_environment.py](prepare_swe_environment.py) | 准备固定开发源码和受限CPU环境 | 入口与预算见[SWE环境说明](../docs/research/swe-dev-environment.md) |
| [diagnose_gemma_logits.py](diagnose_gemma_logits.py) | Gemma相同前缀的logits/隐藏状态精度诊断 | `envs/gemma/bin/python scripts/diagnose_gemma_logits.py RUN_DIR`，先归档debug配置 |
| [diagnose_gemma_nonfinite.py](diagnose_gemma_nonfinite.py) | 定位单图预填充首个非有限参数/模块 | `envs/gemma/bin/python scripts/diagnose_gemma_nonfinite.py RUN_DIR`，先归档debug配置 |
| [run_web_observation_smoke.py](run_web_observation_smoke.py) | 公开网页和真实图片的四次工具检查；无模型调用 | `envs/gemma/bin/python -B scripts/run_web_observation_smoke.py RUN_DIR`，先创建记录固定预算的run.json；见[协议](../docs/research/web-observation-tools.md) |
| [run_search_chain_smoke.py](run_search_chain_smoke.py) | 搜索、访问与原图下载共用预算，保留每轮完整请求；无模型调用 | `envs/gemma/bin/python -B scripts/run_search_chain_smoke.py RUN_DIR`，先创建固定预算与主机列表的run.json；见[在线检查](../docs/research/web-observation-tools.md#整体在线工具检查) |
| [probe_search_access.py](probe_search_access.py) | 固定公开查询的初次三入口或区域两入口传输诊断；无模型或原题 | `envs/gemma/bin/python -B scripts/probe_search_access.py RUN_DIR`，先记录固定变体与预算；见[检查范围](../docs/research/web-observation-tools.md#搜索接入可行性检查) |

当前没有项目维护的子目录，Python 自动缓存由解释器管理。依赖文件 [`requirements-stage1.txt`](requirements-stage1.txt) 是已被替代的旧草案，不是当前安装入口；实际环境由准备脚本和运行包清单确定。新增工具和启动脚本放在本目录并登记入口。

## Agent 输出预算

新准备的 SWE 与 InterLV 请求使用每轮 32768 新 token、65536 总上下文；模型可提前结束，不设置最短输出。Gemma thinking 固定请求回放显式使用 `--gemma-thinking --max-context-tokens 65536`（四路径统一，总时长最多3600秒、单路径最多600秒）；InterLV 准备入口的 `--gemma-thinking` 选择 Gemma 原生推理及独立一次性预约。下文 8192 示例适用于旧的 512 token 轨迹。2026-10-22起，新InterLV单次生成改为120秒；原生工具模式使用下述超时重试组。其他预算与证据见[资源规划](../docs/research/stage1-resource-setup.md#第一组恢复与输出预算更新2026-10-21)。

## 已有长任务启动机制

项目复用[launch_job.sh](launch_job.sh)记录命令、真实退出码和完成时间；各prepare入口生成独立运行目录及launcher。[run_decode_matrix.py](run_decode_matrix.py)负责串行worker及GPU显存等待，Agent入口调用同一等待函数。实际日志、状态和资源预算写入各run.json，无需另建重复的launch_experiment.sh或等待脚本。

## 约定

- 脚本用 `set -euo pipefail`，失败时给出非零退出码并写入状态文件。
- 长任务用具名 `tmux` 会话，日志写入 `outputs/logs/<purpose>/<run_type>/`。

- [prepare_interlv_data.py](prepare_interlv_data.py)：离线冻结 InterLV Level 2，使用系统 Python 的 cryptography/Pillow；`python -B scripts/prepare_interlv_data.py --source-root third_party/InterLV-Search-Bench --output-dir <新版本目录> [--image-root <本地图片目录>]`。不覆盖已有数据，缺图时明确 ready_for_index=false；详见 [计划](../docs/research/interlv-level2-smoke.md)。

- [build_interlv_index.py](build_interlv_index.py)：真实入口固定完整KB哈希/计数，离线建立新索引；`--asset-manifest`绑定已授权单项排除及全部图片来源，模型加载前校验；用 `envs/interlv-retriever/bin/python`，必须显式 `--device`，GPU 外层 launcher 负责归档与资源选择。

- [run_interlv_agent_smoke.py](run_interlv_agent_smoke.py)：准备与执行单条禁网 Qwen Level 2 轨迹；必须先通过完整KB、图片来源与索引校验；唯一Q5628230缺图可按已授权策略排除，运行中命中则终止该题。`envs/interlv-retriever/bin/python -B scripts/run_interlv_agent_smoke.py --help`；参数与预算见 [离线计划](../docs/research/interlv-level2-smoke.md)。

- `build_interlv_index.py --image-batch-size N`：图片batch独立于文本`--batch-size`（默认8），图片CLI上限2048（实际运行仅采用已验证的批量）；先保存text_vectors.npy/text-stage.json，再编码图片，完整manifest最后提交。检索patch投影采用有版本标识的等价线性映射。

- InterLV固定请求回放：`prepare_decode_smoke.py --family qwen --max-context-tokens 8192 --qwen-max-pixels 131072 --requests-jsonl PATH`，保持与Agent实际图片预处理一致；默认Qwen图片上限仍为262144。

- `run_interlv_agent_smoke.py --prepare`：新准备记录冻结`interlv-stateful-tools-v1`工具协议及`decode-with-recovered-actions-v1`验收版本；初始不展示图片查询，工具反馈刷新可用编号，恢复后的错误保留但不直接判整条运行失败。`--additional-trajectory`仍受独占预约及授权快照限制，并检查协议/验收版本一致；历史追加额度已用完，旧授权不能跨协议复用。详情见[InterLV方案](../docs/research/interlv-level2-smoke.md)。

## Gemma 原生工具模式

`run_swe_agent_smoke.py --prepare --native-tools` 与 `run_interlv_agent_smoke.py --prepare --gemma-native-tools ...` 启用结构化工具调用及原生思考续接；后者隐含thinking，并准备独立的超时重试组。工具声明同时提供给warmup和每轮请求，InterLV每轮按实际图片句柄刷新。旧默认模式保留。

[run_interlv_timeout_retry.py](run_interlv_timeout_retry.py)由上述InterLV原生工具准备入口自动接入：120秒/模型请求，600秒独立加载期限，超时从头重跑，最多3次重试（共4次），成功立即结束。每次独立进程、PID/network namespace、RUN_TAG、日志和工具状态；保留失败产物，组汇总选择成功路径并累计成本。准备后按输出的组`launch.sh`启动，内部`--run GROUP_DIR`不能重复执行。其他错误及外部取消不重试。实际预算、准备命令和CPU验收见[专题](../docs/research/interlv-level2-smoke.md#两分钟请求超时与整条重试)。

冻结请求回放使用 `prepare_decode_smoke.py --family gemma --gemma-native-tools --requests-jsonl REQUESTS --max-context-tokens 65536`，原生模式必须提供有效工具声明及关联历史。四条Gemma路径使用相同开关；这不是新的真实Agent轨迹。预算和使用记录见[InterLV专题](../docs/research/interlv-level2-smoke.md#原生工具与思考续接修复实施计划2026-10-21)。

- [prepare_swe_oci.py](prepare_swe_oci.py)：官方镜像摘要固定、开发环境准备及预算/日志归档，见[OCI专题](../docs/research/swe-oci-environments.md)。
- [probe_gemma_attention.py](probe_gemma_attention.py)：GPU3有限合成FP32 attention内核检查，不执行真实任务。

- [run_stage1_formal.py](run_stage1_formal.py)：正式矩阵prepare/run/resume；实际启动条件见[控制器文档](../docs/research/formal-runner.md)。

- [prepare_stage1_subset.py](prepare_stage1_subset.py)：从既有500/224公开输入固定导出各200题子集，seed=42，仅按ID抽样；`python3 -B scripts/prepare_stage1_subset.py`，已有目标目录拒绝覆盖，不读取评分或调用模型。当前默认正式入口使用这两个子集。

- [run_balrog_sglang_smoke.py](run_balrog_sglang_smoke.py)：按已有smoke run.json执行最多8步Crafter/SGLang交互，不自动启动服务或正式矩阵。

- [manage_balrog_sglang_smoke.py](manage_balrog_sglang_smoke.py)：启动并拥有单个本地SGLang服务、文本探针与有限Crafter客户端；结束/中断时回收其进程组并保存真实状态。

- [run_crafter_agent_smoke.py](run_crafter_agent_smoke.py)：独立Crafter + 现有Gemma AR有限交互，不依赖SGLang。

- [check_balrog_game_installation.py](check_balrog_game_installation.py)：CPU部署检查，每种任务一次reset及最多2个手动动作，保存图片与状态，不调用模型。

- [run_balrog_formal.py](run_balrog_formal.py)：冻结五任务各20题及AR/EAGLE-3/DFlash矩阵，或执行既有formal运行。正式协议与命令见[BALROG专题](../docs/research/balrog-easy-games.md)。
