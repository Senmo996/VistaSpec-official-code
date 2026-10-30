# scripts —— 脚本

- [prepare_multimodal_stage2.py](prepare_multimodal_stage2.py)：第二组Qwen/ViSpec/HiViS资源恢复，固定版本、哈希验证、独立环境；`python3 -B scripts/prepare_multimodal_stage2.py prepare`创建并启动归档运行。仅做资源准备，不启动正式模型评测。
- [stage2_runs.py](stage2_runs.py)：第二组`multimodal-agent-transfer`主题的独立run、日志、状态与tmux归档工具。协议和容量边界见[实验方案](../docs/research/multimodal-agent-transfer.md)。
- [check_multimodal_stage2.py](check_multimodal_stage2.py)：`python3 -B scripts/check_multimodal_stage2.py prepare`归档并运行第二组协议CPU检查，零模型调用，独立保存源码摘要、日志和退出状态。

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
| [check_swe_host.py](check_swe_host.py) | 当前服务器namespace、SWE沙箱工具与固定开发输入的只读预检，独立归档真实退出状态 | `envs/balrog-games/bin/python -B scripts/check_swe_host.py`；平台/权限变化后先查[本机环境说明](../docs/research/swe-dev-environment.md)，不加载模型或下载数据 |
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

## 本机A40复现入口

[双卡并行运行器](reproduce_balrog_parallel.py)负责独立GPU卡组的smoke/formal运行；[CPU代码检查](check_reproduction_cpu_units.py)归档回归结果。[主机准备](prepare_reproduction_host.py)、[并行模型下载](download_reproduction_models.py)、[中断源码恢复](repair_reproduction_sources.py)用于本次部署。参数与验收顺序统一见[本机说明](../docs/research/a40-paired-reproduction.md)。

- [cache_reproduction_torch.py](cache_reproduction_torch.py)：从国内镜像缓存固定CUDA wheels，按官方SHA256校验，供离线安装复用。

- [check_paired_placement.py](check_paired_placement.py)：GPU0/5上的有限随机模型检查，验证FP32逐层放置、真实Gemma解码器及KV回滚，不加载完整权重。

- [run_paired_reproduction.py](run_paired_reproduction.py)：等待指定安装/模型运行成功后串联CPU、双卡一致性与正式重跑；任何验收失败即停止，不自动重试。各阶段独立归档。

- [check_paired_capacity.py](check_paired_capacity.py)：从正式失败记录提取57图请求，并另建64图诊断输入；单组双卡、三方法共6响应、每次32输出token、30分钟上限，验证调整层分配后的容量与输出一致性。诊断不会改写正式输入或结果。

- [check_balrog_recovery.py](check_balrog_recovery.py)：仅用CPU回放已保存的游戏动作，逐步核对观察、奖励及待生成轮次；不重复调用模型，检查摘要绑定来源运行与当前代码。
- [run_balrog_auto_recovery.py](run_balrog_auto_recovery.py)：具名tmux监督正式续跑，显式CUDA OOM后最多自动恢复3次，沿用300条唯一轨迹。新正式运行默认无固定时限；取消旧运行继承的截止时间使用用户已授权的`--no-time-limit`，并在新记录中保留变更来源。同一输入在新worker中继续OOM、非OOM错误或验收不通过时保留诊断并停止。启动参数见[本机说明](../docs/research/a40-paired-reproduction.md)。

- [analyze_balrog_outputs.py](analyze_balrog_outputs.py)：CPU只读检查已结束BALROG轨迹的8192截断、重复片段、思考闭合与跨方法原始token一致性；`prepare --source-run <formal目录>`建立独立debug快照，不修改正式配置或重新生成。

- [check_balrog_native_generation.py](check_balrog_native_generation.py)：独立开发初态上的原生 Transformers `generate`/标准 DynamicCache 与当前 AR/回滚缓存对照；先检查4条32-token响应，再执行4条最多8192-token响应，总预算100分钟、无自动重试。保存原始token、文本、输入一致性和重复统计。
- [run_balrog_reserved_pair.py](run_balrog_reserved_pair.py)：为上述有限诊断暂留第0组GPU，沿用原正式运行器及最多3次OOM恢复策略；另外三组立即继续，诊断子进程结束后第0组自动归队。独立封存适配器与资源预约，不改动已经验证的解码源码。交接与运行入口见[本机说明](../docs/research/a40-paired-reproduction.md)。

- [check_gemma_official_sampling.py](check_gemma_official_sampling.py)：使用固定版本官方 `generation_config.json` 的采样值（temperature1、top_p0.95、top_k64），在同样两个开发输入上运行原生generate。保留FP32、thinking和8192预算，固定随机种子1234，每64 token存文本快照；两条32-token smoke后执行两条debug长响应，长阶段60分钟、总65分钟。可由独立formal预约提供GPU，结束后归还；不会改动生产的贪心解码契约。实际环境和冻结产物按控制/推理进程角色分别核对，兼容Transformers未指定默认参数为None的表示。

- [prepare_alfworld.py](prepare_alfworld.py)创建独立CPU环境；[prepare_alfworld_data.py](prepare_alfworld_data.py)下载官方文本游戏；[alfworld_runs.py](alfworld_runs.py)提供独立归档与tmux启动。流程见[ALFWorld计划](../docs/research/alfworld-text-experiment.md)。

- [check_alfworld_text.py](check_alfworld_text.py)验证六类官方文本任务；[alfworld_text.py](alfworld_text.py)封装文本观察与动作接口；[run_alfworld_text.py](run_alfworld_text.py)复用现有Gemma worker做三方法一致性与完整开发轨迹检查。参数和验收见[接入计划](../docs/research/alfworld-text-experiment.md)。

- [run_alfworld_formal.py](run_alfworld_formal.py)：等待BALROG和ALFWorld开发测试成功后自动启动100任务×三方法；四组双卡动态领取5任务块，保持原模型协议及有限OOM恢复。[alfworld_formal.py](alfworld_formal.py)负责固定抽样、完成门槛、轨迹与汇总；[check_alfworld_formal.py](check_alfworld_formal.py)以已有真实AR响应做CPU协议回放检查。实际参数和启动记录见[ALFWorld正式计划](../docs/research/alfworld-text-experiment.md)。

- [summarize_agent_results.py](summarize_agent_results.py)：只读归档BALROG/ALFWorld结果快照、任务终止统计和共同完成且可见输出一致任务的模型计时。`python3 -B scripts/summarize_agent_results.py prepare`创建独立debug分析，不调用模型；未完成运行的分析必须注明阶段性与配对范围。

- [analyze_success_performance.py](analyze_success_performance.py)：`python3 -B scripts/analyze_success_performance.py prepare`只读比较成功轨迹与全部已完成轨迹，归档共同任务、可见输出匹配、逐响应分层配置匹配三种口径及固定分层敏感性检查。计时和token数回查原始响应，接受率按token计数汇总；不新增模型调用，结果为独立debug分析。

- [screen_success_tasks.py](screen_success_tasks.py)：DFlash单方法筛选固定候选池，复用成功轨迹，只对入选新题补跑AR/EAGLE-3；四组双卡持久worker动态分配，冻结选择不受完成顺序影响，达到目标或候选耗尽后停止。包含有限CPU调度smoke；实际预算、命令、来源与验收见[成功子集专题](../docs/research/success-conditioned-agent.md)。

- [profile_running_gpus.py](profile_running_gpus.py)：120秒GPU遥测及单个所属worker的可恢复CPU亲和性试验，结束恢复原设置，零新增模型调用。用户于2026-10-25取消继续优化，当前没有运行中的调优任务；既有诊断仅用于后续计时分段追溯。

- [resume_success_screen.py](resume_success_screen.py)：核对失败的成功任务筛选运行，先做零GPU故障隔离检查及真实环境前缀回放，再创建独立正式续跑；完成记录引用原档、候选池和全局重试预算不重置。[screening_recovery.py](screening_recovery.py)负责ALFWorld动作、观察与下一轮请求的严格恢复。命令及资源失败的统计口径见[成功子集专题](../docs/research/success-conditioned-agent.md#2026-10-26-容量故障与续跑)。

- [analyze_pilot1.py](analyze_pilot1.py)：读取冻结成功子集及原始worker记录，核验三方法输入/输出、统一双卡放置，计算任务分层bootstrap与prefill/decode耗时分解，导出诊断图。用 `envs/qwen-msd/bin/python -B scripts/analyze_pilot1.py prepare` 创建独立debug运行，再执行该目录的 `launch.sh`；零GPU、零新增推理。口径与最新结果见[成功子集专题](../docs/research/success-conditioned-agent.md#2026-10-30-实验一加速差距诊断)。

- [prepare_msd_viskip.py](prepare_msd_viskip.py)：下载固定MMSpec MSD草稿并核对SHA-256；`prepare --resume-from <已失败资源运行>`保留aria2分段续传、另建归档与日志，不改变模型或精度。

- [check_msd_backend.py](check_msd_backend.py)：第二组完整7B的16请求GPU一致性与显式输出解析smoke；等待已冻结的资源/CPU验收，检查全部权重与源码补丁，在四张指定GPU并行原生AR、自定义AR、MSD与MSD＋ViSkip。正式性能不使用该并行smoke耗时。

`check_msd_backend.py prepare --reuse-resource-run <已完成资源校验的GPU运行>`可复用固定SHA验收；要求每个权重文件的ctime/mtime早于验收回执，并在新启动时核对inode、大小和时间戳。任何变更明确拒绝复用，不在每次诊断时重复全量读取权重。

- [check_stage2_agent.py](check_stage2_agent.py)：`envs/balrog-games/bin/python -B scripts/check_stage2_agent.py prepare --previous <已完成双卡矩阵目录> --launch`，并行三方法上下文阶梯与五游戏开发轨迹，再严格回放完整/去历史输入；共同短输出一致后实际生成8192 token检查容量。它是有限smoke，不会把开发题改作正式题。

`check_msd_backend.py prepare --paired`在四组双卡检查原生AR、自定义AR、MSD与MSD＋ViSkip；当前分界第8层。模型资源验收复用规则不变。

- [prepare_stage2_scienceqa.py](prepare_stage2_scienceqa.py)：冻结官方test100和validation8，只准备数据；`prepare --reuse-raw <已有raw目录>`复用经SHA核验的下载。相同文本的不同图像用官方ZIP中ID路径进行字节核对，原样本不替换。
- [check_stage2_format.py](check_stage2_format.py)：在开发观测上检查明确最终行示例，等待原卡组空闲后执行三方法9响应；当前已通过，之后仍需多轮检查。
- [check_stage2_static.py](check_stage2_static.py)：八题ScienceQA validation的三方法显式说明、最终值和逐token一致性检查；不调用test数据，不作为正式性能统计。

- [run_stage2_static.py](run_stage2_static.py)：同一运行器先做validation3 smoke，再运行ScienceQA test100；三组双卡固定分题并轮换三方法顺序，排除validation预热、保留全部test质量/格式失败与原始计时。formal请求及墙钟时限均为None。
- [screen_stage2_balrog.py](screen_stage2_balrog.py)：新Qwen目标的单方法成功筛选（当前HiViS）；固定最多300个候选，按候选前缀选前100个成功任务。四游戏进程隔离，前三卡组等待静态正式run完成后加入；文件锁分配与原始失败记录防止按完成速度筛题。

- [HiViS权重续传](prepare_hivis.py)、[完整模型一致性](check_hivis_backend.py)、[65535容量与Agent检查](check_hivis_agent.py)：实验二HiViS替换及正式前验收。

- [run_hivis_experiment.py](run_hivis_experiment.py)：持久接续65535容量/Agent验收、独立validation检查、ScienceQA test100和全新BALROG成功100筛选。通过真实退出状态解锁下一步，正式运行无墙钟时限。

- [prepare_stage2_gemma_priority.py](prepare_stage2_gemma_priority.py)：核对实验一Gemma成功100任务及当前初态，冻结优先100＋去重补充200的候选清单。

- [check_hivis_vision_recovery.py](check_hivis_vision_recovery.py)：逐图FP32编码的7项实际小模型检查、原生短请求对照、真实44图故障请求及64图容量检查，三方法共21响应；仅为smoke，不作成功筛选或性能结论。
- [resume_stage2_balrog.py](resume_stage2_balrog.py)：`audit-prepare --previous-run <失败run>`先归档CPU恢复检查；通过后`resume --previous-run <失败run> --vision-check <视觉smoke> --prefix-check <恢复smoke>`新建正式续跑，保留已完成候选和原始成本。检查失败时拒绝续跑，不循环盲目重试。
- [stage2_recovery.py](stage2_recovery.py)：从冻结Qwen响应重建游戏历史，核对每轮输入图片哈希、文本和环境事件；恢复后才调用新模型，原始推理计时与新计时分别保留。

- [analyze_hivis_screening.py](analyze_hivis_screening.py)：`prepare --current-run <HiViS正式筛选续跑目录>`冻结已终止任务及worker文件字节前缀，逐响应重算投机计数并核对环境事件；以修复后同一实现为主口径比较成功/失败任务、首轮及游戏/输入/输出分层，按任务bootstrap。零新增模型调用，归档为debug；没有AR配对时不报告加速比。

- [prepare_stage2_history.py](prepare_stage2_history.py)：`prepare --source-run <已结束筛选run>`冻结原Gemma成功100题对应的全部Qwen轨迹，保留Qwen成功与失败；`prepare --development`准备独立五游戏首末轮开发输入。核对原始请求、输出、事件、图片SHA和历史前缀，生成两条件数据，零新增推理。
- [stage2_history.py](stage2_history.py)：完整/去历史请求、严格输出/输入一致性及累计耗时/接受率统计；源答案只供核对，不进入模型提示。
- [run_stage2_history.py](run_stage2_history.py)：`prepare --run-type smoke --data-run <开发数据检查> --cpu-check <CPU检查>`执行四组双卡60响应验收；通过后`prepare --run-type formal --data-run <100题数据检查> --cpu-check <CPU检查> --runner-check <GPU验收>`启动固定100题两条件三方法正式回放。每任务固定物理卡组、方法顺序轮换，复用持久worker；正式无请求或总时限，OOM/进程退出最多全局3次重启，同请求最多重试1次。结果提供全体及源成功/失败子组、源轨迹复现和ScienceQA对照。
