# stage1 —— 第一组 SWE / InterLV / MM-BrowseComp 历史入口

## 用途

第一组真实 Agent 实验（SWE-bench、InterLV-Search Level 2、MM-BrowseComp）的数据准备、工具环境、网页观测、Agent smoke 与正式控制器。这些运行均已停止，入口保留以便追溯和重跑。正式计划见[第一组正式规模实验](../../docs/research/stage1-formal-evaluation.md)。

## 组织方式

本目录没有子目录，按文件名前缀区分职责：`prepare_` 准备数据、资源或运行目录，`check_` 有限检查，`run_`/`screen_`/`resume_` 执行与续跑，`analyze_`/`summarize_` 只读分析，其余为被导入的库模块。从项目根目录运行，例如 `python3 -B scripts/stage1/<脚本>.py`；脚本之间按包路径导入（`from scripts.stage1 import ...`）。

## 关键入口

- [run_stage1_formal.py](run_stage1_formal.py)：正式矩阵 prepare/run/resume。
- [run_swe_agent_smoke.py](run_swe_agent_smoke.py)、[run_interlv_agent_smoke.py](run_interlv_agent_smoke.py)、[run_mmbrowsecomp_agent_smoke.py](run_mmbrowsecomp_agent_smoke.py)：三个场景的真实 Agent 入口。

## 新增内容

第一组相关的补充脚本放在本目录。新增文件后在下方登记，并同步更新 [scripts/README.md](../README.md) 的目录表。

## 脚本说明

以下条目自原 `scripts/README.md` 迁入，命令路径已更新。

| 脚本 | 用途 | 用法 |
| --- | --- | --- |
| [run_swe_agent_smoke.py](run_swe_agent_smoke.py) | 单个SWE开发任务的真实模型、命令执行、观察反馈与差异归档 | `python scripts/stage1/run_swe_agent_smoke.py --prepare --config PROJECT_CONFIG_PATH` 显式选择Gemma AR精度配置；推荐命令、预算和验收见[说明](../../docs/research/swe-agent-smoke.md) |
| [check_swe_host.py](check_swe_host.py) | 当前服务器namespace、SWE沙箱工具与固定开发输入的只读预检，独立归档真实退出状态 | `envs/balrog-games/bin/python -B scripts/stage1/check_swe_host.py`；平台/权限变化后先查[本机环境说明](../../docs/research/swe-dev-environment.md)，不加载模型或下载数据 |
| [run_mmbrowsecomp_agent_smoke.py](run_mmbrowsecomp_agent_smoke.py) | 已冻结MMBC开发任务的真实AR模型、搜索和图像反馈入口 | `envs/gemma/bin/python -B scripts/stage1/run_mmbrowsecomp_agent_smoke.py --help`；冻结清单、显式模型/GPU配置与预算见[说明](../../docs/research/mmbrowsecomp-agent-smoke.md)，当前Gemma原题已执行但无新增图像，Qwen待验收 |
| [prepare_benchmark_data.py](prepare_benchmark_data.py) | 固定 SWE dev 下载、MMBC 候选筛选、白名单请求与来源检查 | `envs/gemma/bin/python scripts/stage1/prepare_benchmark_data.py RUN_DIR`；详见 [数据契约](../../docs/research/benchmark-data-contract.md) |
| [prepare_stage1_formal_data.py](prepare_stage1_formal_data.py) | 固定SWE Verified test全部500题与InterLV Level2的224题正式输入；隔离评分字段 | `envs/gemma/bin/python -B scripts/stage1/prepare_stage1_formal_data.py RUN_DIR`；只用于新版本，先记录预算；见[正式实验计划](../../docs/research/stage1-formal-evaluation.md) |
| [prepare_swe_environment.py](prepare_swe_environment.py) | 准备固定开发源码和受限CPU环境 | 入口与预算见[SWE环境说明](../../docs/research/swe-dev-environment.md) |
| [run_web_observation_smoke.py](run_web_observation_smoke.py) | 公开网页和真实图片的四次工具检查；无模型调用 | `envs/gemma/bin/python -B scripts/stage1/run_web_observation_smoke.py RUN_DIR`，先创建记录固定预算的run.json；见[协议](../../docs/research/web-observation-tools.md) |
| [run_search_chain_smoke.py](run_search_chain_smoke.py) | 搜索、访问与原图下载共用预算，保留每轮完整请求；无模型调用 | `envs/gemma/bin/python -B scripts/stage1/run_search_chain_smoke.py RUN_DIR`，先创建固定预算与主机列表的run.json；见[在线检查](../../docs/research/web-observation-tools.md#整体在线工具检查) |
| [probe_search_access.py](probe_search_access.py) | 固定公开查询的初次三入口或区域两入口传输诊断；无模型或原题 | `envs/gemma/bin/python -B scripts/stage1/probe_search_access.py RUN_DIR`，先记录固定变体与预算；见[检查范围](../../docs/research/web-observation-tools.md#搜索接入可行性检查) |

依赖文件 [`requirements-stage1.txt`](requirements-stage1.txt) 是已被替代的旧草案，不是当前安装入口；实际环境由准备脚本和运行包清单确定。

### Agent 输出预算

新准备的 SWE 与 InterLV 请求使用每轮 32768 新 token、65536 总上下文；模型可提前结束，不设置最短输出。Gemma thinking 固定请求回放显式使用 `--gemma-thinking --max-context-tokens 65536`（四路径统一，总时长最多3600秒、单路径最多600秒）；InterLV 准备入口的 `--gemma-thinking` 选择 Gemma 原生推理及独立一次性预约。下文 8192 示例适用于旧的 512 token 轨迹。2026-10-22起，新InterLV单次生成改为120秒；原生工具模式使用下述超时重试组。其他预算与证据见[资源规划](../../docs/research/stage1-resource-setup.md#第一组恢复与输出预算更新2026-10-21)。

- [prepare_interlv_data.py](prepare_interlv_data.py)：离线冻结 InterLV Level 2，使用系统 Python 的 cryptography/Pillow；`python -B scripts/stage1/prepare_interlv_data.py --source-root third_party/InterLV-Search-Bench --output-dir <新版本目录> [--image-root <本地图片目录>]`。不覆盖已有数据，缺图时明确 ready_for_index=false；详见 [计划](../../docs/research/interlv-level2-smoke.md)。

- [build_interlv_index.py](build_interlv_index.py)：真实入口固定完整KB哈希/计数，离线建立新索引；`--asset-manifest`绑定已授权单项排除及全部图片来源，模型加载前校验；用 `envs/interlv-retriever/bin/python`，必须显式 `--device`，GPU 外层 launcher 负责归档与资源选择。

- [run_interlv_agent_smoke.py](run_interlv_agent_smoke.py)：准备与执行单条禁网 Qwen Level 2 轨迹；必须先通过完整KB、图片来源与索引校验；唯一Q5628230缺图可按已授权策略排除，运行中命中则终止该题。`envs/interlv-retriever/bin/python -B scripts/stage1/run_interlv_agent_smoke.py --help`；参数与预算见 [离线计划](../../docs/research/interlv-level2-smoke.md)。

- `build_interlv_index.py --image-batch-size N`：图片batch独立于文本`--batch-size`（默认8），图片CLI上限2048（实际运行仅采用已验证的批量）；先保存text_vectors.npy/text-stage.json，再编码图片，完整manifest最后提交。检索patch投影采用有版本标识的等价线性映射。

- InterLV固定请求回放：`prepare_decode_smoke.py --family qwen --max-context-tokens 8192 --qwen-max-pixels 131072 --requests-jsonl PATH`，保持与Agent实际图片预处理一致；默认Qwen图片上限仍为262144。

- `run_interlv_agent_smoke.py --prepare`：新准备记录冻结`interlv-stateful-tools-v1`工具协议及`decode-with-recovered-actions-v1`验收版本；初始不展示图片查询，工具反馈刷新可用编号，恢复后的错误保留但不直接判整条运行失败。`--additional-trajectory`仍受独占预约及授权快照限制，并检查协议/验收版本一致；历史追加额度已用完，旧授权不能跨协议复用。详情见[InterLV方案](../../docs/research/interlv-level2-smoke.md)。

### Gemma 原生工具模式

`run_swe_agent_smoke.py --prepare --native-tools` 与 `run_interlv_agent_smoke.py --prepare --gemma-native-tools ...` 启用结构化工具调用及原生思考续接；后者隐含thinking，并准备独立的超时重试组。工具声明同时提供给warmup和每轮请求，InterLV每轮按实际图片句柄刷新。旧默认模式保留。

[run_interlv_timeout_retry.py](run_interlv_timeout_retry.py)由上述InterLV原生工具准备入口自动接入：120秒/模型请求，600秒独立加载期限，超时从头重跑，最多3次重试（共4次），成功立即结束。每次独立进程、PID/network namespace、RUN_TAG、日志和工具状态；保留失败产物，组汇总选择成功路径并累计成本。准备后按输出的组`launch.sh`启动，内部`--run GROUP_DIR`不能重复执行。其他错误及外部取消不重试。实际预算、准备命令和CPU验收见[专题](../../docs/research/interlv-level2-smoke.md#两分钟请求超时与整条重试)。

冻结请求回放使用 `prepare_decode_smoke.py --family gemma --gemma-native-tools --requests-jsonl REQUESTS --max-context-tokens 65536`，原生模式必须提供有效工具声明及关联历史。四条Gemma路径使用相同开关；这不是新的真实Agent轨迹。预算和使用记录见[InterLV专题](../../docs/research/interlv-level2-smoke.md#原生工具与思考续接修复实施计划2026-10-21)。

- [prepare_swe_oci.py](prepare_swe_oci.py)：官方镜像摘要固定、开发环境准备及预算/日志归档，见[OCI专题](../../docs/research/swe-oci-environments.md)。

- [run_stage1_formal.py](run_stage1_formal.py)：正式矩阵prepare/run/resume；实际启动条件见[控制器文档](../../docs/research/formal-runner.md)。

- [prepare_stage1_subset.py](prepare_stage1_subset.py)：从既有500/224公开输入固定导出各200题子集，seed=42，仅按ID抽样；`python3 -B scripts/stage1/prepare_stage1_subset.py`，已有目标目录拒绝覆盖，不读取评分或调用模型。当前默认正式入口使用这两个子集。
