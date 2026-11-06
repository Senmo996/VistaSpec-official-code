# scripts —— 脚本

## 用途

项目的安装、数据准备、检查、实验运行与分析脚本。脚本从项目根目录运行，路径基于脚本自身位置解析。各脚本的详细说明在所属子目录的 README 中维护，本页只负责导航、通用约定和路径映射。

新服务器复现只需要 [reproduction/](reproduction/README.md) 中的 `bootstrap_reproduction.py`、`reproduce_balrog.py` 和 `check_reproduction_decode.py`，完整命令见[复现指南](../docs/research/cross-server-reproduction.md)。其他目录中的旧准备入口保留历史用途，部分包含原机路径或默认 GPU，不用于新服务器安装。

## 子目录

按实验主题分类，与 [docs/research/](../docs/research/README.md) 的专题和 `outputs/experiments/` 的主题名对应。

| 目录 | 内容 | 对应专题 |
| --- | --- | --- |
| [reproduction/](reproduction/README.md) | 实验一 BALROG 复现主线：新服务器安装、CPU/GPU 检查、正式运行器，本机 A40 双卡复现、恢复与输出分析（20个） | [跨服务器复现](../docs/research/cross-server-reproduction.md)、[8×A40双卡复现](../docs/research/a40-paired-reproduction.md) |
| [alfworld/](alfworld/README.md) | 实验一 ALFWorld 文本 Agent：环境与数据准备、文本接口、开发检查和正式运行（8个） | [ALFWorld文本接入](../docs/research/alfworld-text-experiment.md) |
| [success_subset/](success_subset/README.md) | 实验一扩充：成功任务筛选、复核、续跑和条件性能分析（7个） | [成功任务筛选](../docs/research/success-conditioned-agent.md) |
| [multimodal_transfer/](multimodal_transfer/README.md) | 实验二 Qwen2.5-VL + HiViS / HiViS＋ViSkip（含历史 MSD）：资源、后端检查、ScienceQA、BALROG 历史回放、失败轨迹扩充与全量统计 | [多模态SD迁移方案](../docs/research/multimodal-agent-transfer.md) |
| [image_ablation/](image_ablation/README.md) | BALROG 去图对照：同一冻结请求带图/去图的三方法回放、数据冻结、续跑调度与统计绘图 | [BALROG去图对照](../docs/research/balrog-image-ablation.md) |
| [decode/](decode/README.md) | 跨实验的解码矩阵、固定请求回放、资源/环境准备与数值诊断（8个） | [持久worker](../docs/research/persistent-worker-client.md)、[实施计划](../docs/research/unified-sd-implementation-plan.md) |
| [stage1/](stage1/README.md) | 第一组 SWE / InterLV / MM-BrowseComp 的数据、工具、Agent smoke 与正式控制器，均已停止（16个脚本及旧依赖草案） | [第一组正式规模实验](../docs/research/stage1-formal-evaluation.md) |
| [balrog_sglang/](balrog_sglang/README.md) | BALROG/Crafter 与 SGLang 早期接入 smoke（3个） | [SGLang接入](../docs/research/balrog-sglang-integration.md) |
| [common/](common/README.md) | 被多个实验目录导入的运行归档工具 `alfworld_runs.py` | — |

Python 自动生成的 `__pycache__/` 是可再生缓存，不纳入目录说明。

## 根目录文件

| 脚本 | 用途 | 用法 |
| --- | --- | --- |
| [fetch_papers.sh](fetch_papers.sh) | 按 [`refs/papers/manifest.tsv`](../refs/papers/manifest.tsv) 从 arXiv 批量下载论文 PDF（幂等） | `bash scripts/fetch_papers.sh [DELAY秒]` |
| [launch_job.sh](launch_job.sh) | 执行任务并在退出时保存真实状态，拒绝覆盖旧状态；各实验共用的 launcher | `bash scripts/launch_job.sh RUN_TAG STATUS_FILE COMMAND...` |

## 运行与导入约定

- 运行：在项目根目录执行 `python3 -B scripts/<目录>/<脚本>.py ...`，或用对应环境的解释器，例如 `envs/gemma/bin/python`。
- 导入：`scripts` 及其子目录是命名空间包。脚本先把项目根目录加入 `sys.path`（`ROOT = Path(__file__).resolve().parents[2]`），再按完整包路径导入，例如 `from scripts.common.alfworld_runs import ...`、`from scripts.decode.run_decode_matrix import ...`。不要再把 `scripts/` 或子目录本身加入 `sys.path` 后用裸模块名导入。
- 长任务：项目复用 [launch_job.sh](launch_job.sh) 记录命令、真实退出码和完成时间；各 prepare 入口生成独立运行目录及 launcher。[decode/run_decode_matrix.py](decode/run_decode_matrix.py) 负责串行 worker 及 GPU 显存等待，Agent 入口调用同一等待函数。实际日志、状态和资源预算写入各 run.json，无需另建重复的 launch_experiment.sh 或等待脚本。
- Shell 脚本用 `set -euo pipefail`，失败时给出非零退出码并写入状态文件；长任务用具名 `tmux` 会话，日志写入 `outputs/logs/<purpose>/<run_type>/`。
- 许多入口不解析 `--help`，会把第一个参数当作运行目录或子命令直接执行。查看用法请读对应子目录 README 或源码中的 argparse 定义。

## 新增内容

新脚本放入对应实验主题的子目录，并在该子目录 README 登记；新的独立实验主题新建子目录（目录名用下划线，便于作为包导入），同时更新上面的目录表。只有被多个主题共同导入的辅助模块放入 `common/`。

## 2026-10-30 目录整理与路径映射

原先 86 个脚本平铺在本目录，已按上表移入子目录（`git mv`，文件内容只改了导入、根路径和路径字符串）。以下是旧路径 `scripts/<文件>` 到新位置的映射：

| 新目录 | 移入的文件 |
| --- | --- |
| `reproduction/` | analyze_balrog_outputs.py, bootstrap_reproduction.py, cache_reproduction_torch.py, check_balrog_game_installation.py, check_balrog_native_generation.py, check_balrog_recovery.py, check_gemma_official_sampling.py, check_paired_capacity.py, check_paired_placement.py, check_reproduction_cpu_units.py, check_reproduction_decode.py, download_reproduction_models.py, prepare_reproduction_host.py, repair_reproduction_sources.py, reproduce_balrog.py, reproduce_balrog_parallel.py, run_balrog_auto_recovery.py, run_balrog_formal.py, run_balrog_reserved_pair.py, run_paired_reproduction.py |
| `decode/` | diagnose_gemma_logits.py, diagnose_gemma_nonfinite.py, diagnose_qwen_logits.py, prepare_decode_smoke.py, prepare_environments.py, prepare_resources.py, probe_gemma_attention.py, run_decode_matrix.py |
| `alfworld/` | alfworld_formal.py, alfworld_text.py, check_alfworld_formal.py, check_alfworld_text.py, prepare_alfworld.py, prepare_alfworld_data.py, run_alfworld_formal.py, run_alfworld_text.py |
| `success_subset/` | analyze_pilot1.py, analyze_success_performance.py, profile_running_gpus.py, resume_success_screen.py, screen_success_tasks.py, screening_recovery.py, summarize_agent_results.py |
| `multimodal_transfer/` | analyze_cycle_progress_cache_compare.py, analyze_cycle_progress_current.py, prepare_stage2_ai2d.py, run_ai2d_experiment.py, analyze_cycle_progress.py, extend_cached_failures.py, analyze_hivis_screening.py, check_hivis_agent.py, check_hivis_backend.py, check_hivis_vision_recovery.py, check_msd_backend.py, check_multimodal_stage2.py, check_stage2_agent.py, check_stage2_format.py, check_stage2_static.py, prepare_hivis.py, prepare_msd_viskip.py, prepare_multimodal_stage2.py, prepare_stage2_gemma_priority.py, prepare_stage2_history.py, prepare_stage2_scienceqa.py, resume_stage2_balrog.py, run_hivis_experiment.py, run_stage2_history.py, run_stage2_static.py, screen_stage2_balrog.py, stage2_history.py, stage2_recovery.py, stage2_runs.py |
| `stage1/` | build_interlv_index.py, check_swe_host.py, prepare_benchmark_data.py, prepare_interlv_data.py, prepare_stage1_formal_data.py, prepare_stage1_subset.py, prepare_swe_environment.py, prepare_swe_oci.py, probe_search_access.py, requirements-stage1.txt, run_interlv_agent_smoke.py, run_interlv_timeout_retry.py, run_mmbrowsecomp_agent_smoke.py, run_search_chain_smoke.py, run_stage1_formal.py, run_swe_agent_smoke.py, run_web_observation_smoke.py |
| `balrog_sglang/` | manage_balrog_sglang_smoke.py, run_balrog_sglang_smoke.py, run_crafter_agent_smoke.py |
| `common/` | alfworld_runs.py |

`launch_job.sh` 与 `fetch_papers.sh` 留在本目录。

历史记录保持原样：`outputs/` 下各运行的 run.json、launcher 和 source_hashes，以及 [repro/history/](../repro/history/) 和 [repro/validation.json](../repro/validation.json)，仍记录当时的平铺路径，按上表对应到新位置。正式运行在启动前会按路径核对源码哈希（例如 `reproduction/reproduce_balrog.py` 的 `source_hashes`）；本次整理后，旧的 CPU/GPU 检查记录不能直接用于新的正式启动，需要先重新运行对应检查。旧运行的续跑同样需要先新建恢复检查。

- MiniWoB++8条开发试跑入口见[multimodal_transfer](multimodal_transfer/README.md)：固定浏览器准备、真实网页可达性检查、缓存AR/HiViS闭环与回放。

- MiniWoB显式分析提示修改后的GPU验收：[check_miniwob_protocol.py](multimodal_transfer/check_miniwob_protocol.py)，四类开发截图的AR/HiViS输出与动作检查。
