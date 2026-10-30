# 当前 BALROG 实验的跨服务器复现

本指南是新服务器的安装与启动入口。协议输入在 [repro/balrog](../../repro/balrog/README.md)；研究问题与指标解释见 [BALROG 任务说明](balrog-easy-games.md)。历史 `prepare_resources.py`、`prepare_environments.py` 和 `run_balrog_formal.py --prepare` 保留原机流程，**新服务器使用本指南的新入口**。

## 1. 复现范围与硬件

用户确认的范围是当前 BALROG 完整复现，历史材料保留。五类游戏各 20 个固定种子，三种解码方法共 300 条轨迹；64 轮、8192 输出 token、温度 0、默认重复惩罚 1、thinking 开启。任务失败和 token 截断保留解码指标，自动进入下一题。每块混合 20 题，方法次序轮换；worker 在块内常驻。

已记录的平台是 Ubuntu 22.04.5 x86_64，Python 3.10.12/3.12.9，A800 80GB，CUDA 12.8 wheel。需要可用的 NVIDIA 驱动、Git、tmux、两个 Python 解释器。其他同架构 Python 补丁版本会被记录，但仍需通过初态与 GPU 检查。运行器等待至少 65000 MiB 空闲显存；小显存卡不能直接运行这个固定配置。三份模型约 35.27 GB（32.85 GiB），另需环境、下载缓存和逐轮原始输出的磁盘空间。

新服务器按相同协议得到的绝对延迟可能因 GPU、驱动和共享负载变化；不要直接把跨硬件耗时差异归因于 SD 方法。固定 seed 和 temperature=0 不保证不同硬件上所有长轨迹逐 token 完全相同，需保留本机检查与运行证据。

## 2. 安装源码与隔离环境

```bash
git clone https://github.com/Senmo996/multimodal_agent_spec.git
cd multimodal_agent_spec
python3 scripts/reproduction/bootstrap_reproduction.py plan

# 安装器单独放在项目环境目录；不需要更改系统 Python 包。
python3.12 -m venv envs/repro-tools
envs/repro-tools/bin/python -m pip install uv==0.13.5

python3 scripts/reproduction/bootstrap_reproduction.py sources
python3 scripts/reproduction/bootstrap_reproduction.py environments \
  --python-games python3.10 --python-gemma python3.12 \
  --uv envs/repro-tools/bin/uv
```

若系统没有 `venv`/`ensurepip`，先由系统管理员安装对应 Python 的 venv 支持，或提供已经安装的 uv 0.13.5 可执行文件。两个 `--python-*` 参数也接受完整解释器路径。安装器自己使用 uv 创建无系统包继承的环境。

默认源码只有 DeepSpec、BALROG、Minigrid-BALROG、baba-is-ai，严格使用 [源码 manifest](../../third_party/manifest.json) 的提交。依赖使用 [完整版本锁](../../repro/locks/README.md)，两套环境隔离，Minigrid/Baba 从固定本地源码安装。已存在且没有安装器标记的环境会被拒绝修改；在已有实验服务器上复现请另建 clone，不要删除旧环境或伪造标记。

每个安装步骤有独立的 `smoke/reproduction-bootstrap` 记录与日志。下载失败保存失败目录和状态，不无限重试。安装器以版本锁和 `uv pip check` 检查依赖；不调用模型或 GPU。

## 3. 恢复模型

```bash
python3 scripts/reproduction/bootstrap_reproduction.py models
python3 scripts/reproduction/bootstrap_reproduction.py verify
```

三份模型从 Hugging Face 的固定 revision 下载，并逐文件核对大小与 SHA256，连同 tokenizer、processor 和 chat template 一起恢复。来源和哈希见 [模型 manifest](../../models/manifest.json)。若 Hugging Face 返回权限错误，先用有目标模型访问权限的账号登录或设置 `HF_TOKEN`，凭据不应写入仓库。无需复制原服务器上的外部模型软链接。

## 4. 本机验收

先检查 100 个初态签名与每题一次合法动作；只使用 CPU，不生成模型输出：

```bash
envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog.py check
```

输出 JSON 给出 `summary` 路径，将它保存为后续 `CPU_SUMMARY`。只有 `check_passed=true`、`exit_code=0`、`samples_checked=100` 才算通过。

然后在**新服务器选定的卡**上进行有限 GPU 检查；以下 `0` 是示例，也可用完整 GPU UUID：

```bash
envs/balrog-games/bin/python -B scripts/reproduction/check_reproduction_decode.py --gpu 0 --launch
```

该命令先创建独立 smoke 记录，再在返回的 tmux 会话启动检查。三个合成请求（文本、单图、多轮双图）在三个方法上各执行一次，每次最多 32 输出 token，最多 3600 秒，不重试。模型文件完整哈希校验发生在 GPU 使用之前；校验失败不会开始推理。查看输出中的日志、状态和 `summary`，直到检查结束；不能仅凭有会话名认为检查已通过。

成功的 GPU summary 保存 9 个响应、6 组精确输出/停止条件/处理器配置对比、有效投机 trace 和环境指纹，将该路径记为 `GPU_SUMMARY`。这是有限工程正确性验收，不代表所有长上下文情况已验证，也不产生正式性能结果。

## 5. 新建正式运行

GPU和两份验收记录必须显式提供。按照2026-10-24用户要求，正式实验默认不设固定运行时限，运行到约定样本完成；样本、轮次、token和错误处理限制仍保留。仅用户明确要求时额外传入`--budget-hours`，截止时间从准备时开始计算。旧运行记录不会被改写。

```bash
envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog.py prepare \
  --gpu 0 \
  --validation "$CPU_SUMMARY" --gpu-validation "$GPU_SUMMARY" --launch
```

不带 `--launch` 时只生成冻结配置；稍后启动：

```bash
envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog.py launch --run-dir "$RUN_DIR"
```

新运行位于 `outputs/experiments/formal/balrog-reproduction/<RUN_TAG>/`，包含 `run.json`、`seal.json`、`config.json`、样本与初态、worker 参数、`summary.json`、`live.json`。日志位于 `outputs/logs/eval/formal/`；stdout 给出会话与路径。准备和启动会拒绝陈旧验收、输入变化、旧运行复用及覆盖已有状态。运行必须通过同一 clone 的两个固定解释器执行。

```bash
tmux ls
cat "$RUN_DIR/live.json"
cat "$RUN_DIR/summary.json"
```

停止时使用该运行记录的具名 tmux 会话；部分指标保留。只有退出 0、300 条轨迹均有终止记录且汇总完整，才算这次正式实验结束。接受率按总接受 token / 总路径提案 token 计算；平均接受长度按总接受 token / 有提案的验证次数计算，不能简单平均各轮比率。任务成功率不作为速度与接受率统计的过滤条件。

## 6. 历史材料与公开仓库边界

仓库保留历史源码、配置、文档、模型/源码来源与 ViSpec/HiViS 的 [本地补丁](../../repro/patches/README.md)。`bootstrap_reproduction.py sources --all` 可恢复历史固定源码及补丁，`models --all` 可恢复全部 manifest 模型；只自动部署当前两套环境。

历史 SWE、MM-BrowseComp、InterLV 依赖不同数据和环境，原文档中的 `outputs/...` 链接指向原服务器归档，不保证在 Git clone 中存在。Git 不分发解密题目、答案、旧模型输出或历史运行日志。InterLV 精确历史恢复还需要约 2.46 GB 重建图片和约 250 MB 索引，以及来源/排除规则；网页重新抓取不能保证相同字节。当前 BALROG 不依赖这些资产。

源码和文档不因发布而移动；原服务器正在运行的实验保留原路径和原预算。`repro/manifest.json` 说明当前固定输入的来源，旧实验结果不会被改名为新实验。

## 验收记录

发布前已在独立导出目录重新下载四个固定源码仓库、从零安装 CPU 游戏环境，43 项测试通过，100 个初态签名和 100 次动作通过；未继承原游戏环境的包。可分发的检查摘要见 [validation.json](../../repro/validation.json)，详细本地记录位于 `outputs/experiments/smoke/repository-reproduction/20261022-191512-repository-reproduction/`。安装工具使用现有独立 uv 0.13.5 可执行文件。Gemma 新环境安装、模型重新下载和新服务器 GPU 执行没有在本次发布检查中实测，必须在目标服务器按上文完成。
