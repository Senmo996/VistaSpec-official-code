# SWE 开发任务的离线执行环境

## 本机启动预检（2026-10-24）

本节为当前8×A40服务器状态；下方2026-10-21记录属于原服务器，不能作为本机已部署证据。[本机预检](../../outputs/experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/summary.json)于20:13退出1，尚未运行真实SWE Agent或官方评分，GPU调用、模型调用及下载均为0。空闲GPU0/5可供后续双卡FP32检查，现有BALROG任务未中断。

[原始证据](../../outputs/experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/evidence.json)显示当前Ubuntu24.04容器采用`docker-default (enforce)`和seccomp过滤，当前账户无有效capabilities。单独创建user namespace，以及联合user/mount/PID/network/IPC/UTS namespaces，均真实返回`Operation not permitted`。内核user namespace开关为1且数量限额非零，因此不能通过仅修改这两个数值认定问题解决；具体拒绝规则需宿主机/容器平台检查，不能仅由profile名称归因。

本机未安装`/usr/bin/bwrap`，也没有Docker/Podman CLI或已挂载的常见容器socket。项目的开发沙箱和官方rootfs沙箱都使用bwrap及namespace隔离，安装Python包或只补bwrap二进制不足以解决已观测到的权限拒绝。SWE dev数据、固定源码快照、专用CPU依赖和旧入口要求的系统Python3.10也未迁入；Gemma模型已有，但SWE推理链路尚未验收。旧smoke入口还绑定原GPU UUID和单卡65GB门槛，后续应显式适配本机双卡与现有解释器，并单独记录，不改正在运行的BALROG源码。

继续条件是由平台提供支持该隔离方案的执行环境，或提供可用的独立Docker/Podman任务执行环境。平台调整后先重新执行：

```bash
envs/balrog-games/bin/python -B scripts/stage1/check_swe_host.py
```

此命令只归档实际namespace操作、工具和路径可用性，不加载模型、不下载数据、不修改安全策略。隔离条件就绪后，再恢复固定dev数据/环境、执行真实仓库测试和模型→命令→观察反馈smoke；工程链路通过与修复正确率/官方评分分开验收。正式实验沿用用户不设固定运行时限的要求，有限smoke仍明确样本、步骤及故障检测边界。

## 原服务器开发环境记录

此环境只用于官方 SWE-bench Lite `dev` 中的 `marshmallow-code__marshmallow-1359`。2026-10-21 已完成 Python 导入、911 项原仓库测试收集、3 项原测试执行及操作系统隔离探测；未调用模型，也未运行官方 SWE 评分。

## 固定输入与实际环境

| 项目 | 固定值或入口 |
| --- | --- |
| 仓库 | `marshmallow-code/marshmallow` |
| base commit | `b40a0f4e33823e6d0f341f7e8684e359a99060d1` |
| dataset setup commit | `8b3a32614fd4a74e93e9a63a042e74c1fea34466`，仅记录，未执行官方安装流程 |
| 数据元信息 | [SWE dev manifest](../../outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/manifest.json) |
| 只读源码及依赖 | [版本 v2](../../outputs/data/swe-bench-repositories/marshmallow-b40a0f4e3382-v2/README.md) |
| 文件哈希和下载来源 | [source manifest](../../outputs/data/swe-bench-repositories/marshmallow-b40a0f4e3382-v2/manifest.json) |
| Python 环境 | [envs/swe-marshmallow-py310](../../envs/swe-marshmallow-py310/README.md)，Python 3.10.12 |
| 实际依赖 | [environment.json](../../outputs/experiments/smoke/swe-environment/20261021-012321-swe-marshmallow-environment/environment.json) |

使用 GitHub codeload 下载固定 base commit，archive SHA-256 为 `b0d63822614239fc3a5c6eceade8c0517d6934b27b033417a665de66ad1dbe24`，78 个原始文件逐一记录 SHA-256。源码文件权限为 0444、目录为 0555；上游目录结构和文件内容保持原样。只读取 dev manifest 的环境元信息，没有读取或应用 gold patch、test_patch，也不把原始评分 Parquet 挂载进执行环境。

上游固定版本的 [setup.py](https://github.com/marshmallow-code/marshmallow/blob/b40a0f4e33823e6d0f341f7e8684e359a99060d1/setup.py) 将 pytest、pytz、simplejson 列为 tests extra。实际固定为 pytest 7.4.4、pytz 2024.2、simplejson 3.19.3 及其小型依赖。系统 Python 没有 ensurepip，采用 `venv --without-pip`，再从 `/usr/share/python-wheels/` 的既有 pip/setuptools wheel 离线安装；未修改共享基础环境、未安装系统包。测试直接从副本的 `src/` 导入 marshmallow 3.0.0。

准备预算为无 GPU、无模型、无付费调用，新增下载总计不超过 100 MiB、每个资源最多两次尝试、准备运行最长 600 秒。两次资源准备实际下载合计 **1,387,198 字节**，耗时分别 14.28 和 10.67 秒。随后纯验证运行无下载、无安装，耗时 2.76 秒。

## 工具接口

[sdbench/swe_tools.py](../../sdbench/swe_tools.py) 只使用 Python 标准库和系统 `/usr/bin/bwrap`。控制器持有宿主路径，Agent 仅提供命令内容。

```python
from sdbench.swe_tools import Sandbox

tools = Sandbox(
    workspace="/absolute/project/outputs/tmp/smoke/<RUN_TAG>/repo",
    python_env="/absolute/project/envs/swe-marshmallow-py310",
    log_dir="/absolute/project/outputs/logs/other/smoke",
)
observation = tools.run(
    ["/bin/bash", "-c", "pytest -q tests/test_decorators.py"],
    cwd=".",
    timeout_seconds=30,
    max_output_bytes=8192,
)
```

`workspace` 必须是当前项目 `outputs/tmp/<smoke|debug|formal>/<RUN_TAG>/repo` 的实目录，环境必须是 `envs/` 下以系统 Python 3.10 创建的 venv。`cwd` 拒绝绝对路径、`..` 和指向仓库外的软链接。每次 Agent 运行须从只读原件复制到新的独立工作目录，并将副本的目录和文件增加 owner 写权限；不能直接将原件作为可写 workspace。

返回字段为 `argv`、`cwd`、`exit_code`、`timed_out`、`elapsed_seconds`、`output`、`output_bytes`、`truncated`、`log_path`。`output` 是 stdout/stderr 合并后的 UTF-8 预览，默认最多 8192 原始字节，截断边界的不完整 UTF-8 字节忽略；完整原始字节流保留在 `log_path`，不挂载给 Agent。超时必须在 `(0, 300]` 秒，输出上限必须在 `[0, 1048576]` 字节。日志名带时间戳和随机唯一标识，以独占模式创建。

bwrap 新建 user、PID、network、IPC 和 UTS namespace，清空宿主环境变量、删除 capabilities，创建独立 `/proc`、最小 `/dev` 和临时 `/tmp`。只读挂载系统 `/usr`、`/bin`、`/lib`、`/lib64` 及指定 venv；唯一持久可写挂载是单次 `/workspace`。没有项目根、用户 home、凭据、模型、原始评分数据或 GPU 设备挂载。`HOME` 指向空临时目录，pytest 第三方插件自动加载关闭。命令在独立进程组执行，超时终止进程组；bwrap 的 PID namespace 与 die-with-parent 保证其后代退出。

当前接口没有 cgroup 内存/磁盘配额和 seccomp 系统调用过滤；完整日志的磁盘量也不由返回预览上限限制。它是受限开发任务的最小 CPU 环境，不是官方 SWE Docker harness，也不代表已通过全部原仓库测试。宿主 venv 使用 `bin/python -m pytest`；沙箱中的 `pytest` 入口已改为通过沙箱 PATH 选择 Python。

## 验证证据与复用

- [来源校验修复后的复验](../../outputs/experiments/smoke/swe-environment/20261021-014102-swe-marshmallow-environment/summary.json)与[真实退出状态](../../outputs/logs/other/smoke/20261021-014102-swe-marshmallow-environment.20261021-014102-89b33a.status)：退出码 0，911 项收集、3 项原测试和隔离检查通过，0 下载、0 安装；[source-validation.json](../../outputs/experiments/smoke/swe-environment/20261021-014102-swe-marshmallow-environment/source-validation.json)记录固定任务身份、manifest SHA-256、文件清单摘要及 78 个源文件的执行前校验结果。
- [最终源码冻结后的复验](../../outputs/experiments/smoke/swe-environment/20261021-012647-swe-marshmallow-environment/summary.json)与[真实退出状态](../../outputs/logs/other/smoke/20261021-012647-swe-marshmallow-environment.20261021-012647-420376.status)：退出码 0，911 项收集、3 项原测试及隔离检查再次通过；run.json 记录最终源码哈希，0 下载、0 安装。
- [成功 smoke summary](../../outputs/experiments/smoke/swe-environment/20261021-012321-swe-marshmallow-environment/summary.json)：911 项收集，3 项原测试通过，退出码 0。
- [真实 status](../../outputs/logs/other/smoke/20261021-012321-swe-marshmallow-environment.20261021-012321-11b321.status)、[launcher 日志](../../outputs/logs/other/smoke/20261021-012321-swe-marshmallow-environment.20261021-012321-11b321.launcher.log)、[逐命令及日志入口](../../outputs/experiments/smoke/swe-environment/20261021-012321-swe-marshmallow-environment/commands.json)。
- 隔离实测：宿主项目根、真实 home、host-only sentinel、数据 manifest、`/dev/nvidia0` 及 `/proc/1/root` 拼接的宿主路径均不可见；对公网 IP 的 TCP 连接失败。
- [CPU 回归测试](../../tests/test_swe_tools.py)：23 项通过。除工具隔离边界外，覆盖错误任务/提交、manifest 漂移、源文件篡改/缺失/新增/链接、已有工作副本修改，以及精确的 pytest 缓存例外。新增快照检查先在旧实现得到 11 个失败断言，再通过修复。

复验创建阶段校验固定任务、仓库、base/setup commit 和版本，将资源 manifest 的 SHA-256 固定在新 run.json。执行阶段再次核对 manifest 身份和哈希，按清单核验原件的完整文件集合、字节数、每文件 SHA-256、只读权限，并拒绝软链接、硬链接、特殊文件和未列出的目录；检查在构造 Sandbox 前完成。新副本复制后及已有副本也必须通过同一内容校验，已有副本的修改不会被标为原测试验证通过。

工作副本仅允许额外存在五个可再生 pytest 缓存文件：`.pytest_cache/.gitignore`、`.pytest_cache/CACHEDIR.TAG`、`.pytest_cache/README.md`、`.pytest_cache/v/cache/nodeids`、`.pytest_cache/v/cache/stepwise`。实际忽略的文件写入 `workspace_validation.ignored_cache_files`；缓存目录中的其他文件、Python 源码和链接同样拒绝，不会删除现有缓存。旧运行不回写；需要复验时重新用 `--create --verify-existing` 固定当前 manifest。

原测试执行有一条上游 distutils 弃用警告，三项检查仍正常退出。收集命令显式传入 `-o addopts=`，使上游 setup.cfg 的 verbose 选项不干扰 node ID 解析；实际三项测试保留上游默认设置。

首次资源准备因 wheel 标签筛选太窄，拒绝 pytz 的 `py2.py3` wheel，见[失败汇总](../../outputs/experiments/smoke/swe-environment/20261021-012002-swe-marshmallow-environment/summary.json)。第二次已完成环境安装及 911 项收集，但旧后处理未识别 verbose 输出，见[失败汇总](../../outputs/experiments/smoke/swe-environment/20261021-012148-swe-marshmallow-environment/summary.json)。二者状态和产物均保留；后续检查作为新的纯验证 smoke 归档。

复用现有资源时先生成新的 run.json 与 launcher：

```bash
/usr/bin/python3.10 -B scripts/stage1/prepare_swe_environment.py --create \
  --version marshmallow-b40a0f4e3382-v2 --verify-existing
```

按照输出的 `launch_command` 以具名 tmux 启动，随后检查该 RUN_TAG 的日志、status 和 summary。准备脚本不会覆盖已有资源版本或 venv。回归检查：

```bash
/usr/bin/python3.10 -B -m unittest discover -s tests -p test_swe_tools.py -v
```

新机器的资源安装入口为 `--create`；需要新的明确资源版本时使用 `--version`。所有临时副本放在当前项目 `outputs/tmp/`，运行日志保存在 `outputs/logs/other/smoke/`。
