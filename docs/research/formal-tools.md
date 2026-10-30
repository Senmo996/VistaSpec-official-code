# 正式轨迹的工具资源

[formal_tools.py](../../sdbench/formal_tools.py) 实现 [正式 runner](formal-runner.md) 所需的 `ToolResources(root, run)`。每次 `start_attempt(benchmark, task_metadata, workspace, log_dir)` 返回独立句柄，提供 `executor(action, remaining_seconds)`、`instructions`、`schema_provider()`、`finalize()`、`mark_archived()` 与幂等 `close()`。`ToolResources.close()` 关闭仍在用的句柄、释放检索资源和专属缓存锁。

只接受 SWE 的环境元字段与 InterLV 的单个整数 `id`；不读取题面、gold patch、test patch 或评分文件。准备阶段发生在 `run_agent` 计时之外，耗时及实际来源随 `preparation` 返回，并记录到运行目录 `tool-resources.json`。续跑先校验已有记录的 run_tag、run_type、完整资源设置和事件结构，再追加事件；不覆盖前一次启动的资源证据，归属或设置不匹配会拒绝续跑。

## 冻结配置

控制器使用 `envs/interlv-retriever/bin/python`。以下路径默认值来自现有 InterLV smoke 的 [input-paths.json](../../outputs/experiments/smoke/interlv-agent/20261022-002750-interlv-agent-gemma-native-tools-ar-0e88a320/input-paths.json)。正式 worker 配置的 `tool_resources` 可显式覆盖对应资源路径。正式运行在任何下载或模型加载前，按 `run.sources` 所含 benchmark 强制要求合法非空 `pins_sha256` 和 `input_sha256`；首次准备相应资源时分别核对实际 pin 文件与完整 `index_snapshot()` 结果，不匹配即停止。检索模型配置唯一使用 `model_path`，拒绝旧 `embedding_model` / `model_dir` 键。

```json
{
  "swe": {
    "pins": "outputs/data/swe-oci/environments-v1/pins.json",
    "tools": "outputs/cache/swe-oci-tools",
    "pins_sha256": "准备验收后的完整 pins.json SHA256"
  },
  "interlv": {
    "index_dir": "outputs/data/interlv-search/mkgw-qwen3-index-v2",
    "kb_file": "outputs/data/interlv-search/mkgw-reconstructed-v6/kgdb.jsonl",
    "image_root": "outputs/data/interlv-search/mkgw-reconstructed-v6/images",
    "asset_manifest": "outputs/data/interlv-search/mkgw-exclusion-v7/manifest.json",
    "model_path": "models/Qwen3-VL-Embedding-2B",
    "device": "cuda:0",
    "attention": "sdpa",
    "offload_between_calls": false,
    "input_sha256": {"index_snapshot 返回的每个相对文件路径": "SHA256"}
  }
}
```

数据、日志和缓存路径必须是项目内实路径，不能通过软链接逃离项目。模型入口只接受已批准的 `models/Qwen3-VL-Embedding-2B`。GPU 检索使用运行记录的 GPU UUID 配置 `CUDA_VISIBLE_DEVICES`；已有不同可见设备配置会拒绝。本模块导入和构造不加载模型。

## SWE 环境与租约

SWE 复用 [OCI 准备模块](swe-oci-environments.md)，从 complete pin 集合选择 metadata 完全一致的官方 digest。首次读取 pin 后再次发现文件摘要变化会停止。项目内已验证的 umoci/skopeo 按既有 API 使用，不修改当前独立环境 smoke 的缓存。

正式资源缓存固定为 `outputs/cache/swe-formal-<RUN_TAG>/`，由 owner.json 和进程生命周期内的独占 flock 管理。一次只保留一个任务 bundle，三种方法共享它。句柄关闭时释放租约；切换任务只在租约为零且取得 prepare.lock 后回收 `bundles/`、`oci/` 和 `copy-tmp/`。删除前检查实路径并将 source/receipt 元数据归档到运行目录 `tool-resource-history/`，缓存内 sources、receipts、外部 pins 和实验结果保留。回收不会触及其它 run 的缓存。

准备硬期限为 1800 秒，保留 runner 原有累计 deadline，不重置总预算。单环境压缩层预算 4 GiB，专属缓存与本 run 全部活跃或保留的 repo/home 副本合计预算 20 GiB，磁盘保留至少 100 GiB；无 GPU 环境准备。运行目录 `tool-workspaces.json` 在复制前持久登记路径，覆盖复制或身份检查中断的副本，续跑恢复登记并继续计量。OCI 准备预算扣除这些副本大小；复制前、身份检查后、每条 Agent 命令前后及补丁导出后检查总量，超限即停止。此检查不是文件系统硬配额，单条命令内的瞬时增长在命令返回后检测。镜像下载、验证、复制、身份检查均在 Agent 轨迹计时之外。底层 OCI 预算与实际下载计量边界沿用 OCI 专题说明。

每次轨迹用 `copytree(copy2, symlinks=True)` 复制 `/testbed`，普通文件不复用 hardlink；原件不被写入。每个 attempt 有独立 home，复制官方 `/root/.bashrc`，运行时显式 source 镜像中的 conda.sh 并激活 `testbed`。

`bwrap` 只读挂载官方 rootfs 到 `/`，只把独立源码和 home 可写挂载到 `/testbed`、`/root`，并创建独立 `/proc`、最小 `/dev`、tmpfs `/tmp`。它使用 user/PID/network/IPC/UTS namespaces、清空环境变量、删除 capabilities；不挂载宿主项目、home、评分文件或 GPU。没有旧 host venv、`PYTHONPATH` 或禁用 pytest 插件的设置。

Agent 开始前，在上述隔离环境中记录原始 `image_head`、`image_tree` 和 `base_tree`。固定 digest 的官方 setup 提交可能改动文件内容或执行位；若 HEAD 不等于任务 base，只有独立工作副本的 tracked/untracked 状态干净且 base 是 HEAD 的祖先时，才在副本执行 `git checkout --detach base`。初始 tree 不同不构成拒绝条件；`checkout_basis` 记录 `clean_workspace`、`base_is_ancestor` 和由两个原始 tree 比较得到的真实 `same_tree`，同时记录 `checkout_to_base`，完全不改只读 rootfs。随后仍严格检查 HEAD 等于 base_commit、git status 在导入前后均干净、`sys.prefix` 为 `/opt/miniconda3/envs/testbed`，并成功导入该仓库模块。缺失 base、非祖先、脏副本或最终身份检查失败均拒绝，不使用任务特定的依赖例外名单。

官方镜像可没有 Git origin：只有 `git config --get remote.origin.url` 返回 1 时记录 `remote=null`；已有 URL 仍必须对应仓库，其他 Git 错误会停止。仓库身份依据准备 receipt 中固定的官方镜像 digest、base commit 与仓库模块导入，检查记录保存此依据及是否配置 remote。已覆盖正式集的 12 个仓库，并保留 marshmallow dev 入口用于基础设施检查。

工具声明为 native `bash` / `finish`，提示为一小时轨迹、没有固定轮数上限；SWE 生成请求只受轨迹剩余时间约束。单命令最多 30 秒、预览 8192 字节。完整命令日志有 64 MiB 上限，超限终止工具并明确失败。超时与取消结束 bwrap 进程组，避免后台任务继续使用轨迹工作目录。

`finalize()` 在工作副本执行 `git add -N`，再相对固定 base commit 导出 `git diff --binary --no-ext-diff --no-textconv`，包含普通未跟踪新文件。补丁先写独立 home 的专用文件，校验普通文件、无链接且不超过 16 MiB 后逐字节复制到 workspace，不把启动消息或 UTF-8 替代字符混入补丁。返回 `artifacts: [{"path": "workspace 内绝对普通文件路径", "name": "patch.diff"}]`，由 runner 在 close 前归档；不使用 gold patch。

runner 只有在 `_archive_artifacts()` 成功返回后调用 `handle.mark_archived()`。随后 `close()` 检查已登记实路径，仅清理本 attempt 的可再生 repo/home，并保留父目录、日志、最终产物和元数据。单独完成 `finalize()` 不代表已归档：缺少归档通知、导出失败或归档失败均保留副本，并纳入后续磁盘预算。SWE 句柄无论归档是否成功均释放 rootfs 租约。

## InterLV 共享索引与独立状态

第一次 InterLV attempt 调用旧入口的 `index_snapshot()`，检查索引、KB 和资产来源；随后用仅含 embedding metadata 的 `LocalIndex` 验证全部向量和图片，再加载一次 `QwenEmbedder` 并核对 metadata。此索引由所有后续 attempt 共享；图片反馈仍保留既有逐次摘要检查。`scripts/stage1/run_interlv_agent_smoke.py` 是代码冻结依赖，正式 runner 必须将它纳入 seal。

每次 attempt 用原有默认构造器新建 `ToolExecutor(index)`，只在正式资源层把该实例的内部 `max_calls` 设为 `math.inf`，取消固定工具调用次数，再包装成 `StatefulInterLVTools`，独立保存句柄、去重集合、调用统计；schema 随该 attempt 当前合法动作变化。该内部值仅参与比较，不写入 JSON，导出的统计仍为有限数值。传入每次工具调用的正有限剩余时间继续由原 executor 校验和执行。只有实际返回过图片后，才声明 `local_image_search`。说明文本使用 native thinking/function call，并明确一小时轨迹、没有固定轮数和工具调用次数；InterLV 单次模型请求仍限 120 秒。检索源码的原始默认值与构造器校验上限均保持 7，其完整 SHA256 继续为索引已固定的 `37aec1c2be870abce6c5cb00ad4edc54a372713dc72ec43ffda7bfd871a3fce1`；预算调整不更改 embedding 代码、索引 metadata 或向量。此前正式资源层 30 次上限仅为旧运行的历史规则。

`interlv.offload_between_calls` 是显式布尔选项，默认 `false` 保持模型常驻原设备。设为 `true` 时必须使用 `device=cuda:0`，模型以原 BF16/attention 配置在 CPU 构造。正式层 `OffloadedEmbedder` 在每次 encode 前把原模型移至 `cuda:0`，调用原 `QwenEmbedder.encode()`，随后无论成功或异常都尝试移回 CPU，并执行 gc 与本进程 `torch.cuda.empty_cache()`。模型迁入失败也走相同清理路径；清理异常不会被吞掉。包装器保留原 metadata 对象，索引绑定的源码摘要与编码方法均不变。初始化事件记录 `offload_between_calls`、`idle_device` 与 `migration_timing`；全部迁移和清理耗时位于工具调用计时内。此策略的真实显存与性能验收需单独 GPU smoke，CPU 替身测试只能验证调用顺序及异常路径。

## CPU 验证和剩余验收

真实工具检查已通过：[官方SWE两次独立沙箱检查](../../outputs/experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/README.md)验证身份、隔离、补丁归档和清理；[GPU检索回迁检查](../../outputs/experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/README.md)验证两次回迁的向量完全一致、两类真实检索动作成功及空闲显存释放。两项均为smoke，四轮Agent共存已通过[六单元集成检查](../../outputs/experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/acceptance.json)。长输入后跨进程allocator交接另由[有界合成检查](../../outputs/experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/README.md)验证。

```bash
envs/interlv-retriever/bin/python -B -m unittest discover -s tests -p test_formal_tools.py -v
envs/interlv-retriever/bin/python -B -m unittest discover -s tests -p test_interlv_retrieval.py -v
```

测试只用合成 metadata 和模型/环境替身，覆盖隔离命令构造、独立文件副本、身份拒绝、补丁字节、归档通知与失败副本续跑计量、缓存锁/租约/回收、强制资源摘要、pin 漂移、一次完整资源加载、跨 attempt 状态隔离及超过 30 次检索成功、剩余时间传递、有限 JSON 统计。真实 CPU 子进程回归验证 leader 已退出时仍终止同组后代。测试类默认阻止真实工具安装、registry 请求、镜像准备和 embedding 模型加载。

一小时、不限轮数策略的 [CPU TDD 证据](../../outputs/experiments/debug/formal-controller-tests/20261022-101747-agent-budget-policy/summary.json)包含 Agent、控制器和正式工具三模块共 101 项通过。真实 `ToolExecutor` 配合合成索引已连续完成 32 次检索，保持调用统计、剩余时间约束与可严格序列化的 JSON 汇总；原始索引适配器 SHA256 未变。正式生效步骤见 [控制器实施计划](formal-runner.md#一小时轨迹与不限轮数2026-10-22-用户变更实施计划)。

这些 CPU 检查不能代替下载后的官方 rootfs 身份/导入与真实 bwrap smoke，也不能代替正式检索模型资源验收。开发中一次 pin 漂移 RED 测试漏掉二次安装 mock，实际下载了 6,905,808 字节的固定工具包；该零网络预算偏差单独保留在相应运行记录，后续复验使用默认禁止真实准备的保护。广泛 InterLV CPU 检查另有一项因控制器环境缺 `cryptography` 失败，本模块没有安装依赖或更改环境。

## 官方安装提交归一化修复计划（2026-10-22）

首个formal Astropy环境在Agent开始前失败：官方SWE-bench安装提交修改1861个文件的执行位，pyproject.toml固定setuptools==68.0.0。base是其祖先且工作树干净；原先要求same-tree的前提过严。来源及差异摘要见[失败运行诊断](../../outputs/experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/environment-diagnosis.json)。

- [x] 对已验证digest的官方rootfs所复制的干净工作副本，允许安装提交tree不同；仍须base为祖先，只在副本checkout到准确base，随后严格验证HEAD/base、干净状态和依赖import。记录原image/base tree和same_tree真实值，不隐去安装差异；dirty/nonancestor继续拒绝。
- [x] CPU先RED/GREEN覆盖安装提交内容/权限差异、dirty/nonancestor/missing-base拒绝和最终base校验；证据见[CPU回归](../../outputs/experiments/debug/formal-controller-tests/20261022-025859-official-setup-checkout-cpu/README.md)。
- [x] 实现冻结后独立规格复核，再进行质量复核，两者均通过；记录位于上述CPU回归的results目录。
- [x] 复用已下载官方Astropy rootfs完成[两次独立环境smoke](../../outputs/experiments/smoke/swe-oci-environments/20261022-025927-swe-official-setup-checkout/README.md)：准确base、干净导入、离线工具、补丁归档及清理通过；无题面/评分/GPU，原rootfs未改变。
- [x] 新建[formal运行](../../outputs/experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/README.md)绑定新证据；旧失败运行保留，不修改其seal或源码快照。工程检查在原03:16:23截止前完成，新运行使用原72小时预算的保守余量。
