# Stage 1 正式批量控制器

入口为 [run_stage1_formal.py](../../scripts/stage1/run_stage1_formal.py)，实现为 [formal_run.py](../../sdbench/formal_run.py)。它将全部公开任务输入、方法配置和执行顺序冻结后，逐块运行真实工具轨迹。持久 worker 协议见 [persistent-worker-client.md](persistent-worker-client.md)。该控制器不读取评分私有文件，也不计算答案准确率。

## 冻结与运行入口

准备命令只读公开数据并创建新的运行目录，不加载模型、不启动工具或 GPU。正式数据范围固定为 SWE Verified 200 题和 InterLV Level 2 200 题，各运行 AR、EAGLE3、DFlash，共1200个题目×方法运行项（400道独立题目，不含重试）。两个子集seed=42，仅按ID抽样，三方法共用；原500/224输入与旧运行保留。`smoke` 可使用更小的合成公开数据，但不会被改标为正式结果。

```bash
envs/interlv-retriever/bin/python -B scripts/stage1/run_stage1_formal.py prepare \
  --workers /absolute/path/to/validated-three-workers.json \
  --run-type formal \
  --total-seconds 259200 \
  --run-tag YYYYMMDD-HHMMSS-stage1-live-agent
```

`--workers` 和累计墙钟预算必须显式给定。默认公开输入分别为 `outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1-n200-seed42-v1/` 与 `outputs/data/interlv-search/307187ff12ce-level2-formal-v2-n200-seed42-v1/`；可通过 `--swe-data`、`--interlv-data` 显式指定。命令仅输出运行路径、计划规模及 `launch.sh` 路径，不打印题面。

准备完成后，运行目录中的 `launch.sh` 会创建具名 tmux 会话，并输出会话名、RUN_TAG、LAUNCH_ID、启动日志、状态和结果路径。每次调用生成新的 LAUNCH_ID。`run` 和 `resume` 均先取得同一个内核文件锁，恢复时跳过已完成、已排除或超时重试耗尽的矩阵单元。

```bash
bash outputs/experiments/formal/stage1-live-agent/<RUN_TAG>/launch.sh
```

直接调用适用于已有调度器或 CPU 注入测试；真实长任务优先用上述 launcher：

```bash
envs/interlv-retriever/bin/python -B scripts/stage1/run_stage1_formal.py resume \
  --run-dir outputs/experiments/formal/stage1-live-agent/<RUN_TAG>
```

启动后应结合 tmux、worker 进程、wait 日志和持续更新的 `summary.json` 确认真正开始。launcher 用独占重定向拒绝覆盖日志；控制器尚未写出状态就退出时，launcher 仍记录真实退出码与完成时间。

## 三 worker 配置与验收绑定

配置文件结构如下。`workers` 沿用现有矩阵的 `name`、`python`、`min_free_mib`、`config` 格式，恰好按 `ar`、`eagle3`、`dflash` 顺序提供三个 worker；native_generate 仅用于另行验收，不能成为正式方法。

```json
{
  "controller_python": "envs/interlv-retriever/bin/python",
  "workers": ["三个完整 worker 对象；此处仅示意结构"],
  "validation": {
    "status": "passed",
    "workers_sha256": "workers 数组的规范 JSON SHA256",
    "evidence": [{"path": "实际验收汇总路径", "sha256": "该文件 SHA256"}]
  },
  "tool_resources": {},
  "warmup_requests": []
}
```

生成设置可在workers文档顶层显式提供`generation_overrides={"temperature":0.0,"repetition_penalty":1.08}`，只支持这两项。温度始终必须为0，重复惩罚为有限且不小于1的数值。省略该字段时保留原请求设置。覆盖值应用于两个场景的所有初始请求、后续历史请求和预热，并写入run.json。formal需额外提供`validation.generation_overrides_sha256`，为规范化后的两个键的规范JSON哈希；变更后必须绑定新验收，旧哈希拒绝放行。[重复循环修复](gemma-greedy-repetition.md)维护当前候选与证据。

规范哈希为 `canonical_sha256(workers)`，使用 `json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)` 的 UTF-8 字节。配置或证据改变后，旧的 passed 不能放行。三个方法必须共享目标模型、版本、设备、文本/视觉精度、注意力设置及 65536 context；具体数值由此前真实 GPU 验收确定，控制器不会选取未验收默认设置。

`controller_python` 必须显式给定并写入启动命令；控制器使用检索环境，Gemma仍由独立worker解释器加载。`tool_resources` 原样冻结并传给工具资源层。`warmup_requests` 可包含事先固定的合成图像请求（当前候选使用224×224合成渐变图，实际解码8 token）；禁止将真实评估题目用作 warmup。固定默认 warmup 是不含题面的零 token 加载请求，然后是禁 EOS 停止的 8 token 文本请求；未实际生成至少 8 token 会停止。

`run.json`、完整 `plan.json`、请求、任务元数据、方法配置和 launcher 的哈希保存在 `seal.json`。运行还重新核对原公开文件、manifest、workers 配置、验收证据及全部递归 `sdbench/*.py`、实际入口脚本的哈希；包括 `prepare_swe_oci.py`、`run_interlv_agent_smoke.py`、DeepSpec 与 Qwen3-VL-Embedding 的 Python 源码和 `third_party/manifest.json`，保留上游版本与本地变更的证据。实际目标、草稿及检索模型的配置、tokenizer、generation、processor和权重文件均记录SHA256与文件清单；formal要求权重匹配已验证的models/manifest.json，准备和启动各校验一次。新增模型文件也拒绝，避免自动loader选择发生变化。代码或输入变化后必须建立新运行，不能把现有运行静默切换到新配置。

## 固定顺序、预算与恢复

- benchmark顺序由workers文档顶层`benchmark_order`给定并冻结到run.json/plan.json；必须恰好各出现一次，省略时沿用历史SWE优先。当前用户指定`["interlv-level2", "swe-bench-verified"]`，先完成InterLV再进入SWE。SWE 每 1 题为一块，InterLV 每 16 题为一块；保持各 manifest 的任务顺序。SWE 的三个方法依次复用同一题 rootfs，handle.close 释放租约后，工具层可在下一题清理不用的可再生缓存，遵守专用单任务 OCI bundle/20 GiB 的资源约束。
- 每块轮换方法顺序：AR/EAGLE3/DFlash、EAGLE3/DFlash/AR、DFlash/AR/EAGLE3。每个方法块共享一个持久 worker，每题仍新建工具状态及对话历史。SWE 每题更换方法引起的 worker 加载成本单列记录，InterLV 同一方法跨块内任务不重载。
- GPU 固定为物理 GPU 3 的 UUID `GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7`。空闲显存检查复用既有 `wait_gpu`，阈值来自验收 worker 配置；共享检索资源的显存应计入该阈值。
- 当前SWE与InterLV均取消单次生成和整条轨迹时限，formal不设轮数上限。每次输出上限2048 token（含思考、工具调用、正文和特殊token）。首次加载600秒、预热每请求120秒、SWE工具命令自身30秒及原累计资源预算独立保留；native tools与thinking继续启用。
- 新冻结预算使用两个benchmark的请求秒数均为null、`task_seconds=null`、`max_turns=null`、`max_new_tokens=2048`、`timeout_retries=0`。客户端None表示没有请求截止时间，Agent的None表示没有轨迹截止时间；单独的全局累计资源预算仍生效。
- smoke 默认最多 30 轮，可在 workers 文档顶层显式设置整数 `smoke_max_turns=1..30`；formal 出现此字段即拒绝。Agent 的 `max_turns=None` 表示不限轮数，有限轮数只接受 1..30；`max_seconds=None`表示无轨迹截止时间；有限值只接受不超过3600的正有限数字，拒绝bool、NaN和Infinity。
- 当前每个任务×方法只尝试一次。达到输出上限时先完整保存该响应再以`output_token_limit`结束；上下文超限等普通生成失败、终止性工具错误也保存已测指标并进入下一题。不会整条重试。协议损坏、NaN、资源准备/归档故障和用户中断仍停止控制器并留证。
- 协议/数值损坏、初始化、工具资源准备或清理错误仍停止并要求诊断；普通生成错误（含上下文超限）与已返回的终止性工具错误按上一条进入下一题。普通action/解析错误仍允许Agent在后续轮次自行恢复。
- 累计墙钟预算包含等待、加载、warmup、工具准备、轨迹和清理。恢复不重置预算；先前 launch 缺失结束状态时，保守计入从启动至当前的墙钟时长。预算耗尽返回 75；控制器不自动追加预算。
- SIGINT/SIGTERM/SIGHUP 走留证清理；已存在但没有 summary 的 attempt 在恢复时记为异常中断并停止诊断。不得当作无成本的未运行任务。

正式轨迹正常完成由 `finished` 标记；有限轮数 smoke 也将 `turn_limit` 视为检查完成。两者均须没有 timeout/model_error；不要求答案正确。旧正式结果可能保留当时 30 轮上限的 `turn_limit`，不可并入新预算结果。`asset_dependency_excluded` 单列为排除，不计为完成。退出码 0 仅代表所有计划单元都已遍历到终态，仍可能含超时耗尽或资产排除。

## 工具资源接线

`ToolResources(root: Path, run: dict)` 延迟导入自 `sdbench.formal_tools`，构造时可加载跨题复用的 benchmark 资源。`run['sources'][benchmark]` 含公开 dataset 目录、完整 manifest 和 task_count；`run['tool_resources']` 是显式资源配置。

每条尝试调用：

```python
handle = resources.start_attempt(benchmark, task_metadata, workspace, log_dir)
# handle.executor(action, remaining_seconds)
# handle.instructions: str
# handle.schema_provider() -> native tool schemas
# handle.finalize() -> dictionary
# handle.close()
```

SWE metadata 保持公开记录的 `instance_id` 字符串，InterLV metadata 保持公开记录的整数 `id`；匹配 manifest 时仅将 ID 转为字符串。workspace 固定为 `outputs/tmp/<run_type>/<unique-attempt-tag>/repo`；新副本/隔离环境由工具层创建。

工具导出通过 `finalize()` 返回 `artifacts: [{"path": "workspace 内绝对路径", "name": "patch.diff"}]`。控制器在 close 前复制至该 attempt 的 `artifacts/`，保存 SHA256 与字节数，最终 summary 只引用归档路径。文件名不能包含目录跳转，源路径不能逃出本 attempt workspace；归档成功后调用 handle.mark_archived()，随后 close 才可清理可再生工作副本；导出或归档失败保留副本。整个工具状态最终均由 resources.close() 清理。

`run_agent` 需支持 `request_prefix=`。控制器为每个 run/task/method/attempt 传唯一前缀，原始 worker JSONL 继续保存完整响应；解析视图仅将原 token 按 `skip_special_tokens=False` 解码，并移除末尾已验证 EOS，不改写原 worker 产物。

## 产物与统计

`results/attempt-*/` 每次独立保存 `attempt.json`、原始 requests/events、工具导出和 summary。worker JSONL 与日志按 launch/block/session 独占命名；attempt 记录 request_prefix、worker_session 与 worker_output，支持跨题共享 worker 后逐条追溯。每次 attempt 后原子更新运行 summary。

汇总提供总体与`by_benchmark_method`分组，区分完成、长度截断limited、超时、排除、其他失败和待运行。**主统计为all_attempts，与任务成功无关**；selected_attempts仅作完成轨迹的附加视图。每个请求另存`model-metrics.jsonl`，保留原始timings/metrics、trace复算指标和错误状态；attempt summary的`response_measurements`保留同一记录，运行汇总提供各时间项的known_seconds、覆盖数量、缺失数量及同一响应集合的token/s。失败响应有有效数据时保留实测token与worker时间，不因任务失败置空；未返回或证据无效的请求才标为未知，已有known值继续保留。异常中断也保留已完成轮次及工具计时。

接受统计读取公共 `summarize_cycles`：接受率为 `sum(accepted_committed) / sum(proposed_path_token_count)`，平均接受长度为 `sum(accepted_committed) / sum(verification_cycle_count)`，分母为零记 null。不平均逐请求比率。初始化/warmup 在 `initialization` 和各 launch worker 状态中单列，不进入正式轨迹指标。不同方法 live trajectory 的输出长度可能不同，不据此宣称等工作量 speedup。

## CPU 验证与交付边界

### 历史：有限轮次的集成 smoke（2026-10-22，预算变更前）

以下为预算变更前的历史证据。完整开发轨迹已验证请求120秒超时、25轮真实交互、1200秒轨迹deadline、整条重试及失败归档；它不代表任务完成。当时六个task-method集成检查仅限制Agent循环为4轮，沿用相同模型、原生thinking/tools、120秒请求及初次加3次重试；当时正式固定30轮。`turn_limit`在该smoke中仅证明有限轮次接线完成，不证明完整任务或答案正确。当前规则以本文“固定顺序、预算与恢复”为准，既有历史产物不改写。

该次历史实现范围只涉及`formal_run.py`、`test_formal_run.py`及本文：workers文档允许显式`smoke_max_turns`，只在`run_type=smoke`下接受1至30的整数（拒绝bool）；formal中出现该字段即拒绝。当时缺省为30。实际值写入冻结的`run.json.budget.max_turns`，执行时读取该值，该次修改的其余预算与流程不变。

在workers JSON的顶层加入`"smoke_max_turns": 4`即可准备四轮检查；该字段与`workers`、`controller_python`同级，没有新增CLI参数。formal配置必须省略该字段，即使填30也不接受。历史检查的工具提示保持当时正式30轮版本；新检查使用当前一小时且没有固定轮数的提示，到达四轮仍仅表示接线检查达到上限。

- [x] 先增加CPU测试：4轮smoke在注入Agent中实际收到`max_turns=4`且冻结预算为4；缺省30；formal拒绝该字段；0、31、bool、非整数均拒绝。
- [x] 运行`python -B -m unittest discover -s tests -p test_formal_run.py -v`观察新增测试因缺少行为失败，随后最小实现并复跑。
- [x] 独立规格复核，再独立质量复核；不修改Gemma解码、检索编码、模型或索引。
- [x] 新建有限轮次smoke，不改标或覆盖旧运行；保留旧运行中断状态与全部失败成本。原两小时检查预算不增加，新运行时长从余量中分配，正式启动前核对六个单元的工具、图片反馈、停止原因与归档。

CPU TDD证据见[本次检查汇总](../../outputs/experiments/debug/formal-controller-tests/20261022-015143-smoke-max-turns-tdd-fd2d7d/summary.json)：RED为32项中的12个预期断言失败，GREEN为32项全部通过。包括有效上下界1/30、4轮冻结与传递、smoke/formal缺省30，以及formal中字段存在即拒绝。

```bash
python -B -m unittest discover -s tests -p test_formal_run.py -v
```

[测试文件](../../tests/test_formal_run.py) 使用假 worker、工具与 Agent，不加载 GPU、不读真实题面或私有评分。历史测试覆盖2172项矩阵；当前fixture已同步为1200项，但按用户要求未重新运行。其余覆盖包括轮换、哈希漂移、验收绑定、独占 claim、恢复跳过、持久 worker、四次超时上限、排除分类、异常停止、短 warmup、清理继续、归档、累计预算及 CLI create-only。所有临时数据位于项目 `outputs/tmp/smoke/`。

实现顺序采用先测试缺失行为、观察失败、实现与复跑；真实 GPU 启动必须在独立规格/质量复核、工具层接线与相关 smoke 完成后执行。当前 CPU 检查不能代替真实模型一致性、官方 SWE rootfs 或 InterLV 检索资产验收。根文档索引和每次新运行的 outputs 索引由项目集成者同步维护。

真实六单元检查已通过：[四轮集成验收](../../outputs/experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/acceptance.json)。两个开发任务各三方法，24次模型响应；InterLV每种方法均有3次新图片反馈；SWE补丁已校验归档并清理工作副本。controller和6个worker均退出0。仅代表有限轮次集成，不作为正式性能或完整任务完成证据。


## 一小时轨迹与不限轮数：2026-10-22 用户变更实施计划

本节为历史预算修改记录，已被文末8192/无轨迹超时策略替代：SWE 取消单次生成 120 秒上限；两个 benchmark 每条轨迹 3600 秒且正式运行不设轮数上限。InterLV 单次生成仍限 120 秒。首次加最多三次整条超时重试，保留全部失败成本。旧运行 `20261022-030353-stage1-gemma-setup-normalized` 已按用户变更请求受控停止，退出 130；旧记录及源码快照不可覆盖。

**Goal:** 在冻结配置、Agent 循环、工具提示和 InterLV 调用层落实一致的预算语义，并用新正式运行执行完整矩阵。

**Architecture:** `run.json.budget` 用 JSON null 明确表达没有独立请求/轮数上限。传给 worker 的实际超时始终为正有限值：SWE 取整条轨迹剩余时间，InterLV 取其与 120 秒的较小值。模型/解码/精度/索引保持当前实现。

**Tech Stack:** Python，既有 `run_agent`、`run_prepared`、持久 worker 和离线工具；CPU 假时钟测试。无根 Git 仓库，以旧源码快照、SHA256 和 diff 留证。

实施文件：`sdbench/agent.py`、`sdbench/formal_run.py`、`sdbench/formal_tools.py`；对应三个 `tests/test_*.py`，本文与 `formal-tools.md`。不要修改索引绑定的 `sdbench/interlv_retrieval.py`，其 SHA256 必须保持 `37aec1c2be870abce6c5cb00ad4edc54a372713dc72ec43ffda7bfd871a3fce1`。

- [x] 受控停止旧运行，保存退出状态与旧源文件；用户已经给出具体变更授权。
- [x] CPU RED：覆盖正式冻结 `max_turns=null`、`task_seconds=3600`、SWE 请求上限 null/InterLV 120；31 轮后还能 finish；超过 120 秒的模拟 SWE 请求成功；InterLV 仍触发 120 秒；到 3600 秒仍终止；解析错误 continue 不重置轮序或截止时间；第 31 次 InterLV 工具调用可成功。
- [x] GREEN：Agent 允许 `max_turns=None`，循环采用 `itertools.count()`，保留有限轮数 smoke 的原有行为；`max_seconds` 接受不超过 3600 的正有限数字，拒绝 bool/NaN/Inf。原有 `min(original_timeout, remaining)` 继续保证截止时间。
- [x] 冻结控制器预算：用 `request_seconds_by_benchmark={"swe-bench-verified": null, "interlv-level2": 120}`，`warmup_request_seconds=120`，`task_seconds=3600`；formal `max_turns=null`，smoke 默认 30 并仍允许 `smoke_max_turns=1..30`。禁止 formal 使用 smoke override。
- [x] 运行控制器在每次 Agent 调用前根据上述冻结策略设定客户端超时，SWE null 转为 task_seconds，Agent 再按剩余时间收紧；`max_seconds` 从冻结预算读取。加载 600 秒和生成预热 120 秒单列，不能误用 SWE 的无独立上限。
- [x] 更新两种工具提示为一小时、没有固定轮数；移除 InterLV 正式适配层的 30 次工具上限。既有 executor 的内部 `max_calls` 设置为 `math.inf`，只用于比较、不得写入 JSON；原索引适配器字节不改，统计和传入工具的剩余时间继续有效。
- [x] 运行完整三个受影响 CPU 测试模块及已有真实 Agent 集成测试，保存 RED/GREEN、日志、状态、SHA256、diff 和 summary。
- [ ] 独立规格复核通过后再做质量复核。
- [ ] 新建有界 CPU smoke，执行实际 Agent 循环及实际工具包装，假时钟模拟 31+ 轮、150 秒请求和 3600 秒截止；不调用 GPU、不读真实题面。解码与索引未变，引用既有 GPU 一致性和工具检查，不重复整套 GPU 矩阵。
- [ ] 将新证据绑定到新的 workers 配置与 formal RUN_TAG；最新200/200×3矩阵使用统一新规则，旧结果单独保留，不并入新规则结果。正式累计预算沿用原 72 小时余量，扣除已经消耗的时间及准备开销。
- [ ] 启动后核对 tmux/worker/真实请求和冻结预算，更新文档与产物索引，再报告生效。

本次修改验证预算：CPU 回归累计不超过 180 秒，独立 CPU smoke 不超过 60 秒，不使用 GPU 或网络；新正式准备校验最多 600 秒，实际正式运行从原累计预算余量中分配。新的正式推理继续只使用 GPU3。若检查失败先诊断，不自动重复运行真实轨迹。

实现证据：[预算策略 CPU TDD 汇总](../../outputs/experiments/debug/formal-controller-tests/20261022-101747-agent-budget-policy/summary.json)。RED 的 101 项中有 6 个断言失败及 5 个由旧参数校验触发的错误；首次 GREEN 仅余一项旧测试仍要求第 31 次检索失败，按新授权更新后最终 101 项全部通过，退出 0。三次 CPU 测试累计 8.01 秒，包括真实 `run_agent` 的 native 协议与重试集成，未调用 GPU、网络或模型。新正式运行仍需本节未勾选的复核、独立 smoke 与冻结启动步骤。

最新执行边界（2026-10-22）：用户要求“无需验证，修改好了即可”。预算代码和文档修改已保存，停止后续复核及独立 CPU smoke，不冻结或启动新的正式运行。既有检查记录保留，旧正式运行仍为受控停止状态；以上未完成的启动步骤暂不执行。

2026-10-22规模变更：默认正式输入及数量约束已统一为每个benchmark200题，InterLV每块16题时末块为8题。子集来源、抽样方法和当前不验证/不启动的边界见[正式实验计划](stage1-formal-evaluation.md#2026-10-22两个任务集统一为-200-题)。

2026-10-22最新启动授权：用户要求“开始，先跑InterLV”。按每集200题创建新formal运行，顺序InterLV→SWE，沿用已保存的预算和模型参数；不追加测试、复核或smoke。加载/预热与输入哈希绑定属于既有正式启动流程，正常执行并单列计时。

2026-10-22 10:44:27最新执行边界：用户要求停止当前200题InterLV优先运行，已受控退出130；保持停止，不自动恢复。已有模型输出和缺失边界见[中间输出](../../outputs/experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/results/assistant-outputs.md)。

## 2026-10-22 无轨迹超时与解码指标优先实施计划

**Goal:** 按用户新要求，取消两种任务的单次生成和整条轨迹时限，每次输出最多8192 token；长度截断、上下文超限或普通任务失败后保留所有已观测指标并进入下一题，不重试整条轨迹。

**Architecture:** `request_timeout=None` 和 `max_seconds=None` 表示无请求/轨迹截止时间；原累计资源预算、模型加载/预热与资源回收保护继续独立生效。控制器冻结新的执行策略，旧运行和配置保留。`all_attempts` 是主要指标范围，任务结束原因独立记录，不按答案成功筛选指标。

**Tech Stack:** 现有Python Agent循环、JSONL worker、Gemma AR/EAGLE3/DFlash后端；本次按既有授权只修改，不启动实验或追加测试。

- [x] 客户端和Agent接受None时限；长度停止先记入token与耗时，再结束该轨迹，保留错误响应中的部分输出。
- [x] 正式控制器冻结8192/null/零重试策略；普通轨迹错误成为终态并继续下一单元，基础设施、数据完整性故障和用户停止仍停止控制器。
- [x] 汇总所有响应的完整trace指标和各timings字段；已观测值与缺失数量分列，不能将失败的实测值置空或将未观测值补零；以相同响应集合计算吞吐率。
- [x] 生成新配置并同步当前流程和导航；已冻结的旧run、seal、原始JSONL保持原样，实验保持停止。

实现入口：`sdbench/client.py`、`sdbench/agent.py`、`sdbench/formal_run.py`、`sdbench/formal_tools.py`、`sdbench/backends/gemma.py`和`gemma_decode.py`。InterLV索引绑定的`interlv_retrieval.py`不修改；无轨迹上限时其兼容工具参数使用总运行预算上界，累计预算仍由控制器管理。

缺失边界：正常到8192 token时保存完整响应和全部已测指标；上下文超限前已完成的轮次全部保留；硬杀或设备故障未能返回的当前请求不可虚构token或计时。逐响应原始timings与metrics另存用于追溯，统计与任务成功无关。

本次实现已保存：[8192待运行配置](../../configs/stage1-formal-gemma-200-interlv-first-8192.json)。未追加测试或smoke，未准备或启动新formal；变更后的执行行为尚未通过新运行验证。旧冻结配置不能直接续跑新代码，后续若启动需新RUN_TAG，并重新计算原累计预算余量。

2026-10-22 11:00:48用户授权正式启动：使用8192配置准备新RUN_TAG `20261022-110048-stage1-gemma-200-8192`，保持旧运行和原资源预算。此前“保持停止”的执行边界由本次明确启动指示取代；不追加验证实验。

## 2026-10-22 最新：2048与重复查询执行防护

用户授权修复后启动新正式运行。单轮输出统一2048（思考、工具参数和特殊token共同计数），仍无请求/轨迹时限和轮数上限，零整条重试。达到长度上限保存全部已测指标后进入下一题。InterLV连续完全相同且前次成功的只读检索返回原结果与明确提示，不再重复执行检索；失败重试、不同查询/工具及SWE不受影响。模型产生的重复响应仍计入解码指标。`tool_stats.calls`/`retrieval_executions`为真实执行，`duplicate_queries`为复用，`search_requests`为两者之和（通过参数校验的查询请求）；Agent的`tool_calls`还包含参数无效的调用尝试。新配置与证据见[重复问题诊断](gemma-greedy-repetition.md)。
