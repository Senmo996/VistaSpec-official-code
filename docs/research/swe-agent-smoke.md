# SWE 开发任务的真实 Agent smoke

[run_swe_agent_smoke.py](../../scripts/stage1/run_swe_agent_smoke.py) 将已冻结的 [Agent 循环](../../sdbench/agent.py)、[持久 worker 客户端](../../sdbench/client.py) 和 [SWE 命令沙箱](../../sdbench/swe_tools.py) 接成一条真实轨迹。模型自行选择 bash 命令，命令实际执行后，观察进入下一轮模型请求。开发目标和资源授权见 [统一测试环境计划](unified-sd-implementation-plan.md)，仓库和工具环境见 [SWE 离线环境](swe-dev-environment.md)。

这是单任务工程 smoke。通过表示模型、工具及观察反馈链路符合下述验收条件，不表示修复正确，也不是官方 SWE 评分或正式性能比较。

2026-10-24当前8×A40服务器尚未通过启动预检：namespace操作被系统拒绝，bwrap及SWE数据/环境尚未部署，当前没有新增真实SWE轨迹。实际证据和继续条件见[本机环境预检](swe-dev-environment.md#本机启动预检2026-10-24)。下方固定GPU与旧运行证据属于原服务器，不能直接复用为本机成功记录。

2026-10-21 输出预算更新：新准备请求采用每轮 32768 新 token、65536 总上下文，详见[当前预算与接入状态](stage1-resource-setup.md#第一组恢复与输出预算更新2026-10-21)。下文历史运行仍保留当时的 512/8192 配置。此次不扩大轮数或时间。新配置统一开启原生 thinking、绑定 GPU3；最终动作解析和完整输出统计已接入，GPU 验收结果另行归档。

## 固定输入与预算

| 项目 | 固定值 |
| --- | --- |
| 数据 | `outputs/data/swe-bench-lite/b0dde1093fe4-dev-v1/requests.jsonl` 中唯一的 `marshmallow-code__marshmallow-1359` |
| 初始任务 | 仅原始 problem statement；不读 gold patch、test_patch 或评分 Parquet |
| base commit | `b40a0f4e33823e6d0f341f7e8684e359a99060d1` |
| 源码 | `outputs/data/swe-bench-repositories/marshmallow-b40a0f4e3382-v2/source` |
| Agent workspace | 新建 `outputs/tmp/smoke/<RUN_TAG>/repo`，拒绝复用已有目录 |
| Python | 驱动及 worker 使用 `envs/gemma/bin/python`；工具使用 `envs/swe-marshmallow-py310` |
| 模型配置 | 推荐用 `--prepare --config <项目内配置路径>` 显式选择已归档 Gemma AR 配置；来源、SHA-256 和完整快照归档 |
| 上下文 | 显式 `max_context_tokens=65536`，历史不截断 |
| GPU | `GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7`（物理 GPU3）；FP32 至少空闲 65000 MiB，其余精度至少 35000 MiB |
| GPU 等待 | 最长 60 秒，复用 `run_decode_matrix.wait_gpu` 并加外层信号截止 |
| Agent | 最多 4 轮、每轮 32768 新 token、任务时钟最长 300 秒 |
| 工具 | 每条命令最长 30 秒，且不超过剩余任务时间；观察预览最多 8192 原始字节 |
| 差异归档 | 独立可终止进程，最多 8 秒；原件与副本合计最多 16 MiB 内容、4096 个目录/文件/软链接条目；终止后最多等待 1 秒回收 |
| 清理与汇总 | 清理阶段最多 18 秒，并在全局截止前为汇总保留 5 秒；清理前先写失败占位汇总，完成后原子替换 |
| 全局 | 模型/任务阶段 570 秒后进入清理；直接 `--run` 也执行 600 秒硬截止。launcher 在 590 秒发 TERM，最多再 10 秒后 KILL |
| 重试与外部成本 | 0 重试、0 新下载、0 付费 API 调用 |

准备和运行都核对源码 manifest 的 task/base commit、完整文件集合、每个文件大小及 SHA-256，拒绝软链接、特殊文件和可写原件。运行还核对准备时冻结的 manifest SHA-256、代码哈希、请求来源哈希和配置。随后复制完整源码，只为副本增加 owner 写权限。控制器不运行 Git，不依赖项目根或父目录是 Git 仓库。

模型加载在单独的 `max_new_tokens=0`、内容为 `Ready.` 的 warmup 请求中完成，warmup 不含任务文本。该请求也进入原始 worker JSONL。Agent 任务时钟从 warmup 完成后开始；若全局剩余时间不足 300 秒，任务预算相应缩短。

## 执行

当前 thinking smoke 显式选择已验证的文本 FP32、视觉 BF16 配置。此步骤仅准备归档，不启动 GPU 或命令沙箱：

```bash
/usr/bin/python3.10 -B scripts/stage1/run_swe_agent_smoke.py --prepare \
  --config outputs/experiments/smoke/decode-consistency/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay/gemma-ar.config.json
```

`--config` 接受项目内的相对或绝对文件路径，要求 `backend=gemma`、`method=ar`，错误配置在新运行目录创建前拒绝。配置覆盖 `max_context_tokens=65536` 与 `enable_thinking=true`，其余字段原样进入快照；`config_source` 和 `config_source_sha256` 记录实际选中的源文件。精度选择是显式操作，其余运行模式、任务和预算固定。

旧的 `--prepare` 无配置用法仍可用：只在原 `*gemma-decode-matrix/gemma-ar.config.json` 候选范围内选最新且 `summary.status=passed` 的运行，跳过失败或缺少成功汇总的矩阵，不静默切换到其他精度；没有合格默认项则要求显式配置。`--run` 只使用已归档快照，搭配 `--config` 会被拒绝。

输出包含唯一 `RUN_TAG`、运行目录、tmux 会话名、launcher 日志、status 路径及完整 `launch_command`。执行该命令会运行归档的 `launch.sh`，由 [launch_job.sh](../../scripts/launch_job.sh) 写真实退出码及带时区的完成时间。

归档 launcher 内部调用：

```bash
envs/gemma/bin/python -B scripts/stage1/run_swe_agent_smoke.py --run \
  outputs/experiments/smoke/swe-agent/<RUN_TAG>
```

直接调用 `--run` 适用于调试驱动，自身也有包含收尾阶段的 600 秒硬截止；实际运行仍应使用准备输出的 tmux launcher，以获得具名会话、外层截止和 status。每次执行使用全新目录；不支持覆盖旧结果或自动重试。启动后结合 tmux、worker 日志、进程和 status 确认实际进度，结束后核对 summary 与真实 status。

## 工具和文本保真

系统提示允许模型在原生 thought 通道推理，最终内容必须是一个 JSON 对象：

```json
{"action":"bash","command":"a shell command"}
```

或：

```json
{"action":"finish","answer":"changes and checks"}
```

提示不指定固定的额外工具调用，也不预填任何观察。工具回调仅接受恰好包含 `action` 和 `command` 的 bash schema，执行真实 `/bin/bash -c`。Agent 不能通过参数传入宿主 workspace、环境、日志路径、cwd 或预算。观察包含实际 stdout/stderr、退出码、是否超时、是否截断、字节数和完整日志的项目相对引用。完整日志不挂载进沙箱。

Gemma 后端原始 `output_text` 保留特殊 EOS 文本。驱动使用独立 `AssistantTextClient` 视图，对返回 bundle 做 deepcopy，从 `response.metadata.comparison.resolved_generation.eos_token_ids` 读取实际 EOS ID；仅当最后一个生成 token 是 EOS 时移除这一个 token，然后以 `skip_special_tokens=False` 解码。中间 EOS、其他特殊 token、thinking 内容和任意文本均不额外清洗。缺少已解析 EOS 元信息时失败，不猜测。

这一规则在每次 `run.json` 的 `assistant_rendering_policy` 中完整归档。原始 worker JSONL、生成 token ID、cycle trace 和计时均不修改；正常下一轮历史使用这一精确可见 assistant 文本及真实工具观察。Agent events 通过 request ID 指向原始 worker 输出。

动作解析与历史文本保持分离。新驱动使用 `allow_thinking=True, allow_native_tools=True`，JSON 主路径允许一个完整的 `<|channel>thought\n...<channel|>` 通道后接单个动作 JSON 或完整 JSON fence；思考内的 JSON 不执行，未闭合/嵌套及多个非空通道均拒绝。完整原始输出、token ID、逐周期 trace 和耗时仍然保留，轨迹请求保存全文；目标模型的实际历史输入使用原生模板默认规则，剥离先前 assistant content 中的思考，四条解码路径一致。旧默认解析行为保留用于历史协议。 另接受一个完整原生工具调用，仅限已知动作及其唯一字符串参数，可识别 `action:` 别名；最多允许两段连续完整thought且至多一段非空，另一段必须精确为空；参数键可有或无引号，值可为JSON字符串或Gemma专用分隔字符串。完整原始输出不修改。

以下为旧非 thinking 阶段记录：

首次真实运行 [20261021-015610-swe-agent-gemma-ar-0279c0c7 的 summary](../../outputs/experiments/smoke/swe-agent/20261021-015610-swe-agent-gemma-ar-0279c0c7/summary.json) 保持 `failed`、退出码 1：4 次模型调用成功，3 次真实 bash、2 次观察反馈、worker 退出码 0、diff 完整，唯一未满足的链路条件为 1 次 parse error。[原始 worker 输出](../../outputs/experiments/smoke/swe-agent/20261021-015610-swe-agent-gemma-ar-0279c0c7/results/worker.jsonl) 显示首轮在 JSON fence 前生成了上述精确空通道，后三轮没有该前缀。该证据触发上述格式兼容修复；旧运行结果不重写。

第二次真实运行 [20261021-020144-swe-agent-gemma-ar-40bcc283 的 summary](../../outputs/experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/summary.json) 中，首轮精确空通道已成功解析并执行工具；4 次模型调用成功、worker 退出码 0，但最终仍为 `failed`、退出码 1，仅完成 1 次工具调用和 1 次观察反馈。后三轮在 JSON command 字符串中直接输出换行，产生 3 次 `Invalid control character`，见[实际事件](../../outputs/experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/results/events.jsonl)和[原始模型输出](../../outputs/experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/results/worker.jsonl)；输出中还出现了未转义的内层双引号。

对此只补充系统提示：优先使用简单单行 shell 命令；多行 command 的换行必须编码为反斜线和 `n` 两个字符，内层双引号必须转义。通用双行 `echo` 示例由 Python `json.dumps` 生成，避免提示本身教错转义。解析器不修补无效 JSON，`0 parse_errors` 验收和每次 4 轮、512 token/轮、300 秒任务/600 秒总预算保持不变。

第三次真实运行 [20261021-020605-swe-agent-gemma-ar-d2fb4e5d 的 summary](../../outputs/experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/summary.json) 已通过链路验收：4 次模型调用成功、4 次真实 bash、3 次观察反馈、0 次 parse error，worker 退出码 0，diff 完整，最终按 4 轮上限结束；[launcher 状态](../../outputs/logs/other/smoke/20261021-020605-swe-agent-gemma-ar-d2fb4e5d.20261021-020605-b68e29cd.status)同为退出码 0。该运行使用文本 FP16/视觉 BF16，实际完整请求保存在 [requests.jsonl](../../outputs/experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/results/requests.jsonl)。通过只证明实际模型、工具、观察反馈和归档链路可用；未评估修复质量，未执行官方 SWE 评分，不能据此宣称任务已修复。

## 产物与验收

运行目录为 `outputs/experiments/smoke/swe-agent/<RUN_TAG>/`：

| 产物 | 内容 |
| --- | --- |
| `run.json` | 计划引用、预算、来源、源码/代码哈希、配置、命令、日志及状态路径 |
| `initial-request.json`、`warmup-request.json` | 任务初始请求及独立加载请求 |
| `results/worker.jsonl` | 未修改的 worker 响应和 cycles，包括 warmup |
| `results/requests.jsonl` | 每轮实际请求，后续可用于另一次固定观察回放 |
| `results/events.jsonl` | 模型引用、实际工具命令/观察、协议错误 |
| `results/source-verification.json` | 执行前实际源码检查证据 |
| `results/workspace.patch` | 最终副本相对只读 base 的独立文本差异 |
| `results/workspace-changes.json` | 增删改路径、类型、大小、哈希和 base64 内容，包括二进制或软链接变化；不跟随软链接 |
| `results/workspace-diff-status.json` | 差异子进程的完成/超时/失败状态、真实退出码、时间及扫描上限、已有部分产物 |
| `summary.json` | 实际轨迹、模型/工具计数、验收、失败信息及 worker 真实退出码 |

worker 日志、worker 状态和 launcher 日志/status 放在 `outputs/logs/other/smoke/`，沿用同一 RUN_TAG 与 LAUNCH_ID。工具原始日志使用 Sandbox 的唯一文件名，实际路径保留在事件观察中。

工程验收要求：warmup 成功、worker 正常退出、每次模型尝试均成功、有至少一次实际工具调用、有至少一轮成功模型响应收到真实命令观察、0 次 parse error，并以 `finished` 或 `turn_limit` 结束。达到轮数上限可通过链路验收，不代表任务修复完成。调用无效 schema 不算实际命令；工具返回非零状态会原样反馈，供模型处理。最终 diff 也必须完整成功归档；超时、超过字节/条目上限或仅留下部分 diff 均判失败，不能当成“无修改”。

summary 明确 `mode=real_agent`、`frozen_replay.performed=false`、`quality_evaluated=false`、`official_swe_scoring=false`。这些轨迹请求是后续固定观察回放的来源；当前 smoke 不混算回放结果。完成后还须按项目规范更新产物索引。

模型错误、deadline 或信号中断时，控制器在有界清理阶段关闭所属 worker，保留已写的原始响应、请求、观察、退出状态和失败 summary。源码差异由 Linux 独立进程生成，流式扫描目录、读取前检查文件大小，并限制原件与副本的合计内容和条目数；耗时或超限时终止子进程，保留原工作区和已写的部分差异，归档明确失败状态。差异归档与模型轨迹分开，失败不会删除或改写模型证据。

收尾只延后重复的 operator 停止信号，时钟截止始终生效。进入收尾时先独占写入 `status=failed`、`finalization.status=incomplete` 的 `summary.json`；有界清理完成后原子替换为最终汇总。因此强制总截止时仍有失败记录，未获得的 worker 退出码不会伪造。正常差异归档受 8 秒及全局剩余时间的较小值约束，另为子进程回收和最终汇总留出时间。尚未进入模型或 Agent 阶段时，相应输出可能尚未创建，summary 会保留失败阶段线索。重跑必须新建 RUN_TAG。

即使截止异常发生在 `client.close()` 已回收进程、尚未返回的间隙，收尾也会重新采集实际 `process.poll()` 或 `client.returncode`，并原子更新本次运行已写出的 worker 状态，使其退出码与最终 summary 一致。

## CPU 检查

```bash
/usr/bin/python3.10 -B -m unittest discover -s tests -p test_swe_agent_driver.py -v
```

[测试](../../tests/test_swe_agent_driver.py) 使用 CPU 假客户端和假沙箱，不加载模型、不请求 GPU。覆盖终端 EOS 和原始响应保真、观察反馈、工具 schema/预算、源码哈希及路径集合检查、独立可写副本、无 gold 的准备阶段、实际 SIGTERM 的清理和部分证据保存、最终文本/二进制差异归档；还缩小预算复现并检查慢差异、17 MiB 稀疏文件、超过 4096 个条目、任务截止后的收尾界限，以及清理代码吞异常时的总截止与占位汇总。

显式配置检查覆盖混合精度来源哈希与快照保留、默认配置不误选失败矩阵，以及错误 backend/method 和 `--run --config` 在执行前拒绝。

## 原生 thinking 首条轨迹与格式修正

[20261021-221323 首条轨迹](../../outputs/experiments/smoke/swe-agent/20261021-221323-swe-agent-gemma-ar-230f6ecc/README.md)完成4轮，输出132/540/45/477 token，共1194，模型退出0；2次真实bash成功，后2轮转为原生调用而被v2 JSON接口拒绝，Agent严格验收退出1。没有追加SWE模型运行；v4适配用保存的输出及合成反例验证，不回写原始失败。

当前解析边界及两场景回放状态统一见[资源规划中的thinking实施](stage1-resource-setup.md#gemma-原生-thinking-接入实施2026-10-21-继续)。最终解析通过4条历史SWE输出的CPU审计，没有补执行旧拒绝命令，也没有新增SWE轨迹。
