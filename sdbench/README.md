# SD bench 公共协议

第二组新增 [multimodal_stage2.py](multimodal_stage2.py)：统一显式说明/最终值解析、BALROG完整历史与去历史输入构造、ScienceQA请求字段白名单。该模块独立于第一组历史协议，尚待Qwen驱动接线与真实模型验收；设计见[迁移实验方案](../docs/research/multimodal-agent-transfer.md)。

本目录是可由系统 Python 导入的标准库包，不导入模型框架、不初始化 GPU。公共协议、统计和比较工具位于本层；后端、worker 等独立功能按实际需要建立子目录并补充导航。`__pycache__/` 是 Python 自动生成的可再生缓存。

| 入口 | 用途 |
| --- | --- |
| [contracts.py](contracts.py) | 请求、响应、每周期 trace 验证与请求指纹 |
| [metrics.py](metrics.py) | 从 trace 复算接受长度、接受率、提交长度与计时覆盖率 |
| [compare.py](compare.py) | 逐 token 严格比较与输入/元数据一致性检查 |
| [runner.py](runner.py) | 完整矩阵核验、实际生成条件、逐请求真实 SD 证据及跨 worker 比较 |
| [benchmarks.py](benchmarks.py) | 固定开发数据的初始请求白名单、评分字段隔离与 MMBC 初筛 |
| [worker.py](worker.py) | 每个进程加载一个真实后端，逐请求保存响应/trace；失败显式记录并非零退出 |
| [stream_worker.py](stream_worker.py)、[client.py](client.py) | 持久进程按 Agent 轮次接收请求，逐行保留原始结果；[调用说明](../docs/research/persistent-worker-client.md) |
| [runtime.py](runtime.py) | 统一停止规则、模型默认 EOS/抑制 token、完整消息与本地图像内容哈希 |
| [repetition.py](repetition.py) | 可选的精确循环停止规则（`generation.repetition_stop`）：增量检测器与逐 token 复算函数，无外部依赖 |
| [backends/ 模型适配](backends/README.md) | 真实目标模型与草稿提议/验证路径，按目标模型分类 |
| [__init__.py](__init__.py) | 公共 API 导出 |
| [../tests/README.md](../tests/README.md) | 纯 CPU 测试入口和覆盖范围 |
| [agent.py](agent.py) | 有界真实Agent循环、工具反馈、完整请求与事件留证 |
| [gemma_agent.py](gemma_agent.py) | Gemma 原生工具声明、严格动作/思考解析和结构化历史；实际预填前缀只用于解析，原始生成记录不变 |
| [interlv_agent.py](interlv_agent.py) | InterLV状态感知工具说明、合法图片编号、可审计纠错反馈与恢复证据；包装检索器，保持索引和解码器不变 |
| [swe_tools.py](swe_tools.py) | 固定SWE副本的离线受限命令、超时与完整日志 |
| [web_tools.py](web_tools.py)、[web_fetch.py](web_fetch.py) | 有界静态网页、原始图片与PDF指定页观察、独立子进程截止、下载证据与重复图片统计；[工具说明](../docs/research/web-observation-tools.md) |
| [search_tools.py](search_tools.py) | 固定Bing区域入口的网页/图片候选搜索，复用WebTools预算、原始响应与独立解析记录；[接入说明](../docs/research/web-observation-tools.md#搜索接入可行性检查) |
| [duckduckgo_search.py](duckduckgo_search.py) | MMBC网页搜索固定DuckDuckGo Lite入口，图片搜索沿用Bing；共用预算、原始响应与来源验证 |
| [mmbc_agent.py](mmbc_agent.py) | MMBC冻结开发清单与模型配置核验、启动预算、图片反馈与来源统计；[入口协议](../docs/research/mmbrowsecomp-agent-smoke.md) |

新增公共数据规则放入 `contracts.py`；指标公式放入 `metrics.py`；输出比较规则放入 `compare.py`。真实模型检查由 [产物索引](../outputs/README.md) 导航；CPU fixture 通过不代表完整模型或真实 Agent 已验收。

worker 入口：`python -m sdbench.worker --config CONFIG.json --requests REQUESTS.jsonl --output NEW_RESULTS.jsonl`。结果文件逐请求保存 `response` 和 `cycles`，已有输出拒绝覆盖。图像必须是工具层已下载并固定的本地文件；保留所有历史图片及角色，不在模型 worker 中实时下载 URL。实际采用的 EOS 与模型默认抑制 token 加请求抑制 token 的并集写入后端 metadata，比较时须检查一致性。

## API

```python
validate_request(request) -> dict
request_fingerprint(request) -> str
validate_cycle(cycle) -> dict
validate_response(response, request=None, cycles=None) -> dict
summarize_cycles(cycles) -> dict
compare_outputs(reference, candidate, *,
                reference_request=None, candidate_request=None,
                reference_metadata=None, candidate_metadata=None) -> dict
```

验证器返回深拷贝，补齐默认值，不修改输入；失败抛出 `ContractError`（继承 `ValueError`）。接口只接受 JSON 可表达的数据，拒绝 NaN、无穷和把布尔值当作 token ID/计数。role、proposal_kind、status、stop_reason 须为合法字符串，数组或对象等错误类型也统一产生 `ContractError`。所有返回值均可 JSON 序列化。`compare_outputs` 将协议错误记入 `validation_errors`，非对象响应或 metadata 也返回诊断，不修补或替换输出。

## 请求与响应

批处理请求和输出按 UTF-8 JSONL 的 LF 记录边界读写，字符串中的 U+0085/U+2028/U+2029 不是记录分隔符。输出使用可逆 ASCII 转义，保留逻辑文本、token、完整 trace 和无法编码为 UTF-8 的失败证据；矩阵读取也接受历史未转义的合法 Unicode JSONL。

请求必须包含 `request_id`、`benchmark`、`task_id`（非空字符串）、`turn_id`（非负整数或非空字符串）、非空 `messages` 和 `generation`。`backend`、`model`、`method` 属于 worker 配置，不能混入请求。

消息 role 支持 `system/user/assistant/tool`。content 支持文本字符串，或 text/image/image_url block 列表，例如 `{"type":"image","path":"fixtures/example.png"}`；也接受 `{"type":"image","image":"..."}` 和 `{"type":"image_url","image_url":{"url":"..."}}`。协议验证不打开图像文件，实际加载由后端负责。

`generation.max_new_tokens` 必填且允许 0；`temperature=0.0` 是硬约束，非零温度拒绝。`repetition_penalty` 默认1.0，允许有限且不小于1的数值；Gemma原生AR、公共AR及SD目标验证按完整因果前缀应用同一惩罚，Qwen后端当前只支持1.0，其他值显式报错。`suppress_tokens` 默认 `[]`；`eos_token_ids` 缺省或 null 表示模型默认，`[]` 表示明确禁用 EOS，非空列表指定 EOS。EOS/suppress 列表按集合规范化。`repetition_stop` 缺省或 null 表示关闭（null 会被删除，旧请求指纹不变）；启用时须为 `{max_period, min_repeats, min_tokens}` 三个正整数（`min_repeats>=2`）：提交某 token 后，若存在周期 p≤max_period，使末尾连续满足 t[j]=t[j-p] 的位置数≥max((min_repeats-1)·p, min_tokens)，即在该 token 处停止，`stop_reason=repetition`。它只依赖已提交 token，AR 与 SD 输出一致时停在同一位置；EOS 优先于该规则，该规则优先于长度上限。目前仅 Gemma 公共解码循环实现；Gemma 原生 generate 与 Qwen/MSD/HiViS 后端遇到该字段显式报错。其他生成选项拒绝，以免不同后端静默使用不同生成规则。

响应必填 `request_id/backend/model/method/output_token_ids/output_text/stop_reason/status/timings/metrics`。`status` 为 `ok` 或 `error`，`stop_reason` 为 `eos/length/repetition/error`。错误必须同时设置 `status=error`、`stop_reason=error`，并提供非空 `error` 字符串或含非空 `message` 的对象。允许保留失败前已生成的 token；失败响应永不标记比较成功。

传入请求时，验证器检查请求标识、长度上限、EOS、抑制 token；长度停止须正好达到预算，EOS token **保留在输出** 且后面不能有 token。零预算响应为 `[]` 和 `stop_reason=length`。请求启用 `repetition_stop` 时，验证器用 [repetition.py](repetition.py) 复算：`repetition` 必须恰好停在规则首次触发的 token，`eos`/`length` 输出在此前不得触发过该规则。EOS 与长度上限同时到达时优先记录 `eos`。EOS 使用模型默认时，后端应在执行元数据中记录实际 EOS 集合，协议本身无法推断模型默认。

可在响应中附带 `request`、`request_fingerprint`、`generation`，提供时均与显式请求核验。指纹仅对规范化请求 JSON 做 SHA-256；它不读取图片文件内容。跨版本、可变路径内容或不同 tokenizer/chat template 的实验，应在比较 metadata 中显式提供对应 revision/digest。

`timings` 是秒数或 null 的映射，未知时间写 null。响应整体耗时与周期之和可以有不同边界，协议不强制二者相等。`metrics` 是 JSON 对象；同时提供 `cycles` 时，输出 token 必须等于各周期实际提交 token 的串接，已提供的公共指标必须与 trace 复算值一致。

## 每周期 trace

必填字段：`cycle_index`、`proposed_token_ids`、`accepted_token_ids`、`committed_token_ids`、`proposal_count`。完整 trace 的 cycle_index 从 0 连续递增。

| 字段 | 含义 |
| --- | --- |
| `proposal_kind` | `linear`（默认）、`block` 或 `tree` |
| `proposed_token_ids` | 线性草稿序列，或树上选中路径的非 root 草稿序列 |
| `proposal_count` | linear/block 等于上述序列长度；tree 是本周期实际验证的全部非 root 节点数，须不小于选中路径长度 |
| `accepted_token_ids` | 验证通过的连续草稿前缀，允许包含因 EOS/预算而最终不提交的尾部 |
| `accepted_verified` | 验证接受数，默认推导为 accepted_token_ids 长度；显式提供时须一致 |
| `root_token_id` | 可选；树方法等预先由目标模型确定、在本周期先提交的 token，不计入草稿接受数 |
| `correction_token_id` | 可选；拒绝后的目标修正 token；greedy 模式下不能等于首个被拒绝的 proposal；无 proposal 的 AR 周期也可用它记录目标单 token |
| `bonus_token_id` | 可选；非空选中路径全部接受后的目标额外 token，与 correction 互斥 |
| `committed_token_ids` | `[root?] + accepted_token_ids + [correction/bonus?]` 的连续前缀；必须按实际 EOS/预算裁剪 |
| `accepted_committed` | 实际提交的草稿接受数，推导时扣除 root、correction、bonus；显式提供时须一致 |
| `draft_seconds/verify_seconds/total_seconds` | 独立计时，缺省规范化为 null；total 不通过分项相加猜测 |
| `tree_token_ids/retrieve_indices` | 可选树证据：token ID 数组和二维索引数组（允许 -1 padding）；不假定上游是否在原始树数组中包含 root |

root 本身为 EOS 或已占满长度预算时，`accepted_committed=0`，即便验证已经接受其他节点。AR 可以使用空 proposal/accepted 数组、`proposal_count=0` 和一个 correction token，或只用 root 表示本步目标 token。

单个 `validate_cycle` 只能核验数组前缀，不能判断全局终止位置。`validate_response(..., request=request, cycles=trace)` 进一步要求各非终止周期至少提交本周期 root 与全部已接受 token；只有最终周期因 EOS、循环停止规则或全局长度预算终止时，才能裁剪这一必需前缀。EOS 使用模型默认时，仅依据最终响应的 `stop_reason=eos` 与非空末轮确定终止，不猜测 token ID。显式失败响应允许最后一个周期保留部分提交结果，但此前周期仍须完整提交 root 与接受前缀。尾部 correction/bonus 可省略本轮提交、留作下一周期 root；成功响应若后续继续提交 token，则下一非空周期的首个 committed token 必须等于该尾部 token。EOS/预算终止可丢弃尾部 token，失败响应不强制补出尚未提交的尾部 token。

## 指标口径

所有计数只依据验证后的 trace。`proposal_count` 为全部 proposal 数（树包含所有节点）；`proposed_path_token_count` 为所选路径 proposal 数。以下比率分母为 0 时返回 null：

| 指标 | 公式 |
| --- | --- |
| `acceptance_rate` | accepted_committed / proposed_path_token_count |
| `verified_acceptance_rate` | accepted_verified / proposed_path_token_count |
| `mean_accepted_length` | accepted_committed / verification_cycle_count；只含 proposal_count > 0 的周期 |
| `mean_committed_length` | committed_token_count / cycle_count；包含 root、修正和 bonus |
| `tree_node_utilization` | 树周期 accepted_committed / tree_proposal_count |
| `verified_tree_node_utilization` | 树周期 accepted_verified / tree_proposal_count |

AR 无 proposal 时接受率和接受长度均为 null。空 trace 不虚构计时或均值。每种时间仅在所有周期都有该项测量时求和，否则为 null；`timing_observations` 给出各时间项的实测周期数。三种时间独立汇总，不能将 total 再加上 draft/verify。计时聚合统一使用 `math.fsum`，避免 Python 3.10 与 3.12 的内置浮点求和实现差异；旧运行指标不回写。

## 最小调用示例

```python
from sdbench import validate_request, validate_response, summarize_cycles, compare_outputs

request = validate_request({
    "request_id": "demo-1", "benchmark": "fixture", "task_id": "task-1", "turn_id": 0,
    "messages": [{"role": "user", "content": "Hello"}],
    "generation": {"max_new_tokens": 1, "temperature": 0.0, "repetition_penalty": 1.0},
})
trace = [{
    "cycle_index": 0, "proposed_token_ids": [], "accepted_token_ids": [],
    "correction_token_id": 42, "committed_token_ids": [42], "proposal_count": 0,
    "draft_seconds": None, "verify_seconds": None, "total_seconds": None,
}]
response = validate_response({
    "request_id": "demo-1", "backend": "example", "model": "target@revision",
    "method": "ar", "output_token_ids": [42], "output_text": "Hello",
    "status": "ok", "stop_reason": "length",
    "timings": {"total_seconds": None}, "metrics": summarize_cycles(trace),
}, request=request, cycles=trace)
comparison = compare_outputs(
    response, response, reference_request=request, candidate_request=request)
assert comparison["matched"]
```

比较须提供两侧完整请求，或将请求嵌入各响应的 `request`。仅凭相同 request_id 或输出，不宣称请求条件一致。模型、规范化请求与显式传入的 metadata 必须一致；backend/method 可以不同。`matched` 要求条件可比、两侧成功、token ID 逐项完全相同、停止原因相同。`first_difference` 给出首个差异位置与两侧 token；一侧先结束时该侧 token 为 null。`text_matched` 独立报告，不用解码文本掩盖 token 差异。

一致性比较递归检查键存在性、数组顺序、标量类型和值；缺失与 null、布尔与数值、整数与浮点数均区分，生成配置先规范化。公共计数与 `timing_observations` 必须为非负整数，不能使用布尔值。计时单值及聚合结果须在有限浮点范围内，超范围抛出 `ContractError`。

- [interlv_data.py](interlv_data.py)：Level 2 的固定数据校验、开发划分、答案隔离与全 KB 图片就绪检查。

- [interlv_retrieval.py](interlv_retrieval.py)：完整本地知识库索引、严格 Qwen3 视觉编码和三种检索动作；图片句柄与哈希回传，缺图或哈希变化明确拒绝。

- [swe_oci.py](swe_oci.py)：官方OCI来源固定、工具安装、受预算约束的下载与解包。

- [formal_run.py](formal_run.py)：正式任务矩阵冻结、持久worker调度、整条重试与归档汇总。

- [formal_tools.py](formal_tools.py)：正式SWE官方rootfs工具与共享InterLV索引，每次尝试状态独立。

正式控制器当前采用每次8192 token、请求/轨迹时限None、零整条重试。长度截断和普通任务失败保留全部已观测解码指标，主汇总为all_attempts；逐请求model-metrics.jsonl与覆盖范围见[正式控制器说明](../docs/research/formal-runner.md)。

Gemma 原生工具输入在 `gemma_agent.py` 中派生工具图片边界模板，`backends/gemma.py` 对所有方法统一应用。原模型文件保持只读；结果记录源模板、有效模板哈希和 `tool_image_boundary_policy`。验收边界见[重复问题诊断](../docs/research/gemma-greedy-repetition.md)。

InterLV 的 `interlv_agent.py` 只复用连续完全相同且前次成功的只读查询，工具反馈明确标记旧结果；`calls`/`retrieval_executions` 记录真实检索调用，`duplicate_queries` 记录复用，`search_requests` 为两者之和。Agent模型轮次和解码指标保留重复响应。

- [balrog_sglang.py](balrog_sglang.py)：本地SGLang请求、thinking与原生投机计数留存，以及有限Crafter循环；接受统计与旧周期trace分开。

- [crafter_worker.py](crafter_worker.py)：将Crafter归档图片与原生Gemma思考输出接入已有持久worker，保留原始token与周期证据。

- [balrog_games.py](balrog_games.py)：独立打开离线游戏，返回BALROG标准图片/文本观察和五元组step接口，按seed初始化。

- [balrog_formal.py](balrog_formal.py)：五类游戏交叉的正式控制器，持久worker、64轮上限、截断/失败指标保留与分方法汇总。

- [balrog_resume.py](balrog_resume.py)：从失败归档恢复待生成轮次，验证请求、图像和环境状态；保留历次失败成本及原始输出引用，支持连续中断后的恢复。

- [stage2_balrog.py](stage2_balrog.py)：Qwen/MSD实验的显式说明与最终动作驱动。生成前冻结完整多图历史，严格解析合法动作；分别记录EOS、token/轮次/上下文上限和环境成功。

- [miniwob_agent.py](miniwob_agent.py)：固定本地MiniWoB网页、截图坐标动作、完整历史和网络证据；取消页面墙钟截止但保留官方转移与raw reward。见[试跑协议](../docs/research/miniwob-agent-pilot.md)。


MiniWoB截图采集现等待HTML/CSS图像解码、字体及两帧绘制完成，再保存原始像素；见[重复点击诊断](../docs/research/miniwob-agent-pilot.md#2026-11-03重复点击诊断)。等待发生在模型计时外，不向模型追加DOM信息。

- [maze_agent.py](maze_agent.py)：VisGym Maze 2D截图、官方反馈、离散方向/stop严格解析及完整历史轨迹；隐藏地图仅审计，协议见[专题](../docs/research/maze-agent-pilot.md)。

- [sokoban_agent.py](sokoban_agent.py)：VAGEN固定初态、gym-sokoban原始动作/终止、可见Explanation与严格方向解析、完整历史；原始图和统一放大图均保留，隐藏状态仅审计。
