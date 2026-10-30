# 持久推理 worker 与 Agent 客户端

这两个入口允许 Agent 在收到新工具观察后，再次调用同一个已加载的后端。请求仍包含完整历史，不在客户端隐式保存对话或 KV cache。公共请求、响应及 trace 以 [公共协议](../../sdbench/README.md) 为准；实现位于 [stream_worker.py](../../sdbench/stream_worker.py) 和 [client.py](../../sdbench/client.py)。

## Worker 协议

```bash
python -B -u -m sdbench.stream_worker --config CONFIG_SNAPSHOT.json --output NEW_RESULTS.jsonl
```

`stdin` 每行接收一个请求 JSON。每个输入行对应输出文件中的一行 `{"response": ..., "cycles": ...}`，写完立即 flush。stdout/stderr 仅用于模型和诊断日志。输出文件由 worker 以独占方式创建，已有文件或软链接均拒绝覆盖。

客户端额外传入 `--worker-session`，worker 在每个 bundle 顶层附加相同的 `worker_session`；它不修改 `response` 或 `cycles`。客户端只接收自己的会话标识，因此两个客户端并发误用同一输出路径时，失败方不能将另一进程的结果当作自身响应。JSON 序列化使用 ASCII 转义，保留孤立 Unicode surrogate 等非法输入的逻辑字符串作为证据。

一个 `execute_requests` 迭代器处理整个输入流，首次有效请求才加载后端；后续请求复用同一实例。加载失败不会重复尝试加载。EOF 结束运行；全成功返回 0，任何失败或空输入返回 1。不增加 AR fallback。

| 情况 | 行为 |
| --- | --- |
| 非法 JSON、空行 | 保存 `stage=parse` 错误、原始行和行号，继续下一行 |
| 重复 `request_id` | 保存 `stage=duplicate_request_id` 错误，不再次解码，继续下一行 |
| 解析成功但深拷贝递归超限 | 以浅结构保存 `raw_line`、行号和可用 ID，标记 request 或 duplicate 错误并继续 |
| 请求校验、加载或解码失败 | 复用公共 worker 的错误记录与退出规则 |
| 中途失败、输出验证失败 | 保留已生成 token 和原始 trace；非法 JSON 值沿用公共失败表示，不修补成成功 |

## 客户端调用

调用方先建立唯一运行目录、配置快照和 `run.json`，记录预算、命令、GPU UUID、日志、状态和结果路径。客户端不替调用方创建实验归档或状态汇总。

```python
from sdbench.client import StreamWorkerClient

# 以下路径和 UUID 由已归档的运行配置提供。
with StreamWorkerClient(
    python=project_root / "envs/gemma/bin/python",
    config=config_snapshot,
    gpu_uuid=gpu_uuid,
    log_path=launch_log,
    output_path=run_directory / "results/worker.jsonl",
    cwd=project_root,
    request_timeout=300,
    shutdown_timeout=10,
) as client:
    first = client.send(first_request)
    observation = tools.execute(first["response"]["output_text"])
    second_request = build_request_with_observation(first_request, first, observation)
    second = client.send(second_request)
```

所有路径相对显式 `cwd` 解释；解释器软链接保留原路径，避免脱离所选 venv。`CUDA_VISIBLE_DEVICES` 固定为单个 GPU/MIG UUID。客户端启动独立进程组，合并 stdout/stderr 到独占日志文件，由 worker 创建独占结果文件。构造后的 `client.command`、`client.worker_session` 可在启动前写入 `run.json`。

`send(request)` 只支持串行调用，返回未修改的原始 bundle。每次调用检查公共响应、trace、请求 ID、模型/方法身份；成功响应还核对完整请求及指纹。请求超时覆盖管道写入、首次模型加载和结果等待；可为有限正数或None，None禁用请求deadline，仍轮询进程退出并响应外部停止。首次加载可能较慢；整个 Agent 的累计预算仍由调用方限制。

| 异常 | 含义及后续操作 |
| --- | --- |
| `WorkerResponseError` | worker 显式失败；`.record` 保留完整原始 bundle，可继续发送下一条请求；失败证据不符合协议时另有 `.validation_error` |
| `WorkerProtocolError` | 请求 ID、身份、schema、trace 或指纹不符；停止本进程组，已收到的 `.record` 保留 |
| `WorkerExitedError` | 对端提前退出或上下文结束时退出码非零；查看日志及已有 JSONL |
| `WorkerTimeoutError` | 超时；停止本进程组，保留部分文件 |
| `WorkerEmptyRunError` | 上下文结束时没有收到任何响应 |

正常 `close()` 先关闭 stdin，有限等待 EOF 退出，然后 TERM/KILL 清理本进程组，包括已退出组长留下的后代。返回真实退出码，重复调用安全。`with` 在无其他异常时拒绝非零退出或空运行；因此即使调用方捕获了某次 `WorkerResponseError`，最终的失败退出也不会被静默忽略。遇到已有异常时，保留原异常；清理异常附加为 `.cleanup_error`。调用方必须在 `finally` 中保存真实状态及汇总。

## CPU 验证范围

```bash
python -B -m unittest discover -s tests -p test_stream_worker.py -v
```

[测试文件](../../tests/test_stream_worker.py) 使用纯 CPU 后端和独立假 worker 进程，不导入真实模型、不访问 GPU、不安装依赖。覆盖两请求一次加载、及时 flush、解析/重复输入、深 JSON 与 Unicode 错误留证、中途失败、无效 trace/身份、共享输出竞争、空跑、提前退出、管道阻塞超时以及进程组回收。临时数据仅在 `outputs/tmp/smoke/<唯一测试目录>/` 创建并自动清理。

这些检查不证明真实 Agent 工具交互、GPU 加载或模型输出一致性；这些验收仍须单独建立 smoke 运行并记录轨迹。

## 固定请求回放

真实轨迹的接线与产物见 [SWE Agent smoke](swe-agent-smoke.md)。其 `results/requests.jsonl` 保存每轮完整输入，可在新运行中由各方法解码：

```bash
python scripts/decode/prepare_decode_smoke.py --family gemma \
  --gemma-dtype float32 --gemma-vision-dtype bfloat16 \
  --max-context-tokens 8192 --requests-jsonl <实际轨迹目录>/results/requests.jsonl
```

当前逐token一致性检查使用 Gemma 文本/草稿 FP32、视觉 BF16；旧 FP16 在后续 MMBC 输入出现差异，不能沿用其早期通过结论。Qwen 对应 `--family qwen --qwen-dtype float32`。准备命令只创建独立归档并输出启动命令；记录来源文件哈希，完整保留消息与图像引用。单次回放限1至8个请求、每请求最多512个生成token、输入文件最多8MiB，非法输入在创建运行前拒绝。请求归档创建时即为0600。

回放标记为 `interaction_mode=fixed_request_replay`，不重新执行工具，也不计算真实Agent端到端成绩。它检验不同解码方法收到同一观察历史时的输出、接受情况与模型耗时；原轨迹的工具耗时不可冒充各方法的在线实测值。

## 请求结束后的GPU资源交接（2026-10-22实施状态）

[合成复现](../../outputs/experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/summary.json)在18491-token输入结束后，目标进程仍占76980 MiB，设备仅空闲3613 MiB；检索模型迁入CUDA时OOM。目标与检索在不同进程，检索进程自身empty_cache无法归还目标缓存。模型生成本身已成功。

- [x] 在公共worker的生成/校验完成后、响应发布前调用可选后端清理hook；Gemma hook做gc.collect与本进程CUDA empty_cache，保留模型及有效持久状态，三方法同策略，无新IPC。
- [x] 生成/校验异常先构造可序列化留证并退出except作用域，再清理；清理失败不能返回成功，原错误/部分token/trace保留。
- [x] cleanup_seconds单列并计入worker_seconds及请求/任务墙钟；纯解码timer保持既有口径。
- [x] CPU先RED后GREEN覆盖成功/失败顺序、生成栈引用已释放、清理失败留证、计时、无hook兼容及三方法一致适用；8项新测试和75项关联回归通过，见[CPU证据](../../outputs/experiments/debug/gemma-memory/20261022-022641-worker-idle-release-cpu/summary.json)。
- [x] 独立规格与质量复核均通过，证据已归入同一CPU运行的results/。
- [x] 新运行复验相同阶梯与同512图，另做短文本/图文三方法固定输入一致性检查。仍在原03:16:23截止预算内，无自动重试，旧失败记录不改标。

公共 `execute_requests` 在生成及校验返回后调用可选的 `release_idle_resources()`，完成后才 yield；因此批处理和持久流入口都在发布响应前完成资源交接。Gemma 先做 `gc.collect()`，再在自身 `self.device` 的 CUDA context 内执行 `empty_cache()`；AR、EAGLE-3、DFlash 采用同一方法，target/proposer 不卸载。不提供该hook的后端保留原有行为；非法请求和加载失败不触发hook。

生成或校验失败先转换为可序列化证据，退出 `except` 并解除原始response/cycles引用后再清理，让GC能回收异常栈持有的临时对象。原本成功但清理失败时返回 `status=error`、`error.stage=cleanup`；已有错误时保留原 `error` 并另存 `cleanup_error`，部分token及trace继续保留。存在hook时，响应 `timings.cleanup_seconds` 单独记录清理墙钟，`worker_seconds` 包含生成、校验、错误留证和清理；原解码计时不变。若失败证据的 `timings` 本身不是对象，原值保存在 `invalid_timings`，新 `timings` 仅记录清理与worker耗时。

该修复只处理请求间闲置allocator缓存归还，不改变模型权重、索引、输入、采样或投机接受逻辑。

GPU验收：[24K阶梯与联合检索](../../outputs/experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/summary.json)及[两输入四路径回放](../../outputs/experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/summary.json)均通过，前者12条共有响应不变且查询向量完全一致，后者8响应/6组比较完全一致。旧失败debug保留。

当前正式运行策略：真实题目的request_timeout=None；加载/预热仍使用独立有限时限。8192 token长度停止会正常写出完整response与cycles，然后控制器结束该题；错误响应保留部分token、trace及可解析的已有计时。逐响应指标写入对应attempt的model-metrics.jsonl，不依赖轨迹是否完成。具体口径见[正式控制器](formal-runner.md)。
