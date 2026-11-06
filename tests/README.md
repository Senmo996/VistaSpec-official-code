# 纯 CPU 验收测试

- [test_multimodal_stage2.py](test_multimodal_stage2.py)：第二组最终动作解析的拒绝边界、历史输入隔离、当前目标/图像保留及ScienceQA评分字段隔离；`python3 -B -m unittest tests.test_multimodal_stage2 -v`，无需模型和GPU。

本目录按被测模块组织标准库 `unittest` 测试，当前公共协议测试在本层，尚无手工维护子目录。Python 自动管理的 `__pycache__/` 是可再生缓存；使用 `-B` 可避免生成。新增相同模块用例补入对应文件，独立功能建立 `test_<module>.py`。

| 文件 | 覆盖内容 |
| --- | --- |
| [test_contracts.py](test_contracts.py) | 请求/响应合法性，EOS、长度上限、root、树节点数、bonus、跨周期必需前缀、greedy 修正 token、非法类型/计数和显式失败 |
| [test_metrics.py](test_metrics.py) | 已验证/已提交接受数，路径接受率/树节点利用率，AR、空 trace 和缺失计时 |
| [test_compare.py](test_compare.py) | token/停止原因差异、前缀长度差异、请求/模型/生成/元数据一致性、错误响应与 malformed schema 诊断 |
| [test_worker.py](test_worker.py) | 模型加载/请求/解码/trace 验证失败的显式记录，禁止以不同方法身份返回成功；实际JSONL文件的Unicode分隔符、surrogate失败后继续、重复ID/输出独占 |
| [test_stream_worker.py](test_stream_worker.py) | 持久加载、错误后继续、超时/EOF/进程组清理、深层输入留证和输出会话归属 |
| [test_runtime.py](test_runtime.py) | EOS/预算优先级、默认生成规则、历史图像完整性与内容哈希；图像检查需 Pillow |
| [test_runner.py](test_runner.py) | 矩阵完整性，缺失/重复请求、非法元数据或损坏 trace 不能通过 |
| [test_decode_launcher.py](test_decode_launcher.py) | 进程清理失败仍保存状态，清理期间停止信号延迟处理后阻止继续运行；实际矩阵入口读取Unicode请求及完整输出/trace |
| [test_benchmark_budget.py](test_benchmark_budget.py) | 数据准备总预算、超时清理子进程、失败汇总与部分产物保留 |
| [test_benchmarks.py](test_benchmarks.py) | SWE dev 边界、字段白名单、MMBC 原图路径及候选筛选；不含真实题目或答案 |
| [test_gemma_precision.py](test_gemma_precision.py) | 目标/两种草稿的显式精度、CPU转换顺序、BF16视觉保留、FP32与TF32状态、默认配置及非法精度拒绝 |
| [test_gemma_decode.py](test_gemma_decode.py)、[test_gemma_messages.py](test_gemma_messages.py) | Gemma 接受/纠正/EOS/cache/中途失败及工具历史；解码检查需要 Torch |
| [test_qwen_backend.py](test_qwen_backend.py)、[test_qwen_patches.py](test_qwen_patches.py)、[test_qwen_tiny_models.py](test_qwen_tiny_models.py) | Qwen 多图/树 trace/上游补丁与真实小模型 CPU 一致性；按后端环境运行 |
| [test_agent.py](test_agent.py) | 真实观测回送、JSON错误、deadline、非有限值、原始证据及32768输出边界/提前结束 |
| [test_swe_tools.py](test_swe_tools.py) | 路径边界、隔离、超时后代清理、日志与UTF8截断 |
| [test_web_tools.py](test_web_tools.py) | 正文/链接/图片反馈、精确代理DNS例外、有界压缩解码、原始/图片载荷哈希、重定向、预算、部分失败及超时回收；离线伪传输，需要Pillow |
| [test_pdf_observation.py](test_pdf_observation.py) | 真实Poppler合成PDF文字/页面渲染、原始与渲染哈希、页码与共享图像预算、截止清理；离线CPU，需要Pillow及系统Poppler |
| [test_web_observation_smoke.py](test_web_observation_smoke.py) | 空网页观察不能仅凭格式标题通过工程检查 |
| [test_search_tools.py](test_search_tools.py) | 搜索原图/来源链接、结构化结果与后续请求、验证码/空结果、输入预算及下载证据一致性；离线检查 |
| [test_duckduckgo_search.py](test_duckduckgo_search.py) | Lite结构、一次URL解包、主机与非法链接过滤、字节/哈希/截止、验证码及Bing图片转交 |
| [test_search_chain_smoke.py](test_search_chain_smoke.py) | 完整工具链的实际候选选择、观察历史、图片留证、共享预算及失败汇总；离线伪传输 |
| [test_swe_agent_driver.py](test_swe_agent_driver.py) | SWE真实Agent接线、EOS展示规则、来源核验、工具反馈、差异归档与全程截止 |
| [test_mmbc_agent_driver.py](test_mmbc_agent_driver.py) | 人工MMBC开发清单、原题字段隔离、图像进入后续请求、预算及故障清理；无原题模型调用，需要Pillow |
| [test_fixed_request_replay.py](test_fixed_request_replay.py) | 固定完整请求保留、来源摘要及输入数量/生成预算拒绝；默认三种模型组的精度/GPU/显存门槛、显式诊断覆盖和无关参数拒绝 |

在项目根目录运行：

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

只检查默认入口、回放与矩阵调度时，使用 `PYTHONPATH=tests python -B -m unittest tests.test_fixed_request_replay tests.test_decode_launcher tests.test_runner -v`。`PYTHONPATH=tests` 使已有顶层测试辅助模块可导入；该组合共23项CPU检查。

只运行公共协议三个模块时可分别将 pattern 设为 `test_contracts.py`、`test_metrics.py`、`test_compare.py`。基础 Python 不含 Torch 时，框架相关检查跳过；Gemma 与 Qwen 用各自环境按模块运行，入口见 [后端说明](../sdbench/backends/README.md)，不能在 Gemma 的 TF 5 环境运行 Qwen TF 4 上游测试。检查使用人工 token 或小型随机真实模型，不下载模型、不安装依赖、不占 GPU。通过这些测试仅证明公共协议和 CPU 行为，不代表完整权重一致性、速度或 benchmark 已验收。公共字段权威说明见 [sdbench/README.md](../sdbench/README.md)。

- [test_interlv_data.py](test_interlv_data.py)：合成数据检查固定划分、评分字段隔离、权限、缺图/损坏图及 CLI；`python -B -m unittest discover -s tests -p test_interlv_data.py -v`。

- [test_interlv_retrieval.py](test_interlv_retrieval.py)：完整知识库门禁、编码器来源、无 NULL 回退、排序与图片句柄；19 项 CPU 检查已通过。

- [test_interlv_agent_driver.py](test_interlv_agent_driver.py)：17 项合成 CPU 检查覆盖共享资源、输入绑定、完整图片门槛、单轨迹预算、实际图片反馈、硬超时和 Unicode JSONL。

- [test_interlv_agent_tools.py](test_interlv_agent_tools.py)：合成Agent轨迹验证初始工具可用性、已提交图片编号、无效调用反馈、失败无句柄、资源终止以及恢复后的完整历史/计时。与驱动、Agent、排除和检索检查组合运行：`python -B -m unittest tests.test_interlv_agent_tools tests.test_interlv_agent_driver tests.test_agent tests.test_interlv_exclusion tests.test_interlv_retrieval -v`。

- [test_interlv_exclusion.py](test_interlv_exclusion.py)：7项合成检查覆盖题目过滤的答案隔离、严格默认与唯一缺图例外、来源在模型加载前校验、完整文本/图片候选分离和终止后不再调用模型；与原数据/检索/驱动/Agent组合共58项。

- `test_interlv_batching.py`：5项单patch投影数学一致性、独立图片batch与图像失败后文本落盘检查；投影3项需检索环境Torch，系统Python可运行其余2项。

- `test_fixed_request_replay.py`补充六条Qwen路径的图片预算传递、Gemma-only误传拒绝；与launcher/compare合计28项CPU检查通过。

- `test_interlv_agent_driver.py`新增3项检查：绑定旧失败运行的单次追加授权、保留原预约且拒绝第三次、准备不消耗名额及授权/提示快照漂移拒绝；与Agent/排除规则组合36项通过。

追加轨迹范围复核补充1项有效新索引替换拒绝检查；最终驱动/Agent/排除规则组合为37项，原37项结果及独立复核见产物索引。

## Gemma thinking 接入检查

`test_agent.py` 覆盖完整 thought 后的 JSON、单个原生工具调用、严格开关、畸形/重复通道与参数拒绝、原始历史/token/耗时保留。`test_gemma_precision.py` 验证四条 Gemma 路径的模板开关和比较元数据；`test_fixed_request_replay.py` 验证 thinking 的配置传递及3600/600秒预算。

驱动与轻量 Agent 模块单独运行：`envs/interlv-retriever/bin/python -B -m unittest tests.test_swe_agent_driver tests.test_interlv_agent_driver tests.test_agent tests.test_interlv_agent_tools -v`。核心/解码回归使用 `PYTHONPATH=tests:.` 解决既有顶层测试辅助模块导入。SWE 旧收尾测试将子进程回收压到10ms，和Torch重模块同进程运行时会因fork回收延迟失败；隔离组通过，实际驱动1秒回收期限及真实SWE收尾均正常，失败诊断记录在驱动检查（本机待恢复：`../outputs/experiments/debug/agent-action-policy/20261021-220915-gemma-thinking-drivers/README.md`）。

原生调用兼容检查（本机待恢复：`../outputs/experiments/debug/agent-action-policy/20261021-222012-gemma-native-tool-parser/README.md`）另保存4条真实输出的只读解析审计；不执行其中的工具命令。

## Gemma 原生工具续接

[test_gemma_agent.py](test_gemma_agent.py) 检查动态工具声明、严格解析、结构化reasoning/tool_calls、已预填thought续接和错误无派发；[test_gemma_messages.py](test_gemma_messages.py) 拒绝孤立或不匹配的工具结果。[test_gemma_precision.py](test_gemma_precision.py) 覆盖真实本地模板的多图顺序和思考保留，以及四路径共同的前缀元数据。CPU核心检查见归档（本机待恢复：`../outputs/experiments/debug/agent-action-policy/20261021-231247-gemma-native-tool-core/README.md`）。

## InterLV超时重试

[test_interlv_timeout_retry.py](test_interlv_timeout_retry.py)覆盖120秒生成/600秒加载边界、首次加最多3次重试、成功选择与失败保留、非超时终止、配置漂移、独占控制器、取消成本留证和真实CPU子进程回收（含PID namespace内独立session worker）。运行：`PYTHONPATH=tests:. envs/interlv-retriever/bin/python -B -m unittest tests.test_interlv_timeout_retry.RetryTests tests.test_interlv_agent_driver tests.test_agent tests.test_interlv_agent_tools tests.test_stream_worker tests.test_decode_launcher -v`。无GPU和真实题目；PID隔离检查需要Linux unshare，与实际入口环境一致。
# 正式规模与内存检查补充

- [test_stage1_formal_data.py](test_stage1_formal_data.py)：合成数据验证正式请求白名单、开发集排除、唯一任务及私有评分隔离。
- [test_gemma_memory.py](test_gemma_memory.py)：滑动KV跨窗口回滚、真实小型Gemma对照与所选层特征捕获；使用`envs/gemma/bin/python -B -m unittest discover -s tests -p test_gemma_memory.py`，无需GPU。

- [test_swe_oci.py](test_swe_oci.py)：OCI tag、摘要/预算与真实取消锁窗口回归。
- [test_gemma_formal_runtime.py](test_gemma_formal_runtime.py)：低开销计时、跨尝试缓存隔离与选层特征一致性。

- [test_formal_run.py](test_formal_run.py)：完整矩阵、数据/模型冻结、控制器解释器、重试与缺失成本统计。

- [test_formal_tools.py](test_formal_tools.py)：官方工具隔离、缓存与索引状态的合成CPU回归。

- [test_gemma_repetition.py](test_gemma_repetition.py)：temperature=0硬约束、HF重复惩罚等价、候选因果前缀/拒绝后历史、原生AR参数传递、Qwen拒绝及formal生成策略冻结。命令：`PYTHONPATH=tests:. envs/gemma/bin/python -B -m unittest test_gemma_repetition -v`。
- [test_repetition_stop.py](test_repetition_stop.py)：精确循环停止规则，含检测器与暴力复算一致、EOS/循环/长度优先级、请求指纹兼容、响应须停在首次触发点、AR 与三种草稿错误位置下的 SD 在同一 token 截断（包括接受块中途触发），以及 Gemma 原生 AR、Qwen 显式拒绝。命令：`envs/gemma/bin/python -B -m unittest tests.test_repetition_stop -v`（Qwen 环境同样通过）。

- `test_gemma_tool_image_boundary.py`：实际 Gemma processor 的工具图片边界、文本不变性、图像张量和多轮归属检查；使用 Gemma 环境。

- [test_interlv_duplicate_query.py](test_interlv_duplicate_query.py)：连续成功查询复用、失败后重试、不同工具/查询执行、图片句柄、原始Agent输出及全部解码计数保留。

- [test_balrog_sglang.py](test_balrog_sglang.py)：thinking/greedy预算、截断指标、严格动作解析及重复游戏动作执行；不需要GPU。

- [test_crafter_worker.py](test_crafter_worker.py)：图片归档解析、thinking/final隔离、截断及失败指标留存。

- [test_balrog_formal.py](test_balrog_formal.py)：64轮边界、五任务交叉、真实CPU环境固定seed与步数、截断指标和错误恢复；设置BALROG_TEST_TMP为项目内临时目录，以PYTHONPATH=tests:.加载。


可移植入口的检查为 test_bootstrap_reproduction.py、test_reproduce_balrog.py、test_reproduction_decode.py；新 clone 的推荐测试命令见 [复现指南](../docs/research/cross-server-reproduction.md)。历史数据相关测试需要对应本地归档。

## 双卡并行检查

[test_reproduce_balrog_parallel.py](test_reproduce_balrog_parallel.py)验证300项不重不漏、卡组隔离和并发汇总的半行处理；[test_gemma_placement.py](test_gemma_placement.py)使用小型随机网络在明确选择的两卡上核对FP32逐位输出、缓存身份和隐藏状态归集，不加载模型权重。整模型验收另见[本机说明](../docs/research/a40-paired-reproduction.md)。
- [test_reproduction_download.py](test_reproduction_download.py)：镜像哈希不符时拒绝下载，断点文件和旧路径的保留检查。

中断恢复由 `test_balrog_formal.py` 覆盖动作回放、错误状态拒绝、连续两次恢复及失败成本保留；`test_reproduce_balrog_parallel.py` 检查续跑来源、原截止时间、显式取消继承时限、不重复的剩余任务分块、无墙钟闹钟时的停止信号、资源精度限制和有/无时限下的有界OOM自动重启策略。`test_reproduce_balrog.py`检查默认null时限不会改变任务参数或旧协议。归档执行入口为 `envs/balrog-games/bin/python -B scripts/reproduction/check_reproduction_cpu_units.py test_reproduce_balrog test_balrog_formal test_reproduce_balrog_parallel`。

自动恢复监督器的模拟流程另验证首次OOM后切换来源继续，及相同输入在新进程仍OOM时停止；不调用真实GPU或模型。

- [test_reserved_pair.py](test_reserved_pair.py)：临时GPU预约的非预约组三组放行、诊断失败退出后归队、冻结参数拒绝篡改及OOM恢复命令路由。通过 `envs/balrog-games/bin/python -B scripts/reproduction/check_reproduction_cpu_units.py test_reserved_pair` 归档检查。

`test_reserved_pair.py`还覆盖官方采样诊断的进程身份校验、失败后的资源归还、控制/推理双环境核对及Transformers默认None重复惩罚的兼容。最新相关检查共9项通过。

- [test_msd_tiny_models.py](test_msd_tiny_models.py)：在`envs/qwen-msd/bin/python -B -m unittest tests.test_msd_tiny_models -v`运行真实随机小模型；对照原生AR、自定义AR、MSD及强制命中/不命中的ViSkip，覆盖不等长多图、EOS、预算、抑制和缓存重置。

MSD小模型检查另覆盖原版单图隐藏状态/KV的逐元素兼容，以及每个投机树节点与独立因果路径的完整logits一致性，包含多图mRoPE和显式attention mask；不能只靠随机模型argmax断言分支隔离正确。

- [test_msd_placement.py](test_msd_placement.py)：真实随机小模型的双卡输出、强制ViSkip、多图与缓存释放后重入检查，需要两张空闲GPU。
- [test_stage2_balrog.py](test_stage2_balrog.py)：非法正文不得执行动作、生成前历史不可被后续回复污染、token截断及环境truncation不得算成功。在游戏Python环境将`tests/`放入模块搜索路径，避免已安装的同名`tests`包遮蔽本地测试。

- [test_hivis_long.py](test_hivis_long.py)：7项实际小模型检查：分块隐藏状态/KV/logits、原生AR对照、逐图与批量视觉特征（含44图）、强制ViSkip及EOS/预算检查；单图视觉路径要求逐位相同。

- [test_stage2_history.py](test_stage2_history.py)：历史消融不得泄漏当前答案、首轮两条件输入相同、输入/物理卡组不同时不得判为可比、停止或token差异必须报错、统计使用累计计数与累计耗时；与真实四卡组GPU smoke共同验证正式回放入口。

- [test_image_ablation_rebalance.py](test_image_ablation_rebalance.py)：未完成单元不重复分配、两条件同卡组、半完成轮次固定原卡组、显式跨卡对照与严格token/停止原因比较。命令：`python3 -B -m unittest tests.test_image_ablation_rebalance -v`。

- [test_round_cache.py](test_round_cache.py)：目标图像/位置边界、会话隔离、轮次回退，以及真实小型Qwen/HiViS连续三轮生成内容KV、不同embedding来源与强制ViSkip的一致性。`envs/qwen-msd/bin/python -B -m unittest discover -s tests -p test_round_cache.py -v`。

- [test_cached_failure_extension.py](test_cached_failure_extension.py)：失败轨迹扩充必须排除已有任务及同游戏/seed别名、按固定候选顺序选择、排除不完整和基础设施失败；禁止用smoke来源填充正式样本。两方法汇总及空成功子组由 `test_stage2_history.py` 同时覆盖。

- [test_miniwob_agent.py](test_miniwob_agent.py)：坐标边界、单动作/多动作拒绝、无效语法与显式说明解析；真实浏览器交互由MiniWoB页面smoke另外验证。

- [test_maze_agent.py](test_maze_agent.py)：迷宫方向及终止标记严格解析、公开输入边界和完整历史/显式stop检查；用visgym-maze解释器执行unittest。

- [test_sokoban_agent.py](test_sokoban_agent.py)：推箱动作/标记边界、公开输入、自动通关、完整历史、原始/放大图尺寸；使用envs/sokoban解释器执行unittest。

- [test_sokoban_resume.py](test_sokoban_resume.py)：断点矩阵缺口选择、重复/非连续记录检测、逐轮缓存恢复保持原始提示、输出差异继续与输入/配置/设备变化硬失败。
