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
| [test_gemma_precision.py](test_gemma_precision.py) | 目标/两种草稿的显式精度、CPU转换顺序、BF16视觉保留、FP32与TF32状态、默认配置及非法精度拒绝 |
| [test_gemma_decode.py](test_gemma_decode.py)、[test_gemma_messages.py](test_gemma_messages.py) | Gemma 接受/纠正/EOS/cache/中途失败及工具历史；解码检查需要 Torch |
| [test_qwen_backend.py](test_qwen_backend.py)、[test_qwen_patches.py](test_qwen_patches.py)、[test_qwen_tiny_models.py](test_qwen_tiny_models.py) | Qwen 多图/树 trace/上游补丁与真实小模型 CPU 一致性；按后端环境运行 |
| [test_turn_policy.py](test_turn_policy.py) | HiViS 草稿的轮次感知上下文策略：对话段切分、保留全部即恒等、只保留回复 / 最近 K 轮 / 只保留观察的可见范围，以及缺少用户轮时报错；纯 CPU，无需模型 |
| [test_agent_draft.py](test_agent_draft.py)、[test_agent_rectifier.py](test_agent_rectifier.py) | 视觉历史特征校正：历史图像计数不含当前图、基准名到校准向量的映射与未知基准报错；解码时的校正器公式与训练网络逐元素一致。运行校正器测试需 `PYTHONPATH=.` |
| [test_agent_crop.py](test_agent_crop.py) | 轮次感知草稿上下文的裁剪实现与掩码实现逐周期等价：HiViS、MSD 比较草稿树和每次草稿调用的输出（`envs/qwen-msd`），Qwen3-VL EAGLE-3 比较草稿树（`envs/gemma` 运行 `Eagle3CropTest`）；随机权重小模型，提示含带图像的历史轮次 |
| [test_agent_return.py](test_agent_return.py) | ReTurn 后端：不丢行时位置压缩与裁剪的树完全相同；有历史图像和被裁轮次时，草稿首轮、后续提交行和树节点的位置都连续；MSD 压缩版可运行，且不丢行时与裁剪版相同；推理端视觉条件校正器与训练模块逐元素一致，且只作用于生成行（`envs/qwen-msd`） |
| [test_agent_msd.py](test_agent_msd.py) | MSD 长上下文草稿分块 prefill 的切块边界不落在图像 span 内、首尾相接覆盖整段 |
| [test_agent_baselines.py](test_agent_baselines.py) | PLD 查找规则（最近匹配、截断、跳过图像 token）；EAGLE-3 草稿分块首轮及加轮次掩码后与整段计算一致 |
| [test_qwen3vl_eagle3.py](test_qwen3vl_eagle3.py) | Qwen3-VL 逐层前向（含 DeepStack、分块 prefill、树掩码）与 Hugging Face 原生前向逐位一致；EAGLE-3 草稿的 mRoPE、分块写入、树结构与缓存不被树节点污染、贪心接受规则；轮次感知列偏置屏蔽的行不影响输出，`generated` 范围的校正器不改提示行，Crafter 与 GUI-Odyssey 有各自的校准键。需 `PYTHONPATH=. envs/gemma/bin/python -m unittest tests.test_qwen3vl_eagle3` |
| [test_agent.py](test_agent.py) | 真实观测回送、JSON错误、deadline、非有限值、原始证据及32768输出边界/提前结束 |
| [test_fixed_request_replay.py](test_fixed_request_replay.py) | 固定完整请求保留、来源摘要及输入数量/生成预算拒绝；默认三种模型组的精度/GPU/显存门槛、显式诊断覆盖和无关参数拒绝 |

在项目根目录运行：

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

只检查默认入口、回放与矩阵调度时，使用 `PYTHONPATH=tests python -B -m unittest tests.test_fixed_request_replay tests.test_decode_launcher tests.test_runner -v`。`PYTHONPATH=tests` 使已有顶层测试辅助模块可导入；该组合共23项CPU检查。

只运行公共协议三个模块时可分别将 pattern 设为 `test_contracts.py`、`test_metrics.py`、`test_compare.py`。基础 Python 不含 Torch 时，框架相关检查跳过；Gemma 与 Qwen 用各自环境按模块运行，入口见 [后端说明](../sdbench/backends/README.md)，不能在 Gemma 的 TF 5 环境运行 Qwen TF 4 上游测试。检查使用人工 token 或小型随机真实模型，不下载模型、不安装依赖、不占 GPU。通过这些测试仅证明公共协议和 CPU 行为，不代表完整权重一致性、速度或 benchmark 已验收。公共字段权威说明见 [sdbench/README.md](../sdbench/README.md)。

- `test_fixed_request_replay.py`补充六条Qwen路径的图片预算传递、Gemma-only误传拒绝；与launcher/compare合计28项CPU检查通过。

## Gemma thinking 接入检查

`test_agent.py` 覆盖完整 thought 后的 JSON、单个原生工具调用、严格开关、畸形/重复通道与参数拒绝、原始历史/token/耗时保留。`test_gemma_precision.py` 验证四条 Gemma 路径的模板开关和比较元数据；`test_fixed_request_replay.py` 验证 thinking 的配置传递及3600/600秒预算。

原生调用兼容检查（本机待恢复：`../outputs/experiments/debug/agent-action-policy/20261021-222012-gemma-native-tool-parser/README.md`）另保存4条真实输出的只读解析审计；不执行其中的工具命令。

## Gemma 原生工具续接

[test_gemma_agent.py](test_gemma_agent.py) 检查动态工具声明、严格解析、结构化reasoning/tool_calls、已预填thought续接和错误无派发；[test_gemma_messages.py](test_gemma_messages.py) 拒绝孤立或不匹配的工具结果。[test_gemma_precision.py](test_gemma_precision.py) 覆盖真实本地模板的多图顺序和思考保留，以及四路径共同的前缀元数据。CPU核心检查见归档（本机待恢复：`../outputs/experiments/debug/agent-action-policy/20261021-231247-gemma-native-tool-core/README.md`）。

# 正式规模与内存检查补充

- [test_gemma_memory.py](test_gemma_memory.py)：滑动KV跨窗口回滚、真实小型Gemma对照与所选层特征捕获；使用`envs/gemma/bin/python -B -m unittest discover -s tests -p test_gemma_memory.py`，无需GPU。

- [test_gemma_formal_runtime.py](test_gemma_formal_runtime.py)：低开销计时、跨尝试缓存隔离与选层特征一致性。

- [test_gemma_repetition.py](test_gemma_repetition.py)：temperature=0硬约束、HF重复惩罚等价、候选因果前缀/拒绝后历史、原生AR参数传递、Qwen拒绝及formal生成策略冻结。命令：`PYTHONPATH=tests:. envs/gemma/bin/python -B -m unittest test_gemma_repetition -v`。
- [test_repetition_stop.py](test_repetition_stop.py)：精确循环停止规则，含检测器与暴力复算一致、EOS/循环/长度优先级、请求指纹兼容、响应须停在首次触发点、AR 与三种草稿错误位置下的 SD 在同一 token 截断（包括接受块中途触发），以及 Gemma 原生 AR、Qwen 显式拒绝。命令：`envs/gemma/bin/python -B -m unittest tests.test_repetition_stop -v`（Qwen 环境同样通过）。

- `test_gemma_tool_image_boundary.py`：实际 Gemma processor 的工具图片边界、文本不变性、图像张量和多轮归属检查；使用 Gemma 环境。

- [test_balrog_sglang.py](test_balrog_sglang.py)：thinking/greedy预算、截断指标、严格动作解析及重复游戏动作执行；不需要GPU。

- [test_crafter_worker.py](test_crafter_worker.py)：图片归档解析、thinking/final隔离、截断及失败指标留存。

- [test_balrog_formal.py](test_balrog_formal.py)：64轮边界、五任务交叉、真实CPU环境固定seed与步数、截断指标和错误恢复；设置BALROG_TEST_TMP为项目内临时目录，以PYTHONPATH=tests:.加载。

可移植入口的检查为 test_bootstrap_reproduction.py、test_reproduce_balrog.py、test_reproduction_decode.py；新 clone 的推荐测试命令见 复现指南（文档已删除，见 git 提交 93e419b）。历史数据相关测试需要对应本地归档。

## 双卡并行检查

[test_reproduce_balrog_parallel.py](test_reproduce_balrog_parallel.py)验证300项不重不漏、卡组隔离和并发汇总的半行处理；[test_gemma_placement.py](test_gemma_placement.py)使用小型随机网络在明确选择的两卡上核对FP32逐位输出、缓存身份和隐藏状态归集，不加载模型权重。整模型验收另见本机说明（文档已删除，见 git 提交 93e419b）。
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

- [test_sokoban_agent.py](test_sokoban_agent.py)：推箱动作/标记边界、公开输入、自动通关、完整历史、原始/放大图尺寸；使用envs/sokoban解释器执行unittest。

- [test_sokoban_resume.py](test_sokoban_resume.py)：断点矩阵缺口选择、重复/非连续记录检测、逐轮缓存恢复保持原始提示、输出差异继续与输入/配置/设备变化硬失败。
