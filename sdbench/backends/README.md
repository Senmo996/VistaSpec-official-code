# 真实模型后端

按目标模型和上游实现组织后端。worker 通过配置选择后端，模型框架延迟导入；不得在失败时用 AR 输出冒充 SD。

接口为 `Backend(config).generate(request) -> (response, cycles)`，共享协议见 [上级说明](../README.md)。每个请求保留全部消息历史与本地图像内容哈希，重新建立当前请求的 KV cache。CPU 回归通过不代表实际 GPU 解码已验收。

## Qwen

[qwen.py](qwen.py) 提供 `QwenBackend(config)`，目标为 Qwen2.5-VL。所有路径指向已固定的本地权重；每个 worker 只加载一个后端。配置沿用公共 worker 的 `backend/method/model_id`，另需 `target_path/target_revision`；SD 与 custom AR 还需 `draft_path/draft_revision`。

| backend | method | 模型入口与环境 |
| --- | --- | --- |
| `qwen-native` | `ar` | 原生 Transformers `Qwen2_5_VLForConditionalGeneration`，在对应 Qwen 环境运行 |
| `qwen-vispec` | `vispec` / `ar` | [ViSpec SpecModel](../../third_party/ViSpec/vispec/model/spec_model_ours.py)，`envs/qwen-vispec/bin/python`，TF 4.51.3 |
| `qwen-hivis` | `hivis` / `ar` | [HiViS EaModel](../../third_party/HiViS/hivis/model/model_hivis.py)，`envs/qwen-hivis/bin/python`，TF 4.54.0 |
| `qwen-hivis-long` | `hivis` / `hivis_vskip` / `ar` | [hivis.py](hivis.py)：长上下文 FP32 HiViS，`envs/qwen-msd/bin/python`；可选草稿上下文策略 `draft_attention_window`（按位置开窗）与 `draft_turn_policy`（按轮次保留最近若干完整轮次），只作用于草稿 |
| `qwen-agent-rectifier` | `hivis` | [agent_rectifier.py](agent_rectifier.py)：在 `qwen-hivis-long` 基础上增加 `draft_feature_rectifier`，用训练好的低秩校正器去掉与内容相关的视觉历史偏移，可与 `draft_turn_policy` 组合 |
| `qwen-agent-msd` | `ar`、`msd` | [agent_msd.py](agent_msd.py)：MSD（Qwen2.5-VL）用于长 Agent 历史：目标分块 prefill、逐图视觉编码、按图像 span 对齐的草稿分块 prefill；可选 `draft_turn_policy` 与 `draft_feature_rectifier`（复用 Qwen2.5 校正器）。不用 ViSkip |
| `qwen-agent-rectifier-crop`、`qwen-agent-msd-crop` | `hivis`、`msd` | [agent_crop.py](agent_crop.py)：与 `qwen-agent-rectifier`、`qwen-agent-msd` 相同的选项，但 `draft_turn_policy`（必填）按裁剪实现：被隐藏的提示行不进入草稿缓存，保留行沿用原位置号，草稿每步只对保留行做注意力。单层草稿下与掩码实现给出相同的树（[test_agent_crop.py](../../tests/test_agent_crop.py)），原掩码后端与文件不变，其测量可复用 |
| `qwen-agent-return`、`qwen-agent-msd-return` | `hivis`、`msd` | [agent_return.py](agent_return.py)：ReTurn。在裁剪后端之上加两项：`draft_position_compaction`，把草稿保留行按 0..n−1 连续编号，合拢剪掉的历史图像和旧轮次留下的位置空洞；`draft_visual_rectifier`（`{"path", "variant": "visual" \| "constant"}`，只用于 HiViS），目标预填充时用注意力钩子取最后一个提示行对草稿看不到的图像和文字键的注意力质量，作为门控，校正生成行的草稿输入特征。MSD 版只做裁剪加压缩。测试见 [test_agent_return.py](../../tests/test_agent_return.py) |
| `qwen-agent-return-mse` | `hivis` | [agent_return_mse.py](agent_return_mse.py)：C3 训练目标消融后端。在 `qwen-agent-return` 的轮次裁剪（C1）与位置压缩（C2）基础上接入 MSE 特征差校正器 `draft_feature_rectifier`（`scope="generated"`），保持 `agent_return.py` 与 `agent_rectifier.py` 源码不变以复用既有测量。测试见 [test_c3_closure.py](../../tests/test_c3_closure.py) |
| `qwen3vl-eagle3` | `ar`、`eagle3` | [qwen3vl_eagle3.py](qwen3vl_eagle3.py)：Qwen3-VL-8B 目标，沿用 `QwenBackend` 的树形解码循环、接受规则、周期记录和 AR 基线（树 59/5/10，FP32）。目标前向为项目内逐层实现：预分配 KV、加性树掩码、分组 eager 注意力、交错 mRoPE、DeepStack 视觉注入，按层切分到两张卡；草稿为 [eagle3_draft.py](eagle3_draft.py) 的 EAGLE-3（读取目标第 2、18、33 层隐状态，选树算法移植自 MMSpec）。需 `envs/gemma`（transformers ≥ 4.57）；方法选项 `draft_turn_policy`、`draft_feature_rectifier`，`draft_turn_crop: true` 时轮次上下文按裁剪实现（默认 false 为掩码） |
| `qwen-agent-draft` | `hivis` | [agent_draft.py](agent_draft.py)：在 `qwen-hivis-long` 基础上增加 `draft_feature_offset`，草稿读取目标特征前减去校准得到的视觉历史偏移；方法设计见 [agent-sd-method](../../docs/research/agent-sd-method.md) |

两环境均使用 Torch 2.7.1。三个入口的目标加载均检查 Transformers `output_loading_info` 中的 `missing_keys/unexpected_keys/mismatched_keys/error_msgs`，任何剩余异常都明确失败；模型键名转换和合法 tied-weight 处理沿用 Transformers，不另设允许缺参数的白名单。`ar` 使用 greedy 目标模型逐 token 解码；custom AR 用于诊断上游目标实现与原生 Transformers 的一致性。SD 调用原始 `topK_genrate`、树注意力目标验证和 `evaluate_posterior`，按选中路径更新上游 KVCache；不会用 AR 代替 SD。下一目标 correction/bonus 延后作为下一周期 root，最终提交严格按全部 EOS ID 和 `max_new_tokens` 裁剪，已验证但未提交的尾部仍保留在 trace。

当前支持单 batch、单显式 CUDA 设备（默认 `cuda:0`）、BF16 或显式 FP32、eager attention、greedy、`repetition_penalty=1`。默认 `max_context_tokens=4096`，当前最高 8192；预算检查包括完整 prompt、输出上限和 SD 的 `depth+2` 草稿位置余量，超限明确失败，不截断历史。KV 存储按本次 prompt、输出预算和树宽分配，不改模型 RoPE 配置。图像处理固定慢处理器 `use_fast=False`，默认 `min_pixels=3136/max_pixels=262144`；所有历史角色、文本和图像保留，下一请求重新 prefill。比较元数据含原图字节哈希、实际处理后 `pixel_values/image_grid_thw` 的 shape/dtype/字节哈希、input token 哈希、chat template 摘要及实际 EOS/suppress 集合。

FP32 是单独的正确性诊断配置：目标、草稿和 AR 对照同时采用 FP32，关闭 matmul/cudnn 的 TF32，并将实际设置写入比较 metadata。通过 `python scripts/decode/prepare_decode_smoke.py --family qwen --qwen-dtype float32` 准备独立运行。它不能作为 BF16 性能结果；默认 BF16 保持原配置，已经发现的 token 分歧完整保留在 失败记录（本机待恢复：`../../outputs/experiments/smoke/decode-consistency/20261021-004809-qwen-decode-matrix/summary.json`）。同前缀 BF16/FP32 对照与显存失败见 诊断目录（本机待恢复：`../../outputs/experiments/debug/qwen-logit-differences/README.md`）。FP16 暂不开放：上游将加 mask 后的无穷值置零可能重新开放被遮 key，不能直接用它替换 BF16。

FP32的四轮真实SWE固定请求回放（本机待恢复：`../../outputs/experiments/smoke/decode-consistency/20261021-020805-qwen-fp32-decode-matrix-replay/summary.json`）通过六条路径、20项逐token对照，实际草稿提议与指标复算均通过。观察来自Gemma AR轨迹，Qwen没有重新执行工具；在线Qwen Agent仍须另验。

ViSpec 默认 `total_token=30/depth=3/top_k=8/num_q=2`；HiViS 默认 `59/5/10`，可通过 worker 配置显式修改。上游最小补丁保留在各 checkout 的 `git diff`：

- [ViSpec cnets_ours.py](../../third_party/ViSpec/vispec/model/cnets_ours.py)：多图压缩后 scatter 矩阵使用当前文本段与图像段长度，修复第二段与第一段长度不同造成的错位。
- [ViSpec spec_model_ours.py](../../third_party/ViSpec/vispec/model/spec_model_ours.py)：target 加载信息必须无异常；draft checkpoint 必须是非空参数映射，并严格检查全部键，拒绝 `None`、空 checkpoint、缺失或多余参数。
- [ViSpec modeling_qwen2_5_vl_kv.py](../../third_party/ViSpec/vispec/model/modeling_qwen2_5_vl_kv.py)：移除原构造器将 `max_position_embeddings` 强制改成 4096 的行为；请求 KV 容量由后端单独分配，保留模型位置配置。
- [HiViS model_hivis.py](../../third_party/HiViS/hivis/model/model_hivis.py)：在进入 draft 加载前严格检查 target 的全部加载信息。
- [HiViS utils_hivis.py](../../third_party/HiViS/hivis/model/utils_hivis.py)：支持多图 span 的 pruning；保留原实现的“完整视觉 span 加紧随其后的一个 token”策略，仅作用于 draft，目标输入不裁剪；格式不完整的 span 明确失败。

每周期保存真实树 token、retrieve indices、完整验证接受前缀、实际提交前缀和 CUDA event 时间。`prefill_seconds` 含视觉编码与目标 prefill；`decode_seconds` 从 prefill 后开始；`total_seconds` 为包含预处理、trace 收集与同步的壁钟时间。AR 的首周期目标验证时间包括 prefill，不能直接与 SD 的每周期均值解释成相同计时边界。NaN/正无穷目标 logits 明确失败；生成中途失败通过 `BackendFailure` 保留已经提交的 token、比较元数据与周期 trace。

CPU 回归入口：

```bash
envs/qwen-vispec/bin/python -B -m unittest discover -s tests -p 'test_qwen*.py'
envs/qwen-hivis/bin/python -B -m unittest discover -s tests -p 'test_qwen*.py'
```

[test_qwen_backend.py](../../tests/test_qwen_backend.py) 覆盖停止、tree trace、KV 择枝、失败保留与张量哈希；[test_qwen_patches.py](../../tests/test_qwen_patches.py) 重现并验证上游补丁；[test_qwen_tiny_models.py](../../tests/test_qwen_tiny_models.py) 用小型随机真实 Qwen 与真实 draft 在 CPU 验证文本、单图、多图、重复请求和 suppression 的 native AR/custom AR/SD token 一致性，也覆盖真实 checkpoint 的缺失键、额外键、错误 shape、完整加载、合法 tied weights、TF 4.54 原生旧键名转换及位置配置保持。小型 float32 回归不代表完整 7B BF16 的 GPU 验收或性能结论；实际运行记录由项目产物索引导航。

## Gemma

[gemma.py](gemma.py) 使用 `envs/gemma/bin/python` 中的 Transformers 5.10.2 / Torch 2.9.1，`backend=gemma`、`method=ar/eagle3/dflash`。目标由 `AutoModelForCausalLM` 原生加载，图片与聊天模板由 `AutoProcessor` 处理。target/draft 加载必须通过完整权重检查，拒绝缺失参数后随机初始化。默认 BF16、单 CUDA 设备、目标 eager attention、完整上下文上限 4096，不截断历史。

`ar_implementation=native_generate` 提供原生 `generate()` 参考；默认 AR 与两种 SD 使用 [gemma_decode.py](gemma_decode.py) 的明确 cache 循环。SD 草稿使用 DeepSpec 对应真实模型与 `_init_context/_propose/_update`，完整保留目标多模态 prefill。动态缓存保存全历史以支持裁剪，模型仍按自身配置应用 sliding masks。target 选择的 root、真实提议与接受前缀、下一 correction/bonus、EOS/长度裁剪和失败时已验证结果均进入公共 trace。

使用完整图片/文本历史，保存原图和处理后图像张量的哈希。没有结构化工具调用的 tool 消息显式转为 user 工具观测，并记录转换位置；原生结构化工具调用保持原格式。当前模板会重排带图片的 assistant 与其 tool 图像，因此遇到这一组合明确失败，避免图片绑定错误；普通 user 历史图片加 tool 新图片支持。

原生 AR 的计时为 CUDA 同步后的壁钟，逐 token 记录无独立周期计时；手写 AR/SD 记录 CUDA events 与详细 trace。当前计时用于工程检查；共享 GPU、同步和 trace 开销不应作为正式加速比。CPU 入口为 `envs/gemma/bin/python -m unittest discover -s tests -p 'test_gemma*.py' -v`，完整权重 GPU 状态见 [产物索引](../../outputs/README.md)。

当前无维护的子目录。新增目标模型在本目录建立独立模块并登记依赖环境和加载入口；自动生成的 `__pycache__/` 是可再生缓存。

当前扩展验证：Qwen FP32在基础与扩展共7个请求通过，见扩展汇总（本机待恢复：`../../outputs/experiments/smoke/decode-consistency/20261021-011745-qwen-fp32-decode-matrix/summary.json`）。Gemma BF16真实SWE输入出现相同前缀数值分歧，见诊断（本机待恢复：`../../outputs/experiments/debug/gemma-logit-differences/README.md`）；不能将基础请求通过解释为全benchmark一致。

Gemma另支持显式 `dtype=float16`：目标和草稿均用FP16加载，比较metadata记录实际精度，默认仍BF16。此配置来自单请求诊断（本机待恢复：`../../outputs/experiments/debug/gemma-logit-differences/20261021-013014-gemma-fp16-prefix/summary.json`），只证明该请求在FP16下AR/EAGLE输出一致；不等同于BF16输出，也不是全任务保证。七请求矩阵已发现FP16图像预填充NaN，故当前不能使用纯FP16完成两类Agent统一比较。视觉patch_dense投影溢出的诊断证据（本机待恢复：`../../outputs/experiments/debug/gemma-logit-differences/20261021-013842-gemma-fp16-image-nonfinite/summary.json`）已保存。原生generate与显式循环现共用非有限logits检查，拒绝NaN、正无穷和无有限候选；该检查不修补数值。

Gemma另提供显式混合配置 `dtype=float16, vision_dtype=bfloat16`：目标先完整BF16加载，只转换文本模块与输出头；视觉原始BF16权重和计算保留，草稿使用FP16。比较元数据同时记录文本/视觉精度。对应准备命令为 `python scripts/decode/prepare_decode_smoke.py --family gemma --gemma-dtype float16 --gemma-vision-dtype bfloat16`。七请求矩阵（本机待恢复：`../../outputs/experiments/smoke/decode-consistency/20261021-014215-gemma-fp16-vision-bf16-decode-matrix/summary.json`）通过21项对照。真实SWE四轮交互（本机待恢复：`../../outputs/experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/summary.json`）已通过链路检查，其四轮固定回放（本机待恢复：`../../outputs/experiments/smoke/decode-consistency/20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay/summary.json`）通过原生AR、公共AR、EAGLE-3、DFlash共12项对照。真实多模态Agent与正式性能仍待验证。默认仍全BF16。


Gemma现另支持 `dtype=float32, vision_dtype=bfloat16` 正确性模式：目标在CPU加载，文本模块/输出头在CPU转换后整体移入GPU；两种真实草稿同为FP32。禁用CUDA矩阵乘和cuDNN的TF32，并使用`highest`矩阵乘精度；比较元数据记录实际状态。准备命令为 `python scripts/decode/prepare_decode_smoke.py --family gemma --gemma-dtype float32 --gemma-vision-dtype bfloat16`，所有Gemma路径要求至少65000MiB空闲显存。默认仍全BF16，不将正确性模式的耗时解释为默认精度性能。

该模式由MMBC真实八请求回放中的FP16分歧触发；同前缀32token诊断通过，75项CPU回归及独立规格、质量复核通过。真实MMBC八请求的完整FP32矩阵已通过24/24项逐token对照，实际TF32状态与逐周期指标独立复算通过；SWE四请求12/12、文本/单图/历史图片三类fixture 9/9补验也已通过，结果以[产物索引](../../outputs/README.md)为准。先前FP16通过的基础与SWE请求不构成所有请求均一致的保证。

- [gemma_memory.py](gemma_memory.py)：保留7 token回滚空间的滑窗KV及指定层隐藏状态捕获；Gemma配置显式开启，默认旧路径保留。
- [gemma_return.py](gemma_return.py)：ReTurn 的 C1（草稿只看最近 2 轮，裁剪）与 C2（保留行连续编号）用于 DeepSpec 的 Gemma EAGLE-3、DFlash 草稿；配置 `draft_turn_crop`、`draft_position_compaction`、`draft_turn_policy` 启用，同一草稿的原版与 ReTurn 共用一份权重；单测 [test_gemma_return.py](../../tests/test_gemma_return.py)。C3 视觉门控校正器另加配置 `draft_rectifier`（校正器 .pt 路径，需同时开 C1+C2）：EAGLE-3 校正 fc 输出，DFlash 校正 hidden_norm(fc(·)) 输出，只改生成行；门控信号由 `GemmaHiddenAttentionMass` 在预填充时从 8 个全注意力层取得；单测 [test_gemma_rectifier.py](../../tests/test_gemma_rectifier.py)。

Gemma的`generation.repetition_penalty`现支持有限且不小于1的系数，保持temperature=0。原生generate与公共AR/SD目标校验按完整因果前缀应用相同惩罚，草稿提议策略不变；惩罚处理计入原有prefill/verify计时。具体诊断与适用范围见贪心重复修复。Qwen路径仍只接受rep=1。

## 双卡Gemma放置

[gemma_placement.py](gemma_placement.py)支持显式target_split_layer=24，将目标解码器分至两个可见CUDA设备，保留FP32文本/草稿及BF16视觉。原单卡默认路径不变；硬件适配和验收见本机说明（文档已删除，见 git 提交 93e419b）。

- [msd.py](msd.py)：第二组Qwen2.5的AR/MSD/MSD＋ViSkip适配，`qwen-msd-native/ar`为原生对照。严格加载、FP32、三轴位置、多图历史与共同EOS/token停止；沿用MMSpec的视觉门控及预取/替换顺序，省略终止后的无用预取。容量与正式配置以[第二组方案](../../docs/research/multimodal-agent-transfer.md)为准。

MSD/ViSkip当前[完整7B接入验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/summary.json)已通过16条短请求及12项AR对照。补丁另修复MMSpec目标在eager模式漏用树分支mask；多图单图兼容、逐节点logits和强制ViSkip的[10项CPU检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/summary.json)通过。此处尚不声称正式长历史容量或加速比。

- [qwen_placement.py](qwen_placement.py)：MSD目标的双卡层放置，视觉/嵌入/输出头和草稿在主卡，分界后的目标层在副卡；逐层移动共享张量并保持分层KV所在设备。当前验证分界为第8层，FP32、TF32关闭。

- [hivis.py](hivis.py)：官方HiViS草稿、共同Qwen目标、ViSkip开关和FP32分块预填充；65535为授权上限。视觉编码按独立图片顺序执行，避免eager注意力跨图屏蔽矩阵平方增长，保留全部图像及原单图调用；实测验收见实验二专题。

- [round_cache.py](round_cache.py)：轨迹/条件隔离、图像与位置校验的跨轮前缀缓存；HiViS显式开启并保存已提交目标/草稿KV，默认关闭。规则、计时与验收见[缓存专题](../../docs/research/cross-turn-cache.md)。


Gemma 的 `sibling` 也支持共享已按 `target_split_layer` 部署到两卡的同一目标；只允许切换草稿与方法选项，不允许改变目标切分、精度或权重。双卡正式恢复检查和数据沿用规则见 [Gemma 专题第 11 节](../../docs/research/gemma-agent-sd-check.md)。
