# 多模态专用投机解码的 Agent 迁移实验

## 2026-11-03：新增AI2D单轮对照

**14:06正式完成并核对**：[正式汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/summary.json)与接续运行均退出0；100题×AR/HiViS共200条唯一回复，100项两方法对照全部逐token一致，六个worker退出0，异常重启0次。两方法均100/100 EOS、81/100正确、99/100格式有效，格式失败题保留。AR/HiViS纯解码吞吐分别18.788/29.850 token/s；HiViS模型耗时加速1.481×、纯解码加速1.589×、平均接受长度2.675、接受率74.256%。统计使用累计token/累计时间，以及累计实际提交草稿token/累计验证周期（长度）或选中路径提议token（接受率）。原始周期和完整时间、协议结果已归档，可供后续同ScienceQA/BALROG归一化曲线对照；GPU0–5已释放。

用户要求再运行一个类似ScienceQA的单轮多模态基准。本轮选择AI2D科学示意图多选问答，只测AR和HiViS。[数据准备](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-135337-ai2d-test100-data-freeze-8b4429/summary.json)已退出0：采用[lmms-lab-encoder/ai2d](https://huggingface.co/datasets/lmms-lab-encoder/ai2d)固定提交 `c83a9b9692933aff8349157c88a413df9d02c4e5` 的两份test parquet（共139466424字节），逐文件验证发布者LFS SHA256。按分片文件名顺序拼接3088行，`Random(1234).sample`抽取100题再按行号排序，无模型反馈筛选；包含92张不同图片。行ID仅对应该固定版本的打包顺序，不称为作者原始题号。

为了不使用AI2D测试题调参，有限smoke和预热沿用已固定的ScienceQA validation8；它们只检查同一科学图文多选接口、完整解释/Final解析和两方法逐token一致性。AI2D的图片、问题/选项、答案范围、数据文件SHA及与开发图片不重叠已在零推理的数据审计中验证。独立保存public inputs和private scoring，答案不进入提示。新静态入口的17项CPU协议/汇总检查已通过，正式前还须同入口的16条GPU smoke退出0。

[自动接续运行](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e/README.md)于13:57启动，会话 `stage2-20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e`。[实时状态](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e/live.json)指向当前GPU验证或正式子运行，`results/gpu-smoke.json`、`results/formal100.json`保存各自日志和退出状态。正式100×2=200条响应，使用GPU0–5三组双卡，同一题两方法固定同物理卡组，顺序在卡组间轮换；此前BALROG继续使用GPU6–7。

[GPU smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-135805-ai2d-hivis-balanced-static-8-0768af/summary.json)已退出0：16/16回复有效、8/8逐token对照一致，六个worker正常退出。[正式100题](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/README.md)于14:00:23实际启动；[run.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/run.json)记录版本、物理卡组及参数，[results](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/results/README.md)包含实时分组进度和原始周期，已核对三卡组均生成正式响应。输入含预热的最大长度661 token，远低于共同预留上下文预算。

模型、FP32/TF32关闭、图像处理、temperature0、显式解释+Final、65535总上下文及8192回复上限与ScienceQA保持一致。单轮独立任务不跨题复用KV；每worker两次独立验证预热排除，首个正式请求保留真实冷启动计算。无正式请求/墙钟时限。OOM或worker退出最多全局3次、同请求1次重启；已完成请求不重复计入，失败尝试和实际退出码保留。GPU smoke只验语法/一致性；正式错误答案、格式失败和长度上限均保留，禁止事后重筛成功集。

汇总报告正确数、格式有效数、模型/纯解码/总时间、解码吞吐、平均接受长度、接受率、相对AR加速；原始逐周期记录可用于与ScienceQA和BALROG的百分比进度曲线对照。采样包含共享图片，后续不确定性估计应考虑图像聚类；不同benchmark为不同测量时段，不能把绝对耗时差直接归因于任务领域。入口：[数据脚本](../../scripts/multimodal_transfer/prepare_stage2_ai2d.py)、[自动接续](../../scripts/multimodal_transfer/run_ai2d_experiment.py)、[共享静态运行器](../../scripts/multimodal_transfer/run_stage2_static.py)。

这是第二个现象实验的权威方案，记录 2026-10-28 用户最新决定。它属于[研究规划](long-horizon-multimodal-agent-sd-plan.md)的第一步“现象验证”，不是该规划的第二步“原因分析”全部内容。第一组 Gemma 实验已完成，见[成功子集记录](success-conditioned-agent.md)。旧模型选择、thinking 要求和资源状态以本页对第二组的更新为准。

**2026-10-29最新授权：直接采用实验一Gemma三方法均成功的固定100题开展实验二，不再要求Qwen重新筛满100成功。** 这100题已有Qwen/HiViS闭环轨迹，28成功、72失败全部保留；其他候选停止筛选。正式矩阵仍为AR、HiViS、HiViS＋ViSkip，FP32、TF32关闭、65535总上下文、每轮8192输出、无正式时限。ScienceQA固定test100已完成，继续复用；新增完整历史回放和去历史消融，同一输入的三方法必须逐token及停止条件一致。候选身份来自Gemma成功集，输入历史与标签来自真实Qwen轨迹，不输入Gemma答案或未来观测。

输入、历史视觉token、输出和投机位置共同计入65535；树深度5预留7位置，因此8192输出完整预留时共同输入上限为57336。65535容量与开发Agent验收已通过；多图视觉容量另通过44/64图检查，不将单个负载下的容量当成任意负载保证。

## 已确定的设计

| 项目 | 决定 |
| --- | --- |
| 待验证问题 | 多模态专用SD从常规图文生成进入BALROG多轮交互后，加速收益是否下降；当前采用HiViS及HiViS＋ViSkip，允许结果不下降，不依据加速比选题。 |
| 模型与方法 | 共用Qwen2.5-VL-7B；AR、HiViS、HiViS＋ViSkip。复用官方HiViS草稿，ViSkip使用MMSpec开关策略；组合为项目适配，真实权重、65535容量及多图正确性已通过验收。 |
| 输出 | 不要求原生 thinking；所有方法及三种输入条件使用相同的显式说明＋最终值协议。保存全文，仅解析最终值执行动作或评分。 |
| Agent 数据 | 固定原Gemma成功100题：BabyAI-goto54、pickup31、open12、Baba-goto3，实际4类。使用对应Qwen闭环轨迹，28成功/72失败均进入全部方法和条件，不再筛Qwen成功。 |
| 对照范围 | 常规单轮图文基准＋BALROG 完整历史回放＋去历史消融。完整交互运行提供成功轨迹和端到端指标。 |
| 筛选效率 | Qwen源轨迹已完整；停止额外筛选，复用冻结输入，三方法在同一卡组重新计时。开发smoke通过后直接运行100题，不按成功、接受率、耗时或加速比删题。 |
| 精度与时间 | 保持 FP32 偏好、TF32 关闭；正式任务没有固定墙钟截止时间。上下文容量先实测，输入越界明确记录，不静默截断。 |

“一种方法成功”用于减少候选筛选成本，并不替代新模型、实现和图像历史下的输出一致性验收。方法实现或数值差异导致的不同动作、失败和资源问题都必须保留。

## 三种对照回答的问题

| 条件 | 固定输入与作用 | 不能据此声称的结论 |
| --- | --- | --- |
| 常规单轮 | 独立图像、问题、公开上下文和选项，没有 Agent 历史；衡量常规图文生成的 AR/SD 收益。 | 单一数据集不能代表所有图文任务；与 Agent 的差异同时包括任务、输出及输入分布。 |
| 完整历史回放 | 从冻结轨迹取某轮**生成前**的完整请求，保留系统提示、角色、历史文本和图片，给三个方法完全相同的输入。 | 拆成独立调用不等于变成普通单轮问题；离线回放耗时不是完整 Agent 端到端耗时。 |
| 去历史消融 | 同一轮保留系统规则、公开目标、当前观测与合法动作，只删除更早的 user/assistant 消息。 | 去历史改变了信息量，部分可观测任务的难度和输出会变化；不能要求两种条件答案一致或把差异全部归因于长度。 |

三种条件共同遵循同一输出协议、图像处理和生成参数；每个条件内部严格配对同目标 AR/SD。完整历史与去历史按 task_id、turn_id 配对；原始请求与派生请求分别保存及哈希。首轮两种历史条件应完全一致。

原始正式结果的 Qwen 后端每次请求重建目标和草稿缓存；把每一轮单独调用不会额外消除历史预填充。2026-11-02用户授权完善并验收跨轮缓存，新完整历史协议与状态见[缓存专题](cross-turn-cache.md)，新旧运行独立归档。不能把未来观测、该轮已生成答案、任务成功标签、评分字段或参考推理加入请求。禁止将历史压平成一个 user 文本后宣称输入完全相同。

## 常规图文数据与筛选边界

实施默认选择 **ScienceQA 官方 test 划分的有图子集**，使用官方任务 ID。原始来源为 [ScienceQA](https://github.com/lupantech/ScienceQA)，当前方法入口见 [MMSpec](https://github.com/killthefullmoon/MMSpec)。这属于本项目的统一对照协议，不宣称原封不动复现论文的全部提示和划分。

- 静态集先按 ID 排序，再用 seed=1234 固定抽取 100 个有图问题，不依据正确率或速度替换。validation 的少量独立题可用于格式检查；test 不用于调参。
- 请求白名单仅包含 question、choices、公开 hint 和 image；answer、lecture、solution 留在单独评分侧。零样例，不注入训练集参考推理。
- BALROG按2026-10-29授权固定原Gemma成功100题，不以Qwen成功为门槛。所有既有Qwen结果与额外筛选成本保留，额外候选不进入固定100题主比较。
- 静态全量与 Agent 成功子集的直接比较存在成功筛选差异；同时报告静态正确子集、Agent 全部已测试候选及成功子集的敏感性结果，明确各自样本数。不要把成功子集速度当作原始分布平均速度。
- 新模型预训练与公开草稿训练的数据重叠不一定完全可查，记录公开可验证的信息，不声称严格无污染。

ScienceQA已按下述固定版本完成test100与validation8的冻结，官方ID与图像对应关系已核对；历史MSD版本的300个候选已冻结；该版本已按用户决定停止，尚未得到100个成功任务清单。

## 显式说明与最终结果协议

实现入口：[multimodal_stage2.py](../../sdbench/multimodal_stage2.py)。版本 `visible-explanation-final-v1`，统一提示要求：

```text
Explanation: 根据可见信息给出本轮选择的说明。
<|FINAL|>一个合法答案或动作<|END|>
```

说明必须非空，最终标记必须完整、唯一、位于末尾，最终值严格属于候选集合。正文中的动作示例不执行；截断、多最终值、非法动作及尾随正文全部记为格式失败。不能补写模型说明、把答案插回模型输出或为延长输出强制填充。该检查只验证外显文本结构，不能证明它忠实反映模型内部计算。

说明、最终值和所有标记均计入 token 与生成耗时；解析成功、环境成功、EOS、token/轮次/上下文上限分别记录。模型回复格式检查通过不等于 Agent 任务成功。该模块已接入新的[Qwen BALROG驱动](../../sdbench/stage2_balrog.py)，实际多轮验收进行中；CPU检查不等于真实Agent验收。

## 上下文上限与容量检查

本节下述MSD/ViSpec限制为历史记录。当前HiViS正式目标为65535；采用目标与草稿分块预填充、完整KV历史、只计算目标最后预填充位置的词表logits。目标复用已验证的MMSpec/Transformers4.51兼容Qwen实现，HiViS草稿严格加载官方权重；不修改原RoPE配置。三个正式方法共享该目标实现和分块配置。

当前选定组合的配置：目标模型 `max_position_embeddings=128000`，MSD草稿为 **32768**。配置长度不是本机容量实测。旧[ViSpec/HiViS适配器](../../sdbench/backends/qwen.py)的8192软件保护不能直接作为新MSD实现的容量结论。MSD默认先在声明范围内检查；超过32768须单列外推诊断，不能直接进入正式比较。

进一步源码核对（2026-10-28）：[ViSpec位置编码实现](../../third_party/ViSpec/vispec/model/cnets_ours.py)的 `LlamaRotaryEmbedding` 按配置长度初始化 cos/sin 缓存，`forward` 只切片、不自动扩展，`apply_rotary_pos_emb` 直接按位置索引缓存。因此当前实现的8192不只是配置注释；移除公共适配器检查仍不足以支持超过草稿位置缓存的输入。扩展诊断需要显式处理位置缓存，并保持原范围的数值一致性；不能因此认定外推有效。当前尚无本机真实模型容量检查，8192是实现边界，不是已验证的稳定容量。

探测按以下顺序准备，实际每次调用预算和 GPU 卡组写入独立 smoke/debug 的 run.json：

1. 先在 4K、8K 总上下文完成真实 AR/SD 输出一致性、图像与多图历史、显存占用检查；保留原始 FP32 和 RoPE 配置。
2. 有余量时检查16K、32K。超过MSD草稿声明的32768位置仅作另行记录的**外推诊断**，不与声明范围内结果混为一组。达到OOM、非有限数值、运行错误或不一致时停止该路径的盲目扩展。ViSpec长度外推继续暂缓。
3. 容量以实际处理器 token 数计量，包含输入、生成预留和草稿树深度位置；同时检查草稿树 KV 存储额外占用。先短输出查正确性，再以拟采用的完整输出预留复查，不能从 64-token 检查宣称支持 8192-token 输出。
4. 记录成功档、首个失败档、图像数/视觉 token、文本 token、峰值显存、放置和错误。最大成功档只是该输入负载下的已测下界，不是所有任务的绝对上限。
5. 正式对比采用共同通过正确性且留有余量的配置；不能用三方法不同的截断、精度、设备资源或生成预算掩盖容量差异。必要的双卡适配须重新 smoke 后采用。

输出额度暂沿用第一组的 8192 作为**待容量验证的目标**，并非已确认适用于 Qwen：若总上下文仅 8192，显然不能同时容纳非空输入和完整 8192 输出预留。正式额度需在容量检查后解决这一冲突并统一冻结。原生模型长度、草稿声明长度、软件保护和本机实测容量四者分开报告。

## 指标、统计与尚待冻结项

主指标是每个输入条件下同目标 AR/SD 的加速比，以及从静态图文到 Agent 的加速比变化。报告预填充、解码和模型请求总耗时；完整交互另报告含环境/图像/解析的端到端耗时。接受率由实际草稿 token 计数汇总，平均接受长度注明是否包含根/补偿 token，不能把不同树配置的定义混用。

计时前固定预热、卡组、方法树参数和环境；同一卡组内交错/轮换方法，避免共享资源或执行顺序造成偏差。三路径使用同一Qwen MSD环境，并检查自定义目标AR、原生Transformers AR及两种SD的一致性；输出不一致不得合并成lossless性能比较。请求总墙钟与各阶段计时分别保留。为复用本机已验证依赖，环境使用Torch2.9.1＋Transformers4.51.3，与MMSpec声明的Torch2.7.0不同，必须在结果中披露。

按实际上下文、生成长度、图像/视觉 token 数和交互位置分层；对输出长度匹配的范围另报结果。短/长程阈值只用独立开发轨迹确定，正式前冻结，不根据加速结果调阈值。置信区间以**任务**为重采样单位，同轨迹多轮不当作独立样本；在相同配对集合上计算总时间比，并辅以任务级分布。

当前正式条件：FP32双卡第8层分界、65535总上下文、8192输出；固定Gemma成功100题、4734源决策轮，完整/去历史两条件×三方法共28404测量响应。四组双卡按任务rank模4固定分配，同任务各方法同物理卡组，方法顺序按组轮换，两种历史条件按任务/轮次交替；每worker两次独立开发预热。静态ScienceQA100使用原三卡组结果，硬件/并发差异与单次测量限制披露。上下文长度按连续值或预先给定分段展示，不按测试加速结果选择有利阈值。

## 当前实施与入口

- [MSD资源脚本](../../scripts/multimodal_transfer/prepare_msd_viskip.py)按固定revision及SHA-256恢复草稿。[当前续传/校验](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/README.md)已于12:55退出0，继承停止后的aria2分段；原失败记录保留。Qwen目标五个分片在[原资源运行](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1/README.md)已逐文件验证；该旧总运行因停止不再需要的环境/草稿而失败，不作为新矩阵的整体验收。
- [环境导入验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/summary.json)已退出0。`envs/qwen-msd`只读复用Gemma的Torch2.9.1，独立安装Transformers4.51.3，不修改Gemma。版本锁见该运行的`environment.json`。
- [MSD后端](../../sdbench/backends/msd.py)已接入统一worker，原生AR为`qwen-msd-native/ar`，共享自定义目标为`qwen-msd/ar,msd,msd_vskip`。目标及草稿严格加载、TF32关闭、三轴mRoPE位置保持；[补丁](../../repro/patches/MMSpec.patch)将原单图视觉特征旁路扩展到多图历史。
- [8项真实随机小模型CPU检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-124930-msd-tiny-correctness-env-0baba5/summary.json)已全部通过、零跳过：原生/自定义AR与MSD/ViSkip逐token一致，包含不等长多图、强制触发门控、EOS/预算与抑制。先前误选系统Python而跳过8项的运行记为失败，未计作验收。
- 首轮[完整7B检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6/README.md)16个请求均执行，但验收失败：原生/自定义AR四题全部一致，两条SD都出现偏差。原因是MMSpec自定义Qwen目标显式跳过eager模式的投机树分支遮罩。已在同一补丁补齐遮罩，并按真实KV前缀定位树列。
- 修复后的[10项CPU验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/summary.json)已全部通过，新增逐节点全logits对照独立因果路径，避免随机小模型仅比较argmax漏检。单图草稿隐藏状态/KV与未修改上游逐元素一致；[33项运行器回归](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-125948-msd-worker-runner-regression-corrected-c20761/summary.json)也通过。
- [当前完整7B重验](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/README.md)已于13:10:03退出0：GPU0/2/4/6各一条路径，16个短请求、12项逐token对照全部通过，四个worker均退出0，显式说明和最终答案解析通过。最大128输出token；其中文本fixture按64-token诊断预算停止，不代表完整Agent任务成功。复用首轮已完成的资源SHA验收，并检查全部文件的inode、大小、mtime/ctime未变；不重复读取18GB权重。单卡短输入放置不预先决定正式长历史双卡方案。入口：[check_msd_backend.py](../../scripts/multimodal_transfer/check_msd_backend.py)。
- [显式协议11项CPU检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-101638-visible-protocol-and-replay-ff25ac/summary.json)已通过；实际BALROG环境接线及容量检查已按下述运行启动。
- [双卡小模型检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-141322-msd-paired-placement-4e16dd/summary.json)两项通过；[双卡完整7B矩阵](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225/summary.json)于14:15:35退出0，16响应、12项逐token对照和四条路径的显式最终值全部通过。目标第8层为双卡分界，视觉/嵌入/输出头与草稿在主卡；每请求后释放KV引用，不改变计算精度。
- 新[Agent驱动CPU检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc/summary.json)14项通过、零跳过；先前同名`tests`包遮蔽导致的导入失败保留为独立失败运行。
- [真实多轮与容量检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-142440-msd-balrog-and-context-013ebd/README.md)于14:25启动。GPU0/1、2/3、4/5分别运行AR/MSD/MSD＋ViSkip容量阶梯，GPU6/7执行五类BALROG开发题（seed4242，每题最多8轮、每轮512输出），随后在同卡组回放两种SD并检查去历史输入。开发题不会进入正式100题。
- 容量阶梯使用两张112×112开发观测、实际处理器输入4096/8192/12288/16384/24576/32728 token，先强制32输出；每方法首次OOM后停止加长并保存该worker真实退出码1。共同档位逐token一致后，在不超过8192的共同输入档强制实际生成8192 token，再次核对三方法输出；禁用EOS仅用于此容量诊断。该运行不直接启动正式筛选，需先检查容量/协议结果并冻结正式配置。
- 上述联合检查的容量部分已完成：三方法4096/8192输入＋32输出均一致，首次OOM均为12288输入；随后8192输入＋8192实际输出全部完成、两项长输出对比逐token一致，三个压力worker均退出0。证据：[长输出对比](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-142440-msd-balrog-and-context-013ebd/results/stress-comparison.json)。这是两个112×112图像、32视觉token的负载下界，不是任意多图输入的绝对容量上限。
- 联合检查整体仍为**failed**：其37个完整历史请求和5个去历史请求的84项AR/SD对照全部一致，但两类Baba开发题未遵守最终标记，未执行动作；BabyAI-goto完成任务，另两类BabyAI达到8轮开发上限。不得因容量通过将整个联合运行改为通过。
- [明确列举合法最终行的修订检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-143324-balrog-explicit-final-reminder-a64067/summary.json)已于14:38:58通过：9响应、6对照和三worker退出均正常；列举所有合法值，不提供正确答案。公共`final_line_reminder()`用于统一追加当前轮格式要求，解析规则保持严格；不得容错执行格式不完整的动作。
- [修订后的五游戏多轮检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-144238-balrog-visible-final-multiturn-fa7822/README.md)于14:42:38启动，GPU6/7，使用`repeat_final_lines=true`、每轮8192输出预留、总上下文16384，开发每题仍8轮。仍是smoke，该轮于14:54:35退出0：37个完整历史请求、5个去历史请求、84项AR/SD对比全部一致，五类游戏均无格式错误。开发8轮预算内只有BabyAI-goto成功，其他四题达到开发轮次上限；不当作正式成功率。
- [ScienceQA数据准备](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-144339-scienceqa-data-freeze-12a88e/summary.json)于14:44:43退出0。官方JSON提交`2cbf8318e07b9ece895bb2ae605e71e38d623264`，HF revision `f18b0a70359ebfb41f658fd564208d0355b013f4`；test的2017个有图ID按数值排序再用seed1234抽100，validation独立抽8。[数据及哈希入口](../../outputs/data/scienceqa/stage2-f18b0a70359e-12a88e/manifest.json)。首轮数据准备因同文异图题的歧义ID而失败；复用已校验parquet，对歧义项从官方S3 ZIP按ID读取图像，以ETag固定HTTP ranges，再与HF图像原始字节精确匹配，保持原抽样ID不变。出处为官方仓库`tools/download.sh`中的ZIP地址，不按行号猜测重复题身份。
- [ScienceQA验证题GPU运行](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-144723-scienceqa-visible-validation-771c47/README.md)完成24响应且三个worker均退出0，但控制器汇总误把task_id当作响应顶层字段，失败记录保留。[独立汇总复核](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-144856-scienceqa-validation-summary-88a971/summary.json)读取已完成的原始GPU记录、未重复推理，24项严格解析与16项逐token对照全部通过，三方法均答对7/8；正确率不是此smoke的通过门槛。100题test尚未推理。
- [正式运行器的三题验证检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-145729-scienceqa-balanced-static-3-24451c/summary.json)已通过：同一执行器的三组双卡、轮换顺序、每worker两次验证预热、结果排除预热及配对汇总正常。
- **正式静态实验已启动**：[ScienceQA test100](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-145846-scienceqa-balanced-static-100-cc73d5/README.md)，正式推理于15:00:10开始。GPU0/1、2/3、4/5按固定任务rank模3分组，同一题的三方法保持同一物理卡组，方法顺序分别为AR→MSD→ViSkip、MSD→ViSkip→AR、ViSkip→AR→MSD。共300个测量响应和18个独立validation预热响应，测量重复数1；无请求/墙钟时限。精度FP32、TF32关闭、总上下文16384、输出8192，所有静态输入已用真实处理器确认输入＋8192＋7≤16384，未截断或替换题目。错误答案、格式失败及长度限制都保留在固定test集合；输出不一致使lossless性能比较失败。入口：[run_stage2_static.py](../../scripts/multimodal_transfer/run_stage2_static.py)。
- **正式BALROG筛选已启动**：[MSD成功集筛选](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-150624-balrog-msd-screen-success100-139184/README.md)。候选按五游戏交替排列，每游戏60个新seed（20261028至20261087），共300，目标前100个成功任务；不使用开发seed4242。仅MSD执行筛选，FP32双卡、每轮8192输出、64轮，总上下文16384；保留所有候选失败和原始模型输出。GPU6/7立即开始，其他三组明确等待正式静态run成功退出，不能凭瞬时空显存抢占正在加载的静态worker。之后四个独立游戏进程共用文件锁队列，按已完整结束的候选前缀取成功题；达到100后停止新分配，至多3个已在运行的更高rank候选完成并另行保留。候选耗尽不足100时明确记录，不自动扩大范围。入口：[screen_stage2_balrog.py](../../scripts/multimodal_transfer/screen_stage2_balrog.py)，[六项队列/选择边界CPU检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-150505-stage2-screen-rank-check-b909d5/summary.json)通过。
- 筛选的完成不等于实验二全部完成：待成功集冻结后，仍需补齐三方法的完整历史回放、去历史消融及完整任务核对，按统一任务口径统计迁移收益。当前两个正式run均为新归档，没有将smoke/debug移动或改标签作为正式结果。
- 后续顺序：真实一致性验收 → BALROG开发轨迹与容量检查 → 冻结数据/正式配置 → 单方法筛选与入选题补齐 → 三条件配对分析。资源及smoke结果不改标签作为正式结果。

当前适配保留MMSpec ViSkip的实现顺序：树验证、预取下一棵树、按最后接受节点的视觉注意力决定是否插入一次AR，命中后重建草稿树。默认阈值0.35、每轮探测，与MSD共用树参数（当前smoke为59/5/10）。多余草稿开销保留并计时，不将其偷偷改成另一种门控算法；周期记录区分验证的树与被替换的预取树。两条SD统一省略已知EOS/预算终止后的预取，取消上游启发式重复尾部停止，使用与AR相同的EOS和token预算，以上适配须随结果披露。

## ViSpec替代候选核对（2026-10-28）

本节保留方法选择前的调研证据；当时只读取仓库、元数据和配置。用户后续选择MSD＋ViSkip后，其资源及测试按上一节执行。以下“配置长度”均不是本机实测容量。

| 候选 | 已核对证据 | 对当前实验的限制 |
| --- | --- | --- |
| [HiViS](https://github.com/lnn-ops/HiViS) | 已有对应Qwen2.5-VL-7B公开草稿，配置128000；固定提交中的`cnets_hivis.py`支持动态扩展RoPE缓存。 | 本地公共适配器仍需解除8192软件保护并做真实一致性/容量检查；不能宣称已支持128K Agent。 |
| [MSD](https://github.com/Lyn-Lucy/MSD)／[MMSpec接入版本](https://huggingface.co/Cloudriver/MSD-Qwen2.5-VL-7B-Instruct) | 原作者发布Qwen2-VL草稿；MMSpec另提供Qwen2.5接口及Cloudriver权重，文件约1.61GB，配置32768。 | 第三方benchmark版本不可标成作者官方Qwen2.5草稿；训练目标与来源需进一步核对，严格加载与输出一致性尚未验收。 |
| [ViSkip](https://github.com/killthefullmoon/MMSpec) | 视觉相关性控制投机开关；Qwen2.5有`msd_vskip`和`sam_vskip`入口，SAM版本不需训练神经草稿。 | 是叠加策略；用MSD承载仍受其限制。采用SAM需同时跑SAM对照，不将两个变体算作两个独立草稿方法；默认停止/重复处理、位置和缓存仍需适配验收。 |
| [DREAM](https://github.com/SAI-Lab-NYU/DREAM) | 官方列出LLaVA-1.6-Vicuna-7B草稿，实际有1.21GB权重；草稿配置2048，但`cnets.py`会动态扩展位置缓存。 | 不能仅据2048认定硬上限；对应目标`llava-hf/llava-v1.6-vicuna-7b-hf`的text配置为4096。未找到原版DREAM直接匹配当前Qwen2.5目标的公开草稿；作为短历史补充更合适，不能当成长上下文替代已经解决。 |
| [GLANCE](https://github.com/js-lee-AI/GLANCE)、[SpecFLASH](https://github.com/ZihuaEvan/FlashSD)、[SpecVLM](https://github.com/haiduo/SpecVLM) | 有公开实现及多模态专用设计。 | 本次核对的入口仍要求本地已训练head/checkpoint，尚未确认可直接获取的完整匹配草稿；不因此宣称权重绝对不存在，也不自行启动训练。 |

MSD元数据：Cloudriver revision `20715f9fee2a1b309b1a0a949ca71b530631fbc2`，权重SHA-256 `7abebece2d134db012c6c65a9a304b72a3dacb7dae859c1dc2bb60911973547f`；原作者`lucylyn/MSD-Qwen2VL-7B-Instruct` revision `c764d2ebd9b45d86dbf7960bffc918806c015234`，权重SHA-256 `9222c33dedc380150a23e02772440364feaaa23c5c5512a7e6998d9786dbd058`。两文件哈希不同只能说明文件不同，不能证明按新目标重新训练。MMSpec代码核对提交为`290486861eabd746075ca776adb66175636c1fc0`，Qwen2.5分支存在，但草稿加载仍有`strict=False`，接入前需核对真实缺失/额外键。

DREAM代码提交`c578195bef0138f00edfe0b98c6d149f3b103316`；公开草稿`HideonBed12138/DREAM-llava-v1.6-vicuna-7b` revision `d2625ad7924a6f274b4177aa9ea56d671be38a51`，权重1214307130字节。官方公开权重表只列该组合；论文在其他目标上有实验不等于对应权重已发布，DREAM-S也不直接作为原版DREAM资源。

候选核对后的用户决定已落实为本页开头的AR/MSD/MSD＋ViSkip矩阵；其余候选仅保留调研记录。Cloudriver模型卡引用原作者Qwen2-VL草稿，尚无证据证明为Qwen2.5重新训练。结论必须限定为所用公开权重及适配版本；需要先确认常规图文条件下确有可测加速，避免将草稿与目标匹配问题直接归因为Agent迁移。

正式静态test100已完成（见[汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-145846-scienceqa-balanced-static-100-cc73d5/summary.json)）：300个测量响应、200项配对对照全部一致，九个worker退出0。三方法各7473个输出token、89/100答对、99/100格式有效；1个格式失败样本保留且计错，未筛除。累计预填充＋解码时间AR447.386秒、MSD330.120秒、MSD＋ViSkip330.428秒，对应加速比1.3552×和1.3540×；这是本机FP32双卡、一次平衡顺序测量的静态对照，尚不代表Agent迁移收益。总请求墙钟另见汇总。

静态正式run成功退出后，BALROG监督器已实际将其余三卡组加入，当前四组双卡均在MSD候选筛选；保留300候选/100成功目标和无墙钟时限。

## 2026-10-28 15:52：取消MSD，核对HiViS128K

MSD筛选已通过原tmux会话发送SIGINT停止，真实退出码1；四个模型worker均已退出，8张GPU显存归零。已完成45个候选、8个环境成功，另4个在途任务的部分记录保留；[取消记录](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-150624-balrog-msd-screen-success100-139184/cancellation.json)区分主动取消和基础设施故障，不自动续跑。旧静态100题的MSD速度结果不改名为HiViS结果。

HiViS固定资源：官方代码提交`6db36b241eaf733ec313cbc9b86206c0f20762c9`，草稿仓库`Irisssme/HiViS-Qwen2.5-VL-7B-Instruct` revision `6dd8717d912a5626d6ad4e81b124c54bb8a08ef2`。本地配置`max_position_embeddings=128000`；`cnets_hivis.py:LlamaRotaryEmbedding.forward`在请求长度超过缓存时重建缓存。`model_hivis.py`中的32768覆盖仅作用于非Qwen目标，Qwen分支保留自身配置。

需要分开报告配置范围、训练/评测范围与本机容量：`ge_data_qwen.py`默认文本截断2048、多模态4096，可由参数覆盖；这既不能证明发布权重只在该长度训练，也不能证明已经在128K训练或评测。本机目前只有HiViS元数据，3,266,420,240字节的`model.safetensors`尚未就绪；现有公共`qwen-hivis`适配器还设有8192软件保护，尚需严格加载、长上下文预填充适配、AR一致性及容量实测。换草稿不会自动消除目标模型FP32完整注意力矩阵的显存开销。

## HiViS重新运行入口（2026-10-28）

- [权重续传](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/README.md)：固定官方revision和SHA，保留原停止任务的分段映射。
- [CPU六项验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-161413-hivis-chunked-cpu-correctness-967b25/summary.json)：已退出0、零跳过，实际小模型验证分块隐藏状态/KV/logits、多图、强制ViSkip、EOS及预算。
- [完整7B四路径验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87/README.md)：四组双卡，原生AR/共同目标AR/HiViS/HiViS＋ViSkip，20个短请求和15项逐token比较；完成权重后运行。
- [HiViS后端](../../sdbench/backends/hivis.py)：目标与草稿以512 token分块进行因果预填充，保留完整历史；ViSkip只保留末层所需注意力，仍使用原MMSpec聚合方式、阈值0.35和每轮探测，计入预取/替换草稿开销。不会静默切低精度或删历史。
- [长上下文与五游戏验收](../../scripts/multimodal_transfer/check_hivis_agent.py)：8192/16384/32768/57336/65496实际输入＋32强制输出，全部一致后以57336输入＋8192实际输出复核65535总预算；每方法首次容量故障停止加长。并行五游戏开发题、多轮完整历史及去历史逐token对照。仅容量smoke使用有限请求超时。

正式统计重跑旧MSD的所有数据条件；新ScienceQA结果使用新RUN_TAG，BALROG300个候选从头筛选，目标100成功；不把旧MSD数据或诊断产物改名为HiViS正式结果。候选不足100时明确报告，不擅自扩池。

### 16:28接续状态

HiViS权重已于16:19:19校验完成；四组完整7B的20响应/15逐token对照全部通过，原GPU控制器因汇总字段误读退出1，失败记录保留。[独立汇总复核](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e/summary.json)读取原始响应重算检查，退出0且没有重复推理。

[65535容量与开发Agent](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/README.md)已启动四组双卡，512-token因果预填充分块不截断历史。[重跑接续控制器](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-162752-hivis-65535-authorized-reruns-3a6acd/README.md)等待真实退出0后自动运行validation8，再新建正式ScienceQA100与BALROG筛选。正式阶段先三组静态＋一组筛选，静态结束后四组筛选；所有正式工作无固定墙钟时限。该控制器当前范围是重跑此前已执行的静态与筛选阶段；成功集之后的正式完整历史/去历史配对分析仍须独立归档，不把该控制器退出等同于实验二全部完成。

## 17:15：Gemma成功任务优先

用户要求优先选择实验一Gemma已验证成功的BALROG任务。已冻结100个优先候选＋200个补充候选，总模型候选上限300不变；按Gemma原冻结清单顺序测试前100题，随后沿用原Qwen候选顺序，排除相同游戏/seed及相同初态。原候选中2个重复初态被跳过；没有按耗时、接受率或加速比排序。

[独立CPU准备检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-171354-gemma-success-priority-candidates-ecd36d/summary.json)已退出0：300份Gemma正式成功汇总的SHA核对通过，100个初态与当前环境一致，300个候选唯一，按已完成前缀取前100成功的逻辑仍通过；零新增模型调用。[候选清单](../../outputs/data/balrog/20261028-171354-gemma-success-priority-candidates-ecd36d/manifest.json)保留Gemma任务ID和原正式记录映射。优先100题构成为BabyAI-goto54、pickup31、open12、Baba-goto3，没有Baba-make-win；完整300候选仍含五类游戏，最终选中分布需如实报告。

[新接续控制器](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf/README.md)已启动，替代尚未生成静态/筛选子任务的旧控制器。旧控制器的真实退出1和源码快照保留；已有GPU容量/Agent检查没有重启或中断。ScienceQA100、FP32、65535/8192/64预算及无正式时限均保持。

该改动使任务选择以Gemma成功为优先条件，便于检查实验一/二共同任务，但不代表无条件BALROG总体分布。每题仍由当前Qwen＋HiViS真实重新执行；失败保留并按候选顺序补足。模型提示只使用当前环境观测和公共规则，不含Gemma输出或未来动作。


## 2026-10-28 19:35：静态完成、多图视觉故障修复及续跑

[65535容量与开发Agent验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/summary.json)于17:22:15退出0：三个方法通过8192/16384/32768/57336/65496输入＋32输出，57336输入＋8192实际输出＋7预留也逐token一致；五游戏开发的37完整历史请求及5去历史请求，共84对照一致。该容量构造只有2张112×112图片，不能代表任意多图视觉容量。

[ScienceQA正式100题](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047/summary.json)于17:35:41退出0：300响应、200对照一致、9个worker均退出0。各方法7473输出token、89/100正确、99/100格式有效；格式失败保留计错。AR/HiViS/HiViS＋ViSkip累计模型时间（视觉与语言预填充＋解码）为444.547/288.917/290.540秒，相对AR加速1.5387×/1.5301×。这是一次平衡顺序的静态对照，尚无正式Agent加速结论。

[原BALROG筛选](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-172643-balrog-hivis-screen-success100-469655/summary.json)于17:59:57退出1：8个终止候选，其中2成功；rank1的Baba-goto在第44个模型请求、44张历史图片时视觉eager attention申请12.12 GiB而OOM。原目标视觉注意力虽然屏蔽跨图关系，仍构造所有patch拼接后的平方矩阵。已冻结原源码快照（`results/before-vision-recovery-*.py`），与原run SHA一致；失败日志和结果均保留。旧失败汇总的`selected_count=2`仅为已有成功数，实际没有生成冻结选择文件，不代表100题成功集。

修复在共同HiViS后端中逐张编码独立图片，再按原顺序拼接全部特征；不截断图片、历史或token，不改变FP32、目标/草稿权重或ViSkip规则。单图仍直接执行原视觉调用，因此单图ScienceQA静态结果可以复用。多图浮点计算形状发生变化，使用下面的一致性证据；后续三方法Agent正式比较必须全部使用该共同修复版本，不混合修复前后多图耗时。

[视觉恢复smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3/summary.json)于19:34:54退出0：7项实际小模型检查（含44图特征容差、单图逐位相同），21个完整7B响应、14项方法间对照及15项原生历史对照全部逐token一致。原故障44图请求保持8192输出预算，实际101token且三方法相同；另64图容量检查通过。44图HiViS/ViSkip主卡峰值allocated约20.70GiB、副卡22.07GiB。该检查是诊断，不加入正式成功筛选或速度统计。

[CPU恢复smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261028-193447-balrog-screen-prefix-recovery-39fb3b/summary.json)于19:34:57退出0：新建游戏环境，复用43轮已存Qwen响应，逐轮核对输入图片SHA、文本、动作、奖励、前后观测与结束状态；零新增模型调用。恢复以实际环境执行为依据，不能仅通过复用历史文本继续。

[正式续跑](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/README.md)于19:35:17启动四组双卡。继承8个候选终态及2成功，rank1从未完成的turn043继续，其余从rank9开始；300候选/100成功目标、完整候选顺序、65535总上下文、8192输出、64模型轮和无正式时限保持。首次有明确诊断的修复续跑计1次；新故障停止诊断，禁止无限盲重试。原始推理成本仍属于旧run，CPU恢复耗时不计作新模型耗时。续跑入口及命令见[scripts索引](../../scripts/README.md)。

当前阶段仍是构建成功任务集；正式完整历史回放、去历史消融及跨静态/Agent比较尚未完成。不能从当前静态加速或2个筛选成功推出迁移性能损失。


## 2026-10-29 09:08：成功与失败任务的阶段性性能分析

[独立debug分析](../../outputs/experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/summary.json)冻结了224个已终止候选（41成功、183失败），核对11728个完整响应及逐周期计数，零新增模型调用。活动worker文件按固定字节前缀读取并保存SHA256，运行中任务和预热不进入统计。完整结果见[分组比较](../../outputs/experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/results/comparison.json)及[游戏/输入/输出分层](../../outputs/experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/results/strata.json)。

主口径排除8个修复前完成任务和1个混合实现任务，只统计视觉修复后相同后端的39成功/176失败任务（196/11076个响应）。所有旧结果另列，不删除。平均决策轮数5.03/62.93，平均每轮输出56.86/72.36 token，平均输入1144.35/9260.99 token。草稿路径接受率84.676%/83.487%，每次验证接受长度4.242/3.995（不含根/补偿token）；平均提交长度5.242/4.995。

累计输出token除以累计decode时间为39.579/18.428 token/s；除以累计prefill＋decode时间为22.431/4.320 token/s。prefill占比43.326%/76.556%。这是同一HiViS方法在不同结果分组上的描述性吞吐，不是AR/SD加速比，也不是四卡组并行墙钟吞吐。失败任务输入历史、图像数、游戏构成和输出长度均不同，不能从分组直接作因果解释。

以任务为单位bootstrap2000次（seed20261029），失败减成功的接受率差95%区间为[-2.59,+0.44]个百分点，覆盖零；同一BabyAI-goto中失败接受率85.815%反而略高于成功84.794%，但模型吞吐仍为4.797/22.184 token/s。排除3个输出截断任务后，失败接受率83.410%、模型吞吐4.190 token/s，主要现象仍存在。首轮单独统计会被少量8192长输出影响，因此游戏/输入/输出分层另存，不能将原始首轮组均值作为公平的加速对照。

目前可见差异主要体现为更长历史与更高prefill占比，尚无证据据此给出失败/成功任务的相对AR加速比。对应AR、HiViS＋ViSkip在相同冻结输入上的正式配对回放仍未完成。本分析是中途debug记录，不改写为正式结论，不据此调整测试集或方法参数。


## 2026-10-29：改用固定100题，启动正式历史对照

用户明确接受成功和失败任务并存，授权直接使用原筛选100题。额外候选筛选于09:13:13按用户决定停止，真实退出码1；224个完整候选、41成功及4个中断候选全部保留，[取消记录](../../outputs/experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/cancellation.json)区分主动停止与基础设施故障。

[正式输入冻结检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261029-091714-balrog-history-inputs-gemma100-523d14/summary.json)于09:18:49退出0：100个Gemma候选身份和证据SHA核对通过，4734个实际Qwen前缀与原始响应、环境事件、前序assistant历史逐项一致；完整输入最大28107 token，均满足8192输出＋7草稿预留的65535总预算。源终态为28成功、58环境步数上限、14模型轮次上限。无新模型调用。[数据manifest](../../outputs/data/balrog/20261029-091714-balrog-history-inputs-gemma100-523d14/manifest.json)固定任务、图片SHA和两条件输入；源答案与事件仅作为核对字段，永不发送给模型。

运行器先通过5项CPU输入/统计边界检查，再用独立seed4242五游戏的首轮和末轮执行60个GPU smoke响应（10轮×2条件×3方法）；正式100题另建run。正式每方法/卡组只加载一次，前后历史条件交替处理；不复用筛选阶段耗时，也不因去历史输出不同或格式/长度失败删题。记录每次工作进程及退出状态，GPU OOM或进程意外退出最多重启3次全局、同一失败请求最多1次；再次失败或出现方法输出不一致时停止诊断。

完整历史是固定输入回放；源Qwen闭环的28%成功率与方法对源输出的逐token复现分别报告，不将去历史离线回答当作新的Agent闭环成功率。若某方法完整复现某源轨迹所有输出，则记录该轨迹的动作/终态复现证据；不把回放的模型时间称为新的环境端到端耗时。所有方法在相同请求上重新计时，常规静态、完整历史和去历史各自计算同目标AR/SD的累计耗时比，并分别保留源成功/失败子组。


09:24:50，[同运行器GPU smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261029-092028-balrog-hivis-history-5-7259ee/summary.json)真实退出0：60测量响应、40方法间逐token/停止/输入对照全部通过，四lane及12次模型worker正常退出；所测完整历史输出也与原开发源响应一致。仅开发数据，不纳入正式统计。

09:25:11，[正式100题回放](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/README.md)启动，tmux为`stage2-20261029-092511-balrog-hivis-history-100-8be71a`。[运行计划](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/run.json)固定数据、源码SHA、物理卡组与方法顺序；[实时状态](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/live.json)和[结果汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/summary.json)分别记录在途与最终结果。每个方法测量9468个请求，其中完整历史4734、去历史4734；三方法共28404。所有首轮在两条件中仍分别真实计时，不通过复制测量结果减少调用；新正式计时不复用旧筛选或smoke耗时。


## 2026-10-30：固定100题正式历史对照完成

[正式汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/summary.json)于01:21:21 +08:00退出0，历时15小时56分钟。100题、4734源轮次、三方法×两条件共28404响应全部完成；18936项方法间输入/逐token/停止条件对照一致。12个模型worker、4个卡组均退出0，没有重试；所有响应EOS、最大151输出token，没有触发8192输出上限。源闭环轨迹仍为28成功、58环境步数上限、14模型轮次上限；“回放完成”不等于100个环境任务全部成功。

[完成核验](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/completion-verification.json)重新核对28404条逐请求测量、9468组三方法同输入同卡配对、18936项已有比较、计时聚合及退出记录，保存来源SHA，零新增模型调用。三个方法的完整历史输出均精确复现100条源轨迹。

| 模型总耗时加速比（AR累计prefill＋decode / SD累计prefill＋decode） | HiViS | HiViS＋ViSkip |
| --- | ---: | ---: |
| ScienceQA静态100 | 1.5387× | 1.5301× |
| BALROG完整历史100 | 1.1762× | 1.1759× |
| BALROG去历史100 | 1.5736× | 1.5719× |

完整历史的decode加速仍有1.861×/1.860×，但HiViS两种配置的prefill占模型时间约79.8%；去历史约18.6%。因此当前结果支持本配置下Agent完整历史的模型总耗时加速收益下降，不能把它表述为decode本身完全失效。完整历史草稿路径接受率85.30%、每次验证接受长度4.300（不含根/补偿token）；去历史78.14%、2.977。两个SD配置的聚合周期/token计数相同，其策略实际触发情况需结合原始周期进一步解释，不把两者当成独立草稿模型的证据。

这是固定Gemma成功集上的Qwen冻结输入回放，四组并行；静态使用三组。去历史改变可见信息及输出分布，尚不能仅据三条件差异作单一原因的因果断言；这里报告一次测量的汇总比值；完成当时尚无任务级置信区间，后于11-02的全量统计中补充。原始测量与按任务/源成功失败分组的指标均位于[results](../../outputs/experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/results/README.md)。

## 2026-11-02：预实验二全量数据统计

[独立formal统计归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/README.md)重读并核对两次正式运行，零新增推理。保留ScienceQA全部100题和BALROG全部100题、4734轮，两种历史条件均保留28源成功、58环境步数上限、14模型轮次上限。共28704条测量响应，剔除开发预热，没有按答案正确性、源任务结局或长度过滤。所有响应EOS；ScienceQA三方法均89/100正确、99/100格式有效；BALROG三方法在相同条件下逐token一致，完整历史精确复现全部100条源轨迹。去历史不提供新的闭环成功率。

| 条件 | 方法 | 模型时间(s) | prefill(s) | decode(s) | 模型加速比 | 解码加速比 | 解码吞吐(token/s) | 接受长度(token) | 路径接受率 | prefill占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ScienceQA 静态 | AR | 444.547 | 47.669 | 396.878 | 1.0000× | 1.0000× | 18.829 | — | — | 10.72% |
| ScienceQA 静态 | HiViS | 288.917 | 47.748 | 241.169 | 1.5387× | 1.6456× | 30.987 | 2.807 | 73.63% | 16.53% |
| ScienceQA 静态 | HiViS＋ViSkip | 290.540 | 47.727 | 242.813 | 1.5301× | 1.6345× | 30.777 | 2.814 | 73.80% | 16.43% |
| BALROG 完整历史 | AR | 65615.039 | 44621.786 | 20993.253 | 1.0000× | 1.0000× | 12.016 | — | — | 68.01% |
| BALROG 完整历史 | HiViS | 55786.878 | 44507.392 | 11279.486 | 1.1762× | 1.8612× | 22.364 | 4.300 | 85.30% | 79.78% |
| BALROG 完整历史 | HiViS＋ViSkip | 55798.832 | 44512.482 | 11286.351 | 1.1759× | 1.8601× | 22.350 | 4.300 | 85.30% | 79.77% |
| BALROG 去历史 | AR | 16253.966 | 1919.717 | 14334.248 | 1.0000× | 1.0000× | 18.913 | — | — | 11.81% |
| BALROG 去历史 | HiViS | 10329.230 | 1917.766 | 8411.464 | 1.5736× | 1.7041× | 32.230 | 2.977 | 78.14% | 18.57% |
| BALROG 去历史 | HiViS＋ViSkip | 10340.144 | 1918.180 | 8421.965 | 1.5719× | 1.7020× | 32.190 | 2.977 | 78.14% | 18.55% |

模型时间为各请求prefill＋decode的累计值；加速比为同条件累计AR时间/累计方法时间，吞吐为累计输出token/累计decode时间，均不是多卡并行墙钟吞吐或环境端到端时间。接受长度为累计实际提交的草稿token/验证次数，不含root或补偿token；路径接受率分母为所选草稿路径token数，不能与全部树节点利用率混用。

| 条件 | 每方法请求数 | 平均输入token | 平均输出token | 平均图片数 | 最大输入token |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScienceQA 静态 | 100 | 403.02 | 74.73 | 1.00 | 576 |
| BALROG 完整历史 | 4734 | 7521.84 | 53.29 | 31.72 | 28107 |
| BALROG 去历史 | 4734 | 417.69 | 57.27 | 1.00 | 653 |

这些正式数据使用逐请求重建target/draft缓存，**没有跨轮KV复用**。完整历史平均输入约7522 token，HiViS预填充占79.78%；去历史平均约418 token，预填充占18.57%。当前数据支持“完整历史模型总耗时加速收益下降”；纯解码加速比和草稿接受长度反而更高，因此不支持把下降归因于草稿接受能力退化。输入、图像与输出分布共同变化，不能单凭此表作单因素因果结论。

**ViSkip实际触发**：ScienceQA测得1952次视觉探测、28次gate命中及28次强制AR步骤，涉及22/100题；完整历史47596次、去历史68163次探测均0命中。其最大视觉注意力比值分别为0.2234/0.2265，低于配置阈值0.35。因而BALROG中两配置具有相同的草稿计数，不能视为两套独立投机机制都发生了性能退化。

新增10000次任务配对bootstrap（seed=20261102，95%百分位区间）：BALROG按游戏分层，以整条任务为簇，三方法和两种历史条件共享抽样；ScienceQA按题独立抽样。HiViS模型加速比分别为静态1.5387 [1.5001, 1.5786]、完整历史1.1762 [1.1697, 1.1827]、去历史1.5736 [1.5442, 1.6026]。置信区间只反映任务抽样变异；静态三卡组、BALROG四卡组及单次测量的硬件/时段差异仍然存在。完整区间、成功/失败子组、停止统计和ViSkip计数见JSON。

[全部统计JSON](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/results/statistics.json) · [九组指标CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/results/metrics.csv) · [任务级统计CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/results/task-totals.csv) · [逐请求ViSkip计数CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/results/viskip-requests.csv)。复算入口为[summarize_pilot2.py](../../scripts/multimodal_transfer/summarize_pilot2.py)，原始实验记录保持只读。

## 2026-11-02：完整历史接受长度差距诊断

[独立debug分析](../../outputs/experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/README.md)核对100任务、4734对正式请求，零新增推理；HiViS与HiViS＋ViSkip逐请求接受计数一致。以下为探索性诊断，不新增或替换正式实验。

平均接受长度为累计接受草稿token/累计验证次数。恒等拆分为“实际选中路径的平均长度 × 路径接受率”：完整历史为5.04065×85.304%=4.29990，去历史为3.81007×78.143%=2.97729，前者高44.42%。两条件共享同一树配置，路径长度差是实际生成/选路统计，不是人为使用不同草稿长度。

| 源轨迹轮次（从1开始） | 配对请求数 | 完整历史接受长度 | 去历史接受长度 |
| --- | ---: | ---: | ---: |
| 1 | 100 | 2.925 | 2.925 |
| 2-4 | 285 | 4.765 | 2.990 |
| 5-16 | 893 | 5.007 | 2.988 |
| 17-32 | 1152 | 4.676 | 2.975 |
| 33-64 | 2304 | 3.944 | 2.975 |

首轮100对输入指纹、输出token和接受计数均相同；加入历史后立即出现差异。完整历史接受长度并不随轮次单调上升，后半段反而下降，不能概括为“上下文越长接受率越高”。不同轮次区间的任务构成有所变化，表中只保证每区间两条件配对一致。

排除首轮后，完整历史3018/4634（65.13%）回复与上一轮完整历史源回复逐token相同；去历史当前回复与同一份上一轮源回复相同的比例为649/4634（14.01%）。两者对前一源回复的平均4-gram覆盖率为87.72%/43.01%，是措辞相似度，不是推理质量指标。所有回复EOS，这是跨轮重复而非单次回复无限生成。

完整历史回复与上一轮完全相同的3018对中，接受长度4.379/3.024；不完全相同的1616对中仍为4.289/2.895。因此不能把整个接受长度差距归因于逐字重复，或声称已测出复制历史的独立因果贡献。

差距也不是仅由少量长失败任务加权造成：100任务等权平均为4.279/3.049，98/100任务完整历史更高；仅28个源成功任务仍为4.091/2.993，72失败任务为4.306/2.977。成功任务仅126轮，失败任务4608轮，原 pooled 指标仍受长轨迹较大权重影响，需与任务等权结果区分。

较符合现有证据的解释是：历史中的既有回答/动作模式为草稿和目标提供了共同上下文，使后续输出更易一致预测；去历史改变了条件分布，既缩短实际选中路径，也降低路径接受率。该机制是基于观测的解释，尚未通过保留上下文长度但打乱/移除历史回答等控制实验分离。高接受长度不代表高任务成功率，当前数据也不支持“历史必然使投机接受能力退化”。

[诊断JSON](../../outputs/experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/results/diagnosis.json) · [逐轮配对CSV](../../outputs/experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/results/paired-turns.csv) · [任务等权输入CSV](../../outputs/experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/results/tasks.csv)。


## 2026-11-02：跨轮缓存正式回放启动

按用户最新要求，完整历史每轮作为测量单元，三方法均复用正常会话KV；新正式运行共100题/4734轮/14202响应，仅完整历史，保留全部源成功/失败任务。51项CPU检查、42组暖/冷对照、30条开发回放与12条关闭缓存检查通过。机制、验收原始记录及正式实时入口统一见[跨轮缓存专题](cross-turn-cache.md)。本次不是重新执行闭环游戏环境，也不把缓存优化的收益预设为SD接受率下降。

2026-11-03 01:01上述正式回放已完成：14202/14202响应，9468项配对均一致，所有输出与源轨迹一致。全量模型时间加速为HiViS 1.919×、HiViS＋ViSkip 1.916×；本次完整结果和统计口径见[跨轮缓存专题](cross-turn-cache.md#2026-11-03正式回放完成)。
