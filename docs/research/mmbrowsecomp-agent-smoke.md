# MM-BrowseComp真实Agent入口

本说明维护单条多模态开发轨迹的准备、执行与留证方式。子集规则以[任务规划](multimodal-agent-benchmark-plan.md)为准，工程范围见[统一实施计划](unified-sd-implementation-plan.md)。开发ID77已按用户批准的v0.2冻结，正式清单为空；近重复154排除正式，详见[可行性复核](mmbrowsecomp-subset-feasibility.md)。当前驱动51项CPU检查及相关独立复核通过。Gemma执行1条、Qwen执行2条真实轨迹，均未取得新图像反馈；SWE/MMBC已执行6条，追加授权名额已用满。GPU3上的Qwen完成8轮无OOM，但仍无新图像反馈。


## 冻结清单与输入边界

准备入口要求显式指定冻结清单、开发任务ID、已通过解码smoke的AR配置、GPU UUID、空闲显存阈值及精确代理DNS主机。准备只创建本地运行记录；实际执行重新核对输入。现有`cf82a2390aa7-candidates-v0.1/manifest.json`是未划分的自动候选，不能用于启动原题。

冻结清单使用项目内独立JSON文件，至少包含下列字段；不由Agent入口自动生成，也不因入口测试通过而产生真实复核结论。

| 字段 | 要求 |
| --- | --- |
| `schema_version`、`status`、`rule_version` | 分别为1、`frozen`、`v0.2`；规则变更后需同步修改协议和读取契约 |
| `protocol_path`、`protocol_sha256` | 指向当前任务规划，记录其实际SHA256 |
| `dataset_path`、`dataset_sha256`、`dataset_revision` | 固定官方JSONL、实际文件哈希及`cf82a2390aa7a7ed3d96f72969d22548eff3e101`提交 |
| `dev_task_ids`、`formal_task_ids` | 唯一字符串ID，开发/正式集合不交叠；开发阶段允许正式集合为空 |
| `reviews` | 按任务ID唯一，恰好覆盖全部开发ID的人工复核记录；被选任务须属于开发集 |

每个开发任务的复核记录要求：`split=dev`、`eligible=true`、`external_image_required=true`、严格布尔值`text_only_insufficient=true`、严格整数`independent_external_images_min>=1`、`video_required=false`、`image_item_count>=2`、有效`checklist_count`与一致的`image_ratio>=0.6`、`mapping_status=verified`（选中任务逐项人工映射已核对；不表示上游编码已官方确认）、`source_availability=available`及带时区的`source_checked_at`。`review_evidence`和`source_evidence`分别引用项目内真实证据文件的路径与SHA256。

这些字段是操作者的筛选声明；哈希核验只能证明证据文件与冻结版本一致，不能自动证明图像依赖或来源判断正确。近重复任务须按原任务规划分组，不能把同组任务拆到开发和正式集合。没有足够证据时保留候选状态。

控制端只重建被选任务的原问题和原附图。答案、checklist、参考来源、复核理由及冻结元数据不进入模型消息；运行产生的任务明文与日志仅保存在本地私有文件。原数据与原图不改写。准备后的数据、清单、协议、证据、图像、配置或相关源码变化会使该次运行失效，应重新准备独立运行。

## 模型、工具与预算

入口：[准备与执行脚本](../../scripts/stage1/run_mmbrowsecomp_agent_smoke.py)、[冻结契约与工具组合](../../sdbench/mmbc_agent.py)。在项目根目录先通过`envs/gemma/bin/python -B scripts/stage1/run_mmbrowsecomp_agent_smoke.py --help`查看参数；控制端使用含Pillow的Gemma环境，模型worker按所选配置使用对应环境。

开发清单已保存为[manifest.json](../../outputs/data/mmbrowsecomp/cf82a2390aa7-review-v0.2/manifest.json)。准备命令形式如下；大写占位项须替换为实际值，PDF工具通过检查后再启动。

```bash
envs/gemma/bin/python -B scripts/stage1/run_mmbrowsecomp_agent_smoke.py --prepare \
  --manifest FROZEN_DEV_MANIFEST --task-id DEV_TASK_ID \
  --config PASSED_AR_CONFIG --gpu-uuid GPU_UUID \
  --minimum-free-mib REQUIRED_FREE_MIB \
  --proxy-dns-host lite.duckduckgo.com --proxy-dns-host duckduckgo.com \
  --proxy-dns-host cn.bing.com --proxy-dns-host www.bing.com \
  --proxy-dns-host VERIFIED_SOURCE_HOST
```

准备命令输出具名tmux启动命令与日志/状态路径；检查`run.json`后使用输出的命令启动。`--run RUN_DIR`只执行对应已准备运行，不改写现有结果。主机例外与显存阈值须依据来源检查和当前资源确定。

首轮在线轨迹仅使用AR：Gemma、Qwen-ViSpec后端的AR或Qwen-HiViS后端的AR。配置来自通过的解码矩阵及其成功worker，保留既有精度与处理设置，显式使用相应环境。共同上下文上限为8192；保留完整历史，超限明确失败。SD对照使用这些真实请求另建固定观测回放。

Qwen的这两个AR后端也会加载对应上游模型包装及缓存实现。因此准备时保存所选ViSpec/HiViS包的Python源码集合与哈希，新增、删除或修改源码都会使准备失效；公共指标代码同样纳入核验。Gemma AR使用Transformers原生目标模型。

搜索、访问与取图复用[网页与图片工具](web-observation-tools.md)。模型只接收通用动作说明、原题及实际工具观察；没有第二个视觉推理模型。动作包括`search_web`、`search_images`、`visit_page`、`view_image`、`view_pdf_page`和`finish`。搜索候选只含链接和摘要，取回并验证的实际图片或PDF整页渲染才作为图像block进入下一轮。

| 资源 | 单条smoke上限 |
| --- | --- |
| 模型决策与输出 | 8轮，每轮512个新token |
| 时间 | 全程600秒；任务300秒；GPU等待60秒；每次工具30秒 |
| 网络 | 8次实际调用，每次3MiB、累计24MiB、最多3次重定向 |
| 图像 | 初始最多2张，最多2次取图/PDF查看尝试，历史合计最多4张；单图最多210万像素 |
| 额外调用 | 0重试，0付费调用 |

精确代理DNS主机由操作者根据来源检查显式记录，不随模型返回URL自动放宽。图片超限保留下载证据并返回失败，不裁剪原图。预处理使用各模型已固定的processor配置；原图像素上限与模型实际视觉token数分别记录。

两类模型开发轨迹原上限为5条，本次追加授权后上限为6条，已使用3条SWE轨迹及1条MMBC Gemma轨迹；最后1条Qwen轨迹已因第四轮预填充OOM结束，占用了第5个名额。准备阶段不占名额；执行前通过锁与独占启动记录保守占用名额，失败或中断保留，不自动重跑。CPU人工数据检查不调用实际模型，不计开发轨迹。

## 验收与证据

先完成模型加载与不含原题的零token预热，再开始任务计时。worker保存未修改的token、输出和逐周期trace；动作展示沿用SWE入口的规则，仅移除一个末尾已解析EOS，完整可见文本留在历史中。任务时间、工具时间和模型时间分别汇总，smoke不报告正式速度或任务准确率。

工程通过要求：预热与worker退出正常，真实模型调用均成功，至少一张新取回图片实际进入后续成功模型请求，动作无解析错误，未出现工具或驱动故障，结束原因是提交答案或达到轮次上限。没有发生有效图片观察时记录未通过，不用人工增加动作或伪造图片补齐轨迹。

图片按实际载荷哈希去重并排除原附图的精确重复；该计数不等于语义独立题外证据数，裁剪与近重复仍需复核。最后一轮才取到图片、后续模型未处理时，不能计为成功视觉反馈。

每次运行独立归档至`outputs/experiments/smoke/mmbrowsecomp-agent/<RUN_TAG>/`，日志归`outputs/logs/eval/smoke/`。保存`run.json`、准备快照、实际请求/事件、worker原始输出、工具原始载荷与来源元数据、真实worker退出状态及`summary.json`。异常阶段、原始消息和traceback保存在私有诊断文件，控制台只输出简要状态。汇总先完整写入独占私有文件，再原子发布；发布失败时保留本次部分/错误成功产物，规范汇总记录失败，避免与退出码矛盾。通过后再对完整请求运行两组SD回放并逐token比较。

## 当前验证状态

2026-10-21验证记录：

- [46项CPU回归](../../tests/test_mmbc_agent_driver.py)通过，使用实际`run_agent`与`SearchTools`，仅模型和网络传输采用人工实现。覆盖冻结条件、字段隔离、配置与源码漂移、四种工具接线、图片进入后续成功请求、原图/重复图排除、超限图片、开发预算、错误退出与中断、私有诊断和汇总发布失败恢复。
- 独立规格、质量复核通过。修复了指标源码未绑定、Qwen上游源码集合未绑定、收尾异常缺少诊断及汇总部分写入可能留下错误成功状态的问题。
- 只读核对三个真实已归档AR配置通过：Gemma文本FP16/视觉BF16、Qwen-ViSpec FP32和Qwen-HiViS FP32，均选择对应解释器。实际未冻结候选清单被拒绝。
- 控制端在本地加载Gemma和Qwen tokenizer，对通用文本`Ready.`编解码一致，CUDA未初始化；未加载目标模型。

复验命令：`envs/gemma/bin/python -B -m unittest discover -s tests -p test_mmbc_agent_driver.py -v`。CPU临时文件归`outputs/tmp/smoke/`并由测试清理。真实MMBC开发启动记录为3；合计6条开发轨迹名额已占用。共享GPU0上的Qwen因显存不足失败，追加GPU3运行已完成8轮无OOM，但仍无新图像。公开搜索工具链通过与本轮入口回归均不能替代冻结开发任务上的真实模型交互及SD一致性检查。

## 首条真实轨迹与搜索诊断

[Gemma运行](../../outputs/experiments/smoke/mmbrowsecomp-agent/20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388/summary.json)完成8次模型与工具调用，0动作解析错误；搜索2次错误、未获得新图像，因此入口验收失败。模型worker正常退出，不能据此宣称多模态检索链通过。实际完整请求已用于两组方法的独立解码回放，回放不弥补缺失的新视觉反馈。

独立检查表明Bing原始HTML已经不匹配完整查询，解析器与原始结果一致。固定公共查询的[有限诊断](../../outputs/experiments/debug/web-network/20261021-092139-search-public-endpoints/summary.json)发现DuckDuckGo轻量入口可用；网页搜索已改用DuckDuckGo Lite，105项关联回归及独立规格、质量复核通过；公共来源链路已核对，见[工具记录](web-observation-tools.md#mmbc网页搜索切换记录)。最后一条Qwen轨迹已结束，因第四轮预填充显存不足而失败。旧Qwen准备记录尚不消耗预算，搜索配置改变后需重新准备。

[八请求回放](../../outputs/experiments/smoke/decode-consistency/20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay/summary.json)已结束：Qwen FP32的40项对照全部一致，Gemma文本/草稿FP16的24项有两项分歧，均发生在同一请求。完整矩阵未通过。Gemma同前缀诊断显示FP16候选同分受批量数值差异影响；文本/草稿FP32、视觉BF16的32token诊断一致，完整FP32回放[24/24项已通过](../../outputs/experiments/smoke/decode-consistency/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json)。上述请求均来自没有新增图像的Gemma轨迹，不能替代新的视觉反馈覆盖。

工具说明已由可执行的示例JSON改成六类动作参数说明，要求URL来自原问题或已观察到的工具结果，明确初始附图已可见、无需重新下载。此修订源于Qwen固定回放首轮复制占位URL的实际行为，不加入参考来源、答案或固定动作顺序。新的人工集成回归检查实际归档首个请求，保留题目/附图并隔离评分字段；完整驱动50项CPU测试通过。

## 已批准的GPU3追加在线检查

原定5条在线开发轨迹名额已全部占用；第五条Qwen轨迹完成3轮搜索，0解析错误/工具错误，第4轮FP32预填充显存不足退出。3次查询相同，尚未产生新图像。启动时GPU0空闲39185MiB，沿用短请求矩阵的38000MiB门槛不足以覆盖增长后的完整历史。失败产物完整保留，见[汇总](../../outputs/experiments/smoke/mmbrowsecomp-agent/20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff/summary.json)。

2026-10-21用户指定“使用gpu3”，并明确纠正应重跑中断的Qwen。此次授权将在线总预算从5条增加到6条，仅新增1条Qwen-ViSpec后端AR轨迹。沿用中断运行的Qwen FP32模型、冻结开发ID77、完整历史、通用动作说明及搜索工具配置；只将设备改为GPU3（UUID `GPU-fdfd67a7-e3ac-c30d-60dc-92a5a5878ea7`），启动门槛65000MiB。相同四条输入已在该资源条件下回放20/20一致。

追加运行仍最多8轮、8次工具、2次图像查看、任务300秒/全程600秒、0自动重试/0付费；新建独立运行保留旧失败记录。目的为检查资源修正后的真实Qwen交互，以及新外部图像是否进入后续模型请求，不评价答案或正式速度。成功后对实际完整请求作两组固定SD回放。该授权只用于这一条Qwen重跑，原提议的Gemma补验未启动。


Qwen相同四条请求随后在GPU3、空闲65000MiB门槛下[六路径回放通过20/20项](../../outputs/experiments/smoke/decode-consistency/20261021-094928-qwen-fp32-decode-matrix-replay/summary.json)，包括原OOM输入。独立CPU处理器复验重现四条输入的token与模板哈希，工具反馈原文完整，输入长度分别829/1455/2081/2707；三次相同查询属于模型动作选择，未发现历史丢失。该结果只验证固定请求可解码，不证明在线检索策略或新图像反馈通过。追加Qwen运行已结束，实际结果见下文GPU3追加运行结果。


## Qwen显存检查

用户要求先检查推理框架与模型。[GPU3持久进程诊断](../../outputs/experiments/debug/qwen-memory/20261021-104301-qwen-persistent-memory/README.md)已完成：原配置的4条请求及2次重复均成功，只有1次后端加载；活跃张量峰值37.304GiB、分配器预留峰值39.826GiB，重复请求结束后均为34.573GiB。旧OOM输入在完整空闲80GB卡上可运行，未发现该范围内的跨轮显存泄漏。

框架额外开销包括AR仍加载3.316GiB草稿参数，以及预填充全段logits和全部层隐藏状态。具体分项、原始数据与限制以诊断记录为准。此次只增加独立测量脚本，没有修改生产解码实现，也未消耗第六条在线名额。


## GPU3追加运行结果

[第六条在线轨迹](../../outputs/experiments/smoke/mmbrowsecomp-agent/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b/README.md)已结束。启动空闲81136MiB，原FP32配置不变，8轮模型调用全部成功，输入长度829→5234token；8次搜索、0工具错误、0解析错误，worker退出0，无OOM。原共享卡显存失败未复现。

8轮均产生同一个搜索动作，完整历史前缀核验通过，EOS正常结束而非512token上限截断。没有取回新图像，图像反馈验收失败，driver/launcher退出1；不将解码成功写成多模态任务成功。独立复核和原始请求/响应均在运行目录。总计3条SWE+3条MMBC已用满6条授权在线预算，未执行第七条；新增图像反馈、其固定请求SD对照及正式评估仍未完成。

## 重复搜索与结果页可访问性复核

[两条冻结历史的离线提示诊断](../../outputs/experiments/debug/agent-action-policy/20261021-105651-qwen-search-loop-policy/README.md)显示：一个通用提示增量可让第一次搜索后的请求改为访问实际结果URL，但重复七次后的请求仍执行同一查询。两例均正常EOS结束，历史未丢失；不修改生产提示，也不能据此认定循环已解决。

用户询问结果页能否访问后，手工执行模型离线选出的同一链接。原工具配置在本地DNS阶段失败，0字节、无HTTP状态；为这次独立诊断显式加入精确公开主机 `www.jpmorganchase.com` 的代理解析后，工具返回HTTP200、1269673字节PDF及16000字符观察。独立[证据复核](../../outputs/experiments/debug/web-network/20261021-112601-result-access-evidence-review/summary.json)核对原始载荷哈希、189页PDF及前20页有界文字重建。HTML专用诊断判据曾误判PDF为空，原失败summary/launcher状态均保留。

这证明该候选的访问障碍在DNS路径，不能证明所有结果可访问。现有在线原配置保持不变，后续应先完善通用结果来源的网络处理再安排新轨迹；六条模型在线预算仍为6/6。原八轮没有visit_page动作，因此该访问失败不是原轨迹中已经发生的反馈原因。
