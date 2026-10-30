# 本机 8×A40 双卡复现

用户于2026-10-22授权全部GPU，并选择保留原始FP32精度、双卡一组并行。本机8×A40，每卡46068 MiB，503 GiB主存。当前状态（2026-10-24 19:32 +08:00）：用户明确取消今后的固定运行时限，新正式续跑已启动，保留280条终止轨迹并处理剩余20条，四组已启动并进入预热/正式生成；新控制器、卡组和监督器均无截止时间，其他实验参数和OOM重试限制保留。旧24小时预算退出记录、官方采样诊断及其解释仍保留，最新入口见本文末尾。

## 固定协议与硬件适配

输入来自 [repro/balrog](../../repro/balrog/README.md)：五类各20题、100种子、三方法300轨迹、64轮、8192输出token、65536上下文、temperature=0、rep=1、thinking开启。目标文本/草稿FP32、视觉BF16、TF32关闭，失败/截断仍纳入指标。

[gemma_placement.py](../../sdbench/backends/gemma_placement.py)初始把48层前24层放主卡、后24层放副卡；容量修复改为16/32层，嵌入、视觉、输出头及草稿在主卡。KV留在所属层设备，跨卡不改变dtype，草稿所需隐藏状态返回主卡。

按PCIe拓扑配对：`0,5;1,2;3,4;6,7`。四对不重叠，原15个20题单方法任务块由空闲卡组独占领取；块内worker常驻。实际归属写入results/claims。并发改变原串行时间顺序，不能将本机绝对耗时与原A800直接作硬件无关的速度比较。

## 环境与网络

- [主机准备](../../scripts/reproduction/prepare_reproduction_host.py)：tmux、uv0.13.5、Python3.10；工具位于envs/repro-tools，解释器位于envs/python。
- [环境安装](../../scripts/reproduction/bootstrap_reproduction.py)：沿用原版本锁。REPRO_DIRECT_PYPI=1将普通依赖改从PyPI获取，REPRO_PYPI_INDEX可选择国内镜像；CUDA版torch/torchvision可通过REPRO_TORCH_WHEELHOUSE从已校验的本地wheel安装。所有版本保持原锁定值。
- [并发模型下载](../../scripts/reproduction/download_reproduction_models.py)：大文件aria2分16路，支持--mirror modelscope与--resume-from中断下载；切源前核对仓库声明的大小/SHA256，下载后重新计算完整SHA256才入库，原manifest不变。
- [中断源码恢复](../../scripts/reproduction/repair_reproduction_sources.py)：完整归档中断的Minigrid检出与路径映射，然后从固定commit重建稀疏检出；省略docs/figures，运行代码与commit不变。四个固定源码已恢复并核验。

所有安装归档为smoke。直连Hugging Face主站被重置，本地代理为127.0.0.1:7891。1MiB抽样：PyPI直连约385KB/s、代理25KB/s，模型代理约19–70KB/s。这不是公网总带宽测量。按进程设置no_proxy，不修改全局代理；失败记录及部分下载保留。

## 验收与启动

CPU代码检查：`python3 -B scripts/reproduction/check_reproduction_cpu_units.py`，首轮130项通过，见 [摘要](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406/summary.json)。这不替代游戏/GPU验收。

资源、代码冻结后执行 `envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog.py check`，验证100初态和100动作，记录CPU_SUMMARY。

```bash
envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog_parallel.py check \
  --pairs '0,5;1,2;3,4;6,7' --hours 1 --launch
```

每对卡三方法，各使用文本、单图、双图历史、合成长文本4请求，每次最多32输出token。总48响应、44组精确比较，1小时上限、零自动重试；检查完整模型哈希、真实投机trace、跨卡组一致性，失败停止诊断。通过的summary作为GPU_SUMMARY。

```bash
envs/balrog-games/bin/python -B scripts/reproduction/reproduce_balrog_parallel.py formal \
  --pairs '0,5;1,2;3,4;6,7' \
  --cpu-summary "$CPU_SUMMARY" --gpu-summary "$GPU_SUMMARY" --launch
```

正式上限300轨迹，默认不设固定墙钟时限，完成立即退出。仅用户明确要求时通过`--hours`设置时限；smoke仍有有限超时。独立正式运行不自行重试，启用恢复监督器后CUDA OOM最多自动重试3次。基础设施错误、非有限数值或同块连续三次模型错误停止整组并保存证据。验收必须匹配当前源码、环境和GPU。下方历史记录中的24小时截止仅描述旧运行，不是现行默认值。

入口返回RUN_TAG、tmux、日志和状态路径。live.json汇总，live-group-N.json记录各组，results/groups保存各组退出码，summary.json沿用原累计计数口径。只有成功退出且300条终止记录、完整汇总齐备才算正式完成。状态记录见 [产物索引](../../outputs/README.md)。

## 2026-10-22 网络诊断与下载切源

用户反馈相同代理在本地另一网络可超过5 MB/s。本机同一PyPI文件实测直连456 KB/s、HTTP代理70 KB/s、SOCKS代理71 KB/s；网卡无丢包计数，本机无出口队列限速记录，到代理连接有较多接收乱序。证据支持特定出口路径慢，不能证明服务器总带宽上限，也不能直接归因于代理节点自身。

原始诊断：[四路线对照](../../outputs/experiments/debug/network-throughput/20261022-230136-server-proxy-route/summary.json)、[HF镜像并发](../../outputs/experiments/debug/network-throughput/20261022-230410-model-mirror-parallel/summary.json)。这些测量发生在后台下载期间，属于诊断，不是正式模型性能结果。

[南京大学PyTorch镜像](https://mirrors.nju.edu.cn/pytorch/whl/)的torch轮子抽样3.6 MB/s；900,881,648字节完整轮子和torchvision已由[缓存脚本](../../scripts/reproduction/cache_reproduction_torch.py)下载并对照官方PyTorch索引SHA256通过，[归档](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-230720-reproduction-cuda-wheel-cache-b32d88d7/summary.json)。CUDA普通依赖改用同站PyPI镜像；系统补齐tmux、aria2、iproute2、libgl1、libglib2.0-0t64。

ModelScope三个同名仓库均返回与manifest完全一致的model.safetensors大小/SHA256。Gemma固定文件16 MiB直连抽样耗时3.477514秒，4,824,485字节/秒。镜像commit分别为Gemma `a69a4a15fe6a1b5a51373df662c1472be9b67683`、EAGLE `b38013d8ac208b54bb2d5f7a811902fe71ea0c28`、DFlash `25c67d27db2a1d95ac1affeebdcc32557678f135`。仓库commit不同，但权重按内容哈希严格核对。`.gitattributes`并不一致，继续使用已下载的原HF文件。

旧代理下载已停止并保存退出状态，约2.5 GiB分段保留。新下载将分段及aria2控制文件移入新运行tmp，并在旧路径保留软链接和resume.json映射，避免重下。下载状态和镜像目录快照以新运行记录为准；未完成完整文件哈希前不视作模型就绪。

双卡适配另设 `python3 -B scripts/reproduction/check_paired_placement.py`：GPU0/5，两项检查、600秒、零重试，包含小型真实Gemma解码器的prefill、草稿长度验证、KV回滚与续接。完整模型检查仍必需。

## 自动衔接与失败停止

[流水线入口](../../scripts/reproduction/run_paired_reproduction.py)在具名tmux会话 `repro-paired-pipeline` 运行，等待本次环境就绪和ModelScope下载的成功摘要。准备截止为2026-10-23 01:16:30 +08:00，与本次下载上限一致；之后按CPU回归、双卡随机模型、100初态、48响应/44比较、300正式轨迹顺序推进。任何门槛失败即保存诊断状态并停止，无自动重试。正式子任务使用自身24小时预算和独立tmux、日志、状态、summary。

安装就绪：[Gemma环境摘要](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-233056-reproduction-environments-28bb8b49/summary.json)。第二轮CPU回归在模型下载造成共享NFS负载时，133项中7项触发测试专用的0.15秒/2秒时限；新增3项下载校验全部通过，失败证据保留于[摘要](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-231853-reproduction-paired-cpu-unit-checks-8b849e6e/summary.json)。流水线在下载结束后重新运行完整检查，不放宽正式协议或测试断言。

GPU0/5的两项小模型检查已通过：[摘要](../../outputs/experiments/smoke/balrog-reproduction/20261022-233057-paired-layer-check-d9d233/summary.json)。小型真实Gemma解码器的prefill、KV回滚、续接输出与单卡参考逐元素相同。下载并发时共享NFS读取等待明显，短暂停止本次下载写入30秒让库读取完成后恢复；这是准备阶段诊断，不改变正式测量配置。

原部署流水线（已退出）：[运行记录](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-233456-paired-reproduction-pipeline-571289/run.json)、[实时状态](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-233456-paired-reproduction-pipeline-571289/live.json)。

## 2026-10-23 验收通过与正式启动

三个模型于00:11:23下载并通过完整SHA256校验，见[下载摘要](../../outputs/experiments/smoke/reproduction-bootstrap/20261022-231630-reproduction-parallel-model-download-507031dc/summary.json)。随后CPU回归、[双卡小模型检查](../../outputs/experiments/smoke/balrog-reproduction/20261023-001143-paired-layer-check-098344/summary.json)、[100初态检查](../../outputs/experiments/smoke/balrog-reproduction/20261023-001219-balrog-reproduction-check-6425d8/summary.json)均通过。

完整模型检查于00:40:25退出0，四组×三方法×四请求共48响应、44组精确比较全部通过，模型完整哈希复核通过，无比较错误，见[验收摘要](../../outputs/experiments/smoke/balrog-reproduction/20261023-001230-balrog-paired-check-553eb9/summary.json)。配置不变时，后续正式入口可以引用已有CPU/GPU摘要；完整部署流水线仍会重新运行检查。

正式RUN_TAG为`20261023-004054-balrog-paired-formal-abb23c`，tmux会话为`paired-20261023-004054-balrog-paired-formal-abb23c`，00:40:55启动。首批实际领取：GPU0/5运行第一块EAGLE-3，GPU1/2运行第二块EAGLE-3，GPU3/4运行第一块DFlash，GPU6/7运行第一块AR。后续空闲组动态领取剩余块。

入口：[运行记录](../../outputs/experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/run.json)、[实时状态](../../outputs/experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/live.json)、[结果汇总](../../outputs/experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/summary.json)、[启动日志](../../outputs/logs/eval/formal/20261023-004054-balrog-paired-formal-abb23c.20261023-004054-01bb1948.launcher.log)。退出状态路径记录在run.json中。上限300轨迹、24小时；该运行随后失败，见下节，不能将smoke通过或已开始轨迹视为正式实验完成。

## 2026-10-23 05:39 显存失败与容量诊断

上述正式运行于05:39:07退出1，已完成92/300条（AR12、EAGLE-3 40、DFlash40），838次响应、1,099,620生成token；其中72条因8192输出上限终止，20条由环境终止。这是部分正式产物，不是完整验收结果。其余4条分别记录为3条interrupted、1条infrastructure_error；父控制器停止全部所属worker，未自动重试。

故障为DFlash `babyai-pickup-10-s1790402053` 的第57轮：累计57张历史图片、17134输入token，在FP32目标的SDPA预填充时申请1.10 GiB失败，主卡仅余约298 MiB。原24/24层放置还将草稿、嵌入、视觉和输出头放在主卡，造成容量不均。此前的文本长输入检查没有覆盖57图历史；短输出一致性通过不等于所有长历史容量通过。

09:43:49启动独立debug `20261023-094348-paired-capacity-split16-5038f8`，tmux为`capacity-20261023-094348-paired-capacity-split16-5038f8`。目标改为前16层在GPU0、后32层在GPU5；精度和注意力后端不变。回放失败请求，并另建64图诊断输入，三方法共6响应、每请求32输出token、30分钟、零自动重试。诊断不修改正式8192预算、样本或已有结果；是否修复以完整诊断摘要为准。

入口：[诊断运行](../../outputs/experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/run.json)、[进度](../../outputs/experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/live.json)、[摘要](../../outputs/experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/summary.json)。


## 状态恢复与自动重启

容量诊断于09:53:20退出0：三方法各完成57图和64图请求，6响应、4组精确输出比较全部通过。此诊断仅证明对应输入的容量与短输出一致性；正式每轮仍为8192 token。

用户于2026-10-23明确要求同类问题自动重启继续。本轮采用最多3次自动CUDA OOM恢复：失败时先结束所属worker、保存退出状态与部分结果，CPU按原seed回放已保存动作并逐步验证观察，然后新建正式续跑目录。已完成轨迹以只读引用复用，未完成轨迹仅重做待生成轮次，失败输出、token和耗时继续计入统计。恢复支持多次中断；原始归档不改写。若同一输入在全新worker中仍持续OOM，或出现非OOM故障，停止并保留诊断，避免无限重试。

300条唯一轨迹、FP32目标/草稿、BF16视觉、8192输出上限和原2026-10-24 00:40:54 +08:00截止时间保持不变。16/32层的计时与原24/24层分段汇总；不能直接将混合放置的总吞吐当作方法间的公平加速比。首次恢复前运行新的100初态检查、四组48响应/44比较，并额外与原放置的4条AR输出逐一核对；后续自动恢复在代码、环境和配置未变时复用这些验收，仅重新检查中断环境状态。

入口为 [自动恢复监督器](../../scripts/reproduction/run_balrog_auto_recovery.py)：

```bash
envs/balrog-games/bin/python -B scripts/reproduction/run_balrog_auto_recovery.py prepare \
  --source-run <已失败formal目录> \
  --cpu-summary <本次100初态检查>/summary.json \
  --gpu-summary <本次16-32层四组检查>/summary.json \
  --capacity-summary outputs/experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/summary.json \
  --auto-restarts 3
```

监督器自身为smoke控制记录，各正式续跑独立保留formal身份；监督器live.json记录当前正式目录、完成数、自动重启次数与历史尝试。停止监督器会请求终止其当前正式控制器，由控制器清理所属worker。

恢复检查已通过：[149项CPU回归](../../outputs/experiments/smoke/reproduction-bootstrap/20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45/summary.json)、[100初态](../../outputs/experiments/smoke/balrog-reproduction/20261023-100141-balrog-reproduction-check-c3b4a8/summary.json)、[4条中断状态恢复](../../outputs/experiments/smoke/balrog-reproduction/20261023-100141-balrog-recovery-state-check-656ac4/summary.json)。另有[监督器模拟验收](../../outputs/experiments/smoke/reproduction-bootstrap/20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b/summary.json)，覆盖OOM后续跑成功及重启后相同输入仍失败时停止，两种情况均通过。

10:02启动[16/32层四组GPU复核](../../outputs/experiments/smoke/balrog-reproduction/20261023-100222-balrog-paired-check-ef7bda/run.json)，10:04已确认四个worker开始加载。后台[自动衔接记录](../../outputs/experiments/smoke/balrog-reproduction/20261023-100415-paired-recovery-handoff-7e44ea/run.json)每15秒查询复核的真实退出状态，通过后自动启动恢复监督器；无需再次人工确认。当前状态见[衔接live.json](../../outputs/experiments/smoke/balrog-reproduction/20261023-100415-paired-recovery-handoff-7e44ea/live.json)，监督器启动后其路径记入同目录supervisor-launch.json。会话为`handoff-20261023-100415-paired-recovery-handoff-7e44ea`；日志、状态及后续会话入口均由run.json关联。


## 2026-10-23 10:11 自动恢复正式运行

16/32层四组复核于10:11:19退出0：48响应、44组跨方法/卡组比较及4条原24/24层AR对照均通过。自动衔接于10:11:47确认正式控制器启动，衔接检查退出0。

新的正式RUN_TAG为`20261023-101144-balrog-paired-formal-485828`，会话`paired-20261023-101144-balrog-paired-formal-485828`，10:11:45启动；原92条已结束轨迹引用保留，4条中断轨迹按原状态续接，未执行项按既有调度继续。入口：[运行记录](../../outputs/experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/run.json)、[实时状态](../../outputs/experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/live.json)、[结果汇总](../../outputs/experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/summary.json)。

自动恢复会话为`recover-20261023-101134-paired-auto-recovery-17cf17`，入口：[监督器记录](../../outputs/experiments/smoke/balrog-reproduction/20261023-101134-paired-auto-recovery-17cf17/run.json)、[监督器状态](../../outputs/experiments/smoke/balrog-reproduction/20261023-101134-paired-auto-recovery-17cf17/live.json)。截至10:22未触发新增自动重启。此前57图OOM轨迹已越过第57轮并进入第62轮。


## 2026-10-23 输出上限只读诊断

用户要求区分8192截断究竟是长思考还是重复。10:26:37快照中93条已结束轨迹含73条截断，CPU诊断已完成：73条均未闭合思考且无final动作；至少52条有明确重复（37条短串周期、15条重复段落/编号模板），其余21条多为反复核对与变化规划，不能仅凭自动指标全部定性。50条发生于首轮单图输入。10个任务、20组AR–SD同输入的8192输出token全部一致，支持共同目标/协议行为，尚未独立确认更细根因。

[完整分析及例子](../../outputs/experiments/debug/balrog-reproduction/20261023-102637-balrog-output-repetition-audit-d20263/README.md)、[统计摘要](../../outputs/experiments/debug/balrog-reproduction/20261023-102637-balrog-output-repetition-audit-d20263/summary.json)、[逐条复核](../../outputs/experiments/debug/balrog-reproduction/20261023-102637-balrog-output-repetition-audit-d20263/results/content-review.json)。正式运行继续；本次无GPU调用及生成参数变更。

## 2026-10-23 原生解码开发对照与资源交接

用户要求空出一组显卡做实验。原运行器任意单组失败会停止整轮，故10:43:33通过原监督器执行受控中断，原正式运行10:43:35退出130，保留98条终止轨迹及4条中断轨迹；[4条状态回放检查](../../outputs/experiments/smoke/balrog-reproduction/20261023-104350-balrog-recovery-state-check-d56221/summary.json)均通过。新[正式续跑](../../outputs/experiments/formal/balrog-reproduction/20261023-104358-balrog-paired-formal-cf0e6b/run.json)引用全部98条已完成结果，1/2、3/4、6/7三组继续；0/5第0组等待诊断真实退出状态，随后自动领取剩余任务块。

调度适配器已通过[4项CPU检查](../../outputs/experiments/smoke/reproduction-bootstrap/20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d/summary.json)，单独冻结自身及预约文件的SHA256。原生产解码源码、环境、模型和协议不变，复用原48响应/44比较验收。新[监督器](../../outputs/experiments/smoke/balrog-reproduction/20261023-104346-reserved-pair-auto-recovery-80f805/run.json)仍沿用原300条唯一轨迹、2026-10-24 00:40:54截止、最多3次CUDA OOM恢复；此次用户主动交接不计入OOM重试。会话`paired-20261023-104358-balrog-paired-formal-cf0e6b`及`recover-20261023-104346-reserved-pair-auto-recovery-80f805`。

[独立debug对照](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/run.json)使用Baba goto与BabyAI open的两个开发初态；按预定升序seed选择，排除与正式集重复的seed及初始图像/文字签名，不根据模型输出挑样本。原始开发输入在该目录`inputs/`。首次准备因BabyAI seed43初态重合而停止，未调用GPU，保留[准备失败记录](../../outputs/experiments/debug/balrog-reproduction/20261023-104228-native-generation-development-3c36af/summary.json)。

比较当前显式AR循环/回滚缓存与Transformers原生`generate`/标准DynamicCache；两路径共享同一FP32目标、BF16视觉、原生processor/chat template、16/32层放置和efficient SDPA，temperature0、rep1、thinking开启。原生路径仅为每次forward增加跨卡传输作用域，不走项目自定义解码循环或回滚缓存。此对照能定位解码/缓存差异，不能独立排除共享输入模板、视觉处理或模型本身的影响。

先执行独立[smoke](../../outputs/experiments/smoke/balrog-reproduction/20261023-104309-native-generation-adapter-check-1c339f/run.json)：两输入×两路径，每次最多32 token，600秒；要求输入条件及输出token精确一致。通过后自动执行debug四响应，每次最多8192 token，长阶段最多90分钟，含准备/短检查总100分钟，无自动重试。交错两路径顺序、每个请求清空独立KV，保存完整token、文本、停止原因、重复指标及逐token比较；未观察到重复也作为有效负结果，不自动扩大样本或调参。诊断控制器回收GPU子进程后才写释放状态，成功/失败均允许正式第0组归队。

诊断会话`native-20261023-104306-native-generation-development-936db6`；[进度](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/live.json)、[汇总](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/summary.json)、[日志](../../outputs/logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.launcher.log)、[退出状态](../../outputs/logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.status)。短检查阶段进度位于对应smoke目录。正式运行的三组并发阶段及诊断占用属于负载变化，后续性能报告必须按运行段区分，不将混合段总吞吐直接当作公平的方法加速比。

10:45:01短检查完成并退出0：4响应、2组精确token比较均通过。10:45启动长阶段，10:45:55已实际开始首条原生生成。10:46确认另外三组均在生成正式轨迹，第0组仍等待诊断退出状态。

## 2026-10-23 官方采样参数开发对照

原生贪心首条于11:10:11产生8192 token并因长度终止，思考未闭合、无final动作；反复重算角色/门坐标和为何未获胜，存在语义循环，未发现严格短周期token后缀。[原始文本](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/results/0-native.txt)、[阶段性复核](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/results/interim-native-review-20261023-1110.json)。用户随后要求采用官方参数，11:18停止剩余贪心对照，完整长响应只完成1/4；AR全长逐token一致性尚未确认。[切换记录](../../outputs/experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/superseded.json)。

固定模型版本的[官方generation_config.json](https://huggingface.co/google/gemma-4-12B-it/blob/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7/generation_config.json)与[模型卡最佳实践](https://huggingface.co/google/gemma-4-12B-it#best-practices)指定do_sample=true、temperature=1.0、top_p=0.95、top_k=64。本轮只替换采样策略，使用同样Baba goto seed42与BabyAI open seed44，生成前分别重置随机种子1234；保留FP32文本、BF16视觉、thinking、原图文顺序、标准DynamicCache、16/32层放置、efficient SDPA和8192上限，重复惩罚显式为1.0。官方示例还包含dtype=auto和图像置于文字之前；这些条件在本轮采样隔离对照中未改动，因此不能称为完整官方部署复现。

新入口[check_gemma_official_sampling.py](../../scripts/reproduction/check_gemma_official_sampling.py)保存生效GenerationConfig和每64 token文本快照，并比较输出终止、思考闭合、合法动作与重复指标。采样输出采用独立诊断格式，不改生产greedy-only契约，不纳入formal结果；两输入、单随机种子的结果不用于总体成功率估计。

前两次有限检查在生成前失败，均保留归档：[第一次](../../outputs/experiments/debug/balrog-reproduction/20261023-111845-gemma-official-sampling-cb4af8/summary.json)误将worker实际环境与controller环境比较；[第二次](../../outputs/experiments/debug/balrog-reproduction/20261023-112128-gemma-official-sampling-01453b/summary.json)未兼容Transformers5用None表示未指定的重复惩罚。已分别修正为按进程角色核对环境、显式设置等价的无惩罚1.0。[9项CPU检查](../../outputs/experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c/summary.json)与[实际库配置检查](../../outputs/experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-official-sampling-config-check-de22a5f8/summary.json)通过。失败不会触发无限自动重试，每次修复均新建运行并保留执行脚本快照。

本次[官方采样debug](../../outputs/experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/run.json)已于11:46:59成功退出0，原会话`official-20261023-112516-gemma-official-sampling-0c8abc`结束。[对应smoke](../../outputs/experiments/smoke/balrog-reproduction/20261023-112516-gemma-official-sampling-check-fb9ddb/summary.json)于11:26:50退出0，两个32-token真实采样响应通过，流式token与返回值一致，共享输入/精度/放置元数据与贪心参考一致。[长响应汇总](../../outputs/experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/summary.json)记录Baba为5109 token、EOS、动作up，BabyAI为3002 token、EOS、动作turn right，两者思考闭合且前32 token复现smoke。两条仍有反复核对；生成可解析动作不代表动作正确或完成游戏。本次只运行单轮生成，未执行环境动作。Baba有同输入全长贪心参考，BabyAI的全长贪心对照未完成；两输入单采样种子不能证明根因或总体改善。原始输出在该目录results/，实际命令和日志由worker-process.json关联。运行未超过长阶段60分钟、总65分钟、零自动重试预算。

诊断失败后的资源自动归还曾使第0组重新加入正式任务；重新预约通过受控中断、逐状态回放、新目录续跑完成，已完成结果均只读复用。中间正式运行[11:22](../../outputs/experiments/formal/balrog-reproduction/20261023-112244-balrog-paired-formal-95e91c/run.json)及旧10:44续跑记录保持可追溯；当前正式为[20261023-112628-balrog-paired-formal-84bad9](../../outputs/experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/run.json)，启动时继承104条终止轨迹，13:44累计完成131/300条。[最新状态回放](../../outputs/experiments/smoke/balrog-reproduction/20261023-112618-balrog-recovery-state-check-88d81e/summary.json)通过，[监督器](../../outputs/experiments/smoke/balrog-reproduction/20261023-112615-reserved-pair-auto-recovery-d6872e/run.json)继续原300条、原截止时间与最多3次OOM恢复策略，目前自动重启计数0。第0组于11:47:10依据真实退出状态归队，见[资源释放记录](../../outputs/experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/reservation-released.json)；此次实验条件变化与交接耗时须在性能分析中单独标注，正式运行未改用采样。

## 2026-10-24 原时限到达后的状态核对

[正式汇总](../../outputs/experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/summary.json)与真实status均记录退出75，停止时间为2026-10-24 00:40:55 +08:00；错误是BudgetExpired（cumulative run wall budget exhausted），原deadline为00:40:54.552197。[监督器汇总](../../outputs/experiments/smoke/balrog-reproduction/20261023-112615-reserved-pair-auto-recovery-d6872e/summary.json)于00:41:00退出1，拒绝将非CUDA OOM作为OOM恢复，自动重启次数0。19:19核对时无相关tmux/worker进程，8张GPU显存占用0。

逐轨迹episode-summary.json核对得到AR 86/100、EAGLE-3 100/100、DFlash 94/100，合计280/300，与汇总一致。280条包含206条output_token_limit、69条environment_terminated、5条turn_limit，不代表280条成功。另有2条interrupted：AR的babyai-pickup-18-s205947329（7个环境步骤）和DFlash的baba-make-win-19-s472378773（0个环境步骤），18条尚未开始。全部已有产物保留。

19:19核对时剩余20条，原时间预算已到期，尚未启动续跑。用户随后明确要求“以后不要设置这个时限”，现行处理见下节；旧运行及其截止、退出状态保留。

## 2026-10-24 取消默认固定时限并续跑

用户明确取消今后的固定实验时限，已记入[AGENTS.md](../../AGENTS.md)。新正式运行的`budget.deadline`和配置`absolute_deadline`默认为null；样本总数300、每轨迹64轮、每轮8192输出token、精度和三方法参数不变。单卡入口、双卡入口、初次部署流水线与恢复监督器均支持该设置；仍可显式指定正数时长。控制器和卡组在无时限时关闭墙钟闹钟，保留中断信号处理、模型错误检查和有限OOM恢复策略。

旧运行不会被改写。取消其继承时限必须显式使用`--no-time-limit`，新记录保留原deadline和用户授权说明；未指定该选项的旧有限预算仍受原截止约束。续跑复用终止轨迹，并验证两个中断环境的动作回放和待处理观测。剩余任务按原方法/任务顺序切为每块最多5条，由空闲双卡组领取，避免只有两个大块时其余卡组空闲；调度变化写入run.json。

本次修改通过[44项CPU回归](../../outputs/experiments/smoke/reproduction-bootstrap/20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e/summary.json)和[100个游戏初态/动作检查](../../outputs/experiments/smoke/balrog-reproduction/20261024-192221-balrog-reproduction-check-6d9d98/summary.json)。[四组有限GPU检查](../../outputs/experiments/smoke/balrog-reproduction/20261024-192226-balrog-paired-check-31b280/summary.json)于19:30:22成功退出0：48响应、44组跨方法/卡组精确比较及4条历史参考比较全部通过，模型完整SHA256核验通过。57/64图容量检查在相关后端未变时复用既有记录。

在CPU_SUMMARY、GPU_SUMMARY、CAPACITY_SUMMARY指向通过的当前检查、SOURCE_RUN指向旧失败运行时，续跑监督器入口为：

```bash
envs/balrog-games/bin/python -B scripts/reproduction/run_balrog_auto_recovery.py prepare \
  --source-run "$SOURCE_RUN" --no-time-limit \
  --cpu-summary "$CPU_SUMMARY" --gpu-summary "$GPU_SUMMARY" \
  --capacity-summary "$CAPACITY_SUMMARY"
```

该命令另建监督器归档并启动tmux，先完成中断状态回放检查，再另建正式续跑；日志、结果、实际生效预算均由新run.json关联。

19:30启动[新监督器](../../outputs/experiments/smoke/balrog-reproduction/20261024-193030-paired-auto-recovery-9cefbd/run.json)，会话`recover-20261024-193030-paired-auto-recovery-9cefbd`。其[中断状态检查](../../outputs/experiments/smoke/balrog-reproduction/20261024-193033-balrog-recovery-state-check-8533b8/summary.json)成功：AR回放7次环境动作、恢复到第8个模型决策索引，DFlash恢复首轮待处理观测；输入签名匹配。随后启动[正式续跑](../../outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/README.md)，会话`paired-20261024-193040-balrog-paired-formal-f66a21`，原280条以只读路径复用。5个小块共20条（AR14、DFlash6），4组领取后剩余1块等待；EAGLE-3已100/100，不重复运行。

启动验证确认run.json的wall_hours和deadline、config.json的absolute_deadline均为null，源输入/结果哈希与新配置冻结检查通过，实际控制器、四个卡组及worker进程存在。监督器保留最多3次CUDA OOM自动恢复，当前使用0；加载完成后的轨迹进度由live.json和summary.json持续更新。原始deadline只作为历史信息保留在continuation.original_deadline，不再作为新运行的停止条件。

19:32启动后复核：8张GPU均已加载模型，原始worker结果已产生新响应，至少一组进入正式轨迹生成（AR中断轨迹恢复到第9轮），汇总为running；完整300条尚未完成。

## 2026-10-25完成复核

[BALROG最终续跑](../../outputs/experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/summary.json)已于2026-10-24 22:40:14 +08:00退出0，共300/300条轨迹。三方法均100条，各25成功、73条8192输出上限、2条64轮上限。已核对每条episode-summary与最终状态；历史恢复段的放置差异仍限制直接合并比较速度。完成与ALFWorld阶段结果的[独立复核归档](../../outputs/experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/summary.json)保留来源快照。

### 成功轨迹速度分组（2026-10-25 17:04）

[独立debug分析](../../outputs/experiments/debug/alfworld-text/20261025-170403-success-vs-all-performance-b08015/summary.json)仅读取正式产物并通过响应条数、token和模型时间核验，三方法成功的25个任务集合相同。直接合并全部100题的模型计时比为EAGLE-3 2.2804、DFlash2.7362，成功25题为1.9359/2.3246；下降约15%，但此合并口径混有24/24与16/32层放置及恢复成本，只作描述统计。

严格限定可见输出、逐响应输入/输出token数相同，且每个响应的分层配置可确认并在三方法间相同后，保留51个任务，均为16/32层；其中14个成功。全部51题的模型加速比为2.3586/2.8388，成功14题为1.8981/2.2657，分别下降19.52%/20.19%。其余任务未改写、未删除；排除名单和97题可见轨迹匹配的中间口径均在分析汇总中。主口径以累计模型秒数比计算，包含prefill和decode，排除加载和预热；并发负载与事后成功筛选仍限制因果解释。
