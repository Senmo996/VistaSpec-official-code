# MiniWoB++ 多轮截图 Agent 试跑

用户于2026-11-03要求更换一个Agent基准核对BALROG后段草稿接受率下降现象，明确选择**先少量试跑**，并要求重点检查网页可达性。因此本轮只执行8条开发轨迹，不自动扩展为100条正式实验。

## 固定范围与解释边界

- 官方源码：Farama-Foundation/miniwob-plusplus，提交`33c3b4ddef8c6eb67c57a29663d844b1eda7e614`。独立CPU环境`envs/miniwob`，浏览器Chrome for Testing`156.0.8078.80`与同版本ChromeDriver；GPU仍用既有`envs/qwen-msd`。
- 四类任务：`click-checkboxes-large`、`form-sequence-2`、`email-inbox-forward`、`navigate-tree`，各取种子4242、4243，共8条；浏览器接线检查使用独立种子9901、9902。均在运行前固定，不根据成功、轨迹长短或接受率筛选。
- Qwen2.5-VL-7B＋AR/HiViS，沿用FP32、greedy、65535总上下文、8192单次输出和64模型轮上限。完整历史、所有历史截图与跨轮目标/草稿KV缓存保留；不人为延长成功任务。
- 只向模型提供公开目标、原始160×210截图及操作格式。当前v4额外要求在Explanation中说明Observation（可见状态）、Progress（历史动作效果与目标进展）、Decision（下一步选择依据）；不设最低输出长度。没有DOM文本、正确动作、评分状态或隐藏网页变量输入。输出为非空`Explanation:`及`<|FINAL|>单条命令<|END|>`（`click X Y`、`type TEXT`、`key KEY`或`scroll DIRECTION X Y`），坐标点击、输入、按键、滚动均严格解析。
- 4组双卡并行，每组两条任务。各组交替AR/HiViS作为闭环驱动，另一方法在同卡组回放完全相同的冻结请求。逐token、停止原因、请求/模型条件一致性必须通过；每worker前两条短回复额外核对冷/热缓存一致。
- 原生页面约10秒墙钟截止不适合等待LLM生成。本试跑仅取消页面截止及倒计时显示，保持官方任务生成、动作转移、`endEpisode`和raw reward。成功定义为自然结束且`raw_reward == 1`，部分奖励不误计为成功。此协议调整单独记录，不能当作原始计时排行榜结果。
- 没有总墙钟时限；最多3次全局worker恢复、每失败请求最多1次。恢复前一回复的缓存后续跑，失败尝试保留。普通任务失败、格式失败和token/轮次/上下文上限均留在数据中。

## 网页可达性验收

网页从固定源码通过绑定`127.0.0.1`的临时本地HTTP服务加载，不依赖外部评测网站。Chrome仅在当前进程绕过代理访问本地页面，不改变服务器代理配置。准备阶段下载官方依赖与任务网页，运行阶段保留网络请求日志。

[页面检查脚本](../../scripts/multimodal_transfer/check_miniwob_pages.py)在GPU启动前验证：8页面HTTP200、真实浏览器截图非空、脚本/样式/图片无加载错误、无外部HTTP依赖、无JavaScript严重错误；实际点击/输入/快捷键/滚动产生预期反馈；另在超过原生10秒截止后仍能完成独立点击任务并获得官方raw reward1。favicon缺失单独识别，不视为任务依赖失败。闭环运行每条轨迹结束还会复查网络日志。

首轮准备遇到uv不接受预建README目录，已保留中断记录和下载片段；修正为保留已有目录并用8连接续传浏览器，不改动其他环境。

## 运行与产物

1. [prepare_miniwob.py](../../scripts/multimodal_transfer/prepare_miniwob.py)：独立环境和固定浏览器，`prepare`创建smoke并启动；可用`--resume-run`复用已停止的获取运行。
2. [check_miniwob_pages.py](../../scripts/multimodal_transfer/check_miniwob_pages.py)：`prepare --environment <已通过环境run>`创建真实浏览器smoke。
3. [check_miniwob_protocol.py](../../scripts/multimodal_transfer/check_miniwob_protocol.py)：`prepare --page-check <已通过页面run>`，在4类独立开发截图上验证AR/HiViS可见分析、动作解析及逐token一致性。
4. [run_miniwob_pilot.py](../../scripts/multimodal_transfer/run_miniwob_pilot.py)：`prepare --page-check <已通过页面run> --protocol-check <已通过格式run>`创建独立8轨迹smoke。启动前CPU严格动作检查和独立GPU格式检查；结束自动保存配对性能和周期图。

实际run、日志、状态与结果均由[产物索引](../../outputs/README.md)进入，每次运行独立归档。页面截图、完整请求和原始逐周期输出保留；本专题后续只引用实际产物，不把smoke转为formal。

## 趋势口径

沿用当前图：删除每次回复的最后一个投机周期，按任务拼接剩余周期，整条任务的累计投机周期归一化为10个进度区间；接受率为实际提交草稿token总数除以选中路径的提议token总数，不包含root。另保留未删末周期的审计统计、逐任务计数、每区间任务覆盖数和平均接受长度。

8条任务只用于发现接线问题及观察初步趋势。自然短任务可能不足以覆盖长上下文行为；接受率变化不预设方向，不将页面不可达、无效操作循环或样本组成变化直接解释为多模态SD机制缺陷。若任何任务的分箱过稀，保留数据并不绘制不可靠的bootstrap区间。后续扩大实验需用户另行授权。

官方说明：[基础使用](https://miniwob.farama.org/content/basic_usage/)、[任务列表](https://miniwob.farama.org/environments/list/)、[JavaScript API](https://miniwob.farama.org/content/javascript_api/)。

环境已于15:12完成：[依赖与浏览器验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151137-miniwob-browser-environment-303ea6/summary.json)退出0。首轮缺少系统浏览器库，已通过apt安装实际缺失的图形/字体依赖，模型环境不变。正在进行独立[网页可达性检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151239-miniwob-web-reachability-9314d2/README.md)。

浏览器首次启动失败定位为UNIX套接字路径超过107字节，并非页面不可达或沙箱权限失败。使用`outputs/cache/`下单字符软链接映射到本次`outputs/tmp/smoke/RUN_TAG/`，只缩短Chrome看到的路径，实际文件仍在运行归档中；失败页面检查与独立启动诊断保留。


## 2026-11-03启动记录

15:15:36，[网页验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151442-miniwob-web-reachability-706deb/summary.json)退出0：8/8页面与实操通过，页面资源无失败、无外部请求、无JavaScript严重错误；超过10秒后仍成功触发官方终止并得到raw reward1。

15:16启动[8轨迹缓存配对smoke](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/README.md)，入口为[实时状态](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/live.json)、[run.json](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/run.json)和[summary](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/summary.json)。会话`stage2-20261103-151653-miniwob-cached-agent-pilot8-6a0cc2`；GPU0–7分4对。该轮随后因格式故障停止，记录保留。

15:19主动停止第一轮GPU试跑：4条首任务中0个合法动作，模型反复省略显式说明/结束标记或生成不受支持的JSON。已保留失败运行，不能把其静态页面重复回复当作有效Agent趋势。修订仅加强每轮图片后的格式说明与通用语法示例（不提供正确动作）；增加连续3次格式失败即停止并排查，避免无效循环。先以独立页面种子9901执行[4请求协议v2检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-152118-miniwob-visible-action-protocol-v2-14f52a/README.md)，通过后再新建8任务smoke。

15:25，[纯文本动作协议v3](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-152405-miniwob-visible-action-protocol-v3-30a092/summary.json)通过4/4独立截图格式检查。上一版JSON检查2/4通过，其错误记录保留；没有容错执行错误JSON。15:26:49新建并启动[8任务试跑](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-152649-miniwob-cached-agent-pilot8-58b949/README.md)，[实时状态](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-152649-miniwob-cached-agent-pilot8-58b949/live.json)、[最终汇总](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-152649-miniwob-cached-agent-pilot8-58b949/summary.json)。`controller-source.py`和`agent-source.py`保存实际代码快照。格式验收不代表动作选择正确，轨迹分析还须检查实际网页状态变化。

重启后的早期实测已确认合法动作实际执行，复选框、邮件和树导航出现不同页面截图；每worker首两轮的冷/热缓存逐token检查均通过。当前部分任务仍反复点击同一区域，任务求解质量与接受率趋势需结合完整轨迹核对，不能只凭格式检查宣称Agent正常完成。


## 2026-11-03显式分析修订

用户要求效仿BALROG输出显式分析。原v3有Explanation但提示要求仅说明下一步，并给出单句和固定坐标示例；已停止其未完成运行，保留全部部分结果。v4复用BALROG的共享输出协议，去掉简短限制与固定坐标示例，要求Observation／Progress／Decision三部分，最后仍严格解析单个动作。它是可见决策说明，不是模型原生thinking模式；不指定最少token，不因输出短或任务失败筛选样本。

采用独立种子9901的4类截图执行[配对GPU验收](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-153715-miniwob-visible-rationale-paired-check-6c96b3/README.md)，AR/HiViS各4回复，检查EOS、3个非空分析部分、合法动作、完全相同输出；验证阶段最多512token，8任务重跑仍为8192。新旧提示改变实验条件，分别归档，不混合报告趋势。网页加载与环境代码未变，复用已通过的8/8网页验收。

15:40，[独立复核](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-154008-miniwob-visible-rationale-recheck-dd6244/summary.json)退出0：8条AR/HiViS回复均EOS且含三部分可见分析及合法动作，4项逐token配对全一致；开发4题的单次输出平均214.75token、范围176–257，未触及512上限。原GPU检查已生成全部回复，但检查器错误拒绝了Observation前的额外分析前言，且组装比较结果时重复传入request_id；仅修复检查器，在新smoke中核验冻结的原始请求/图像/回复/逐周期数据，零新增推理，旧失败运行保留。

15:40:59启动[显式分析8题重跑](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/README.md)，[run](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/run.json)、[进度](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/live.json)、[汇总](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/summary.json)。相同8题/种子、AR＋HiViS、4组双卡；8192输出、65535总上下文、64轮及跨轮缓存均保持。解释内容事实准确性与动作选择正确性不由格式验收保证，单独依据闭环状态/得分判断。



## 2026-11-03重复点击诊断

用户要求区分模型、截图、坐标解析和执行问题。15:51主动停止v4试跑，保留100次完整回复及未完成轨迹；没有继续消耗8题配对预算。控制器SIGINT退出1，另以原运行的diagnostic-stop.json记录主动停止原因；不把这次运行报告为完成。

[完整链路诊断](../../outputs/experiments/debug/multimodal-agent-transfer/20261103-155632-miniwob-click-chain-audit-16bf05/summary.json)退出0：100/100回复的原始输出、最终命令、逐轮图片SHA与完整assistant历史一致，没有漏图、错序或缓存路径指向旧图片。4类页面各重放3次，共12次浏览器可信click事件，clientX/clientY与最终命令完全一致。DPR=1；同一帧原生截图经上游裁剪后就是viewport左上160×210区域，无坐标缩放或偏移。

| 任务 | 模型反复发出的坐标 | 浏览器实际命中 | 正对照 |
| --- | --- | --- | --- |
| click-checkboxes-large | (100,100)，解释声称选5K | DNO标签，选择了错误项 | (86,64)确实切换5K |
| form-sequence-2 | (20,20) | 黄色目标说明区 | (15,71)勾选单选框，(23,100)输入25，再提交，官方reward=1 |
| email-inbox-forward | (100,150) | 首次打开Brenn的邮件而非Eba；随后反复点击正文 | (100,177)正确进入Forward表单 |
| navigate-tree | (70,105)，解释声称点Briana | Olin文件夹 | (88,135)点击Briana，官方reward=1 |

DOM仅用于诊断命中位置和构造正对照，不作为模型输入、不计为模型成功。前两次诊断分别因要求独立浏览器首帧逐像素一致、要求先后两次捕获逐像素一致而失败；其记录保留。调查显示CSS图标异步加载会改变独立首帧，修订检查为记录差异、对同一帧检验截图几何，并保持所有动作执行断言，未掩盖原始输入问题。

[原生模型及分辨率诊断](../../outputs/experiments/debug/multimodal-agent-transfer/20261103-155346-miniwob-native-resolution-check-a383e6/summary.json)退出0：四类首轮和第六轮，共8个冻结完整历史请求，以未修改的Transformers Qwen目标forward、每请求重新建立KV生成，8/8与原AR或HiViS输出逐token完全一致。该路径使用既有greedy循环，并非transformers.generate()。因此在这些复测点，跨轮缓存与HiViS不是产生错误点击的原因；不能由有限检查排除所有实现缺陷。

单独4次首轮检查只把processor min_pixels从3136改成134400，原图及提示保持相同，视觉token从48升到180；输出坐标改变，但未稳定纠正定位。例如表单仍点(20,50)，低于实际按钮y=65–78；复选框仍错误声称需要的选项已全部勾选。分辨率影响预测，但不能直接当作解决方案，也未将该变体用于正式评测。

结论：当前Qwen模型／截图提示组合存在控件定位与状态判断错误；错误动作后的显式说明持续重复，未根据页面纠错。说明更长不代表决策更可靠。这些停滞轨迹不能用来支持正常Agent长程性能退化的结论。

另发现首帧装饰图标可能尚未解码、绘制完成：邮件页有662个差异像素，树页有621个，文字和主要控件布局相同；不能解释无图标变化的表单/复选框错误，也不能解释后续重复。已在sdbench/miniwob_agent.py加入HTML/CSS图片解码、字体和两帧绘制等待，再采集截图；用于页面故障检测的30秒上限不是实验总时限。独立[8页面实操检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261103-155814-miniwob-web-reachability-5fc13f/summary.json)已退出0：8/8页面与点击/输入/按键/滚动正常，网络及JS检查通过，超过原生10秒后仍可官方成功终止。3项严格动作CPU检查通过。此次修订改变接入源码，下一次GPU试跑须重新做协议验收，当前不自动重启8题，更不扩大正式实验。

