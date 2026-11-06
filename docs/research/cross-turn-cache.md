# 跨轮 KV 缓存：机制、验收与运行

## 2026-11-06：精简图例与留白

**最新展示版**参照预实验一的精简要求：删除底部说明、图例中的样本数量与结果状态，将四个基准及折线/柱体的指标图例合并为一行；缩短右轴单位写法并收紧标签间距，以0.025英寸边距紧裁剪导出。保留坐标名称与单位，沿用20桶、首5%基线、四组颜色、80根并列柱、原长度误差棒和左右轴范围；接受率折线仍无置信带。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/figures/cycle-progress-dual-axis.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/figures/cycle-progress-dual-axis.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/figures/cycle-progress-dual-axis.svg) · [完整数据](../../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/results/bins.csv) · [渲染审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/results/render-audit.json)。12:30:07正常退出0；无新增推理或重采样。JSON/CSV与11-04无折线置信带版逐字节一致，原统计和全部置信区间均保留。

删除图内文字不改变样本定义：BALROG与Sokoban各100条失败轨迹，ScienceQA与AI2D各100题且保留所有结果。两指标仍分别相对首0–5%桶归零，排除每条回复的末周期；论文图注应保留这些统计口径。复现入口：`envs/qwen-msd/bin/python -B scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py prepare --length-style bars --hide-rate-ci --compact`。

## 2026-11-04：去除折线置信带

**此前展示版**按用户要求，仅隐藏柱线组合图中接受率折线的95%置信区间阴影；右轴接受长度柱体及间隔误差棒、20桶、配色、首5%基线、左右轴范围和零点对齐均不变。全部区间仍保存在数据中，不重新估计或删除统计量。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/figures/cycle-progress-dual-axis.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/figures/cycle-progress-dual-axis.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/figures/cycle-progress-dual-axis.svg) · [完整数据](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/results/bins.csv)。17:39:45正常退出0，JSON和CSV与上一版逐字节一致；[渲染审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/results/render-audit.json)确认折线置信带数为0、80根柱及原误差棒位置保留、零点像素差为0。入口增加`--hide-rate-ci`：`python3 -B scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py prepare --length-style bars --hide-rate-ci`。

## 2026-11-04：接受长度改为柱状图

**带折线置信带的柱线组合版**将右轴平均接受草稿长度变化由细虚线改为每个5%桶内四根并列柱，左轴接受率变化保留折线。沿用四基准配色、20桶、首0–5%基线、95%接受率置信带与同样五个间隔位置的长度误差棒；柱体放在折线后方，以透明度区分两项指标。最新隐藏折线置信带版本见上方。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/figures/cycle-progress-dual-axis.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/figures/cycle-progress-dual-axis.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/figures/cycle-progress-dual-axis.svg) · [数据CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/results/bins.csv)。[独立正式重绘](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/README.md)于17:24:50退出0，无新增模型调用或bootstrap抽样；所有统计和区间与上一双折线版逐项一致。

20组共80根柱（首桶四根高度为0）；柱宽0.78进度百分点，四个基准在桶中心分别偏移−1.35、−0.45、＋0.45、＋1.35，均完全落在各自原5%桶内。这些偏移只用于分组排版，不表示测量时间不同。左右轴仍为±20个百分点、±3token/验证周期，零点像素差为0；核对见[渲染审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/results/render-audit.json)。入口：`python3 -B scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py prepare --length-style bars`。单轴和双折线版本均保留供比较。

## 2026-11-04：接受率与接受长度双轴图

**双折线展示版**按用户确认，在原四基准20桶相对变化图中增加右轴。左轴实线为接受率变化（百分点），右轴细虚线为平均接受草稿长度变化（token/验证周期）；两者分别减去自身首0–5%桶的值。同色同标记表示相同基准，数据集与指标各有图例，线型不再用于区分Agent/QA。接受长度定义为`sum accepted_committed / sum verification_cycles`，不含root，与接受率使用相同的236409个周期；未改变400题、末周期排除、20桶划分或QA覆盖范围。最新柱线组合版见上方。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/figures/cycle-progress-dual-axis.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/figures/cycle-progress-dual-axis.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/figures/cycle-progress-dual-axis.svg) · [逐桶CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/results/bins.csv)。[正式分析](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/README.md)于17:12:21退出0，无新增模型调用；原单轴图保持可用。

| 基准 | 首5%平均接受长度 | 末5%相对首5%变化（token/验证周期，95%CI） |
| --- | ---: | --- |
| BALROG失败100 | 4.129 | −0.669 [−0.798, −0.531] |
| Sokoban失败100 | 4.433 | −2.000 [−2.136, −1.866] |
| ScienceQA100 | 2.835 | ＋1.612 [1.252, 1.970] |
| AI2D100 | 2.210 | ＋2.152 [1.903, 2.393] |

两项指标均采用同一次整任务/图片聚类bootstrap抽样计算首桶差值，5000次、seed20261103，沿用BALROG来源/游戏分层。已核对接受率曲线及原95%区间在1e−10容差内完全复现，两个基线均恒为0；接受长度与`接受率×平均提议路径长度`的恒等关系通过。接受率保留淡色95%置信带，接受长度在固定17.5%、37.5%、57.5%、77.5%、97.5%位置显示95%误差棒，全部20桶区间在CSV中保留。

左右轴分别采用覆盖全部区间的对称范围±20个百分点、±3token/验证周期，向外取整后固定，零点像素差为0，见[渲染审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/results/render-audit.json)。两轴单位不同，视觉斜率和重合程度不能直接比较效应大小；接受率与接受长度共享接受token分子，也不能视为两次独立证据。图仍描述失败Agent轨迹与全量QA任务，不单独确定因果机制。入口：[plot_cycle_progress_dual_axis.py](../../scripts/multimodal_transfer/plot_cycle_progress_dual_axis.py)。

## 2026-11-04：细化为20个进度桶

**20桶单轴版**按用户要求，从原始投机周期将分桶由10个细化为20个，每桶5%任务进度；基线同步为首0–5%桶，各点位于2.5%、7.5%、…、97.5%。保留全部400题、12870条HiViS回复、236409个删除回复末周期后的周期。细化后的相邻两桶合并，逐任务、逐字段均精确还原原10桶计数；不是插值或平滑。已重新进行5000次同抽样基线相减的分层/聚类bootstrap。最新双轴版见上方。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/figures/cycle-progress-delta.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/figures/cycle-progress-delta.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/figures/cycle-progress-delta.svg) · [逐桶CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/results/bins.csv) · [计数及覆盖审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/results/rebin-audit.json)。[正式分析](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/README.md)于15:26:58退出0，无新增模型调用。

首/末5%桶比较：BALROG首桶87.9648%，末桶相对变化−7.9056个百分点；Sokoban89.4913%、−18.0156；ScienceQA75.3425%、＋8.8487；AI2D70.5167%、＋12.9077。基线窗口由10%改为5%，因此这些值不能与旧图末10%相对首10%的变化混用。

BALROG和Sokoban每桶均覆盖100条轨迹。ScienceQA/AI2D每题保留周期中位数均为18，小于20；分别60/59题的周期数不足20，所以单题在部分桶中没有周期贡献。ScienceQA每桶覆盖64–94题，AI2D65–100题；只汇总实际接受/提议计数，不将缺失单题接受率填成0、不插值，所有聚类bootstrap抽样的汇总分母均非零。细桶QA曲线及区间波动增大，解释时需保留覆盖量；原10桶图继续可用。入口：`python3 -B scripts/multimodal_transfer/plot_cycle_progress_delta.py prepare --bins 20`。

## 2026-11-04：相对首区间的接受率变化图

**10桶相对变化版**将四组接受率各自减去首个0–10%任务进度区间的接受率，纵轴为百分点变化：`Delta_j = 100 × (sum accepted_j / sum proposed_j − sum accepted_0 / sum proposed_0)`。这保持原来按token计数加权的基准汇总口径，不改为先求每题差值再平均。首个区间绘在5%位置、变化为0；正值表示提高，负值表示下降。使用统一且对称的−20至+20纵轴，Agent实线、QA虚线，颜色/标记沿用原图，无平滑、无样本重新筛选。最新20桶细化版见上方。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/figures/cycle-progress-delta.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/figures/cycle-progress-delta.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/figures/cycle-progress-delta.svg) · [绘图CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/results/bins.csv)。[分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/README.md)于15:21:05退出0；仍为400题、12870条HiViS源回复、236409个删除末周期后的周期，无新增推理。

| 基准 | 首0–10%绝对接受率 | 末90–100%相对首段变化（百分点，95%CI） |
| --- | ---: | --- |
| BALROG失败100 | 91.11% | −10.43 [−11.54, −9.29] |
| Sokoban失败100 | 88.06% | −16.38 [−18.22, −14.61] |
| ScienceQA100 | 74.96% | ＋5.54 [0.74, 10.52] |
| AI2D100 | 72.31% | ＋9.61 [5.75, 13.58] |

此表比较首/末10%，与此前首/末20%的数值不同，不能混用。置信区间重新计算：保留原来源/游戏分层、整任务或共享图片聚类、5000次抽样及seed20261103，在同一次重采样内计算每个区间接受率并减去该次首区间接受率，然后对差值取2.5%/97.5%分位；包含基线估计误差与区间间协方差，不能简单平移原绝对区间。基线自身差值恒为0，因此其区间为[0,0]。校验先精确复现原绝对接受率和原bootstrap区间至1e−10，再计算变化；四组全部通过。

QA中段的实际波动保留，不能表述为全程单调上升。两Agent组仍为失败轨迹，归一化与去除起始水平差异不匹配绝对上下文、图像或输出长度，不单独识别退化原因。绝对值图及所有源统计保持可追溯。入口：[plot_cycle_progress_delta.py](../../scripts/multimodal_transfer/plot_cycle_progress_delta.py)。

## 2026-11-04：四基准累计投机进度图

**四基准绝对接受率版**按用户要求，在之前的BALROG、ScienceQA、AI2D三基准单图中加入已完成的Sokoban100题HiViS正式结果。保留原坐标范围、三组颜色与数值、末周期排除口径和95%置信区间；Sokoban用紫色三角标记，图例改为两列，Agent两组均明确标注100条失败轨迹。未加入此前缓存开关配对图中的无缓存曲线。最新相对起点变化版见上方。

[PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/figures/cycle-progress.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/figures/cycle-progress.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/figures/cycle-progress.svg) · [逐箱CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/results/bins.csv)。[正式分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/README.md)于15:13:58退出0；400题、12870条HiViS回复，249279个原始周期，统一删除每条回复末周期后显示236409周期。只重绘已验收统计，无新增模型调用、无新的bootstrap抽样，原图与原始数据保留。

| 数据集 | 前20%接受率 | 后20%接受率 | 变化（百分点，95%CI） |
| --- | ---: | ---: | --- |
| BALROG失败100 | 92.09% | 81.29% | −10.80 [−11.93, −9.66] |
| Sokoban失败100 | 85.34% | 72.26% | −13.08 [−14.81, −11.40] |
| ScienceQA100 | 74.86% | 79.49% | ＋4.63 [1.43, 8.05] |
| AI2D100 | 74.21% | 79.82% | ＋5.62 [2.71, 8.54] |

分母仍为选中路径提议草稿token，分子为实际提交的草稿token，不含root；按整条任务累计周期中点归一化为十等分，曲线不平滑。已有5000次bootstrap区间原样复用：BALROG按来源/游戏分层任务抽样，Sokoban按整条任务抽样，ScienceQA/AI2D按共享图片SHA聚类。逐箱接受率和覆盖量已与每题加和计数核对；[输入审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/results/input-audit.json)确认原三组统计完全不变，新增曲线等于Sokoban完整正式汇总。

两种Agent任务均出现后段下降，而两个单轮任务没有相同下降形态。这是描述性比较：Agent组为失败轨迹，单轮组保留所有结果，归一化进度不等于绝对上下文/图像/输出长度匹配，不能直接归因为某一机制。Sokoban的4项AR/HiViS输出差异按授权保留，图中仅用HiViS响应统计。绘图入口：[plot_cycle_progress_four_benchmarks.py](../../scripts/multimodal_transfer/plot_cycle_progress_four_benchmarks.py)。

## 2026-11-03：完整历史无缓存的周期趋势

用户明确“无缓存单轮”是**保留完整历史、每次请求清空KV**，不是去历史消融。为控制任务组成，本图比较最新失败100中具有同协议冷/暖正式回放的共同72条64轮轨迹；新增28条只完成跨轮缓存的独立回放，不混入此缓存开关配对。ScienceQA100和AI2D100参照曲线及图片聚类置信区间原样复用三基准图。

[新图PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/figures/cycle-progress.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/figures/cycle-progress.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/figures/cycle-progress.svg) · [配对审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/results/paired-audit.json)。分析于14:42:09退出0，零新增推理；4608项对应回复的输入、输出、物理卡组和每回复实际接受量/验证周期数全部匹配。仍采用删除每次回复末周期后跨回复累计并归一化的十等分口径。

无缓存接受率前20%为92.4574%，后20%83.3641%，下降9.0933个百分点（95%CI[−10.4400,−7.6446]）；跨轮缓存对应92.4574%→83.3619%，下降9.0955个百分点。两条曲线几乎重合，十个区间最大差距0.00436个百分点。逐周期审计发现一条回复的第5–7号周期有接受token分配/提议路径计数变化；整条回复实际接受量及验证次数相同，路径分母累计差1，完整差异保存在JSON中，不能宣称每个周期都完全一致。

蓝色实线/圆点为缓存、紫色虚线/叉号为无缓存，没有人为错开数据。两者置信区间近乎重合，图中只绘制缓存版置信带，无缓存区间见CSV。删除KV复用没有让后段接受率下降消失；这说明下降并非只有启用跨轮缓存时才出现。它不表示两者预填充、吞吐或总耗时相同，也不能据此确定历史长度、视觉累积、内容或位置中谁是原因。

入口：[analyze_cycle_progress_cache_compare.py](../../scripts/multimodal_transfer/analyze_cycle_progress_cache_compare.py)；原100任务全体、最新100失败组与这里共同72条配对的样本定义分别保留，不互换标签。

## 2026-11-03：三基准累计投机进度图

**11-03三基准展示版**使用已全部完成的BALROG100条64轮失败轨迹（原72＋新增28）、ScienceQA100题和AI2D100题，三条HiViS曲线，每组任务数100；不再绘制原72条的额外虚线。沿用用户指定的原b图口径，对所有数据集统一删除每次回复最后一个投机验证周期，跨回复累计后归一化任务进度，以周期中点分入十等分区间。接受率仍是累计实际提交草稿token/选中路径累计提议token，排除root，不平滑曲线。最新加入Sokoban的四基准版见本页上方。

[新图PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/figures/cycle-progress.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/figures/cycle-progress.pdf) · [SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/figures/cycle-progress.svg) · [逐箱CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/results/bins.csv)。[分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/README.md)于14:27:35退出0：6600条源回复、79286个原始投机周期均核对；删除末周期后显示72686周期。BALROG6400条逐响应计数另与合并汇总完全一致。零新增推理，旧图保留。

置信区间采用5000次整组bootstrap（seed20261103）：BALROG按游戏及原72/新28来源分层、整条任务抽样；ScienceQA和AI2D按图片SHA聚类抽样，分别99和92个独立图片组，防止同图多题被当作完全独立样本。ScienceQA部分十等分箱覆盖96–100题，其他两组每箱均100题；不补零。CSV保存累计计数、覆盖量、平均接受长度及等任务均值；JSON另存全周期未过滤审计和原72/新28分层敏感性结果。

| 数据集 | 前20%接受率 | 后20%接受率 | 变化（百分点，95%CI） |
| --- | ---: | ---: | --- |
| BALROG失败100 | 92.09% | 81.29% | −10.80 [−11.93, −9.66] |
| ScienceQA100 | 74.86% | 79.49% | ＋4.63 [1.43, 8.05] |
| AI2D100 | 74.21% | 79.82% | ＋5.62 [2.71, 8.54] |

这是指定末周期排除条件下的描述性对照：BALROG后段持续下降，两个单轮组没有相同下降；不能表述为单轮曲线严格恒定。BALROG仍为任务失败条件子集，两个单轮组保留全部答题结果。百分比不匹配绝对上下文、图像数或生成长度，不能据此单独给出退化原因。实现入口为[analyze_cycle_progress_current.py](../../scripts/multimodal_transfer/analyze_cycle_progress_current.py)，复用已审计的分箱与计数逻辑。

## 2026-11-03：累计投机步数百分比与ScienceQA对照

13:48展示版按用户要求仅保留原b图，改为单幅并去除子图编号；曲线、95%置信区间和坐标范围不变，图下保留删除回复末周期的条件说明。已导出[单图PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134832-pilot2-cycle-progress-panel-b-c74198/figures/cycle-progress.png)、[PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134832-pilot2-cycle-progress-panel-b-c74198/figures/cycle-progress.pdf)、[SVG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134832-pilot2-cycle-progress-panel-b-c74198/figures/cycle-progress.svg)；原双图及全周期统计继续归档供追溯，不要求在当前展示版同时出现。入口：`analyze_cycle_progress.py prepare-replot --source-run <原分析目录>`，零新增推理与统计重算。最新三基准图见本页上方。

用户明确横轴为每条任务轨迹内累计的投机验证步数，BALROG跨回复累计，再按周期中点 `(i+0.5)/N` 分配到十等分区间。[分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/README.md)于13:44退出0；只读已验收的原BALROG100题/4734回复和ScienceQA100题/100回复，HiViS分别47596和1963周期。此次不包含仍在补跑的28题。逐响应周期计数、输出重建与分箱总量均核对；不新增模型调用。

接受率采用项目选中路径口径：实际提交的草稿token数 / `proposed_token_ids`总长度，不含root，也不是以整棵树58个节点为分母。主结果保留全部周期；敏感性分析对两个数据集统一删除**每次回复的最后一个验证周期**，再重新归一化，不按结果或接受率选取周期。置信区间为5000次整任务bootstrap，BALROG按游戏分层；CSV同时保存等任务权重均值、各箱覆盖任务数和平均接受长度。

| 条件 | 数据集 | 前20%接受率 | 后20%接受率 | 变化（百分点，95%CI） |
| --- | --- | ---: | ---: | --- |
| 全部周期 | BALROG原100 | 88.32% | 80.53% | −7.79 [−9.18, −6.28] |
| 全部周期 | ScienceQA100 | 74.92% | 67.94% | −6.97 [−10.65, −3.16] |
| 统一删除回复末周期 | BALROG原100 | 92.28% | 83.60% | −8.68 [−10.07, −7.14] |
| 统一删除回复末周期 | ScienceQA100 | 74.86% | 79.49% | ＋4.63 [1.45, 7.94] |

BALROG全周期十等分曲线先升至约89.7%，随后持续下降至80.0%；固定72条64轮失败轨迹方向一致。ScienceQA前90%为73.7%–78.5%，最后10%降至59.2%；该箱198周期中94周期出现已验证接受量大于实际提交量的结束截断，其他箱没有此类周期。统一删除每次回复末周期后，ScienceQA末段上升，因此不能把“全程保持不变”写成结果；更准确的观察是“BALROG存在持续的后段退化，ScienceQA主要表现为回复结束边界效应，没有相同的持续下降”。末周期删除是明确敏感性检查，全周期图必须同时保留。

百分比只统一任务的相对进度，并未匹配绝对上下文、投机次数、图像数量或输出内容；它支持描述性对照，不能单独证明多模态Agent本身导致退化。原BALROG全量含28成功/72失败，长轨迹在累计周期加权中占主导；固定72条曲线和等任务均值随附。图中阴影为任务抽样不确定性，ScienceQA部分短回复在个别箱没有周期，覆盖数96–100（主结果最低98），不会补零。

[图PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/figures/cycle-progress.png) · [矢量PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/figures/cycle-progress.pdf) · [逐箱CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/results/bins.csv)

## 2026-11-03：失败长轨迹扩充至100题

**14:20正式完成并合并**：[新增28题](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-111603-balrog-hivis-cached-history-28-e3b19f/summary.json)于14:20:08退出0，3584条响应完整，无异常重启；[合并汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/summary.json)于14:20:11退出0，原72＋新28共100题，每题两方法均64轮，共12800条唯一测量、6400项配对，所有输出与源轨迹一致，全部EOS且格式有效。原始数据文件已重新计数核对。HiViS平均接受长度4.124、接受率84.382%、解码吞吐21.842 token/s，相对同任务AR纯解码加速1.949×、模型耗时加速1.844×。这是100条任务失败轨迹的条件统计；源环境失败与回复生成/测量正常结束含义不同。原72/新28及游戏分层、每8轮趋势保存在合并运行的results目录。此时所有GPU已释放。

用户要求新增28条失败任务，仅测HiViS与AR。保留原缓存正式运行中的72条64轮失败轨迹，按旧筛选池的原始候选顺序，从原100题以外108条已完整结束的64轮失败记录中选前28条；同时按任务ID和游戏/seed去重，不按接受长度、速度或回复长度选择。它们来自原正式环境轨迹，无须重新筛题。新增游戏分布：goto5、pickup7、open7、Baba goto4、Baba make-win5；原72条有Gemma成功筛选条件，新增28条没有，因此汇总分别保留原72/新28及游戏分层，不能把合并100题解释为未筛选BALROG总体。

[接续运行](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/README.md)于11:06启动，唯一会话 `stage2-20261103-110646-balrog-cached-failure100-extension-f4335c`。入口 [extend_cached_failures.py](../../scripts/multimodal_transfer/extend_cached_failures.py) 自动执行CPU检查、28题原始请求/事件/图片SHA及历史前缀审计、独立开发任务的两方法GPU检查，再启动正式28题回放并合并100题；[live.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/live.json)指向当前阶段，`results/*check.json` 和 `results/formal-extension.json` 链接子运行、日志与退出状态。失败时保留产物并停止接续。

正式新增28×64×2=3584条响应；合并72条已有结果后共100×64×2=12800条响应。仅完整历史、跨轮目标/草稿KV及视觉缓存、FP32、65535总上下文、8192单次回复、四组双卡，每题两方法固定同一物理卡组，方法先后在卡组间轮换。无正式请求或总墙钟时限；OOM/worker退出仍至多全局3次、同请求1次重启，恢复须重建上一轮缓存并核对输出。新旧测量是不同运行批次，原72题不重跑，HiViS＋ViSkip不参与本次测量。

完成时接续运行的 `summary.json` 汇总100题；`results/measurements.jsonl` 保留每条记录的来源运行及筛选分层，`results/cohorts.json` 给出全量/原72/新28及游戏指标，`results/turn-bins.json` 给出每8轮的轨迹趋势。底层正式回放要求所有输出逐token匹配原轨迹、两方法一致、真实缓存复用、正常退出；游戏失败不等于测量失败。

## 2026-11-02：实验二缓存机制

用户授权修正、验证后启动实验二。当前默认 `cross_turn_cache=False`，新运行由 worker 配置显式开启；历史正式结果保留原样。实验一 Gemma 缓存不在本次修改范围内。

- **目标缓存**：按任务及 `cache_namespace` 隔离，复用 token、三维 mRoPE 位置和图像 SHA/处理参数一致的前缀。图像变化或视觉块不完整时回退到块前；倒退轮次和 `cache_control=reset` 清空当前命名空间。保留上一轮已送入目标模型的已提交输出 KV，末尾尚未送入模型的 token 在下一轮重新计算。
- **草稿缓存**：HiViS 保留独立去图前缀，记录原始位置、右移 token 和 embedding 来源。仅来源等价的行可复用，目标/草稿 embedding 不同的边界重新计算。未提交树分支不进入跨轮缓存；ViSkip 强制 AR 后的目标隐状态同步保留。
- **视觉缓存**：每轨迹、每命名空间最多128张图的特征 LRU，不跨任务共享。每请求仍执行原始图片读取/processor，开销进入 `total_seconds`。
- **空间与计时**：最多两个命名空间，目标静态 KV 按65535总上下文加树工作区分配。缓存查找、复制、后缀 prefill 和输出缓存保存均计入响应耗时；CUDA阶段内工作计入对应 prefill/decode。记录目标/草稿复用量、新计算量、已生成部分复用量、视觉命中数。首轮冷启动计入测量。
- **恢复**：OOM/worker退出沿用全局最多3次、同请求最多1次重启；恢复时先重算同任务上一轮并核对输出，再测当前轮。恢复调用保存在原始trace，排除出正常响应性能统计；其冷启动成本不解释为正常暖缓存延迟。

CPU：[51项检查](../../outputs/experiments/smoke/multimodal-agent-transfer/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32/summary.json)全部通过，无跳过，含真实小模型连续三轮、生成内容复用、不同embedding来源、强制ViSkip。GPU：[五任务回放](../../outputs/experiments/smoke/multimodal-agent-transfer/20261102-210556-balrog-hivis-cached-history-5-517c92/summary.json)退出0：30/30响应与原无缓存源输出逐token一致、20/20跨方法对照一致、42/42暖缓存/重置对照一致。合成长历史最高44927输入token、45张图，超过正式输入最大28107；三方法均验证跨轮复用。另有[显式关闭缓存的12条对照](../../outputs/experiments/smoke/multimodal-agent-transfer/20261102-211156-hivis-cache-disabled-reference-0435a7/summary.json)全部通过。正式启动已核对验收状态和源码哈希。

正式协议：原固定100题、全部4734轮完整历史、三方法14202响应，保留28个源成功和72个源失败任务；FP32、TF32关闭、总上限65535、单回复8192、四组双卡，无正式请求或总墙钟时限。去历史不作为本轮正式条件。这是冻结轨迹回放，不是重新执行游戏环境。

入口：[run_stage2_history.py](../../scripts/multimodal_transfer/run_stage2_history.py) 的 `--cross-turn-cache`；开发检查：[check_round_cache.py](../../scripts/multimodal_transfer/check_round_cache.py)；CPU：[test_round_cache.py](../../tests/test_round_cache.py)。运行状态通过[产物索引](../../outputs/README.md)导航。

2026-11-02 21:16（Asia/Shanghai）已启动[正式100题回放](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/README.md)，会话 `stage2-20261102-211634-balrog-hivis-cached-history-100-03b8b9`；[run.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/run.json)保存配置/验证来源，[live.json](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/live.json)更新完成响应数。该运行于2026-11-03 01:01（Asia/Shanghai）完成并通过验收，所有worker与卡组退出0；无异常重启。

## 2026-11-03：正式回放完成

[正式汇总](../../outputs/experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/summary.json)与逐响应原始结果已核对：100任务、4734轮、三方法共14202条唯一响应，9468项跨方法比较全部一致，14202条均与原无缓存源输出逐token一致，全部EOS。100个任务中原28成功/72失败均保留；推理正常完成不等于全部任务成功。四组及全部worker退出0，重试0次，8张GPU已释放。

| 方法 | 模型耗时加速（vs同次AR） | 纯解码加速 | 解码吞吐（token/s） | 平均接受草稿长度 |
| --- | ---: | ---: | ---: | ---: |
| AR | 1.000× | 1.000× | 12.02 | — |
| HiViS | 1.919× | 2.052× | 24.68 | 4.300 |
| HiViS＋ViSkip | 1.916× | 2.049× | 24.64 | 4.300 |

统计为全量累计token/累计时间与累计接受量/验证周期数，模型时间=prefill+decode；包含输入处理的响应总时间加速均约1.874×。每方法4634个非首轮响应全部命中目标缓存，按累计输入token加权复用约97.56%（AR）/97.57%（SD）。AR的prefill占本次模型时间6.60%，两种SD约12.66%。这些是固定完整历史回放指标，不能作为重新执行环境的任务成功率。


## 2026-11-03：缓存与无缓存并列比较

[独立分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-100021-pilot2-cached-versus-uncached-751222/README.md)仅重读已完成正式结果，不新增模型调用。14202条完整历史响应逐一核对输入指纹、物理卡组、任务/轮次、输出与停止条件；均一致。原先独立调用的回复仍带完整历史，故称“完整历史冷启动回放”，不能仅因没有跨轮缓存而视为无历史单轮任务。

| 条件 | 方法 | 模型时间加速 | 纯解码加速 | 解码吞吐(token/s) | 平均接受长度 | 平均prefill(s/回复) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BALROG 完整历史，无跨轮缓存 | AR | 1.000× | 1.000× | 12.02 | — | 9.426 |
| BALROG 完整历史，无跨轮缓存 | HiViS | 1.176× | 1.861× | 22.36 | 4.300 | 9.402 |
| BALROG 完整历史，无跨轮缓存 | HiViS＋ViSkip | 1.176× | 1.860× | 22.35 | 4.300 | 9.403 |
| BALROG 完整历史，跨轮缓存 | AR | 1.000× | 1.000× | 12.02 | — | 0.313 |
| BALROG 完整历史，跨轮缓存 | HiViS | 1.919× | 2.052× | 24.68 | 4.300 | 0.313 |
| BALROG 完整历史，跨轮缓存 | HiViS＋ViSkip | 1.916× | 2.049× | 24.64 | 4.300 | 0.313 |
| BALROG 去历史，无跨轮缓存 | AR | 1.000× | 1.000× | 18.91 | — | 0.406 |
| BALROG 去历史，无跨轮缓存 | HiViS | 1.574× | 1.704× | 32.23 | 2.977 | 0.405 |
| BALROG 去历史，无跨轮缓存 | HiViS＋ViSkip | 1.572× | 1.702× | 32.19 | 2.977 | 0.405 |
| ScienceQA 单轮 | AR | 1.000× | 1.000× | 18.83 | — | 0.477 |
| ScienceQA 单轮 | HiViS | 1.539× | 1.646× | 30.99 | 2.807 | 0.477 |
| ScienceQA 单轮 | HiViS＋ViSkip | 1.530× | 1.635× | 30.78 | 2.814 | 0.477 |

所有加速比分别使用同条件、同次运行的AR作为分母。缓存后累计prefill耗时减少约96.7%，HiViS平均每回复prefill从9.402s降至0.313s、模型时间从11.784s降至2.473s；AR平均模型时间从13.860s降至4.745s。AR/HiViS/HiViS＋ViSkip相对各自无缓存版本的模型时间加速分别为2.921×/4.766×/4.760×，与表中的SD相对AR加速是不同分母。

实际提交草稿token和验证次数在全部对应响应上完全一致。提议路径计数存在一个边界差异：同一请求在两种SD设置中均从62变为63；实际接受量、验证次数和最终输出均未变化，差异逐项保存在JSON中，不宣称所有草稿路径完全相同。

新机制共同复用目标KV、草稿KV和视觉特征；当前对照未单独分离各组件。草稿初始化计入decode，因此缓存也可降低这一阶段的耗时。不同运行时段，以及旧版交替完整/去历史而新版只跑完整历史的顺序差异，仍影响精确耗时比较。ScienceQA和去历史改变输入/输出分布，不能由绝对吞吐率较低直接推出投机接受能力退化。

[CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-100021-pilot2-cached-versus-uncached-751222/results/metrics.csv) · [完整JSON与配对审计](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-100021-pilot2-cached-versus-uncached-751222/results/comparison.json)。


## 接受长度与解码吞吐的周期分解

[扩展分析](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/results/comparison.json)补充平均输入、每周期实际提交量、验证次数及摊销解码时间；零新增模型调用，原始累计统计已复算。以HiViS为例：

| 指标 | 完整历史＋跨轮缓存 | 去历史 |
| --- | ---: | ---: |
| 平均输入token | 7521.842 | 417.690 |
| 平均接受草稿长度 | 4.300 | 2.977 |
| 每周期实际提交token（含root） | 5.300 | 3.977 |
| 每周期摊销解码耗时(ms) | 214.786 | 123.402 |
| 解码吞吐(token/s) | 24.675 | 32.230 |

吞吐=(累计输出/累计验证周期)/(累计decode时间/累计验证周期)。每周期产出增加33.25%，但摊销时间增加74.05%，因此吞吐下降23.44%。该时间包含草稿初始化/生成、目标验证、缓存操作等解码阶段工作，并非单独目标attention耗时。每周期均提议58个草稿节点，加root共59个验证节点；接受长度只计算最终提交路径上的草稿token。

实现中缓存复用避免重新生成历史K/V，但每个新query仍与历史key计算注意力，再与历史value相乘；历史未因缓存被缩短。完整历史的目标仍保留图片和文本，HiViS只对草稿侧裁剪视觉token。长上下文是明确的额外计算/读取成本，但当前聚合数据没有单独量出各算子的贡献；不同运行时段和调度差异也仍保留。AR纯解码吞吐同样由去历史18.91降至完整历史12.02 token/s，两条件的HiViS相对AR加速分别为1.704×和2.052×。


## 2026-11-03：沿Agent轮次的轨迹内趋势

[正式分析归档](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/README.md)保留全部100任务、4734轮、三方法14202响应，零新增推理；[全量可用轮次与固定队列CSV](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/results/turn-bins.csv)分别报告不同口径。28条源成功轨迹在1–13轮结束，72条源失败轨迹均达到64轮；为排除任务退出造成的组成变化，主图比较同一批72条完整轨迹。该条件子集不代表成功任务的长程表现。

| Agent轮次 | 固定任务数 | 平均输入token | HiViS解码吞吐(token/s) | 接受长度 | 摊销周期(ms) | 相对AR解码加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 72 | 1235 | 42.43 | 4.570 | 131.3 | 2.346× |
| 9–16 | 72 | 3087 | 39.22 | 4.981 | 152.5 | 2.421× |
| 17–24 | 72 | 4933 | 32.99 | 4.796 | 175.7 | 2.317× |
| 25–32 | 72 | 6779 | 27.61 | 4.562 | 201.4 | 2.216× |
| 33–40 | 72 | 8625 | 23.74 | 4.357 | 225.7 | 2.112× |
| 41–48 | 72 | 10471 | 20.13 | 4.026 | 249.7 | 1.956× |
| 49–56 | 72 | 12317 | 17.73 | 3.843 | 273.2 | 1.867× |
| 57–64 | 72 | 14162 | 15.57 | 3.610 | 296.1 | 1.766× |

前8轮到最后8轮：吞吐−63.31%（95%任务bootstrap区间[−64.30%,−62.21%]）、接受长度−21.00%（[−23.52%,−18.30%]）、周期成本＋125.58%（[123.87%,127.16%]）、相对AR解码加速−24.75%（[−26.56%,−22.76%]）。接受长度与加速比在9–16轮达到最高窗口后下降；该峰值比较是描述性补充，不替代前后固定窗口。72/72任务吞吐下降、63/72接受长度下降、71/72相对AR解码加速下降；ViSkip的总体曲线近乎重合。5000次按游戏分层整任务配对bootstrap，seed=20261103，反映任务抽样变异而非重复运行测时误差。

前8轮和最后8轮按任务及窗口内位置配对，有441对（70任务）输出token完全相同；其接受长度仍从4.862降至3.590，吞吐从44.04降至15.39 token/s。9–16轮与最后8轮的同输出补充检查覆盖568对/72任务，方向一致。因此观察到的下降并非完全由输出内容或任务退出解释。旧无跨轮缓存与当前运行的逐响应实际接受量、验证次数完全相同，见前述缓存配对分析；这一接受长度趋势在两种执行策略下都存在。

实际执行顺序的辅助检查：同一个HiViS worker在完成64轮旧任务、进入新任务首轮的70次切换中，70次摊销周期成本均降低，中位新/旧成本比0.424。其行为支持与轨迹历史积累相关，而不只是整场运行随时间持续变慢。原运行未记录逐请求绝对时间戳和GPU利用率/频率序列，无法据此完全分离硬件负载漂移。

上下文分箱也有同向变化：2K–4K输入时接受长度约5.006、解码加速2.430×；12K–16K为3.679和1.819×。16K以上为2.771和1.441×，但仅7任务/65请求，输出更长且任务组成不同，不将该稀疏区间独立解释为普遍规律。轮次、历史长度、图像累积和位置同时变化，尚不能确定哪一因素导致退化，也不能直接推出多模态独有的退化。

[趋势图PNG](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/figures/cached-trajectory-trends.png) · [PDF](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/figures/cached-trajectory-trends.pdf) · [完整统计JSON](../../outputs/experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/results/trends.json)。

## 2026-10-30 历史核查（修正前）

2026-10-30 核查。两组实验都显示 Agent 场景的总收益主要被逐轮全量 prefill 吃掉（实验一 ALFWorld AR prefill 占模型时间 20.4%；实验二完整历史下 AR 约 68%、HiViS 约 80%），跨轮复用历史 KV 是最直接的改进方向。本页记录当前代码状态、已发现的问题和验收要求；在验收完成前，任何正式结果都不得使用跨轮缓存。

## 当前代码状态

| 后端 | 状态 | 证据 |
| --- | --- | --- |
| Qwen2.5-VL / HiViS（实验二） | 已有实现，**从未验收或在运行中启用**：[round_cache.py](../../sdbench/backends/round_cache.py) 按轨迹复用已验证的输入前缀 KV、逐图视觉特征和草稿前缀 KV | 文件创建于 2026-10-30 09:41；`outputs/` 中没有任何运行记录包含 `cross_turn_cache` 统计；无对应测试 |
| Gemma 4（实验一） | 未实现，每轮 `full_request_prefill` | 实验一全部 9918 条原始记录的 `history_policy` |

实验二已发表的结果不受影响：正式历史对照封存的源码哈希中 `sdbench/backends/hivis.py`、`qwen.py` 与当前版本不同，且封存集合里没有 `round_cache.py`，即当时的代码还没有这一功能。

## 已发现的问题

1. **HiViS 后端默认开启。** `HivisBackend` 的默认配置是 `cross_turn_cache=True`（[hivis.py](../../sdbench/backends/hivis.py) 构造函数），而现有运行器复制的 worker 配置都不含这个键。现在重跑实验二任何入口都会悄悄启用这个未验收的缓存，AR 基线也一样。建议先把默认值改为 `False`，验收后由配置显式开启。
2. **输出一致性未验证。** 复用点之后的 prefill 分块边界与全量 prefill 不同，FP32 下注意力的累加顺序可能变化，贪心输出可能偏离。需要在冻结请求上做“缓存开 vs 缓存关”的逐 token 对照。
3. **与现有回放运行器不兼容。** 实验二回放在同一轮交替送入完整历史/去历史两种条件，但不设置 `cache_namespace`；`RoundCache.begin` 遇到同一轮会清空会话，下一轮又从另一条件的会话匹配前缀。复用量会随条件先后顺序变化，计时被顺序混淆。启用前必须按条件设置独立命名空间。
4. **计时口径需要重定义。** 开启后 `prefill_seconds` 只覆盖未复用的后缀，必须同时报告复用 token 数，并对 AR 与 SD 同时开启，否则加速比不可比。

## Gemma 实现要点

- **sliding 层**：`sliding_window_with_7_token_rollback` 缓存只保留最近“窗口−1+7”个位置（[gemma_memory.py](../../sdbench/backends/gemma_memory.py)）。上一轮生成的输出（BALROG 平均 685 token）会挤掉前缀末端的窗口，所以不能直接复用解码结束时的缓存，需要在 prefill 结束时保存 sliding 层窗口和 full 层前缀的快照。
- **聊天模板**：Gemma 模板会剥离历史轮的思考内容。前缀匹配到上一轮的生成提示为止，上一轮回答与新观察需要重新计算；`safe_prefix` 式的逐 token 校验仍然适用。
- **草稿**：EAGLE-3 / DFlash 的 `_init_context` 依赖整个前缀的目标隐状态，而且这一步在 decode 计时内。要复用就得缓存所选层的隐状态，否则节省会集中在 AR 侧，SD 的相对收益反而下降。

## 预期收益（按公式推算，未实测）

令 AR prefill 占比为 `f`、prefill 加速比约为 1、decode 加速比为 `d`，复用掉比例 `r` 的 prefill 后，总加速比约为 `1/(f'+(1-f')/d)`，其中 `f'=f(1-r)/(f(1-r)+1-f)`。

| 场景 | 当前总加速比 | r=0.9 时推算 | decode 上限 |
| --- | ---: | ---: | ---: |
| 实验二 BALROG 完整历史，HiViS | 1.18× | 约 1.6× | 1.86× |
| 实验一 ALFWorld，EAGLE-3 | 1.66× | 约 1.95× | 2.00× |

这只是代数推算，假设草稿初始化成本和输出不变。实际收益以验收后的实测为准。

## 验收顺序

1. 默认值改为 `False`，补 `RoundCache` 的 CPU 单元测试（命名空间、回退、图片键、前缀安全边界）。
2. 在冻结请求上做缓存开/关的逐 token 与停止原因对照，AR 与 SD 各自比较，按条件设置独立命名空间。
3. 通过后，再把同一冻结请求上的缓存版本作为新的正式对照条件；旧的全量 prefill 结果保留，作为基线。
