# 网页与图片观测工具

这是[统一环境实施计划](unified-sd-implementation-plan.md)任务6的工具层补充。静态网页读取和远程图片观测已通过公开样例工程检查；[MM-BrowseComp子集门槛](multimodal-agent-benchmark-plan.md)已更新为用户批准的v0.2，尚未冻结原题或执行多模态模型开发轨迹。

## 接口与实施范围

工具回调遵循 `execute_tool(action, remaining_seconds)`，可以直接传入 `sdbench.agent.run_agent`。

- `{"action":"visit_page","url":"https://..."}`：读取有界的静态HTML/纯文本，返回正文、页面链接和图片URL；不执行JavaScript。
- `{"action":"view_image","url":"https://..."}`：下载并验证真实图片，返回文本来源说明和本地图像content block，由目标模型自身处理。
- 工具保存原始响应体、来源URL、最终URL、重定向、HTTP状态、内容类型、字节数、SHA256、耗时和错误；重复图片按内容哈希识别，不能把重复下载算作独立图片。
- 每次调用采用独立子进程，接入现有代理环境；父进程限制总墙钟时间，超时停止自身子进程。调用次数、单次下载量、累计下载量和重定向次数均有明确上限，超额与部分下载保留为失败证据。
- 只接收HTTP(S)公开网页URL，拒绝文件URL、凭据和本地/私有地址，逐跳检查重定向。此检查不等同于独立网络沙箱；不新增账户或付费服务。
- 不把网页文字当作工具指令；正文和图片只是Agent观察。搜索由下文的独立回调解析，不将两个访问工具称为完整检索Agent。

使用现有Gemma环境的Pillow验证图片；公共Agent协议无需导入模型框架。原始下载不改写，保存为每次调用独立的只用于本次运行的文件。

传输采用Python标准库，代理和重定向行为参照[官方urllib.request文档](https://docs.python.org/3/library/urllib.request.html)。工程样例使用[Python官网](https://www.python.org/)及其页面提供的图片链接，与研究任务无关。

实现入口为 [WebTools](../../sdbench/web_tools.py) 和[独立下载子进程](../../sdbench/web_fetch.py)。在含Pillow的解释器中构建 `WebTools(run_results_directory)`，然后将实例作为 `run_agent` 的工具回调。实例默认限制4次实际调用、每次4MiB、累计12MiB、3次重定向和30秒；`remaining_seconds` 可以进一步缩短期限。输入验证或已耗尽预算在网络调用前拒绝；实际下载失败计入次数和字节预算。

返回值中的 `content` 是下一轮真正收到的观察，网页正文、来源及有界的链接/图片URL均在其中；外围 `links`、`images` 等字段作为结构化证据保留。`tools.stats` 记录成功/失败次数、下载字节、成功取图次数及独立图片哈希。每次下载保存独立的 `.body`、`.progress.jsonl` 和 `.json`，均为0600权限。

这里的独立图片数只是在当前工具实例中按图片载荷去重；接入MMBC时还需排除原题附图的重复获取，并复核裁剪/近重复图片，不能直接将该计数当作“独立题外新图数”。

WebTools本身不渲染JavaScript，搜索结果由外层SearchTools解析；未读取重定向响应体，因此重定向只记录HTTP信息。达到字节上限后不会再下载一个探测字节，恰好等于上限的响应也保守地标为可能截断。DNS与URL检查不能消除代理端解析差异或二次DNS解析，不将其视为网络隔离。

有效调用预算不足0.1秒时拒绝启动；实际创建进程前再次检查是否还留有清理时间。超时向自身子进程发送终止信号并等待回收；极端情况下系统未在预留时间内完成回收时，记录 `cleanup_deferred=true` 并交由后台回收线程负责，不通过无界等待延长调用期限。

2026-10-21的实际调用发现：当前机器无法本地解析样例域名，外部权限环境下也返回 `EAI_AGAIN`；现有HTTP(S)代理地址为IP，且这些目标不在绕过代理的范围内。为测试这条代理网络路径，增加由运行方显式指定的 `proxy_dns_hosts` 精确主机白名单，仅对 `www.python.org` 和 `docs.python.org` 委托已配置代理解析，逐跳记录该策略。默认和其他主机仍要求本地解析到公网IP；重定向到未列入的主机不继承例外。这项有限检查不证明任意MMBC来源已可访问。

第二次实际调用返回HTTP200，但响应为gzip数据，初版没有处理Content-Encoding。后续适配保留传输原始 `.body`、`bytes` 和 `sha256`，在子进程内有界解压gzip/标准zlib deflate；解压结果另存 `.decoded`，记录 `decoded_path/decoded_bytes/decoded_sha256`。无压缩时这些字段引用原文件。解压上限不超过本次下载上限（默认最高4MiB），未知编码、损坏或超限明确失败。图片观察及去重使用实际图片载荷的 `image_sha256`，避免gzip头变化把同一张图误计为不同图。

当前只支持单层编码，不支持多成员gzip；重复Content-Encoding字段完整合并后检查，多层组合明确失败。代理端接收的响应并不总遵守 `Accept-Encoding: identity`，因此仍保留有界解压路径。

## 验收与预算

1. 先用CPU回归检查正文/链接抽取、真实图片block、重定向、错误、字节上限、重复内容、超时和独占文件写入。
2. 检查图片观察进入下一轮完整请求；使用人工客户端，不声称真实模型或benchmark通过。
3. 运行一次独立的公开工程样例smoke：最多4次工具调用、每次30秒、全程150秒、每次4MiB、累计12MiB、每次最多3次重定向；无GPU、无付费调用、无自动重试。样例不得使用MMBC原题或答案。
4. 在 `outputs/experiments/smoke/web-observation/<RUN_TAG>/` 保存run/summary/results，日志存入 `outputs/logs/data/smoke/`，保留真实退出状态并更新索引。

本次工具检查不计入剩余两条模型Agent开发轨迹，也不替代MMBC真实检索、多轮看图和各SD方法回放验收。

## 实施记录

- 当前30项离线检查通过（29项工具、1项smoke入口），规格与质量复核均通过。覆盖图片/链接进入后续请求、部分下载、HTTP错误、极短预算、超时回收、精确代理例外、压缩上限和图片载荷去重。
- [首次运行](../../outputs/experiments/smoke/web-observation/20261021-023701-public-web-observation/summary.json)在本地DNS阶段失败，下载0字节；[独立解析诊断](../../outputs/experiments/debug/web-network/20261021-023954-web-dns-resolution/summary.json)复现EAI_AGAIN。未修改机器DNS配置。
- [第二次运行](../../outputs/experiments/smoke/web-observation/20261021-024423-public-web-proxy-observation/summary.json)成功传输gzip网页，但初版未解压，网页观察检查失败。原始11221字节可离线还原为51864字节HTML；失败记录保留。
- [第三次运行](../../outputs/experiments/smoke/web-observation/20261021-025145-public-web-encoded-observation/summary.json)通过四次实际调用，退出码0，传输259271字节，约6.41秒。两次取图对应1个实际图片载荷；[独立核验](../../outputs/experiments/smoke/web-observation/20261021-025145-public-web-encoded-observation/results/evidence-check.json)复算了原始/解压哈希、计数、权限、源码和退出状态。

上述运行均无模型调用、benchmark任务或评分。它证明两个样例域名上的静态页面/图片工具路径已可用；搜索回调后续的在线工具检查见下文。其他来源访问、真实MMBC Agent和后续SD回放仍待完成。

## 搜索接入可行性检查

本地固定提交的MM-BrowseComp代码只有初始图文请求和模型API调用，没有搜索/访问工具循环。因此复用本项目Agent驱动，搜索服务另行接入。当前进程未配置常见搜索API的环境变量密钥；插件检索找到未连接的Firecrawl，但尚未验证账户、费用或本地可调用接口，不据此声称搜索服务可用。

先检查无需账户的公开搜索入口是否可从当前代理访问，再决定是否实现解析器。DuckDuckGo的[官方说明](https://duckduckgo.com/duckduckgo-help-pages/features/non-javascript)提供HTML和Lite入口；开源[DDGS](https://github.com/deedy5/ddgs)提供网页及图像搜索适配，但客户端存在不代表本机可用，也不默认采用自动切换搜索引擎。

本轮仅作一次公开工程查询的传输诊断：DuckDuckGo HTML、Bing网页、Bing图片各1次，固定查询“Python programming logo”；最多3次调用，每次30秒/3MiB、累计9MiB、全程110秒、每次最多3次重定向，无重试、无模型、无benchmark原题。沿用有界WebTools与精确代理DNS主机白名单，原始响应和错误保存在 `outputs/experiments/debug/web-network/<RUN_TAG>/`。HTTP200或下载成功只说明传输状态；还需离线确认结果链接、图像来源和验证码/错误页面，不能当作搜索Agent通过。

首次诊断中DuckDuckGo返回HTTP202人机验证页，两个Bing入口均302跳转至 `cn.bing.com`，随后在本地DNS阶段失败。保留原运行，单独安排区域入口诊断：仅直接访问这两个已观察到的 `cn.bing.com` 路径，各1次，代理DNS仅允许该精确主机；最多2次、每次30秒/3MiB、累计6MiB、全程75秒，无重试。原运行的脚本快照保留，不能把这次检查写回旧结果。

区域入口诊断得到HTTP200：网页HTML含10个结果条目，图片HTML含35个带原图/来源页地址的候选。搜索回调按以下范围实现：

- `search_web` / `search_images` 接收不超过512字符的查询，固定使用 `cn.bing.com`，不自动切换引擎或重试。
- 与访问/看图共用同一个WebTools实例及调用、字节、时间预算；离线解析已归档响应，每次最多读取3MiB。
- 网页保留标题、摘要、来源URL；图片保留标题、原图URL、来源页URL。结果按原顺序去重，最多5条，均写入模型实际收到的content；不自动下载图片或将候选计为图像观测。
- 传输失败、非200响应、无法识别的HTML或空结果明确失败；搜索元数据另外保存，关联原始响应而不覆盖。
- 先用离线样例验证解析、预算及后续请求，再对已保存的真实响应复验兼容性。搜索服务的稳定性、区域结果差异和任务可访问性仍需开发任务验证。

实施和复核不消耗剩余两条模型Agent轨迹，该次工程检查时沿用原规则；当前以任务规划中的v0.2为准。

传输证据：[初次失败汇总](../../outputs/experiments/debug/web-network/20261021-030026-public-search-access/summary.json)、[区域入口汇总](../../outputs/experiments/debug/web-network/20261021-030148-bing-regional-search-access/summary.json)与[独立字节/HTML结构核验](../../outputs/experiments/debug/web-network/20261021-030148-bing-regional-search-access/results/evidence-check.json)。区域入口共传输358719字节、约0.74秒，尚不证明后续候选来源可访问、结果质量稳定或原题可完成。

### 搜索回调接口

实现入口：[SearchTools](../../sdbench/search_tools.py)。构建 `SearchTools(web_tools, max_results=5)`，其中 `web_tools` 必须是本次运行的同一个WebTools实例；`max_results` 仅允许1至5。调用为 `search({"action":"search_web","query":"..."}, remaining_seconds)` 或 `search_images`。Agent工具分发把两个搜索动作交给SearchTools，把访问/看图交给共用的WebTools，即可共用下载预算。

调用结果保留原下载的 `metadata_path`、字节/哈希和解压载荷字段，另加 `search_metadata_path`、`provider`、`endpoint`、`query`、`results` 与 `search_elapsed_seconds`。新的 `.search.<uuid>.json` 为0600独占文件，记录本次解析结果；原响应元数据不改写。Agent事件保留整个返回值，只有 `content` 进入下一轮。

网页结果字段为 `title/url/snippet`，图片候选为 `title/image_url/source_url`；图片URL来自原图字段，不使用缩略图替代。标题最多256字符、摘要1000字符，超过2048字符的URL跳过；总content受WebTools的 `max_text_chars` 限制，只保留能完整放入的结果前缀。内部Bing地址统一过滤，包括带DNS末尾点的等价域名；当前不解开Bing包装链接。

上述区域入口诊断只验证搜索入口本身；后续在线工具检查另验证了一个实际网页候选和一个实际图片候选。当前机器本地DNS仍异常，访问其他候选主机需另做可访问性检查并显式记录代理DNS配置；不能由这些搜索结果推断任意来源已可用。搜索结果地域/排序不固定，正式协议需记录该入口及配置，固定回放与真实在线交互继续分别报告。

2026-10-21实现记录：13项搜索回归通过，独立规格与质量复核均通过；修复了末尾DNS点导致内部Bing包装链接未被过滤的问题。生产解析器对上述两份真实归档响应均取到5条候选，字段、原始字节数及SHA匹配。此前7项Agent检查继续通过。这一阶段的证据为实际HTTP传输与离线解析/回调检查；后续整体在线工具检查见下文，仍未消耗模型轨迹。

### 整体在线工具检查

独立smoke使用同一公开查询“Python programming logo”，依次调用网页搜索、访问搜索返回的Python官网、图片搜索、下载搜索返回的原图。仅从实际结果中选择已在前次响应出现的样例域名；没有符合项时明确失败，不用预填URL替换搜索结果。代理DNS白名单为 `cn.bing.com`、`www.bing.com`、`www.python.org`、`p1.ssl.qhimg.com`；遇到其他重定向仍按默认DNS规则检查。

最多4次实际调用，每次30秒/3MiB，累计12MiB，全程150秒、最多3次重定向，0重试。两种搜索与访问/看图使用同一个WebTools实例；每轮实际观察加入完整工程请求，并通过公共请求验证器，图片记录真实载荷哈希。脚本选择动作，不调用任何模型或原题，不将此检查标为真实模型Agent或计入剩余两条开发轨迹。结果归入独立的 `smoke/web-observation/<RUN_TAG>/`，保留run、summary、调用观察、完整请求、原始响应及实际退出状态。

首次[启动检查](../../outputs/experiments/smoke/web-observation/20261021-032020-public-search-chain/summary.json)在工具构造前因字符串日志路径处理失败，实际网络调用0次；已补成功/失败配置回归并修复。第二次[在线检查](../../outputs/experiments/smoke/web-observation/20261021-032238-public-search-chain/summary.json)正确保留1次失败搜索及完整请求：原先可直接访问的cn入口本次301跳转至www.bing.com，随后本地DNS失败。因此新增这个已观察到的精确Bing主机，继续使用同一个起始入口、查询和调用上限，新建独立运行再验证；不改写前两次记录。

第三次[在线检查](../../outputs/experiments/smoke/web-observation/20261021-032602-public-search-chain/summary.json)四次实际调用全部成功，退出码0，累计传输503552字节，约2.19秒；保存四份完整请求，最后一份含搜索实际返回的1372×864 JPEG。[独立核验](../../outputs/experiments/smoke/web-observation/20261021-032602-public-search-chain/results/evidence-check.json)复算了原始/解压载荷哈希、搜索与下载元数据、候选来源、完整历史和图片block，并核对源码、权限、真实退出状态及进程清理。驱动12项检查通过，独立规格和质量复核均通过。

该结果仅证明一次公开工程查询的完整工具路径可用；动作由脚本选择，模型调用和benchmark任务数均为0，未评价图片相关性、任务答案或Agent策略。来源可用性与真实MMBC模型交互仍需在开发集冻结后检查；剩余两条模型开发轨迹未使用。

## PDF页面观察

`visit_page`遇到PDF时返回页数和带页码的文字节选，最多前20页、每页2000字符并受总文字上限约束；不做OCR。`view_pdf_page`接收URL与从1开始的整数页码，下载并渲染该整页，最长边1400像素，不裁剪。PDF页数上限1000；页码越界、非PDF内容和解析失败明确返回错误。

原始PDF与解压PDF保留原有字节/哈希，渲染PNG另存路径、字节、哈希、源PDF哈希、页码、页数及缩放设置。PDF查看与普通取图共用下载、时间、取图尝试和上下文图像预算。仅来源及图像校验通过的渲染进入后续模型请求。

使用系统`/usr/bin/pdfinfo`、`/usr/bin/pdftotext`和`/usr/bin/pdftoppm`；元数据、文字和PNG处理输出上限分别为64KiB、256KiB和10MiB，纳入原工具子进程截止及进程组清理。网络下载字节与本地渲染字节分开记录。PDF合成样例9项、现有网页29项、MMBC46项、搜索13项及Agent7项CPU检查通过；实源检查与模型检查另行归档。

## MMBC网页搜索切换记录

实际开发题揭示Bing响应与完整查询不匹配，独立检查确认缺失已发生在原始HTML，而非解析器。新的[DuckDuckGo适配](../../sdbench/duckduckgo_search.py)固定使用Lite网页入口；`search_images`继续由Bing提供，两者与访问/PDF查看共享同一个WebTools预算。无自动引擎回退、无重试。解析只解开已观察到的单层`uddg`参数，拒绝内部链接、重复参数、私有地址与非法URL；验证码、空结果和证据不一致明确失败。运行记录冻结`search_providers`并在启动时重新核验。

新适配连同MMBC、PDF、搜索链及Agent回归共105项通过，独立规格和质量复核通过。[真实公共查询链路](../../outputs/experiments/smoke/web-observation/20261021-093323-ddg-pdf-navigation/run.json)完成搜索、访问实际返回官方页面、访问页面中的PDF、渲染PDF页四次调用，得到一张被工具层接受的图像。检查脚本预期PDF与早先参考文件哈希相同，但官方页面链接了另一份PDF，因此该运行保留退出码1及失败汇总；[独立核验](../../outputs/experiments/smoke/web-observation/20261021-093323-ddg-pdf-navigation/results/post-check.json)确认四次调用的原始/解压载荷、逐步URL来源及渲染图像证据。两份PDF不宣称字节或内容等价。此记录只证明工具链可用，没有模型决策、任务评分或新增Agent轨迹。

## 模型选中结果的DNS复核

2026-10-21，[同URL对照与离线复核](../../outputs/experiments/debug/web-network/20261021-112601-result-access-evidence-review/README.md)确认：模型实际选择的公开结果主机未在原精确列表中，本地DNS失败；仅在独立诊断中添加该精确主机后，现有代理成功取得PDF及有界文字。PDF工具实现正常，诊断脚本的HTML专用文本判据误报为空，原失败证据保留。此检查没有修改生产网络配置或自动扩展来源范围，也没有调用模型或消耗Agent轨迹名额。
