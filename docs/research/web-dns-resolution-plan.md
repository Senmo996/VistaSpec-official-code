# 公开检索结果的HTTPS DNS接入计划

> 2026-10-21：用户转向 InterLV Level 2 离线试跑，本 DNS 实施任务暂缓，尚未上线修改；Level 3 接入时再处理。

状态：2026-10-21，继续执行已授权的统一Agent测试环境搭建；生产修改前已验证固定HTTPS解析器可经现有代理访问。使用既有TDD和子代理规格/质量双审查流程；根目录不是Git仓库，不初始化或提交。在线模型预算6/6保持不变。

目标：让运行方显式选择HTTPS DNS验证公开结果域名，解除当前本地DNS失效造成的普遍访问障碍，同时保留原有工具预算、原始证据、URL规则和失败语义。

架构：在WebTools增加 `dns_resolver="system"|"cloudflare"`（默认system），由独立下载子进程执行；新 `sdbench/web_dns.py` 专管固定端点、DNS回复解析及有限下载。MMBC准备/执行入口显式保存并校验选项，相关源码加入快照。搜索、页面、图片和PDF共用该WebTools。模型提示、解码、GPU配置、在线预算和冻结数据不变。

## 证据与方案选择

- 原结果页在本地DNS阶段失败，精确主机代理例外可以取得同URL PDF；见[复核](../../outputs/experiments/debug/web-network/20261021-112601-result-access-evidence-review/README.md)。
- 公共工程域名 `www.python.org` 的A/AAAA查询经固定Cloudflare HTTPS端点均HTTP200、Status0、仅公网地址，1122字节；见[可用性诊断](../../outputs/experiments/debug/web-network/20261021-113045-doh-public-resolver/summary.json)。
- 逐个手动添加结果主机会持续阻断新来源；直接放开所有代理解析会丢失现有地址检查。采用显式HTTPS DNS模式，每个目标及重定向均检查公开地址，保持默认system和原精确主机模式兼容。
- JSON字段以[Cloudflare官方说明](https://developers.cloudflare.com/1.1.1.1/encryption/dns-over-https/make-api-requests/dns-json/)为依据。它不是统一RFC格式，因此固定提供者并严格验证状态和问题字段，不添加任意自定义解析器URL。

## 精确行为

1. `system` 完全保留既有本地DNS/精确代理主机规则。非法配置在准备或构造时拒绝。`cloudflare` 不修改精确主机列表，在每个目标跳转上替代本地DNS检查；要求目标协议和固定HTTPS解析器均使用当前已配置代理且未被no_proxy绕过，否则明确失败，不能悄悄退回旧规则。
2. 固定端点 `https://cloudflare-dns.com/dns-query`；仅GET、Accept application/dns-json、identity编码，拒绝解析器重定向和非200状态，不重试。每个域名查询A和AAAA，IP字面量直接核验。验证Status为整数0、TC为false、单一Question与规范化域名/类型一致、Answer结构有效；解析所有地址并拒绝任一非公网结果，两类都无地址则失败。限制DNS响应大小；拒绝无关地址伪装为所查域名的应答，支持正常CNAME链。
3. 每个DNS回复最多16KiB（达到上限保守拒绝，不额外读探测字节），每跳最多2次，整次工具最多 `2*(max_redirects+1)` 次。解析器和目标请求均使用剩余deadline；父进程原有超时/终止继续兜底。
4. 在同次工具的原字节预算内预留 `2*(max_redirects+1)*16384` 字节供DNS；剩余额度给目标响应，不扩张预算。DNS原始响应（含部分失败）以该次唯一body前缀私有保存；父进程在正常或超时收尾时从实际文件复算DNS字节与哈希，计入累计网络字节。保留目标 `bytes/sha256/decoded_bytes` 含义；统计 `bytes_downloaded` 计网络总量，另列DNS字节与请求数，默认模式数值不变。
5. 子进程记录每跳DNS策略、问题、CNAME/地址、原始回复路径/哈希及结果；错误不泄漏代理凭据。所有网络元数据留在工具证据，不加入模型提示作为额外任务信息。PDF/HTML/图片真实观察逻辑不变。HTTPS查询结果与代理最终解析仍可能不同，此功能不是网络隔离保证。
6. MMBC CLI增加 `--dns-resolver {system,cloudflare}`，prepare默认system，run.json显式记录/核验并传入WebTools。新模块加入CODE_PATHS。准备后配置或源码漂移拒绝；BUDGET仍6，不运行第七条模型轨迹。

## 实施与验收

- [ ] 在 `tests/test_web_dns.py` 增加真实解析/实际子进程集成失败用例，再实现 `sdbench/web_dns.py` 及 `sdbench/web_fetch.py` / `sdbench/web_tools.py` 接线。模拟只替换DNS/HTTP传输，保留真实URL检查、预算、归档和内容提取。覆盖CNAME、IPv4/IPv6、混合私有地址、无地址、类型/问题/状态错误、截断/超限、HTTP失败、deadline、代理缺失/no_proxy、逐跳重检、部分下载与累计预算、私有文件和无凭据输出。
- [ ] 在 `tests/test_mmbc_agent_driver.py` 增加prepare默认值/显式值、拒绝非法值、配置漂移、runtime传参和新源码绑定检查，再接入 `sdbench/mmbc_agent.py` 与 `scripts/stage1/run_mmbrowsecomp_agent_smoke.py`。
- [ ] 运行CPU回归：新模块及web_tools、pdf_observation、search_tools、duckduckgo_search、mmbc_agent_driver；先规格复核，后质量复核。修正发现的问题后再归档独立检查结果。
- [ ] 双审查通过后做一轮有限真实网络smoke：实际搜索结果URL沿用已有模型选中的来源，通过新模式访问并验证有效PDF文本/哈希；另用公开工程域名HTML验证默认内容链。最多2个工具调用，每次30秒/3MiB、总60秒/6MiB；最多3跳、0重试、0模型调用。运行前run.json记录源码及预算。
- [ ] 同步 `sdbench/README.md`、`tests/README.md`、MMBC入口与网页工具说明、产物索引；核对相对链接。保留旧失败证据、冻结任务和生产提示。真实新图像进入后续模型请求仍需单独验收，不能以网络smoke替代。
