# refs/papers —— 论文 PDF 本地语料

Git 只分发来源清单与说明，论文 PDF 通过项目下载脚本按来源重新获取。

投机解码（speculative decoding）相关论文的本地副本（PDF）。用于离线精读、核对方法与数字，配合 [`docs/surveys/`](../../docs/surveys/README.md) 的调研文档使用。

## 权威索引

**`manifest.tsv`** 是本语料的唯一权威清单，列为 `category / arxiv_id / short_name / title`。文件命名为 `<arxiv_id>-<short_name>.pdf`，按 `category` 分目录存放。README 不重复列出全部条目，以免与清单不一致。

## 分类

| 目录 | 篇数 | 内容 |
| --- | --- | --- |
| `text-sd/` | 30 | **token 级、纯文本**投机解码：奠基方法、draft 构造、验证与自适应、综述 |
| `agent-spec/` | 17 | Agent 相关：面向 Agent 工作负载的 token 级文本 SD（DLite/AgentSpec/AgSpec 等）与 action/tool 级投机执行（Speculative Actions/SPORK/LEAP 等） |
| `multimodal-sd/` | 22 | **token 级、多模态**投机解码：VLM 与视频 LLM（ViSpec/SpecVLM/DREAM/MMSpec/GLANCE 等） |
| `diffusion-draft/` | 31 | **扩散 / 块并行 drafter**（draft 机制为扩散而非自回归）：DFlash、DSpark、DFlow、FlashMap、D-Loop、xPress、DScout、LongSpark 等 |
| `agent-bench/` | 2 | 可离线回放的多模态 Agent 轨迹数据与基准（候选评测平台）：OpenCUA/AgentNet、GUI-360 |

| [writing-reference/](writing-reference/README.md) | 1 | 用户指定的写作与作图范例：Kejian Zhu 等的 Beyond Simply Environment Scaling |

合计 103 篇（原调研清单 91 篇，用户指定参考 1 篇，2026-11-09 方法设计阶段新增 8 篇，2026-11-10 评测平台检索新增 2 篇，2026-11-13 Qwen3-VL 草稿检索新增 1 篇，见调研文档 §9 末尾）。不收录 VLA / 具身方向（已确认非本课题主线）。分类依据见调研文档 §2（两个正交维度：加速层级 token/action × 任务形态）。

> `text-sd/` 的 drafter 机制**全部为自回归**（独立小模型 / 自投机 / Medusa-EAGLE 头 / 检索 / MTP）；以扩散模型做 drafter 的方法单独归入 `diffusion-draft/`。另有"为扩散 LLM 本身做投机解码"（target 是 dLLM）这一相邻家族，暂未收录，需要时另建分类。

## 使用入口

- 重新抓取 / 增量补齐（幂等，已存在且合法的 PDF 跳过）：

  ```bash
  bash scripts/fetch_papers.sh 3      # 3 = 每次请求间隔秒数
  ```

- 抓取日志：`fetch.log`（含每次运行的时间戳、成功/失败条目与大小）。
- 新增论文：往 `manifest.tsv` 追加一行（**确保文件以换行符结尾**，否则最后一行会被漏读），再运行上面的命令。

## 说明

- 来源为 arXiv（`https://arxiv.org/pdf/<id>`），仅供内部研读，版权归原作者。
- 覆盖范围与未覆盖内容（非 arXiv 的综述、厂商博客等）见调研文档 §7 的检索方法与 §8 资源索引。
- VLA / 具身方向不收录；调研文档中相关论文仅作登记，不提供本地副本。