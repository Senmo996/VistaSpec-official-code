# Multimodal Agent Speculative Decoding

长程多模态 Agent 中的 token 级投机解码实验。当前可复现主线：**Gemma 4 12B IT + AR / EAGLE-3 / DFlash，在五类离线 BALROG 游戏上运行同一批 100 个种子。**

| 项目 | 固定设置 |
| --- | --- |
| 游戏 | BabyAI GoTo / Pickup / Open；Baba GoTo / MakeWin |
| 规模 | 每类 20 个种子，每种解码方法 100 条轨迹，共 300 条 |
| 交叉执行 | 每 20 题一块，五类游戏循环排列，方法顺序随块轮换 |
| 轨迹预算 | 最多 64 次模型决策 / 环境步，每轮最多 8192 输出 token |
| 生成 | temperature=0，repetition_penalty=1，原生 thinking 开启 |
| 推理 | Transformers / DeepSpec；目标与草稿 FP32、视觉 BF16，65536 上下文 |
| 指标 | 接受率、每次验证平均接受 token、token 数与各层耗时；失败/截断仍计入 |

## 新服务器运行

完整命令与验收步骤见 [跨服务器复现指南](docs/research/cross-server-reproduction.md)。需要 Linux x86_64、Git、tmux、Python 3.10 和 3.12，以及支持 CUDA 12.8 的 NVIDIA 驱动。原实验使用 A800 80GB，运行器要求单卡至少 65000 MiB 空闲显存。

```bash
git clone https://github.com/Senmo996/multimodal_agent_spec.git
cd multimodal_agent_spec
python3 scripts/reproduction/bootstrap_reproduction.py plan
```

随后按指南恢复固定源码、两个隔离环境和三份模型，运行 CPU 初态检查与有限 GPU 一致性检查，再显式选择 GPU 和总时长启动新 formal 运行。新入口没有原服务器的路径、GPU UUID 或旧截止时间；已有运行不会被覆盖。

**复现范围：** 当前 BALROG 全流程。历史 Qwen / ViSpec / HiViS 的源码、配置、研究文档、来源清单和本地补丁保留（SWE / InterLV 部分已于 2026-11-06 删除）；历史题面、模型、重建图片、向量索引和原始轨迹不随 Git 分发。历史材料的附加资源要求见同一指南。安装和下载完成后，当前五类游戏的正式执行不需要访问互联网。

## 项目入口

- [paper/](paper/README.md)：用户指定的 LaTeX 写作模板、两张预实验定稿图、图中数字的数据与验收、原因线索；写论文从这里开始。
- [docs/](docs/README.md)：复现、实验协议、研究与写作资料；先读这里。
- [repro/](repro/README.md)：可移植的固定协议、初态、依赖锁和历史上游补丁。
- [sdbench/](sdbench/README.md)：统一请求、worker、解码后端和 Agent 控制器。
- [scripts/](scripts/README.md)、[configs/](configs/README.md)、[tests/](tests/README.md)：安装/运行入口、历史配置与检查。
- [models/](models/README.md)、[third_party/](third_party/README.md)、[envs/](envs/README.md)：资源版本与本地恢复位置。
- [outputs/](outputs/README.md)：本地运行索引；结果按 formal/smoke/debug 独立保存。
- [refs/](refs/README.md)：参考文献来源清单；根目录 `idea.jpg` 为研究构想图。

依赖项目和模型遵循各自上游许可与访问条款。仓库不包含其模型权重或第三方 Git 工作树。实验协作、归档与统计规则见 [AGENTS.md](AGENTS.md)。
