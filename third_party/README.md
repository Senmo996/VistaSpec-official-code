# 上游代码

按来源仓库保留独立 checkout 和原始 README，固定提交写入 [manifest.json](manifest.json)。资源准备与实际运行见 [产物索引](../outputs/README.md)，方法选择见 [实施计划](../docs/research/unified-sd-implementation-plan.md)。

| 子目录 | 用途与入口 |
| --- | --- |
| [DeepSpec](DeepSpec/README.md) | Gemma 的 EAGLE-3、DFlash 模型与解码循环 |
| [ViSpec](ViSpec/README.md) | 作者 ViSpec 实现及 Qwen 目标适配 |
| [HiViS](HiViS/README.md) | 作者 HiViS 实现与多模态投机验证 |
| MM-BrowseComp（本机待恢复：`MM-BrowseComp/README.md`） | 主任务数据、解密与评估工具 |
| SWE-bench（本机待恢复：`SWE-bench/README.md`） | 纯文本 coding 任务与评估工具 |
| mini-swe-agent（本机待恢复：`mini-swe-agent/README.md`） | coding Agent 的候选执行框架 |

项目适配代码放入项目包；需要修改上游时保留可追溯补丁和测试证据。`.git/`、Python 缓存等内部目录由工具管理，不纳入项目分类整理。新增上游依赖先登记来源、固定提交和用途，不覆盖其他运行引用的版本。

- InterLV-Search-Bench（本机待恢复：`InterLV-Search-Bench/README.md`）：固定提交的当前多模态主任务 Level 2；本地知识库代码与加密题目已获取，图片尚缺。详见 [离线接入计划](../docs/research/interlv-level2-smoke.md)。MM-BrowseComp 保留为历史在线试跑实现。

- Qwen3-VL-Embedding（本机待恢复：`Qwen3-VL-Embedding/README.md`）：固定提交的官方多模态检索编码器实现；通过独立检索环境调用。

- [BALROG](BALROG/README.md)：固定b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5，用于[BALROG/Crafter接入](../docs/research/balrog-sglang-integration.md)；上游源码保持原始版本。

- sglang（本机待恢复：`sglang/README.md`）：固定v0.5.15.post1，用于[BALROG/Crafter接入](../docs/research/balrog-sglang-integration.md)；上游源码保持原始版本。

- [Minigrid-BALROG](Minigrid-BALROG/README.md)：BALROG基础游戏依赖，固定提交`cf73dd148e51276bd675a37e3bfb0bf2b42329b2`；用途见[部署说明](../docs/research/balrog-easy-games.md)。

- [baba-is-ai](baba-is-ai/README.md)：BALROG基础游戏依赖，固定提交`40ae1b29dbc67f2ecea06cc161ed5ca51719e5e3`；用途见[部署说明](../docs/research/balrog-easy-games.md)。


新服务器请使用 [固定版本安装器](../scripts/reproduction/bootstrap_reproduction.py) 的 sources 子命令；历史本地补丁见 [repro/patches](../repro/patches/README.md)。Git 只保存本说明和 manifest，源码工作树由安装生成。

- [MMSpec](MMSpec/README.md)：第二组MSD/ViSkip固定源码`290486861eabd746075ca776adb66175636c1fc0`。采用稀疏检出保留`method/`、`evaluation/`、`scripts/`、`train/`和上游根文件，不下载其打包图像数据。[多图补丁](../repro/patches/MMSpec.patch)在目标不变的条件下保留所有历史图像的草稿视觉特征；流程见[实验方案](../docs/research/multimodal-agent-transfer.md)。

- [miniwob-plusplus](miniwob-plusplus/README.md)：固定`33c3b4ddef8c6eb67c57a29663d844b1eda7e614`的官方网页Agent任务；[试跑协议](../docs/research/miniwob-agent-pilot.md)。源码保持不变。

- [visgym/](visgym/README.md)：官方VisGym固定提交927271d107ad0196ad6aa597095ca57d01c6ddbb；当前只用Maze2D easy，源码只读、不安装3D依赖。初态另存outputs/data/visgym，见[接入专题](../docs/research/maze-agent-pilot.md)。

- [VAGEN/](VAGEN/README.md)：固定41df5e7dc4cd6d75b1d38244208d6931382d7bca，稀疏保留Sokoban、公共环境与评估参考；[gym-sokoban/](gym-sokoban/README.md)固定8e06e44e8bf3bb8bc73eeb1e7f0354508ce3fc89。两者源码不修改；模型不加载训练代码。
