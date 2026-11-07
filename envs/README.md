# 独立推理环境

论文编译使用系统环境：2026-11-07安装 Ubuntu `texlive-latex-base`、`texlive-latex-recommended`、`texlive-fonts-recommended`（2023.20240207-1）及 `poppler-utils`，通过 `/usr/bin/pdflatex` 编译、`pdfinfo` / `pdftotext` / `pdftoppm` 检查。入口和复现命令见 [论文编译工具](../scripts/paper/README.md)；这些系统工具不属于下述 Python 推理环境。

2026-10-28第二组采用[qwen-msd](qwen-msd/README.md)：Python3.12，Torch2.9.1＋Transformers4.51.3。通过本环境的`.pth`只读复用Gemma的Torch/CUDA依赖；Transformers、tokenizers等单独安装，Gemma环境不变。[导入验收](../outputs/experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/summary.json)已通过；真实推理另行验收。早先qwen-vispec/qwen-hivis恢复已停止，旧manifest不代表本机已完成安装。

跨服务器安装请用 新复现入口（文档已删除，见 git 提交 93e419b）。Git 只保存本说明；下面的环境目录由本地安装生成。新增 `repro-tools/` 用于 uv 安装器，`gemma/` 与 `balrog-games/` 是当前主线，其他目录是历史环境。

本目录存放项目创建的 Python 虚拟环境。内部 `bin/`、`lib/` 等由 Python 和 pip 管理，不手动整理。共享的 `/data4/zhuhengjie/.conda/vispyid/` 保持只读。

创建入口：[prepare_environments.py](../scripts/decode/prepare_environments.py)。三个环境安装与导入检查已通过，实际包清单与命令见 环境汇总（本机待恢复：`../outputs/experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/summary.json`）：

- [gemma](gemma/)：Python 3.12，PyTorch 2.9.1 CUDA 12.8，Transformers 5.10.2，运行 DeepSpec 的 Gemma EAGLE-3/DFlash。
- [qwen-vispec](qwen-vispec/)：继承共享环境的 PyTorch 2.7.1/torchvision 0.22.1，只在本环境安装 Transformers 4.51.3 等方法依赖。
- qwen-hivis（本机待恢复：`qwen-hivis/`）：相同只读 PyTorch 基础，在本环境安装 Transformers 4.54.0。

上述环境对应实际子目录，由 venv/pip 管理。新增环境需要说明对应方法及其隔离原因，不升级共享环境。


- [balrog-games/](balrog-games/README.md)：独立CPU游戏环境，BabyAI/Baba Is AI及Crafter备用；部署见说明（文档已删除，见 git 提交 93e419b）。

本机安装入口：A40部署说明（文档已删除，见 git 提交 93e419b）。已恢复的[repro-tools](repro-tools/README.md)存放uv安装器，[python](python/README.md)存放uv管理的Python3.10。模型/游戏环境安装完成前不视为已验收。

- [alfworld-text/](alfworld-text/)：ALFWorld文本版独立CPU环境，安装状态与版本锁见接入记录（文档已删除，见 git 提交 93e419b）；不用于GPU模型推理。


- [sokoban/](sokoban/README.md)：独立CPU Gym／Pillow环境，加载固定gym-sokoban与VAGEN生成器；模型推理仍为qwen-msd，见[专题](../docs/research/sokoban-agent-experiment.md)。
