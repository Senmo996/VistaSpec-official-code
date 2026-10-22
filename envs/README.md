# 独立推理环境

跨服务器安装请用 [新复现入口](../docs/research/cross-server-reproduction.md)。Git 只保存本说明；下面的环境目录由本地安装生成。新增 `repro-tools/` 用于 uv 安装器，`gemma/` 与 `balrog-games/` 是当前主线，其他目录是历史环境。

本目录存放项目创建的 Python 虚拟环境。内部 `bin/`、`lib/` 等由 Python 和 pip 管理，不手动整理。共享的 `/data4/zhuhengjie/.conda/vispyid/` 保持只读。

创建入口：[prepare_environments.py](../scripts/prepare_environments.py)。三个环境安装与导入检查已通过，实际包清单与命令见 [环境汇总](../outputs/experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/summary.json)：

- [gemma](gemma/)：Python 3.12，PyTorch 2.9.1 CUDA 12.8，Transformers 5.10.2，运行 DeepSpec 的 Gemma EAGLE-3/DFlash。
- [qwen-vispec](qwen-vispec/)：继承共享环境的 PyTorch 2.7.1/torchvision 0.22.1，只在本环境安装 Transformers 4.51.3 等方法依赖。
- [qwen-hivis](qwen-hivis/)：相同只读 PyTorch 基础，在本环境安装 Transformers 4.54.0。

上述环境对应实际子目录，由 venv/pip 管理。新增环境需要说明对应方法及其隔离原因，不升级共享环境。

[swe-marshmallow-py310](swe-marshmallow-py310/)：系统Python3.10.12的独立CPU工具环境；marshmallow3.0.0/pytest7.4.4。用途与验证见[SWE环境说明](../docs/research/swe-dev-environment.md)。

[swe-tools-unit-test](swe-tools-unit-test/)：CPU回归自动创建的无pip系统Python venv，仅供受限命令边界测试，由测试管理。

- [interlv-retriever/](interlv-retriever/README.md)：本地检索的 Python3.12 环境，通过 .pth 只读复用 Gemma 环境，单独安装 qwen-vl-utils/av；目标模型环境未修改。

- [sglang/](sglang/README.md)（依赖安装完成，GPU未验收）：独立Python3.12，SGLang固定版本及CUDA12.8依赖；[balrog/](balrog/README.md)（离线环境检查通过）：独立Python3.10，Crafter与旧Gym依赖。流程见[接入计划](../docs/research/balrog-sglang-integration.md)。

- [balrog-games/](balrog-games/README.md)：独立CPU游戏环境，BabyAI/Baba Is AI及Crafter备用；部署见[说明](../docs/research/balrog-easy-games.md)。
