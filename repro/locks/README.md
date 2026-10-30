# 环境版本锁

- [gemma.txt](gemma.txt)：实际 Gemma Python 3.12.9 环境，来自 `outputs/experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/gemma-packages.txt`。完整冻结；PyTorch/torchvision 使用 CUDA 12.8 wheel，pip 为 24.3.1。
- [balrog-games.txt](balrog-games.txt)：实际游戏 Python 3.10.12 环境，来自 `outputs/experiments/smoke/environment-setup/20261022-154011-balrog-easy-games-setup/results/pip-freeze.txt`。移除了两条机器绝对 editable 路径，安装器另行安装固定 Minigrid/Baba 源码。

目录无子目录。安装入口为 `scripts/reproduction/bootstrap_reproduction.py environments`，固定安装工具 uv 0.13.5。修改版本应形成新复现协议并重新校验初态和 GPU 输出，不能仅在另一服务器上自动升级。
