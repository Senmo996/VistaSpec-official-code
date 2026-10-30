# 上游本地补丁

目录按上游仓库名称放置 `git diff --binary HEAD` 导出的补丁，无子目录。

- [ViSpec.patch](ViSpec.patch)：三个模型文件的本地修复，对应 [源码清单](../../third_party/manifest.json) 中 ViSpec 固定提交。
- [HiViS.patch](HiViS.patch)：两个模型文件的本地修复，对应同一清单中的 HiViS 固定提交。

默认 BALROG 安装不使用这两个后端；`bootstrap_reproduction.py sources --all` 恢复历史源码时应用并校验补丁。不得对任意新版上游盲目应用。

- [MMSpec.patch](MMSpec.patch)：对应`290486861eabd746075ca776adb66175636c1fc0`，将MSD单图视觉特征旁路扩展到全部已展开的Qwen图像token，保留单图融合行为；修复Qwen2.5目标在eager模式遗漏投机树分支遮罩，并按实际KV前缀定位树列。来源与验收见[第二组方案](../../docs/research/multimodal-agent-transfer.md)。
