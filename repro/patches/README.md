# 上游本地补丁

目录按上游仓库名称放置 `git diff --binary HEAD` 导出的补丁，无子目录。

- [ViSpec.patch](ViSpec.patch)：三个模型文件的本地修复，对应 [源码清单](../../third_party/manifest.json) 中 ViSpec 固定提交。
- [HiViS.patch](HiViS.patch)：两个模型文件的本地修复，对应同一清单中的 HiViS 固定提交。

默认 BALROG 安装不使用这两个后端；`bootstrap_reproduction.py sources --all` 恢复历史源码时应用并校验补丁。不得对任意新版上游盲目应用。
