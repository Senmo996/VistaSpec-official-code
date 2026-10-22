# 可移植复现输入

本目录保存当前 BALROG 实验的小型固定输入，不保存性能结果、模型权重或完整环境。

- [balrog/](balrog/README.md)：五类游戏的 100 个固定种子、初始观测、正式参数及热身图。
- [locks/](locks/README.md)：两个独立 Python 环境的完整包版本清单。
- [patches/](patches/README.md)：历史 ViSpec/HiViS 源码的本地修复，恢复对应固定提交后应用。
- [manifest.json](manifest.json)：输入文件 SHA256 和来源运行标识。

使用入口是 [跨服务器复现指南](../docs/research/cross-server-reproduction.md)。新增协议使用有明确名称的新目录，保留现有协议快照，避免改写已发布实验输入。

- [history/](history/README.md)：保留历史 InterLV 恢复配方及原路径映射，不分发题面或图片。

- [validation.json](validation.json)：发布前独立导出目录的安装与 CPU 验收范围及入口哈希；未调用 GPU。
