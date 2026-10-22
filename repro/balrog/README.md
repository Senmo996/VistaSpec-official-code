# BALROG 固定协议

来自本地正式运行 `20261022-185417-balrog-gemma-8192`，只保存输入与协议。100 个任务按五类交叉排列，每类 20 个种子；三种方法共 300 条轨迹。

- [config.json](config.json)：64 轮、8192 token、温度 0、重复惩罚 1、无单次请求/轨迹超时；GPU 与总预算由新服务器显式提供。
- [profiles.json](profiles.json)：游戏创建配置；[samples.jsonl](samples.jsonl) 是固定样本与初态签名；[sample-audit.json](sample-audit.json) 记录抽样统计。
- [workers/](workers/README.md)：AR、EAGLE-3、DFlash 参数，保持同一模型和精度。
- [initial-observations/](initial-observations/README.md)：100 个初始 PNG 和对应图文元信息，供跨环境核对。
- [gradient.png](gradient.png)：可再分发的合成热身图。

新实验目录复制这些输入后冻结；不要把新服务器的路径或 GPU 写回本目录。
