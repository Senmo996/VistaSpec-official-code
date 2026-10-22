# 模型权重

Git 保存本说明和 [manifest.json](manifest.json)，权重由 [新复现入口](../docs/research/cross-server-reproduction.md) 下载、核验，clone 中尚未恢复的模型目录不会存在。manifest 内旧 source 路径仅作来源记录，安装器使用 repo_id/revision 和当前 clone 的相对目标。

按上游名称保存目标与草稿模型。六份所需模型已下载或复用，并通过文件校验；版本及哈希以 [manifest.json](manifest.json) 和 [资源准备记录](../outputs/README.md) 为准。权重校验通过不代表已通过 GPU 解码。

## 内容与来源

| 目录名 | 用途 | 来源 |
| --- | --- | --- |
| [Qwen2.5-VL-7B-Instruct](Qwen2.5-VL-7B-Instruct/README.md) | 第二组目标 | 只读软链接到 `/data4/zhuhengjie/Project/vlmprid/models/Qwen2.5-VL-7B-Instruct` |
| [ViSpec-Qwen2.5-VL-7B-Instruct](ViSpec-Qwen2.5-VL-7B-Instruct/README.md) | ViSpec 草稿 | 只读软链接到同一共享模型根目录下的同名文件夹 |
| [HiViS-Qwen2.5-VL-7B-Instruct](HiViS-Qwen2.5-VL-7B-Instruct/README.md) | HiViS 草稿 | `Irisssme/HiViS-Qwen2.5-VL-7B-Instruct` |
| [gemma-4-12B-it](gemma-4-12B-it/README.md) | 第一组目标 | `google/gemma-4-12B-it` |
| [eagle3_gemma4_12b_ttt7](eagle3_gemma4_12b_ttt7/README.md) | EAGLE-3 草稿 | `deepseek-ai/eagle3_gemma4_12b_ttt7` |
| [dflash_gemma4_12b_block7](dflash_gemma4_12b_block7/README.md) | DFlash 草稿 | `deepseek-ai/dflash_gemma4_12b_block7` |

完整版本、文件大小与 SHA256 写入清单。共享目录由其他项目维护，不能改写其配置、权重或 README。新增下载按上游名称建目录；下载工具内部 `.cache/` 用于续传，不作为实验结果。

入口：[资源配置](../configs/resources.json)、[准备脚本](../scripts/prepare_resources.py)、[实施计划](../docs/research/unified-sd-implementation-plan.md)。本轮不下载已退出首轮的旧 EAGLE、DREAM 或其他目标模型。

- [Qwen3-VL-Embedding-2B](Qwen3-VL-Embedding-2B/README.md)：InterLV 本地检索编码器，约 4.3 GB；已下载并校验固定 revision，属于检索资源，不属于目标/草稿方法矩阵。
