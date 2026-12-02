# 模型权重

2026-10-28第二组已选择Qwen2.5-VL目标及MSD草稿：权重下载和固定SHA-256校验已完成，完整GPU验收另行进行；MSD与MSD＋ViSkip共用该草稿。ViSpec/HiViS仅保留已有文件，不进入当前矩阵。真实状态见[第二组方案](../docs/research/multimodal-agent-transfer.md)，目录存在或旧verified字段本身不构成推理验收。

Git 保存本说明和 [manifest.json](manifest.json)，权重由 新复现入口（文档已删除，见 git 提交 93e419b） 下载、核验，clone 中尚未恢复的模型目录不会存在。manifest 内旧 source 路径仅作来源记录，安装器使用 repo_id/revision 和当前 clone 的相对目标。

按上游名称保存目标与草稿模型。当前实验所需模型的下载及校验状态分别记录；版本及哈希以 [manifest.json](manifest.json) 和 [资源准备记录](../outputs/README.md) 为准。权重校验通过不代表已通过 GPU 解码。

## 内容与来源

| 目录名 | 用途 | 来源 |
| --- | --- | --- |
| [Qwen2.5-VL-7B-Instruct](Qwen2.5-VL-7B-Instruct/README.md) | 第二组目标 | `Qwen/Qwen2.5-VL-7B-Instruct`；本机独立副本 |
| [ViSpec-Qwen2.5-VL-7B-Instruct](ViSpec-Qwen2.5-VL-7B-Instruct/README.md) | ViSpec 草稿 | 本机保留部分文件，当前不启用 |
| [HiViS-Qwen2.5-VL-7B-Instruct](HiViS-Qwen2.5-VL-7B-Instruct/README.md) | HiViS 草稿 | `Irisssme/HiViS-Qwen2.5-VL-7B-Instruct` |
| [gemma-4-12B-it](gemma-4-12B-it/README.md) | 第一组目标 | `google/gemma-4-12B-it` |
| [eagle3_gemma4_12b_ttt7](eagle3_gemma4_12b_ttt7/README.md) | EAGLE-3 草稿 | `deepseek-ai/eagle3_gemma4_12b_ttt7` |
| [dflash_gemma4_12b_block7](dflash_gemma4_12b_block7/README.md) | DFlash 草稿 | `deepseek-ai/dflash_gemma4_12b_block7` |
| [Qwen3.5-9B](Qwen3.5-9B/README.md) | Qwen3.5 可行性检查的目标（自带 MTP 层） | ModelScope `Qwen/Qwen3.5-9B` master，2026-11-13 |
| [Qwen3.5-9B-DFlash](Qwen3.5-9B-DFlash/README.md) | Qwen3.5 的 DFlash 草稿 | ModelScope `modal-labs/Qwen3.5-9B-DFlash`，与 Hugging Face `z-lab/Qwen3.5-9B-DFlash` 最新版同一文件 |

Qwen3.5 两个目录由 [下载脚本](../outputs/tmp/debug/20261113-121500-qwen35-download/download.py) 直连 ModelScope 获取，每个文件都按 ModelScope 列出的 SHA-256 校验通过，收据在同目录 `receipt.json`。目录里的 README 是上游模型卡。ModelScope 副本没有 `generation_config.json`，解码时按 tokenizer 停在 `<|im_end|>` 和 `<|endoftext|>`。用途与结论见 [Qwen3.5 可行性检查](../docs/research/qwen35-feasibility.md)。

完整版本、文件大小与 SHA256 写入清单。共享目录由其他项目维护，不能改写其配置、权重或 README。新增下载按上游名称建目录；下载工具内部 `.cache/` 用于续传，不作为实验结果。

入口：[资源配置](../configs/resources.json)、[准备脚本](../scripts/decode/prepare_resources.py)、实施计划（文档已删除，见 git 提交 93e419b）。本轮不下载已退出首轮的旧 EAGLE、DREAM 或其他目标模型。

- Qwen3-VL-Embedding-2B（本机待恢复：`Qwen3-VL-Embedding-2B/README.md`）：InterLV 本地检索编码器，约 4.3 GB；已下载并校验固定 revision，属于检索资源，不属于目标/草稿方法矩阵。

- [MSD-Qwen2.5-VL-7B-Instruct](MSD-Qwen2.5-VL-7B-Instruct/README.md)：Cloudriver/MMSpec草稿，revision `20715f9fee2a1b309b1a0a949ca71b530631fbc2`，MSD与MSD＋ViSkip共用。[下载续传与校验](../outputs/experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/README.md)保留原失败记录；该权重属于第三方benchmark发布，不标为原作者Qwen2.5草稿。

HiViS Qwen2.5官方草稿已完整恢复并通过固定SHA校验，见[资源收据](../outputs/experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/results/model.json)。目标与草稿正式使用FP32，权威范围见[实验二](../docs/research/multimodal-agent-transfer.md)。

Qwen3.5-9B 正式主表的 EAGLE-3、MMFlash 草稿版本见 [固定配置](../configs/qwen35-9b-main.json)。[下载运行](../outputs/experiments/debug/agent-sd-method/20261118-204253-fetch-models-e487e8/README.md) 完成时在 results/models.json 记录各文件哈希。
