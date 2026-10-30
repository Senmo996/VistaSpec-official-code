# 仓库发布与跨服务器复现实施计划

> 执行方式：使用 writing-plans、dispatching-parallel-agents 与 verification-before-completion；依赖恢复与运行入口分开实现，集成后统一验收。用户已授权绑定并推送指定 GitHub 仓库。

**目标：** 发布到 `Senmo996/multimodal_agent_spec`，使新服务器可以恢复当前 BALROG 正式实验。用户确认：当前 BALROG 完整复现，历史材料保留。

**架构：** 保持当前运行的源码、环境、冻结文件和产物路径不变。新增独立的资源安装与运行准备入口；用版本、文件哈希、固定种子和初始观测校验可复现条件。每台服务器显式指定 GPU 和新运行预算，创建独立运行，不能改写旧运行假装续跑。

**技术：** Python 3.12.9 推理环境、Python 3.10.12 游戏环境、uv 0.13.5、PyTorch 2.9.1/cu128、Transformers 5.10.2、固定的 DeepSpec/BALROG/Minigrid/Baba 源码。

## 工作单元

- [x] 审计：确认根目录尚未初始化 Git；确认远程为空且有写入权限；审计资源版本、安装包、上游补丁及不可再生历史资产。
- [x] 协议快照：新增 `repro/balrog/` 保存 100 个种子、初态、配置、worker 参数和热身图；`repro/locks/` 保存实际依赖锁；`repro/patches/` 保存 ViSpec/HiViS 本地差异；所有材料记录来源及哈希。
- [x] 安装入口：新增 `scripts/reproduction/bootstrap_reproduction.py` 与对应测试，恢复固定源码、隔离环境、固定模型文件并核对哈希。现有未由新入口创建的环境拒绝修改。
- [x] 运行入口：新增 `scripts/reproduction/reproduce_balrog.py` 与对应测试，执行有限 CPU 检查、核对固定初态，准备带新 GPU 和预算的正式运行，使用原控制器和 tmux launcher。
- [x] 集成文档：根 README、新服务器复现指南、目录导航及 Git 忽略规则；说明历史数据与当前入口的边界。运行中的产物保持原地。
- [x] 有限验收：新入口测试、现有 BALROG 控制器测试、100 初态检查、独立导出目录路径检查；不额外发起 GPU 推理或正式实验。
- [x] 发布：检查待提交内容、敏感文件及大文件；初始化 main、绑定 origin、提交推送，核对远程提交与本地发布树。

## 验收与限制

协议为五类游戏各 20 个种子，AR/EAGLE-3/DFlash 共 300 条轨迹；64 轮、每轮 8192 token、temperature=0、repetition_penalty=1、thinking 开启。截断和任务失败保留解码指标。安装后新服务器仍需运行有限 GPU 一致性检查，才能据此报告当地的正式结果；本次不宣称已在第二台 GPU 服务器完成实测。

仓库保存可重建入口及小型输入。模型、环境、缓存、原始轨迹、解密题面/答案和重建图片不进入普通 Git。当前 BALROG 不依赖历史 InterLV 图片包。历史文档中的本地产物链接需要原服务器归档，不能把缺失的历史资源误认为已经随仓库发布。

发布核对：`main` 的首个完整代码提交为 `bfc154f3ba271da5e53b2ac32029ab37d2c0680c`，远程树与本地暂存树一致；独立导出安装、43 项测试和 100 个初态/动作检查通过。推送核对记录保存在原服务器 `outputs/experiments/smoke/repository-reproduction/20261022-191512-repository-reproduction/publication.json`。
