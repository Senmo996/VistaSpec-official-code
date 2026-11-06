# 实验产物索引

**HiViS正式历史对照已完成（2026-10-30 01:21）**：[固定100题正式结果](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/summary.json)退出0，28404/28404响应、18936/18936方法间对照通过；12个模型worker及4个卡组均正常退出，无重试。原Gemma成功100题对应Qwen源轨迹仍为28成功/72失败，两种历史条件和全部方法完整保留；ScienceQA100也已完成。[完成核验](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/completion-verification.json)核对原始测量、配对输出及汇总。


公开 Git clone 仅包含此索引说明，历史结果、日志、数据、缓存和临时文件保留在原服务器。下列历史产物链接需要本地归档；新复现运行由 [可移植入口](../docs/research/cross-server-reproduction.md) 创建并追加到本地索引。

本目录用于归档实验结果及其日志、状态和汇总入口。组织规则见 [AGENTS.md](../AGENTS.md)，项目文档入口见 [文档索引](../docs/README.md)。

**日志清理（2026-10-28）**：已授权删除527个过期控制台日志；[清理清单与核验](logs/index/20261028-194447-obsolete-log-cleanup/README.md)。退出状态、原始轨迹、正式结果和当前运行日志保留。

现有子目录：[experiments](experiments/README.md) 保存独立运行，[logs](logs/README.md) 保存日志与退出状态，[data](data/README.md) 保存可复用数据与派生请求，[cache](cache/README.md) 保存可再生工具缓存，[tmp](tmp/README.md) 隔离单次运行临时文件。新增运行按类型和主题归档；运行状态以日志、进程及退出状态共同判断。

## Formal

- balrog-agent / `20261022-185417-balrog-gemma-8192`：已重新启动，100题×3方法，五类交叉、64轮/8192 token/temp0/rep1.0/GPU3；[目录](experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/README.md)、[实时状态](experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/live.json)、[汇总](experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/summary.json)、[启动日志](logs/eval/formal/20261022-185417-balrog-gemma-8192.20261022-185417-games.launcher.log)、[配置与退出状态路径](experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/run.json)、[重启核对](experiments/formal/balrog-agent/20261022-185417-balrog-gemma-8192/restart-audit.json)。

- balrog-agent / `20261022-155851-balrog-gemma-100-interleaved-64`：用户要求停止，18:50退出130；25条已结束、1条中断，149个响应/123030 token及指标保留。历史配置64轮、2048 token、rep1.0；新8192运行另行归档。 [目录](experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/README.md)、[实时状态](experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/live.json)、[汇总](experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/summary.json)、[启动日志](logs/eval/formal/20261022-155851-balrog-gemma-100-interleaved-64.20261022-155851-games.launcher.log)；[退出状态](logs/eval/formal/20261022-155851-balrog-gemma-100-interleaved-64.20261022-155851-games.status)、[停止核验](experiments/formal/balrog-agent/20261022-155851-balrog-gemma-100-interleaved-64/stop-verification.json)。

- stage1-live-agent / `20261022-145628-stage1-gemma-2048-queryreuse`：2048/temp0/rep1.08运行已于15:01:44按用户要求停止，退出130，完成0/1200；[目录](experiments/formal/stage1-live-agent/20261022-145628-stage1-gemma-2048-queryreuse/README.md)、[配置复核](experiments/formal/stage1-live-agent/20261022-145628-stage1-gemma-2048-queryreuse/startup-config-audit.json)、[进度](experiments/formal/stage1-live-agent/20261022-145628-stage1-gemma-2048-queryreuse/summary.json)、[启动日志](logs/eval/formal/20261022-145628-stage1-gemma-2048-queryreuse.20261022-145831-30035.launcher.log)。

- stage1-live-agent / `20261022-135348-stage1-gemma-rep108`：按用户要求于14:23停止，exit130；首题第三轮8192循环，第二题中断，已有输出及指标保留；[目录](experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/README.md)、[汇总](experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/summary.json)、[启动日志](logs/eval/formal/20261022-135348-stage1-gemma-rep108.20261022-135554-28609.launcher.log)、[启动状态](experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/launches/20261022-135554-28609.json)、[启动观察](experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/startup-verification.json)、[准备记录](experiments/formal/stage1-live-agent/20261022-135348-stage1-gemma-rep108/preparation.json)。

- stage1-live-agent / `20261022-110048-stage1-gemma-200-8192`：用户暂停、重复输出已在开发集定位，exit=130；[目录](experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/README.md)、[运行](experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/run.json)、[汇总](experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/summary.json)、[日志](logs/eval/formal/20261022-110048-stage1-gemma-200-8192.20261022-110311-22839.launcher.log)、[启动状态](experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/launches/20261022-110311-22839.json)、[启动验收](experiments/formal/stage1-live-agent/20261022-110048-stage1-gemma-200-8192/startup-verification.json)。

- stage1-live-agent / `20261022-102922-stage1-gemma-200-interlv-first`：interrupted（见运行记录），exit=130；[目录](experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/README.md)、[运行](experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/run.json)、[汇总](experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/summary.json)、[日志](logs/eval/formal/20261022-102922-stage1-gemma-200-interlv-first.20261022-103152-1167.launcher.log)、[状态](logs/eval/formal/20261022-102922-stage1-gemma-200-interlv-first.20261022-103152-1167.status)、[启动状态](experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/launches/20261022-103152-1167.json)、[启动验收](experiments/formal/stage1-live-agent/20261022-102922-stage1-gemma-200-interlv-first/startup-verification.json)。

- stage1-live-agent / `20261022-030353-stage1-gemma-setup-normalized`：interrupted（见运行记录），exit=130；[目录](experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/README.md)、[运行](experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/run.json)、[汇总](experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/summary.json)、[日志](logs/eval/formal/20261022-030353-stage1-gemma-setup-normalized.20261022-030611-11902.launcher.log)、[状态](logs/eval/formal/20261022-030353-stage1-gemma-setup-normalized.20261022-030611-11902.status)、[启动状态](experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/launches/20261022-030611-11902.json)、[启动验收](experiments/formal/stage1-live-agent/20261022-030353-stage1-gemma-setup-normalized/startup-verification.json)。

- stage1-live-agent / `20261022-024608-stage1-gemma-live-agent`：diagnosis_required，exit=1；[目录](experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/README.md)、[运行](experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/run.json)、[汇总](experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/summary.json)、[日志](logs/eval/formal/20261022-024608-stage1-gemma-live-agent.20261022-024830-934.launcher.log)、[状态](logs/eval/formal/20261022-024608-stage1-gemma-live-agent.20261022-024830-934.status)、[启动状态](experiments/formal/stage1-live-agent/20261022-024608-stage1-gemma-live-agent/launches/20261022-024830-934.json)。

正式矩阵已建立；当前状态见下方运行汇总和启动记录。

## Smoke










































**误触发（2026-10-30 10:37）**：整理 `scripts/` 目录时用 `--help` 逐个检查入口，以下5个不解析参数的脚本被实际执行，产生对应 smoke 记录；它们不是有意的检查，不作为任何验收证据。`repair_reproduction_sources` 曾将 `third_party/Minigrid-BALROG` 移入其 tmp 目录并按固定提交重建；原检出（同一提交，含 `minigrid.egg-info`）已于10:41放回原位，误建副本保留在 [tmp目录](tmp/smoke/20261030-103742-reproduction-source-checkout-rebuild-31c26c0b/README.md) 的 `minigrid-accidental-rebuild/`。`check_paired_placement` 实际在两张GPU上运行了2项放置测试（约16秒）；其余为已满足的资源检查或立即失败。

- reproduction-bootstrap / `20261030-103742-reproduction-source-checkout-rebuild-31c26c0b`: source-checkout-rebuild, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-source-checkout-rebuild-31c26c0b/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-source-checkout-rebuild-31c26c0b/summary.json), [log](logs/other/smoke/20261030-103742-reproduction-source-checkout-rebuild-31c26c0b.20261030-103742-ba8c2894.launcher.log), [status](logs/other/smoke/20261030-103742-reproduction-source-checkout-rebuild-31c26c0b.20261030-103742-ba8c2894.status).

- reproduction-bootstrap / `20261030-103742-reproduction-host-tools-4afc4670`: host-tools, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-host-tools-4afc4670/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-host-tools-4afc4670/summary.json), [log](logs/other/smoke/20261030-103742-reproduction-host-tools-4afc4670.20261030-103742-076a5be4.launcher.log), [status](logs/other/smoke/20261030-103742-reproduction-host-tools-4afc4670.20261030-103742-076a5be4.status).

- reproduction-bootstrap / `20261030-103742-reproduction-paired-cpu-unit-checks-dce65b04`: paired-cpu-unit-checks, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-paired-cpu-unit-checks-dce65b04/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261030-103742-reproduction-paired-cpu-unit-checks-dce65b04/summary.json), [log](logs/other/smoke/20261030-103742-reproduction-paired-cpu-unit-checks-dce65b04.20261030-103742-a1ffac28.launcher.log), [status](logs/other/smoke/20261030-103742-reproduction-paired-cpu-unit-checks-dce65b04.20261030-103742-a1ffac28.status).

- reproduction-bootstrap / `20261030-103717-reproduction-cuda-wheel-cache-cf74c2c1`: cuda-wheel-cache, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261030-103717-reproduction-cuda-wheel-cache-cf74c2c1/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261030-103717-reproduction-cuda-wheel-cache-cf74c2c1/summary.json), [log](logs/other/smoke/20261030-103717-reproduction-cuda-wheel-cache-cf74c2c1.20261030-103717-6b15fdbf.launcher.log), [status](logs/other/smoke/20261030-103717-reproduction-cuda-wheel-cache-cf74c2c1.20261030-103717-6b15fdbf.status).

- reproduction-bootstrap / `20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e/summary.json), [log](logs/other/smoke/20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e.20261024-192206-004a4e17.launcher.log), [status](logs/other/smoke/20261024-192206-reproduction-paired-cpu-unit-checks-a547da3e.20261024-192206-004a4e17.status).

- reproduction-bootstrap / `20261023-112428-reproduction-official-sampling-config-check-de22a5f8`: official-sampling-config-check, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-official-sampling-config-check-de22a5f8/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-official-sampling-config-check-de22a5f8/summary.json), [log](logs/other/smoke/20261023-112428-reproduction-official-sampling-config-check-de22a5f8.20261023-112428-b4e8af75.launcher.log), [status](logs/other/smoke/20261023-112428-reproduction-official-sampling-config-check-de22a5f8.20261023-112428-b4e8af75.status).

- reproduction-bootstrap / `20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c/summary.json), [log](logs/other/smoke/20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c.20261023-112428-561a050e.launcher.log), [status](logs/other/smoke/20261023-112428-reproduction-paired-cpu-unit-checks-58bf058c.20261023-112428-561a050e.status).

- reproduction-bootstrap / `20261023-112144-reproduction-official-sampling-environment-check-6ea77249`: official-sampling-environment-check, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-112144-reproduction-official-sampling-environment-check-6ea77249/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-112144-reproduction-official-sampling-environment-check-6ea77249/summary.json), [log](logs/other/smoke/20261023-112144-reproduction-official-sampling-environment-check-6ea77249.20261023-112144-dcfa2d51.launcher.log), [status](logs/other/smoke/20261023-112144-reproduction-official-sampling-environment-check-6ea77249.20261023-112144-dcfa2d51.status).

- reproduction-bootstrap / `20261023-112108-reproduction-paired-cpu-unit-checks-60438fbc`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-112108-reproduction-paired-cpu-unit-checks-60438fbc/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-112108-reproduction-paired-cpu-unit-checks-60438fbc/summary.json), [log](logs/other/smoke/20261023-112108-reproduction-paired-cpu-unit-checks-60438fbc.20261023-112108-203a80ec.launcher.log), [status](logs/other/smoke/20261023-112108-reproduction-paired-cpu-unit-checks-60438fbc.20261023-112108-203a80ec.status).

- reproduction-bootstrap / `20261023-111827-reproduction-paired-cpu-unit-checks-fcd1fe0b`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-111827-reproduction-paired-cpu-unit-checks-fcd1fe0b/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-111827-reproduction-paired-cpu-unit-checks-fcd1fe0b/summary.json), [log](logs/other/smoke/20261023-111827-reproduction-paired-cpu-unit-checks-fcd1fe0b.20261023-111827-ecfa558b.launcher.log), [status](logs/other/smoke/20261023-111827-reproduction-paired-cpu-unit-checks-fcd1fe0b.20261023-111827-ecfa558b.status).

- reproduction-bootstrap / `20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d/summary.json), [log](logs/other/smoke/20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d.20261023-104228-27822492.launcher.log), [status](logs/other/smoke/20261023-104228-reproduction-paired-cpu-unit-checks-36132b9d.20261023-104228-27822492.status).

- reproduction-bootstrap / `20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b/summary.json), [log](logs/other/smoke/20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b.20261023-100309-ca96d030.launcher.log), [status](logs/other/smoke/20261023-100309-reproduction-paired-cpu-unit-checks-ca72328b.20261023-100309-ca96d030.status).

- reproduction-bootstrap / `20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45/summary.json), [log](logs/other/smoke/20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45.20261023-100141-011ac5bf.launcher.log), [status](logs/other/smoke/20261023-100141-reproduction-paired-cpu-unit-checks-e2c45d45.20261023-100141-011ac5bf.status).

- reproduction-bootstrap / `20261023-100117-reproduction-paired-cpu-unit-checks-af396a30`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-100117-reproduction-paired-cpu-unit-checks-af396a30/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-100117-reproduction-paired-cpu-unit-checks-af396a30/summary.json), [log](logs/other/smoke/20261023-100117-reproduction-paired-cpu-unit-checks-af396a30.20261023-100117-0749d255.launcher.log), [status](logs/other/smoke/20261023-100117-reproduction-paired-cpu-unit-checks-af396a30.20261023-100117-0749d255.status).

- reproduction-bootstrap / `20261023-095344-reproduction-paired-cpu-unit-checks-dbdd3a20`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-095344-reproduction-paired-cpu-unit-checks-dbdd3a20/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-095344-reproduction-paired-cpu-unit-checks-dbdd3a20/summary.json), [log](logs/other/smoke/20261023-095344-reproduction-paired-cpu-unit-checks-dbdd3a20.20261023-095344-11883c18.launcher.log), [status](logs/other/smoke/20261023-095344-reproduction-paired-cpu-unit-checks-dbdd3a20.20261023-095344-11883c18.status).

- reproduction-bootstrap / `20261023-001124-reproduction-paired-cpu-unit-checks-2ace52d8`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261023-001124-reproduction-paired-cpu-unit-checks-2ace52d8/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261023-001124-reproduction-paired-cpu-unit-checks-2ace52d8/summary.json), [log](logs/other/smoke/20261023-001124-reproduction-paired-cpu-unit-checks-2ace52d8.20261023-001124-bef2a6f6.launcher.log), [status](logs/other/smoke/20261023-001124-reproduction-paired-cpu-unit-checks-2ace52d8.20261023-001124-bef2a6f6.status).

- reproduction-bootstrap / `20261022-231630-reproduction-parallel-model-download-507031dc`: parallel-model-download, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-231630-reproduction-parallel-model-download-507031dc/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-231630-reproduction-parallel-model-download-507031dc/summary.json), [log](logs/other/smoke/20261022-231630-reproduction-parallel-model-download-507031dc.20261022-231630-f61f53c7.launcher.log), [status](logs/other/smoke/20261022-231630-reproduction-parallel-model-download-507031dc.20261022-231630-f61f53c7.status).

- reproduction-bootstrap / `20261022-234113-reproduction-paired-cpu-unit-checks-cd19fe0b`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-234113-reproduction-paired-cpu-unit-checks-cd19fe0b/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-234113-reproduction-paired-cpu-unit-checks-cd19fe0b/summary.json), [log](logs/other/smoke/20261022-234113-reproduction-paired-cpu-unit-checks-cd19fe0b.20261022-234113-f2ab8fc3.launcher.log), [status](logs/other/smoke/20261022-234113-reproduction-paired-cpu-unit-checks-cd19fe0b.20261022-234113-f2ab8fc3.status).

- reproduction-bootstrap / `20261022-233738-reproduction-download-io-yield-0961a241`: download-io-yield, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-233738-reproduction-download-io-yield-0961a241/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-233738-reproduction-download-io-yield-0961a241/summary.json), [log](logs/other/smoke/20261022-233738-reproduction-download-io-yield-0961a241.20261022-233738-ba5d819d.launcher.log), [status](logs/other/smoke/20261022-233738-reproduction-download-io-yield-0961a241.20261022-233738-ba5d819d.status).

- reproduction-bootstrap / `20261022-233056-reproduction-environments-28bb8b49`: environments, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-233056-reproduction-environments-28bb8b49/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-233056-reproduction-environments-28bb8b49/summary.json), [log](logs/other/smoke/20261022-233056-reproduction-environments-28bb8b49.20261022-233056-34499a7e.launcher.log), [status](logs/other/smoke/20261022-233056-reproduction-environments-28bb8b49.20261022-233056-34499a7e.status).

- reproduction-bootstrap / `20261022-231029-reproduction-environments-4ceeea90`: environments, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-231029-reproduction-environments-4ceeea90/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-231029-reproduction-environments-4ceeea90/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-231029-reproduction-environments-4ceeea90.20261022-231029-8071d8f8.status).

- reproduction-bootstrap / `20261022-231853-reproduction-paired-cpu-unit-checks-8b849e6e`: paired-cpu-unit-checks, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-231853-reproduction-paired-cpu-unit-checks-8b849e6e/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-231853-reproduction-paired-cpu-unit-checks-8b849e6e/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-231853-reproduction-paired-cpu-unit-checks-8b849e6e.20261022-231853-366b2f2a.status).

- reproduction-bootstrap / `20261022-223233-reproduction-parallel-model-download-811bc7a3`: parallel-model-download, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-223233-reproduction-parallel-model-download-811bc7a3/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223233-reproduction-parallel-model-download-811bc7a3/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-223233-reproduction-parallel-model-download-811bc7a3.20261022-223233-8955c38c.status).

- reproduction-bootstrap / `20261022-224310-reproduction-environments-e87d834e`: environments, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-224310-reproduction-environments-e87d834e/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-224310-reproduction-environments-e87d834e/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-224310-reproduction-environments-e87d834e.20261022-224310-98329b17.status).

- reproduction-bootstrap / `20261022-230720-reproduction-cuda-wheel-cache-b32d88d7`: cuda-wheel-cache, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-230720-reproduction-cuda-wheel-cache-b32d88d7/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-230720-reproduction-cuda-wheel-cache-b32d88d7/summary.json), [log](logs/other/smoke/20261022-230720-reproduction-cuda-wheel-cache-b32d88d7.20261022-230720-71a4bf89.launcher.log), [status](logs/other/smoke/20261022-230720-reproduction-cuda-wheel-cache-b32d88d7.20261022-230720-71a4bf89.status).

- reproduction-bootstrap / `20261022-230629-reproduction-game-system-libraries-e7c9e931`: game-system-libraries, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-230629-reproduction-game-system-libraries-e7c9e931/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-230629-reproduction-game-system-libraries-e7c9e931/summary.json), [log](logs/other/smoke/20261022-230629-reproduction-game-system-libraries-e7c9e931.20261022-230629-b67139c2.launcher.log), [status](logs/other/smoke/20261022-230629-reproduction-game-system-libraries-e7c9e931.20261022-230629-b67139c2.status).

- reproduction-bootstrap / `20261022-230016-reproduction-environments-0415d3b1`: environments, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-230016-reproduction-environments-0415d3b1/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-230016-reproduction-environments-0415d3b1/summary.json), [log](logs/other/smoke/20261022-230016-reproduction-environments-0415d3b1.20261022-230016-520947bb.launcher.log), [status](logs/other/smoke/20261022-230016-reproduction-environments-0415d3b1.20261022-230016-520947bb.status).

- reproduction-bootstrap / `20261022-225256-reproduction-source-checkout-rebuild-49a1955a`: source-checkout-rebuild, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-225256-reproduction-source-checkout-rebuild-49a1955a/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-225256-reproduction-source-checkout-rebuild-49a1955a/summary.json), [log](logs/other/smoke/20261022-225256-reproduction-source-checkout-rebuild-49a1955a.20261022-225256-bc28ac7b.launcher.log), [status](logs/other/smoke/20261022-225256-reproduction-source-checkout-rebuild-49a1955a.20261022-225256-bc28ac7b.status).

- reproduction-bootstrap / `20261022-224719-reproduction-source-checkout-repair-964fc3ae`: source-checkout-repair, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-224719-reproduction-source-checkout-repair-964fc3ae/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-224719-reproduction-source-checkout-repair-964fc3ae/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-224719-reproduction-source-checkout-repair-964fc3ae.20261022-224719-9e1e06c1.status).

- reproduction-bootstrap / `20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406`: paired-cpu-unit-checks, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406/summary.json), [log](logs/other/smoke/20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406.20261022-224555-39d6aaa2.launcher.log), [status](logs/other/smoke/20261022-224555-reproduction-paired-cpu-unit-checks-28ee1406.20261022-224555-39d6aaa2.status).

- reproduction-bootstrap / `20261022-224412-reproduction-source-checkout-repair-c7fe4006`: source-checkout-repair, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-224412-reproduction-source-checkout-repair-c7fe4006/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-224412-reproduction-source-checkout-repair-c7fe4006/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-224412-reproduction-source-checkout-repair-c7fe4006.20261022-224412-82cbc3e4.status).

- reproduction-bootstrap / `20261022-223952-reproduction-host-tools-a5ce2e38`: host-tools, exit=0; [run](experiments/smoke/reproduction-bootstrap/20261022-223952-reproduction-host-tools-a5ce2e38/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223952-reproduction-host-tools-a5ce2e38/summary.json), [log](logs/other/smoke/20261022-223952-reproduction-host-tools-a5ce2e38.20261022-223952-4c66bb3b.launcher.log), [status](logs/other/smoke/20261022-223952-reproduction-host-tools-a5ce2e38.20261022-223952-4c66bb3b.status).

- reproduction-bootstrap / `20261022-223304-reproduction-source-checkout-repair-2b796ae4`: source-checkout-repair, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-223304-reproduction-source-checkout-repair-2b796ae4/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223304-reproduction-source-checkout-repair-2b796ae4/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-223304-reproduction-source-checkout-repair-2b796ae4.20261022-223304-357234da.status).

- reproduction-bootstrap / `20261022-223952-reproduction-environments-80071544`: environments, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-223952-reproduction-environments-80071544/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223952-reproduction-environments-80071544/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-223952-reproduction-environments-80071544.20261022-223952-d7aebc5d.status).

- reproduction-bootstrap / `20261022-223544-reproduction-environments-35814cfa`: environments, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-223544-reproduction-environments-35814cfa/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223544-reproduction-environments-35814cfa/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-223544-reproduction-environments-35814cfa.20261022-223544-4da9b5e6.status).

- reproduction-bootstrap / `20261022-222850-reproduction-host-tools-c572d1a1`: host-tools, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-222850-reproduction-host-tools-c572d1a1/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-222850-reproduction-host-tools-c572d1a1/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-222850-reproduction-host-tools-c572d1a1.20261022-222850-d2033305.status).

- reproduction-bootstrap / `20261022-222040-reproduction-parallel-model-download-87851735`: parallel-model-download, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-222040-reproduction-parallel-model-download-87851735/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-222040-reproduction-parallel-model-download-87851735/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-222040-reproduction-parallel-model-download-87851735.20261022-222040-ac616ba4.status).

- reproduction-bootstrap / `20261022-223037-reproduction-source-checkout-repair-3b0979ba`: source-checkout-repair, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-223037-reproduction-source-checkout-repair-3b0979ba/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-223037-reproduction-source-checkout-repair-3b0979ba/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-223037-reproduction-source-checkout-repair-3b0979ba.20261022-223037-7ee1d1da.status).

- reproduction-bootstrap / `20261022-222934-reproduction-environments-0799d5b1`: environments, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-222934-reproduction-environments-0799d5b1/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-222934-reproduction-environments-0799d5b1/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-222934-reproduction-environments-0799d5b1.20261022-222934-21fd9ec9.status).

- reproduction-bootstrap / `20261022-221832-reproduction-host-tools-3546bcfd`: host-tools, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-221832-reproduction-host-tools-3546bcfd/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-221832-reproduction-host-tools-3546bcfd/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-221832-reproduction-host-tools-3546bcfd.20261022-221832-0728fb99.status).

- reproduction-bootstrap / `20261022-221742-reproduction-sources-df88bb61`: sources, exit=1; [run](experiments/smoke/reproduction-bootstrap/20261022-221742-reproduction-sources-df88bb61/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-221742-reproduction-sources-df88bb61/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-221742-reproduction-sources-df88bb61.20261022-221742-942f823e.status).

- balrog-agent / `20261022-155742-balrog-formal-controller-cpu`：测试模块路径错误，退出1；后续更正记录单独归档；[记录](experiments/smoke/balrog-agent/20261022-155742-balrog-formal-controller-cpu/README.md)、[日志](logs/eval/smoke/20261022-155742-balrog-formal-controller-cpu.20261022-155742-cpu.launcher.log)、[状态](logs/eval/smoke/20261022-155742-balrog-formal-controller-cpu.20261022-155742-cpu.status)。

- balrog-agent / `20261022-155754-balrog-formal-controller-cpu`：16项CPU检查通过，0模型/GPU调用；[记录](experiments/smoke/balrog-agent/20261022-155754-balrog-formal-controller-cpu/README.md)、[日志](logs/eval/smoke/20261022-155754-balrog-formal-controller-cpu.20261022-155754-cpu.launcher.log)、[状态](logs/eval/smoke/20261022-155754-balrog-formal-controller-cpu.20261022-155754-cpu.status)。

- environment-setup / `20261022-154011-balrog-easy-games-setup`：[基础游戏部署](experiments/smoke/environment-setup/20261022-154011-balrog-easy-games-setup/README.md)，已部署6种任务（5主选+Crafter备用），12步CPU动作/0模型请求；[最终检查日志](logs/other/smoke/20261022-154011-balrog-easy-games-setup.20261022-154419-legacy-isolation.launcher.log)、[最终状态](logs/other/smoke/20261022-154011-balrog-easy-games-setup.20261022-154419-legacy-isolation.status)；[源码日志](logs/other/smoke/20261022-154011-balrog-easy-games-setup.20261022-154011-sources.launcher.log)、[状态](logs/other/smoke/20261022-154011-balrog-easy-games-setup.20261022-154011-sources.status)。

- environment-setup / `20261022-150737-balrog-sglang-setup`：[环境准备](experiments/smoke/environment-setup/20261022-150737-balrog-sglang-setup/README.md)，依赖安装退出0，Crafter离线检查通过，SGLang GPU验收暂缓；[日志](logs/other/smoke/20261022-150737-balrog-sglang-setup.20261022-150928-ensurepip-fixed.launcher.log)、[状态](logs/other/smoke/20261022-150737-balrog-sglang-setup.20261022-150928-ensurepip-fixed.status)。

- smoke / balrog-agent / `20261022-151415-gemma-sglang-crafter-ar`：[AR接入验收](experiments/smoke/balrog-agent/20261022-151415-gemma-sglang-crafter-ar/README.md)，按用户要求暂缓，尚未启动GPU服务。

- balrog-agent / `20261022-152722-crafter-action-parser`：[Crafter动作解析修复验收](experiments/smoke/balrog-agent/20261022-152722-crafter-action-parser/README.md)：已正常退出0，5轮/2715 token，收到停止指令前已结束；[日志](logs/eval/smoke/20261022-152722-crafter-action-parser.20261022-152722-ar.launcher.log)、[状态](logs/eval/smoke/20261022-152722-crafter-action-parser.20261022-152722-ar.status)。

- balrog-agent / `20261022-152240-gemma-crafter-native-ar`：[独立Crafter AR](experiments/smoke/balrog-agent/20261022-152240-gemma-crafter-native-ar/README.md)，因动作格式诊断在3个完整worker响应后停止，2686 token已保留；[日志](logs/eval/smoke/20261022-152240-gemma-crafter-native-ar.20261022-152240-ar.launcher.log)、[状态](logs/eval/smoke/20261022-152240-gemma-crafter-native-ar.20261022-152240-ar.status)。

- interlv-agent / [20261022-143603-gemma-tool-boundary-live](experiments/smoke/interlv-agent/20261022-143603-gemma-tool-boundary-live/README.md)：真实回归通过执行防护：2次相同调用仅1次检索，3轮3497 token指标完整；[日志](logs/eval/smoke/20261022-143603-gemma-tool-boundary-live.20261022-143603-live.launcher.log)、[状态](logs/eval/smoke/20261022-143603-gemma-tool-boundary-live.20261022-143603-live.status)。

- smoke [20261022-143742-gemma-tool-boundary-replay](experiments/smoke/decode-consistency/20261022-143742-gemma-tool-boundary-replay/README.md)：四路径图片边界回放通过：12响应、9组逐token一致；[日志](logs/eval/smoke/20261022-143742-gemma-tool-boundary-replay.20261022-143742-replay.launcher.log)、[状态](logs/eval/smoke/20261022-143742-gemma-tool-boundary-replay.20261022-143742-replay.status)。

- smoke / decode-consistency / [20261022-134643-gemma-greedy-penalty-replay](experiments/smoke/decode-consistency/20261022-134643-gemma-greedy-penalty-replay/README.md)：贪心重复惩罚四路径通过：8响应、6/6对照，exit0；[日志](logs/eval/smoke/20261022-134643-gemma-greedy-penalty-replay.20261022-134643-replay.launcher.log)、[状态](logs/eval/smoke/20261022-134643-gemma-greedy-penalty-replay.20261022-134643-replay.status)。

- formal-controller-tests / `20261022-102116-agent-budget-policy`：not_run_user_cancelled，exit=None；[目录](experiments/smoke/formal-controller-tests/20261022-102116-agent-budget-policy/README.md)、[运行](experiments/smoke/formal-controller-tests/20261022-102116-agent-budget-policy/run.json)、[汇总](experiments/smoke/formal-controller-tests/20261022-102116-agent-budget-policy/summary.json)。

- swe-oci-environments / `20261022-025927-swe-official-setup-checkout`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-025927-swe-official-setup-checkout/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-025927-swe-official-setup-checkout/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-025927-swe-official-setup-checkout/summary.json)、[日志](logs/other/smoke/20261022-025927-swe-official-setup-checkout.20261022-025927-cpu.launcher.log)、[状态](logs/other/smoke/20261022-025927-swe-official-setup-checkout.20261022-025927-cpu.status)。

- decode-consistency / `20261022-023053-gemma-idle-cleanup-replay`：passed，exit=0；[目录](experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/README.md)、[运行](experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261022-023053-gemma-idle-cleanup-replay/summary.json)、[日志](logs/eval/smoke/20261022-023053-gemma-idle-cleanup-replay.20261022-023053-cleanup.launcher.log)、[状态](logs/eval/smoke/20261022-023053-gemma-idle-cleanup-replay.20261022-023053-cleanup.status)。

- stage1-live-agent / `20261022-015550-stage1-bounded-controller-gate`：traversed，exit=0；[目录](experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/README.md)、[运行](experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/run.json)、[汇总](experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/summary.json)、[日志](logs/eval/smoke/20261022-015550-stage1-bounded-controller-gate.20261022-015814-26424.launcher.log)、[状态](logs/eval/smoke/20261022-015550-stage1-bounded-controller-gate.20261022-015814-26424.status)、[启动状态](experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/launches/20261022-015814-26424.json)、[验收](experiments/smoke/stage1-live-agent/20261022-015550-stage1-bounded-controller-gate/acceptance.json)。

- stage1-live-agent / `20261022-010714-stage1-development-controller-gate`：interrupted（见运行记录），exit=130；[目录](experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/README.md)、[运行](experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/run.json)、[汇总](experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/summary.json)、[日志](logs/eval/smoke/20261022-010714-stage1-development-controller-gate.20261022-011623-1663.launcher.log)、[状态](logs/eval/smoke/20261022-010714-stage1-development-controller-gate.20261022-011623-1663.status)、[启动状态](experiments/smoke/stage1-live-agent/20261022-010714-stage1-development-controller-gate/launches/20261022-011623-1663.json)。
- formal-tools / `20261022-011012-interlv-retriever-offload-gpu`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/README.md)、[运行](experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/run.json)、[汇总](experiments/smoke/formal-tools/20261022-011012-interlv-retriever-offload-gpu/summary.json)、[日志](logs/eval/smoke/20261022-011012-interlv-retriever-offload-gpu.20261022-011012-gpu.launcher.log)、[状态](logs/eval/smoke/20261022-011012-interlv-retriever-offload-gpu.20261022-011012-gpu.status)。

- swe-oci-environments / `20261022-010439-swe-official-sandbox-identity`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/summary.json)、[日志](logs/other/smoke/20261022-010439-swe-official-sandbox-identity.20261022-010439-cpu.launcher.log)、[状态](logs/other/smoke/20261022-010439-swe-official-sandbox-identity.20261022-010439-cpu.status)。
- swe-oci-environments / `20261022-010114-swe-official-sandbox-identity`：failed，exit=1；[目录](experiments/smoke/swe-oci-environments/20261022-010114-swe-official-sandbox-identity/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-010114-swe-official-sandbox-identity/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-010114-swe-official-sandbox-identity/summary.json)、[日志](logs/other/smoke/20261022-010114-swe-official-sandbox-identity.20261022-010114-cpu.launcher.log)、[状态](logs/other/smoke/20261022-010114-swe-official-sandbox-identity.20261022-010114-cpu.launcher.status)。
- swe-oci-environments / `20261022-005904-swe-official-sandbox-identity`：failed，exit=1；[目录](experiments/smoke/swe-oci-environments/20261022-005904-swe-official-sandbox-identity/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-005904-swe-official-sandbox-identity/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-005904-swe-official-sandbox-identity/summary.json)、[日志](logs/other/smoke/20261022-005904-swe-official-sandbox-identity.20261022-005904-cpu.launcher.log)、[状态](logs/other/smoke/20261022-005904-swe-official-sandbox-identity.20261022-005904-cpu.launcher.status)。
- stage1-formal-data / `20261022-005808-stage1-development-gate-inputs`：passed，exit=0；[目录](experiments/smoke/stage1-formal-data/20261022-005808-stage1-development-gate-inputs/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-005808-stage1-development-gate-inputs/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-005808-stage1-development-gate-inputs/summary.json)、[日志](logs/data/smoke/20261022-005808-stage1-development-gate-inputs.20261022-005808-cpu.launcher.log)、[状态](logs/data/smoke/20261022-005808-stage1-development-gate-inputs.20261022-005808-cpu.launcher.status)。
- formal-tools / `20261022-010524-formal-tools-retriever-offload`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-010524-formal-tools-retriever-offload/README.md)、[运行](experiments/smoke/formal-tools/20261022-010524-formal-tools-retriever-offload/run.json)、[汇总](experiments/smoke/formal-tools/20261022-010524-formal-tools-retriever-offload/summary.json)。
- formal-tools / `20261022-010255-formal-tools-setup-commit`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-010255-formal-tools-setup-commit/README.md)、[运行](experiments/smoke/formal-tools/20261022-010255-formal-tools-setup-commit/run.json)、[汇总](experiments/smoke/formal-tools/20261022-010255-formal-tools-setup-commit/summary.json)。
- formal-tools / `20261022-010156-formal-tools-resume-events`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-010156-formal-tools-resume-events/README.md)、[运行](experiments/smoke/formal-tools/20261022-010156-formal-tools-resume-events/run.json)、[汇总](experiments/smoke/formal-tools/20261022-010156-formal-tools-resume-events/summary.json)。
- formal-tools / `20261022-010057-formal-tools-adapter-identity`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-010057-formal-tools-adapter-identity/README.md)、[运行](experiments/smoke/formal-tools/20261022-010057-formal-tools-adapter-identity/run.json)、[汇总](experiments/smoke/formal-tools/20261022-010057-formal-tools-adapter-identity/summary.json)。
- formal-tools / `20261022-010010-formal-tools-optional-remote`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-010010-formal-tools-optional-remote/README.md)、[运行](experiments/smoke/formal-tools/20261022-010010-formal-tools-optional-remote/run.json)、[汇总](experiments/smoke/formal-tools/20261022-010010-formal-tools-optional-remote/summary.json)。

- swe-oci-environments / `20261022-005507-swe-oci-prepare-dev-537f4d`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-005507-swe-oci-prepare-dev-537f4d/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-005507-swe-oci-prepare-dev-537f4d/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-005507-swe-oci-prepare-dev-537f4d/summary.json)、[日志](logs/other/smoke/20261022-005507-swe-oci-prepare-dev-537f4d.20261022-005507-795102.launcher.log)、[状态](logs/other/smoke/20261022-005507-swe-oci-prepare-dev-537f4d.20261022-005507-795102.status)。
- swe-oci-environments / `20261022-004921-swe-oci-prepare-dev-de1754`：failed，exit=1；[目录](experiments/smoke/swe-oci-environments/20261022-004921-swe-oci-prepare-dev-de1754/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-004921-swe-oci-prepare-dev-de1754/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-004921-swe-oci-prepare-dev-de1754/summary.json)、[日志](logs/other/smoke/20261022-004921-swe-oci-prepare-dev-de1754.20261022-004921-619466.launcher.log)、[状态](logs/other/smoke/20261022-004921-swe-oci-prepare-dev-de1754.20261022-004921-619466.status)。
- formal-tools / `20261022-005622-formal-tools-review`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-005622-formal-tools-review/README.md)、[运行](experiments/smoke/formal-tools/20261022-005622-formal-tools-review/run.json)、[汇总](experiments/smoke/formal-tools/20261022-005622-formal-tools-review/summary.json)。
- formal-tools / `20261022-005330-formal-tools-offline-validation`：passed，exit=0；[目录](experiments/smoke/formal-tools/20261022-005330-formal-tools-offline-validation/README.md)、[运行](experiments/smoke/formal-tools/20261022-005330-formal-tools-offline-validation/run.json)、[汇总](experiments/smoke/formal-tools/20261022-005330-formal-tools-offline-validation/summary.json)。
- formal-tools / `20261022-004554-formal-tools-unit`：budget_violation_preserved，exit=0；[目录](experiments/smoke/formal-tools/20261022-004554-formal-tools-unit/README.md)、[运行](experiments/smoke/formal-tools/20261022-004554-formal-tools-unit/run.json)、[汇总](experiments/smoke/formal-tools/20261022-004554-formal-tools-unit/summary.json)。
- formal-controller-tests / `20261022-004418-formal-controller-spec-review`：见汇总，exit=0；[目录](experiments/smoke/formal-controller-tests/20261022-004418-formal-controller-spec-review/README.md)、[运行](experiments/smoke/formal-controller-tests/20261022-004418-formal-controller-spec-review/run.json)、[汇总](experiments/smoke/formal-controller-tests/20261022-004418-formal-controller-spec-review/summary.json)、[日志](logs/profile/smoke/20261022-004418-formal-controller-spec-review.20261022-004418-dbed06.launcher.log)。
- formal-controller-tests / `20261022-004239-formal-controller-cpu`：见汇总，exit=0；[目录](experiments/smoke/formal-controller-tests/20261022-004239-formal-controller-cpu/README.md)、[运行](experiments/smoke/formal-controller-tests/20261022-004239-formal-controller-cpu/run.json)、[汇总](experiments/smoke/formal-controller-tests/20261022-004239-formal-controller-cpu/summary.json)、[日志](logs/eval/smoke/20261022-004239-formal-controller-cpu.20261022-004239-2645040.launcher.log)。
- decode-consistency / `20261022-004750-gemma-32k-capacity`：passed，exit=0；[目录](experiments/smoke/decode-consistency/20261022-004750-gemma-32k-capacity/README.md)、[运行](experiments/smoke/decode-consistency/20261022-004750-gemma-32k-capacity/run.json)、[汇总](experiments/smoke/decode-consistency/20261022-004750-gemma-32k-capacity/summary.json)、[日志](logs/eval/smoke/20261022-004750-gemma-32k-capacity.20261022-004750-d9740c.launcher.log)、[状态](logs/eval/smoke/20261022-004750-gemma-32k-capacity.20261022-004750-d9740c.status)。

- swe-oci-environments / `20261022-004118-swe-oci-prepare-dev-33d853`：failed，exit=1；[目录](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-prepare-dev-33d853/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-prepare-dev-33d853/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-prepare-dev-33d853/summary.json)、[日志](logs/other/smoke/20261022-004118-swe-oci-prepare-dev-33d853.20261022-004118-35362b.launcher.log)、[状态](logs/other/smoke/20261022-004118-swe-oci-prepare-dev-33d853.20261022-004118-35362b.status)。
- swe-oci-environments / `20261022-004118-swe-oci-pin-formal-c71658`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-pin-formal-c71658/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-pin-formal-c71658/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-004118-swe-oci-pin-formal-c71658/summary.json)、[日志](logs/other/smoke/20261022-004118-swe-oci-pin-formal-c71658.20261022-004118-30865a.launcher.log)、[状态](logs/other/smoke/20261022-004118-swe-oci-pin-formal-c71658.20261022-004118-30865a.status)。
- swe-oci-environments / `20261022-003457-swe-oci-transport-tag`：passed_with_known_signal_race，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-003457-swe-oci-transport-tag/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-003457-swe-oci-transport-tag/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-003457-swe-oci-transport-tag/summary.json)。
- swe-oci-environments / `20261022-003316-swe-oci-prepare-dev-a7e060`：failed，exit=1；[目录](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-prepare-dev-a7e060/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-prepare-dev-a7e060/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-prepare-dev-a7e060/summary.json)、[日志](logs/other/smoke/20261022-003316-swe-oci-prepare-dev-a7e060.20261022-003316-3e4e5e.launcher.log)、[状态](logs/other/smoke/20261022-003316-swe-oci-prepare-dev-a7e060.20261022-003316-3e4e5e.status)。
- swe-oci-environments / `20261022-003316-swe-oci-pin-formal-af4d4e`：failed，exit=130；[目录](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-pin-formal-af4d4e/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-pin-formal-af4d4e/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-003316-swe-oci-pin-formal-af4d4e/summary.json)、[日志](logs/other/smoke/20261022-003316-swe-oci-pin-formal-af4d4e.20261022-003316-b567e6.launcher.log)、[状态](logs/other/smoke/20261022-003316-swe-oci-pin-formal-af4d4e.20261022-003316-b567e6.status)。
- swe-oci-environments / `20261022-003211-swe-oci-sighup`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-003211-swe-oci-sighup/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-003211-swe-oci-sighup/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-003211-swe-oci-sighup/summary.json)。
- swe-oci-environments / `20261022-002850-swe-oci-metadata-budget`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-002850-swe-oci-metadata-budget/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-002850-swe-oci-metadata-budget/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-002850-swe-oci-metadata-budget/summary.json)、[日志](logs/other/smoke/20261022-002850-swe-oci-metadata-budget.20261022-002840-green.launcher.log)、[状态](logs/other/smoke/20261022-002850-swe-oci-metadata-budget.20261022-002840-green.status)。
- swe-oci-environments / `20261022-002656-swe-oci-review`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-002656-swe-oci-review/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-002656-swe-oci-review/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-002656-swe-oci-review/summary.json)、[日志](logs/other/smoke/20261022-002656-swe-oci-review.20261022-002634-review-final-green.launcher.log)、[状态](logs/other/smoke/20261022-002656-swe-oci-review.20261022-002634-review-final-green.status)。
- swe-oci-environments / `20261022-002304-swe-oci-tools-c3ed7d`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-002304-swe-oci-tools-c3ed7d/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-002304-swe-oci-tools-c3ed7d/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-002304-swe-oci-tools-c3ed7d/summary.json)、[日志](logs/other/smoke/20261022-002304-swe-oci-tools-c3ed7d.20261022-002304-e65099.launcher.log)、[状态](logs/other/smoke/20261022-002304-swe-oci-tools-c3ed7d.20261022-002304-e65099.status)。
- swe-oci-environments / `20261022-001922-swe-oci-unit`：passed，exit=0；[目录](experiments/smoke/swe-oci-environments/20261022-001922-swe-oci-unit/README.md)、[运行](experiments/smoke/swe-oci-environments/20261022-001922-swe-oci-unit/run.json)、[汇总](experiments/smoke/swe-oci-environments/20261022-001922-swe-oci-unit/summary.json)、[日志](logs/other/smoke/20261022-001922-swe-oci-unit.20261022-001922-cli-green.launcher.log)、[状态](logs/other/smoke/20261022-001922-swe-oci-unit.20261022-001922-cli-green.status)。
- stage1-formal-data / `20261022-002948-interlv-readonly-source-integrity`：见汇总，exit=0；[目录](experiments/smoke/stage1-formal-data/20261022-002948-interlv-readonly-source-integrity/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-002948-interlv-readonly-source-integrity/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-002948-interlv-readonly-source-integrity/summary.json)、[日志](logs/data/smoke/20261022-002948-interlv-readonly-source-integrity.20261022-002948-31fd4664.launcher.log)。
- stage1-formal-data / `20261022-002920-interlv-readonly-source-v2`：见汇总，exit=0；[目录](experiments/smoke/stage1-formal-data/20261022-002920-interlv-readonly-source-v2/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-002920-interlv-readonly-source-v2/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-002920-interlv-readonly-source-v2/summary.json)、[日志](logs/data/smoke/20261022-002920-interlv-readonly-source-v2.20261022-002920-8a288947.launcher.log)。
- formal-controller-tests / `20261022-004137-formal-controller-cpu`：见汇总，exit=0；[目录](experiments/smoke/formal-controller-tests/20261022-004137-formal-controller-cpu/README.md)、[运行](experiments/smoke/formal-controller-tests/20261022-004137-formal-controller-cpu/run.json)、[汇总](experiments/smoke/formal-controller-tests/20261022-004137-formal-controller-cpu/summary.json)、[日志](logs/eval/smoke/20261022-004137-formal-controller-cpu.20261022-004137-2638908.launcher.log)。
- decode-consistency / `20261022-004112-gemma-efficient-rollback-replay`：passed，exit=0；[目录](experiments/smoke/decode-consistency/20261022-004112-gemma-efficient-rollback-replay/README.md)、[运行](experiments/smoke/decode-consistency/20261022-004112-gemma-efficient-rollback-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261022-004112-gemma-efficient-rollback-replay/summary.json)、[日志](logs/eval/smoke/20261022-004112-gemma-efficient-rollback-replay.20261022-004112-cc6e49.launcher.log)、[状态](logs/eval/smoke/20261022-004112-gemma-efficient-rollback-replay.20261022-004112-cc6e49.status)。

- [20261022-002750-interlv-agent-gemma-native-tools-ar-0e88a320](experiments/smoke/interlv-agent/20261022-002750-interlv-agent-gemma-native-tools-ar-0e88a320/README.md)：重试组第4次轨迹；状态见运行目录

- stage1-formal-data / `20261022-001427-stage1-formal-data-integrity`：见汇总，exit=0；[目录](experiments/smoke/stage1-formal-data/20261022-001427-stage1-formal-data-integrity/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-001427-stage1-formal-data-integrity/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-001427-stage1-formal-data-integrity/summary.json)、[日志](logs/data/smoke/20261022-001427-stage1-formal-data-integrity.20261022-001427-81b2ea35.launcher.log)。
- stage1-formal-data / `20261022-001408-stage1-formal-data-integrity`：见汇总，exit=1；[目录](experiments/smoke/stage1-formal-data/20261022-001408-stage1-formal-data-integrity/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-001408-stage1-formal-data-integrity/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-001408-stage1-formal-data-integrity/summary.json)、[日志](logs/data/smoke/20261022-001408-stage1-formal-data-integrity.20261022-001408-c12090f7.launcher.log)。
- stage1-formal-data / `20261022-001241-stage1-formal-data-freeze`：见汇总，exit=0；[目录](experiments/smoke/stage1-formal-data/20261022-001241-stage1-formal-data-freeze/README.md)、[运行](experiments/smoke/stage1-formal-data/20261022-001241-stage1-formal-data-freeze/run.json)、[汇总](experiments/smoke/stage1-formal-data/20261022-001241-stage1-formal-data-freeze/summary.json)、[日志](logs/data/smoke/20261022-001241-stage1-formal-data-freeze.20261022-001241-9deb9b82.launcher.log)。

- [20261022-002206-interlv-agent-gemma-native-tools-ar-ef65ed53](experiments/smoke/interlv-agent/20261022-002206-interlv-agent-gemma-native-tools-ar-ef65ed53/README.md)：重试组第3次轨迹；状态见运行目录

- [20261022-001631-interlv-agent-gemma-native-tools-ar-fb9b20ea](experiments/smoke/interlv-agent/20261022-001631-interlv-agent-gemma-native-tools-ar-fb9b20ea/README.md)：重试组第2次轨迹；状态见运行目录

- [20261022-000940-interlv-gemma-timeout-retry-bba4f0df](experiments/smoke/interlv-agent/20261022-000940-interlv-gemma-timeout-retry-bba4f0df/README.md)：120秒请求期限，首次加最多3次整条重试；状态见运行目录

- [20261022-000941-interlv-agent-gemma-native-tools-ar-1945b2ea](experiments/smoke/interlv-agent/20261022-000941-interlv-agent-gemma-native-tools-ar-1945b2ea/README.md)：重试组首次轨迹已结束：前4轮正常，第5次请求120秒超时，exit=1；失败原件保留

### 20261021-233845-gemma-native-tools-validation

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-233845-gemma-native-tools-validation` | [目录](experiments/smoke/decode-consistency/20261021-233845-gemma-native-tools-validation/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-233845-gemma-native-tools-validation/summary.json)；CPU综合核验通过：126项检查源码对应、8响应trace复算、6/6一致；前4轮输入哈希重建相符，第5轮输入合法但无完整响应 | [日志](logs/profile/smoke/20261021-233845-gemma-native-tools-validation.20261021-233845-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-233845-gemma-native-tools-validation.20261021-233845-cpu.status)；exit=0 |

### 20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay` | [目录](experiments/smoke/decode-consistency/20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay/summary.json)；8响应、6/6逐token/停止/输入一致；固定前2条原生工具请求，原轨迹超时保留 | [日志](logs/eval/smoke/20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay.20261021-233758-initial.launcher.log)、[状态](logs/eval/smoke/20261021-233758-gemma-fp32-vision-bf16-decode-matrix-thinking-native-tools-replay.20261021-233758-initial.status)；exit=0 |

### 20261021-232300-gemma-native-trajectory-audit

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-232300-gemma-native-trajectory-audit` | [目录](experiments/smoke/decode-consistency/20261021-232300-gemma-native-trajectory-audit/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-232300-gemma-native-trajectory-audit/summary.json)；CPU核验4条完整响应及1条缺失响应，按轮次固定前2条；原轨迹failed保留 | [日志](logs/profile/smoke/20261021-232300-gemma-native-trajectory-audit.20261021-232300-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-232300-gemma-native-trajectory-audit.20261021-232300-cpu.status)；exit=0 |

### 20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b` | [目录](experiments/smoke/interlv-agent/20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b/README.md)；已结束failed：前4轮均有思考、4次工具成功，0格式错误；第5次请求600秒超时，未重试 | [日志](logs/eval/smoke/20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b.20261021-232118-ad29e78e.launcher.log)、[状态](logs/eval/smoke/20261021-232118-interlv-agent-gemma-native-tools-ar-c8dc4d4b.20261021-232118-ad29e78e.status)；exit=1 |

### 20261021-223427-gemma-thinking-replay-analysis

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-223427-gemma-thinking-replay-analysis` | [运行目录](experiments/smoke/decode-consistency/20261021-223427-gemma-thinking-replay-analysis/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-223427-gemma-thinking-replay-analysis/summary.json)；passed：32响应指标复算、24/24一致及8个原输出匹配；场景收益汇总，非正式性能结论 | [日志](logs/profile/smoke/20261021-223427-gemma-thinking-replay-analysis.20261021-223427-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-223427-gemma-thinking-replay-analysis.20261021-223427-cpu.status)；exit=0 |

### 20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay` | [运行目录](experiments/smoke/decode-consistency/20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay/summary.json)；passed：4路径32响应、24/24一致 | [日志](logs/eval/smoke/20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay.20261021-223205-initial.launcher.log)、[状态](logs/eval/smoke/20261021-223205-gemma-fp32-vision-bf16-decode-matrix-thinking-replay.20261021-223205-initial.status)；exit=0 |

### 20261021-222354-gemma-thinking-agent-input-audit

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-222354-gemma-thinking-agent-input-audit` | [运行目录](experiments/smoke/decode-consistency/20261021-222354-gemma-thinking-agent-input-audit/README.md)；CPU审计通过：两场景非空思考/真实工具反馈已核验，选各前4次请求共8条；原Agent退出1保留 | [日志](logs/profile/smoke/20261021-222354-gemma-thinking-agent-input-audit.20261021-222354-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-222354-gemma-thinking-agent-input-audit.20261021-222354-cpu.status) |

### 20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f` | [运行目录](experiments/smoke/interlv-agent/20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f/README.md)；已结束：7轮正常生成846 token、3次成功检索、3轮新图反馈；4次格式错误，前3次已恢复，末次在轮数上限未恢复 | [日志](logs/eval/smoke/20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f.20261021-222141-bc569df2.launcher.log)、[状态](logs/eval/smoke/20261021-222141-interlv-agent-gemma-thinking-ar-78f2fb8f.20261021-222141-bc569df2.status)；exit=1 |


### 20261021-221325-interlv-agent-gemma-thinking-ar-d753c54f

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-221325-interlv-agent-gemma-thinking-ar-d753c54f` | [运行目录](experiments/smoke/interlv-agent/20261021-221325-interlv-agent-gemma-thinking-ar-d753c54f/README.md)；未启动，因原生动作格式兼容修正而重新冻结；0次GPU调用、未消耗预约 | 日志路径见run.json（待生成）、状态路径见run.json（待生成） |


### 20261021-221323-swe-agent-gemma-ar-230f6ecc

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-221323-swe-agent-gemma-ar-230f6ecc` | [运行目录](experiments/smoke/swe-agent/20261021-221323-swe-agent-gemma-ar-230f6ecc/README.md)；4轮正常生成1194 token、2次工具调用，后2轮原生调用被旧JSON接口拒绝；保留失败，兼容修复另做CPU验证 | [日志](logs/other/smoke/20261021-221323-swe-agent-gemma-ar-230f6ecc.20261021-221323-798c607b.launcher.log)、[状态](logs/other/smoke/20261021-221323-swe-agent-gemma-ar-230f6ecc.20261021-221323-798c607b.status)；exit=1 |


### 20261021-221122-gemma-thinking-template

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-221122-gemma-thinking-template` | [运行目录](experiments/smoke/decode-consistency/20261021-221122-gemma-thinking-template/README.md)；6项真实处理器CPU检查通过：文本、图像、多轮历史的thinking开关 | [日志](logs/profile/smoke/20261021-221122-gemma-thinking-template.20261021-221122-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-221122-gemma-thinking-template.20261021-221122-cpu.status) |


### 当前交付与恢复验收 20261021-212920-interlv-recovery-and-completion-audit

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-212920-interlv-recovery-and-completion-audit` | [运行目录](experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/summary.json)、[交付审计](experiments/smoke/decode-consistency/20261021-212920-interlv-recovery-and-completion-audit/completion-audit.json)；两条既有Agent按用户明确的恢复口径通过，88/88解码一致；0次新生成，旧错误/时间/退出码保留 | [日志](logs/eval/smoke/20261021-212920-interlv-recovery-and-completion-audit.20261021-213016-cpu.launcher.log)、[状态](logs/eval/smoke/20261021-212920-interlv-recovery-and-completion-audit.20261021-213016-cpu.status)；exit=0 |

### 20261021-212841-interlv-stateful-fault-green

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-212841-interlv-stateful-fault-green` | [运行目录](experiments/smoke/interlv-resources/20261021-212841-interlv-stateful-fault-green/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-212841-interlv-stateful-fault-green/summary.json)；passed，69项CPU | [日志](logs/profile/smoke/20261021-212841-interlv-stateful-fault-green.20261021-212841-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-212841-interlv-stateful-fault-green.20261021-212841-cpu.status)；exit=0 |

### 20261021-212603-interlv-stateful-tools-green

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-212603-interlv-stateful-tools-green` | [运行目录](experiments/smoke/interlv-resources/20261021-212603-interlv-stateful-tools-green/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-212603-interlv-stateful-tools-green/summary.json)；passed，65项CPU | [日志](logs/profile/smoke/20261021-212603-interlv-stateful-tools-green.20261021-212603-cpu.launcher.log)、[状态](logs/profile/smoke/20261021-212603-interlv-stateful-tools-green.20261021-212603-cpu.status)；exit=0 |

### 20261021-152647-two-benchmark-coverage-audit

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-152647-two-benchmark-coverage-audit` | [运行目录](experiments/smoke/decode-consistency/20261021-152647-two-benchmark-coverage-audit/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-152647-two-benchmark-coverage-audit/summary.json)；passed，exit=0，88/88一致，110响应/44条SD/2576周期 | [日志](logs/eval/smoke/20261021-152647-two-benchmark-coverage-audit.20261021-152647-initial.launcher.log)、[状态](logs/eval/smoke/20261021-152647-two-benchmark-coverage-audit.20261021-152647-initial.status) |

### 20261021-152403-interlv-additional-scope-green

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-152403-interlv-additional-scope-green` | [运行目录](experiments/smoke/interlv-resources/20261021-152403-interlv-additional-scope-green/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-152403-interlv-additional-scope-green/summary.json)；passed，exit=0，37项CPU | [日志](logs/profile/smoke/20261021-152403-interlv-additional-scope-green.20261021-152403-initial.launcher.log)、[状态](logs/profile/smoke/20261021-152403-interlv-additional-scope-green.20261021-152403-initial.status) |

### InterLV追加轨迹协议 20261021-152149-interlv-additional-green

| RUN_TAG | 结果 | 日志与状态 |
| --- | --- | --- |
| `20261021-152149-interlv-additional-green` | [汇总](experiments/smoke/interlv-resources/20261021-152149-interlv-additional-green/summary.json)、[运行目录](experiments/smoke/interlv-resources/20261021-152149-interlv-additional-green/README.md)；passed，36项 | [日志](logs/profile/smoke/20261021-152149-interlv-additional-green.20261021-152149-initial.launcher.log)、[状态](logs/profile/smoke/20261021-152149-interlv-additional-green.20261021-152149-initial.status) |

### InterLV 七轮请求解码对比

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay` | [运行目录](experiments/smoke/decode-consistency/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay/README.md)；Gemma四路径通过：21/21一致，28响应/14条SD，513周期复核通过 | [日志](logs/eval/smoke/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-151452-initial.launcher.log)、[状态](logs/eval/smoke/20261021-151452-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-151452-initial.status)（exit_code=0） |
| `20261021-150709-qwen-fp32-decode-matrix-replay` | [运行目录](experiments/smoke/decode-consistency/20261021-150709-qwen-fp32-decode-matrix-replay/README.md)；Qwen六路径通过：35/35一致，42响应/14条真实SD，指标与trace已复核 | [日志](logs/eval/smoke/20261021-150709-qwen-fp32-decode-matrix-replay.20261021-150709-initial.launcher.log)、[状态](logs/eval/smoke/20261021-150709-qwen-fp32-decode-matrix-replay.20261021-150709-initial.status)（exit_code=0）；[汇总](experiments/smoke/decode-consistency/20261021-150709-qwen-fp32-decode-matrix-replay/summary.json) |

### InterLV 离线 Agent

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-152528-interlv-agent-qwen-ar-f5dcbb2e` | [运行目录](experiments/smoke/interlv-agent/20261021-152528-interlv-agent-qwen-ar-f5dcbb2e/README.md)；严格失败：7/7解码正常、5次新图反馈/4次后续使用，首轮未发放句柄产生1次工具错误；额度已用尽 | [日志](logs/eval/smoke/20261021-152528-interlv-agent-qwen-ar-f5dcbb2e.20261021-152528-7b9cd7f8.launcher.log)、[状态](logs/eval/smoke/20261021-152528-interlv-agent-qwen-ar-f5dcbb2e.20261021-152528-7b9cd7f8.status)（exit_code=1） |
| `20261021-150233-interlv-agent-qwen-ar-1156421b` | [运行目录](experiments/smoke/interlv-agent/20261021-150233-interlv-agent-qwen-ar-1156421b/README.md)；严格smoke失败：7轮解码正常、3次新图反馈及后续使用，首轮无句柄图像搜索产生1次工具错误；整体失败标签保留 | [日志](logs/eval/smoke/20261021-150233-interlv-agent-qwen-ar-1156421b.20261021-150233-283545e0.launcher.log)；状态路径见run.json |

### InterLV 回放图片配置

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144920-interlv-replay-pixels-verified` | [运行目录](experiments/smoke/decode-consistency/20261021-144920-interlv-replay-pixels-verified/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-144920-interlv-replay-pixels-verified/summary.json)；passed | [日志](logs/profile/smoke/20261021-144920-interlv-replay-pixels-verified.20261021-144920-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144920-interlv-replay-pixels-verified.20261021-144920-initial.status) |

### InterLV 回放图片配置

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144913-interlv-replay-pixels-green` | [运行目录](experiments/smoke/decode-consistency/20261021-144913-interlv-replay-pixels-green/README.md)、[汇总](experiments/smoke/decode-consistency/20261021-144913-interlv-replay-pixels-green/summary.json)；failed | [日志](logs/profile/smoke/20261021-144913-interlv-replay-pixels-green.20261021-144913-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144913-interlv-replay-pixels-green.20261021-144913-initial.status) |

### InterLV 后续批量验证

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144722-interlv-batched-local-index` | [运行目录](experiments/smoke/interlv-resources/20261021-144722-interlv-batched-local-index/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144722-interlv-batched-local-index/summary.json)；failed_launcher_syntax, exit=1 | [日志](logs/profile/smoke/20261021-144722-interlv-batched-local-index.20261021-144722-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144722-interlv-batched-local-index.20261021-144722-initial.status) |
| `20261021-144745-interlv-batched-local-index` | [运行目录](experiments/smoke/interlv-resources/20261021-144745-interlv-batched-local-index/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144745-interlv-batched-local-index/summary.json)；index_built, exit=0 | [日志](logs/profile/smoke/20261021-144745-interlv-batched-local-index.20261021-144745-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144745-interlv-batched-local-index.20261021-144745-initial.status) |

### InterLV 后续批量验证

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144213-interlv-split-bias-batch` | [运行目录](experiments/smoke/interlv-resources/20261021-144213-interlv-split-bias-batch/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144213-interlv-split-bias-batch/summary.json)；passed, exit=0 | [日志](logs/profile/smoke/20261021-144213-interlv-split-bias-batch.20261021-144213-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144213-interlv-split-bias-batch.20261021-144213-initial.status) |
| `20261021-144323-interlv-batch-capacity` | [运行目录](experiments/smoke/interlv-resources/20261021-144323-interlv-batch-capacity/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144323-interlv-batch-capacity/summary.json)；passed, exit=0 | [日志](logs/profile/smoke/20261021-144323-interlv-batch-capacity.20261021-144323-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144323-interlv-batch-capacity.20261021-144323-initial.status) |
| `20261021-144346-interlv-final-batch-check` | [运行目录](experiments/smoke/interlv-resources/20261021-144346-interlv-final-batch-check/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144346-interlv-final-batch-check/summary.json)；failed, exit=1 | [日志](logs/profile/smoke/20261021-144346-interlv-final-batch-check.20261021-144346-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144346-interlv-final-batch-check.20261021-144346-initial.status) |
| `20261021-144547-interlv-expandable-batch-check` | [运行目录](experiments/smoke/interlv-resources/20261021-144547-interlv-expandable-batch-check/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-144547-interlv-expandable-batch-check/summary.json)；failed, exit=1 | [日志](logs/profile/smoke/20261021-144547-interlv-expandable-batch-check.20261021-144547-initial.launcher.log)、[状态](logs/profile/smoke/20261021-144547-interlv-expandable-batch-check.20261021-144547-initial.status) |

### InterLV 批量编码与文本阶段保存

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-143838-interlv-batch-green` | [运行目录](experiments/smoke/interlv-resources/20261021-143838-interlv-batch-green/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-143838-interlv-batch-green/summary.json)；failed, exit=1 | [日志](logs/profile/smoke/20261021-143838-interlv-batch-green.20261021-143838-initial.launcher.log)、[状态](logs/profile/smoke/20261021-143838-interlv-batch-green.20261021-143838-initial.status) |
| `20261021-143908-interlv-batch-verified` | [运行目录](experiments/smoke/interlv-resources/20261021-143908-interlv-batch-verified/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-143908-interlv-batch-verified/summary.json)；passed, exit=0 | [日志](logs/profile/smoke/20261021-143908-interlv-batch-verified.20261021-143908-initial.launcher.log)、[状态](logs/profile/smoke/20261021-143908-interlv-batch-verified.20261021-143908-initial.status) |
| `20261021-143925-interlv-batch-reviewed` | [运行目录](experiments/smoke/interlv-resources/20261021-143925-interlv-batch-reviewed/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-143925-interlv-batch-reviewed/summary.json)；passed, exit=0 | [日志](logs/profile/smoke/20261021-143925-interlv-batch-reviewed.20261021-143925-initial.launcher.log)、[状态](logs/profile/smoke/20261021-143925-interlv-batch-reviewed.20261021-143925-initial.status) |
| `20261021-143957-interlv-large-image-batches` | [运行目录](experiments/smoke/interlv-resources/20261021-143957-interlv-large-image-batches/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-143957-interlv-large-image-batches/summary.json)；passed, exit=0 | [日志](logs/profile/smoke/20261021-143957-interlv-large-image-batches.20261021-143957-initial.launcher.log)、[状态](logs/profile/smoke/20261021-143957-interlv-large-image-batches.20261021-143957-initial.status) |

### InterLV 单项缺图排除与索引

| RUN_TAG | 结果与运行信息 | 日志和状态 |
| --- | --- | --- |
| `20261021-142030-interlv-exclusion-cpu` | [运行目录](experiments/smoke/interlv-resources/20261021-142030-interlv-exclusion-cpu/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-142030-interlv-exclusion-cpu/summary.json)；failed, exit=1 | [日志](logs/data/smoke/20261021-142030-interlv-exclusion-cpu.20261021-142030-initial.launcher.log)；[状态](logs/data/smoke/20261021-142030-interlv-exclusion-cpu.20261021-142030-initial.status) |
| `20261021-142107-interlv-exclusion-cpu` | [运行目录](experiments/smoke/interlv-resources/20261021-142107-interlv-exclusion-cpu/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-142107-interlv-exclusion-cpu/summary.json)；cpu_passed_review_pending, exit=0 | [日志](logs/data/smoke/20261021-142107-interlv-exclusion-cpu.20261021-142107-initial.launcher.log)；[状态](logs/data/smoke/20261021-142107-interlv-exclusion-cpu.20261021-142107-initial.status) |
| `20261021-142218-interlv-exclusion-cpu` | [运行目录](experiments/smoke/interlv-resources/20261021-142218-interlv-exclusion-cpu/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-142218-interlv-exclusion-cpu/summary.json)；passed, exit=0 | [日志](logs/data/smoke/20261021-142218-interlv-exclusion-cpu.20261021-142218-initial.launcher.log)；[状态](logs/data/smoke/20261021-142218-interlv-exclusion-cpu.20261021-142218-initial.status) |
| `20261021-142302-interlv-authorized-exclusion` | [运行目录](experiments/smoke/interlv-resources/20261021-142302-interlv-authorized-exclusion/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-142302-interlv-authorized-exclusion/summary.json)；exclusion_manifest_prepared, exit=0 | [日志](logs/data/smoke/20261021-142302-interlv-authorized-exclusion.20261021-142302-initial.launcher.log)；[状态](logs/data/smoke/20261021-142302-interlv-authorized-exclusion.20261021-142302-initial.status) |
| `20261021-142358-interlv-full-local-index` | [运行目录](experiments/smoke/interlv-resources/20261021-142358-interlv-full-local-index/README.md)、[汇总](experiments/smoke/interlv-resources/20261021-142358-interlv-full-local-index/summary.json)；为吞吐诊断中断，exit=137；新版索引另行归档 | [日志](logs/profile/smoke/20261021-142358-interlv-full-local-index.20261021-142358-initial.launcher.log)、[状态](logs/profile/smoke/20261021-142358-interlv-full-local-index.20261021-142358-initial.status) |

| 主题与 RUN_TAG | 用途及结果入口 | 日志与状态 |
| --- | --- | --- |
| decode-consistency / `20261021-141141-decode-defaults-cpu` | 通过：默认GPU3/FP32与Gemma视觉BF16；23项CPU检查及独立复核，未运行模型；[汇总](experiments/smoke/decode-consistency/20261021-141141-decode-defaults-cpu/summary.json)、[运行目录](experiments/smoke/decode-consistency/20261021-141141-decode-defaults-cpu/README.md) | [日志](logs/eval/smoke/20261021-141141-decode-defaults-cpu.20261021-141141-initial.launcher.log)、[状态](logs/eval/smoke/20261021-141141-decode-defaults-cpu.20261021-141141-initial.status)（exit_code=0） |
| decode-consistency / `20261021-141111-decode-defaults-cpu` | 未通过：8项入口测试通过，两个模块缺少测试辅助模块搜索路径而导入失败；保留原状态；[汇总](experiments/smoke/decode-consistency/20261021-141111-decode-defaults-cpu/summary.json)、[运行目录](experiments/smoke/decode-consistency/20261021-141111-decode-defaults-cpu/README.md) | [日志](logs/eval/smoke/20261021-141111-decode-defaults-cpu.20261021-141111-initial.launcher.log)、[状态](logs/eval/smoke/20261021-141111-decode-defaults-cpu.20261021-141111-initial.status)（exit_code=1） |
| trace-integrity / `20261021-111419-jsonl-record-integrity` | 通过：55项CPU回归，修复Unicode JSONL边界与失败证据保存；[汇总](experiments/smoke/trace-integrity/20261021-111419-jsonl-record-integrity/summary.json)、[核验](experiments/smoke/trace-integrity/20261021-111419-jsonl-record-integrity/evidence-check.json) | [日志](logs/eval/smoke/20261021-111419-jsonl-record-integrity.20261021-111419-b55de214.launcher.log)、[退出状态](logs/eval/smoke/20261021-111419-jsonl-record-integrity.20261021-111419-b55de214.status)（exit_code=0） |
| decode-consistency / `20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay` | 通过：最终Gemma FP32/视觉BF16，四条扩展输入12/12一致、16响应/8SD；两图、EOS、抑制及trace核验；[汇总](experiments/smoke/decode-consistency/20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json)、[复核](experiments/smoke/decode-consistency/20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay/results/evidence-check.json) | [日志](logs/eval/smoke/20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-105852-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-105852-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-105852-initial.status)（exit_code=0） |
| decode-consistency / `20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay` | 通过：最新Qwen八轮请求十路径64/64一致，80响应/32SD响应，指标与trace复算通过；[汇总](experiments/smoke/decode-consistency/20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json)、[复核](experiments/smoke/decode-consistency/20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay/results/evidence-check.json) | [日志](logs/eval/smoke/20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-105210-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-105210-all-fp32-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-105210-initial.status)（exit_code=0） |
| mmbrowsecomp-agent / `20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b` | GPU3重跑：8轮解码无OOM、worker退出0、0解析/工具错误；重复搜索无新图像，Agent验收未通过；第6条预算已占用；[汇总](experiments/smoke/mmbrowsecomp-agent/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b/summary.json)、[复核](experiments/smoke/mmbrowsecomp-agent/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b/results/evidence-check.json) | [日志](logs/eval/smoke/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b.20261021-104619-938db2f3.launcher.log)、[退出状态](logs/eval/smoke/20261021-104619-mmbrowsecomp-agent-qwen-vispec-ar-8ee2720b.20261021-104619-938db2f3.status)（exit_code=1） |
| decode-consistency / `20261021-095448-gemma-fp32-vision-bf16-decode-matrix` | 通过：Gemma FP32/视觉BF16，文本/单图/历史图像加新图像三请求9/9一致，逐周期指标已复算；[配置](experiments/smoke/decode-consistency/20261021-095448-gemma-fp32-vision-bf16-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-095448-gemma-fp32-vision-bf16-decode-matrix/summary.json) | [日志](logs/eval/smoke/20261021-095448-gemma-fp32-vision-bf16-decode-matrix.20261021-095448-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-095448-gemma-fp32-vision-bf16-decode-matrix.20261021-095448-initial.status)（exit_code=0） |
| decode-consistency / `20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay` | 通过：Gemma FP32/视觉BF16，四条实际SWE请求12/12一致；无新工具调用；[配置](experiments/smoke/decode-consistency/20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json) | [日志](logs/eval/smoke/20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-094730-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-094730-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-094730-initial.status)（exit_code=0） |
| decode-consistency / `20261021-094928-qwen-fp32-decode-matrix-replay` | 通过：Qwen六路径四条真实请求20/20一致，含此前OOM输入；GPU3门槛65000MiB，无新增图像反馈；[配置](experiments/smoke/decode-consistency/20261021-094928-qwen-fp32-decode-matrix-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-094928-qwen-fp32-decode-matrix-replay/summary.json) | [日志](logs/eval/smoke/20261021-094928-qwen-fp32-decode-matrix-replay.20261021-094928-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-094928-qwen-fp32-decode-matrix-replay.20261021-094928-initial.status)（exit_code=0） |
| mmbrowsecomp-agent / `20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff` | 未通过：三轮搜索成功且无解析/工具错误，第四次模型请求显存不足；0新图像，第5条在线预算已消耗；[配置](experiments/smoke/mmbrowsecomp-agent/20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff/run.json)、[汇总](experiments/smoke/mmbrowsecomp-agent/20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff/summary.json) | [日志](logs/eval/smoke/20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff.20261021-094654-3922e9a9.launcher.log)、[退出状态](logs/eval/smoke/20261021-094654-mmbrowsecomp-agent-qwen-vispec-ar-1cfed2ff.20261021-094654-3922e9a9.status)（exit_code=1） |
| decode-consistency / `20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay` | 通过：Gemma文本/草稿FP32、视觉BF16，八请求24/24逐token对照，实际TF32关闭；无新增视觉反馈；[配置](experiments/smoke/decode-consistency/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay/summary.json) | [日志](logs/eval/smoke/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-094319-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-094319-gemma-fp32-vision-bf16-decode-matrix-replay.20261021-094319-initial.status)（exit_code=0） |
| web-observation / `20261021-093323-ddg-pdf-navigation` | 四次实际工具调用及新PDF图像反馈均成功；检查脚本因固定PDF哈希断言失败而退出1，独立post-check确认链路，非模型验收；[配置](experiments/smoke/web-observation/20261021-093323-ddg-pdf-navigation/run.json)、[汇总](experiments/smoke/web-observation/20261021-093323-ddg-pdf-navigation/summary.json) | [日志](logs/data/smoke/20261021-093323-ddg-pdf-navigation.20261021-093323-92e0a9de.launcher.log)、[退出状态](logs/data/smoke/20261021-093323-ddg-pdf-navigation.20261021-093323-92e0a9de.status)（exit_code=1） |
| decode-consistency / `20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay` | 未通过：Qwen 40/40、Gemma 22/24逐token对照一致；Gemma两种SD在同一请求分歧，轨迹无新增图像；[配置](experiments/smoke/decode-consistency/20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay/summary.json) | [日志](logs/eval/smoke/20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay.20261021-091857-initial.launcher.log)、[退出状态](logs/eval/smoke/20261021-091857-all-fp32-gemma-fp16-vision-bf16-decode-matrix-replay.20261021-091857-initial.status)（exit_code=1） |
| mmbrowsecomp-agent / `20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388` | 未通过：8轮模型解码、0解析错误，2次搜索错误，0新增图像；原始请求保留用于解码回放；[配置](experiments/smoke/mmbrowsecomp-agent/20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388/run.json)、[汇总](experiments/smoke/mmbrowsecomp-agent/20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388/summary.json) | [日志](logs/eval/smoke/20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388.20261021-091628-7b126425.launcher.log)、[退出状态](logs/eval/smoke/20261021-091628-mmbrowsecomp-agent-gemma-ar-4f730388.20261021-091628-7b126425.status)（exit_code=1） |
| benchmark-data / `20261021-091552-mmbc-source-navigation` | 通过：搜索实际返回的官方入口可访问；1次调用，0模型调用；[配置](experiments/smoke/benchmark-data/20261021-091552-mmbc-source-navigation/run.json)、[汇总](experiments/smoke/benchmark-data/20261021-091552-mmbc-source-navigation/summary.json) | [日志](logs/data/smoke/20261021-091552-mmbc-source-navigation.initial.launcher.log)、[退出状态](logs/data/smoke/20261021-091552-mmbc-source-navigation.initial.launcher.status)（exit_code=0） |
| web-observation / `20261021-091250-mmbc-pdf-tools` | 通过：3次实际搜索/PDF访问与渲染调用，原始及渲染哈希独立核验；0模型调用；[配置](experiments/smoke/web-observation/20261021-091250-mmbc-pdf-tools/run.json)、[汇总](experiments/smoke/web-observation/20261021-091250-mmbc-pdf-tools/summary.json) | [日志](logs/data/smoke/20261021-091250-mmbc-pdf-tools.20261021-091250-5be0bb94.launcher.log)、[退出状态](logs/data/smoke/20261021-091250-mmbc-pdf-tools.20261021-091250-5be0bb94.status)（exit_code=0） |
| benchmark-data / `20261021-090714-mmbc-v02-source-review` | v0.2复核12题、实际检查3个来源；77完整PDF可下载，68超3MiB上限，67入口HTML可访问；不是子集冻结或模型验收；[配置](experiments/smoke/benchmark-data/20261021-090714-mmbc-v02-source-review/run.json)、[汇总](experiments/smoke/benchmark-data/20261021-090714-mmbc-v02-source-review/summary.json) | [日志](logs/data/smoke/20261021-090714-mmbc-v02-source-review.20261021-090714-13e353af.launcher.log)、[退出状态0](logs/data/smoke/20261021-090714-mmbc-v02-source-review.20261021-090714-13e353af.status) |
| web-observation / `20261021-032602-public-search-chain` | 通过：实际网页搜索、候选访问、图片搜索和原图下载，四份完整请求；无模型或benchmark任务；[汇总](experiments/smoke/web-observation/20261021-032602-public-search-chain/summary.json)、[独立核验](experiments/smoke/web-observation/20261021-032602-public-search-chain/results/evidence-check.json) | [日志](logs/data/smoke/20261021-032602-public-search-chain.20261021-032602-156ad543.launcher.log)、[退出状态0](logs/data/smoke/20261021-032602-public-search-chain.20261021-032602-156ad543.status) |
| web-observation / `20261021-025145-public-web-encoded-observation` | 通过：四次实际网页/图片工具调用，2次取图为1个独立载荷；无模型或benchmark任务；[汇总](experiments/smoke/web-observation/20261021-025145-public-web-encoded-observation/summary.json)、[独立字节核验](experiments/smoke/web-observation/20261021-025145-public-web-encoded-observation/results/evidence-check.json) | [日志](logs/data/smoke/20261021-025145-public-web-encoded-observation.20261021-025145-9a0ce795.launcher.log)、[退出状态0](logs/data/smoke/20261021-025145-public-web-encoded-observation.20261021-025145-9a0ce795.status) |
| web-observation / `20261021-032020-public-search-chain` | 启动失败：字符串日志路径被按字典读取，0次网络或模型调用；[汇总](experiments/smoke/web-observation/20261021-032020-public-search-chain/summary.json)、[源码快照](experiments/smoke/web-observation/20261021-032020-public-search-chain/results/driver-source.py.txt) | [日志](logs/data/smoke/20261021-032020-public-search-chain.20261021-032020-15fca785.launcher.log)、[退出状态1](logs/data/smoke/20261021-032020-public-search-chain.20261021-032020-15fca785.status) |
| web-observation / `20261021-032238-public-search-chain` | 区域入口301跳转后DNS失败，保留1次观察和完整请求；[汇总](experiments/smoke/web-observation/20261021-032238-public-search-chain/summary.json)、[核验](experiments/smoke/web-observation/20261021-032238-public-search-chain/results/evidence-check.json) | [日志](logs/data/smoke/20261021-032238-public-search-chain.20261021-032238-317bc163.launcher.log)、[退出状态1](logs/data/smoke/20261021-032238-public-search-chain.20261021-032238-317bc163.status) |
| web-observation / `20261021-024423-public-web-proxy-observation` | 失败：代理返回HTTP200，但初版未解压gzip，缺少网页链接/图片观察；[配置](experiments/smoke/web-observation/20261021-024423-public-web-proxy-observation/run.json)、[汇总](experiments/smoke/web-observation/20261021-024423-public-web-proxy-observation/summary.json) | [日志](logs/data/smoke/20261021-024423-public-web-proxy-observation.20261021-024423-6e67415c.launcher.log)、[退出状态1](logs/data/smoke/20261021-024423-public-web-proxy-observation.20261021-024423-6e67415c.status) |
| web-observation / `20261021-023701-public-web-observation` | 失败：本地DNS解析错误，1次尝试、0字节下载、无模型调用；[配置](experiments/smoke/web-observation/20261021-023701-public-web-observation/run.json)、[汇总](experiments/smoke/web-observation/20261021-023701-public-web-observation/summary.json) | [日志](logs/data/smoke/20261021-023701-public-web-observation.20261021-023701-46fc724f.launcher.log)、[退出状态1](logs/data/smoke/20261021-023701-public-web-observation.20261021-023701-46fc724f.status) |
| resource-setup / `20261020-235730-prepare-sd-resources` | 六份权重与六个仓库准备、校验通过；[run.json](experiments/smoke/resource-setup/20261020-235730-prepare-sd-resources/run.json)、[summary.json](experiments/smoke/resource-setup/20261020-235730-prepare-sd-resources/summary.json) | [日志](logs/data/smoke/20261020-235730-prepare-sd-resources.20261020-235730-initial.launcher.log)、[退出状态 0](logs/data/smoke/20261020-235730-prepare-sd-resources.20261020-235730-initial.status) |
| environment-setup / `20261020-235924-prepare-sd-environments` | 三个环境安装与 import 检查通过；[run.json](experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/run.json)、[summary.json](experiments/smoke/environment-setup/20261020-235924-prepare-sd-environments/summary.json) | [日志](logs/other/smoke/20261020-235924-prepare-sd-environments.20261020-235924-initial.launcher.log)、[退出状态 0](logs/other/smoke/20261020-235924-prepare-sd-environments.20261020-235924-initial.status) |
| decode-consistency / `20261021-003851-gemma-decode-matrix` | Gemma 四路径三请求通过，9 项 AR/SD 对照逐 token 相同；[run.json](experiments/smoke/decode-consistency/20261021-003851-gemma-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-003851-gemma-decode-matrix/summary.json)、[原始结果](experiments/smoke/decode-consistency/20261021-003851-gemma-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-003851-gemma-decode-matrix.20261021-003851-initial.launcher.log)、[退出状态 0](logs/eval/smoke/20261021-003851-gemma-decode-matrix.20261021-003851-initial.status) |
| decode-consistency / `20261021-004809-qwen-decode-matrix` | Qwen 检查未通过：跨 Python 指标求和差异、ViSpec 两项 token 分歧及跨 TF 一项分歧；[run.json](experiments/smoke/decode-consistency/20261021-004809-qwen-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-004809-qwen-decode-matrix/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-004809-qwen-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-004809-qwen-decode-matrix.20261021-004809-initial.launcher.log)、[退出状态 1](logs/eval/smoke/20261021-004809-qwen-decode-matrix.20261021-004809-initial.status) |
| benchmark-data / `20261021-004613-benchmark-data-contract` | 首次准备因解释器路径失败，下载 0 字节；[失败汇总](experiments/smoke/benchmark-data/20261021-004613-benchmark-data-contract/summary.json) | [日志](logs/data/smoke/20261021-004613-benchmark-data-contract.20261021-004613-prepare.launcher.log)、[退出状态 1](logs/data/smoke/20261021-004613-benchmark-data-contract.20261021-004613-prepare.status) |
| benchmark-data / `20261021-004911-benchmark-data-contract` | SWE 23 dev、MMBC 97 自动候选与字段隔离检查通过；后续97候选离线复核见[记录](../docs/research/mmbrowsecomp-subset-feasibility.md)；[run.json](experiments/smoke/benchmark-data/20261021-004911-benchmark-data-contract/run.json)、[汇总](experiments/smoke/benchmark-data/20261021-004911-benchmark-data-contract/summary.json) | [日志](logs/data/smoke/20261021-004911-benchmark-data-contract.20261021-004911-prepare.launcher.log)、[退出状态 0](logs/data/smoke/20261021-004911-benchmark-data-contract.20261021-004911-prepare.status) |
| decode-consistency / `20261021-011247-qwen-fp32-decode-matrix` | FP32 六路径三请求通过，15项逐token对照；非BF16性能证据；[配置](experiments/smoke/decode-consistency/20261021-011247-qwen-fp32-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-011247-qwen-fp32-decode-matrix/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-011247-qwen-fp32-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-011247-qwen-fp32-decode-matrix.20261021-011247-initial.launcher.log)、[退出状态 0](logs/eval/smoke/20261021-011247-qwen-fp32-decode-matrix.20261021-011247-initial.status) |
| decode-consistency / `20261021-011745-gemma-decode-matrix` | 扩展检查失败：真实SWE输入两种SD在索引11分歧；其余三请求及原生/显式AR一致；[配置](experiments/smoke/decode-consistency/20261021-011745-gemma-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-011745-gemma-decode-matrix/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-011745-gemma-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-011745-gemma-decode-matrix.20261021-011745-initial.launcher.log)、[退出状态 1](logs/eval/smoke/20261021-011745-gemma-decode-matrix.20261021-011745-initial.status) |
| decode-consistency / `20261021-011745-qwen-fp32-decode-matrix` | FP32 扩展四请求通过，20项逐token对照；含真实SWE输入、多图、EOS与抑制；[配置](experiments/smoke/decode-consistency/20261021-011745-qwen-fp32-decode-matrix/run.json)、[汇总](experiments/smoke/decode-consistency/20261021-011745-qwen-fp32-decode-matrix/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-011745-qwen-fp32-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-011745-qwen-fp32-decode-matrix.20261021-011745-initial.launcher.log)、[退出状态 0](logs/eval/smoke/20261021-011745-qwen-fp32-decode-matrix.20261021-011745-initial.status) |
| swe-environment / `20261021-012002-swe-marshmallow-environment` | 准备失败，原日志和部分资源保留；[配置](experiments/smoke/swe-environment/20261021-012002-swe-marshmallow-environment/run.json)、[汇总](experiments/smoke/swe-environment/20261021-012002-swe-marshmallow-environment/summary.json) | [日志](logs/other/smoke/20261021-012002-swe-marshmallow-environment.20261021-012002-f8cb65.launcher.log)、[退出状态 1](logs/other/smoke/20261021-012002-swe-marshmallow-environment.20261021-012002-f8cb65.status) |
| swe-environment / `20261021-012148-swe-marshmallow-environment` | 准备失败，原日志和部分资源保留；[配置](experiments/smoke/swe-environment/20261021-012148-swe-marshmallow-environment/run.json)、[汇总](experiments/smoke/swe-environment/20261021-012148-swe-marshmallow-environment/summary.json) | [日志](logs/other/smoke/20261021-012148-swe-marshmallow-environment.20261021-012148-cb1cbc.launcher.log)、[退出状态 1](logs/other/smoke/20261021-012148-swe-marshmallow-environment.20261021-012148-cb1cbc.status) |
| swe-environment / `20261021-012321-swe-marshmallow-environment` | CPU验证通过，911项收集、3项原测试通过；无官方评分；[配置](experiments/smoke/swe-environment/20261021-012321-swe-marshmallow-environment/run.json)、[汇总](experiments/smoke/swe-environment/20261021-012321-swe-marshmallow-environment/summary.json) | [日志](logs/other/smoke/20261021-012321-swe-marshmallow-environment.20261021-012321-11b321.launcher.log)、[退出状态 0](logs/other/smoke/20261021-012321-swe-marshmallow-environment.20261021-012321-11b321.status) |
| swe-environment / `20261021-012647-swe-marshmallow-environment` | CPU验证通过，911项收集、3项原测试通过；无官方评分；[配置](experiments/smoke/swe-environment/20261021-012647-swe-marshmallow-environment/run.json)、[汇总](experiments/smoke/swe-environment/20261021-012647-swe-marshmallow-environment/summary.json) | [日志](logs/other/smoke/20261021-012647-swe-marshmallow-environment.20261021-012647-420376.launcher.log)、[退出状态 0](logs/other/smoke/20261021-012647-swe-marshmallow-environment.20261021-012647-420376.status) |
| decode-consistency / `20261021-013326-gemma-fp16-decode-matrix` | FP16图像输入产生NaN，显式AR/EAGLE失败，DFlash启动后受控停止；旧native输出不能视为有效解码；[汇总](experiments/smoke/decode-consistency/20261021-013326-gemma-fp16-decode-matrix/summary.json)、[原因](experiments/smoke/decode-consistency/20261021-013326-gemma-fp16-decode-matrix/interruption-note.json) | [日志](logs/eval/smoke/20261021-013326-gemma-fp16-decode-matrix.20261021-013326-initial.launcher.log)、[退出状态1](logs/eval/smoke/20261021-013326-gemma-fp16-decode-matrix.20261021-013326-initial.status) |
| swe-environment / `20261021-014102-swe-marshmallow-environment` | 来源严格复验通过：78文件，911项收集/3项测试通过；[汇总](experiments/smoke/swe-environment/20261021-014102-swe-marshmallow-environment/summary.json)、[来源证据](experiments/smoke/swe-environment/20261021-014102-swe-marshmallow-environment/source-validation.json) | [日志](logs/other/smoke/20261021-014102-swe-marshmallow-environment.20261021-014102-89b33a.launcher.log)、[退出状态0](logs/other/smoke/20261021-014102-swe-marshmallow-environment.20261021-014102-89b33a.status) |
| decode-consistency / `20261021-014215-gemma-fp16-vision-bf16-decode-matrix` | 文本/草稿FP16、视觉BF16七请求通过，21项逐token对照；[汇总](experiments/smoke/decode-consistency/20261021-014215-gemma-fp16-vision-bf16-decode-matrix/summary.json)、[原始输出](experiments/smoke/decode-consistency/20261021-014215-gemma-fp16-vision-bf16-decode-matrix/results/README.md) | [日志](logs/eval/smoke/20261021-014215-gemma-fp16-vision-bf16-decode-matrix.20261021-014215-initial.launcher.log)、[退出状态0](logs/eval/smoke/20261021-014215-gemma-fp16-vision-bf16-decode-matrix.20261021-014215-initial.status) |
| swe-agent / `20261021-015610-swe-agent-gemma-ar-0279c0c7` | 失败：四次模型解码成功、三次实际命令、两次真实观察反馈；首轮空thought通道标记触发一次解析错误；[配置](experiments/smoke/swe-agent/20261021-015610-swe-agent-gemma-ar-0279c0c7/run.json)、[汇总](experiments/smoke/swe-agent/20261021-015610-swe-agent-gemma-ar-0279c0c7/summary.json)、[原始轨迹](experiments/smoke/swe-agent/20261021-015610-swe-agent-gemma-ar-0279c0c7/results/README.md) | [日志](logs/other/smoke/20261021-015610-swe-agent-gemma-ar-0279c0c7.20261021-015610-21993587.launcher.log)、[退出状态1](logs/other/smoke/20261021-015610-swe-agent-gemma-ar-0279c0c7.20261021-015610-21993587.status) |
| swe-agent / `20261021-020144-swe-agent-gemma-ar-40bcc283` | 失败：空thought包装已识别，四次模型解码成功；后续命令JSON未转义换行，三次解析错误；[配置](experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/run.json)、[汇总](experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/summary.json)、[轨迹](experiments/smoke/swe-agent/20261021-020144-swe-agent-gemma-ar-40bcc283/results/README.md) | [日志](logs/other/smoke/20261021-020144-swe-agent-gemma-ar-40bcc283.20261021-020144-f1c6723f.launcher.log)、[退出状态1](logs/other/smoke/20261021-020144-swe-agent-gemma-ar-40bcc283.20261021-020144-f1c6723f.status) |
| swe-agent / `20261021-020605-swe-agent-gemma-ar-d2fb4e5d` | 通过：四轮解码/四次真实命令/三轮观察反馈，零解析错误；无官方SWE评分；[汇总](experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/summary.json)、[轨迹](experiments/smoke/swe-agent/20261021-020605-swe-agent-gemma-ar-d2fb4e5d/results/README.md) | [日志](logs/other/smoke/20261021-020605-swe-agent-gemma-ar-d2fb4e5d.20261021-020605-b68e29cd.launcher.log)、[退出状态0](logs/other/smoke/20261021-020605-swe-agent-gemma-ar-d2fb4e5d.20261021-020605-b68e29cd.status) |
| decode-consistency / `20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay` | 通过：四轮真实SWE固定请求，12项逐token对照；不执行工具；[汇总](experiments/smoke/decode-consistency/20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay/results/README.md) | [日志](logs/eval/smoke/20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay.20261021-020802-initial.launcher.log)、[退出状态0](logs/eval/smoke/20261021-020802-gemma-fp16-vision-bf16-decode-matrix-replay.20261021-020802-initial.status) |
| decode-consistency / `20261021-020805-qwen-fp32-decode-matrix-replay` | 通过：六路径四轮固定SWE请求，20项逐token对照；Qwen FP32，未执行工具；[汇总](experiments/smoke/decode-consistency/20261021-020805-qwen-fp32-decode-matrix-replay/summary.json)、[结果](experiments/smoke/decode-consistency/20261021-020805-qwen-fp32-decode-matrix-replay/results/README.md) | [日志](logs/eval/smoke/20261021-020805-qwen-fp32-decode-matrix-replay.20261021-020805-initial.launcher.log)、[退出状态0](logs/eval/smoke/20261021-020805-qwen-fp32-decode-matrix-replay.20261021-020805-initial.status) |

### InterLV 资源与离线准备

当前完整图片审计12,372/12,373，缺1张、损坏0张；用户已授权排除唯一缺图的依赖题；首次完整索引因图像编码过慢中断，Agent尚未启动。

| RUN_TAG | 结果与运行信息 | 日志和退出状态 |
| --- | --- | --- |
| `20261021-114110-interlv-resource-audit` | [运行](experiments/smoke/interlv-resources/20261021-114110-interlv-resource-audit/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-114110-interlv-resource-audit/summary.json)；resource_audit_only，exit=0 | [日志](logs/data/smoke/20261021-114110-interlv-resource-audit.20261021-114110-initial.launcher.log)、[状态](logs/data/smoke/20261021-114110-interlv-resource-audit.20261021-114110-initial.status) |
| `20261021-114522-interlv-retriever-resources` | [运行](experiments/smoke/interlv-resources/20261021-114522-interlv-retriever-resources/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-114522-interlv-retriever-resources/summary.json)；passed，exit=0 | [日志](logs/data/smoke/20261021-114522-interlv-retriever-resources.20261021-114522-initial.launcher.log)、[状态](logs/data/smoke/20261021-114522-interlv-retriever-resources.20261021-114522-initial.status) |
| `20261021-114557-mkgw-original-images` | [运行](experiments/smoke/interlv-resources/20261021-114557-mkgw-original-images/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-114557-mkgw-original-images/summary.json)；downloaded_not_yet_mapped，exit=0 | [日志](logs/data/smoke/20261021-114557-mkgw-original-images.20261021-114557-initial.launcher.log)、[状态](logs/data/smoke/20261021-114557-mkgw-original-images.20261021-114557-initial.status) |
| `20261021-114918-interlv-retriever-env` | [运行](experiments/smoke/interlv-resources/20261021-114918-interlv-retriever-env/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-114918-interlv-retriever-env/summary.json)；passed，exit=0 | [日志](logs/data/smoke/20261021-114918-interlv-retriever-env.20261021-114918-initial.launcher.log)、[状态](logs/data/smoke/20261021-114918-interlv-retriever-env.20261021-114918-initial.status) |
| `20261021-114946-interlv-level2-data` | [运行](experiments/smoke/interlv-resources/20261021-114946-interlv-level2-data/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-114946-interlv-level2-data/summary.json)；data_preparation_passed_assets_pending，exit=0 | [日志](logs/data/smoke/20261021-114946-interlv-level2-data.20261021-114946-initial.launcher.log)、[状态](logs/data/smoke/20261021-114946-interlv-level2-data.20261021-114946-initial.status) |
| `20261021-115629-interlv-source-image-map` | [运行](experiments/smoke/interlv-resources/20261021-115629-interlv-source-image-map/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-115629-interlv-source-image-map/summary.json)；mapping_completed_assets_missing，exit=0 | [日志](logs/data/smoke/20261021-115629-interlv-source-image-map.20261021-115629-initial.launcher.log)、[状态](logs/data/smoke/20261021-115629-interlv-source-image-map.20261021-115629-initial.status) |
| `20261021-120300-interlv-wikimedia-refill` | [运行](experiments/smoke/interlv-resources/20261021-120300-interlv-wikimedia-refill/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-120300-interlv-wikimedia-refill/summary.json)；failed，exit=1 | [日志](logs/data/smoke/20261021-120300-interlv-wikimedia-refill.20261021-120300-initial.launcher.log)、[状态](logs/data/smoke/20261021-120300-interlv-wikimedia-refill.20261021-120300-initial.status) |
| `20261021-120457-interlv-encoder-gpu` | [运行](experiments/smoke/interlv-resources/20261021-120457-interlv-encoder-gpu/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-120457-interlv-encoder-gpu/summary.json)；passed，exit=0 | [日志](logs/profile/smoke/20261021-120457-interlv-encoder-gpu.20261021-120457-initial.launcher.log)、[状态](logs/profile/smoke/20261021-120457-interlv-encoder-gpu.20261021-120457-initial.status) |
| `20261021-120537-interlv-wikimedia-refill-hosts` | [运行](experiments/smoke/interlv-resources/20261021-120537-interlv-wikimedia-refill-hosts/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-120537-interlv-wikimedia-refill-hosts/summary.json)；interrupted_for_rate_limit_diagnosis，exit=137 | [日志](logs/data/smoke/20261021-120537-interlv-wikimedia-refill-hosts.20261021-120537-initial.launcher.log)、[状态](logs/data/smoke/20261021-120537-interlv-wikimedia-refill-hosts.20261021-120537-initial.status) |
| `20261021-121825-interlv-recovery-candidates` | [运行](experiments/smoke/interlv-resources/20261021-121825-interlv-recovery-candidates/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-121825-interlv-recovery-candidates/summary.json)；metadata_completed，exit=0 | [日志](logs/data/smoke/20261021-121825-interlv-recovery-candidates.20261021-121825-initial.launcher.log)、[状态](logs/data/smoke/20261021-121825-interlv-recovery-candidates.20261021-121825-initial.status) |
| `20261021-122131-interlv-recovery-download` | [运行](experiments/smoke/interlv-resources/20261021-122131-interlv-recovery-download/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-122131-interlv-recovery-download/summary.json)；recovery_completed_assets_missing，exit=0 | [日志](logs/data/smoke/20261021-122131-interlv-recovery-download.20261021-122131-initial.launcher.log)、[状态](logs/data/smoke/20261021-122131-interlv-recovery-download.20261021-122131-initial.status) |
| `20261021-122324-interlv-driver-cpu-check` | [运行](experiments/smoke/interlv-resources/20261021-122324-interlv-driver-cpu-check/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-122324-interlv-driver-cpu-check/summary.json)；passed，exit=0 | [日志](logs/eval/smoke/20261021-122324-interlv-driver-cpu-check.20261021-122324-initial.launcher.log)、[状态](logs/eval/smoke/20261021-122324-interlv-driver-cpu-check.20261021-122324-initial.status) |
| `20261021-122400-interlv-image-source-fallback` | [运行](experiments/smoke/interlv-resources/20261021-122400-interlv-image-source-fallback/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-122400-interlv-image-source-fallback/summary.json)；metadata_completed，exit=0 | [日志](logs/data/smoke/20261021-122400-interlv-image-source-fallback.20261021-122400-initial.launcher.log)、[状态](logs/data/smoke/20261021-122400-interlv-image-source-fallback.20261021-122400-initial.status) |
| `20261021-122729-beyond-images-source` | [运行](experiments/smoke/interlv-resources/20261021-122729-beyond-images-source/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-122729-beyond-images-source/summary.json)；verified，exit=0 | [日志](logs/data/smoke/20261021-122729-beyond-images-source.20261021-122729-initial.launcher.log)、[状态](logs/data/smoke/20261021-122729-beyond-images-source.20261021-122729-initial.status) |
| `20261021-122924-interlv-enriched-image-candidates` | [运行](experiments/smoke/interlv-resources/20261021-122924-interlv-enriched-image-candidates/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-122924-interlv-enriched-image-candidates/summary.json)；metadata_completed，exit=0 | [日志](logs/data/smoke/20261021-122924-interlv-enriched-image-candidates.20261021-122924-initial.launcher.log)、[状态](logs/data/smoke/20261021-122924-interlv-enriched-image-candidates.20261021-122924-initial.status) |
| `20261021-123227-interlv-enriched-source-tail` | [运行](experiments/smoke/interlv-resources/20261021-123227-interlv-enriched-source-tail/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-123227-interlv-enriched-source-tail/summary.json)；metadata_completed，exit=0 | [日志](logs/data/smoke/20261021-123227-interlv-enriched-source-tail.20261021-123227-initial.launcher.log)、[状态](logs/data/smoke/20261021-123227-interlv-enriched-source-tail.20261021-123227-initial.status) |
| `20261021-123501-interlv-language-image-sources` | [运行](experiments/smoke/interlv-resources/20261021-123501-interlv-language-image-sources/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-123501-interlv-language-image-sources/summary.json)；metadata_completed，exit=0 | [日志](logs/data/smoke/20261021-123501-interlv-language-image-sources.20261021-123501-initial.launcher.log)、[状态](logs/data/smoke/20261021-123501-interlv-language-image-sources.20261021-123501-initial.status) |
| `20261021-123613-interlv-supplemental-images` | [运行](experiments/smoke/interlv-resources/20261021-123613-interlv-supplemental-images/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-123613-interlv-supplemental-images/summary.json)；recovery_completed_assets_missing，exit=0 | [日志](logs/data/smoke/20261021-123613-interlv-supplemental-images.20261021-123613-initial.launcher.log)、[状态](logs/data/smoke/20261021-123613-interlv-supplemental-images.20261021-123613-initial.status) |
| `20261021-125706-interlv-curated-images` | [运行](experiments/smoke/interlv-resources/20261021-125706-interlv-curated-images/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-125706-interlv-curated-images/summary.json)；downloads_and_visual_review_completed，exit=0 | [日志](logs/data/smoke/20261021-125706-interlv-curated-images.20261021-125706-initial.launcher.log)、[状态](logs/data/smoke/20261021-125706-interlv-curated-images.20261021-125706-initial.status) |
| `20261021-125827-interlv-curated-supplement` | [运行](experiments/smoke/interlv-resources/20261021-125827-interlv-curated-supplement/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-125827-interlv-curated-supplement/summary.json)；downloads_and_visual_review_completed，exit=0 | [日志](logs/data/smoke/20261021-125827-interlv-curated-supplement.20261021-125827-initial.launcher.log)、[状态](logs/data/smoke/20261021-125827-interlv-curated-supplement.20261021-125827-initial.status) |
| `20261021-130041-interlv-curated-thumbnail` | [运行](experiments/smoke/interlv-resources/20261021-130041-interlv-curated-thumbnail/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-130041-interlv-curated-thumbnail/summary.json)；downloads_and_visual_review_completed，exit=0 | [日志](logs/data/smoke/20261021-130041-interlv-curated-thumbnail.20261021-130041-initial.launcher.log)、[状态](logs/data/smoke/20261021-130041-interlv-curated-thumbnail.20261021-130041-initial.status) |
| `20261021-130139-interlv-archive-film-image` | [运行](experiments/smoke/interlv-resources/20261021-130139-interlv-archive-film-image/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-130139-interlv-archive-film-image/summary.json)；downloads_and_visual_review_completed，exit=0 | [日志](logs/data/smoke/20261021-130139-interlv-archive-film-image.20261021-130139-initial.launcher.log)、[状态](logs/data/smoke/20261021-130139-interlv-archive-film-image.20261021-130139-initial.status) |
| `20261021-130351-interlv-full-image-audit` | [运行](experiments/smoke/interlv-resources/20261021-130351-interlv-full-image-audit/run.json)、[汇总](experiments/smoke/interlv-resources/20261021-130351-interlv-full-image-audit/summary.json)；full_image_gate_failed_missing_assets，exit=0 | [日志](logs/data/smoke/20261021-130351-interlv-full-image-audit.20261021-130351-initial.launcher.log)、[状态](logs/data/smoke/20261021-130351-interlv-full-image-audit.20261021-130351-initial.status) |


## Debug

- debug [20261022-143407-gemma-tool-thought-continuation](experiments/debug/agent-action-policy/20261022-143407-gemma-tool-thought-continuation/README.md)：协议对照；[日志](logs/profile/debug/20261022-143407-gemma-tool-thought-continuation.20261022-143407-gpu.launcher.log)、[状态](logs/profile/debug/20261022-143407-gemma-tool-thought-continuation.20261022-143407-gpu.status)。

- agent-action-policy / [20261022-143532-gemma-tool-continuation-harness](experiments/debug/agent-action-policy/20261022-143532-gemma-tool-continuation-harness/README.md)：自然续写前缀对照仍复现重复调用；[汇总](experiments/debug/agent-action-policy/20261022-143532-gemma-tool-continuation-harness/summary.json)、[日志](logs/profile/debug/20261022-143532-gemma-tool-continuation-harness.20261022-143532-gpu.launcher.log)、[状态](logs/profile/debug/20261022-143532-gemma-tool-continuation-harness.20261022-143532-gpu.status)。

- agent-action-policy / `20261022-142654-gemma-tool-image-boundary-cpu`：工具图片边界与连续成功查询复用156项CPU检查通过，另43项2048控制器检查通过；[目录](experiments/debug/agent-action-policy/20261022-142654-gemma-tool-image-boundary-cpu/README.md)、[运行](experiments/debug/agent-action-policy/20261022-142654-gemma-tool-image-boundary-cpu/run.json)。

- agent-action-policy / `20261022-142450-gemma-tool-image-boundary`：6变体已采集；图片边界修正不足以消除重复，正式任务保持暂停；[目录](experiments/debug/agent-action-policy/20261022-142450-gemma-tool-image-boundary/README.md)、[运行](experiments/debug/agent-action-policy/20261022-142450-gemma-tool-image-boundary/run.json)。

- agent-action-policy / `20261022-142108-gemma-second-tool-repeat-audit`：CPU重建6条输入全部与正式记录一致；两题第二轮均为空思考并重复调用，旧rep1也有相同输出，触发机制尚未定位；[目录](experiments/debug/agent-action-policy/20261022-142108-gemma-second-tool-repeat-audit/README.md)、[汇总](experiments/debug/agent-action-policy/20261022-142108-gemma-second-tool-repeat-audit/summary.json)、[日志](logs/profile/debug/20261022-142108-gemma-second-tool-repeat-audit.20261022-142108-cpu.launcher.log)、[状态](logs/profile/debug/20261022-142108-gemma-second-tool-repeat-audit.20261022-142108-cpu.status)。

- agent-action-policy / `20261022-132646-gemma-repetition-root-cause`：三条贪心路径2048 token完全一致，重复循环已复现，退出0；[目录](experiments/debug/agent-action-policy/20261022-132646-gemma-repetition-root-cause/README.md)、[汇总](experiments/debug/agent-action-policy/20261022-132646-gemma-repetition-root-cause/summary.json)、[日志](logs/profile/debug/20261022-132646-gemma-repetition-root-cause.20261022-132646-diagnosis.launcher.log)、[状态](logs/profile/debug/20261022-132646-gemma-repetition-root-cause.20261022-132646-diagnosis.status)。
- debug / agent-action-policy / [20261022-134327-gemma-greedy-repetition](experiments/debug/agent-action-policy/20261022-134327-gemma-greedy-repetition/README.md)：开发集贪心重复惩罚，GPU3，两个系数均自然EOS，exit0；[日志](logs/profile/debug/20261022-134327-gemma-greedy-repetition.20261022-134327-diagnosis.launcher.log)、[状态](logs/profile/debug/20261022-134327-gemma-greedy-repetition.20261022-134327-diagnosis.status)。
- debug / agent-action-policy / [20261022-134531-gemma-repetition-cpu](experiments/debug/agent-action-policy/20261022-134531-gemma-repetition-cpu/README.md)：122项CPU检查通过；[汇总](experiments/debug/agent-action-policy/20261022-134531-gemma-repetition-cpu/summary.json)、[日志](logs/profile/debug/20261022-134531-gemma-repetition-cpu.20261022-134825-controller-green.launcher.log)、[状态](logs/profile/debug/20261022-134531-gemma-repetition-cpu.20261022-134825-controller-green.status)。

- formal-controller-tests / `20261022-101747-agent-budget-policy`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-101747-agent-budget-policy/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-101747-agent-budget-policy/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-101747-agent-budget-policy/summary.json)、[日志](logs/profile/debug/20261022-101747-agent-budget-policy.20261022-101943-green-final-22c256.launcher.log)、[状态](logs/profile/debug/20261022-101747-agent-budget-policy.20261022-101943-green-final-22c256.status)。

- formal-controller-tests / `20261022-025859-official-setup-checkout-cpu`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-025859-official-setup-checkout-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-025859-official-setup-checkout-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-025859-official-setup-checkout-cpu/summary.json)、[日志](logs/profile/debug/20261022-025859-official-setup-checkout-cpu.20261022-025949-7727e610-suite.launcher.log)、[状态](logs/profile/debug/20261022-025859-official-setup-checkout-cpu.20261022-025949-7727e610-suite.status)、[日志](logs/profile/debug/20261022-025859-official-setup-checkout-cpu.20261022-025949-7727e610-suite.launcher.log)。

- gemma-memory / `20261022-023053-target-retriever-handoff-fixed`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/README.md)、[运行](experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/run.json)、[汇总](experiments/debug/gemma-memory/20261022-023053-target-retriever-handoff-fixed/summary.json)、[日志](logs/profile/debug/20261022-023053-target-retriever-handoff-fixed.20261022-023053-fixed.launcher.log)、[状态](logs/profile/debug/20261022-023053-target-retriever-handoff-fixed.20261022-023053-fixed.status)。

- gemma-memory / `20261022-022641-worker-idle-release-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-022641-worker-idle-release-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-022641-worker-idle-release-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-022641-worker-idle-release-cpu/summary.json)、[日志](logs/profile/debug/20261022-022641-worker-idle-release-cpu.20261022-022801-regression.launcher.log)、[状态](logs/profile/debug/20261022-022641-worker-idle-release-cpu.20261022-022801-regression.status)。

- gemma-memory / `20261022-021610-target-retriever-handoff`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/README.md)、[运行](experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/run.json)、[汇总](experiments/debug/gemma-memory/20261022-021610-target-retriever-handoff/summary.json)、[日志](logs/profile/debug/20261022-021610-target-retriever-handoff.20261022-021610-joint.launcher.log)、[状态](logs/profile/debug/20261022-021610-target-retriever-handoff.20261022-021610-joint.status)。

- formal-controller-tests / `20261022-015143-smoke-max-turns-tdd-fd2d7d`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-015143-smoke-max-turns-tdd-fd2d7d/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-015143-smoke-max-turns-tdd-fd2d7d/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-015143-smoke-max-turns-tdd-fd2d7d/summary.json)、[日志](logs/profile/debug/20261022-015143-smoke-max-turns-tdd-fd2d7d.20261022-015237-green-0b90b7.launcher.log)、[状态](logs/profile/debug/20261022-015143-smoke-max-turns-tdd-fd2d7d.20261022-015237-green-0b90b7.status)。

- formal-tools-quality / `20261022-010041-formal-tools-quality`：issues_reproduced，exit=0；[目录](experiments/debug/formal-tools-quality/20261022-010041-formal-tools-quality/README.md)、[运行](experiments/debug/formal-tools-quality/20261022-010041-formal-tools-quality/run.json)、[汇总](experiments/debug/formal-tools-quality/20261022-010041-formal-tools-quality/summary.json)、[日志](logs/profile/debug/20261022-010041-formal-tools-quality.20261022-010041-74e662.launcher.log)。

- swe-oci-environments / `20261022-005420-swe-oci-manifest-cpu`：passed，exit=0；[目录](experiments/debug/swe-oci-environments/20261022-005420-swe-oci-manifest-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-005420-swe-oci-manifest-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-005420-swe-oci-manifest-cpu/summary.json)、[日志](logs/profile/debug/20261022-005420-swe-oci-manifest-cpu.20261022-005420-28073e.launcher.log)。
- swe-oci-environments / `20261022-005138-swe-oci-manifest-cpu`：failed，exit=1；[目录](experiments/debug/swe-oci-environments/20261022-005138-swe-oci-manifest-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-005138-swe-oci-manifest-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-005138-swe-oci-manifest-cpu/summary.json)、[日志](logs/profile/debug/20261022-005138-swe-oci-manifest-cpu.20261022-005138-07a819.launcher.log)。
- swe-oci-environments / `20261022-004812-swe-oci-manifest-cpu`：passed，exit=0；[目录](experiments/debug/swe-oci-environments/20261022-004812-swe-oci-manifest-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-004812-swe-oci-manifest-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-004812-swe-oci-manifest-cpu/summary.json)、[日志](logs/profile/debug/20261022-004812-swe-oci-manifest-cpu.20261022-004812-0198e4.launcher.log)。
- swe-oci-environments / `20261022-004806-swe-oci-manifest-cpu`：failed，exit=1；[目录](experiments/debug/swe-oci-environments/20261022-004806-swe-oci-manifest-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-004806-swe-oci-manifest-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-004806-swe-oci-manifest-cpu/summary.json)、[日志](logs/profile/debug/20261022-004806-swe-oci-manifest-cpu.20261022-004806-7bae21.launcher.log)。
- formal-tools / `20261022-005544-formal-tools-spec-review`：尚未生成汇总，exit=0；[目录](experiments/debug/formal-tools/20261022-005544-formal-tools-spec-review/README.md)、[运行](experiments/debug/formal-tools/20261022-005544-formal-tools-spec-review/run.json)、[汇总](experiments/debug/formal-tools/20261022-005544-formal-tools-spec-review/summary.json)、[日志](logs/profile/debug/20261022-005544-formal-tools-spec-review.20261022-005544-c776c7.launcher.log)、[状态](logs/profile/debug/20261022-005544-formal-tools-spec-review.20261022-005544-c776c7.status)。
- formal-runner-quality / `20261022-005107-formal-runner-quality`：尚未生成汇总，exit=0；[目录](experiments/debug/formal-runner-quality/20261022-005107-formal-runner-quality/README.md)、[运行](experiments/debug/formal-runner-quality/20261022-005107-formal-runner-quality/run.json)、[汇总](experiments/debug/formal-runner-quality/20261022-005107-formal-runner-quality/summary.json)、[日志](logs/profile/debug/20261022-005107-formal-runner-quality.20261022-005107-c90e7c.launcher.log)。
- formal-controller-tests / `20261022-005534-formal-controller-review-cpu`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-005534-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-005534-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-005534-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-005534-formal-controller-review-cpu.20261022-005534-60e21b.launcher.log)。
- formal-controller-tests / `20261022-005522-formal-controller-review-cpu`：failed，exit=1；[目录](experiments/debug/formal-controller-tests/20261022-005522-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-005522-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-005522-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-005522-formal-controller-review-cpu.20261022-005522-d027fa.launcher.log)。
- formal-controller-tests / `20261022-005512-formal-controller-review-cpu`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-005512-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-005512-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-005512-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-005512-formal-controller-review-cpu.20261022-005512-07c229.launcher.log)。
- formal-controller-tests / `20261022-005505-formal-controller-review-cpu`：failed，exit=1；[目录](experiments/debug/formal-controller-tests/20261022-005505-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-005505-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-005505-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-005505-formal-controller-review-cpu.20261022-005505-db2eac.launcher.log)。
- formal-controller-tests / `20261022-005450-formal-controller-review-cpu`：failed，exit=1；[目录](experiments/debug/formal-controller-tests/20261022-005450-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-005450-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-005450-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-005450-formal-controller-review-cpu.20261022-005450-3f4523.launcher.log)。
- formal-controller-tests / `20261022-004725-formal-controller-review-cpu`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-004725-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-004725-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-004725-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-004725-formal-controller-review-cpu.20261022-004725-7f8b53.launcher.log)。
- formal-controller-tests / `20261022-004627-formal-controller-review-cpu`：passed，exit=0；[目录](experiments/debug/formal-controller-tests/20261022-004627-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-004627-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-004627-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-004627-formal-controller-review-cpu.20261022-004627-eb89d8.launcher.log)。
- formal-controller-tests / `20261022-004603-formal-controller-review-cpu`：failed，exit=1；[目录](experiments/debug/formal-controller-tests/20261022-004603-formal-controller-review-cpu/README.md)、[运行](experiments/debug/formal-controller-tests/20261022-004603-formal-controller-review-cpu/run.json)、[汇总](experiments/debug/formal-controller-tests/20261022-004603-formal-controller-review-cpu/summary.json)、[日志](logs/profile/debug/20261022-004603-formal-controller-review-cpu.20261022-004603-d95ae7.launcher.log)。

- swe-oci-environments / `20261022-004049-swe-signal-cpu`：passed，exit=0；[目录](experiments/debug/swe-oci-environments/20261022-004049-swe-signal-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-004049-swe-signal-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-004049-swe-signal-cpu/summary.json)、[日志](logs/profile/debug/20261022-004049-swe-signal-cpu.20261022-004049-477eb3.launcher.log)。
- swe-oci-environments / `20261022-003936-swe-signal-cpu`：passed，exit=0；[目录](experiments/debug/swe-oci-environments/20261022-003936-swe-signal-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-003936-swe-signal-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-003936-swe-signal-cpu/summary.json)、[日志](logs/profile/debug/20261022-003936-swe-signal-cpu.20261022-003936-b16d13.launcher.log)。
- swe-oci-environments / `20261022-003923-swe-signal-cpu`：failed，exit=1；[目录](experiments/debug/swe-oci-environments/20261022-003923-swe-signal-cpu/README.md)、[运行](experiments/debug/swe-oci-environments/20261022-003923-swe-signal-cpu/run.json)、[汇总](experiments/debug/swe-oci-environments/20261022-003923-swe-signal-cpu/summary.json)、[日志](logs/profile/debug/20261022-003923-swe-signal-cpu.20261022-003923-e00b67.launcher.log)。
- stage1-formal-data / `20261022-002807-interlv-readonly-source-red`：见汇总，exit=1；[目录](experiments/debug/stage1-formal-data/20261022-002807-interlv-readonly-source-red/README.md)、[运行](experiments/debug/stage1-formal-data/20261022-002807-interlv-readonly-source-red/run.json)、[汇总](experiments/debug/stage1-formal-data/20261022-002807-interlv-readonly-source-red/summary.json)、[日志](logs/data/debug/20261022-002807-interlv-readonly-source-red.20261022-002807-05c3b475.launcher.log)。
- stage1-formal-data / `20261022-001120-stage1-formal-data-red`：见汇总，exit=1；[目录](experiments/debug/stage1-formal-data/20261022-001120-stage1-formal-data-red/README.md)、[运行](experiments/debug/stage1-formal-data/20261022-001120-stage1-formal-data-red/run.json)、[汇总](experiments/debug/stage1-formal-data/20261022-001120-stage1-formal-data-red/summary.json)、[日志](logs/data/debug/20261022-001120-stage1-formal-data-red.20261022-001120-b2700630.launcher.log)。
- gemma-memory / `20261022-004004-gemma-integrated-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-004004-gemma-integrated-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-004004-gemma-integrated-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-004004-gemma-integrated-cpu/summary.json)、[日志](logs/profile/debug/20261022-004004-gemma-integrated-cpu.20261022-004004-c13eb0.launcher.log)。
- gemma-memory / `20261022-003937-gemma-integrated-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-003937-gemma-integrated-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003937-gemma-integrated-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003937-gemma-integrated-cpu/summary.json)、[日志](logs/profile/debug/20261022-003937-gemma-integrated-cpu.20261022-003937-84b088.launcher.log)。
- gemma-memory / `20261022-003902-agent-request-prefix-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-003902-agent-request-prefix-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003902-agent-request-prefix-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003902-agent-request-prefix-cpu/summary.json)、[日志](logs/profile/debug/20261022-003902-agent-request-prefix-cpu.20261022-003902-71dfea.launcher.log)。
- gemma-memory / `20261022-003853-agent-request-prefix-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-003853-agent-request-prefix-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003853-agent-request-prefix-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003853-agent-request-prefix-cpu/summary.json)、[日志](logs/profile/debug/20261022-003853-agent-request-prefix-cpu.20261022-003853-c245f7.launcher.log)。
- gemma-memory / `20261022-003843-gemma-aggregate-timing-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-003843-gemma-aggregate-timing-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003843-gemma-aggregate-timing-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003843-gemma-aggregate-timing-cpu/summary.json)、[日志](logs/profile/debug/20261022-003843-gemma-aggregate-timing-cpu.20261022-003843-a34a24.launcher.log)。
- gemma-memory / `20261022-003816-gemma-aggregate-timing-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-003816-gemma-aggregate-timing-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003816-gemma-aggregate-timing-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003816-gemma-aggregate-timing-cpu/summary.json)、[日志](logs/profile/debug/20261022-003816-gemma-aggregate-timing-cpu.20261022-003816-adb415.launcher.log)。
- gemma-memory / `20261022-003757-gemma-aggregate-timing-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-003757-gemma-aggregate-timing-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003757-gemma-aggregate-timing-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003757-gemma-aggregate-timing-cpu/summary.json)、[日志](logs/profile/debug/20261022-003757-gemma-aggregate-timing-cpu.20261022-003757-2f49e0.launcher.log)。
- gemma-memory / `20261022-003405-gemma-aggregate-timing-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-003405-gemma-aggregate-timing-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-003405-gemma-aggregate-timing-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-003405-gemma-aggregate-timing-cpu/summary.json)、[日志](logs/profile/debug/20261022-003405-gemma-aggregate-timing-cpu.20261022-003405-de1061.launcher.log)。
- gemma-memory / `20261022-002828-gemma-aggregate-timing-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-002828-gemma-aggregate-timing-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-002828-gemma-aggregate-timing-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002828-gemma-aggregate-timing-cpu/summary.json)、[日志](logs/profile/debug/20261022-002828-gemma-aggregate-timing-cpu.20261022-002828-945843.launcher.log)。
- gemma-memory / `20261022-002739-gemma-fp32-efficient-attention`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-002739-gemma-fp32-efficient-attention/README.md)、[运行](experiments/debug/gemma-memory/20261022-002739-gemma-fp32-efficient-attention/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002739-gemma-fp32-efficient-attention/summary.json)、[日志](logs/profile/debug/20261022-002739-gemma-fp32-efficient-attention.20261022-002739-b4d575.launcher.log)、[状态](logs/profile/debug/20261022-002739-gemma-fp32-efficient-attention.20261022-002739-b4d575.status)。
- gemma-memory / `20261022-002422-gemma-rolling-cache-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-002422-gemma-rolling-cache-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-002422-gemma-rolling-cache-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002422-gemma-rolling-cache-cpu/summary.json)、[日志](logs/profile/debug/20261022-002422-gemma-rolling-cache-cpu.20261022-002422-434519.launcher.log)。
- gemma-memory / `20261022-002346-gemma-rolling-cache-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-002346-gemma-rolling-cache-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-002346-gemma-rolling-cache-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002346-gemma-rolling-cache-cpu/summary.json)、[日志](logs/profile/debug/20261022-002346-gemma-rolling-cache-cpu.20261022-002346-fc7f75.launcher.log)。

- gemma-memory / `20261022-002126-gemma-rolling-cache-cpu`：passed，exit=0；[目录](experiments/debug/gemma-memory/20261022-002126-gemma-rolling-cache-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-002126-gemma-rolling-cache-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002126-gemma-rolling-cache-cpu/summary.json)、[日志](logs/profile/debug/20261022-002126-gemma-rolling-cache-cpu.20261022-002126-d99c0f.launcher.log)。
- gemma-memory / `20261022-002054-gemma-rolling-cache-cpu`：failed，exit=1；[目录](experiments/debug/gemma-memory/20261022-002054-gemma-rolling-cache-cpu/README.md)、[运行](experiments/debug/gemma-memory/20261022-002054-gemma-rolling-cache-cpu/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002054-gemma-rolling-cache-cpu/summary.json)、[日志](logs/profile/debug/20261022-002054-gemma-rolling-cache-cpu.20261022-002054-48dd7f.launcher.log)。
- gemma-memory / `20261022-002005-gemma-rolling-cache-red`：expected_red，exit=1；[目录](experiments/debug/gemma-memory/20261022-002005-gemma-rolling-cache-red/README.md)、[运行](experiments/debug/gemma-memory/20261022-002005-gemma-rolling-cache-red/run.json)、[汇总](experiments/debug/gemma-memory/20261022-002005-gemma-rolling-cache-red/summary.json)、[日志](logs/profile/debug/20261022-002005-gemma-rolling-cache-red.20261022-002005-050b3c.launcher.log)。

### 20261021-235757-interlv-timeout-retry

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-235757-interlv-timeout-retry` | [目录](experiments/debug/agent-action-policy/20261021-235757-interlv-timeout-retry/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-235757-interlv-timeout-retry/summary.json)；119项CPU及独立复核通过：120秒请求、首次加3次超时重试、成功选择与失败成本保留；无GPU轨迹 | [日志](logs/profile/debug/20261021-235757-interlv-timeout-retry.20261022-000618-green-regression.launcher.log)、[状态](logs/profile/debug/20261021-235757-interlv-timeout-retry.20261022-000618-green-regression.status)；exit=0 |

### 20261021-231620-gemma-native-tools-paired

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-231620-gemma-native-tools-paired` | [目录](experiments/debug/agent-action-policy/20261021-231620-gemma-native-tools-paired/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-231620-gemma-native-tools-paired/summary.json)；仅CPU模板准备通过；GPU0，统计不可测量处理修正后使用新独立运行，原准备记录保留 | [日志](logs/profile/debug/20261021-231620-gemma-native-tools-paired.20261021-231912-preflight.launcher.log)、[状态](logs/profile/debug/20261021-231620-gemma-native-tools-paired.20261021-231912-preflight.status)；exit=0 |

### 20261021-232025-gemma-native-tools-paired

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-232025-gemma-native-tools-paired` | [目录](experiments/debug/agent-action-policy/20261021-232025-gemma-native-tools-paired/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-232025-gemma-native-tools-paired/summary.json)；4次固定观察对照正常结束，原生协议仍为空thought | [日志](logs/profile/debug/20261021-232025-gemma-native-tools-paired.20261021-232025-gpu.launcher.log)、[状态](logs/profile/debug/20261021-232025-gemma-native-tools-paired.20261021-232025-gpu.status)；exit=0 |

### 20261021-231722-gemma-native-driver-tdd

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-231722-gemma-native-driver-tdd` | [目录](experiments/debug/agent-action-policy/20261021-231722-gemma-native-driver-tdd/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-231722-gemma-native-driver-tdd/summary.json)；77项CPU通过，三个原生工具入口接线 | [日志](logs/profile/debug/20261021-231722-gemma-native-driver-tdd.20261021-231911-green-22e499.launcher.log)、[状态](logs/profile/debug/20261021-231722-gemma-native-driver-tdd.20261021-231911-green-22e499.status)；exit=0 |

### 20261021-231247-gemma-native-tool-core

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-231247-gemma-native-tool-core` | [目录](experiments/debug/agent-action-policy/20261021-231247-gemma-native-tool-core/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-231247-gemma-native-tool-core/summary.json)；49项CPU通过，原生工具与思考续接核心 | [核心日志](logs/profile/debug/20261021-231247-gemma-native-tool-core.20261021-231642-654908-green-core-json.launcher.log)、[核心状态](logs/profile/debug/20261021-231247-gemma-native-tool-core.20261021-231642-654908-green-core-json.status)、[模板日志](logs/profile/debug/20261021-231247-gemma-native-tool-core.20261021-231645-391003-green-actual-template.launcher.log)、[模板状态](logs/profile/debug/20261021-231247-gemma-native-tool-core.20261021-231645-391003-green-actual-template.status)；exit=0 |

### 20261021-230158-interlv-short-thinking-diagnosis

| RUN_TAG | 结果 | 日志与状态 |
| --- | --- | --- |
| `20261021-230158-interlv-short-thinking-diagnosis` | [诊断](experiments/debug/agent-action-policy/20261021-230158-interlv-short-thinking-diagnosis/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-230158-interlv-short-thinking-diagnosis/summary.json)；7/7实际输入哈希匹配，后6轮主动空thought，2/4/6轮仅纠错重发；原生工具协议差异已证实，长度因果待验证 | [日志](logs/profile/debug/20261021-230158-interlv-short-thinking-diagnosis.20261021-230158-cpu.launcher.log)、[状态](logs/profile/debug/20261021-230158-interlv-short-thinking-diagnosis.20261021-230158-cpu.status)；exit=0，0次新生成 |

### 20261021-222012-gemma-native-tool-parser

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-222012-gemma-native-tool-parser` | [运行目录](experiments/debug/agent-action-policy/20261021-222012-gemma-native-tool-parser/README.md)；128项CPU通过；11条历史输出审计10条可解析、1条合法拒绝，保留2040 token，0次新增生成/工具执行 | [日志](logs/profile/debug/20261021-222012-gemma-native-tool-parser.20261021-222935-native-grammar-regression.launcher.log)、[状态](logs/profile/debug/20261021-222012-gemma-native-tool-parser.20261021-222935-native-grammar-regression.status)；exit=0 |


### 20261021-220958-gemma-thinking-core

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-220958-gemma-thinking-core` | [运行目录](experiments/debug/agent-action-policy/20261021-220958-gemma-thinking-core/README.md)；原生thinking核心：119项回归通过，回放预算后续18项通过；无GPU | [日志](logs/profile/debug/20261021-220958-gemma-thinking-core.20261021-221227-replay-budget-green.launcher.log)、[状态](logs/profile/debug/20261021-220958-gemma-thinking-core.20261021-221227-replay-budget-green.status) |


### 20261021-220915-gemma-thinking-drivers

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-220915-gemma-thinking-drivers` | [运行目录](experiments/debug/agent-action-policy/20261021-220915-gemma-thinking-drivers/README.md)；v4驱动/Agent隔离检查76项通过；历史83项及组合检查失败、一次错误模块名调用均保留 | [日志](logs/profile/debug/20261021-220915-gemma-thinking-drivers.20261021-223203-native-v4-drivers.launcher.log)、[状态](logs/profile/debug/20261021-220915-gemma-thinking-drivers.20261021-223203-native-v4-drivers.status)；exit=0 |


### Agent 输出预算 20261021-220347-agent-output-budget-32k

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-220347-agent-output-budget-32k` | [运行目录](experiments/debug/agent-action-policy/20261021-220347-agent-output-budget-32k/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-220347-agent-output-budget-32k/summary.json)；80项CPU检查通过，32768输出/65536上下文；未启用thinking、未运行GPU | [日志](logs/profile/debug/20261021-220347-agent-output-budget-32k.20261021-220612-green2.launcher.log)、[状态](logs/profile/debug/20261021-220347-agent-output-budget-32k.20261021-220612-green2.status)；exit=0，早期失败阶段保留在run.json |


### 20261021-212802-interlv-stateful-fault-red

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-212802-interlv-stateful-fault-red` | [运行目录](experiments/debug/interlv-resources/20261021-212802-interlv-stateful-fault-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-212802-interlv-stateful-fault-red/summary.json)；failed，36项CPU | [日志](logs/profile/debug/20261021-212802-interlv-stateful-fault-red.20261021-212802-cpu.launcher.log)、[状态](logs/profile/debug/20261021-212802-interlv-stateful-fault-red.20261021-212802-cpu.status)；exit=1 |

### 20261021-212512-interlv-stateful-tools-red

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-212512-interlv-stateful-tools-red` | [运行目录](experiments/debug/interlv-resources/20261021-212512-interlv-stateful-tools-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-212512-interlv-stateful-tools-red/summary.json)；failed，32项CPU | [日志](logs/profile/debug/20261021-212512-interlv-stateful-tools-red.20261021-212512-cpu.launcher.log)、[状态](logs/profile/debug/20261021-212512-interlv-stateful-tools-red.20261021-212512-cpu.status)；exit=1 |

### InterLV 首轮输入诊断

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-153736-interlv-input-provenance-check` | [运行目录](experiments/debug/agent-action-policy/20261021-153736-interlv-input-provenance-check/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-153736-interlv-input-provenance-check/summary.json)；CPU诊断完成，提示完整进入实际输入，上游初始无图；严格Agent问题仍未解决 | [日志](logs/profile/debug/20261021-153736-interlv-input-provenance-check.20261021-153749-cpu.launcher.log)、[状态](logs/profile/debug/20261021-153736-interlv-input-provenance-check.20261021-153749-cpu.status)；exit=0 |
| `20261021-153619-interlv-initial-input-audit` | [运行目录](experiments/debug/agent-action-policy/20261021-153619-interlv-initial-input-audit/README.md)、[汇总](experiments/debug/agent-action-policy/20261021-153619-interlv-initial-input-audit/summary.json)；诊断脚本与旧run字段不兼容，保留失败记录 | [日志](logs/profile/debug/20261021-153619-interlv-initial-input-audit.20261021-153709-cpu.launcher.log)、[状态](logs/profile/debug/20261021-153619-interlv-initial-input-audit.20261021-153709-cpu.status)；exit=1 |

### 20261021-152351-interlv-additional-scope-red

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-152351-interlv-additional-scope-red` | [运行目录](experiments/debug/interlv-resources/20261021-152351-interlv-additional-scope-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-152351-interlv-additional-scope-red/summary.json)；failed，exit=1，2项CPU | [日志](logs/profile/debug/20261021-152351-interlv-additional-scope-red.20261021-152351-initial.launcher.log)、[状态](logs/profile/debug/20261021-152351-interlv-additional-scope-red.20261021-152351-initial.status) |

### InterLV追加轨迹协议 20261021-152057-interlv-additional-red

| RUN_TAG | 结果 | 日志与状态 |
| --- | --- | --- |
| `20261021-152057-interlv-additional-red` | [汇总](experiments/debug/interlv-resources/20261021-152057-interlv-additional-red/summary.json)、[运行目录](experiments/debug/interlv-resources/20261021-152057-interlv-additional-red/README.md)；failed，3项 | [日志](logs/profile/debug/20261021-152057-interlv-additional-red.20261021-152057-initial.launcher.log)、[状态](logs/profile/debug/20261021-152057-interlv-additional-red.20261021-152057-initial.status) |

### InterLV 回放图片配置

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144906-interlv-replay-pixels-red` | [运行目录](experiments/debug/decode-consistency/20261021-144906-interlv-replay-pixels-red/README.md)、[汇总](experiments/debug/decode-consistency/20261021-144906-interlv-replay-pixels-red/summary.json)；failed | [日志](logs/profile/debug/20261021-144906-interlv-replay-pixels-red.20261021-144906-initial.launcher.log)、[状态](logs/profile/debug/20261021-144906-interlv-replay-pixels-red.20261021-144906-initial.status) |

### InterLV 后续批量验证

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-144311-interlv-batch-cap-red` | [运行目录](experiments/debug/interlv-resources/20261021-144311-interlv-batch-cap-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-144311-interlv-batch-cap-red/summary.json)；failed, exit=1 | [日志](logs/profile/debug/20261021-144311-interlv-batch-cap-red.20261021-144311-initial.launcher.log)、[状态](logs/profile/debug/20261021-144311-interlv-batch-cap-red.20261021-144311-initial.status) |

### InterLV 批量编码与文本阶段保存

| RUN_TAG | 结果 | 日志和状态 |
| --- | --- | --- |
| `20261021-143600-interlv-patch-kernels` | [运行目录](experiments/debug/interlv-resources/20261021-143600-interlv-patch-kernels/README.md)、[汇总](experiments/debug/interlv-resources/20261021-143600-interlv-patch-kernels/summary.json)；diagnostic_completed, exit=0 | [日志](logs/profile/debug/20261021-143600-interlv-patch-kernels.20261021-143600-initial.launcher.log)、[状态](logs/profile/debug/20261021-143600-interlv-patch-kernels.20261021-143600-initial.status) |
| `20261021-143814-interlv-batch-red` | [运行目录](experiments/debug/interlv-resources/20261021-143814-interlv-batch-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-143814-interlv-batch-red/summary.json)；failed, exit=1 | [日志](logs/profile/debug/20261021-143814-interlv-batch-red.20261021-143814-initial.launcher.log)、[状态](logs/profile/debug/20261021-143814-interlv-batch-red.20261021-143814-initial.status) |

### InterLV 单项缺图排除与索引

| RUN_TAG | 结果与运行信息 | 日志和状态 |
| --- | --- | --- |
| `20261021-141907-interlv-exclusion-red` | [运行目录](experiments/debug/interlv-resources/20261021-141907-interlv-exclusion-red/README.md)、[汇总](experiments/debug/interlv-resources/20261021-141907-interlv-exclusion-red/summary.json)；expected_feature_gaps, exit=1 | [日志](logs/data/debug/20261021-141907-interlv-exclusion-red.20261021-141907-initial.launcher.log)；[状态](logs/data/debug/20261021-141907-interlv-exclusion-red.20261021-141907-initial.status) |
| `20261021-142206-interlv-exclusion-red-provenance` | [运行目录](experiments/debug/interlv-resources/20261021-142206-interlv-exclusion-red-provenance/README.md)、[汇总](experiments/debug/interlv-resources/20261021-142206-interlv-exclusion-red-provenance/summary.json)；failed, exit=1 | [日志](logs/data/debug/20261021-142206-interlv-exclusion-red-provenance.20261021-142206-initial.launcher.log)；[状态](logs/data/debug/20261021-142206-interlv-exclusion-red-provenance.20261021-142206-initial.status) |

### 默认解码配置诊断

| 主题与 RUN_TAG | 用途及结果 | 日志与状态 |
| --- | --- | --- |
| decode-consistency / `20261021-141025-decode-defaults-regression` | 复现旧默认配置，预期断言失败；[汇总](experiments/debug/decode-consistency/20261021-141025-decode-defaults-regression/summary.json)、[修改前快照](experiments/debug/decode-consistency/20261021-141025-decode-defaults-regression/results/README.md) | [日志](logs/eval/debug/20261021-141025-decode-defaults-regression.20261021-141025-initial.launcher.log)、[状态](logs/eval/debug/20261021-141025-decode-defaults-regression.20261021-141025-initial.status)（exit_code=1） |

### InterLV 资源诊断

| RUN_TAG | 结果与运行信息 | 日志和退出状态 |
| --- | --- | --- |
| `20261021-143250-interlv-image-encoder-stages` | [运行](experiments/debug/interlv-resources/20261021-143250-interlv-image-encoder-stages/run.json)、[汇总](experiments/debug/interlv-resources/20261021-143250-interlv-image-encoder-stages/summary.json)；passed，exit=0 | [日志](logs/profile/debug/20261021-143250-interlv-image-encoder-stages.20261021-143250-initial.launcher.log)、[状态](logs/profile/debug/20261021-143250-interlv-image-encoder-stages.20261021-143250-initial.status) |
| `20261021-143050-interlv-index-stack` | [运行](experiments/debug/interlv-resources/20261021-143050-interlv-index-stack/run.json)、[汇总](experiments/debug/interlv-resources/20261021-143050-interlv-index-stack/summary.json)；stack_probe_finished，exit=124 | [日志](logs/profile/debug/20261021-143050-interlv-index-stack.20261021-143050-initial.launcher.log)、[状态](logs/profile/debug/20261021-143050-interlv-index-stack.20261021-143050-initial.status) |
| `20261021-143006-interlv-image-preprocess-threads` | [运行](experiments/debug/interlv-resources/20261021-143006-interlv-image-preprocess-threads/run.json)、[汇总](experiments/debug/interlv-resources/20261021-143006-interlv-image-preprocess-threads/summary.json)；diagnosed，exit=0 | [日志](logs/profile/debug/20261021-143006-interlv-image-preprocess-threads.20261021-143006-initial.launcher.log)、[状态](logs/profile/debug/20261021-143006-interlv-image-preprocess-threads.20261021-143006-initial.status) |
| `20261021-121525-interlv-refill-diagnosis` | [运行](experiments/debug/interlv-resources/20261021-121525-interlv-refill-diagnosis/run.json)、[汇总](experiments/debug/interlv-resources/20261021-121525-interlv-refill-diagnosis/summary.json)；diagnosed，exit=0 | [日志](logs/data/debug/20261021-121525-interlv-refill-diagnosis.20261021-121525-initial.launcher.log)、[状态](logs/data/debug/20261021-121525-interlv-refill-diagnosis.20261021-121525-initial.status) |
| `20261021-123330-interlv-entity-redirect-probe` | [运行](experiments/debug/interlv-resources/20261021-123330-interlv-entity-redirect-probe/run.json)、[汇总](experiments/debug/interlv-resources/20261021-123330-interlv-entity-redirect-probe/summary.json)；checked，exit=0 | [日志](logs/data/debug/20261021-123330-interlv-entity-redirect-probe.20261021-123330-initial.launcher.log)、[状态](logs/data/debug/20261021-123330-interlv-entity-redirect-probe.20261021-123330-initial.status) |


| 主题与 RUN_TAG | 用途及结果 | 日志与状态 |
| --- | --- | --- |
| web-network / `20261021-113045-doh-public-resolver` | 通过：公开工程域名A/AAAA两次HTTPS DNS回复有效，零模型调用；[汇总](experiments/debug/web-network/20261021-113045-doh-public-resolver/summary.json) | [日志](logs/data/debug/20261021-113045-doh-public-resolver.20261021-113045-5a51860c.launcher.log)、[退出状态](logs/data/debug/20261021-113045-doh-public-resolver.20261021-113045-5a51860c.status)（exit_code=0） |
| web-network / `20261021-112601-result-access-evidence-review` | 离线复核通过：同URL代理路径下载1269673字节PDF，16000字符观察与原始PDF重建完全一致；确认DNS障碍和检查器误判；[汇总](experiments/debug/web-network/20261021-112601-result-access-evidence-review/summary.json)、[目录](experiments/debug/web-network/20261021-112601-result-access-evidence-review/README.md) | [日志](logs/data/debug/20261021-112601-result-access-evidence-review.20261021-112601-a22cdeba.launcher.log)、[退出状态](logs/data/debug/20261021-112601-result-access-evidence-review.20261021-112601-a22cdeba.status)（exit_code=0） |
| web-network / `20261021-112359-selected-result-proxy-access` | 工具访问成功：同URL精确主机代理DNS返回HTTP200和PDF；诊断脚本仅识别HTML导致误判，原退出1保留；[汇总](experiments/debug/web-network/20261021-112359-selected-result-proxy-access/summary.json)、[目录](experiments/debug/web-network/20261021-112359-selected-result-proxy-access/README.md) | [日志](logs/data/debug/20261021-112359-selected-result-proxy-access.20261021-112359-990b5205.launcher.log)、[退出状态](logs/data/debug/20261021-112359-selected-result-proxy-access.20261021-112359-990b5205.status)（exit_code=1） |
| web-network / `20261021-112231-selected-result-access` | 失败：模型选中结果URL本地DNS解析错误，0字节、无HTTP响应；[汇总](experiments/debug/web-network/20261021-112231-selected-result-access/summary.json)、[目录](experiments/debug/web-network/20261021-112231-selected-result-access/README.md) | [日志](logs/data/debug/20261021-112231-selected-result-access.20261021-112231-d438ebba.launcher.log)、[退出状态](logs/data/debug/20261021-112231-selected-result-access.20261021-112231-d438ebba.status)（exit_code=1） |
| agent-action-policy / `20261021-105651-qwen-search-loop-policy` | 诊断完成：早期历史改为访问已观察结果URL，晚期仍重复搜索；通用提示未在两例同时有效，0在线工具；[汇总](experiments/debug/agent-action-policy/20261021-105651-qwen-search-loop-policy/summary.json)、[复核](experiments/debug/agent-action-policy/20261021-105651-qwen-search-loop-policy/results/evidence-check.json) | [日志](logs/profile/debug/20261021-105651-qwen-search-loop-policy.20261021-105651-ba8353c5.launcher.log)、[退出状态](logs/profile/debug/20261021-105651-qwen-search-loop-policy.20261021-105651-ba8353c5.status)（exit_code=0） |
| qwen-memory / `20261021-104301-qwen-persistent-memory` | 通过：GPU3七请求、单次加载，峰值37.304GiB/预留39.826GiB，重复请求无显存累积，4+2输出一致；[分析](experiments/debug/qwen-memory/20261021-104301-qwen-persistent-memory/README.md)、[汇总](experiments/debug/qwen-memory/20261021-104301-qwen-persistent-memory/summary.json) | [日志](logs/profile/debug/20261021-104301-qwen-persistent-memory.20261021-104301-55a39281.launcher.log)、[退出状态](logs/profile/debug/20261021-104301-qwen-persistent-memory.20261021-104301-55a39281.status)（exit_code=0） |
| qwen-memory / `20261021-103654-qwen-persistent-memory` | 失败：诊断脚本名遮蔽标准库，模型加载前退出；修正后另建独立运行；[配置](experiments/debug/qwen-memory/20261021-103654-qwen-persistent-memory/run.json)、[目录](experiments/debug/qwen-memory/20261021-103654-qwen-persistent-memory/README.md)、[汇总](experiments/debug/qwen-memory/20261021-103654-qwen-persistent-memory/summary.json) | [日志](logs/profile/debug/20261021-103654-qwen-persistent-memory.20261021-103654-ac4591d9.launcher.log)、[退出状态](logs/profile/debug/20261021-103654-qwen-persistent-memory.20261021-103654-ac4591d9.status) |
| gemma-logit-differences / `20261021-092743-gemma-mmbc-float32-aligned-logits` | 诊断完成：文本/草稿FP32、视觉BF16，32token一致；完整矩阵待验收；[配置](experiments/debug/gemma-logit-differences/20261021-092743-gemma-mmbc-float32-aligned-logits/run.json)、[汇总](experiments/debug/gemma-logit-differences/20261021-092743-gemma-mmbc-float32-aligned-logits/summary.json) | [日志](logs/profile/debug/20261021-092743-gemma-mmbc-float32-aligned-logits.20261021-092743-c466440f.launcher.log)、[退出状态](logs/profile/debug/20261021-092743-gemma-mmbc-float32-aligned-logits.20261021-092743-c466440f.status)（exit_code=0） |
| gemma-logit-differences / `20261021-092743-gemma-mmbc-float16-aligned-logits` | 诊断完成：FP16同前缀在token索引13分歧，AR候选同分；不是解码验收；[配置](experiments/debug/gemma-logit-differences/20261021-092743-gemma-mmbc-float16-aligned-logits/run.json)、[汇总](experiments/debug/gemma-logit-differences/20261021-092743-gemma-mmbc-float16-aligned-logits/summary.json) | [日志](logs/profile/debug/20261021-092743-gemma-mmbc-float16-aligned-logits.20261021-092743-704375e4.launcher.log)、[退出状态](logs/profile/debug/20261021-092743-gemma-mmbc-float16-aligned-logits.20261021-092743-704375e4.status)（exit_code=0） |
| web-network / `20261021-092139-search-public-endpoints` | 诊断完成：Bing RSS仍无关，Yahoo跳转失败，DuckDuckGo lite返回匹配完整公共查询的结果；[配置](experiments/debug/web-network/20261021-092139-search-public-endpoints/run.json)、[汇总](experiments/debug/web-network/20261021-092139-search-public-endpoints/summary.json) | [日志](logs/data/debug/20261021-092139-search-public-endpoints.20261021-092139-ee3e0551.launcher.log)、[退出状态](logs/data/debug/20261021-092139-search-public-endpoints.20261021-092139-ee3e0551.status)（exit_code=0） |
| web-network / `20261021-092017-search-query-localization` | 诊断完成：空格编码未改善Bing相关性，英文区域触发跳转循环，Google要求JS；[配置](experiments/debug/web-network/20261021-092017-search-query-localization/run.json)、[汇总](experiments/debug/web-network/20261021-092017-search-query-localization/summary.json) | [日志](logs/data/debug/20261021-092017-search-query-localization.20261021-092017-1cc1fad6.launcher.log)、[退出状态](logs/data/debug/20261021-092017-search-query-localization.20261021-092017-1cc1fad6.status)（exit_code=0） |
| web-network / `20261021-030026-public-search-access` | DuckDuckGo人机验证与Bing区域跳转DNS失败；[汇总](experiments/debug/web-network/20261021-030026-public-search-access/summary.json)、[核验](experiments/debug/web-network/20261021-030026-public-search-access/results/evidence-check.json) | [日志](logs/data/debug/20261021-030026-public-search-access.20261021-030026-ae8de681.launcher.log)、[退出状态1](logs/data/debug/20261021-030026-public-search-access.20261021-030026-ae8de681.status) |
| web-network / `20261021-030148-bing-regional-search-access` | 两个区域入口HTTP200，检查10条网页结构和35条图片候选；仅传输诊断；[汇总](experiments/debug/web-network/20261021-030148-bing-regional-search-access/summary.json)、[核验](experiments/debug/web-network/20261021-030148-bing-regional-search-access/results/evidence-check.json) | [日志](logs/data/debug/20261021-030148-bing-regional-search-access.20261021-030148-421377ed.launcher.log)、[退出状态0](logs/data/debug/20261021-030148-bing-regional-search-access.20261021-030148-421377ed.status) |
| web-network / `20261021-023954-web-dns-resolution` | 外部权限环境下仍为EAI_AGAIN，未恢复本地DNS；[配置](experiments/debug/web-network/20261021-023954-web-dns-resolution/run.json)、[汇总](experiments/debug/web-network/20261021-023954-web-dns-resolution/summary.json) | [日志](logs/data/debug/20261021-023954-web-dns-resolution.20261021-023954-b8573d66.launcher.log)、[退出状态1](logs/data/debug/20261021-023954-web-dns-resolution.20261021-023954-b8573d66.status) |
| qwen-logit-differences / `20261021-010232-qwen-logit-differences` | 诊断证据已保存（不代表矩阵通过）；[配置](experiments/debug/qwen-logit-differences/20261021-010232-qwen-logit-differences/run.json)、[汇总](experiments/debug/qwen-logit-differences/20261021-010232-qwen-logit-differences/summary.json) | [日志](logs/profile/debug/20261021-010232-qwen-logit-differences.20261021-010232-initial.launcher.log)、[退出状态](logs/profile/debug/20261021-010232-qwen-logit-differences.20261021-010232-initial.status) |
| qwen-logit-differences / `20261021-010416-qwen-prefix-paths` | 诊断证据已保存（不代表矩阵通过）；[配置](experiments/debug/qwen-logit-differences/20261021-010416-qwen-prefix-paths/run.json)、[汇总](experiments/debug/qwen-logit-differences/20261021-010416-qwen-prefix-paths/summary.json) | [日志](logs/profile/debug/20261021-010416-qwen-prefix-paths.20261021-010416-initial.launcher.log)、[退出状态](logs/profile/debug/20261021-010416-qwen-prefix-paths.20261021-010416-initial.status) |
| qwen-logit-differences / `20261021-010533-qwen-fp16-diagnostic` | 诊断证据已保存（不代表矩阵通过）；[配置](experiments/debug/qwen-logit-differences/20261021-010533-qwen-fp16-diagnostic/run.json)、[汇总](experiments/debug/qwen-logit-differences/20261021-010533-qwen-fp16-diagnostic/summary.json) | [日志](logs/profile/debug/20261021-010533-qwen-fp16-diagnostic.20261021-010533-initial.launcher.log)、[退出状态](logs/profile/debug/20261021-010533-qwen-fp16-diagnostic.20261021-010533-initial.status) |
| qwen-logit-differences / `20261021-010725-qwen-fp32-prefix` | 失败：显存不足；[配置](experiments/debug/qwen-logit-differences/20261021-010725-qwen-fp32-prefix/run.json)、[汇总](experiments/debug/qwen-logit-differences/20261021-010725-qwen-fp32-prefix/summary.json) | [日志](logs/profile/debug/20261021-010725-qwen-fp32-prefix.20261021-010725-initial.launcher.log)、[退出状态](logs/profile/debug/20261021-010725-qwen-fp32-prefix.20261021-010725-initial.status) |
| qwen-logit-differences / `20261021-010856-qwen-fp32-staged` | 诊断证据已保存（不代表矩阵通过）；[配置](experiments/debug/qwen-logit-differences/20261021-010856-qwen-fp32-staged/run.json)、[汇总](experiments/debug/qwen-logit-differences/20261021-010856-qwen-fp32-staged/summary.json) | [日志](logs/profile/debug/20261021-010856-qwen-fp32-staged.20261021-010856-initial.launcher.log)、[退出状态](logs/profile/debug/20261021-010856-qwen-fp32-staged.20261021-010856-initial.status) |
| gemma-logit-differences / `20261021-012744-gemma-prefix-logits` | 同前缀BF16隐藏状态/argmax分歧已复现，FP32输出头不能修复；[汇总](experiments/debug/gemma-logit-differences/20261021-012744-gemma-prefix-logits/summary.json) | [日志](logs/profile/debug/20261021-012744-gemma-prefix-logits.20261021-012744-initial.launcher.log)、[退出状态 0](logs/profile/debug/20261021-012744-gemma-prefix-logits.20261021-012744-initial.status) |
| gemma-logit-differences / `20261021-013014-gemma-fp16-prefix` | FP16单请求AR/EAGLE32token一致，logits有限，仅诊断；[汇总](experiments/debug/gemma-logit-differences/20261021-013014-gemma-fp16-prefix/summary.json) | [日志](logs/profile/debug/20261021-013014-gemma-fp16-prefix.20261021-013014-initial.launcher.log)、[退出状态0](logs/profile/debug/20261021-013014-gemma-fp16-prefix.20261021-013014-initial.status) |
| gemma-logit-differences / `20261021-013842-gemma-fp16-image-nonfinite` | 已定位视觉patch_dense输出溢出，权重有限；诊断不代表解码通过；[汇总](experiments/debug/gemma-logit-differences/20261021-013842-gemma-fp16-image-nonfinite/summary.json) | [日志](logs/profile/debug/20261021-013842-gemma-fp16-image-nonfinite.20261021-013842-initial.launcher.log)、[退出状态0](logs/profile/debug/20261021-013842-gemma-fp16-image-nonfinite.20261021-013842-initial.status) |
| gemma-logit-differences / `20261021-014049-gemma-mixed-vision-prefill` | 视觉BF16/文本FP16单图预填充各模块有限，1token成功；非完整解码验收；[汇总](experiments/debug/gemma-logit-differences/20261021-014049-gemma-mixed-vision-prefill/summary.json) | [日志](logs/profile/debug/20261021-014049-gemma-mixed-vision-prefill.20261021-014049-initial.launcher.log)、[退出状态0](logs/profile/debug/20261021-014049-gemma-mixed-vision-prefill.20261021-014049-initial.status) |

## 新增产物的位置

结果按 `experiments/<run_type>/<topic>/<RUN_TAG>/` 归档；日志按 `logs/<purpose>/<run_type>/` 组织。可复用数据、缓存和单次运行临时内容分别按项目规范放入 `data/`、`cache/` 和 `tmp/`。仅在有实际内容时创建这些目录，并在本索引补充真实入口及直接子目录的用途。




2026-10-22 15:01:44 +08:00：按用户要求停止；控制器退出130，所属worker和tmux会话均已退出。已开始1个运行项，完成0个；已有输出、日志和指标保留，未经重新授权不续跑。 [停止记录](experiments/formal/stage1-live-agent/20261022-145628-stage1-gemma-2048-queryreuse/user-stop-request.json)。



### smoke: BALROG reproduction `20261022-190929-balrog-reproduction-check-3e7840`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261022-190929-balrog-reproduction-check-3e7840/run.json), [summary](experiments/smoke/balrog-reproduction/20261022-190929-balrog-reproduction-check-3e7840/summary.json), [log](logs/eval/smoke/20261022-190929-balrog-reproduction-check-3e7840.20261022-190929-f99261e6.launcher.log), [status](logs/eval/smoke/20261022-190929-balrog-reproduction-check-3e7840.20261022-190929-f99261e6.status).

- smoke / 20261022-191512-repository-reproduction: [run](experiments/smoke/repository-reproduction/20261022-191512-repository-reproduction/run.json), [summary](experiments/smoke/repository-reproduction/20261022-191512-repository-reproduction/summary.json); exported checkout and CPU environment validation, log/status referenced from run.

### Network diagnostic (debug)

- `20261022-230136-server-proxy-route`: [summary](experiments/debug/network-throughput/20261022-230136-server-proxy-route/summary.json), [log](logs/profile/debug/20261022-230136-server-proxy-route.20261022-230136-42d5f102.launcher.log), [status](logs/profile/debug/20261022-230136-server-proxy-route.20261022-230136-42d5f102.status).

- debug / `20261022-230410-model-mirror-parallel`: [summary](experiments/debug/network-throughput/20261022-230410-model-mirror-parallel/summary.json), [log](logs/profile/debug/20261022-230410-model-mirror-parallel.20261022-230410-e6d10e.launcher.log), [status](logs/profile/debug/20261022-230410-model-mirror-parallel.20261022-230410-e6d10e.status).

### smoke: BALROG reproduction `20261022-230534-balrog-reproduction-check-27d650`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261022-230534-balrog-reproduction-check-27d650/run.json), [summary](experiments/smoke/balrog-reproduction/20261022-230534-balrog-reproduction-check-27d650/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261022-230534-balrog-reproduction-check-27d650.20261022-230534-9bf96c7d.status).

### smoke: BALROG reproduction `20261022-230847-balrog-reproduction-check-3a196d`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261022-230847-balrog-reproduction-check-3a196d/run.json), [summary](experiments/smoke/balrog-reproduction/20261022-230847-balrog-reproduction-check-3a196d/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261022-230847-balrog-reproduction-check-3a196d.20261022-230847-d6aa4353.status).

### smoke: BALROG reproduction `20261022-233456-paired-reproduction-pipeline-571289`

Frozen five-task protocol; [run](experiments/smoke/reproduction-bootstrap/20261022-233456-paired-reproduction-pipeline-571289/run.json), [summary](experiments/smoke/reproduction-bootstrap/20261022-233456-paired-reproduction-pipeline-571289/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261022-233456-paired-reproduction-pipeline-571289.20261022-233458.status).

### smoke: BALROG reproduction `20261022-233057-paired-layer-check-d9d233`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261022-233057-paired-layer-check-d9d233/run.json), [summary](experiments/smoke/balrog-reproduction/20261022-233057-paired-layer-check-d9d233/summary.json), [log](logs/eval/smoke/20261022-233057-paired-layer-check-d9d233.20261022-233057-f7137bb2.launcher.log), [status](logs/eval/smoke/20261022-233057-paired-layer-check-d9d233.20261022-233057-f7137bb2.status).

### smoke: BALROG reproduction `20261023-001143-paired-layer-check-098344`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-001143-paired-layer-check-098344/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-001143-paired-layer-check-098344/summary.json), [log](logs/eval/smoke/20261023-001143-paired-layer-check-098344.20261023-001143-e7b47a32.launcher.log), [status](logs/eval/smoke/20261023-001143-paired-layer-check-098344.20261023-001143-e7b47a32.status).

### smoke: BALROG reproduction `20261023-001219-balrog-reproduction-check-6425d8`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-001219-balrog-reproduction-check-6425d8/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-001219-balrog-reproduction-check-6425d8/summary.json), [log](logs/eval/smoke/20261023-001219-balrog-reproduction-check-6425d8.20261023-001219-15df63ef.launcher.log), [status](logs/eval/smoke/20261023-001219-balrog-reproduction-check-6425d8.20261023-001219-15df63ef.status).

### smoke: BALROG reproduction `20261023-001230-balrog-paired-check-553eb9`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-001230-balrog-paired-check-553eb9/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-001230-balrog-paired-check-553eb9/summary.json), [log](logs/eval/smoke/20261023-001230-balrog-paired-check-553eb9.20261023-001230-2e9e3649.launcher.log), [status](logs/eval/smoke/20261023-001230-balrog-paired-check-553eb9.20261023-001230-2e9e3649.status).

### formal: BALROG reproduction `20261023-004054-balrog-paired-formal-abb23c`

Frozen five-task protocol; [run](experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/run.json), [summary](experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/summary.json), [log](logs/eval/formal/20261023-004054-balrog-paired-formal-abb23c.20261023-004054-01bb1948.launcher.log), [status](logs/eval/formal/20261023-004054-balrog-paired-formal-abb23c.20261023-004054-01bb1948.status).

### debug: BALROG reproduction `20261023-094348-paired-capacity-split16-5038f8`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/run.json), [summary](experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/summary.json), [log](logs/eval/debug/20261023-094348-paired-capacity-split16-5038f8.20261023-094348-272d8054.launcher.log), [status](logs/eval/debug/20261023-094348-paired-capacity-split16-5038f8.20261023-094348-272d8054.status).

### smoke: BALROG reproduction `20261023-100141-balrog-reproduction-check-c3b4a8`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-100141-balrog-reproduction-check-c3b4a8/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-100141-balrog-reproduction-check-c3b4a8/summary.json), [log](logs/eval/smoke/20261023-100141-balrog-reproduction-check-c3b4a8.20261023-100141-361278bf.launcher.log), [status](logs/eval/smoke/20261023-100141-balrog-reproduction-check-c3b4a8.20261023-100141-361278bf.status).

### smoke: BALROG reproduction `20261023-100141-balrog-recovery-state-check-656ac4`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-100141-balrog-recovery-state-check-656ac4/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-100141-balrog-recovery-state-check-656ac4/summary.json), [log](logs/eval/smoke/20261023-100141-balrog-recovery-state-check-656ac4.20261023-100141-d64b152f.launcher.log), [status](logs/eval/smoke/20261023-100141-balrog-recovery-state-check-656ac4.20261023-100141-d64b152f.status).

### smoke: BALROG reproduction `20261023-100222-balrog-paired-check-ef7bda`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-100222-balrog-paired-check-ef7bda/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-100222-balrog-paired-check-ef7bda/summary.json), [log](logs/eval/smoke/20261023-100222-balrog-paired-check-ef7bda.20261023-100222-b5ad553c.launcher.log), [status](logs/eval/smoke/20261023-100222-balrog-paired-check-ef7bda.20261023-100222-b5ad553c.status).

### smoke: BALROG reproduction `20261023-100415-paired-recovery-handoff-7e44ea`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-100415-paired-recovery-handoff-7e44ea/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-100415-paired-recovery-handoff-7e44ea/summary.json), [log](logs/eval/smoke/20261023-100415-paired-recovery-handoff-7e44ea.20261023-100415-6fa6e2e0.launcher.log), [status](logs/eval/smoke/20261023-100415-paired-recovery-handoff-7e44ea.20261023-100415-6fa6e2e0.status).

### smoke: BALROG reproduction `20261023-101134-paired-auto-recovery-17cf17`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-101134-paired-auto-recovery-17cf17/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-101134-paired-auto-recovery-17cf17/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-101134-paired-auto-recovery-17cf17.20261023-101134-8c32ba00.status).

### smoke: BALROG reproduction `20261023-101136-balrog-recovery-state-check-e8bfc1`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-101136-balrog-recovery-state-check-e8bfc1/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-101136-balrog-recovery-state-check-e8bfc1/summary.json), [log](logs/eval/smoke/20261023-101136-balrog-recovery-state-check-e8bfc1.20261023-101136-099eeae2.launcher.log), [status](logs/eval/smoke/20261023-101136-balrog-recovery-state-check-e8bfc1.20261023-101136-099eeae2.status).

### formal: BALROG reproduction `20261023-101144-balrog-paired-formal-485828`

Frozen five-task protocol; [run](experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/run.json), [summary](experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/summary.json), [log](logs/eval/formal/20261023-101144-balrog-paired-formal-485828.20261023-101144-9439c899.launcher.log), [status](logs/eval/formal/20261023-101144-balrog-paired-formal-485828.20261023-101144-9439c899.status).

### debug: BALROG reproduction `20261023-102637-balrog-output-repetition-audit-d20263`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-102637-balrog-output-repetition-audit-d20263/run.json), [summary](experiments/debug/balrog-reproduction/20261023-102637-balrog-output-repetition-audit-d20263/summary.json), [log](logs/eval/debug/20261023-102637-balrog-output-repetition-audit-d20263.20261023-102637-a16b74c5.launcher.log), [status](logs/eval/debug/20261023-102637-balrog-output-repetition-audit-d20263.20261023-102637-a16b74c5.status).

### debug: BALROG reproduction `20261023-104228-native-generation-development-3c36af`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-104228-native-generation-development-3c36af/run.json), [summary](experiments/debug/balrog-reproduction/20261023-104228-native-generation-development-3c36af/summary.json), [log](logs/eval/debug/20261023-104228-native-generation-development-3c36af.20261023-104228-preparation.launcher.log), [status](logs/eval/debug/20261023-104228-native-generation-development-3c36af.20261023-104228-preparation.status).

### debug: BALROG reproduction `20261023-104306-native-generation-development-936db6`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/run.json), [summary](experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/summary.json), [log](logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.launcher.log), [status](logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.status).

### smoke: BALROG reproduction `20261023-104309-native-generation-adapter-check-1c339f`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-104309-native-generation-adapter-check-1c339f/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-104309-native-generation-adapter-check-1c339f/summary.json), [log](logs/eval/smoke/20261023-104309-native-generation-adapter-check-1c339f.20261023-104309-0f13195f.launcher.log), [status](logs/eval/smoke/20261023-104309-native-generation-adapter-check-1c339f.20261023-104309-0f13195f.status).

### smoke: BALROG reproduction `20261023-104346-reserved-pair-auto-recovery-80f805`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-104346-reserved-pair-auto-recovery-80f805/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-104346-reserved-pair-auto-recovery-80f805/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-104346-reserved-pair-auto-recovery-80f805.20261023-104346-084cbd8c.status).

### smoke: BALROG reproduction `20261023-104350-balrog-recovery-state-check-d56221`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-104350-balrog-recovery-state-check-d56221/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-104350-balrog-recovery-state-check-d56221/summary.json), [log](logs/eval/smoke/20261023-104350-balrog-recovery-state-check-d56221.20261023-104350-96afd529.launcher.log), [status](logs/eval/smoke/20261023-104350-balrog-recovery-state-check-d56221.20261023-104350-96afd529.status).

### formal: BALROG reproduction `20261023-104358-balrog-paired-formal-cf0e6b`

Frozen five-task protocol; [run](experiments/formal/balrog-reproduction/20261023-104358-balrog-paired-formal-cf0e6b/run.json), [summary](experiments/formal/balrog-reproduction/20261023-104358-balrog-paired-formal-cf0e6b/summary.json), [log](logs/eval/formal/20261023-104358-balrog-paired-formal-cf0e6b.20261023-104358-b6ac6ebb.launcher.log), [status](logs/eval/formal/20261023-104358-balrog-paired-formal-cf0e6b.20261023-104358-b6ac6ebb.status).

### debug: BALROG reproduction `20261023-111845-gemma-official-sampling-cb4af8`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-111845-gemma-official-sampling-cb4af8/run.json), [summary](experiments/debug/balrog-reproduction/20261023-111845-gemma-official-sampling-cb4af8/summary.json), [log](logs/eval/debug/20261023-111845-gemma-official-sampling-cb4af8.20261023-111845-5e7f460d.launcher.log), [status](logs/eval/debug/20261023-111845-gemma-official-sampling-cb4af8.20261023-111845-5e7f460d.status).

### smoke: BALROG reproduction `20261023-111845-gemma-official-sampling-check-9415f9`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-111845-gemma-official-sampling-check-9415f9/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-111845-gemma-official-sampling-check-9415f9/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-111845-gemma-official-sampling-check-9415f9.20261023-111845-564481f1.status).

### debug: BALROG reproduction `20261023-112128-gemma-official-sampling-01453b`

Frozen five-task protocol; [run](experiments/debug/balrog-reproduction/20261023-112128-gemma-official-sampling-01453b/run.json), [summary](experiments/debug/balrog-reproduction/20261023-112128-gemma-official-sampling-01453b/summary.json), [log](logs/eval/debug/20261023-112128-gemma-official-sampling-01453b.20261023-112128-694a028d.launcher.log), [status](logs/eval/debug/20261023-112128-gemma-official-sampling-01453b.20261023-112128-694a028d.status).

### smoke: BALROG reproduction `20261023-112129-gemma-official-sampling-check-97b916`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-112129-gemma-official-sampling-check-97b916/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112129-gemma-official-sampling-check-97b916/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-112129-gemma-official-sampling-check-97b916.20261023-112129-5051209c.status).

### smoke: BALROG reproduction `20261023-112233-reserved-pair-auto-recovery-bdc2fa`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-112233-reserved-pair-auto-recovery-bdc2fa/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112233-reserved-pair-auto-recovery-bdc2fa/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-112233-reserved-pair-auto-recovery-bdc2fa.20261023-112233-21f46f37.status).

### smoke: BALROG reproduction `20261023-112236-balrog-recovery-state-check-db4f2e`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-112236-balrog-recovery-state-check-db4f2e/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112236-balrog-recovery-state-check-db4f2e/summary.json), [log](logs/eval/smoke/20261023-112236-balrog-recovery-state-check-db4f2e.20261023-112236-adbb510c.launcher.log), [status](logs/eval/smoke/20261023-112236-balrog-recovery-state-check-db4f2e.20261023-112236-adbb510c.status).

### formal: BALROG reproduction `20261023-112244-balrog-paired-formal-95e91c`

Frozen five-task protocol; [run](experiments/formal/balrog-reproduction/20261023-112244-balrog-paired-formal-95e91c/run.json), [summary](experiments/formal/balrog-reproduction/20261023-112244-balrog-paired-formal-95e91c/summary.json), [log](logs/eval/formal/20261023-112244-balrog-paired-formal-95e91c.20261023-112244-16e65160.launcher.log), [status](logs/eval/formal/20261023-112244-balrog-paired-formal-95e91c.20261023-112244-16e65160.status).

### debug: BALROG reproduction `20261023-112516-gemma-official-sampling-0c8abc`

官方采样参数debug已于11:46成功退出0；两开发输入分别5109/3002 token后EOS且输出可解析动作，仍有反复核对，未验证环境任务成功。FP32与原输入保持一致，GPU0/5已于11:47归队; [run](experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/run.json), [summary](experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/summary.json), [log](logs/eval/debug/20261023-112516-gemma-official-sampling-0c8abc.20261023-112516-37081212.launcher.log), [status](logs/eval/debug/20261023-112516-gemma-official-sampling-0c8abc.20261023-112516-37081212.status).

### smoke: BALROG reproduction `20261023-112516-gemma-official-sampling-check-fb9ddb`

官方采样smoke；两个32-token响应已通过; [run](experiments/smoke/balrog-reproduction/20261023-112516-gemma-official-sampling-check-fb9ddb/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112516-gemma-official-sampling-check-fb9ddb/summary.json), [log](logs/eval/smoke/20261023-112516-gemma-official-sampling-check-fb9ddb.20261023-112516-d2db55ef.launcher.log), [status](logs/eval/smoke/20261023-112516-gemma-official-sampling-check-fb9ddb.20261023-112516-d2db55ef.status).

### smoke: BALROG reproduction `20261023-112615-reserved-pair-auto-recovery-d6872e`

监督器于2026-10-24 00:41退出1；正式任务因时间预算到期退出，非CUDA OOM，未触发自动重启，已用重启次数0; [run](experiments/smoke/balrog-reproduction/20261023-112615-reserved-pair-auto-recovery-d6872e/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112615-reserved-pair-auto-recovery-d6872e/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261023-112615-reserved-pair-auto-recovery-d6872e.20261023-112615-2b923625.status).

### smoke: BALROG reproduction `20261023-112618-balrog-recovery-state-check-88d81e`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261023-112618-balrog-recovery-state-check-88d81e/run.json), [summary](experiments/smoke/balrog-reproduction/20261023-112618-balrog-recovery-state-check-88d81e/summary.json), [log](logs/eval/smoke/20261023-112618-balrog-recovery-state-check-88d81e.20261023-112618-411e528f.launcher.log), [status](logs/eval/smoke/20261023-112618-balrog-recovery-state-check-88d81e.20261023-112618-411e528f.status).

### formal: BALROG reproduction `20261023-112628-balrog-paired-formal-84bad9`

原24小时时限到达后于2026-10-24 00:40:55退出75；完成280/300（AR86、EAGLE-3 100、DFlash94），2条中断、18条未开始，原始计数已核对，尚未全部完成; [run](experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/run.json), [summary](experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/summary.json), [log](logs/eval/formal/20261023-112628-balrog-paired-formal-84bad9.20261023-112628-25ab517c.launcher.log), [status](logs/eval/formal/20261023-112628-balrog-paired-formal-84bad9.20261023-112628-25ab517c.status).

### smoke: BALROG reproduction `20261024-192221-balrog-reproduction-check-6d9d98`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261024-192221-balrog-reproduction-check-6d9d98/run.json), [summary](experiments/smoke/balrog-reproduction/20261024-192221-balrog-reproduction-check-6d9d98/summary.json), [log](logs/eval/smoke/20261024-192221-balrog-reproduction-check-6d9d98.20261024-192221-8e62667e.launcher.log), [status](logs/eval/smoke/20261024-192221-balrog-reproduction-check-6d9d98.20261024-192221-8e62667e.status).

### smoke: BALROG reproduction `20261024-192226-balrog-paired-check-31b280`

19:30:22退出0；48个短响应、44组跨方法/卡组比较与4条历史参考比较通过，完整模型SHA256通过; [run](experiments/smoke/balrog-reproduction/20261024-192226-balrog-paired-check-31b280/run.json), [summary](experiments/smoke/balrog-reproduction/20261024-192226-balrog-paired-check-31b280/summary.json), [log](logs/eval/smoke/20261024-192226-balrog-paired-check-31b280.20261024-192226-77b7c65e.launcher.log), [status](logs/eval/smoke/20261024-192226-balrog-paired-check-31b280.20261024-192226-77b7c65e.status).

### smoke: BALROG reproduction `20261024-193030-paired-auto-recovery-9cefbd`

无固定截止时间的正式恢复监督器；保留300条样本范围和最多3次CUDA OOM自动恢复，已启动正式续跑; [run](experiments/smoke/balrog-reproduction/20261024-193030-paired-auto-recovery-9cefbd/run.json), [summary](experiments/smoke/balrog-reproduction/20261024-193030-paired-auto-recovery-9cefbd/summary.json), [log](logs/eval/smoke/20261024-193030-paired-auto-recovery-9cefbd.20261024-193030-6f74435d.launcher.log), [status](logs/eval/smoke/20261024-193030-paired-auto-recovery-9cefbd.20261024-193030-6f74435d.status).

### smoke: BALROG reproduction `20261024-193033-balrog-recovery-state-check-8533b8`

退出0；两个中断状态回放及输入签名核对通过，模型调用0; [run](experiments/smoke/balrog-reproduction/20261024-193033-balrog-recovery-state-check-8533b8/run.json), [summary](experiments/smoke/balrog-reproduction/20261024-193033-balrog-recovery-state-check-8533b8/summary.json), [log](logs/eval/smoke/20261024-193033-balrog-recovery-state-check-8533b8.20261024-193034-ccff92e6.launcher.log), [status](logs/eval/smoke/20261024-193033-balrog-recovery-state-check-8533b8.20261024-193034-ccff92e6.status).

### formal: BALROG reproduction `20261024-193040-balrog-paired-formal-f66a21`

用户授权取消固定时限后的正式续跑；继承280/300，剩余AR14和DFlash6，5个小块由4组双卡领取，deadline=null，仍为原FP32贪心配置; [run](experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/run.json), [summary](experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/summary.json), [log](logs/eval/formal/20261024-193040-balrog-paired-formal-f66a21.20261024-193040-4a6aaaa0.launcher.log), [status](logs/eval/formal/20261024-193040-balrog-paired-formal-f66a21.20261024-193040-4a6aaaa0.status).

### smoke: SWE host prerequisites `20261024-201317-swe-host-preflight-d8dccf`

CPU-only host readiness check, exit 1; [run](experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/run.json), [summary](experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/summary.json), [evidence](experiments/smoke/swe-environment/20261024-201317-swe-host-preflight-d8dccf/evidence.json), [log](logs/other/smoke/20261024-201317-swe-host-preflight-d8dccf.20261024-201317-767d16.launcher.log), [status](logs/other/smoke/20261024-201317-swe-host-preflight-d8dccf.20261024-201317-767d16.status).

### smoke: SWE host prerequisites `20261024-201556-swe-host-preflight-f088f0`

CPU-only host readiness check, exit 1; [run](experiments/smoke/swe-environment/20261024-201556-swe-host-preflight-f088f0/run.json), [summary](experiments/smoke/swe-environment/20261024-201556-swe-host-preflight-f088f0/summary.json), [evidence](experiments/smoke/swe-environment/20261024-201556-swe-host-preflight-f088f0/evidence.json), [log](logs/other/smoke/20261024-201556-swe-host-preflight-f088f0.20261024-201556-30e57e.launcher.log), [status](logs/other/smoke/20261024-201556-swe-host-preflight-f088f0.20261024-201556-30e57e.status).

### smoke: ALFWorld text `20261024-202448-alfworld-environment-e9834a`

Install and inspect the official ALFWorld text-only package in an independent CPU environment [run](experiments/smoke/alfworld-text/20261024-202448-alfworld-environment-e9834a/run.json), [summary](experiments/smoke/alfworld-text/20261024-202448-alfworld-environment-e9834a/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261024-202448-alfworld-environment-e9834a.20261024-202448-833cd9.status).

### smoke: ALFWorld text `20261024-202508-alfworld-environment-c7de2a`

Install and inspect the official ALFWorld text-only package in an independent CPU environment [run](experiments/smoke/alfworld-text/20261024-202508-alfworld-environment-c7de2a/run.json), [summary](experiments/smoke/alfworld-text/20261024-202508-alfworld-environment-c7de2a/summary.json), [log](logs/other/smoke/20261024-202508-alfworld-environment-c7de2a.20261024-202508-7ee976.launcher.log), [status](logs/other/smoke/20261024-202508-alfworld-environment-c7de2a.20261024-202508-7ee976.status).

### smoke: ALFWorld text `20261024-202543-alfworld-text-data-0059a9`

Prepare official ALFWorld 2.1.3 pre-generated text games; no visual detector or expert policy download [run](experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/run.json), [summary](experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/summary.json), [log](logs/data/smoke/20261024-202543-alfworld-text-data-0059a9.20261024-202545-83bcac.launcher.log), [status](logs/data/smoke/20261024-202543-alfworld-text-data-0059a9.20261024-202545-83bcac.status).

- [Reusable ALFWorld text data](data/alfworld/README.md): official versioned games and file hashes.

### smoke: ALFWorld preparation `20261024-202919-alfworld-cpu-check-3bf44b`

[Run](experiments/smoke/alfworld-text/20261024-202919-alfworld-cpu-check-3bf44b/run.json), [summary](experiments/smoke/alfworld-text/20261024-202919-alfworld-cpu-check-3bf44b/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261024-202919-alfworld-cpu-check-3bf44b.20261024-202919-preparation.status). Exit 1; no environment/model calls.

### smoke: ALFWorld text `20261024-202945-alfworld-cpu-check-fc7442`

Verify six ALFWorld train-split development tasks: deterministic reset, real action feedback and observation isolation [run](experiments/smoke/alfworld-text/20261024-202945-alfworld-cpu-check-fc7442/run.json), [summary](experiments/smoke/alfworld-text/20261024-202945-alfworld-cpu-check-fc7442/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261024-202945-alfworld-cpu-check-fc7442.20261024-202945-ea7d43.status).

### smoke: ALFWorld text `20261024-203036-alfworld-cpu-check-4dce3d`

Verify six ALFWorld train-split development tasks: deterministic reset, real action feedback and observation isolation [run](experiments/smoke/alfworld-text/20261024-203036-alfworld-cpu-check-4dce3d/run.json), [summary](experiments/smoke/alfworld-text/20261024-203036-alfworld-cpu-check-4dce3d/summary.json), [log](logs/eval/smoke/20261024-203036-alfworld-cpu-check-4dce3d.20261024-203036-b20115.launcher.log), [status](logs/eval/smoke/20261024-203036-alfworld-cpu-check-4dce3d.20261024-203036-b20115.status).

### smoke: ALFWorld text `20261024-203208-alfworld-agent-smoke-5548d9`

Validate ALFWorld text-only decoding equivalence, then run one fixed development task with AR/EAGLE-3/DFlash [run](experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/run.json), [summary](experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/summary.json), [log](logs/eval/smoke/20261024-203208-alfworld-agent-smoke-5548d9.20261024-203208-9f79f7.launcher.log), [status](logs/eval/smoke/20261024-203208-alfworld-agent-smoke-5548d9.20261024-203208-9f79f7.status).

### smoke: ALFWorld text `20261024-205131-alfworld-formal-controller-check-e982fc`

Validate 100-task sampling, 300-item scheduling, prerequisite gates and exact replay of the real AR development trajectory [run](experiments/smoke/alfworld-text/20261024-205131-alfworld-formal-controller-check-e982fc/run.json), [summary](experiments/smoke/alfworld-text/20261024-205131-alfworld-formal-controller-check-e982fc/summary.json), [log](logs/eval/smoke/20261024-205131-alfworld-formal-controller-check-e982fc.20261024-205131-d32d48.launcher.log), [status](logs/eval/smoke/20261024-205131-alfworld-formal-controller-check-e982fc.20261024-205131-d32d48.status).

### formal: ALFWorld text `20261024-205201-alfworld-100-paired-formal-77a5df`

Measure AR/EAGLE-3/DFlash on the same 100 fixed ALFWorld unseen text tasks after BALROG and ALFWorld development checks finish [run](experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/run.json), [summary](experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/summary.json), [log](logs/eval/formal/20261024-205201-alfworld-100-paired-formal-77a5df.20261024-205201-0964f2.launcher.log), [status](logs/eval/formal/20261024-205201-alfworld-100-paired-formal-77a5df.20261024-205201-0964f2.status).

### debug: ALFWorld text `20261025-165753-balrog-alfworld-interim-audit-50dcac`

Audit formal completion and outcomes; estimate interim ALFWorld matched-trace model timing without mixing unfinished work [run](experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/run.json), [summary](experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/summary.json), [log](logs/profile/debug/20261025-165753-balrog-alfworld-interim-audit-50dcac.20261025-165754-faf362.launcher.log), [status](logs/profile/debug/20261025-165753-balrog-alfworld-interim-audit-50dcac.20261025-165754-faf362.status).

BALROG完成复核（2026-10-25）：`20261024-193040-balrog-paired-formal-f66a21`已于2026-10-24 22:40:14 +08:00退出0，300/300；逐任务结果与[阶段审计](experiments/debug/alfworld-text/20261025-165753-balrog-alfworld-interim-audit-50dcac/summary.json)一致。ALFWorld仍为299/300，未报告正式运行完成。

### debug: ALFWorld text `20261025-170403-success-vs-all-performance-b08015`

Compare successful versus all completed formal Agent trajectories on common tasks, with visible-trace and layer-placement sensitivity checks [run](experiments/debug/alfworld-text/20261025-170403-success-vs-all-performance-b08015/run.json), [summary](experiments/debug/alfworld-text/20261025-170403-success-vs-all-performance-b08015/summary.json), [log](logs/profile/debug/20261025-170403-success-vs-all-performance-b08015.20261025-170404-329fc6.launcher.log), [status](logs/profile/debug/20261025-170403-success-vs-all-performance-b08015.20261025-170404-329fc6.status).

已退出0并核对原始响应与分组加总，零GPU调用。ALFWorld严格配对98题/其中成功56题，EAGLE-3模型加速比2.08→1.71、DFlash2.46→1.98；BALROG同输出且明确同16/32层的51题/其中成功14题，分别2.36→1.90、2.84→2.27。完整100题混合放置的描述统计和排除名单同时保留；此为debug分组分析，ALFWorld源运行仍为299/300。

原ALFWorld完成复核：`20261024-205201-alfworld-100-paired-formal-77a5df`已于2026-10-25 17:39:03退出0，300/300；逐轨迹核对三方法各56任务成功、41输出上限、3轮次上限。此前debug快照保持原状。后续单方法筛题作为独立[成功条件子集](../docs/research/success-conditioned-agent.md)运行。

### smoke: success-conditioned Agent `20261025-190106-success-screen-scheduler-check-1b5a39`

Validate deterministic bounded one-method screening and selected-only verification scheduling [run](experiments/smoke/success-conditioned-agent/20261025-190106-success-screen-scheduler-check-1b5a39/run.json), [summary](experiments/smoke/success-conditioned-agent/20261025-190106-success-screen-scheduler-check-1b5a39/summary.json), [log](logs/eval/smoke/20261025-190106-success-screen-scheduler-check-1b5a39.20261025-190106-25e4ba.launcher.log), [status](logs/eval/smoke/20261025-190106-success-screen-scheduler-check-1b5a39.20261025-190106-25e4ba.status).

### smoke: success-conditioned Agent `20261025-190152-success-screen-scheduler-check-d02aa3`

Validate deterministic bounded one-method screening and selected-only verification scheduling [run](experiments/smoke/success-conditioned-agent/20261025-190152-success-screen-scheduler-check-d02aa3/run.json), [summary](experiments/smoke/success-conditioned-agent/20261025-190152-success-screen-scheduler-check-d02aa3/summary.json), [log](logs/eval/smoke/20261025-190152-success-screen-scheduler-check-d02aa3.20261025-190152-5f2094.launcher.log), [status](logs/eval/smoke/20261025-190152-success-screen-scheduler-check-d02aa3.20261025-190152-5f2094.status).

### formal: success-conditioned Agent `20261025-190202-dflash-success-screen-and-verify-e9dd47`

Expand BALROG and ALFWorld to at most 100 DFlash-successful tasks each, screening with DFlash only and verifying only selected new tasks with AR/EAGLE-3 [run](experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/run.json), [summary](experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/summary.json), [log](logs/eval/formal/20261025-190202-dflash-success-screen-and-verify-e9dd47.20261025-190202-7de970.launcher.log), [status](logs/eval/formal/20261025-190202-dflash-success-screen-and-verify-e9dd47.20261025-190202-7de970.status).

### debug: success-conditioned Agent `20261025-191549-gpu-utilization-cpu-affinity-b36845`

已于2026-10-25 19:17:50退出0并自动恢复原CPU亲和性，随后逐线程核对103个线程均恢复。用户已取消进一步调优，正式筛选继续；[停止说明](experiments/debug/success-conditioned-agent/20261025-191549-gpu-utilization-cpu-affinity-b36845/user-stop-note.json)记录恢复核验。

Measure live utilization and reversibly test GPU-local NUMA CPU placement on one owned worker [run](experiments/debug/success-conditioned-agent/20261025-191549-gpu-utilization-cpu-affinity-b36845/run.json), [summary](experiments/debug/success-conditioned-agent/20261025-191549-gpu-utilization-cpu-affinity-b36845/summary.json), [log](logs/profile/debug/20261025-191549-gpu-utilization-cpu-affinity-b36845.20261025-191549-0ea08b.launcher.log), [status](logs/profile/debug/20261025-191549-gpu-utilization-cpu-affinity-b36845.20261025-191549-0ea08b.status).

### smoke: success-conditioned Agent `20261026-090952-screening-resume-and-oom-check-30fe8f`

Verify interrupted ALFWorld/BALROG environment replay and isolate repeated capacity failures without model calls [run](experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/run.json), [summary](experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/summary.json), [log](logs/eval/smoke/20261026-090952-screening-resume-and-oom-check-30fe8f.20261026-090952-59ad62.launcher.log), [status](logs/eval/smoke/20261026-090952-screening-resume-and-oom-check-30fe8f.20261026-090952-59ad62.status).

### formal: success-conditioned Agent `20261026-091026-screening-capacity-recovery-cd0dc3`

Continue the authorized success-conditioned experiment: preserve completed trajectories, replay three interrupted prefixes, isolate confirmed repeated CUDA OOM [run](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/run.json), [summary](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/summary.json), [log](logs/eval/formal/20261026-091026-screening-capacity-recovery-cd0dc3.20261026-091026-e7c7b5.launcher.log), [status](logs/eval/formal/20261026-091026-screening-capacity-recovery-cd0dc3.20261026-091026-e7c7b5.status).

### debug: success-conditioned Agent `20261026-091951-balrog-alfworld-screening-workload-7afda5`

Explain screening throughput differences between BALROG and ALFWorld using archived DFlash trajectories and GPU-pair allocation [run](experiments/debug/success-conditioned-agent/20261026-091951-balrog-alfworld-screening-workload-7afda5/run.json), [summary](experiments/debug/success-conditioned-agent/20261026-091951-balrog-alfworld-screening-workload-7afda5/summary.json), [log](logs/eval/debug/20261026-091951-balrog-alfworld-screening-workload-7afda5.20261026-091951-771ab4.launcher.log), [status](logs/eval/debug/20261026-091951-balrog-alfworld-screening-workload-7afda5.20261026-091951-771ab4.status).

### debug: success-conditioned Agent `20261026-110904-remaining-work-eta-bc425e`

Forecast remaining single-method screening and full AR/EAGLE verification under the existing four-pair scheduling policy [run](experiments/debug/success-conditioned-agent/20261026-110904-remaining-work-eta-bc425e/run.json), [summary](experiments/debug/success-conditioned-agent/20261026-110904-remaining-work-eta-bc425e/summary.json), [log](logs/eval/debug/20261026-110904-remaining-work-eta-bc425e.20261026-110904-431ae8.launcher.log), [status](logs/eval/debug/20261026-110904-remaining-work-eta-bc425e.20261026-110904-431ae8.status).

### debug: success-conditioned Agent `20261028-095226-completed-success-subset-audit-7eb812`

Confirm whether the requested interrupted experiment actually needs resuming; reconcile completed selected trajectories, final exit statuses and source artifacts without inference [run](experiments/debug/success-conditioned-agent/20261028-095226-completed-success-subset-audit-7eb812/run.json), [summary](experiments/debug/success-conditioned-agent/20261028-095226-completed-success-subset-audit-7eb812/summary.json), [log](logs/eval/debug/20261028-095226-completed-success-subset-audit-7eb812.20261028-095226-0759fd.launcher.log), [status](logs/eval/debug/20261028-095226-completed-success-subset-audit-7eb812.20261028-095226-0759fd.status).

### formal 完成核验：success-conditioned-agent（2026-10-28）

[正式续跑](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/README.md)于2026-10-27 02:32:31 +08:00退出0，BALROG与ALFWorld各100题、三方法共600条选中轨迹成功（含历史复用）。[完成入口](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/completion-verification.json)关联独立debug原始记录核验。所有工作已结束，本次未重复启动。

### smoke: multimodal-agent-transfer `20261028-100423-qwen-vispec-hivis-resources-cb00f1`

Restore Qwen2.5-VL-7B-Instruct, pinned ViSpec/HiViS drafts, patched sources and isolated environments for the authorized second experiment [run](experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261028-100423-qwen-vispec-hivis-resources-cb00f1.20261028-100423-30e940.status).

### smoke: multimodal-agent-transfer `20261028-101638-visible-protocol-and-replay-ff25ac`

Validate the second experiment's visible explanation/final-action execution boundary and frozen replay controls [run](experiments/smoke/multimodal-agent-transfer/20261028-101638-visible-protocol-and-replay-ff25ac/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-101638-visible-protocol-and-replay-ff25ac/summary.json), [log](logs/eval/smoke/20261028-101638-visible-protocol-and-replay-ff25ac.20261028-101638-72070e.launcher.log), [status](logs/eval/smoke/20261028-101638-visible-protocol-and-replay-ff25ac.20261028-101638-72070e.status).

### smoke: multimodal-agent-transfer `20261028-103156-msd-viskip-source-ccd21e`

Restore pinned MMSpec source for the selected MSD and MSD+ViSkip methods; no model invocation [run](experiments/smoke/multimodal-agent-transfer/20261028-103156-msd-viskip-source-ccd21e/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-103156-msd-viskip-source-ccd21e/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261028-103156-msd-viskip-source-ccd21e.20261028-103156-8f930a.status).

### smoke: multimodal-agent-transfer `20261028-103629-msd-viskip-checkpoint-81e0db`

Prepare the pinned MMSpec MSD checkpoint shared by MSD and MSD+ViSkip; preserve publisher attribution [run](experiments/smoke/multimodal-agent-transfer/20261028-103629-msd-viskip-checkpoint-81e0db/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-103629-msd-viskip-checkpoint-81e0db/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/other/smoke/20261028-103629-msd-viskip-checkpoint-81e0db.20261028-103629-074e39.status).

### smoke: multimodal-agent-transfer `20261028-103926-msd-source-sparse-recovery-5d17fa`

Recover interrupted MMSpec checkout using code-only sparse paths; retain prior failure and partial pack [run](experiments/smoke/multimodal-agent-transfer/20261028-103926-msd-source-sparse-recovery-5d17fa/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-103926-msd-source-sparse-recovery-5d17fa/summary.json), [log](logs/other/smoke/20261028-103926-msd-source-sparse-recovery-5d17fa.20261028-103927-e69f8e.launcher.log), [status](logs/other/smoke/20261028-103926-msd-source-sparse-recovery-5d17fa.20261028-103927-e69f8e.status).

### smoke: multimodal-agent-transfer `20261028-103940-msd-reuse-torch-environment-8e043a`

Prepare isolated MSD Transformers dependencies while reusing verified local Torch read-only to avoid another multi-GB download [run](experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/summary.json), [log](logs/other/smoke/20261028-103940-msd-reuse-torch-environment-8e043a.20261028-103940-ab0530.launcher.log), [status](logs/other/smoke/20261028-103940-msd-reuse-torch-environment-8e043a.20261028-103940-ab0530.status).

### smoke: multimodal-agent-transfer `20261028-124622-msd-viskip-checkpoint-resume-132949`

Prepare the pinned MMSpec MSD checkpoint shared by MSD and MSD+ViSkip; preserve publisher attribution [run](experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/summary.json), [log](logs/other/smoke/20261028-124622-msd-viskip-checkpoint-resume-132949.20261028-124622-c88aa7.launcher.log), [status](logs/other/smoke/20261028-124622-msd-viskip-checkpoint-resume-132949.20261028-124622-c88aa7.status).

### smoke: multimodal-agent-transfer `20261028-124827-msd-tiny-correctness-836d7d`

CPU native/custom Qwen AR versus actual MSD and forced ViSkip trees; unequal multi-image spans, stopping and suppression [run](experiments/smoke/multimodal-agent-transfer/20261028-124827-msd-tiny-correctness-836d7d/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-124827-msd-tiny-correctness-836d7d/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-124827-msd-tiny-correctness-836d7d.20261028-124827-37f6fc.status).

### smoke: multimodal-agent-transfer `20261028-124930-msd-tiny-correctness-env-0baba5`

Run the actual MSD tiny-model checks using the venv interpreter without resolving its symlink [run](experiments/smoke/multimodal-agent-transfer/20261028-124930-msd-tiny-correctness-env-0baba5/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-124930-msd-tiny-correctness-env-0baba5/summary.json), [log](logs/eval/smoke/20261028-124930-msd-tiny-correctness-env-0baba5.20261028-124930-e8141e.launcher.log), [status](logs/eval/smoke/20261028-124930-msd-tiny-correctness-env-0baba5.20261028-124930-e8141e.status).

### smoke: multimodal-agent-transfer `20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6`

Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6.20261028-125228-15f913.status).

### smoke: multimodal-agent-transfer `20261028-125754-msd-worker-runner-regression-ed9efc`

Check shared worker dispatch and matrix validation after adding MSD methods [run](experiments/smoke/multimodal-agent-transfer/20261028-125754-msd-worker-runner-regression-ed9efc/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-125754-msd-worker-runner-regression-ed9efc/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-125754-msd-worker-runner-regression-ed9efc.20261028-125754-d9b8c0.status).

### smoke: multimodal-agent-transfer `20261028-125948-msd-worker-runner-regression-corrected-c20761`

Verify MSD proposal evidence and shared worker semantics; correct a stale test that omitted already-recorded failure wall time [run](experiments/smoke/multimodal-agent-transfer/20261028-125948-msd-worker-runner-regression-corrected-c20761/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-125948-msd-worker-runner-regression-corrected-c20761/summary.json), [log](logs/eval/smoke/20261028-125948-msd-worker-runner-regression-corrected-c20761.20261028-125948-ba9c0f.launcher.log), [status](logs/eval/smoke/20261028-125948-msd-worker-runner-regression-corrected-c20761.20261028-125948-ba9c0f.status).

### smoke: multimodal-agent-transfer `20261028-130223-msd-upstream-single-image-parity-a5ca2b`

Compare patched MSD draft hidden states and KV bitwise with unmodified pinned upstream on text and single-image inputs [run](experiments/smoke/multimodal-agent-transfer/20261028-130223-msd-upstream-single-image-parity-a5ca2b/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-130223-msd-upstream-single-image-parity-a5ca2b/summary.json), [log](logs/eval/smoke/20261028-130223-msd-upstream-single-image-parity-a5ca2b.20261028-130223-52c9f6.launcher.log), [status](logs/eval/smoke/20261028-130223-msd-upstream-single-image-parity-a5ca2b.20261028-130223-52c9f6.status).

### smoke: multimodal-agent-transfer `20261028-130807-msd-eager-tree-isolation-ff557c`

Verify eager target tree branch isolation with full-logit serial references and all MSD/ViSkip correctness checks [run](experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/summary.json), [log](logs/eval/smoke/20261028-130807-msd-eager-tree-isolation-ff557c.20261028-130807-f8f315.launcher.log), [status](logs/eval/smoke/20261028-130807-msd-eager-tree-isolation-ff557c.20261028-130807-f8f315.status).

### smoke: multimodal-agent-transfer `20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96`

Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/summary.json), [log](logs/eval/smoke/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96.20261028-130921-bf83ed.launcher.log), [status](logs/eval/smoke/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96.20261028-130921-bf83ed.status).

### smoke: multimodal-agent-transfer `20261028-141322-msd-paired-placement-4e16dd`

Validate two-GPU FP32 Qwen target placement and actual MSD/ViSkip cache isolation with random tiny models [run](experiments/smoke/multimodal-agent-transfer/20261028-141322-msd-paired-placement-4e16dd/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-141322-msd-paired-placement-4e16dd/summary.json), [log](logs/eval/smoke/20261028-141322-msd-paired-placement-4e16dd.20261028-141322-fba3ef.launcher.log), [status](logs/eval/smoke/20261028-141322-msd-paired-placement-4e16dd.20261028-141322-fba3ef.status).

### smoke: multimodal-agent-transfer `20261028-141435-msd-viskip-paired-gpu-matrix-178225`

Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225/summary.json), [log](logs/eval/smoke/20261028-141435-msd-viskip-paired-gpu-matrix-178225.20261028-141435-2af99b.launcher.log), [status](logs/eval/smoke/20261028-141435-msd-viskip-paired-gpu-matrix-178225.20261028-141435-2af99b.status).

### smoke: multimodal-agent-transfer `20261028-142340-stage2-balrog-driver-cpu-9ab1b1`

Check BALROG final-action parsing boundaries, immutable history, stop semantics and stage-two replay contracts [run](experiments/smoke/multimodal-agent-transfer/20261028-142340-stage2-balrog-driver-cpu-9ab1b1/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-142340-stage2-balrog-driver-cpu-9ab1b1/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-142340-stage2-balrog-driver-cpu-9ab1b1.20261028-142340-e8ee0e.status).

### smoke: multimodal-agent-transfer `20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc`

Check BALROG parsing, immutable history and stop semantics; fix test namespace shadowing in Python3.10 harness [run](experiments/smoke/multimodal-agent-transfer/20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc/summary.json), [log](logs/eval/smoke/20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc.20261028-142421-30b84f.launcher.log), [status](logs/eval/smoke/20261028-142421-stage2-balrog-driver-cpu-corrected-cffbbc.20261028-142421-30b84f.status).

### smoke: multimodal-agent-transfer `20261028-142440-msd-balrog-and-context-013ebd`

Check five BALROG development games with visible explanations and exact MSD/ViSkip replay; measure FP32 paired context and full 8192-output capacity [run](experiments/smoke/multimodal-agent-transfer/20261028-142440-msd-balrog-and-context-013ebd/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-142440-msd-balrog-and-context-013ebd/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-142440-msd-balrog-and-context-013ebd.20261028-142440-6da3a5.status).

### smoke: multimodal-agent-transfer `20261028-143013-scienceqa-data-freeze-591106`

Download pinned ScienceQA test/validation sources and freeze image-only test100 plus validation8 with official-ID verification; zero model calls [run](experiments/smoke/multimodal-agent-transfer/20261028-143013-scienceqa-data-freeze-591106/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-143013-scienceqa-data-freeze-591106/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/data/smoke/20261028-143013-scienceqa-data-freeze-591106.20261028-143013-2a69ab.status).

### smoke: multimodal-agent-transfer `20261028-143324-balrog-explicit-final-reminder-a64067`

Check explicit legal final-line examples on three development observations; resolve Baba malformed output before formal sampling [run](experiments/smoke/multimodal-agent-transfer/20261028-143324-balrog-explicit-final-reminder-a64067/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-143324-balrog-explicit-final-reminder-a64067/summary.json), [log](logs/eval/smoke/20261028-143324-balrog-explicit-final-reminder-a64067.20261028-143324-e72904.launcher.log), [status](logs/eval/smoke/20261028-143324-balrog-explicit-final-reminder-a64067.20261028-143324-e72904.status).

### smoke: multimodal-agent-transfer `20261028-144238-balrog-visible-final-multiturn-fa7822`

Recheck five-game multi-turn protocol and exact full/no-history replay with literal legal final endings and full 8192 output reservation [run](experiments/smoke/multimodal-agent-transfer/20261028-144238-balrog-visible-final-multiturn-fa7822/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-144238-balrog-visible-final-multiturn-fa7822/summary.json), [log](logs/eval/smoke/20261028-144238-balrog-visible-final-multiturn-fa7822.20261028-144238-97e069.launcher.log), [status](logs/eval/smoke/20261028-144238-balrog-visible-final-multiturn-fa7822.20261028-144238-97e069.status).

### smoke: multimodal-agent-transfer `20261028-144339-scienceqa-data-freeze-12a88e`

Download pinned ScienceQA test/validation sources and freeze image-only test100 plus validation8 with official-ID verification; zero model calls [run](experiments/smoke/multimodal-agent-transfer/20261028-144339-scienceqa-data-freeze-12a88e/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-144339-scienceqa-data-freeze-12a88e/summary.json), [log](logs/data/smoke/20261028-144339-scienceqa-data-freeze-12a88e.20261028-144339-22a02d.launcher.log), [status](logs/data/smoke/20261028-144339-scienceqa-data-freeze-12a88e.20261028-144339-22a02d.status).

### smoke: multimodal-agent-transfer `20261028-144723-scienceqa-visible-validation-771c47`

Check eight fixed ScienceQA validation images with identical visible explanation/final protocol, full 8192 output reservation and exact AR/MSD/ViSkip output [run](experiments/smoke/multimodal-agent-transfer/20261028-144723-scienceqa-visible-validation-771c47/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-144723-scienceqa-visible-validation-771c47/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-144723-scienceqa-visible-validation-771c47.20261028-144723-fd5c75.status).

### smoke: multimodal-agent-transfer `20261028-144856-scienceqa-validation-summary-88a971`

Validate already generated ScienceQA GPU records after correcting nested task_id lookup in summary; retain original failed controller and do not rerun inference [run](experiments/smoke/multimodal-agent-transfer/20261028-144856-scienceqa-validation-summary-88a971/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-144856-scienceqa-validation-summary-88a971/summary.json), [log](logs/eval/smoke/20261028-144856-scienceqa-validation-summary-88a971.20261028-144856-85b7f0.launcher.log), [status](logs/eval/smoke/20261028-144856-scienceqa-validation-summary-88a971.20261028-144856-85b7f0.status).

### smoke: multimodal-agent-transfer `20261028-145729-scienceqa-balanced-static-3-24451c`

Check the exact balanced static runner on three validation examples before test inference [run](experiments/smoke/multimodal-agent-transfer/20261028-145729-scienceqa-balanced-static-3-24451c/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-145729-scienceqa-balanced-static-3-24451c/summary.json), [log](logs/eval/smoke/20261028-145729-scienceqa-balanced-static-3-24451c.20261028-145729-249311.launcher.log), [status](logs/eval/smoke/20261028-145729-scienceqa-balanced-static-3-24451c.20261028-145729-249311.status).

### formal: multimodal-agent-transfer `20261028-145846-scienceqa-balanced-static-100-cc73d5`

Measure fixed ScienceQA test100 AR/MSD/MSD+ViSkip with balanced paired-GPU orders **Completed: 100 tasks per method, 200 exact comparisons, exit 0; 89 correct/99 protocol-valid per method; model speedup MSD 1.3552×, MSD+ViSkip 1.3540×.** [run](experiments/formal/multimodal-agent-transfer/20261028-145846-scienceqa-balanced-static-100-cc73d5/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-145846-scienceqa-balanced-static-100-cc73d5/summary.json), [log](logs/eval/formal/20261028-145846-scienceqa-balanced-static-100-cc73d5.20261028-145846-c417d3.launcher.log), [status](logs/eval/formal/20261028-145846-scienceqa-balanced-static-100-cc73d5.20261028-145846-c417d3.status).

### smoke: multimodal-agent-transfer `20261028-150505-stage2-screen-rank-check-b909d5`

Verify rank-prefix success selection, exact 100 stopping boundary and persistent lock transactions before four-process screening [run](experiments/smoke/multimodal-agent-transfer/20261028-150505-stage2-screen-rank-check-b909d5/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-150505-stage2-screen-rank-check-b909d5/summary.json), [log](logs/eval/smoke/20261028-150505-stage2-screen-rank-check-b909d5.20261028-150505-fd3945.launcher.log), [status](logs/eval/smoke/20261028-150505-stage2-screen-rank-check-b909d5.20261028-150505-fd3945.status).

### formal: multimodal-agent-transfer `20261028-150624-balrog-msd-screen-success100-139184`

New Qwen BALROG candidate screening with MSD only; stop at 100 rank-ordered successful tasks or 300 frozen candidates **Cancelled by user method change at 15:52: 45 completed, 8 successes; all traces retained; no automatic resume.** [run](experiments/formal/multimodal-agent-transfer/20261028-150624-balrog-msd-screen-success100-139184/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-150624-balrog-msd-screen-success100-139184/summary.json), [log](logs/eval/formal/20261028-150624-balrog-msd-screen-success100-139184.20261028-150624-985e7b.launcher.log), [status](logs/eval/formal/20261028-150624-balrog-msd-screen-success100-139184.20261028-150624-985e7b.status).

### smoke: multimodal-agent-transfer `20261028-160825-hivis-checkpoint-resume-63be14`

Restore the official HiViS Qwen2.5 draft selected for AR/HiViS/HiViS+ViSkip at total context 65535 [run](experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/summary.json), [log](logs/other/smoke/20261028-160825-hivis-checkpoint-resume-63be14.20261028-160826-f8bffe.launcher.log), [status](logs/other/smoke/20261028-160825-hivis-checkpoint-resume-63be14.20261028-160826-f8bffe.status).

### smoke: multimodal-agent-transfer `20261028-161413-hivis-chunked-cpu-correctness-967b25`

Six actual tiny-model checks: chunked target and draft hidden/KV/logits, native AR equivalence, multi-image history, forced ViSkip switching, EOS and budgets [run](experiments/smoke/multimodal-agent-transfer/20261028-161413-hivis-chunked-cpu-correctness-967b25/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-161413-hivis-chunked-cpu-correctness-967b25/summary.json), [log](logs/eval/smoke/20261028-161413-hivis-chunked-cpu-correctness-967b25.20261028-161414-30bb9d.launcher.log), [status](logs/eval/smoke/20261028-161413-hivis-chunked-cpu-correctness-967b25.20261028-161414-30bb9d.status).

### smoke: multimodal-agent-transfer `20261028-161539-hivis-viskip-paired-correctness-c13a87`

Verify paired FP32 AR/HiViS/HiViS+ViSkip against unmodified native Qwen, including multi-image and chunked prefill [run](experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87/summary.json), [log（已清理）](logs/index/20261028-194447-obsolete-log-cleanup/README.md), [status](logs/eval/smoke/20261028-161539-hivis-viskip-paired-correctness-c13a87.20261028-161539-4f6c42.status).

### smoke: multimodal-agent-transfer `20261028-162428-hivis-matrix-summary-audit-245b0e`

Independently validate all 20 retained HiViS GPU responses after fixing only a summary-field lookup; no repeat inference [run](experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e/summary.json), [log](logs/eval/smoke/20261028-162428-hivis-matrix-summary-audit-245b0e.20261028-162428-4d5018.launcher.log), [status](logs/eval/smoke/20261028-162428-hivis-matrix-summary-audit-245b0e.20261028-162428-4d5018.status).

### smoke: multimodal-agent-transfer `20261028-162444-hivis-balrog-and-65535-context-3aa866`

Check five BALROG development games with visible explanations and exact HiViS/ViSkip replay; measure FP32 paired context and full 8192-output capacity [run](experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/summary.json), [log](logs/eval/smoke/20261028-162444-hivis-balrog-and-65535-context-3aa866.20261028-162444-d04d54.launcher.log), [status](logs/eval/smoke/20261028-162444-hivis-balrog-and-65535-context-3aa866.20261028-162444-d04d54.status).

### formal: multimodal-agent-transfer `20261028-162752-hivis-65535-authorized-reruns-3a6acd`

Rerun all previously executed MSD conditions using AR/HiViS/HiViS+ViSkip at total context 65535, after actual correctness and capacity gates [run](experiments/formal/multimodal-agent-transfer/20261028-162752-hivis-65535-authorized-reruns-3a6acd/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-162752-hivis-65535-authorized-reruns-3a6acd/summary.json), [log](logs/eval/formal/20261028-162752-hivis-65535-authorized-reruns-3a6acd.20261028-162752-bf4be2.launcher.log), [status](logs/eval/formal/20261028-162752-hivis-65535-authorized-reruns-3a6acd.20261028-162752-bf4be2.status).

### smoke: multimodal-agent-transfer `20261028-171354-gemma-success-priority-candidates-ecd36d`

Freeze the user-requested Gemma-success-first candidate queue; recheck 100 source successes and initial observations, then deduplicate fallback seeds within 300 model candidates [run](experiments/smoke/multimodal-agent-transfer/20261028-171354-gemma-success-priority-candidates-ecd36d/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-171354-gemma-success-priority-candidates-ecd36d/summary.json), [log](logs/data/smoke/20261028-171354-gemma-success-priority-candidates-ecd36d.20261028-171354-bb4cc6.launcher.log), [status](logs/data/smoke/20261028-171354-gemma-success-priority-candidates-ecd36d.20261028-171354-bb4cc6.status).

### formal: multimodal-agent-transfer `20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf`

Rerun all previously executed MSD conditions using AR/HiViS/HiViS+ViSkip at total context 65535, after actual correctness and capacity gates [run](experiments/formal/multimodal-agent-transfer/20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf/summary.json), [log](logs/eval/formal/20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf.20261028-171541-04baaf.launcher.log), [status](logs/eval/formal/20261028-171541-hivis-65535-gemma-priority-reruns-bad8cf.20261028-171541-04baaf.status).

### smoke: multimodal-agent-transfer `20261028-172256-scienceqa-hivis-balanced-static-8-886cee`

Check the exact balanced static runner on independent validation examples before test inference [run](experiments/smoke/multimodal-agent-transfer/20261028-172256-scienceqa-hivis-balanced-static-8-886cee/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-172256-scienceqa-hivis-balanced-static-8-886cee/summary.json), [log](logs/eval/smoke/20261028-172256-scienceqa-hivis-balanced-static-8-886cee.20261028-172256-c97297.launcher.log), [status](logs/eval/smoke/20261028-172256-scienceqa-hivis-balanced-static-8-886cee.20261028-172256-c97297.status).

### formal: multimodal-agent-transfer `20261028-172637-scienceqa-hivis-balanced-static-100-f9d047`

Measure fixed ScienceQA test100 ar/hivis/hivis_vskip with balanced paired-GPU orders [run](experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047/summary.json), [log](logs/eval/formal/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047.20261028-172637-e8d572.launcher.log), [status](logs/eval/formal/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047.20261028-172637-e8d572.status).

### formal: multimodal-agent-transfer `20261028-172643-balrog-hivis-screen-success100-469655`

New Qwen BALROG candidate screening with hivis; stop at 100 rank-ordered successful tasks or 300 frozen candidates [run](experiments/formal/multimodal-agent-transfer/20261028-172643-balrog-hivis-screen-success100-469655/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-172643-balrog-hivis-screen-success100-469655/summary.json), [log](logs/eval/formal/20261028-172643-balrog-hivis-screen-success100-469655.20261028-172643-38e775.launcher.log), [status](logs/eval/formal/20261028-172643-balrog-hivis-screen-success100-469655.20261028-172643-38e775.status).

### smoke: multimodal-agent-transfer `20261028-193242-hivis-vision-oom-recovery-4da8a3`

Validate memory-bounded FP32 image encoding before resuming the diagnosed BALROG OOM [run](experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3/summary.json), [log](logs/eval/smoke/20261028-193242-hivis-vision-oom-recovery-4da8a3.20261028-193242-6776ba.launcher.log), [status](logs/eval/smoke/20261028-193242-hivis-vision-oom-recovery-4da8a3.20261028-193242-6776ba.status).

### smoke: multimodal-agent-transfer `20261028-193447-balrog-screen-prefix-recovery-39fb3b`

Verify exact deterministic restoration of interrupted screening and retention of completed candidates [run](experiments/smoke/multimodal-agent-transfer/20261028-193447-balrog-screen-prefix-recovery-39fb3b/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261028-193447-balrog-screen-prefix-recovery-39fb3b/summary.json), [log](logs/eval/smoke/20261028-193447-balrog-screen-prefix-recovery-39fb3b.20261028-193447-381054.launcher.log), [status](logs/eval/smoke/20261028-193447-balrog-screen-prefix-recovery-39fb3b.20261028-193447-381054.status).

### formal: multimodal-agent-transfer `20261028-193517-balrog-hivis-vision-recovery-success100-75511a`

Continue HiViS BALROG screening after diagnosed multi-image eager-vision OOM; preserve completed results and restore interrupted prefix [run](experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/summary.json), [log](logs/eval/formal/20261028-193517-balrog-hivis-vision-recovery-success100-75511a.20261028-193517-01a32d.launcher.log), [status](logs/eval/formal/20261028-193517-balrog-hivis-vision-recovery-success100-75511a.20261028-193517-01a32d.status).

### debug: multimodal-agent-transfer `20261029-090808-hivis-success-failure-performance-e159b5`

Compare successful and failed HiViS BALROG screening tasks using frozen outcomes and measured decode traces [run](experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261029-090808-hivis-success-failure-performance-e159b5/summary.json), [log](logs/eval/debug/20261029-090808-hivis-success-failure-performance-e159b5.20261029-090808-48328e.launcher.log), [status](logs/eval/debug/20261029-090808-hivis-success-failure-performance-e159b5.20261029-090808-48328e.status).

### smoke: multimodal-agent-transfer `20261029-091713-balrog-history-inputs-development-42e54c`

Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261029-091713-balrog-history-inputs-development-42e54c/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261029-091713-balrog-history-inputs-development-42e54c/summary.json), [log](logs/data/smoke/20261029-091713-balrog-history-inputs-development-42e54c.20261029-091713-6bfa4f.launcher.log), [status](logs/data/smoke/20261029-091713-balrog-history-inputs-development-42e54c.20261029-091713-6bfa4f.status).

### smoke: multimodal-agent-transfer `20261029-091714-balrog-history-inputs-gemma100-523d14`

Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261029-091714-balrog-history-inputs-gemma100-523d14/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261029-091714-balrog-history-inputs-gemma100-523d14/summary.json), [log](logs/data/smoke/20261029-091714-balrog-history-inputs-gemma100-523d14.20261029-091714-9f059d.launcher.log), [status](logs/data/smoke/20261029-091714-balrog-history-inputs-gemma100-523d14.20261029-091714-9f059d.status).

### smoke: multimodal-agent-transfer `20261029-092005-balrog-history-runner-cpu-c21099`

Five CPU guards for frozen history identity, no future answer leakage and weighted paired metrics [run](experiments/smoke/multimodal-agent-transfer/20261029-092005-balrog-history-runner-cpu-c21099/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261029-092005-balrog-history-runner-cpu-c21099/summary.json), [log](logs/eval/smoke/20261029-092005-balrog-history-runner-cpu-c21099.20261029-092005-78af0d.launcher.log), [status](logs/eval/smoke/20261029-092005-balrog-history-runner-cpu-c21099.20261029-092005-78af0d.status).

### smoke: multimodal-agent-transfer `20261029-092028-balrog-hivis-history-5-7259ee`

Paired AR/HiViS/HiViS+ViSkip full-history replay and no-history ablation on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261029-092028-balrog-hivis-history-5-7259ee/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261029-092028-balrog-hivis-history-5-7259ee/summary.json), [log](logs/eval/smoke/20261029-092028-balrog-hivis-history-5-7259ee.20261029-092028-dddf13.launcher.log), [status](logs/eval/smoke/20261029-092028-balrog-hivis-history-5-7259ee.20261029-092028-dddf13.status).

### formal: multimodal-agent-transfer `20261029-092511-balrog-hivis-history-100-8be71a`

Paired AR/HiViS/HiViS+ViSkip full-history replay and no-history ablation on 100 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/summary.json), [log](logs/eval/formal/20261029-092511-balrog-hivis-history-100-8be71a.20261029-092511-d4728b.launcher.log), [status](logs/eval/formal/20261029-092511-balrog-hivis-history-100-8be71a.20261029-092511-d4728b.status).

### debug: multimodal-agent-transfer `20261029-103129-balrog-history-remaining-work-eta-3be178`

Estimate completion of the fixed 100-task, three-method, two-history formal run from read-only timing snapshots; no model calls. [run](experiments/debug/multimodal-agent-transfer/20261029-103129-balrog-history-remaining-work-eta-3be178/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261029-103129-balrog-history-remaining-work-eta-3be178/summary.json), [log](logs/profile/debug/20261029-103129-balrog-history-remaining-work-eta-3be178.20261029-103129-f98702.launcher.log), [status](logs/profile/debug/20261029-103129-balrog-history-remaining-work-eta-3be178.20261029-103129-f98702.status).

### debug: success-conditioned-agent `20261030-095234-pilot1-gap-diagnosis-97b65f`

Pilot-1 gap diagnosis using archived formal results, no inference. [run](experiments/debug/success-conditioned-agent/20261030-095234-pilot1-gap-diagnosis-97b65f/run.json), [summary](experiments/debug/success-conditioned-agent/20261030-095234-pilot1-gap-diagnosis-97b65f/summary.json), [log](logs/profile/debug/20261030-095234-pilot1-gap-diagnosis-97b65f.20261030-095236-03bbed.launcher.log), [status](logs/profile/debug/20261030-095234-pilot1-gap-diagnosis-97b65f.20261030-095236-03bbed.status).

### debug: success-conditioned-agent `20261030-095501-pilot1-gap-diagnosis-aa6907`

Pilot-1 gap diagnosis using archived formal results, no inference. [run](experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/run.json), [summary](experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/summary.json), [log](logs/profile/debug/20261030-095501-pilot1-gap-diagnosis-aa6907.20261030-095501-16bd10.launcher.log), [status](logs/profile/debug/20261030-095501-pilot1-gap-diagnosis-aa6907.20261030-095501-16bd10.status).

2026-10-30诊断更正：`20261030-095234-pilot1-gap-diagnosis-97b65f`的BALROG bootstrap分层已由`20261030-095501-pilot1-gap-diagnosis-aa6907`修正；原点估计不变，旧结果保留。请使用[最新诊断](experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/results/diagnosis.md)。

### smoke: BALROG reproduction `20261030-103721-paired-layer-check-d54b92`

Frozen five-task protocol; [run](experiments/smoke/balrog-reproduction/20261030-103721-paired-layer-check-d54b92/run.json), [summary](experiments/smoke/balrog-reproduction/20261030-103721-paired-layer-check-d54b92/summary.json), [log](logs/eval/smoke/20261030-103721-paired-layer-check-d54b92.20261030-103721-ae6f016b.launcher.log), [status](logs/eval/smoke/20261030-103721-paired-layer-check-d54b92.20261030-103721-ae6f016b.status).

### smoke: balrog-image-ablation `20261030-113658-image-ablation-data-development-c0e7b5`

Development BALROG replay inputs with and without images; zero model calls [run](experiments/smoke/balrog-image-ablation/20261030-113658-image-ablation-data-development-c0e7b5/run.json), [summary](experiments/smoke/balrog-image-ablation/20261030-113658-image-ablation-data-development-c0e7b5/summary.json), [log](logs/data/smoke/20261030-113658-image-ablation-data-development-c0e7b5.20261030-113658-42b9d4.launcher.log), [status](logs/data/smoke/20261030-113658-image-ablation-data-development-c0e7b5.20261030-113658-42b9d4.status).

### smoke: balrog-image-ablation `20261030-113700-image-ablation-data-fixed100-f64252`

Fixed 100-task BALROG replay inputs with and without images; zero model calls [run](experiments/smoke/balrog-image-ablation/20261030-113700-image-ablation-data-fixed100-f64252/run.json), [summary](experiments/smoke/balrog-image-ablation/20261030-113700-image-ablation-data-fixed100-f64252/summary.json), [log](logs/data/smoke/20261030-113700-image-ablation-data-fixed100-f64252.20261030-113700-436656.launcher.log), [status](logs/data/smoke/20261030-113700-image-ablation-data-fixed100-f64252.20261030-113700-436656.status).

### smoke: balrog-image-ablation `20261030-113758-image-ablation-development-72da78`

Paired AR/EAGLE-3/DFlash replay of 8 BALROG turns with and without images (4 development tasks); passed 48/48, exact method agreement and source reproduction; 5/8 text-only turns hit the 8192-token cap in repetition loops [run](experiments/smoke/balrog-image-ablation/20261030-113758-image-ablation-development-72da78/run.json), [summary](experiments/smoke/balrog-image-ablation/20261030-113758-image-ablation-development-72da78/summary.json), [log](logs/eval/smoke/20261030-113758-image-ablation-development-72da78.20261030-113758-e9a76f.launcher.log), [status](logs/eval/smoke/20261030-113758-image-ablation-development-72da78.20261030-113758-e9a76f.status).

### formal: balrog-image-ablation `20261030-142830-image-ablation-fixed100-5736d4`

**Interrupted 2026-10-30 14:44 at user request (exit 1, 28 partial responses, not a result).** Paired AR/EAGLE-3/DFlash replay of 1051 BALROG turns with and without images (100 fixed tasks) [run](experiments/formal/balrog-image-ablation/20261030-142830-image-ablation-fixed100-5736d4/run.json), [summary](experiments/formal/balrog-image-ablation/20261030-142830-image-ablation-fixed100-5736d4/summary.json), [log](logs/eval/formal/20261030-142830-image-ablation-fixed100-5736d4.20261030-142830-80cfcf.launcher.log), [status](logs/eval/formal/20261030-142830-image-ablation-fixed100-5736d4.20261030-142830-80cfcf.status).

### debug: balrog-image-ablation `20261030-150646-repetition-stop-calibration`

CPU calibration of the exact-loop stop rule for the image ablation; chosen rule has 0 triggers on 1552 natural outputs [run](experiments/debug/balrog-image-ablation/20261030-150646-repetition-stop-calibration/run.json), [summary](experiments/debug/balrog-image-ablation/20261030-150646-repetition-stop-calibration/summary.json), [log](logs/profile/debug/20261030-150646-repetition-stop-calibration.log).

### formal (sequencer): balrog-image-ablation `20261030-152149-image-ablation-smoke-then-formal`

**Stopped 2026-10-30 15:27 at user request while still waiting for GPU 4, before launching any run (its status file reports exit_code=0 although it was interrupted).** Waits for all 8 reserved GPUs, runs the development smoke, and starts the fixed-100 formal run only if the smoke passes; the smoke and formal runs are indexed separately when created [log](logs/eval/formal/20261030-152149-image-ablation-smoke-then-formal.20261030-152149-14852.launcher.log), [wait log](logs/eval/formal/20261030-152149-image-ablation-smoke-then-formal.20261030-152149-14852.wait.log), [status](logs/eval/formal/20261030-152149-image-ablation-smoke-then-formal.20261030-152149-14852.status).

### smoke: balrog-image-ablation `20261030-152904-image-ablation-development-b510ba`

Paired AR/EAGLE-3/DFlash replay of 8 BALROG turns with and without images (4 development tasks) [run](experiments/smoke/balrog-image-ablation/20261030-152904-image-ablation-development-b510ba/run.json), [summary](experiments/smoke/balrog-image-ablation/20261030-152904-image-ablation-development-b510ba/summary.json), [log](logs/eval/smoke/20261030-152904-image-ablation-development-b510ba.20261030-152904-8d676b.launcher.log), [status](logs/eval/smoke/20261030-152904-image-ablation-development-b510ba.20261030-152904-8d676b.status).

### formal: balrog-image-ablation `20261030-164930-image-ablation-fixed100-c656fc`

Paired AR/EAGLE-3/DFlash replay of 1051 BALROG turns with and without images (100 fixed tasks) [run](experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/run.json), [summary](experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/summary.json), [log](logs/eval/formal/20261030-164930-image-ablation-fixed100-c656fc.20261030-164930-2296d3.launcher.log), [status](logs/eval/formal/20261030-164930-image-ablation-fixed100-c656fc.20261030-164930-2296d3.status).

### smoke: balrog-image-ablation `20261101-105547-image-ablation-rebalance-check-abc7c5`

Validate three spare pairs and missing-cell scheduling [run](experiments/smoke/balrog-image-ablation/20261101-105547-image-ablation-rebalance-check-abc7c5/run.json), [summary](experiments/smoke/balrog-image-ablation/20261101-105547-image-ablation-rebalance-check-abc7c5/summary.json), [log](logs/eval/smoke/20261101-105547-image-ablation-rebalance-check-abc7c5.20261101-105547-563260.launcher.log), [status](logs/eval/smoke/20261101-105547-image-ablation-rebalance-check-abc7c5.20261101-105547-563260.status).

### debug: balrog-image-ablation `20261101-105652-image-ablation-safe-handoff-903b1b`

Wait for the new-pair smoke, preserve the current response, stop the old controller at a completed-response boundary, then launch a frozen four-pair continuation [run](experiments/debug/balrog-image-ablation/20261101-105652-image-ablation-safe-handoff-903b1b/run.json), [summary](experiments/debug/balrog-image-ablation/20261101-105652-image-ablation-safe-handoff-903b1b/summary.json), [log](logs/other/debug/20261101-105652-image-ablation-safe-handoff-903b1b.20261101-105652-25e055.launcher.log), [status](logs/other/debug/20261101-105652-image-ablation-safe-handoff-903b1b.20261101-105652-25e055.status).

### debug: balrog-image-ablation `20261101-105825-image-ablation-safe-handoff-b4f928`

Wait for the new-pair smoke, preserve the current response, stop the old controller at a completed-response boundary, then launch a frozen four-pair continuation [run](experiments/debug/balrog-image-ablation/20261101-105825-image-ablation-safe-handoff-b4f928/run.json), [summary](experiments/debug/balrog-image-ablation/20261101-105825-image-ablation-safe-handoff-b4f928/summary.json), [log](logs/other/debug/20261101-105825-image-ablation-safe-handoff-b4f928.20261101-105825-d0c99f.launcher.log), [status](logs/other/debug/20261101-105825-image-ablation-safe-handoff-b4f928.20261101-105825-d0c99f.status).

### formal: balrog-image-ablation `20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3`

Complete the authorized fixed-100 image ablation by distributing only missing EAGLE-3 cells across four GPU pairs [run](experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/summary.json), [log](logs/eval/formal/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3.20261101-110117-88f79e.launcher.log), [status](logs/eval/formal/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3.20261101-110117-88f79e.status).

### debug: balrog-image-ablation `20261101-144642-image-ablation-completion-audit-0355dc`

Independently reconcile the completed 6306-cell formal image ablation, timing sums, hardware/EOS cohorts, worker exits and preregistered outcome rules without inference [run](experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/run.json), [summary](experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/summary.json), [log](logs/eval/debug/20261101-144642-image-ablation-completion-audit-0355dc.20261101-144642-a5b942.launcher.log), [status](logs/eval/debug/20261101-144642-image-ablation-completion-audit-0355dc.20261101-144642-a5b942.status).

### formal 完成核验：BALROG带图／去图对照（2026-11-01）

[四组并行续跑](experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/README.md)于12:38:43 +08:00退出0，6306/6306响应完整，继承5800并新增506。3个不一致轮次整体排除，主口径1048轮；均EOS896轮的去图纯解码收益相对带图提高EAGLE-3 7.67%、DFlash 7.58%，同卡组且均EOS726轮仍支持该方向。[零推理独立完成核验](experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/summary.json)已退出0；完整边界见[实验专题](../docs/research/balrog-image-ablation.md#2026-11-01-正式完成与结果)。

### formal: balrog-image-ablation `20261101-151210-image-ablation-two-panel-figure-ace2c4`

Visualize the full comparable BALROG cohort in one row of two panels: relative aggregate effects and per-task paired decode speedups. [run](experiments/formal/balrog-image-ablation/20261101-151210-image-ablation-two-panel-figure-ace2c4/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-151210-image-ablation-two-panel-figure-ace2c4/summary.json), [log](logs/profile/formal/20261101-151210-image-ablation-two-panel-figure-ace2c4.20261101-151210-d31810.launcher.log), [status](logs/profile/formal/20261101-151210-image-ablation-two-panel-figure-ace2c4.20261101-151210-d31810.status).

### debug: balrog-image-ablation `20261101-152120-image-ablation-detailed-figure-0997f0`

Detailed 1x2 full-cohort BALROG figure with absolute metrics, paired effect intervals, task scatter and empirical marginal histograms. [run](experiments/debug/balrog-image-ablation/20261101-152120-image-ablation-detailed-figure-0997f0/run.json), [summary](experiments/debug/balrog-image-ablation/20261101-152120-image-ablation-detailed-figure-0997f0/summary.json), [log](logs/profile/debug/20261101-152120-image-ablation-detailed-figure-0997f0.20261101-152120-76d034.launcher.log), [status](logs/profile/debug/20261101-152120-image-ablation-detailed-figure-0997f0.20261101-152120-76d034.status).

### formal: balrog-image-ablation `20261101-152302-image-ablation-detailed-figure-26f42f`

Detailed 1x2 full-cohort BALROG figure with absolute metrics, paired effect intervals, task scatter and empirical marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-152302-image-ablation-detailed-figure-26f42f/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-152302-image-ablation-detailed-figure-26f42f/summary.json), [log](logs/profile/formal/20261101-152302-image-ablation-detailed-figure-26f42f.20261101-152302-300a74.launcher.log), [status](logs/profile/formal/20261101-152302-image-ablation-detailed-figure-26f42f.20261101-152302-300a74.status).

### formal: balrog-image-ablation `20261101-153019-image-ablation-grouped-bars-96d560`

Full-cohort BALROG 1x2 figure: grouped bars of four relative gains with paired confidence intervals; preserve the task scatter and empirical marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-153019-image-ablation-grouped-bars-96d560/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-153019-image-ablation-grouped-bars-96d560/summary.json), [log](logs/profile/formal/20261101-153019-image-ablation-grouped-bars-96d560.20261101-153019-4f81c1.launcher.log), [status](logs/profile/formal/20261101-153019-image-ablation-grouped-bars-96d560.20261101-153019-4f81c1.status).

### formal: balrog-image-ablation `20261101-153709-image-ablation-grouped-bars-055ab7`

Full-cohort BALROG 1x2 figure: grouped bars of four relative gains with paired confidence intervals; preserve the task scatter and empirical marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-153709-image-ablation-grouped-bars-055ab7/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-153709-image-ablation-grouped-bars-055ab7/summary.json), [log](logs/profile/formal/20261101-153709-image-ablation-grouped-bars-055ab7.20261101-153709-935d2b.launcher.log), [status](logs/profile/formal/20261101-153709-image-ablation-grouped-bars-055ab7.20261101-153709-935d2b.status).

### formal: balrog-image-ablation `20261101-154714-image-ablation-dual-axis-9ef0b3`

Full-cohort BALROG 1x2 figure: primary relative-gain bars on the left axis, with-image/text-only throughput lines on the right axis; preserve the task scatter and marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-154714-image-ablation-dual-axis-9ef0b3/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-154714-image-ablation-dual-axis-9ef0b3/summary.json), [log](logs/profile/formal/20261101-154714-image-ablation-dual-axis-9ef0b3.20261101-154714-c27c18.launcher.log), [status](logs/profile/formal/20261101-154714-image-ablation-dual-axis-9ef0b3.20261101-154714-c27c18.status).

### formal: balrog-image-ablation `20261101-155049-image-ablation-dual-axis-d1f06d`

Full-cohort BALROG 1x2 figure: primary relative-gain bars on the left axis, with-image/text-only throughput lines on the right axis; preserve the task scatter and marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-155049-image-ablation-dual-axis-d1f06d/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-155049-image-ablation-dual-axis-d1f06d/summary.json), [log](logs/profile/formal/20261101-155049-image-ablation-dual-axis-d1f06d.20261101-155049-2b43be.launcher.log), [status](logs/profile/formal/20261101-155049-image-ablation-dual-axis-d1f06d.20261101-155049-2b43be.status).

### formal: balrog-image-ablation `20261101-155901-image-ablation-dual-axis-ar-e4cafe`

Full-cohort BALROG 1x2 figure: SD primary relative-gain bars and AR/EAGLE-3/DFlash with-image/text-only throughput lines; preserve the task scatter and marginal histograms. [run](experiments/formal/balrog-image-ablation/20261101-155901-image-ablation-dual-axis-ar-e4cafe/run.json), [summary](experiments/formal/balrog-image-ablation/20261101-155901-image-ablation-dual-axis-ar-e4cafe/summary.json), [log](logs/profile/formal/20261101-155901-image-ablation-dual-axis-ar-e4cafe.20261101-155901-c1cac6.launcher.log), [status](logs/profile/formal/20261101-155901-image-ablation-dual-axis-ar-e4cafe.20261101-155901-c1cac6.status).

### formal: balrog-image-ablation `20261102-092407-image-ablation-ar100-conditions-5abcea`

Full-cohort BALROG 1x2 figure: paired with-image/text-only bars for each method, normalized to matching-condition AR=100, plus absolute throughput lines; preserve the task scatter. [run](experiments/formal/balrog-image-ablation/20261102-092407-image-ablation-ar100-conditions-5abcea/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-092407-image-ablation-ar100-conditions-5abcea/summary.json), [log](logs/profile/formal/20261102-092407-image-ablation-ar100-conditions-5abcea.20261102-092407-79a52a.launcher.log), [status](logs/profile/formal/20261102-092407-image-ablation-ar100-conditions-5abcea.20261102-092407-79a52a.status).

### formal: balrog-image-ablation `20261102-093047-image-ablation-ar100-conditions-99aa24`

Full-cohort BALROG 1x2 figure: paired with-image/text-only bars for each method, normalized to matching-condition AR=100, plus absolute throughput lines; preserve the task scatter. [run](experiments/formal/balrog-image-ablation/20261102-093047-image-ablation-ar100-conditions-99aa24/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-093047-image-ablation-ar100-conditions-99aa24/summary.json), [log](logs/profile/formal/20261102-093047-image-ablation-ar100-conditions-99aa24.20261102-093047-2435b4.launcher.log), [status](logs/profile/formal/20261102-093047-image-ablation-ar100-conditions-99aa24.20261102-093047-2435b4.status).

### formal: balrog-image-ablation `20261102-150331-image-ablation-speed-and-acceptance-77dab1`

Full-cohort BALROG 1x2 figure: AR=100 condition bars and throughput lines, with an aligned accepted-draft-length comparison below; preserve the task scatter. [run](experiments/formal/balrog-image-ablation/20261102-150331-image-ablation-speed-and-acceptance-77dab1/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-150331-image-ablation-speed-and-acceptance-77dab1/summary.json), [log](logs/profile/formal/20261102-150331-image-ablation-speed-and-acceptance-77dab1.20261102-150331-eec8de.launcher.log), [status](logs/profile/formal/20261102-150331-image-ablation-speed-and-acceptance-77dab1.20261102-150331-eec8de.status).

### formal: balrog-image-ablation `20261102-152002-image-ablation-acceptance-scatter-1957cc`

Full-cohort BALROG 1x2 figure: AR=100 condition bars and throughput lines on the left; per-task accepted-draft-length scatter and marginal distributions on the right. [run](experiments/formal/balrog-image-ablation/20261102-152002-image-ablation-acceptance-scatter-1957cc/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-152002-image-ablation-acceptance-scatter-1957cc/summary.json), [log](logs/profile/formal/20261102-152002-image-ablation-acceptance-scatter-1957cc.20261102-152002-448966.launcher.log), [status](logs/profile/formal/20261102-152002-image-ablation-acceptance-scatter-1957cc.20261102-152002-448966.status).

### formal: balrog-image-ablation `20261102-155706-image-ablation-clean-labels-04c7bf`

Clean 1x2 paper figure with panel titles below the plots: AR=100 bars/throughput lines and per-task accepted draft lengths; explanatory callouts moved to the caption. [run](experiments/formal/balrog-image-ablation/20261102-155706-image-ablation-clean-labels-04c7bf/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-155706-image-ablation-clean-labels-04c7bf/summary.json), [log](logs/profile/formal/20261102-155706-image-ablation-clean-labels-04c7bf.20261102-155706-6e1d9b.launcher.log), [status](logs/profile/formal/20261102-155706-image-ablation-clean-labels-04c7bf.20261102-155706-6e1d9b.status).

### formal: balrog-image-ablation `20261102-161839-image-ablation-marginal-counts-f7c545`

Clean 1x2 paper figure with panel titles below, retaining Task counts labels and scales on both accepted-length marginal histograms. [run](experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/run.json), [summary](experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/summary.json), [log](logs/profile/formal/20261102-161839-image-ablation-marginal-counts-f7c545.20261102-161839-961857.launcher.log), [status](logs/profile/formal/20261102-161839-image-ablation-marginal-counts-f7c545.20261102-161839-961857.status).

### formal: multimodal-agent-transfer `20261102-163535-pilot2-all-outcome-statistics-369973`

Recompute all-outcome pilot-2 timing, throughput, acceptance, quality and ViSkip activation statistics. [run](experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/summary.json), [log](logs/profile/formal/20261102-163535-pilot2-all-outcome-statistics-369973.20261102-163535-4f35d6.launcher.log), [status](logs/profile/formal/20261102-163535-pilot2-all-outcome-statistics-369973.20261102-163535-4f35d6.status).

### debug: multimodal-agent-transfer `20261102-164658-pilot2-history-acceptance-gap-c5967a`

Explain the observed full/no-history accepted-length gap using paired turns, task weighting, and prior-output repetition. [run](experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261102-164658-pilot2-history-acceptance-gap-c5967a/summary.json), [log](logs/profile/debug/20261102-164658-pilot2-history-acceptance-gap-c5967a.20261102-164658-01b1ba.launcher.log), [status](logs/profile/debug/20261102-164658-pilot2-history-acceptance-gap-c5967a.20261102-164658-01b1ba.status).

### smoke: `20261102-210505-hivis-round-cache-cpu-c7d5fc`

Preparation failed before launch: [summary](experiments/smoke/multimodal-agent-transfer/20261102-210505-hivis-round-cache-cpu-c7d5fc/summary.json).

### smoke: multimodal-agent-transfer `20261102-210519-hivis-round-cache-cpu-corrected-cb4b32`

Validate cross-turn KV identity, isolation, generated suffix, actual tiny AR/HiViS/forced ViSkip and frozen replay contracts [run](experiments/smoke/multimodal-agent-transfer/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32/summary.json), [log](logs/eval/smoke/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32.20261102-210519-9fd486.launcher.log), [status](logs/eval/smoke/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32.20261102-210519-9fd486.status).

### smoke: multimodal-agent-transfer `20261102-210556-balrog-hivis-cached-history-5-517c92`

AR/HiViS/HiViS+ViSkip full-history replay with verified cross-turn KV reuse on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261102-210556-balrog-hivis-cached-history-5-517c92/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261102-210556-balrog-hivis-cached-history-5-517c92/summary.json), [log](logs/eval/smoke/20261102-210556-balrog-hivis-cached-history-5-517c92.20261102-210556-4b2fc5.launcher.log), [status](logs/eval/smoke/20261102-210556-balrog-hivis-cached-history-5-517c92.20261102-210556-4b2fc5.status).

### smoke: multimodal-agent-transfer `20261102-211156-hivis-cache-disabled-reference-0435a7`

Explicit cache-disabled real-weight regression against frozen uncached AR development outputs, independently of namespace-reset checks [run](experiments/smoke/multimodal-agent-transfer/20261102-211156-hivis-cache-disabled-reference-0435a7/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261102-211156-hivis-cache-disabled-reference-0435a7/summary.json), [log](logs/eval/smoke/20261102-211156-hivis-cache-disabled-reference-0435a7.20261102-211156-8c09fd.launcher.log), [status](logs/eval/smoke/20261102-211156-hivis-cache-disabled-reference-0435a7.20261102-211156-8c09fd.status).

### formal: multimodal-agent-transfer `20261102-211634-balrog-hivis-cached-history-100-03b8b9`

完成核验（2026-11-03）：01:01退出0，100任务/14202响应完整，9468项配对及全部源输出一致；重启0次。HiViS/HiViS＋ViSkip模型时间加速1.919×/1.916×。

AR/HiViS/HiViS+ViSkip full-history replay with verified cross-turn KV reuse on 100 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/summary.json), [log](logs/eval/formal/20261102-211634-balrog-hivis-cached-history-100-03b8b9.20261102-211634-3a6c7c.launcher.log), [status](logs/eval/formal/20261102-211634-balrog-hivis-cached-history-100-03b8b9.20261102-211634-3a6c7c.status).

### formal: multimodal-agent-transfer `20261103-095854-pilot2-cached-versus-uncached-a2c078`

Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-095854-pilot2-cached-versus-uncached-a2c078/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-095854-pilot2-cached-versus-uncached-a2c078/summary.json), [log](logs/profile/formal/20261103-095854-pilot2-cached-versus-uncached-a2c078.20261103-095854-322d64.launcher.log), [status](logs/profile/formal/20261103-095854-pilot2-cached-versus-uncached-a2c078.20261103-095854-322d64.status).

### formal: multimodal-agent-transfer `20261103-095908-pilot2-cached-versus-uncached-1a4acc`

Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-095908-pilot2-cached-versus-uncached-1a4acc/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-095908-pilot2-cached-versus-uncached-1a4acc/summary.json), [log](logs/profile/formal/20261103-095908-pilot2-cached-versus-uncached-1a4acc.20261103-095908-c93911.launcher.log), [status](logs/profile/formal/20261103-095908-pilot2-cached-versus-uncached-1a4acc.20261103-095908-c93911.status).

### formal: multimodal-agent-transfer `20261103-095942-pilot2-cached-versus-uncached-d1ea42`

Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-095942-pilot2-cached-versus-uncached-d1ea42/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-095942-pilot2-cached-versus-uncached-d1ea42/summary.json), [log](logs/profile/formal/20261103-095942-pilot2-cached-versus-uncached-d1ea42.20261103-095943-fdbe7b.launcher.log), [status](logs/profile/formal/20261103-095942-pilot2-cached-versus-uncached-d1ea42.20261103-095943-fdbe7b.status).

### formal: multimodal-agent-transfer `20261103-100021-pilot2-cached-versus-uncached-751222`

分析已完成，退出0：14202条完整历史响应输入/输出及实际接受计数全部对应一致；12个条件×方法统计单元已核对，提议路径计数的两条差异另存。

Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-100021-pilot2-cached-versus-uncached-751222/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-100021-pilot2-cached-versus-uncached-751222/summary.json), [log](logs/profile/formal/20261103-100021-pilot2-cached-versus-uncached-751222.20261103-100021-b6b4df.launcher.log), [status](logs/profile/formal/20261103-100021-pilot2-cached-versus-uncached-751222.20261103-100021-b6b4df.status).

### formal: multimodal-agent-transfer `20261103-102659-pilot2-cached-versus-uncached-851f41`

分析完成，退出0；新增上下文均值、每周期提交量和摊销解码耗时，吞吐分解恒等式通过核对。

Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/summary.json), [log](logs/profile/formal/20261103-102659-pilot2-cached-versus-uncached-851f41.20261103-102659-7cbef2.launcher.log), [status](logs/profile/formal/20261103-102659-pilot2-cached-versus-uncached-851f41.20261103-102659-7cbef2.status).

### formal: multimodal-agent-transfer `20261103-104812-pilot2-cached-trajectory-trends-cb297b`

分析完成并退出0：全量14202响应统计复现，固定72条长轨迹的8窗口、配对bootstrap和同输出/worker重置检查已归档，PNG/PDF/SVG已核对。

Analyze cached full-history decode performance versus agent turn and input length, with fixed-cohort and identical-output sensitivity checks. [run](experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/summary.json), [log](logs/profile/formal/20261103-104812-pilot2-cached-trajectory-trends-cb297b.20261103-104812-873033.launcher.log), [status](logs/profile/formal/20261103-104812-pilot2-cached-trajectory-trends-cb297b.20261103-104812-873033.status).

### formal: multimodal-agent-transfer `20261103-110646-balrog-cached-failure100-extension-f4335c`

Complete 100 long failed BALROG trajectories by reusing measured72 and adding28 paired full-history cached AR/HiViS tasks [run](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/summary.json), [log](logs/eval/formal/20261103-110646-balrog-cached-failure100-extension-f4335c.20261103-110646-a7fed4.launcher.log), [status](logs/eval/formal/20261103-110646-balrog-cached-failure100-extension-f4335c.20261103-110646-a7fed4.status).

### smoke: multimodal-agent-transfer `20261103-110646-balrog-failure-extension-cpu-c0f17a`

Verify paired replay aggregation and rank-stable failure selection with excluded existing identities [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-failure-extension-cpu-c0f17a/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-failure-extension-cpu-c0f17a/summary.json), [log](logs/eval/smoke/20261103-110646-balrog-failure-extension-cpu-c0f17a.20261103-110646-ce86d8.launcher.log), [status](logs/eval/smoke/20261103-110646-balrog-failure-extension-cpu-c0f17a.20261103-110646-ce86d8.status).

### smoke: multimodal-agent-transfer `20261103-110646-balrog-history-inputs-failures28-e1ee94`

Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-history-inputs-failures28-e1ee94/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-history-inputs-failures28-e1ee94/summary.json), [log](logs/data/smoke/20261103-110646-balrog-history-inputs-failures28-e1ee94.20261103-110646-6d5f20.launcher.log), [status](logs/data/smoke/20261103-110646-balrog-history-inputs-failures28-e1ee94.20261103-110646-6d5f20.status).

### smoke: multimodal-agent-transfer `20261103-110646-balrog-hivis-cached-history-5-5261be`

ar/hivis full-history replay with verified cross-turn KV reuse on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-hivis-cached-history-5-5261be/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-hivis-cached-history-5-5261be/summary.json), [log](logs/eval/smoke/20261103-110646-balrog-hivis-cached-history-5-5261be.20261103-110646-869f77.launcher.log), [status](logs/eval/smoke/20261103-110646-balrog-hivis-cached-history-5-5261be.20261103-110646-869f77.status).

### formal: multimodal-agent-transfer `20261103-111603-balrog-hivis-cached-history-28-e3b19f`

ar/hivis full-history replay with verified cross-turn KV reuse on 28 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261103-111603-balrog-hivis-cached-history-28-e3b19f/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-111603-balrog-hivis-cached-history-28-e3b19f/summary.json), [log](logs/eval/formal/20261103-111603-balrog-hivis-cached-history-28-e3b19f.20261103-111603-7ea9c1.launcher.log), [status](logs/eval/formal/20261103-111603-balrog-hivis-cached-history-28-e3b19f.20261103-111603-7ea9c1.status).

### formal: multimodal-agent-transfer `20261103-134349-pilot2-normalized-cycle-progress-f9e28f`

Check whether HiViS acceptance decreases over normalized task-level speculative progress in BALROG versus ScienceQA, including uniform terminal-cycle sensitivity. [run](experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-134349-pilot2-normalized-cycle-progress-f9e28f/summary.json), [log](logs/profile/formal/20261103-134349-pilot2-normalized-cycle-progress-f9e28f.20261103-134349-61106b.launcher.log), [status](logs/profile/formal/20261103-134349-pilot2-normalized-cycle-progress-f9e28f.20261103-134349-61106b.status).

### formal: multimodal-agent-transfer `20261103-134832-pilot2-cycle-progress-panel-b-c74198`

Render only original panel b of the normalized cycle-progress figure, as requested. [run](experiments/formal/multimodal-agent-transfer/20261103-134832-pilot2-cycle-progress-panel-b-c74198/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-134832-pilot2-cycle-progress-panel-b-c74198/summary.json), [log](logs/profile/formal/20261103-134832-pilot2-cycle-progress-panel-b-c74198.20261103-134832-3bf011.launcher.log), [status](logs/profile/formal/20261103-134832-pilot2-cycle-progress-panel-b-c74198.20261103-134832-3bf011.status).

### smoke: multimodal-agent-transfer `20261103-135337-ai2d-test100-data-freeze-8b4429`

Freeze100 AI2D single-image multiple-choice test questions and audit publisher hashes, prompts and separate scoring labels. [run](experiments/smoke/multimodal-agent-transfer/20261103-135337-ai2d-test100-data-freeze-8b4429/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-135337-ai2d-test100-data-freeze-8b4429/summary.json), [log](logs/data/smoke/20261103-135337-ai2d-test100-data-freeze-8b4429.20261103-135337-168236.launcher.log), [status](logs/data/smoke/20261103-135337-ai2d-test100-data-freeze-8b4429.20261103-135337-168236.status).

### formal: multimodal-agent-transfer `20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e`

Evaluate a second single-turn multimodal benchmark, AI2D test100, using AR and HiViS under the ScienceQA FP32 visible-reasoning protocol. [run](experiments/formal/multimodal-agent-transfer/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e/summary.json), [log](logs/eval/formal/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e.20261103-135743-b0fae3.launcher.log), [status](logs/eval/formal/20261103-135742-ai2d-hivis-ar-single-turn-100-bc984e.20261103-135743-b0fae3.status).

### smoke: multimodal-agent-transfer `20261103-135805-ai2d-hivis-balanced-static-8-0768af`

Check the exact balanced static runner on independent validation examples before test inference [run](experiments/smoke/multimodal-agent-transfer/20261103-135805-ai2d-hivis-balanced-static-8-0768af/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-135805-ai2d-hivis-balanced-static-8-0768af/summary.json), [log](logs/eval/smoke/20261103-135805-ai2d-hivis-balanced-static-8-0768af.20261103-135806-940688.launcher.log), [status](logs/eval/smoke/20261103-135805-ai2d-hivis-balanced-static-8-0768af.20261103-135806-940688.status).

### formal: multimodal-agent-transfer `20261103-140018-ai2d-hivis-balanced-static-100-e75df6`

Measure fixed ai2d test100 ar/hivis with balanced paired-GPU orders [run](experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/summary.json), [log](logs/eval/formal/20261103-140018-ai2d-hivis-balanced-static-100-e75df6.20261103-140018-9e1b07.launcher.log), [status](logs/eval/formal/20261103-140018-ai2d-hivis-balanced-static-100-e75df6.20261103-140018-9e1b07.status).

### 2026-11-03 14:20 完成核对

- **formal：AI2D单轮100题** — 14:06退出0，AR/HiViS各100回复、100项输出配对一致；错误答案与1题格式失败均保留，重启0次。[正式汇总](experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/summary.json)。
- **formal：BALROG失败轨迹100题** — 14:20新增28题及合并运行均退出0，原72＋新28，12800条回复、6400项配对通过，重启0次。[合并汇总](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/summary.json)、[分层结果](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/results/cohorts.json)。

### formal: multimodal-agent-transfer `20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd`

Update the single-panel cycle-progress figure with completed BALROG failure100, ScienceQA100 andAI2D100 using HiViS raw speculative cycles. [run](experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/summary.json), [log](logs/profile/formal/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd.20261103-142721-221c7c.launcher.log), [status](logs/profile/formal/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd.20261103-142721-221c7c.status).

### formal: multimodal-agent-transfer `20261103-144146-pilot2-cycle-progress-cache-paired-d34e85`

Plot BALROG full-history per-request cold-KV acceptance versus normal cross-turn reuse on the same72 long-failure tasks, alongside static controls. [run](experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85/summary.json), [log](logs/profile/formal/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85.20261103-144146-8b9e57.launcher.log), [status](logs/profile/formal/20261103-144146-pilot2-cycle-progress-cache-paired-d34e85.20261103-144146-8b9e57.status).

### smoke: multimodal-agent-transfer `20261103-150221-miniwob-browser-environment-70b9a9`

Prepare pinned local MiniWoB webpages, isolated CPU environment and matching Chromium/driver before browser reachability checks. [run](experiments/smoke/multimodal-agent-transfer/20261103-150221-miniwob-browser-environment-70b9a9/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-150221-miniwob-browser-environment-70b9a9/summary.json), [log](logs/data/smoke/20261103-150221-miniwob-browser-environment-70b9a9.20261103-150221-0b826d.launcher.log), [status](logs/data/smoke/20261103-150221-miniwob-browser-environment-70b9a9.20261103-150221-0b826d.status).

### smoke: multimodal-agent-transfer `20261103-150806-miniwob-browser-environment-f79ac7`

Prepare pinned local MiniWoB webpages, isolated CPU environment and matching Chromium/driver before browser reachability checks. [run](experiments/smoke/multimodal-agent-transfer/20261103-150806-miniwob-browser-environment-f79ac7/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-150806-miniwob-browser-environment-f79ac7/summary.json), [log](logs/data/smoke/20261103-150806-miniwob-browser-environment-f79ac7.20261103-150806-1959d2.launcher.log), [status](logs/data/smoke/20261103-150806-miniwob-browser-environment-f79ac7.20261103-150806-1959d2.status).

### smoke: multimodal-agent-transfer `20261103-151137-miniwob-browser-environment-303ea6`

Prepare pinned local MiniWoB webpages, isolated CPU environment and matching Chromium/driver before browser reachability checks. [run](experiments/smoke/multimodal-agent-transfer/20261103-151137-miniwob-browser-environment-303ea6/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-151137-miniwob-browser-environment-303ea6/summary.json), [log](logs/data/smoke/20261103-151137-miniwob-browser-environment-303ea6.20261103-151137-32996f.launcher.log), [status](logs/data/smoke/20261103-151137-miniwob-browser-environment-303ea6.20261103-151137-32996f.status).

### smoke: multimodal-agent-transfer `20261103-151239-miniwob-web-reachability-9314d2`

Verify all four MiniWoB task webpages with Chromium: HTTP200, complete local resources, nonblank screenshots, real interactions, disabled deadline and native successful completion. [run](experiments/smoke/multimodal-agent-transfer/20261103-151239-miniwob-web-reachability-9314d2/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-151239-miniwob-web-reachability-9314d2/summary.json), [log](logs/eval/smoke/20261103-151239-miniwob-web-reachability-9314d2.20261103-151239-1c05f5.launcher.log), [status](logs/eval/smoke/20261103-151239-miniwob-web-reachability-9314d2.20261103-151239-1c05f5.status).

### debug: multimodal-agent-transfer `20261103-151314-miniwob-chrome-startup-b8befc`

Diagnose headless Chrome startup failure in the current school container; no GPU. [run](experiments/debug/multimodal-agent-transfer/20261103-151314-miniwob-chrome-startup-b8befc/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261103-151314-miniwob-chrome-startup-b8befc/summary.json), [log](logs/profile/debug/20261103-151314-miniwob-chrome-startup-b8befc.20261103-151314-4ad1b2.launcher.log), [status](logs/profile/debug/20261103-151314-miniwob-chrome-startup-b8befc.20261103-151314-4ad1b2.status).

### smoke: multimodal-agent-transfer `20261103-151442-miniwob-web-reachability-706deb`

Verify all four MiniWoB task webpages with Chromium: HTTP200, complete local resources, nonblank screenshots, real interactions, disabled deadline and native successful completion. [run](experiments/smoke/multimodal-agent-transfer/20261103-151442-miniwob-web-reachability-706deb/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-151442-miniwob-web-reachability-706deb/summary.json), [log](logs/eval/smoke/20261103-151442-miniwob-web-reachability-706deb.20261103-151442-93670a.launcher.log), [status](logs/eval/smoke/20261103-151442-miniwob-web-reachability-706deb.20261103-151442-93670a.status).

### smoke: multimodal-agent-transfer `20261103-151653-miniwob-cached-agent-pilot8-6a0cc2`

Small screenshot-only MiniWoB pilot: verify cached AR/HiViS agreement and inspect task-normalized draft acceptance on8natural trajectories. [run](experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2/summary.json), [log](logs/eval/smoke/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2.20261103-151653-45a7de.launcher.log), [status](logs/eval/smoke/20261103-151653-miniwob-cached-agent-pilot8-6a0cc2.20261103-151653-45a7de.status).

### smoke: multimodal-agent-transfer `20261103-152118-miniwob-visible-action-protocol-v2-14f52a`

Validate strengthened per-turn post-image action instruction on4independent webpage screenshots before restarting live pilot. [run](experiments/smoke/multimodal-agent-transfer/20261103-152118-miniwob-visible-action-protocol-v2-14f52a/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-152118-miniwob-visible-action-protocol-v2-14f52a/summary.json), [log](logs/eval/smoke/20261103-152118-miniwob-visible-action-protocol-v2-14f52a.20261103-152118-009455.launcher.log), [status](logs/eval/smoke/20261103-152118-miniwob-visible-action-protocol-v2-14f52a.20261103-152118-009455.status).

### smoke: multimodal-agent-transfer `20261103-152405-miniwob-visible-action-protocol-v3-30a092`

Validate simpler strict plain-text action syntax after JSON trailing-quote errors on independent development screenshots; keep explicit explanation and final markers. [run](experiments/smoke/multimodal-agent-transfer/20261103-152405-miniwob-visible-action-protocol-v3-30a092/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-152405-miniwob-visible-action-protocol-v3-30a092/summary.json), [log](logs/eval/smoke/20261103-152405-miniwob-visible-action-protocol-v3-30a092.20261103-152405-f77bf4.launcher.log), [status](logs/eval/smoke/20261103-152405-miniwob-visible-action-protocol-v3-30a092.20261103-152405-f77bf4.status).

### smoke: multimodal-agent-transfer `20261103-152649-miniwob-cached-agent-pilot8-58b949`

Small screenshot-only MiniWoB pilot: verify cached AR/HiViS agreement and inspect task-normalized draft acceptance on8natural trajectories. [run](experiments/smoke/multimodal-agent-transfer/20261103-152649-miniwob-cached-agent-pilot8-58b949/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-152649-miniwob-cached-agent-pilot8-58b949/summary.json), [log](logs/eval/smoke/20261103-152649-miniwob-cached-agent-pilot8-58b949.20261103-152649-1939a1.launcher.log), [status](logs/eval/smoke/20261103-152649-miniwob-cached-agent-pilot8-58b949.20261103-152649-1939a1.status).

### smoke: multimodal-agent-transfer `20261103-153715-miniwob-visible-rationale-paired-check-6c96b3`

Validate visible observation, prior-action progress and decision rationale before a separate8task MiniWoB replay; retain strict explanation/final-action parsing and compare AR/HiViS tokens. [run](experiments/smoke/multimodal-agent-transfer/20261103-153715-miniwob-visible-rationale-paired-check-6c96b3/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-153715-miniwob-visible-rationale-paired-check-6c96b3/summary.json), [log](logs/eval/smoke/20261103-153715-miniwob-visible-rationale-paired-check-6c96b3.20261103-153715-d90819.launcher.log), [status](logs/eval/smoke/20261103-153715-miniwob-visible-rationale-paired-check-6c96b3.20261103-153715-d90819.status).

### smoke: multimodal-agent-transfer `20261103-154008-miniwob-visible-rationale-recheck-dd6244`

Validate visible observation, prior-action progress and decision rationale before a separate8task MiniWoB replay; retain strict explanation/final-action parsing and compare AR/HiViS tokens. [run](experiments/smoke/multimodal-agent-transfer/20261103-154008-miniwob-visible-rationale-recheck-dd6244/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-154008-miniwob-visible-rationale-recheck-dd6244/summary.json), [log](logs/eval/smoke/20261103-154008-miniwob-visible-rationale-recheck-dd6244.20261103-154008-c276e0.launcher.log), [status](logs/eval/smoke/20261103-154008-miniwob-visible-rationale-recheck-dd6244.20261103-154008-c276e0.status).

### smoke: multimodal-agent-transfer `20261103-154059-miniwob-cached-rationale-pilot8-128480`

Small screenshot-only MiniWoB pilot with visible observation/progress/decision explanations: verify cached AR/HiViS agreement and inspect task-normalized draft acceptance on8natural trajectories. [run](experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-154059-miniwob-cached-rationale-pilot8-128480/summary.json), [log](logs/eval/smoke/20261103-154059-miniwob-cached-rationale-pilot8-128480.20261103-154059-e31519.launcher.log), [status](logs/eval/smoke/20261103-154059-miniwob-cached-rationale-pilot8-128480.20261103-154059-e31519.status).

### debug: multimodal-agent-transfer `20261103-155258-miniwob-click-chain-audit-a6dc22`

Distinguish image/history corruption, coordinate parsing/execution faults and visual action-choice errors behind repeated MiniWoB clicks. [run](experiments/debug/multimodal-agent-transfer/20261103-155258-miniwob-click-chain-audit-a6dc22/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261103-155258-miniwob-click-chain-audit-a6dc22/summary.json), [log](logs/eval/debug/20261103-155258-miniwob-click-chain-audit-a6dc22.20261103-155258-167c5a.launcher.log), [status](logs/eval/debug/20261103-155258-miniwob-click-chain-audit-a6dc22.20261103-155258-167c5a.status).

### debug: multimodal-agent-transfer `20261103-155346-miniwob-native-resolution-check-a383e6`

Check whether repeated MiniWoB actions persist with native Transformers Qwen target and freshly rebuilt full-history KV; separately probe processor resolution on identical initial prompts/images. [run](experiments/debug/multimodal-agent-transfer/20261103-155346-miniwob-native-resolution-check-a383e6/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261103-155346-miniwob-native-resolution-check-a383e6/summary.json), [log](logs/eval/debug/20261103-155346-miniwob-native-resolution-check-a383e6.20261103-155346-10fc69.launcher.log), [status](logs/eval/debug/20261103-155346-miniwob-native-resolution-check-a383e6.20261103-155346-10fc69.status).

### debug: multimodal-agent-transfer `20261103-155438-miniwob-click-chain-audit-eb07ff`

Distinguish image/history corruption, coordinate parsing/execution faults and visual action-choice errors behind repeated MiniWoB clicks. [run](experiments/debug/multimodal-agent-transfer/20261103-155438-miniwob-click-chain-audit-eb07ff/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261103-155438-miniwob-click-chain-audit-eb07ff/summary.json), [log](logs/eval/debug/20261103-155438-miniwob-click-chain-audit-eb07ff.20261103-155438-822e2b.launcher.log), [status](logs/eval/debug/20261103-155438-miniwob-click-chain-audit-eb07ff.20261103-155438-822e2b.status).

### debug: multimodal-agent-transfer `20261103-155632-miniwob-click-chain-audit-16bf05`

Distinguish image/history corruption, coordinate parsing/execution faults and visual action-choice errors behind repeated MiniWoB clicks. [run](experiments/debug/multimodal-agent-transfer/20261103-155632-miniwob-click-chain-audit-16bf05/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261103-155632-miniwob-click-chain-audit-16bf05/summary.json), [log](logs/eval/debug/20261103-155632-miniwob-click-chain-audit-16bf05.20261103-155632-7913da.launcher.log), [status](logs/eval/debug/20261103-155632-miniwob-click-chain-audit-16bf05.20261103-155632-7913da.status).

### smoke: multimodal-agent-transfer `20261103-155814-miniwob-web-reachability-5fc13f`

Verify all four MiniWoB task webpages with Chromium: HTTP200, complete local resources, nonblank screenshots, real interactions, disabled deadline and native successful completion. [run](experiments/smoke/multimodal-agent-transfer/20261103-155814-miniwob-web-reachability-5fc13f/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-155814-miniwob-web-reachability-5fc13f/summary.json), [log](logs/eval/smoke/20261103-155814-miniwob-web-reachability-5fc13f.20261103-155814-7b8955.launcher.log), [status](logs/eval/smoke/20261103-155814-miniwob-web-reachability-5fc13f.20261103-155814-7b8955.status).

2026-11-03 MiniWoB重复点击诊断完成：debug `20261103-155632-miniwob-click-chain-audit-16bf05` 的100回复审计及12点击实测通过；debug `20261103-155346-miniwob-native-resolution-check-a383e6` 的8/8原生冷缓存输出完全一致；首帧资源等待修订后的smoke `20261103-155814-miniwob-web-reachability-5fc13f` 通过8/8页面及原生成功终止。各运行/日志/状态入口见上述同名记录，部分试跑保持停止。

### smoke: multimodal-agent-transfer `20261103-162100-visgym-maze-environment-08e176`

Install and verify official Maze2D easy renders, four direction transitions, collision feedback, failed stop and shortest-path success before model inference. [run](experiments/smoke/multimodal-agent-transfer/20261103-162100-visgym-maze-environment-08e176/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-162100-visgym-maze-environment-08e176/summary.json), [log](logs/eval/smoke/20261103-162100-visgym-maze-environment-08e176.20261103-162100-3a5aae.launcher.log), [status](logs/eval/smoke/20261103-162100-visgym-maze-environment-08e176.20261103-162100-3a5aae.status).

### smoke: multimodal-agent-transfer `20261103-162352-maze-visible-rationale-paired-check-1c0a72`

Verify visible maze rationale, strict discrete direction/stop parsing, EOS, and exact AR/HiViS outputs on2development episodes before8live pilot tasks. [run](experiments/smoke/multimodal-agent-transfer/20261103-162352-maze-visible-rationale-paired-check-1c0a72/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-162352-maze-visible-rationale-paired-check-1c0a72/summary.json), [log](logs/eval/smoke/20261103-162352-maze-visible-rationale-paired-check-1c0a72.20261103-162352-9bda3e.launcher.log), [status](logs/eval/smoke/20261103-162352-maze-visible-rationale-paired-check-1c0a72.20261103-162352-9bda3e.status).

### smoke: multimodal-agent-transfer `20261103-162512-maze-visible-rationale-paired-check-be46e6`

Verify visible maze rationale, strict discrete direction/stop parsing, EOS, and exact AR/HiViS outputs on2development episodes before8live pilot tasks. [run](experiments/smoke/multimodal-agent-transfer/20261103-162512-maze-visible-rationale-paired-check-be46e6/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-162512-maze-visible-rationale-paired-check-be46e6/summary.json), [log](logs/eval/smoke/20261103-162512-maze-visible-rationale-paired-check-be46e6.20261103-162512-0d7688.launcher.log), [status](logs/eval/smoke/20261103-162512-maze-visible-rationale-paired-check-be46e6.20261103-162512-0d7688.status).

### smoke: multimodal-agent-transfer `20261103-163200-sokoban-environment-map100-6d0a35`

Pin VAGEN Sokoban and gym-sokoban; freeze100distinct formal maps and4disjoint development maps, verify rendering, pushes and solved termination without model inference. [run](experiments/smoke/multimodal-agent-transfer/20261103-163200-sokoban-environment-map100-6d0a35/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-163200-sokoban-environment-map100-6d0a35/summary.json), [log](logs/eval/smoke/20261103-163200-sokoban-environment-map100-6d0a35.20261103-163200-8deae3.launcher.log), [status](logs/eval/smoke/20261103-163200-sokoban-environment-map100-6d0a35.20261103-163200-8deae3.status).

### smoke: multimodal-agent-transfer `20261103-163443-sokoban-environment-map100-83a1b5`

Pin VAGEN Sokoban and gym-sokoban; freeze100distinct formal maps and4disjoint development maps, verify rendering, pushes and solved termination without model inference. [run](experiments/smoke/multimodal-agent-transfer/20261103-163443-sokoban-environment-map100-83a1b5/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-163443-sokoban-environment-map100-83a1b5/summary.json), [log](logs/eval/smoke/20261103-163443-sokoban-environment-map100-83a1b5.20261103-163443-1e314c.launcher.log), [status](logs/eval/smoke/20261103-163443-sokoban-environment-map100-83a1b5.20261103-163443-1e314c.status).

### smoke: multimodal-agent-transfer `20261103-163603-sokoban-validate-then-formal100-c53361`

User-authorized pipeline:4disjoint development trajectories, then immediately start independent formal100if validation passes; no additional permission or wall-clock limit. [run](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-validate-then-formal100-c53361/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-validate-then-formal100-c53361/summary.json), [log](logs/eval/smoke/20261103-163603-sokoban-validate-then-formal100-c53361.20261103-163603-4d7386.launcher.log), [status](logs/eval/smoke/20261103-163603-sokoban-validate-then-formal100-c53361.20261103-163603-4d7386.status).

### smoke: multimodal-agent-transfer `20261103-163603-sokoban-cached-agent-4-20dafa`

smoke: 4 fixed Sokoban screenshot-agent tasks with visible explanation plus parseable action; full history and cross-turn KV reuse; paired AR/HiViS on the same GPU pairs. [run](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-cached-agent-4-20dafa/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-cached-agent-4-20dafa/summary.json), [log](logs/eval/smoke/20261103-163603-sokoban-cached-agent-4-20dafa.20261103-163603-1e06ff.launcher.log), [status](logs/eval/smoke/20261103-163603-sokoban-cached-agent-4-20dafa.20261103-163603-1e06ff.status).

### smoke: multimodal-agent-transfer `20261103-164026-sokoban-pipeline-qualification-audit-c9713e`

Read-only qualification of completed4task smoke: separate per-task solving/movement failure from interface correctness; verify all pairs, caches, strict visible outputs and real moves/pushes before formal100. [run](experiments/smoke/multimodal-agent-transfer/20261103-164026-sokoban-pipeline-qualification-audit-c9713e/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-164026-sokoban-pipeline-qualification-audit-c9713e/summary.json), [log](logs/eval/smoke/20261103-164026-sokoban-pipeline-qualification-audit-c9713e.20261103-164026-e355f0.launcher.log), [status](logs/eval/smoke/20261103-164026-sokoban-pipeline-qualification-audit-c9713e.20261103-164026-e355f0.status).

### smoke: multimodal-agent-transfer `20261103-164250-sokoban-pipeline-qualification-audit-47eed9`

Read-only qualification of completed4task smoke: separate per-task solving/movement failure from interface correctness; verify all pairs, caches, strict parsing/rejection and real moves/pushes before formal100. [run](experiments/smoke/multimodal-agent-transfer/20261103-164250-sokoban-pipeline-qualification-audit-47eed9/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261103-164250-sokoban-pipeline-qualification-audit-47eed9/summary.json), [log](logs/eval/smoke/20261103-164250-sokoban-pipeline-qualification-audit-47eed9.20261103-164250-e8b08f.launcher.log), [status](logs/eval/smoke/20261103-164250-sokoban-pipeline-qualification-audit-47eed9.20261103-164250-e8b08f.status).

### formal: multimodal-agent-transfer `20261103-164309-sokoban-cached-agent-100-745826`

formal: 100 fixed Sokoban screenshot-agent tasks with visible explanation plus parseable action; full history and cross-turn KV reuse; paired AR/HiViS on the same GPU pairs. [run](experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/summary.json), [log](logs/eval/formal/20261103-164309-sokoban-cached-agent-100-745826.20261103-164309-624c25.launcher.log), [status](logs/eval/formal/20261103-164309-sokoban-cached-agent-100-745826.20261103-164309-624c25.status).

### debug: multimodal-agent-transfer `20261104-091507-sokoban-output-mismatch-cold-warm-c3be60`

Diagnose the first Sokoban AR/HiViS token mismatch at task20030turn53using unchanged frozen full-history inputs; separate cold repeatability from previous-turn KV restoration. [run](experiments/debug/multimodal-agent-transfer/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60/summary.json), [log](logs/eval/debug/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60.20261104-091507-f71cae.launcher.log), [status](logs/eval/debug/20261104-091507-sokoban-output-mismatch-cold-warm-c3be60.20261104-091507-f71cae.status).

### smoke: multimodal-agent-transfer `20261104-092220-sokoban-resume-prefix-check-19aa42`

Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04. [run](experiments/smoke/multimodal-agent-transfer/20261104-092220-sokoban-resume-prefix-check-19aa42/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261104-092220-sokoban-resume-prefix-check-19aa42/summary.json), [log](logs/eval/smoke/20261104-092220-sokoban-resume-prefix-check-19aa42.20261104-092220-b6fa79.launcher.log), [status](logs/eval/smoke/20261104-092220-sokoban-resume-prefix-check-19aa42.20261104-092220-b6fa79.status).

### smoke: multimodal-agent-transfer `20261104-092654-sokoban-resume-prefix-check-62d58b`

Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04. [run](experiments/smoke/multimodal-agent-transfer/20261104-092654-sokoban-resume-prefix-check-62d58b/run.json), [summary](experiments/smoke/multimodal-agent-transfer/20261104-092654-sokoban-resume-prefix-check-62d58b/summary.json), [log](logs/eval/smoke/20261104-092654-sokoban-resume-prefix-check-62d58b.20261104-092654-d5acde.launcher.log), [status](logs/eval/smoke/20261104-092654-sokoban-resume-prefix-check-62d58b.20261104-092654-d5acde.status).

### formal: multimodal-agent-transfer `20261104-093039-sokoban-continue-allow-differences-87eb85`

已于2026-11-04 15:05:05退出0：100题、12540条方法回复、6270项配对；4处输出差异保留，无重试，完整汇总和周期图已生成。

Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04. [run](experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/summary.json), [log](logs/eval/formal/20261104-093039-sokoban-continue-allow-differences-87eb85.20261104-093039-c64a49.launcher.log), [status](logs/eval/formal/20261104-093039-sokoban-continue-allow-differences-87eb85.20261104-093039-c64a49.status).

### debug: multimodal-agent-transfer `20261104-093445-sokoban-interim-cycle-trend-9df3b4`

Interim Sokoban HiViS acceptance trend from completed task traces only; exclude incomplete tasks from normalized progress, preserve all outcomes and output differences. [run](experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261104-093445-sokoban-interim-cycle-trend-9df3b4/summary.json), [log](logs/profile/debug/20261104-093445-sokoban-interim-cycle-trend-9df3b4.20261104-093445-bad211.launcher.log), [status](logs/profile/debug/20261104-093445-sokoban-interim-cycle-trend-9df3b4.20261104-093445-bad211.status).

### formal: multimodal-agent-transfer `20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16`

2026-11-04 15:13:58退出0：四基准各100题，原三组曲线不变，新增Sokoban；PNG/PDF/SVG、CSV/JSON与逐箱计数核对通过。

Add the completed Sokoban100 HiViS curve to the original BALROG100/ScienceQA100/AI2D100 single-panel figure, preserving all previous values and intervals. [run](experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/summary.json), [log](logs/profile/formal/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16.20261104-151344-77be18.launcher.log), [status](logs/profile/formal/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16.20261104-151344-77be18.status).

### formal: multimodal-agent-transfer `20261104-152056-pilot2-cycle-progress-baseline-change-a9473b`

2026-11-04 15:21:05退出0：400题的首区间基线变化图；原绝对值与区间复现、差值配对bootstrap及基线恒零检查通过，PNG/PDF/SVG和CSV/JSON已生成。

Replace absolute acceptance with percentage-point change from each benchmark first0–10%progress bin; recompute paired cluster-bootstrap uncertainty for all four curves. [run](experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b/summary.json), [log](logs/profile/formal/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b.20261104-152056-5f0e87.launcher.log), [status](logs/profile/formal/20261104-152056-pilot2-cycle-progress-baseline-change-a9473b.20261104-152056-5f0e87.status).

### formal: multimodal-agent-transfer `20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50`

2026-11-04 15:26:58退出0：20桶、每桶5%，原始周期重分桶及合并恢复10桶计数通过；400题覆盖、配对bootstrap、PNG/PDF/SVG与CSV/JSON已归档。

Show acceptance change from the first0–5%progress bin using20bins; retain400tasks and recompute paired cluster-bootstrap uncertainty from original cycles when refining. [run](experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/summary.json), [log](logs/profile/formal/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50.20261104-152630-fd3d38.launcher.log), [status](logs/profile/formal/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50.20261104-152630-fd3d38.status).

### formal: multimodal-agent-transfer `20261104-171215-pilot2-cycle-progress-dual-axis-75a417`

2026-11-04 17:12:21退出0：20桶双轴图，原接受率与区间复现、长度分母及零点对齐检查通过；完整CSV/JSON和PNG/PDF/SVG已归档，无新增推理。

Add mean accepted draft length changes to a secondary axis on the existing20-bin four-benchmark acceptance-change figure, with aligned zeros and paired confidence intervals. [run](experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/summary.json), [log](logs/profile/formal/20261104-171215-pilot2-cycle-progress-dual-axis-75a417.20261104-171215-78d638.launcher.log), [status](logs/profile/formal/20261104-171215-pilot2-cycle-progress-dual-axis-75a417.20261104-171215-78d638.status).

### formal: multimodal-agent-transfer `20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c`

2026-11-04 17:24:50退出0：接受率折线＋接受长度并列柱，20桶共80柱；所有统计和区间与原双折线版相同，零点对齐及桶内布局检查通过，PNG/PDF/SVG已生成。

Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros. [run](experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c/summary.json), [log](logs/profile/formal/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c.20261104-172440-0f7810.launcher.log), [status](logs/profile/formal/20261104-172440-pilot2-cycle-progress-dual-axis-bars-1ac93c.20261104-172440-0f7810.status).

### formal: multimodal-agent-transfer `20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55`

2026-11-04 17:39:45退出0：仅隐藏折线置信带，柱体误差棒保留；CSV/JSON与原图一致，折线置信带数为0，PNG/PDF/SVG已生成。

Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros. Hide acceptance-rate confidence shading only; retain length errorbars and every statistic. [run](experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/summary.json), [log](logs/profile/formal/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55.20261104-173941-cc76f3.launcher.log), [status](logs/profile/formal/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55.20261104-173941-cc76f3.status).

### debug: balrog-image-ablation `20261106-115747-image-ablation-independent-acceptance`

Independent acceptance of the fixed-100 image ablation (original run + EAGLE-3 continuation) from raw worker records; accepted, all preregistered intervals reproduced [run](experiments/debug/balrog-image-ablation/20261106-115747-image-ablation-independent-acceptance/run.json), [summary](experiments/debug/balrog-image-ablation/20261106-115747-image-ablation-independent-acceptance/summary.json), [log](logs/profile/debug/20261106-115747-image-ablation-independent-acceptance.log).

### debug: multimodal-agent-transfer `20261106-120651-sokoban-independent-acceptance`

Independent acceptance of the Sokoban 100-task AR/HiViS formal run (original + continuation) from raw worker records; complete and reproduced, with limits (0/100 solved, 4 authorized output differences) [run](experiments/debug/multimodal-agent-transfer/20261106-120651-sokoban-independent-acceptance/run.json), [summary](experiments/debug/multimodal-agent-transfer/20261106-120651-sokoban-independent-acceptance/summary.json), [log](logs/profile/debug/20261106-120651-sokoban-independent-acceptance.log).

### formal: multimodal-agent-transfer `20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de`

已完成（2026-11-06 12:30:07，exit 0）：单行整合图例、无图内说明、紧裁剪留白；CSV/JSON与上一版逐字节一致。

Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros. Hide acceptance-rate confidence shading only; retain length errorbars and every statistic. Remove the explanatory footer and cohort counts from the figure, consolidate all legend entries into one row, and crop outer whitespace to match the concise pilot1 presentation. [run](experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/run.json), [summary](experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/summary.json), [log](logs/profile/formal/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de.20261106-123001-ef9e8a.launcher.log), [status](logs/profile/formal/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de.20261106-123001-ef9e8a.status).
