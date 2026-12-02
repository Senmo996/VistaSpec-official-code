# 实验产物索引

2026-11-06 按论文需要整理后重新生成：只保留论文用图（见 [../paper/README.md](../paper/README.md)）及其完整来源链路上的运行，另加两次独立验收和原因分析。其余过时结果已删除，逐项清单（路径、大小、用途、删除原因）见 [logs/index/20261106-130223-paper-focused-cleanup/manifest.json](logs/index/20261106-130223-paper-focused-cleanup/manifest.json)；整理前的旧索引可在 git 提交 `4c5274c` 中查看。2026-11-11 又按引用关系删除了无引用的过时运行、被取代的 smoke 数据导出、对应日志和全部已结束运行的临时文件，见 [logs/index/20261111-224500-outdated-cleanup/](logs/index/20261111-224500-outdated-cleanup/README.md)。

## 目录

- `experiments/<run_type>/<topic>/<RUN_TAG>/`：每次运行的 run.json、summary.json、results/、figures/。
- `data/<dataset>/<version>/`：冻结的输入数据，见 [data/README.md](data/README.md)。
- `cache/`：可重新生成的环境构建缓存，见 [cache/README.md](cache/README.md)。
- `logs/<purpose>/<run_type>/`：启动日志与状态文件；`logs/index/`：整理记录。
- `tmp/<run_type>/<RUN_TAG>/`：单次运行的临时文件，运行结束后可清理，见 [tmp/README.md](tmp/README.md)。

## formal

### formal / alfworld-text

主题说明：[experiments/formal/alfworld-text/README.md](experiments/formal/alfworld-text/README.md)

- `20261024-205201-alfworld-100-paired-formal-77a5df`（completed）：Measure AR/EAGLE-3/DFlash on the same 100 fixed ALFWorld unseen text tasks after BALROG and ALFWorld development checks finish [run](experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/run.json) · [summary](experiments/formal/alfworld-text/20261024-205201-alfworld-100-paired-formal-77a5df/summary.json) · [launcher](logs/eval/formal/20261024-205201-alfworld-100-paired-formal-77a5df.20261024-205201-0964f2.launcher.log) · [status](logs/eval/formal/20261024-205201-alfworld-100-paired-formal-77a5df.20261024-205201-0964f2.status)

### formal / balrog-image-ablation

主题说明：[experiments/formal/balrog-image-ablation/README.md](experiments/formal/balrog-image-ablation/README.md)

- `20261030-164930-image-ablation-fixed100-c656fc`（failed）：Paired AR/EAGLE-3/DFlash replay of 1051 BALROG turns with and without images (100 fixed tasks) [run](experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/run.json) · [summary](experiments/formal/balrog-image-ablation/20261030-164930-image-ablation-fixed100-c656fc/summary.json) · [launcher](logs/eval/formal/20261030-164930-image-ablation-fixed100-c656fc.20261030-164930-2296d3.launcher.log) · [status](logs/eval/formal/20261030-164930-image-ablation-fixed100-c656fc.20261030-164930-2296d3.status)
- `20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3`（completed）：Complete the authorized fixed-100 image ablation by distributing only missing EAGLE-3 cells across four GPU pairs [run](experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/run.json) · [summary](experiments/formal/balrog-image-ablation/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3/summary.json) · [launcher](logs/eval/formal/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3.20261101-110117-88f79e.launcher.log) · [status](logs/eval/formal/20261101-110117-image-ablation-rebalance-remaining-eagle3-c3b5e3.20261101-110117-88f79e.status)
- `20261102-161839-image-ablation-marginal-counts-f7c545`（completed）：Clean 1x2 paper figure with panel titles below, retaining Task counts labels and scales on both accepted-length marginal histograms. [run](experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/run.json) · [summary](experiments/formal/balrog-image-ablation/20261102-161839-image-ablation-marginal-counts-f7c545/summary.json) · [launcher](logs/profile/formal/20261102-161839-image-ablation-marginal-counts-f7c545.20261102-161839-961857.launcher.log) · [status](logs/profile/formal/20261102-161839-image-ablation-marginal-counts-f7c545.20261102-161839-961857.status)

### formal / balrog-reproduction

主题说明：[experiments/formal/balrog-reproduction/README.md](experiments/formal/balrog-reproduction/README.md)

- `20261023-004054-balrog-paired-formal-abb23c`（diagnosis_required）：Repeat the frozen 300 BALROG trajectories using four independent GPU pairs [run](experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/run.json) · [summary](experiments/formal/balrog-reproduction/20261023-004054-balrog-paired-formal-abb23c/summary.json) · [launcher](logs/eval/formal/20261023-004054-balrog-paired-formal-abb23c.20261023-004054-01bb1948.launcher.log) · [status](logs/eval/formal/20261023-004054-balrog-paired-formal-abb23c.20261023-004054-01bb1948.status)
- `20261023-101144-balrog-paired-formal-485828`（diagnosis_required）：Complete the remaining frozen BALROG trajectories after diagnosed memory placement repair [run](experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/run.json) · [summary](experiments/formal/balrog-reproduction/20261023-101144-balrog-paired-formal-485828/summary.json) · [launcher](logs/eval/formal/20261023-101144-balrog-paired-formal-485828.20261023-101144-9439c899.launcher.log) · [status](logs/eval/formal/20261023-101144-balrog-paired-formal-485828.20261023-101144-9439c899.status)
- `20261023-104358-balrog-paired-formal-cf0e6b`（diagnosis_required）：Continue frozen BALROG trajectories after a user-requested diagnostic resource handoff [run](experiments/formal/balrog-reproduction/20261023-104358-balrog-paired-formal-cf0e6b/run.json) · [summary](experiments/formal/balrog-reproduction/20261023-104358-balrog-paired-formal-cf0e6b/summary.json) · [launcher](logs/eval/formal/20261023-104358-balrog-paired-formal-cf0e6b.20261023-104358-b6ac6ebb.launcher.log) · [status](logs/eval/formal/20261023-104358-balrog-paired-formal-cf0e6b.20261023-104358-b6ac6ebb.status)
- `20261023-112244-balrog-paired-formal-95e91c`（diagnosis_required）：Continue frozen BALROG trajectories after a user-requested diagnostic resource handoff [run](experiments/formal/balrog-reproduction/20261023-112244-balrog-paired-formal-95e91c/run.json) · [summary](experiments/formal/balrog-reproduction/20261023-112244-balrog-paired-formal-95e91c/summary.json) · [launcher](logs/eval/formal/20261023-112244-balrog-paired-formal-95e91c.20261023-112244-16e65160.launcher.log) · [status](logs/eval/formal/20261023-112244-balrog-paired-formal-95e91c.20261023-112244-16e65160.status)
- `20261023-112628-balrog-paired-formal-84bad9`（diagnosis_required）：Continue frozen BALROG trajectories after a user-requested diagnostic resource handoff [run](experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/run.json) · [summary](experiments/formal/balrog-reproduction/20261023-112628-balrog-paired-formal-84bad9/summary.json) · [launcher](logs/eval/formal/20261023-112628-balrog-paired-formal-84bad9.20261023-112628-25ab517c.launcher.log) · [status](logs/eval/formal/20261023-112628-balrog-paired-formal-84bad9.20261023-112628-25ab517c.status)
- `20261024-193040-balrog-paired-formal-f66a21`（completed）：Complete remaining frozen BALROG trajectories from archived terminal results and restored unfinished states [run](experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/run.json) · [summary](experiments/formal/balrog-reproduction/20261024-193040-balrog-paired-formal-f66a21/summary.json) · [launcher](logs/eval/formal/20261024-193040-balrog-paired-formal-f66a21.20261024-193040-4a6aaaa0.launcher.log) · [status](logs/eval/formal/20261024-193040-balrog-paired-formal-f66a21.20261024-193040-4a6aaaa0.status)

### formal / multimodal-agent-transfer

主题说明：[experiments/formal/multimodal-agent-transfer/README.md](experiments/formal/multimodal-agent-transfer/README.md)

- `20261028-172637-scienceqa-hivis-balanced-static-100-f9d047`（completed）：Measure fixed ScienceQA test100 ar/hivis/hivis_vskip with balanced paired-GPU orders [run](experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047/summary.json) · [launcher](logs/eval/formal/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047.20261028-172637-e8d572.launcher.log) · [status](logs/eval/formal/20261028-172637-scienceqa-hivis-balanced-static-100-f9d047.20261028-172637-e8d572.status)
- `20261028-172643-balrog-hivis-screen-success100-469655`（failed）：New Qwen BALROG candidate screening with hivis; stop at 100 rank-ordered successful tasks or 300 frozen candidates [run](experiments/formal/multimodal-agent-transfer/20261028-172643-balrog-hivis-screen-success100-469655/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261028-172643-balrog-hivis-screen-success100-469655/summary.json) · [launcher](logs/eval/formal/20261028-172643-balrog-hivis-screen-success100-469655.20261028-172643-38e775.launcher.log) · [status](logs/eval/formal/20261028-172643-balrog-hivis-screen-success100-469655.20261028-172643-38e775.status)
- `20261028-193517-balrog-hivis-vision-recovery-success100-75511a`（cancelled）：Continue HiViS BALROG screening after diagnosed multi-image eager-vision OOM; preserve completed results and restore interrupted prefix [run](experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261028-193517-balrog-hivis-vision-recovery-success100-75511a/summary.json) · [launcher](logs/eval/formal/20261028-193517-balrog-hivis-vision-recovery-success100-75511a.20261028-193517-01a32d.launcher.log) · [status](logs/eval/formal/20261028-193517-balrog-hivis-vision-recovery-success100-75511a.20261028-193517-01a32d.status)
- `20261029-092511-balrog-hivis-history-100-8be71a`（completed）：Paired AR/HiViS/HiViS+ViSkip full-history replay and no-history ablation on 100 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261029-092511-balrog-hivis-history-100-8be71a/summary.json) · [launcher](logs/eval/formal/20261029-092511-balrog-hivis-history-100-8be71a.20261029-092511-d4728b.launcher.log) · [status](logs/eval/formal/20261029-092511-balrog-hivis-history-100-8be71a.20261029-092511-d4728b.status)
- `20261102-163535-pilot2-all-outcome-statistics-369973`（completed）：Recompute all-outcome pilot-2 timing, throughput, acceptance, quality and ViSkip activation statistics. [run](experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261102-163535-pilot2-all-outcome-statistics-369973/summary.json) · [launcher](logs/profile/formal/20261102-163535-pilot2-all-outcome-statistics-369973.20261102-163535-4f35d6.launcher.log) · [status](logs/profile/formal/20261102-163535-pilot2-all-outcome-statistics-369973.20261102-163535-4f35d6.status)
- `20261102-211634-balrog-hivis-cached-history-100-03b8b9`（completed）：AR/HiViS/HiViS+ViSkip full-history replay with verified cross-turn KV reuse on 100 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261102-211634-balrog-hivis-cached-history-100-03b8b9/summary.json) · [launcher](logs/eval/formal/20261102-211634-balrog-hivis-cached-history-100-03b8b9.20261102-211634-3a6c7c.launcher.log) · [status](logs/eval/formal/20261102-211634-balrog-hivis-cached-history-100-03b8b9.20261102-211634-3a6c7c.status)
- `20261103-102659-pilot2-cached-versus-uncached-851f41`（completed）：Compare identical full-history cold requests and cross-turn cached replies; list no-history and static single-turn references separately. [run](experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-102659-pilot2-cached-versus-uncached-851f41/summary.json) · [launcher](logs/profile/formal/20261103-102659-pilot2-cached-versus-uncached-851f41.20261103-102659-7cbef2.launcher.log) · [status](logs/profile/formal/20261103-102659-pilot2-cached-versus-uncached-851f41.20261103-102659-7cbef2.status)
- `20261103-104812-pilot2-cached-trajectory-trends-cb297b`（completed）：Analyze cached full-history decode performance versus agent turn and input length, with fixed-cohort and identical-output sensitivity checks. [run](experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-104812-pilot2-cached-trajectory-trends-cb297b/summary.json) · [launcher](logs/profile/formal/20261103-104812-pilot2-cached-trajectory-trends-cb297b.20261103-104812-873033.launcher.log) · [status](logs/profile/formal/20261103-104812-pilot2-cached-trajectory-trends-cb297b.20261103-104812-873033.status)
- `20261103-110646-balrog-cached-failure100-extension-f4335c`（completed）：Complete 100 long failed BALROG trajectories by reusing measured72 and adding28 paired full-history cached AR/HiViS tasks [run](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-110646-balrog-cached-failure100-extension-f4335c/summary.json) · [launcher](logs/eval/formal/20261103-110646-balrog-cached-failure100-extension-f4335c.20261103-110646-a7fed4.launcher.log) · [status](logs/eval/formal/20261103-110646-balrog-cached-failure100-extension-f4335c.20261103-110646-a7fed4.status)
- `20261103-111603-balrog-hivis-cached-history-28-e3b19f`（completed）：ar/hivis full-history replay with verified cross-turn KV reuse on 28 fixed BALROG tasks [run](experiments/formal/multimodal-agent-transfer/20261103-111603-balrog-hivis-cached-history-28-e3b19f/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-111603-balrog-hivis-cached-history-28-e3b19f/summary.json) · [launcher](logs/eval/formal/20261103-111603-balrog-hivis-cached-history-28-e3b19f.20261103-111603-7ea9c1.launcher.log) · [status](logs/eval/formal/20261103-111603-balrog-hivis-cached-history-28-e3b19f.20261103-111603-7ea9c1.status)
- `20261103-140018-ai2d-hivis-balanced-static-100-e75df6`（completed）：Measure fixed ai2d test100 ar/hivis with balanced paired-GPU orders [run](experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-140018-ai2d-hivis-balanced-static-100-e75df6/summary.json) · [launcher](logs/eval/formal/20261103-140018-ai2d-hivis-balanced-static-100-e75df6.20261103-140018-9e1b07.launcher.log) · [status](logs/eval/formal/20261103-140018-ai2d-hivis-balanced-static-100-e75df6.20261103-140018-9e1b07.status)
- `20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd`（completed）：Update the single-panel cycle-progress figure with completed BALROG failure100, ScienceQA100 andAI2D100 using HiViS raw speculative cycles. [run](experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd/summary.json) · [launcher](logs/profile/formal/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd.20261103-142721-221c7c.launcher.log) · [status](logs/profile/formal/20261103-142721-pilot2-cycle-progress-three-benchmarks-aa55fd.20261103-142721-221c7c.status)
- `20261103-164309-sokoban-cached-agent-100-745826`（failed）：formal: 100 fixed Sokoban screenshot-agent tasks with visible explanation plus parseable action; full history and cross-turn KV reuse; paired AR/HiViS on the same GPU pairs. [run](experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261103-164309-sokoban-cached-agent-100-745826/summary.json) · [launcher](logs/eval/formal/20261103-164309-sokoban-cached-agent-100-745826.20261103-164309-624c25.launcher.log) · [status](logs/eval/formal/20261103-164309-sokoban-cached-agent-100-745826.20261103-164309-624c25.status)
- `20261104-093039-sokoban-continue-allow-differences-87eb85`（completed）：Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04. [run](experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261104-093039-sokoban-continue-allow-differences-87eb85/summary.json) · [launcher](logs/eval/formal/20261104-093039-sokoban-continue-allow-differences-87eb85.20261104-093039-c64a49.launcher.log) · [status](logs/eval/formal/20261104-093039-sokoban-continue-allow-differences-87eb85.20261104-093039-c64a49.status)
- `20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16`（completed）：Add the completed Sokoban100 HiViS curve to the original BALROG100/ScienceQA100/AI2D100 single-panel figure, preserving all previous values and intervals. [run](experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16/summary.json) · [launcher](logs/profile/formal/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16.20261104-151344-77be18.launcher.log) · [status](logs/profile/formal/20261104-151344-pilot2-cycle-progress-four-benchmarks-835f16.20261104-151344-77be18.status)
- `20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50`（completed）：Show acceptance change from the first0–5%progress bin using20bins; retain400tasks and recompute paired cluster-bootstrap uncertainty from original cycles when refining. [run](experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50/summary.json) · [launcher](logs/profile/formal/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50.20261104-152630-fd3d38.launcher.log) · [status](logs/profile/formal/20261104-152630-pilot2-cycle-progress-baseline-change-20bins-d3cb50.20261104-152630-fd3d38.status)
- `20261104-171215-pilot2-cycle-progress-dual-axis-75a417`（completed）：Add mean accepted draft length changes to a secondary axis on the existing20-bin four-benchmark acceptance-change figure, with aligned zeros and paired confidence intervals. [run](experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261104-171215-pilot2-cycle-progress-dual-axis-75a417/summary.json) · [launcher](logs/profile/formal/20261104-171215-pilot2-cycle-progress-dual-axis-75a417.20261104-171215-78d638.launcher.log) · [status](logs/profile/formal/20261104-171215-pilot2-cycle-progress-dual-axis-75a417.20261104-171215-78d638.status)
- `20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55`（completed）：Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros. Hide acceptance-rate confidence shading only; retain le… [run](experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55/summary.json) · [launcher](logs/profile/formal/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55.20261104-173941-cc76f3.launcher.log) · [status](logs/profile/formal/20261104-173941-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-d87b55.20261104-173941-cc76f3.status)
- `20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de`（completed）：Render mean accepted draft length changes as grouped secondary-axis bars behind acceptance-rate lines, retaining the accepted20-bin statistics and aligned zeros. Hide acceptance-rate confidence shading only; retain le… [run](experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/run.json) · [summary](experiments/formal/multimodal-agent-transfer/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de/summary.json) · [launcher](logs/profile/formal/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de.20261106-123001-ef9e8a.launcher.log) · [status](logs/profile/formal/20261106-123001-pilot2-cycle-progress-dual-axis-bars-no-rate-ci-compact-6b03de.20261106-123001-ef9e8a.status)

### formal / success-conditioned-agent

主题说明：[experiments/formal/success-conditioned-agent/README.md](experiments/formal/success-conditioned-agent/README.md)

- `20261025-190202-dflash-success-screen-and-verify-e9dd47`（failed）：Expand BALROG and ALFWorld to at most 100 DFlash-successful tasks each, screening with DFlash only and verifying only selected new tasks with AR/EAGLE-3 [run](experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/run.json) · [summary](experiments/formal/success-conditioned-agent/20261025-190202-dflash-success-screen-and-verify-e9dd47/summary.json) · [launcher](logs/eval/formal/20261025-190202-dflash-success-screen-and-verify-e9dd47.20261025-190202-7de970.launcher.log) · [status](logs/eval/formal/20261025-190202-dflash-success-screen-and-verify-e9dd47.20261025-190202-7de970.status)
- `20261026-091026-screening-capacity-recovery-cd0dc3`（completed）：Continue the authorized success-conditioned experiment: preserve completed trajectories, replay three interrupted prefixes, isolate confirmed repeated CUDA OOM [run](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/run.json) · [summary](experiments/formal/success-conditioned-agent/20261026-091026-screening-capacity-recovery-cd0dc3/summary.json) · [launcher](logs/eval/formal/20261026-091026-screening-capacity-recovery-cd0dc3.20261026-091026-e7c7b5.launcher.log) · [status](logs/eval/formal/20261026-091026-screening-capacity-recovery-cd0dc3.20261026-091026-e7c7b5.status)

## smoke

### smoke / alfworld-text

主题说明：[experiments/smoke/alfworld-text/README.md](experiments/smoke/alfworld-text/README.md)

- `20261024-202543-alfworld-text-data-0059a9`（completed）：Prepare official ALFWorld 2.1.3 pre-generated text games; no visual detector or expert policy download [run](experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/run.json) · [summary](experiments/smoke/alfworld-text/20261024-202543-alfworld-text-data-0059a9/summary.json) · [launcher](logs/data/smoke/20261024-202543-alfworld-text-data-0059a9.20261024-202545-83bcac.launcher.log) · [status](logs/data/smoke/20261024-202543-alfworld-text-data-0059a9.20261024-202545-83bcac.status)
- `20261024-203036-alfworld-cpu-check-4dce3d`（completed）：Verify six ALFWorld train-split development tasks: deterministic reset, real action feedback and observation isolation [run](experiments/smoke/alfworld-text/20261024-203036-alfworld-cpu-check-4dce3d/run.json) · [summary](experiments/smoke/alfworld-text/20261024-203036-alfworld-cpu-check-4dce3d/summary.json) · [launcher](logs/eval/smoke/20261024-203036-alfworld-cpu-check-4dce3d.20261024-203036-b20115.launcher.log) · [status](logs/eval/smoke/20261024-203036-alfworld-cpu-check-4dce3d.20261024-203036-b20115.status)
- `20261024-203208-alfworld-agent-smoke-5548d9`（completed）：Validate ALFWorld text-only decoding equivalence, then run one fixed development task with AR/EAGLE-3/DFlash [run](experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/run.json) · [summary](experiments/smoke/alfworld-text/20261024-203208-alfworld-agent-smoke-5548d9/summary.json) · [launcher](logs/eval/smoke/20261024-203208-alfworld-agent-smoke-5548d9.20261024-203208-9f79f7.launcher.log) · [status](logs/eval/smoke/20261024-203208-alfworld-agent-smoke-5548d9.20261024-203208-9f79f7.status)
- `20261024-205131-alfworld-formal-controller-check-e982fc`（completed）：Validate 100-task sampling, 300-item scheduling, prerequisite gates and exact replay of the real AR development trajectory [run](experiments/smoke/alfworld-text/20261024-205131-alfworld-formal-controller-check-e982fc/run.json) · [summary](experiments/smoke/alfworld-text/20261024-205131-alfworld-formal-controller-check-e982fc/summary.json) · [launcher](logs/eval/smoke/20261024-205131-alfworld-formal-controller-check-e982fc.20261024-205131-d32d48.launcher.log) · [status](logs/eval/smoke/20261024-205131-alfworld-formal-controller-check-e982fc.20261024-205131-d32d48.status)

### smoke / balrog-image-ablation

主题说明：[experiments/smoke/balrog-image-ablation/README.md](experiments/smoke/balrog-image-ablation/README.md)

- `20261030-113658-image-ablation-data-development-c0e7b5`（completed）：Development BALROG replay inputs with and without images; zero model calls [run](experiments/smoke/balrog-image-ablation/20261030-113658-image-ablation-data-development-c0e7b5/run.json) · [summary](experiments/smoke/balrog-image-ablation/20261030-113658-image-ablation-data-development-c0e7b5/summary.json) · [launcher](logs/data/smoke/20261030-113658-image-ablation-data-development-c0e7b5.20261030-113658-42b9d4.launcher.log) · [status](logs/data/smoke/20261030-113658-image-ablation-data-development-c0e7b5.20261030-113658-42b9d4.status)
- `20261030-113700-image-ablation-data-fixed100-f64252`（completed）：Fixed 100-task BALROG replay inputs with and without images; zero model calls [run](experiments/smoke/balrog-image-ablation/20261030-113700-image-ablation-data-fixed100-f64252/run.json) · [summary](experiments/smoke/balrog-image-ablation/20261030-113700-image-ablation-data-fixed100-f64252/summary.json) · [launcher](logs/data/smoke/20261030-113700-image-ablation-data-fixed100-f64252.20261030-113700-436656.launcher.log) · [status](logs/data/smoke/20261030-113700-image-ablation-data-fixed100-f64252.20261030-113700-436656.status)
- `20261030-152904-image-ablation-development-b510ba`（completed）：Paired AR/EAGLE-3/DFlash replay of 8 BALROG turns with and without images (4 development tasks) [run](experiments/smoke/balrog-image-ablation/20261030-152904-image-ablation-development-b510ba/run.json) · [summary](experiments/smoke/balrog-image-ablation/20261030-152904-image-ablation-development-b510ba/summary.json) · [launcher](logs/eval/smoke/20261030-152904-image-ablation-development-b510ba.20261030-152904-8d676b.launcher.log) · [status](logs/eval/smoke/20261030-152904-image-ablation-development-b510ba.20261030-152904-8d676b.status)
- `20261101-105547-image-ablation-rebalance-check-abc7c5`（completed）：Validate three spare pairs and missing-cell scheduling [run](experiments/smoke/balrog-image-ablation/20261101-105547-image-ablation-rebalance-check-abc7c5/run.json) · [summary](experiments/smoke/balrog-image-ablation/20261101-105547-image-ablation-rebalance-check-abc7c5/summary.json) · [launcher](logs/eval/smoke/20261101-105547-image-ablation-rebalance-check-abc7c5.20261101-105547-563260.launcher.log) · [status](logs/eval/smoke/20261101-105547-image-ablation-rebalance-check-abc7c5.20261101-105547-563260.status)

### smoke / balrog-reproduction

主题说明：[experiments/smoke/balrog-reproduction/README.md](experiments/smoke/balrog-reproduction/README.md)

- `20261023-001219-balrog-reproduction-check-6425d8`（passed）：Verify all 100 frozen BALROG initial states and finite legal steps on CPU [run](experiments/smoke/balrog-reproduction/20261023-001219-balrog-reproduction-check-6425d8/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-001219-balrog-reproduction-check-6425d8/summary.json) · [launcher](logs/eval/smoke/20261023-001219-balrog-reproduction-check-6425d8.20261023-001219-15df63ef.launcher.log) · [status](logs/eval/smoke/20261023-001219-balrog-reproduction-check-6425d8.20261023-001219-15df63ef.status)
- `20261023-001230-balrog-paired-check-553eb9`（passed）：Verify paired FP32 decoding on every pair [run](experiments/smoke/balrog-reproduction/20261023-001230-balrog-paired-check-553eb9/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-001230-balrog-paired-check-553eb9/summary.json) · [launcher](logs/eval/smoke/20261023-001230-balrog-paired-check-553eb9.20261023-001230-2e9e3649.launcher.log) · [status](logs/eval/smoke/20261023-001230-balrog-paired-check-553eb9.20261023-001230-2e9e3649.status)
- `20261023-100141-balrog-reproduction-check-c3b4a8`（passed）：Verify all 100 frozen BALROG initial states and finite legal steps on CPU [run](experiments/smoke/balrog-reproduction/20261023-100141-balrog-reproduction-check-c3b4a8/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-100141-balrog-reproduction-check-c3b4a8/summary.json) · [launcher](logs/eval/smoke/20261023-100141-balrog-reproduction-check-c3b4a8.20261023-100141-361278bf.launcher.log) · [status](logs/eval/smoke/20261023-100141-balrog-reproduction-check-c3b4a8.20261023-100141-361278bf.status)
- `20261023-100222-balrog-paired-check-ef7bda`（passed）：Verify paired FP32 decoding on every pair [run](experiments/smoke/balrog-reproduction/20261023-100222-balrog-paired-check-ef7bda/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-100222-balrog-paired-check-ef7bda/summary.json) · [launcher](logs/eval/smoke/20261023-100222-balrog-paired-check-ef7bda.20261023-100222-b5ad553c.launcher.log) · [status](logs/eval/smoke/20261023-100222-balrog-paired-check-ef7bda.20261023-100222-b5ad553c.status)
- `20261023-101136-balrog-recovery-state-check-e8bfc1`（passed）：Restore archived unfinished environments without model calls [run](experiments/smoke/balrog-reproduction/20261023-101136-balrog-recovery-state-check-e8bfc1/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-101136-balrog-recovery-state-check-e8bfc1/summary.json) · [launcher](logs/eval/smoke/20261023-101136-balrog-recovery-state-check-e8bfc1.20261023-101136-099eeae2.launcher.log) · [status](logs/eval/smoke/20261023-101136-balrog-recovery-state-check-e8bfc1.20261023-101136-099eeae2.status)
- `20261023-104309-native-generation-adapter-check-1c339f`（passed）：Determine whether repetition also occurs with native Transformers generate and its standard DynamicCache [run](experiments/smoke/balrog-reproduction/20261023-104309-native-generation-adapter-check-1c339f/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-104309-native-generation-adapter-check-1c339f/summary.json) · [launcher](logs/eval/smoke/20261023-104309-native-generation-adapter-check-1c339f.20261023-104309-0f13195f.launcher.log) · [status](logs/eval/smoke/20261023-104309-native-generation-adapter-check-1c339f.20261023-104309-0f13195f.status)
- `20261023-104350-balrog-recovery-state-check-d56221`（passed）：Restore archived unfinished environments without model calls [run](experiments/smoke/balrog-reproduction/20261023-104350-balrog-recovery-state-check-d56221/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-104350-balrog-recovery-state-check-d56221/summary.json) · [launcher](logs/eval/smoke/20261023-104350-balrog-recovery-state-check-d56221.20261023-104350-96afd529.launcher.log) · [status](logs/eval/smoke/20261023-104350-balrog-recovery-state-check-d56221.20261023-104350-96afd529.status)
- `20261023-112129-gemma-official-sampling-check-97b916`（failed）：Test whether the official sampling defaults avoid the observed greedy thought loop on independent development inputs [run](experiments/smoke/balrog-reproduction/20261023-112129-gemma-official-sampling-check-97b916/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-112129-gemma-official-sampling-check-97b916/summary.json) · [status](logs/eval/smoke/20261023-112129-gemma-official-sampling-check-97b916.20261023-112129-5051209c.status)
- `20261023-112236-balrog-recovery-state-check-db4f2e`（passed）：Restore archived unfinished environments without model calls [run](experiments/smoke/balrog-reproduction/20261023-112236-balrog-recovery-state-check-db4f2e/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-112236-balrog-recovery-state-check-db4f2e/summary.json) · [launcher](logs/eval/smoke/20261023-112236-balrog-recovery-state-check-db4f2e.20261023-112236-adbb510c.launcher.log) · [status](logs/eval/smoke/20261023-112236-balrog-recovery-state-check-db4f2e.20261023-112236-adbb510c.status)
- `20261023-112516-gemma-official-sampling-check-fb9ddb`（passed）：Test whether the official sampling defaults avoid the observed greedy thought loop on independent development inputs [run](experiments/smoke/balrog-reproduction/20261023-112516-gemma-official-sampling-check-fb9ddb/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-112516-gemma-official-sampling-check-fb9ddb/summary.json) · [launcher](logs/eval/smoke/20261023-112516-gemma-official-sampling-check-fb9ddb.20261023-112516-d2db55ef.launcher.log) · [status](logs/eval/smoke/20261023-112516-gemma-official-sampling-check-fb9ddb.20261023-112516-d2db55ef.status)
- `20261023-112618-balrog-recovery-state-check-88d81e`（passed）：Restore archived unfinished environments without model calls [run](experiments/smoke/balrog-reproduction/20261023-112618-balrog-recovery-state-check-88d81e/run.json) · [summary](experiments/smoke/balrog-reproduction/20261023-112618-balrog-recovery-state-check-88d81e/summary.json) · [launcher](logs/eval/smoke/20261023-112618-balrog-recovery-state-check-88d81e.20261023-112618-411e528f.launcher.log) · [status](logs/eval/smoke/20261023-112618-balrog-recovery-state-check-88d81e.20261023-112618-411e528f.status)
- `20261024-192221-balrog-reproduction-check-6d9d98`（passed）：Verify all 100 frozen BALROG initial states and finite legal steps on CPU [run](experiments/smoke/balrog-reproduction/20261024-192221-balrog-reproduction-check-6d9d98/run.json) · [summary](experiments/smoke/balrog-reproduction/20261024-192221-balrog-reproduction-check-6d9d98/summary.json) · [launcher](logs/eval/smoke/20261024-192221-balrog-reproduction-check-6d9d98.20261024-192221-8e62667e.launcher.log) · [status](logs/eval/smoke/20261024-192221-balrog-reproduction-check-6d9d98.20261024-192221-8e62667e.status)
- `20261024-192226-balrog-paired-check-31b280`（passed）：Verify paired FP32 decoding on every pair [run](experiments/smoke/balrog-reproduction/20261024-192226-balrog-paired-check-31b280/run.json) · [summary](experiments/smoke/balrog-reproduction/20261024-192226-balrog-paired-check-31b280/summary.json) · [launcher](logs/eval/smoke/20261024-192226-balrog-paired-check-31b280.20261024-192226-77b7c65e.launcher.log) · [status](logs/eval/smoke/20261024-192226-balrog-paired-check-31b280.20261024-192226-77b7c65e.status)
- `20261024-193030-paired-auto-recovery-9cefbd`（passed）：Supervise the remaining frozen formal trajectories with at most three automatic CUDA-OOM restarts [run](experiments/smoke/balrog-reproduction/20261024-193030-paired-auto-recovery-9cefbd/run.json) · [summary](experiments/smoke/balrog-reproduction/20261024-193030-paired-auto-recovery-9cefbd/summary.json) · [launcher](logs/eval/smoke/20261024-193030-paired-auto-recovery-9cefbd.20261024-193030-6f74435d.launcher.log) · [status](logs/eval/smoke/20261024-193030-paired-auto-recovery-9cefbd.20261024-193030-6f74435d.status)
- `20261024-193033-balrog-recovery-state-check-8533b8`（passed）：Restore archived unfinished environments without model calls [run](experiments/smoke/balrog-reproduction/20261024-193033-balrog-recovery-state-check-8533b8/run.json) · [summary](experiments/smoke/balrog-reproduction/20261024-193033-balrog-recovery-state-check-8533b8/summary.json) · [launcher](logs/eval/smoke/20261024-193033-balrog-recovery-state-check-8533b8.20261024-193034-ccff92e6.launcher.log) · [status](logs/eval/smoke/20261024-193033-balrog-recovery-state-check-8533b8.20261024-193034-ccff92e6.status)

### smoke / multimodal-agent-transfer

主题说明：[experiments/smoke/multimodal-agent-transfer/README.md](experiments/smoke/multimodal-agent-transfer/README.md)

- `20261028-100423-qwen-vispec-hivis-resources-cb00f1`（failed）：Restore Qwen2.5-VL-7B-Instruct, pinned ViSpec/HiViS drafts, patched sources and isolated environments for the authorized second experiment [run](experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-100423-qwen-vispec-hivis-resources-cb00f1/summary.json) · [status](logs/other/smoke/20261028-100423-qwen-vispec-hivis-resources-cb00f1.20261028-100423-30e940.status)
- `20261028-103629-msd-viskip-checkpoint-81e0db`（failed）：Prepare the pinned MMSpec MSD checkpoint shared by MSD and MSD+ViSkip; preserve publisher attribution [run](experiments/smoke/multimodal-agent-transfer/20261028-103629-msd-viskip-checkpoint-81e0db/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-103629-msd-viskip-checkpoint-81e0db/summary.json) · [status](logs/other/smoke/20261028-103629-msd-viskip-checkpoint-81e0db.20261028-103629-074e39.status)
- `20261028-103940-msd-reuse-torch-environment-8e043a`（completed）：Prepare isolated MSD Transformers dependencies while reusing verified local Torch read-only to avoid another multi-GB download [run](experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-103940-msd-reuse-torch-environment-8e043a/summary.json) · [launcher](logs/other/smoke/20261028-103940-msd-reuse-torch-environment-8e043a.20261028-103940-ab0530.launcher.log) · [status](logs/other/smoke/20261028-103940-msd-reuse-torch-environment-8e043a.20261028-103940-ab0530.status)
- `20261028-124622-msd-viskip-checkpoint-resume-132949`（completed）：Prepare the pinned MMSpec MSD checkpoint shared by MSD and MSD+ViSkip; preserve publisher attribution [run](experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-124622-msd-viskip-checkpoint-resume-132949/summary.json) · [launcher](logs/other/smoke/20261028-124622-msd-viskip-checkpoint-resume-132949.20261028-124622-c88aa7.launcher.log) · [status](logs/other/smoke/20261028-124622-msd-viskip-checkpoint-resume-132949.20261028-124622-c88aa7.status)
- `20261028-124827-msd-tiny-correctness-836d7d`（failed）：CPU native/custom Qwen AR versus actual MSD and forced ViSkip trees; unequal multi-image spans, stopping and suppression [run](experiments/smoke/multimodal-agent-transfer/20261028-124827-msd-tiny-correctness-836d7d/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-124827-msd-tiny-correctness-836d7d/summary.json) · [status](logs/eval/smoke/20261028-124827-msd-tiny-correctness-836d7d.20261028-124827-37f6fc.status)
- `20261028-124930-msd-tiny-correctness-env-0baba5`（completed）：Run the actual MSD tiny-model checks using the venv interpreter without resolving its symlink [run](experiments/smoke/multimodal-agent-transfer/20261028-124930-msd-tiny-correctness-env-0baba5/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-124930-msd-tiny-correctness-env-0baba5/summary.json) · [launcher](logs/eval/smoke/20261028-124930-msd-tiny-correctness-env-0baba5.20261028-124930-e8141e.launcher.log) · [status](logs/eval/smoke/20261028-124930-msd-tiny-correctness-env-0baba5.20261028-124930-e8141e.status)
- `20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6`（failed）：Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6/summary.json) · [status](logs/eval/smoke/20261028-125228-msd-viskip-fp32-gpu-matrix-3016c6.20261028-125228-15f913.status)
- `20261028-130807-msd-eager-tree-isolation-ff557c`（completed）：Verify eager target tree branch isolation with full-logit serial references and all MSD/ViSkip correctness checks [run](experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-130807-msd-eager-tree-isolation-ff557c/summary.json) · [launcher](logs/eval/smoke/20261028-130807-msd-eager-tree-isolation-ff557c.20261028-130807-f8f315.launcher.log) · [status](logs/eval/smoke/20261028-130807-msd-eager-tree-isolation-ff557c.20261028-130807-f8f315.status)
- `20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96`（completed）：Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96/summary.json) · [launcher](logs/eval/smoke/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96.20261028-130921-bf83ed.launcher.log) · [status](logs/eval/smoke/20261028-130921-msd-viskip-fp32-gpu-matrix-e29b96.20261028-130921-bf83ed.status)
- `20261028-141322-msd-paired-placement-4e16dd`（completed）：Validate two-GPU FP32 Qwen target placement and actual MSD/ViSkip cache isolation with random tiny models [run](experiments/smoke/multimodal-agent-transfer/20261028-141322-msd-paired-placement-4e16dd/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-141322-msd-paired-placement-4e16dd/summary.json) · [launcher](logs/eval/smoke/20261028-141322-msd-paired-placement-4e16dd.20261028-141322-fba3ef.launcher.log) · [status](logs/eval/smoke/20261028-141322-msd-paired-placement-4e16dd.20261028-141322-fba3ef.status)
- `20261028-141435-msd-viskip-paired-gpu-matrix-178225`（completed）：Verify real FP32 native AR/custom AR/MSD/MSD+ViSkip on identical text, image, image-history and visible-final requests [run](experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-141435-msd-viskip-paired-gpu-matrix-178225/summary.json) · [launcher](logs/eval/smoke/20261028-141435-msd-viskip-paired-gpu-matrix-178225.20261028-141435-2af99b.launcher.log) · [status](logs/eval/smoke/20261028-141435-msd-viskip-paired-gpu-matrix-178225.20261028-141435-2af99b.status)
- `20261028-144339-scienceqa-data-freeze-12a88e`（completed）：Download pinned ScienceQA test/validation sources and freeze image-only test100 plus validation8 with official-ID verification; zero model calls [run](experiments/smoke/multimodal-agent-transfer/20261028-144339-scienceqa-data-freeze-12a88e/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-144339-scienceqa-data-freeze-12a88e/summary.json) · [launcher](logs/data/smoke/20261028-144339-scienceqa-data-freeze-12a88e.20261028-144339-22a02d.launcher.log) · [status](logs/data/smoke/20261028-144339-scienceqa-data-freeze-12a88e.20261028-144339-22a02d.status)
- `20261028-160825-hivis-checkpoint-resume-63be14`（completed）：Restore the official HiViS Qwen2.5 draft selected for AR/HiViS/HiViS+ViSkip at total context 65535 [run](experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-160825-hivis-checkpoint-resume-63be14/summary.json) · [launcher](logs/other/smoke/20261028-160825-hivis-checkpoint-resume-63be14.20261028-160826-f8bffe.launcher.log) · [status](logs/other/smoke/20261028-160825-hivis-checkpoint-resume-63be14.20261028-160826-f8bffe.status)
- `20261028-161413-hivis-chunked-cpu-correctness-967b25`（completed）：Six actual tiny-model checks: chunked target and draft hidden/KV/logits, native AR equivalence, multi-image history, forced ViSkip switching, EOS and budgets [run](experiments/smoke/multimodal-agent-transfer/20261028-161413-hivis-chunked-cpu-correctness-967b25/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-161413-hivis-chunked-cpu-correctness-967b25/summary.json) · [launcher](logs/eval/smoke/20261028-161413-hivis-chunked-cpu-correctness-967b25.20261028-161414-30bb9d.launcher.log) · [status](logs/eval/smoke/20261028-161413-hivis-chunked-cpu-correctness-967b25.20261028-161414-30bb9d.status)
- `20261028-161539-hivis-viskip-paired-correctness-c13a87`（failed）：Verify paired FP32 AR/HiViS/HiViS+ViSkip against unmodified native Qwen, including multi-image and chunked prefill [run](experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-161539-hivis-viskip-paired-correctness-c13a87/summary.json) · [status](logs/eval/smoke/20261028-161539-hivis-viskip-paired-correctness-c13a87.20261028-161539-4f6c42.status)
- `20261028-162428-hivis-matrix-summary-audit-245b0e`（completed）：Independently validate all 20 retained HiViS GPU responses after fixing only a summary-field lookup; no repeat inference [run](experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-162428-hivis-matrix-summary-audit-245b0e/summary.json) · [launcher](logs/eval/smoke/20261028-162428-hivis-matrix-summary-audit-245b0e.20261028-162428-4d5018.launcher.log) · [status](logs/eval/smoke/20261028-162428-hivis-matrix-summary-audit-245b0e.20261028-162428-4d5018.status)
- `20261028-162444-hivis-balrog-and-65535-context-3aa866`（completed）：Check five BALROG development games with visible explanations and exact HiViS/ViSkip replay; measure FP32 paired context and full 8192-output capacity [run](experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-162444-hivis-balrog-and-65535-context-3aa866/summary.json) · [launcher](logs/eval/smoke/20261028-162444-hivis-balrog-and-65535-context-3aa866.20261028-162444-d04d54.launcher.log) · [status](logs/eval/smoke/20261028-162444-hivis-balrog-and-65535-context-3aa866.20261028-162444-d04d54.status)
- `20261028-171354-gemma-success-priority-candidates-ecd36d`（completed）：Freeze the user-requested Gemma-success-first candidate queue; recheck 100 source successes and initial observations, then deduplicate fallback seeds within 300 model candidates [run](experiments/smoke/multimodal-agent-transfer/20261028-171354-gemma-success-priority-candidates-ecd36d/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-171354-gemma-success-priority-candidates-ecd36d/summary.json) · [launcher](logs/data/smoke/20261028-171354-gemma-success-priority-candidates-ecd36d.20261028-171354-bb4cc6.launcher.log) · [status](logs/data/smoke/20261028-171354-gemma-success-priority-candidates-ecd36d.20261028-171354-bb4cc6.status)
- `20261028-172256-scienceqa-hivis-balanced-static-8-886cee`（completed）：Check the exact balanced static runner on independent validation examples before test inference [run](experiments/smoke/multimodal-agent-transfer/20261028-172256-scienceqa-hivis-balanced-static-8-886cee/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-172256-scienceqa-hivis-balanced-static-8-886cee/summary.json) · [launcher](logs/eval/smoke/20261028-172256-scienceqa-hivis-balanced-static-8-886cee.20261028-172256-c97297.launcher.log) · [status](logs/eval/smoke/20261028-172256-scienceqa-hivis-balanced-static-8-886cee.20261028-172256-c97297.status)
- `20261028-193242-hivis-vision-oom-recovery-4da8a3`（completed）：Validate memory-bounded FP32 image encoding before resuming the diagnosed BALROG OOM [run](experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-193242-hivis-vision-oom-recovery-4da8a3/summary.json) · [launcher](logs/eval/smoke/20261028-193242-hivis-vision-oom-recovery-4da8a3.20261028-193242-6776ba.launcher.log) · [status](logs/eval/smoke/20261028-193242-hivis-vision-oom-recovery-4da8a3.20261028-193242-6776ba.status)
- `20261028-193447-balrog-screen-prefix-recovery-39fb3b`（completed）：Verify exact deterministic restoration of interrupted screening and retention of completed candidates [run](experiments/smoke/multimodal-agent-transfer/20261028-193447-balrog-screen-prefix-recovery-39fb3b/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261028-193447-balrog-screen-prefix-recovery-39fb3b/summary.json) · [launcher](logs/eval/smoke/20261028-193447-balrog-screen-prefix-recovery-39fb3b.20261028-193447-381054.launcher.log) · [status](logs/eval/smoke/20261028-193447-balrog-screen-prefix-recovery-39fb3b.20261028-193447-381054.status)
- `20261029-091713-balrog-history-inputs-development-42e54c`（completed）：Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261029-091713-balrog-history-inputs-development-42e54c/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261029-091713-balrog-history-inputs-development-42e54c/summary.json) · [launcher](logs/data/smoke/20261029-091713-balrog-history-inputs-development-42e54c.20261029-091713-6bfa4f.launcher.log) · [status](logs/data/smoke/20261029-091713-balrog-history-inputs-development-42e54c.20261029-091713-6bfa4f.status)
- `20261029-091714-balrog-history-inputs-gemma100-523d14`（completed）：Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261029-091714-balrog-history-inputs-gemma100-523d14/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261029-091714-balrog-history-inputs-gemma100-523d14/summary.json) · [launcher](logs/data/smoke/20261029-091714-balrog-history-inputs-gemma100-523d14.20261029-091714-9f059d.launcher.log) · [status](logs/data/smoke/20261029-091714-balrog-history-inputs-gemma100-523d14.20261029-091714-9f059d.status)
- `20261029-092005-balrog-history-runner-cpu-c21099`（completed）：Five CPU guards for frozen history identity, no future answer leakage and weighted paired metrics [run](experiments/smoke/multimodal-agent-transfer/20261029-092005-balrog-history-runner-cpu-c21099/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261029-092005-balrog-history-runner-cpu-c21099/summary.json) · [launcher](logs/eval/smoke/20261029-092005-balrog-history-runner-cpu-c21099.20261029-092005-78af0d.launcher.log) · [status](logs/eval/smoke/20261029-092005-balrog-history-runner-cpu-c21099.20261029-092005-78af0d.status)
- `20261029-092028-balrog-hivis-history-5-7259ee`（completed）：Paired AR/HiViS/HiViS+ViSkip full-history replay and no-history ablation on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261029-092028-balrog-hivis-history-5-7259ee/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261029-092028-balrog-hivis-history-5-7259ee/summary.json) · [launcher](logs/eval/smoke/20261029-092028-balrog-hivis-history-5-7259ee.20261029-092028-dddf13.launcher.log) · [status](logs/eval/smoke/20261029-092028-balrog-hivis-history-5-7259ee.20261029-092028-dddf13.status)
- `20261102-210519-hivis-round-cache-cpu-corrected-cb4b32`（passed）：Validate cross-turn KV identity, isolation, generated suffix, actual tiny AR/HiViS/forced ViSkip and frozen replay contracts [run](experiments/smoke/multimodal-agent-transfer/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32/summary.json) · [launcher](logs/eval/smoke/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32.20261102-210519-9fd486.launcher.log) · [status](logs/eval/smoke/20261102-210519-hivis-round-cache-cpu-corrected-cb4b32.20261102-210519-9fd486.status)
- `20261102-210556-balrog-hivis-cached-history-5-517c92`（completed）：AR/HiViS/HiViS+ViSkip full-history replay with verified cross-turn KV reuse on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261102-210556-balrog-hivis-cached-history-5-517c92/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261102-210556-balrog-hivis-cached-history-5-517c92/summary.json) · [launcher](logs/eval/smoke/20261102-210556-balrog-hivis-cached-history-5-517c92.20261102-210556-4b2fc5.launcher.log) · [status](logs/eval/smoke/20261102-210556-balrog-hivis-cached-history-5-517c92.20261102-210556-4b2fc5.status)
- `20261103-110646-balrog-failure-extension-cpu-c0f17a`（completed）：Verify paired replay aggregation and rank-stable failure selection with excluded existing identities [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-failure-extension-cpu-c0f17a/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-failure-extension-cpu-c0f17a/summary.json) · [launcher](logs/eval/smoke/20261103-110646-balrog-failure-extension-cpu-c0f17a.20261103-110646-ce86d8.launcher.log) · [status](logs/eval/smoke/20261103-110646-balrog-failure-extension-cpu-c0f17a.20261103-110646-ce86d8.status)
- `20261103-110646-balrog-history-inputs-failures28-e1ee94`（completed）：Freeze and audit two-condition BALROG request inputs from existing Qwen trajectories [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-history-inputs-failures28-e1ee94/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-history-inputs-failures28-e1ee94/summary.json) · [launcher](logs/data/smoke/20261103-110646-balrog-history-inputs-failures28-e1ee94.20261103-110646-6d5f20.launcher.log) · [status](logs/data/smoke/20261103-110646-balrog-history-inputs-failures28-e1ee94.20261103-110646-6d5f20.status)
- `20261103-110646-balrog-hivis-cached-history-5-5261be`（completed）：ar/hivis full-history replay with verified cross-turn KV reuse on 5 fixed BALROG tasks [run](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-hivis-cached-history-5-5261be/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-110646-balrog-hivis-cached-history-5-5261be/summary.json) · [launcher](logs/eval/smoke/20261103-110646-balrog-hivis-cached-history-5-5261be.20261103-110646-869f77.launcher.log) · [status](logs/eval/smoke/20261103-110646-balrog-hivis-cached-history-5-5261be.20261103-110646-869f77.status)
- `20261103-135337-ai2d-test100-data-freeze-8b4429`（completed）：Freeze100 AI2D single-image multiple-choice test questions and audit publisher hashes, prompts and separate scoring labels. [run](experiments/smoke/multimodal-agent-transfer/20261103-135337-ai2d-test100-data-freeze-8b4429/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-135337-ai2d-test100-data-freeze-8b4429/summary.json) · [launcher](logs/data/smoke/20261103-135337-ai2d-test100-data-freeze-8b4429.20261103-135337-168236.launcher.log) · [status](logs/data/smoke/20261103-135337-ai2d-test100-data-freeze-8b4429.20261103-135337-168236.status)
- `20261103-135805-ai2d-hivis-balanced-static-8-0768af`（completed）：Check the exact balanced static runner on independent validation examples before test inference [run](experiments/smoke/multimodal-agent-transfer/20261103-135805-ai2d-hivis-balanced-static-8-0768af/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-135805-ai2d-hivis-balanced-static-8-0768af/summary.json) · [launcher](logs/eval/smoke/20261103-135805-ai2d-hivis-balanced-static-8-0768af.20261103-135806-940688.launcher.log) · [status](logs/eval/smoke/20261103-135805-ai2d-hivis-balanced-static-8-0768af.20261103-135806-940688.status)
- `20261103-163443-sokoban-environment-map100-83a1b5`（completed）：Pin VAGEN Sokoban and gym-sokoban; freeze100distinct formal maps and4disjoint development maps, verify rendering, pushes and solved termination without model inference. [run](experiments/smoke/multimodal-agent-transfer/20261103-163443-sokoban-environment-map100-83a1b5/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-163443-sokoban-environment-map100-83a1b5/summary.json) · [launcher](logs/eval/smoke/20261103-163443-sokoban-environment-map100-83a1b5.20261103-163443-1e314c.launcher.log) · [status](logs/eval/smoke/20261103-163443-sokoban-environment-map100-83a1b5.20261103-163443-1e314c.status)
- `20261103-163603-sokoban-cached-agent-4-20dafa`（failed）：smoke: 4 fixed Sokoban screenshot-agent tasks with visible explanation plus parseable action; full history and cross-turn KV reuse; paired AR/HiViS on the same GPU pairs. [run](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-cached-agent-4-20dafa/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-163603-sokoban-cached-agent-4-20dafa/summary.json) · [launcher](logs/eval/smoke/20261103-163603-sokoban-cached-agent-4-20dafa.20261103-163603-1e06ff.launcher.log) · [status](logs/eval/smoke/20261103-163603-sokoban-cached-agent-4-20dafa.20261103-163603-1e06ff.status)
- `20261103-164250-sokoban-pipeline-qualification-audit-47eed9`（completed）：Read-only qualification of completed4task smoke: separate per-task solving/movement failure from interface correctness; verify all pairs, caches, strict parsing/rejection and real moves/pushes before formal100. [run](experiments/smoke/multimodal-agent-transfer/20261103-164250-sokoban-pipeline-qualification-audit-47eed9/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261103-164250-sokoban-pipeline-qualification-audit-47eed9/summary.json) · [launcher](logs/eval/smoke/20261103-164250-sokoban-pipeline-qualification-audit-47eed9.20261103-164250-e8b08f.launcher.log) · [status](logs/eval/smoke/20261103-164250-sokoban-pipeline-qualification-audit-47eed9.20261103-164250-e8b08f.status)
- `20261104-092654-sokoban-resume-prefix-check-62d58b`（completed）：Continue the existing100taskSokobanmatrix without remeasuring completed replies; retain and report all output differences as explicitly authorized2026-11-04. [run](experiments/smoke/multimodal-agent-transfer/20261104-092654-sokoban-resume-prefix-check-62d58b/run.json) · [summary](experiments/smoke/multimodal-agent-transfer/20261104-092654-sokoban-resume-prefix-check-62d58b/summary.json) · [launcher](logs/eval/smoke/20261104-092654-sokoban-resume-prefix-check-62d58b.20261104-092654-d5acde.launcher.log) · [status](logs/eval/smoke/20261104-092654-sokoban-resume-prefix-check-62d58b.20261104-092654-d5acde.status)

### smoke / success-conditioned-agent

主题说明：[experiments/smoke/success-conditioned-agent/README.md](experiments/smoke/success-conditioned-agent/README.md)

- `20261025-190152-success-screen-scheduler-check-d02aa3`（completed）：Validate deterministic bounded one-method screening and selected-only verification scheduling [run](experiments/smoke/success-conditioned-agent/20261025-190152-success-screen-scheduler-check-d02aa3/run.json) · [summary](experiments/smoke/success-conditioned-agent/20261025-190152-success-screen-scheduler-check-d02aa3/summary.json) · [launcher](logs/eval/smoke/20261025-190152-success-screen-scheduler-check-d02aa3.20261025-190152-5f2094.launcher.log) · [status](logs/eval/smoke/20261025-190152-success-screen-scheduler-check-d02aa3.20261025-190152-5f2094.status)
- `20261026-090952-screening-resume-and-oom-check-30fe8f`（passed）：Verify interrupted ALFWorld/BALROG environment replay and isolate repeated capacity failures without model calls [run](experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/run.json) · [summary](experiments/smoke/success-conditioned-agent/20261026-090952-screening-resume-and-oom-check-30fe8f/summary.json) · [launcher](logs/eval/smoke/20261026-090952-screening-resume-and-oom-check-30fe8f.20261026-090952-59ad62.launcher.log) · [status](logs/eval/smoke/20261026-090952-screening-resume-and-oom-check-30fe8f.20261026-090952-59ad62.status)

## debug

### debug / balrog-image-ablation

主题说明：[experiments/debug/balrog-image-ablation/README.md](experiments/debug/balrog-image-ablation/README.md)

- `20261101-105652-image-ablation-safe-handoff-903b1b`（failed）：Wait for the new-pair smoke, preserve the current response, stop the old controller at a completed-response boundary, then launch a frozen four-pair continuation [run](experiments/debug/balrog-image-ablation/20261101-105652-image-ablation-safe-handoff-903b1b/run.json) · [summary](experiments/debug/balrog-image-ablation/20261101-105652-image-ablation-safe-handoff-903b1b/summary.json) · [launcher](logs/other/debug/20261101-105652-image-ablation-safe-handoff-903b1b.20261101-105652-25e055.launcher.log) · [status](logs/other/debug/20261101-105652-image-ablation-safe-handoff-903b1b.20261101-105652-25e055.status)
- `20261101-105825-image-ablation-safe-handoff-b4f928`（completed）：Wait for the new-pair smoke, preserve the current response, stop the old controller at a completed-response boundary, then launch a frozen four-pair continuation [run](experiments/debug/balrog-image-ablation/20261101-105825-image-ablation-safe-handoff-b4f928/run.json) · [summary](experiments/debug/balrog-image-ablation/20261101-105825-image-ablation-safe-handoff-b4f928/summary.json) · [launcher](logs/other/debug/20261101-105825-image-ablation-safe-handoff-b4f928.20261101-105825-d0c99f.launcher.log) · [status](logs/other/debug/20261101-105825-image-ablation-safe-handoff-b4f928.20261101-105825-d0c99f.status)
- `20261101-144642-image-ablation-completion-audit-0355dc`（completed）：Independently reconcile the completed 6306-cell formal image ablation, timing sums, hardware/EOS cohorts, worker exits and preregistered outcome rules without inference [run](experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/run.json) · [summary](experiments/debug/balrog-image-ablation/20261101-144642-image-ablation-completion-audit-0355dc/summary.json) · [launcher](logs/eval/debug/20261101-144642-image-ablation-completion-audit-0355dc.20261101-144642-a5b942.launcher.log) · [status](logs/eval/debug/20261101-144642-image-ablation-completion-audit-0355dc.20261101-144642-a5b942.status)
- `20261106-115747-image-ablation-independent-acceptance`（passed）：Independent acceptance of the fixed-100 image ablation (original run + EAGLE-3 continuation) from raw worker records: contract revalidation, agreement, source reproduction, fresh bootstrap in all preregistered scopes,… [run](experiments/debug/balrog-image-ablation/20261106-115747-image-ablation-independent-acceptance/run.json) · [summary](experiments/debug/balrog-image-ablation/20261106-115747-image-ablation-independent-acceptance/summary.json) · [log](logs/profile/debug/20261106-115747-image-ablation-independent-acceptance.log)

### debug / balrog-reproduction

主题说明：[experiments/debug/balrog-reproduction/README.md](experiments/debug/balrog-reproduction/README.md)

- `20261023-094348-paired-capacity-split16-5038f8`（passed）：Diagnose 57-image prefill OOM and test 64-image headroom without changing precision [run](experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/run.json) · [summary](experiments/debug/balrog-reproduction/20261023-094348-paired-capacity-split16-5038f8/summary.json) · [launcher](logs/eval/debug/20261023-094348-paired-capacity-split16-5038f8.20261023-094348-272d8054.launcher.log) · [status](logs/eval/debug/20261023-094348-paired-capacity-split16-5038f8.20261023-094348-272d8054.status)
- `20261023-104306-native-generation-development-936db6`（failed）：Determine whether repetition also occurs with native Transformers generate and its standard DynamicCache [run](experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/run.json) · [summary](experiments/debug/balrog-reproduction/20261023-104306-native-generation-development-936db6/summary.json) · [launcher](logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.launcher.log) · [status](logs/eval/debug/20261023-104306-native-generation-development-936db6.20261023-104306-ab5ee7bc.status)
- `20261023-112128-gemma-official-sampling-01453b`（failed）：Test whether the official sampling defaults avoid the observed greedy thought loop on independent development inputs [run](experiments/debug/balrog-reproduction/20261023-112128-gemma-official-sampling-01453b/run.json) · [summary](experiments/debug/balrog-reproduction/20261023-112128-gemma-official-sampling-01453b/summary.json) · [launcher](logs/eval/debug/20261023-112128-gemma-official-sampling-01453b.20261023-112128-694a028d.launcher.log) · [status](logs/eval/debug/20261023-112128-gemma-official-sampling-01453b.20261023-112128-694a028d.status)
- `20261023-112516-gemma-official-sampling-0c8abc`（passed）：Test whether the official sampling defaults avoid the observed greedy thought loop on independent development inputs [run](experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/run.json) · [summary](experiments/debug/balrog-reproduction/20261023-112516-gemma-official-sampling-0c8abc/summary.json) · [launcher](logs/eval/debug/20261023-112516-gemma-official-sampling-0c8abc.20261023-112516-37081212.launcher.log) · [status](logs/eval/debug/20261023-112516-gemma-official-sampling-0c8abc.20261023-112516-37081212.status)

### debug / multimodal-agent-transfer

主题说明：[experiments/debug/multimodal-agent-transfer/README.md](experiments/debug/multimodal-agent-transfer/README.md)

- `20261106-120651-sokoban-independent-acceptance`（passed）：Independent acceptance of the Sokoban 100-task AR/HiViS formal run (original + continuation) from raw worker records: contract and source-request revalidation, pairing, speed metrics incl. identical-output-only sensit… [run](experiments/debug/multimodal-agent-transfer/20261106-120651-sokoban-independent-acceptance/run.json) · [summary](experiments/debug/multimodal-agent-transfer/20261106-120651-sokoban-independent-acceptance/summary.json) · [log](logs/profile/debug/20261106-120651-sokoban-independent-acceptance.log)

### debug / success-conditioned-agent

主题说明：[experiments/debug/success-conditioned-agent/README.md](experiments/debug/success-conditioned-agent/README.md)

- `20261030-095501-pilot1-gap-diagnosis-aa6907`（completed）：Diagnose why pilot-1 ALFWorld model speedups are below BALROG using frozen formal records; no inference or cache changes. [run](experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/run.json) · [summary](experiments/debug/success-conditioned-agent/20261030-095501-pilot1-gap-diagnosis-aa6907/summary.json) · [launcher](logs/profile/debug/20261030-095501-pilot1-gap-diagnosis-aa6907.20261030-095501-16bd10.launcher.log) · [status](logs/profile/debug/20261030-095501-pilot1-gap-diagnosis-aa6907.20261030-095501-16bd10.status)

### formal: agent-sd-cause-analysis `20261106-141918-draft-window-late-balrog-047410`

Draft-only attention window on BALROG full-history requests (Qwen2.5-VL-7B + HiViS): does restricting the drafter to its first 1024 and last 3072/1024 positions restore late-turn acceptance? Target unchanged; outputs must equal AR. [run](experiments/formal/agent-sd-cause-analysis/20261106-141918-draft-window-late-balrog-047410/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261106-141918-draft-window-late-balrog-047410/summary.json), [log](logs/profile/formal/20261106-141918-draft-window-late-balrog-047410.20261106-141918-f5abe7.launcher.log), [status](logs/profile/formal/20261106-141918-draft-window-late-balrog-047410.20261106-141918-f5abe7.status).

### formal: agent-sd-cause-analysis `20261106-142251-existing-data-analyses-5c3778`

Zero-model-call cause analyses on existing formal results (image ablation, experiment one/two traces). [run](experiments/formal/agent-sd-cause-analysis/20261106-142251-existing-data-analyses-5c3778/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261106-142251-existing-data-analyses-5c3778/summary.json), [log](logs/profile/formal/20261106-142251-existing-data-analyses-5c3778.20261106-142251-27541a.launcher.log), [status](logs/profile/formal/20261106-142251-existing-data-analyses-5c3778.20261106-142251-27541a.status).

### formal: agent-sd-cause-analysis `20261106-191248-draft-window-sokoban-268739`

Draft-only attention window on Sokoban full-history requests (Qwen2.5-VL-7B + HiViS, 196 visual tokens per image): does restricting the drafter to its first 1024 and last 3072/1024 positions restore mid-trajectory acceptance? Target unchanged; outputs must equal AR. [run](experiments/formal/agent-sd-cause-analysis/20261106-191248-draft-window-sokoban-268739/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261106-191248-draft-window-sokoban-268739/summary.json), [log](logs/profile/formal/20261106-191248-draft-window-sokoban-268739.20261106-191248-89e344.launcher.log), [status](logs/profile/formal/20261106-191248-draft-window-sokoban-268739.20261106-191248-89e344.status).

### formal: agent-sd-cause-analysis `20261106-213839-sokoban-past-images-removed-055777`

Sokoban late turns with past images removed from the request (text history and current image kept), AR/HiViS/HiViS+2k draft window: does accumulated visual history drive the drafter decline that the window does not fix? [run](experiments/formal/agent-sd-cause-analysis/20261106-213839-sokoban-past-images-removed-055777/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261106-213839-sokoban-past-images-removed-055777/summary.json), [log](logs/profile/formal/20261106-213839-sokoban-past-images-removed-055777.20261106-213839-e9a5c6.launcher.log), [status](logs/profile/formal/20261106-213839-sokoban-past-images-removed-055777.20261106-213839-e9a5c6.status).

### formal: agent-sd-cause-analysis `20261106-224509-existing-data-analyses-794263`

Zero-model-call cause analyses on existing formal results (image ablation, experiment one/two traces). [run](experiments/formal/agent-sd-cause-analysis/20261106-224509-existing-data-analyses-794263/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261106-224509-existing-data-analyses-794263/summary.json), [log](logs/profile/formal/20261106-224509-existing-data-analyses-794263.20261106-224509-0605de.launcher.log), [status](logs/profile/formal/20261106-224509-existing-data-analyses-794263.20261106-224509-0605de.status).

### debug: paper-build `20261107-130956-paper-draft-preview-6ba408`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-130956-paper-draft-preview-6ba408/run.json), [summary](experiments/debug/paper-build/20261107-130956-paper-draft-preview-6ba408/summary.json), [PDF](experiments/debug/paper-build/20261107-130956-paper-draft-preview-6ba408/results/draft-preview.pdf), [log](logs/other/debug/20261107-130956-paper-draft-preview-6ba408.20261107-130956-efc3bc.launcher.log), [status](logs/other/debug/20261107-130956-paper-draft-preview-6ba408.20261107-130956-efc3bc.status).

### formal: agent-sd-cause-analysis `20261107-131127-fig3-fig4-panel-titles-below-908d4d`

Superseded by paper-figures `20261107-132319-paper-figures-unified-style-222432`. Redraw paper figures 3 and 4 from archived results under the figure guidelines: panel titles below each panel, PDF and PNG only (no SVG). Zero model calls; plotted values must equal the previous plot-data.json. [run](experiments/formal/agent-sd-cause-analysis/20261107-131127-fig3-fig4-panel-titles-below-908d4d/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261107-131127-fig3-fig4-panel-titles-below-908d4d/summary.json), [log](logs/other/formal/20261107-131127-fig3-fig4-panel-titles-below-908d4d.20261107-131127-8945af.launcher.log), [status](logs/other/formal/20261107-131127-fig3-fig4-panel-titles-below-908d4d.20261107-131127-8945af.status).

### formal: paper-figures `20261107-132319-paper-figures-unified-style-222432`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-132319-paper-figures-unified-style-222432/run.json), [summary](experiments/formal/paper-figures/20261107-132319-paper-figures-unified-style-222432/summary.json), [figures](experiments/formal/paper-figures/20261107-132319-paper-figures-unified-style-222432/figures/README.md), [log](logs/other/formal/20261107-132319-paper-figures-unified-style-222432.20261107-132319-d722e9.launcher.log), [status](logs/other/formal/20261107-132319-paper-figures-unified-style-222432.20261107-132319-d722e9.status).

### debug: paper-build `20261107-133424-paper-draft-preview-799fe7`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-133424-paper-draft-preview-799fe7/run.json), [summary](experiments/debug/paper-build/20261107-133424-paper-draft-preview-799fe7/summary.json), [PDF](experiments/debug/paper-build/20261107-133424-paper-draft-preview-799fe7/results/draft-preview.pdf), [log](logs/other/debug/20261107-133424-paper-draft-preview-799fe7.20261107-133424-ddc219.launcher.log), [status](logs/other/debug/20261107-133424-paper-draft-preview-799fe7.20261107-133424-ddc219.status).

### formal: paper-figures `20261107-134415-paper-figures-unified-style-98c81a`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-134415-paper-figures-unified-style-98c81a/run.json), [summary](experiments/formal/paper-figures/20261107-134415-paper-figures-unified-style-98c81a/summary.json), [figures](experiments/formal/paper-figures/20261107-134415-paper-figures-unified-style-98c81a/figures/README.md), [log](logs/other/formal/20261107-134415-paper-figures-unified-style-98c81a.20261107-134415-6cac95.launcher.log), [status](logs/other/formal/20261107-134415-paper-figures-unified-style-98c81a.20261107-134415-6cac95.status).

### formal: paper-figures `20261107-135627-paper-figures-unified-style-bcb155`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-135627-paper-figures-unified-style-bcb155/run.json), [summary](experiments/formal/paper-figures/20261107-135627-paper-figures-unified-style-bcb155/summary.json), [figures](experiments/formal/paper-figures/20261107-135627-paper-figures-unified-style-bcb155/figures/README.md), [log](logs/other/formal/20261107-135627-paper-figures-unified-style-bcb155.20261107-135627-90fb87.launcher.log), [status](logs/other/formal/20261107-135627-paper-figures-unified-style-bcb155.20261107-135627-90fb87.status).

### formal: paper-figures `20261107-140110-paper-figures-unified-style-3d5cb2`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-140110-paper-figures-unified-style-3d5cb2/run.json), [summary](experiments/formal/paper-figures/20261107-140110-paper-figures-unified-style-3d5cb2/summary.json), [figures](experiments/formal/paper-figures/20261107-140110-paper-figures-unified-style-3d5cb2/figures/README.md), [log](logs/other/formal/20261107-140110-paper-figures-unified-style-3d5cb2.20261107-140110-ac574e.launcher.log), [status](logs/other/formal/20261107-140110-paper-figures-unified-style-3d5cb2.20261107-140110-ac574e.status).

### formal: paper-figures `20261107-140256-paper-figures-unified-style-132153`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-140256-paper-figures-unified-style-132153/run.json), [summary](experiments/formal/paper-figures/20261107-140256-paper-figures-unified-style-132153/summary.json), [figures](experiments/formal/paper-figures/20261107-140256-paper-figures-unified-style-132153/figures/README.md), [log](logs/other/formal/20261107-140256-paper-figures-unified-style-132153.20261107-140256-6f200b.launcher.log), [status](logs/other/formal/20261107-140256-paper-figures-unified-style-132153.20261107-140256-6f200b.status).

### formal: paper-figures `20261107-140553-paper-figures-unified-style-02908c`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-140553-paper-figures-unified-style-02908c/run.json), [summary](experiments/formal/paper-figures/20261107-140553-paper-figures-unified-style-02908c/summary.json), [figures](experiments/formal/paper-figures/20261107-140553-paper-figures-unified-style-02908c/figures/README.md), [log](logs/other/formal/20261107-140553-paper-figures-unified-style-02908c.20261107-140553-1d8d66.launcher.log), [status](logs/other/formal/20261107-140553-paper-figures-unified-style-02908c.20261107-140553-1d8d66.status).

### formal: paper-figures `20261107-141130-paper-figures-unified-style-58526b`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-141130-paper-figures-unified-style-58526b/run.json), [summary](experiments/formal/paper-figures/20261107-141130-paper-figures-unified-style-58526b/summary.json), [figures](experiments/formal/paper-figures/20261107-141130-paper-figures-unified-style-58526b/figures/README.md), [log](logs/other/formal/20261107-141130-paper-figures-unified-style-58526b.20261107-141130-f69afc.launcher.log), [status](logs/other/formal/20261107-141130-paper-figures-unified-style-58526b.20261107-141130-f69afc.status).

### debug: paper-build `20261107-142425-paper-draft-preview-f8ae69`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-142425-paper-draft-preview-f8ae69/run.json), [summary](experiments/debug/paper-build/20261107-142425-paper-draft-preview-f8ae69/summary.json), [PDF](experiments/debug/paper-build/20261107-142425-paper-draft-preview-f8ae69/results/draft-preview.pdf), [log](logs/other/debug/20261107-142425-paper-draft-preview-f8ae69.20261107-142426-d09525.launcher.log), [status](logs/other/debug/20261107-142425-paper-draft-preview-f8ae69.20261107-142426-d09525.status).

### debug: paper-build `20261107-143023-paper-draft-preview-5d7fce`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-143023-paper-draft-preview-5d7fce/run.json), [summary](experiments/debug/paper-build/20261107-143023-paper-draft-preview-5d7fce/summary.json), [PDF](experiments/debug/paper-build/20261107-143023-paper-draft-preview-5d7fce/results/draft-preview.pdf), [log](logs/other/debug/20261107-143023-paper-draft-preview-5d7fce.20261107-143024-176a41.launcher.log), [status](logs/other/debug/20261107-143023-paper-draft-preview-5d7fce.20261107-143024-176a41.status).

### formal: paper-figures `20261107-143529-paper-figures-unified-style-cbe6c6`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-143529-paper-figures-unified-style-cbe6c6/run.json), [summary](experiments/formal/paper-figures/20261107-143529-paper-figures-unified-style-cbe6c6/summary.json), [figures](experiments/formal/paper-figures/20261107-143529-paper-figures-unified-style-cbe6c6/figures/README.md), [log](logs/other/formal/20261107-143529-paper-figures-unified-style-cbe6c6.20261107-143529-989c89.launcher.log), [status](logs/other/formal/20261107-143529-paper-figures-unified-style-cbe6c6.20261107-143529-989c89.status).

### debug: paper-build `20261107-143555-paper-draft-preview-51f936`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-143555-paper-draft-preview-51f936/run.json), [summary](experiments/debug/paper-build/20261107-143555-paper-draft-preview-51f936/summary.json), [PDF](experiments/debug/paper-build/20261107-143555-paper-draft-preview-51f936/results/draft-preview.pdf), [log](logs/other/debug/20261107-143555-paper-draft-preview-51f936.20261107-143556-2a4925.launcher.log), [status](logs/other/debug/20261107-143555-paper-draft-preview-51f936.20261107-143556-2a4925.status).

### formal: paper-figures `20261107-143808-paper-figures-unified-style-a4b774`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/run.json), [summary](experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/summary.json), [figures](experiments/formal/paper-figures/20261107-143808-paper-figures-unified-style-a4b774/figures/README.md), [log](logs/other/formal/20261107-143808-paper-figures-unified-style-a4b774.20261107-143808-5fabab.launcher.log), [status](logs/other/formal/20261107-143808-paper-figures-unified-style-a4b774.20261107-143808-5fabab.status).

### debug: paper-build `20261107-143816-paper-draft-preview-135eb4`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261107-143816-paper-draft-preview-135eb4/run.json), [summary](experiments/debug/paper-build/20261107-143816-paper-draft-preview-135eb4/summary.json), [PDF](experiments/debug/paper-build/20261107-143816-paper-draft-preview-135eb4/results/draft-preview.pdf), [log](logs/other/debug/20261107-143816-paper-draft-preview-135eb4.20261107-143817-4b12d3.launcher.log), [status](logs/other/debug/20261107-143816-paper-draft-preview-135eb4.20261107-143817-4b12d3.status).

### debug: agent-sd-method `20261107-145354-screen-copy-sources-347d3d`

Screening (CPU, no model calls): estimated gain of a cross-turn copy branch added to HiViS drafting, and whether ordering past replies by observation-image similarity picks better copy sources than text-only keys. Replies that exactly repeat an earlier reply (agent loops) are reported separately. [run](experiments/debug/agent-sd-method/20261107-145354-screen-copy-sources-347d3d/run.json), [summary](experiments/debug/agent-sd-method/20261107-145354-screen-copy-sources-347d3d/summary.json), [log](logs/profile/debug/20261107-145354-screen-copy-sources-347d3d.20261107-145354-d48b1e.launcher.log), [status](logs/profile/debug/20261107-145354-screen-copy-sources-347d3d.20261107-145354-d48b1e.status).

### debug: agent-sd-method `20261107-145832-screen-generation-memory-0836d6`

Screening (CPU, no model calls) on Gemma 4 12B BALROG with-image replays: estimated gain of a copy branch drawn from the drafter-side generation memory (full past outputs incl. reasoning) for EAGLE-3 and DFlash, and whether an observation-image key retrieves better entries than recency or text keys. [run](experiments/debug/agent-sd-method/20261107-145832-screen-generation-memory-0836d6/run.json), [summary](experiments/debug/agent-sd-method/20261107-145832-screen-generation-memory-0836d6/summary.json), [log](logs/profile/debug/20261107-145832-screen-generation-memory-0836d6.20261107-145832-045f0b.launcher.log), [status](logs/profile/debug/20261107-145832-screen-generation-memory-0836d6.20261107-145832-045f0b.status).

### smoke: agent-sd-method `20261107-150550-context-policy-screen-6a8ce8`

Screening (1 BALROG + 1 Sokoban tasks, late turns): turn-aware drafter context policies versus position-based windows for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261107-150550-context-policy-screen-6a8ce8/run.json), [summary](experiments/smoke/agent-sd-method/20261107-150550-context-policy-screen-6a8ce8/summary.json), [log](logs/profile/smoke/20261107-150550-context-policy-screen-6a8ce8.20261107-150550-cb82dd.launcher.log), [status](logs/profile/smoke/20261107-150550-context-policy-screen-6a8ce8.20261107-150550-cb82dd.status).

### debug: agent-sd-method `20261107-151411-feature-drift-d8aa80`

Feature drift (Sokoban late turns, 48 output-identical pairs): how much do past images shift the target features the HiViS drafter reads, is the shift a shared offset, and does removing it restore teacher-forced drafter top-1 agreement? No decoding; one GPU pair. [run](experiments/debug/agent-sd-method/20261107-151411-feature-drift-d8aa80/run.json), [summary](experiments/debug/agent-sd-method/20261107-151411-feature-drift-d8aa80/summary.json), [log](logs/profile/debug/20261107-151411-feature-drift-d8aa80.20261107-151412-a6b3b5.launcher.log), [status](logs/profile/debug/20261107-151411-feature-drift-d8aa80.20261107-151412-a6b3b5.status).

### debug: agent-sd-method `20261107-160835-context-policy-screen-8bbda4`

Screening (12 BALROG + 12 Sokoban tasks, late turns): turn-aware drafter context policies versus position-based windows for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261107-160835-context-policy-screen-8bbda4/run.json), [summary](experiments/debug/agent-sd-method/20261107-160835-context-policy-screen-8bbda4/summary.json), [log](logs/profile/debug/20261107-160835-context-policy-screen-8bbda4.20261107-160835-b2fc67.launcher.log), [status](logs/profile/debug/20261107-160835-context-policy-screen-8bbda4.20261107-160835-b2fc67.status).

### debug: agent-sd-method `20261107-185705-feature-offset-calibration-080c54`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/debug/agent-sd-method/20261107-185705-feature-offset-calibration-080c54/run.json), [summary](experiments/debug/agent-sd-method/20261107-185705-feature-offset-calibration-080c54/summary.json), [log](logs/profile/debug/20261107-185705-feature-offset-calibration-080c54.20261107-185705-5ec695.launcher.log), [status](logs/profile/debug/20261107-185705-feature-offset-calibration-080c54.20261107-185705-5ec695.status).

### debug: agent-sd-method `20261107-194759-method-screen-offset-7b4e2a`

Method screening (offset variants, 24 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261107-194759-method-screen-offset-7b4e2a/run.json), [summary](experiments/debug/agent-sd-method/20261107-194759-method-screen-offset-7b4e2a/summary.json), [log](logs/profile/debug/20261107-194759-method-screen-offset-7b4e2a.20261107-194759-f8702e.launcher.log), [status](logs/profile/debug/20261107-194759-method-screen-offset-7b4e2a.20261107-194759-f8702e.status).

### debug: agent-sd-method `20261107-194822-rectifier-rank64-852333`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261107-194822-rectifier-rank64-852333/run.json), [summary](experiments/debug/agent-sd-method/20261107-194822-rectifier-rank64-852333/summary.json), [log](logs/train/debug/20261107-194822-rectifier-rank64-852333.20261107-194822-16ce3f.launcher.log), [status](logs/train/debug/20261107-194822-rectifier-rank64-852333.20261107-194822-16ce3f.status).

### smoke: agent-sd-method `20261107-211918-method-screen-rectifier-94d312`

Method screening (rectifier variants, 2 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261107-211918-method-screen-rectifier-94d312/run.json), [summary](experiments/smoke/agent-sd-method/20261107-211918-method-screen-rectifier-94d312/summary.json), [log](logs/profile/smoke/20261107-211918-method-screen-rectifier-94d312.20261107-211918-d0cc0c.launcher.log), [status](logs/profile/smoke/20261107-211918-method-screen-rectifier-94d312.20261107-211918-d0cc0c.status).

### debug: agent-sd-method `20261107-211931-rectifier-rank16-6f0e2c`

Train a rank-16 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261107-211931-rectifier-rank16-6f0e2c/run.json), [summary](experiments/debug/agent-sd-method/20261107-211931-rectifier-rank16-6f0e2c/summary.json), [log](logs/train/debug/20261107-211931-rectifier-rank16-6f0e2c.20261107-211931-4187a0.launcher.log), [status](logs/train/debug/20261107-211931-rectifier-rank16-6f0e2c.20261107-211931-4187a0.status).

### debug: agent-sd-method `20261107-211932-rectifier-rank256-090b2b`

Train a rank-256 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261107-211932-rectifier-rank256-090b2b/run.json), [summary](experiments/debug/agent-sd-method/20261107-211932-rectifier-rank256-090b2b/summary.json), [log](logs/train/debug/20261107-211932-rectifier-rank256-090b2b.20261107-211932-401cae.launcher.log), [status](logs/train/debug/20261107-211932-rectifier-rank256-090b2b.20261107-211932-401cae.status).

### debug: agent-sd-method `20261107-215143-method-screen-rectifier-730e88`

Method screening (rectifier variants, 24 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261107-215143-method-screen-rectifier-730e88/run.json), [summary](experiments/debug/agent-sd-method/20261107-215143-method-screen-rectifier-730e88/summary.json), [log](logs/profile/debug/20261107-215143-method-screen-rectifier-730e88.20261107-215143-5496f8.launcher.log), [status](logs/profile/debug/20261107-215143-method-screen-rectifier-730e88.20261107-215143-5496f8.status).

### formal: agent-sd-method `20261108-012118-method-screen-final-2616c8`

Method screening (final variants, 48 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261108-012118-method-screen-final-2616c8/run.json), [summary](experiments/formal/agent-sd-method/20261108-012118-method-screen-final-2616c8/summary.json), [log](logs/profile/formal/20261108-012118-method-screen-final-2616c8.20261108-012118-683ede.launcher.log), [status](logs/profile/formal/20261108-012118-method-screen-final-2616c8.20261108-012118-683ede.status).

### debug: paper-build `20261108-012348-paper-draft-preview-e0fc3d`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261108-012348-paper-draft-preview-e0fc3d/run.json), [summary](experiments/debug/paper-build/20261108-012348-paper-draft-preview-e0fc3d/summary.json), [PDF](experiments/debug/paper-build/20261108-012348-paper-draft-preview-e0fc3d/results/draft-preview.pdf), [log](logs/other/debug/20261108-012348-paper-draft-preview-e0fc3d.20261108-012348-54804a.launcher.log), [status](logs/other/debug/20261108-012348-paper-draft-preview-e0fc3d.20261108-012348-54804a.status).

### debug: agent-sd-method `20261108-093941-fetch-models-and-gui-data-a3ca3a`

Download Qwen3-VL-8B-Instruct with two community EAGLE-3 drafters and the GUI-Odyssey annotations (pinned revisions, per-file SHA-256) for the extended formal experiments. [run](experiments/debug/agent-sd-method/20261108-093941-fetch-models-and-gui-data-a3ca3a/run.json), [summary](experiments/debug/agent-sd-method/20261108-093941-fetch-models-and-gui-data-a3ca3a/summary.json), [log](logs/data/debug/20261108-093941-fetch-models-and-gui-data-a3ca3a.20261108-093941-565e30.launcher.log), [status](logs/data/debug/20261108-093941-fetch-models-and-gui-data-a3ca3a.20261108-093941-565e30.status).

### debug: agent-sd-method `20261108-094542-blank-image-control-b801ad`

Length-matched control (8 BALROG + 8 Sokoban screening tasks, late turns): split the visual-history feature shift into a content part (past images replaced by same-size gray images, length and positions unchanged) and a length part (gray images versus removed), with drafter top-1 under each condition and the share of each part the rectifier explains. No decoding. [run](experiments/debug/agent-sd-method/20261108-094542-blank-image-control-b801ad/run.json), [summary](experiments/debug/agent-sd-method/20261108-094542-blank-image-control-b801ad/summary.json), [log](logs/profile/debug/20261108-094542-blank-image-control-b801ad.20261108-094542-4f1b09.launcher.log), [status](logs/profile/debug/20261108-094542-blank-image-control-b801ad.20261108-094542-4f1b09.status).

### smoke: agent-sd-method `20261108-095048-method-screen-select-a30061`

Method screening (select variants, 2 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261108-095048-method-screen-select-a30061/run.json), [summary](experiments/smoke/agent-sd-method/20261108-095048-method-screen-select-a30061/summary.json), [log](logs/profile/smoke/20261108-095048-method-screen-select-a30061.20261108-095048-fbcf8b.launcher.log), [status](logs/profile/smoke/20261108-095048-method-screen-select-a30061.20261108-095048-fbcf8b.status).

### debug: agent-sd-method `20261108-103138-fetch-models-and-gui-data-bd95f2`

Download Qwen3-VL-8B-Instruct (ModelScope), two community EAGLE-3 drafters and the GUI-Odyssey annotations (hf-mirror) over parallel direct connections, each file verified against the pinned Hugging Face revision. [run](experiments/debug/agent-sd-method/20261108-103138-fetch-models-and-gui-data-bd95f2/run.json), [summary](experiments/debug/agent-sd-method/20261108-103138-fetch-models-and-gui-data-bd95f2/summary.json), [log](logs/data/debug/20261108-103138-fetch-models-and-gui-data-bd95f2.20261108-103138-7ebb26.launcher.log), [status](logs/data/debug/20261108-103138-fetch-models-and-gui-data-bd95f2.20261108-103138-7ebb26.status).

### debug: agent-sd-method `20261108-104249-method-screen-select-47e6bc`

Method screening (select variants, 24 tasks, late turns): drafter context policy and visual-history feature offset for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261108-104249-method-screen-select-47e6bc/run.json), [summary](experiments/debug/agent-sd-method/20261108-104249-method-screen-select-47e6bc/summary.json), [log](logs/profile/debug/20261108-104249-method-screen-select-47e6bc.20261108-104249-130963.launcher.log), [status](logs/profile/debug/20261108-104249-method-screen-select-47e6bc.20261108-104249-130963.status). State: failed (AR worker CUDA fault, 92 AR requests lost; drafter variants complete). Re-aggregated drafter comparison: [comparison-drafters.json](experiments/debug/agent-sd-method/20261108-104249-method-screen-select-47e6bc/results/comparison-drafters.json); retrieval gave no gain and is dropped.

### smoke: agent-sd-method `20261108-112632-method-screen-qwen3vl-diag-d10142`

Method screening (qwen3vl-diag variants, 2 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261108-112632-method-screen-qwen3vl-diag-d10142/run.json), [summary](experiments/smoke/agent-sd-method/20261108-112632-method-screen-qwen3vl-diag-d10142/summary.json), [log](logs/profile/smoke/20261108-112632-method-screen-qwen3vl-diag-d10142.20261108-112632-9d59d8.launcher.log), [status](logs/profile/smoke/20261108-112632-method-screen-qwen3vl-diag-d10142.20261108-112632-9d59d8.status).

### smoke: agent-sd-method `20261108-114742-method-screen-qwen3vl-diag-c5da41`

Method screening (qwen3vl-diag variants, 2 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261108-114742-method-screen-qwen3vl-diag-c5da41/run.json), [summary](experiments/smoke/agent-sd-method/20261108-114742-method-screen-qwen3vl-diag-c5da41/summary.json), [log](logs/profile/smoke/20261108-114742-method-screen-qwen3vl-diag-c5da41.20261108-114742-b7eaaa.launcher.log), [status](logs/profile/smoke/20261108-114742-method-screen-qwen3vl-diag-c5da41.20261108-114742-b7eaaa.status).

### formal: agent-sd-method `20261108-123901-build-gui-odyssey-90e3f0`

Build frozen long-horizon GUI-Odyssey requests: 60 evaluation and 12 disjoint calibration episodes with at least 30 steps, stratified by category; download only their screenshots. [run](experiments/formal/agent-sd-method/20261108-123901-build-gui-odyssey-90e3f0/run.json), [summary](experiments/formal/agent-sd-method/20261108-123901-build-gui-odyssey-90e3f0/summary.json), [log](logs/data/formal/20261108-123901-build-gui-odyssey-90e3f0.20261108-123901-af7f94.launcher.log), [status](logs/data/formal/20261108-123901-build-gui-odyssey-90e3f0.20261108-123901-af7f94.status).

### formal: agent-sd-method `20261108-125608-rollout-qwen3vl-balrog-b8dd1f`

Closed-loop qwen3vl trajectories on 60 balrog tasks (64 turns at most, BF16 AR, one GPU per lane); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261108-125608-rollout-qwen3vl-balrog-b8dd1f/run.json), [summary](experiments/formal/agent-sd-method/20261108-125608-rollout-qwen3vl-balrog-b8dd1f/summary.json), [log](logs/data/formal/20261108-125608-rollout-qwen3vl-balrog-b8dd1f.20261108-125608-8d4f81.launcher.log), [status](logs/data/formal/20261108-125608-rollout-qwen3vl-balrog-b8dd1f.20261108-125608-8d4f81.status).

### formal: agent-sd-method `20261108-125609-rollout-qwen3vl-sokoban-da0fca`

Completed 2026-11-09 06:29: 60 of 60 episodes reach 64 turns; frozen to [sokoban-qwen3vl](data/sokoban-qwen3vl/20261108-125609-rollout-qwen3vl-sokoban-da0fca/manifest.json). Closed-loop qwen3vl trajectories on 60 sokoban tasks (64 turns at most, BF16 AR, one GPU per lane); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261108-125609-rollout-qwen3vl-sokoban-da0fca/run.json), [summary](experiments/formal/agent-sd-method/20261108-125609-rollout-qwen3vl-sokoban-da0fca/summary.json), [log](logs/data/formal/20261108-125609-rollout-qwen3vl-sokoban-da0fca.20261108-125609-1b183d.launcher.log), [status](logs/data/formal/20261108-125609-rollout-qwen3vl-sokoban-da0fca.20261108-125609-1b183d.status).

### smoke: agent-sd-method `20261108-142930-method-screen-msd-d48aac`

Method screening (msd variants, 2 tasks, late turns): drafter variants for MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261108-142930-method-screen-msd-d48aac/run.json), [summary](experiments/smoke/agent-sd-method/20261108-142930-method-screen-msd-d48aac/summary.json), [log](logs/profile/smoke/20261108-142930-method-screen-msd-d48aac.20261108-142930-e1db33.launcher.log), [status](logs/profile/smoke/20261108-142930-method-screen-msd-d48aac.20261108-142930-e1db33.status).

### smoke: agent-sd-method `20261108-145818-rollout-qwen25-crafter-7cc87e`

Closed-loop qwen25 trajectories on 1 crafter tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/smoke/agent-sd-method/20261108-145818-rollout-qwen25-crafter-7cc87e/run.json), [summary](experiments/smoke/agent-sd-method/20261108-145818-rollout-qwen25-crafter-7cc87e/summary.json), [log](logs/data/smoke/20261108-145818-rollout-qwen25-crafter-7cc87e.20261108-145818-fc95eb.launcher.log), [status](logs/data/smoke/20261108-145818-rollout-qwen25-crafter-7cc87e.20261108-145818-fc95eb.status).

### formal: agent-sd-method `20261108-150752-rollout-qwen25-crafter-d0b9e7`

Closed-loop qwen25 trajectories on 60 crafter tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. Completed: 57 of 60 episodes reach 64 turns, 3 end early on environment failure; frozen to [crafter-qwen25](data/crafter-qwen25/20261108-150752-rollout-qwen25-crafter-d0b9e7/manifest.json). [run](experiments/formal/agent-sd-method/20261108-150752-rollout-qwen25-crafter-d0b9e7/run.json), [summary](experiments/formal/agent-sd-method/20261108-150752-rollout-qwen25-crafter-d0b9e7/summary.json), [log](logs/data/formal/20261108-150752-rollout-qwen25-crafter-d0b9e7.20261108-150752-32504d.launcher.log), [status](logs/data/formal/20261108-150752-rollout-qwen25-crafter-d0b9e7.20261108-150752-32504d.status).

### formal: agent-sd-method `20261108-214924-rollout-qwen3vl-crafter-d1327c`

Closed-loop qwen3vl trajectories on 52 crafter tasks (64 turns at most, BF16 AR, one GPU per lane); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261108-214924-rollout-qwen3vl-crafter-d1327c/run.json), [summary](experiments/formal/agent-sd-method/20261108-214924-rollout-qwen3vl-crafter-d1327c/summary.json), [log](logs/data/formal/20261108-214924-rollout-qwen3vl-crafter-d1327c.20261108-214924-602031.launcher.log), [status](logs/data/formal/20261108-214924-rollout-qwen3vl-crafter-d1327c.20261108-214924-602031.status).

### smoke: agent-sd-method `20261108-233844-feature-offset-calibration-6e59c3`

Calibrate the visual-history feature offset (1 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/smoke/agent-sd-method/20261108-233844-feature-offset-calibration-6e59c3/run.json), [summary](experiments/smoke/agent-sd-method/20261108-233844-feature-offset-calibration-6e59c3/summary.json), [log](logs/profile/smoke/20261108-233844-feature-offset-calibration-6e59c3.20261108-233844-edf0c2.launcher.log), [status](logs/profile/smoke/20261108-233844-feature-offset-calibration-6e59c3.20261108-233844-edf0c2.status).

### formal: agent-sd-method `20261108-234702-feature-offset-calibration-e09f50`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/formal/agent-sd-method/20261108-234702-feature-offset-calibration-e09f50/run.json), [summary](experiments/formal/agent-sd-method/20261108-234702-feature-offset-calibration-e09f50/summary.json), [log](logs/profile/formal/20261108-234702-feature-offset-calibration-e09f50.20261108-234702-d65931.launcher.log), [status](logs/profile/formal/20261108-234702-feature-offset-calibration-e09f50.20261108-234702-d65931.status).

### formal: agent-sd-method `20261109-011735-feature-offset-calibration-efa445`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/formal/agent-sd-method/20261109-011735-feature-offset-calibration-efa445/run.json), [summary](experiments/formal/agent-sd-method/20261109-011735-feature-offset-calibration-efa445/summary.json), [log](logs/profile/formal/20261109-011735-feature-offset-calibration-efa445.20261109-011735-0832e5.launcher.log), [status](logs/profile/formal/20261109-011735-feature-offset-calibration-efa445.20261109-011735-0832e5.status).

### smoke: agent-sd-method `20261109-011809-rectifier-rank64-2b752e`

Failed (NaN bias: one-task benchmarks fell entirely into validation); fixed and rerun as cb6d6f. Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/smoke/agent-sd-method/20261109-011809-rectifier-rank64-2b752e/run.json), [summary](experiments/smoke/agent-sd-method/20261109-011809-rectifier-rank64-2b752e/summary.json), [log](logs/train/smoke/20261109-011809-rectifier-rank64-2b752e.20261109-011809-f6f51c.launcher.log), [status](logs/train/smoke/20261109-011809-rectifier-rank64-2b752e.20261109-011809-f6f51c.status).

### smoke: agent-sd-method `20261109-011940-rectifier-rank64-cb6d6f`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/smoke/agent-sd-method/20261109-011940-rectifier-rank64-cb6d6f/run.json), [summary](experiments/smoke/agent-sd-method/20261109-011940-rectifier-rank64-cb6d6f/summary.json), [log](logs/train/smoke/20261109-011940-rectifier-rank64-cb6d6f.20261109-011940-539eaf.launcher.log), [status](logs/train/smoke/20261109-011940-rectifier-rank64-cb6d6f.20261109-011940-539eaf.status).

### formal: agent-sd-method `20261109-020600-rectifier-rank64-4a8041`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/formal/agent-sd-method/20261109-020600-rectifier-rank64-4a8041/run.json), [summary](experiments/formal/agent-sd-method/20261109-020600-rectifier-rank64-4a8041/summary.json), [log](logs/train/formal/20261109-020600-rectifier-rank64-4a8041.20261109-020600-1a03c9.launcher.log), [status](logs/train/formal/20261109-020600-rectifier-rank64-4a8041.20261109-020600-1a03c9.status).

### smoke: agent-sd-method `20261109-020600-method-screen-final-023d0b`

Failed in prepare before launch: the merged rectifier stores its calibration list as a string, which the runner read as one path; fixed in run_method_screen.py and rerun as 20261109-020639-method-screen-final-533b37. No logs. [run](experiments/smoke/agent-sd-method/20261109-020600-method-screen-final-023d0b/run.json), [summary](experiments/smoke/agent-sd-method/20261109-020600-method-screen-final-023d0b/summary.json).

### smoke: agent-sd-method `20261109-020639-method-screen-final-533b37`

Method screening (final variants, 2 tasks, late turns): drafter variants for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-020639-method-screen-final-533b37/run.json), [summary](experiments/smoke/agent-sd-method/20261109-020639-method-screen-final-533b37/summary.json), [log](logs/profile/smoke/20261109-020639-method-screen-final-533b37.20261109-020639-687626.launcher.log), [status](logs/profile/smoke/20261109-020639-method-screen-final-533b37.20261109-020639-687626.status).

### smoke: agent-sd-method `20261109-030317-method-screen-msd-e8cf80`

Failed on Crafter (requests exceed MSD max_context_tokens=32768); GUI-Odyssey passed; limit raised to 65535 for the agent MSD backend and rerun as 0533b9. Method screening (msd variants, 2 tasks, late turns): drafter variants for MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-030317-method-screen-msd-e8cf80/run.json), [summary](experiments/smoke/agent-sd-method/20261109-030317-method-screen-msd-e8cf80/summary.json), [log](logs/profile/smoke/20261109-030317-method-screen-msd-e8cf80.20261109-030318-2431e5.launcher.log), [status](logs/profile/smoke/20261109-030317-method-screen-msd-e8cf80.20261109-030318-2431e5.status).

### smoke: agent-sd-method `20261109-032235-method-screen-msd-0533b9`

Method screening (msd variants, 2 tasks, late turns): drafter variants for MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-032235-method-screen-msd-0533b9/run.json), [summary](experiments/smoke/agent-sd-method/20261109-032235-method-screen-msd-0533b9/summary.json), [log](logs/profile/smoke/20261109-032235-method-screen-msd-0533b9.20261109-032235-a1616f.launcher.log), [status](logs/profile/smoke/20261109-032235-method-screen-msd-0533b9.20261109-032235-a1616f.status).

### formal: agent-sd-method `20261109-040321-method-screen-final-008813`

**Interrupted by hand** after AR, HiViS, 2k window and most current-turn rows (749/1344, all lossless): the main table moved to whole-trajectory averages and late ablations stay on BALROG/Sokoban. Method screening (final variants, 48 tasks, late turns): drafter variants for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261109-040321-method-screen-final-008813/run.json), [summary](experiments/formal/agent-sd-method/20261109-040321-method-screen-final-008813/summary.json), [log](logs/profile/formal/20261109-040321-method-screen-final-008813.20261109-040321-390e0d.launcher.log), [status](logs/profile/formal/20261109-040321-method-screen-final-008813.20261109-040321-390e0d.status).

### smoke: agent-sd-method `20261109-100407-feature-offset-calibration-qwen3vl-6556e2`

Calibrate the visual-history feature offset (1 held-out tasks per benchmark, turns spread over the trajectory): mean EAGLE-3 drafter input feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. Model: Qwen3-VL-8B. [run](experiments/smoke/agent-sd-method/20261109-100407-feature-offset-calibration-qwen3vl-6556e2/run.json), [summary](experiments/smoke/agent-sd-method/20261109-100407-feature-offset-calibration-qwen3vl-6556e2/summary.json), [log](logs/profile/smoke/20261109-100407-feature-offset-calibration-qwen3vl-6556e2.20261109-100407-940e77.launcher.log), [status](logs/profile/smoke/20261109-100407-feature-offset-calibration-qwen3vl-6556e2.20261109-100407-940e77.status).

### formal: agent-sd-method `20261109-101817-feature-offset-calibration-qwen3vl-7c137d`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean EAGLE-3 drafter input feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. Model: Qwen3-VL-8B. [run](experiments/formal/agent-sd-method/20261109-101817-feature-offset-calibration-qwen3vl-7c137d/run.json), [summary](experiments/formal/agent-sd-method/20261109-101817-feature-offset-calibration-qwen3vl-7c137d/summary.json), [log](logs/profile/formal/20261109-101817-feature-offset-calibration-qwen3vl-7c137d.20261109-101817-a22da5.launcher.log), [status](logs/profile/formal/20261109-101817-feature-offset-calibration-qwen3vl-7c137d.20261109-101817-a22da5.status).

### smoke: agent-sd-method `20261109-101824-rectifier-rank64-6f4678`

Failed (empty validation split with one task per benchmark); fixed and rerun as 8c3228. Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/smoke/agent-sd-method/20261109-101824-rectifier-rank64-6f4678/run.json), [summary](experiments/smoke/agent-sd-method/20261109-101824-rectifier-rank64-6f4678/summary.json), [log](logs/train/smoke/20261109-101824-rectifier-rank64-6f4678.20261109-101824-7c29a6.launcher.log), [status](logs/train/smoke/20261109-101824-rectifier-rank64-6f4678.20261109-101824-7c29a6.status).

### smoke: agent-sd-method `20261109-101851-rectifier-rank64-8c3228`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/smoke/agent-sd-method/20261109-101851-rectifier-rank64-8c3228/run.json), [summary](experiments/smoke/agent-sd-method/20261109-101851-rectifier-rank64-8c3228/summary.json), [log](logs/train/smoke/20261109-101851-rectifier-rank64-8c3228.20261109-101851-9eec4d.launcher.log), [status](logs/train/smoke/20261109-101851-rectifier-rank64-8c3228.20261109-101851-9eec4d.status).

### formal: agent-sd-method `20261109-122549-rectifier-rank64-0f2e8b`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/formal/agent-sd-method/20261109-122549-rectifier-rank64-0f2e8b/run.json), [summary](experiments/formal/agent-sd-method/20261109-122549-rectifier-rank64-0f2e8b/summary.json), [log](logs/train/formal/20261109-122549-rectifier-rank64-0f2e8b.20261109-122549-929775.launcher.log), [status](logs/train/formal/20261109-122549-rectifier-rank64-0f2e8b.20261109-122549-929775.status).

### smoke: agent-sd-method `20261109-122738-method-screen-qwen3vl-method-ef2182`

Interrupted by hand: Sokoban requests failed with KeyError game (manifest without game field); fixed and rerun as 697238. Method screening (qwen3vl-method variants, 4 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-122738-method-screen-qwen3vl-method-ef2182/run.json), [summary](experiments/smoke/agent-sd-method/20261109-122738-method-screen-qwen3vl-method-ef2182/summary.json), [log](logs/profile/smoke/20261109-122738-method-screen-qwen3vl-method-ef2182.20261109-122738-59f5d7.launcher.log), [status](logs/profile/smoke/20261109-122738-method-screen-qwen3vl-method-ef2182.20261109-122738-59f5d7.status).

### debug: agent-sd-method `20261109-122750-rectifier-rank64-steps12000-971271`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261109-122750-rectifier-rank64-steps12000-971271/run.json), [summary](experiments/debug/agent-sd-method/20261109-122750-rectifier-rank64-steps12000-971271/summary.json), [log](logs/train/debug/20261109-122750-rectifier-rank64-steps12000-971271.20261109-122750-e56e12.launcher.log), [status](logs/train/debug/20261109-122750-rectifier-rank64-steps12000-971271.20261109-122750-e56e12.status).

### debug: agent-sd-method `20261109-122751-rectifier-rank256-5c03e6`

Train a rank-256 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261109-122751-rectifier-rank256-5c03e6/run.json), [summary](experiments/debug/agent-sd-method/20261109-122751-rectifier-rank256-5c03e6/summary.json), [log](logs/train/debug/20261109-122751-rectifier-rank256-5c03e6.20261109-122751-3f18d5.launcher.log), [status](logs/train/debug/20261109-122751-rectifier-rank256-5c03e6.20261109-122751-3f18d5.status).

### debug: agent-sd-method `20261109-122752-rectifier-rank256-steps12000-b6f427`

Train a rank-256 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261109-122752-rectifier-rank256-steps12000-b6f427/run.json), [summary](experiments/debug/agent-sd-method/20261109-122752-rectifier-rank256-steps12000-b6f427/summary.json), [log](logs/train/debug/20261109-122752-rectifier-rank256-steps12000-b6f427.20261109-122752-fed923.launcher.log), [status](logs/train/debug/20261109-122752-rectifier-rank256-steps12000-b6f427.20261109-122752-fed923.status).

### debug: agent-sd-method `20261109-122754-rectifier-rank1024-steps12000-4740c9`

Train a rank-1024 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/debug/agent-sd-method/20261109-122754-rectifier-rank1024-steps12000-4740c9/run.json), [summary](experiments/debug/agent-sd-method/20261109-122754-rectifier-rank1024-steps12000-4740c9/summary.json), [log](logs/train/debug/20261109-122754-rectifier-rank1024-steps12000-4740c9.20261109-122754-4cc214.launcher.log), [status](logs/train/debug/20261109-122754-rectifier-rank1024-steps12000-4740c9.20261109-122754-4cc214.status).

### smoke: agent-sd-method `20261109-124756-method-screen-qwen3vl-method-697238`

Method screening (qwen3vl-method variants, 4 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-124756-method-screen-qwen3vl-method-697238/run.json), [summary](experiments/smoke/agent-sd-method/20261109-124756-method-screen-qwen3vl-method-697238/summary.json), [log](logs/profile/smoke/20261109-124756-method-screen-qwen3vl-method-697238.20261109-124756-a12414.launcher.log), [status](logs/profile/smoke/20261109-124756-method-screen-qwen3vl-method-697238.20261109-124756-a12414.status).

### debug: agent-sd-method `20261109-134720-method-screen-qwen3vl-context-634f13`

Method screening (qwen3vl-context variants, 16 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261109-134720-method-screen-qwen3vl-context-634f13/run.json), [summary](experiments/debug/agent-sd-method/20261109-134720-method-screen-qwen3vl-context-634f13/summary.json), [log](logs/profile/debug/20261109-134720-method-screen-qwen3vl-context-634f13.20261109-134720-6e25eb.launcher.log), [status](logs/profile/debug/20261109-134720-method-screen-qwen3vl-context-634f13.20261109-134720-6e25eb.status).

### debug: agent-sd-method `20261109-142454-method-screen-qwen3vl-drafters-9d585d`

Method screening (qwen3vl-drafters variants, 12 tasks, early turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261109-142454-method-screen-qwen3vl-drafters-9d585d/run.json), [summary](experiments/debug/agent-sd-method/20261109-142454-method-screen-qwen3vl-drafters-9d585d/summary.json), [log](logs/profile/debug/20261109-142454-method-screen-qwen3vl-drafters-9d585d.20261109-142454-791529.launcher.log), [status](logs/profile/debug/20261109-142454-method-screen-qwen3vl-drafters-9d585d.20261109-142454-791529.status).

### debug: agent-sd-method `20261109-144139-method-screen-qwen3vl-drafters-9e55b3`

Method screening (qwen3vl-drafters variants, 12 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261109-144139-method-screen-qwen3vl-drafters-9e55b3/run.json), [summary](experiments/debug/agent-sd-method/20261109-144139-method-screen-qwen3vl-drafters-9e55b3/summary.json), [log](logs/profile/debug/20261109-144139-method-screen-qwen3vl-drafters-9e55b3.20261109-144139-33fff0.launcher.log), [status](logs/profile/debug/20261109-144139-method-screen-qwen3vl-drafters-9e55b3.20261109-144139-33fff0.status).

### debug: agent-sd-method `20261109-151500-pld-offline-8cdf04`

Exact CPU simulation of prompt-lookup decoding (PLD) on requests with a recorded AR output: accepted length, and timing bounds from the AR and HiViS rows of the same run. [run](experiments/debug/agent-sd-method/20261109-151500-pld-offline-8cdf04/run.json), [summary](experiments/debug/agent-sd-method/20261109-151500-pld-offline-8cdf04/summary.json), [log](logs/profile/debug/20261109-151500-pld-offline-8cdf04.20261109-151500-6b221d.launcher.log), [status](logs/profile/debug/20261109-151500-pld-offline-8cdf04.20261109-151500-6b221d.status).

### debug: agent-sd-method `20261109-151511-pld-offline-3eeb48`

Exact CPU simulation of prompt-lookup decoding (PLD) on requests with a recorded AR output: accepted length, and timing bounds from the AR and HiViS rows of the same run. [run](experiments/debug/agent-sd-method/20261109-151511-pld-offline-3eeb48/run.json), [summary](experiments/debug/agent-sd-method/20261109-151511-pld-offline-3eeb48/summary.json), [log](logs/profile/debug/20261109-151511-pld-offline-3eeb48.20261109-151511-ab5a56.launcher.log), [status](logs/profile/debug/20261109-151511-pld-offline-3eeb48.20261109-151511-ab5a56.status).

### smoke: agent-sd-method `20261109-154513-method-screen-main-c60ca9`

Method screening (main variants, 4 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-154513-method-screen-main-c60ca9/run.json), [summary](experiments/smoke/agent-sd-method/20261109-154513-method-screen-main-c60ca9/summary.json), [log](logs/profile/smoke/20261109-154513-method-screen-main-c60ca9.20261109-154513-fef679.launcher.log), [status](logs/profile/smoke/20261109-154513-method-screen-main-c60ca9.20261109-154513-fef679.status).

### formal: agent-sd-method `20261109-161124-method-screen-main-13008f`

Method screening (main variants, 48 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261109-161124-method-screen-main-13008f/run.json), [summary](experiments/formal/agent-sd-method/20261109-161124-method-screen-main-13008f/summary.json), [log](logs/profile/formal/20261109-161124-method-screen-main-13008f.20261109-161124-000fc4.launcher.log), [status](logs/profile/formal/20261109-161124-method-screen-main-13008f.20261109-161124-000fc4.status).

### smoke: agent-sd-method `20261109-163300-method-screen-q25-drafters-ecab2f`

Method screening (q25-drafters variants, 2 tasks, late turns): drafter variants for EAGLE-3 next to HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-163300-method-screen-q25-drafters-ecab2f/run.json), [summary](experiments/smoke/agent-sd-method/20261109-163300-method-screen-q25-drafters-ecab2f/summary.json), [log](logs/profile/smoke/20261109-163300-method-screen-q25-drafters-ecab2f.20261109-163300-8354b2.launcher.log), [status](logs/profile/smoke/20261109-163300-method-screen-q25-drafters-ecab2f.20261109-163300-8354b2.status).

### debug: agent-sd-method `20261109-165412-method-screen-q25-drafters-c38e0b`

Method screening (q25-drafters variants, 16 tasks, late turns): drafter variants for EAGLE-3 next to HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261109-165412-method-screen-q25-drafters-c38e0b/run.json), [summary](experiments/debug/agent-sd-method/20261109-165412-method-screen-q25-drafters-c38e0b/summary.json), [log](logs/profile/debug/20261109-165412-method-screen-q25-drafters-c38e0b.20261109-165412-f3bfe5.launcher.log), [status](logs/profile/debug/20261109-165412-method-screen-q25-drafters-c38e0b.20261109-165412-f3bfe5.status).

### debug: agent-sd-method `20261109-172653-method-screen-qwen3vl-mnn-method-947c05`

Method screening (qwen3vl-mnn-method variants, 12 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261109-172653-method-screen-qwen3vl-mnn-method-947c05/run.json), [summary](experiments/debug/agent-sd-method/20261109-172653-method-screen-qwen3vl-mnn-method-947c05/summary.json), [log](logs/profile/debug/20261109-172653-method-screen-qwen3vl-mnn-method-947c05.20261109-172653-8ff56d.launcher.log), [status](logs/profile/debug/20261109-172653-method-screen-qwen3vl-mnn-method-947c05.20261109-172653-8ff56d.status).

### smoke: agent-sd-method `20261109-192912-method-screen-q25-drafters-b349f2`

Method screening (q25-drafters variants, 1 tasks, early turns): drafter variants for EAGLE-3 next to HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261109-192912-method-screen-q25-drafters-b349f2/run.json), [summary](experiments/smoke/agent-sd-method/20261109-192912-method-screen-q25-drafters-b349f2/summary.json), [log](logs/profile/smoke/20261109-192912-method-screen-q25-drafters-b349f2.20261109-192912-0c7082.launcher.log), [status](logs/profile/smoke/20261109-192912-method-screen-q25-drafters-b349f2.20261109-192912-0c7082.status).

### formal: agent-sd-method `20261109-193345-method-screen-main-fee0a7`

Method screening (main variants, 48 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261109-193345-method-screen-main-fee0a7/run.json), [summary](experiments/formal/agent-sd-method/20261109-193345-method-screen-main-fee0a7/summary.json), [log](logs/profile/formal/20261109-193345-method-screen-main-fee0a7.20261109-193345-d3927e.launcher.log), [status](logs/profile/formal/20261109-193345-method-screen-main-fee0a7.20261109-193345-d3927e.status).

### debug: agent-sd-method `20261109-193744-eagle3-reference-check-0023a6`

Does MMSpec's own EAGLE-3 pipeline reach a normal accepted length with the Cloudriver Qwen2.5-VL checkpoint on MMSpec-style single-image prompts? Separates a checkpoint problem from a fault in our agent backend. [run](experiments/debug/agent-sd-method/20261109-193744-eagle3-reference-check-0023a6/run.json), [summary](experiments/debug/agent-sd-method/20261109-193744-eagle3-reference-check-0023a6/summary.json), [log](logs/profile/debug/20261109-193744-eagle3-reference-check-0023a6.20261109-193744-516b80.launcher.log), [status](logs/profile/debug/20261109-193744-eagle3-reference-check-0023a6.20261109-193744-516b80.status).

### debug: agent-sd-method `20261109-193946-eagle3-reference-check-f9b3a9`

Does MMSpec's own EAGLE-3 pipeline reach a normal accepted length with the Cloudriver Qwen2.5-VL checkpoint on MMSpec-style single-image prompts? Separates a checkpoint problem from a fault in our agent backend. [run](experiments/debug/agent-sd-method/20261109-193946-eagle3-reference-check-f9b3a9/run.json), [summary](experiments/debug/agent-sd-method/20261109-193946-eagle3-reference-check-f9b3a9/summary.json), [log](logs/profile/debug/20261109-193946-eagle3-reference-check-f9b3a9.20261109-193946-d7ddc9.launcher.log), [status](logs/profile/debug/20261109-193946-eagle3-reference-check-f9b3a9.20261109-193946-d7ddc9.status).

### debug: agent-sd-method `20261110-125436-method-screen-final-c36b9c`

**已中断（2026-11-10 13:52，239/672 行）**：用户决定以 OSWorld-Verified 回放替换 GUI-Odyssey，本诊断不再影响决策，GPU 让给 OSWorld 烟测；部分结果保留，状态文件中的 exit_code=0 是 launcher 在会话被终止后写入的，以 summary.json 为准。Method screening (final variants, 12 tasks, trajectory turns): drafter variants for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261110-125436-method-screen-final-c36b9c/run.json), [summary](experiments/debug/agent-sd-method/20261110-125436-method-screen-final-c36b9c/summary.json), [log](logs/profile/debug/20261110-125436-method-screen-final-c36b9c.20261110-125436-204271.launcher.log), [status](logs/profile/debug/20261110-125436-method-screen-final-c36b9c.20261110-125436-204271.status).

### smoke: agent-sd-method `20261110-133453-build-osworld-e9034e`

Select 4 evaluation and 0 calibration OSWorld-Verified trajectories (at least 45 recorded steps, first 50 used) and fetch their screenshots for offline replay. [run](experiments/smoke/agent-sd-method/20261110-133453-build-osworld-e9034e/run.json), [summary](experiments/smoke/agent-sd-method/20261110-133453-build-osworld-e9034e/summary.json), [log](logs/data/smoke/20261110-133453-build-osworld-e9034e.20261110-133453-8e3f2f.launcher.log), [status](logs/data/smoke/20261110-133453-build-osworld-e9034e.20261110-133453-8e3f2f.status).

### smoke: agent-sd-method `20261110-135255-rollout-qwen25-osworld-a03594`

Replayed (recorded OSWorld-Verified screenshots, own replies) qwen25 trajectories on 4 osworld tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/smoke/agent-sd-method/20261110-135255-rollout-qwen25-osworld-a03594/run.json), [summary](experiments/smoke/agent-sd-method/20261110-135255-rollout-qwen25-osworld-a03594/summary.json), [log](logs/data/smoke/20261110-135255-rollout-qwen25-osworld-a03594.20261110-135255-c91f60.launcher.log), [status](logs/data/smoke/20261110-135255-rollout-qwen25-osworld-a03594.20261110-135255-c91f60.status).

### formal: agent-sd-method `20261110-142325-trajectory-summary-24e76a`

Whole-trajectory main table and per-turn curve across runs: 20261109-161124-method-screen-main-13008f, 20261109-193345-method-screen-main-fee0a7 [run](experiments/formal/agent-sd-method/20261110-142325-trajectory-summary-24e76a/run.json), [summary](experiments/formal/agent-sd-method/20261110-142325-trajectory-summary-24e76a/summary.json), [log](logs/eval/formal/20261110-142325-trajectory-summary-24e76a.20261110-142325-02e26e.launcher.log), [status](logs/eval/formal/20261110-142325-trajectory-summary-24e76a.20261110-142325-02e26e.status).

### formal: agent-sd-method `20261110-142439-build-osworld-dfb607`

Select 36 evaluation and 12 calibration OSWorld-Verified trajectories (at least 45 recorded steps, first 50 used) and fetch their screenshots for offline replay. [run](experiments/formal/agent-sd-method/20261110-142439-build-osworld-dfb607/run.json), [summary](experiments/formal/agent-sd-method/20261110-142439-build-osworld-dfb607/summary.json), [log](logs/data/formal/20261110-142439-build-osworld-dfb607.20261110-142439-4fbb1b.launcher.log), [status](logs/data/formal/20261110-142439-build-osworld-dfb607.20261110-142439-4fbb1b.status).

### formal: agent-sd-method `20261110-153128-rollout-qwen25-osworld-cd4c2e`

Replayed (recorded OSWorld-Verified screenshots, own replies) qwen25 trajectories on 36 osworld tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261110-153128-rollout-qwen25-osworld-cd4c2e/run.json), [summary](experiments/formal/agent-sd-method/20261110-153128-rollout-qwen25-osworld-cd4c2e/summary.json), [log](logs/data/formal/20261110-153128-rollout-qwen25-osworld-cd4c2e.20261110-153128-679124.launcher.log), [status](logs/data/formal/20261110-153128-rollout-qwen25-osworld-cd4c2e.20261110-153128-679124.status).

### smoke: agent-sd-method `20261110-154049-method-screen-main-ce99f3`

**ReTurn 两个变体共 64 行失败**：正式校正器 4a8041 没有 osworld 的分基准参数（后端 `benchmark_key` 不认识 osworld）；AR、HiViS、MSD 的 96 行完整且无损，HiViS 加速随轮次从 2.13× 降到 1.24×，满足“后期明显退化”的判定。适配校正器后由新的烟测补测。Method screening (main variants, 4 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261110-154049-method-screen-main-ce99f3/run.json), [summary](experiments/smoke/agent-sd-method/20261110-154049-method-screen-main-ce99f3/summary.json), [log](logs/profile/smoke/20261110-154049-method-screen-main-ce99f3.20261110-154049-55b05b.launcher.log), [status](logs/profile/smoke/20261110-154049-method-screen-main-ce99f3.20261110-154049-55b05b.status).

### debug: agent-sd-method `20261110-175244-feature-offset-calibration-f9db38`

Calibrate the visual-history feature offset (4 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/debug/agent-sd-method/20261110-175244-feature-offset-calibration-f9db38/run.json), [summary](experiments/debug/agent-sd-method/20261110-175244-feature-offset-calibration-f9db38/summary.json), [log](logs/profile/debug/20261110-175244-feature-offset-calibration-f9db38.20261110-175244-0e42af.launcher.log), [status](logs/profile/debug/20261110-175244-feature-offset-calibration-f9db38.20261110-175244-0e42af.status).

### debug: agent-sd-method `20261110-181544-rectifier-adapt-92c3a5`

Adapt the formal rectifier to new benchmarks: shared low-rank map fixed, per-benchmark log-image scale and bias fitted by least squares on calibration pairs; base benchmarks unchanged. [run](experiments/debug/agent-sd-method/20261110-181544-rectifier-adapt-92c3a5/run.json), [summary](experiments/debug/agent-sd-method/20261110-181544-rectifier-adapt-92c3a5/summary.json), [log](logs/train/debug/20261110-181544-rectifier-adapt-92c3a5.20261110-181544-f68ac0.launcher.log), [status](logs/train/debug/20261110-181544-rectifier-adapt-92c3a5.20261110-181544-f68ac0.status).

### smoke: agent-sd-method `20261110-181654-method-screen-rectifier-02f3ea`

Method screening (rectifier variants, 4 tasks, trajectory turns): drafter variants for HiViS on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261110-181654-method-screen-rectifier-02f3ea/run.json), [summary](experiments/smoke/agent-sd-method/20261110-181654-method-screen-rectifier-02f3ea/summary.json), [log](logs/profile/smoke/20261110-181654-method-screen-rectifier-02f3ea.20261110-181654-304826.launcher.log), [status](logs/profile/smoke/20261110-181654-method-screen-rectifier-02f3ea.20261110-181654-304826.status).

### smoke: agent-sd-method `20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7`

Calibrate the visual-history feature offset (1 held-out tasks per benchmark, turns spread over the trajectory): mean EAGLE-3 drafter input feature (after the drafter fc) difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. Model: Qwen3-VL-8B, drafter mnn. [run](experiments/smoke/agent-sd-method/20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7/run.json), [summary](experiments/smoke/agent-sd-method/20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7/summary.json), [log](logs/profile/smoke/20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7.20261111-015953-f7a6fa.launcher.log), [status](logs/profile/smoke/20261111-015953-feature-offset-calibration-qwen3vl-mnn-ce7df7.20261111-015953-f7a6fa.status).

### formal: agent-sd-method `20261111-020008-feature-offset-calibration-8cad5b`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean last-layer feature difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. [run](experiments/formal/agent-sd-method/20261111-020008-feature-offset-calibration-8cad5b/run.json), [summary](experiments/formal/agent-sd-method/20261111-020008-feature-offset-calibration-8cad5b/summary.json), [log](logs/profile/formal/20261111-020008-feature-offset-calibration-8cad5b.20261111-020008-fc8120.launcher.log), [status](logs/profile/formal/20261111-020008-feature-offset-calibration-8cad5b.20261111-020008-fc8120.status).

### formal: agent-sd-method `20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39`

Calibrate the visual-history feature offset (12 held-out tasks per benchmark, turns spread over the trajectory): mean EAGLE-3 drafter input feature (after the drafter fc) difference between full-history and past-images-removed requests at output positions, fitted as one direction per benchmark with a log(1 + past images) scale. Model: Qwen3-VL-8B, drafter mnn. [run](experiments/formal/agent-sd-method/20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39/run.json), [summary](experiments/formal/agent-sd-method/20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39/summary.json), [log](logs/profile/formal/20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39.20261111-020955-e46a7a.launcher.log), [status](logs/profile/formal/20261111-020955-feature-offset-calibration-qwen3vl-mnn-f9cb39.20261111-020955-e46a7a.status).

### formal: agent-sd-method `20261111-030608-rectifier-adapt-68f179`

Adapt the formal rectifier to new benchmarks: shared low-rank map fixed, per-benchmark log-image scale and bias fitted by least squares on calibration pairs; base benchmarks unchanged. [run](experiments/formal/agent-sd-method/20261111-030608-rectifier-adapt-68f179/run.json), [summary](experiments/formal/agent-sd-method/20261111-030608-rectifier-adapt-68f179/summary.json), [log](logs/train/formal/20261111-030608-rectifier-adapt-68f179.20261111-030608-15b62e.launcher.log), [status](logs/train/formal/20261111-030608-rectifier-adapt-68f179.20261111-030608-15b62e.status).

### formal: agent-sd-method `20261111-035357-rectifier-rank64-7b2d8c`

Train a rank-64 visual-history rectifier on calibration feature pairs (full history versus past images removed), split by task; compare explained shift energy with the constant-offset baseline. [run](experiments/formal/agent-sd-method/20261111-035357-rectifier-rank64-7b2d8c/run.json), [summary](experiments/formal/agent-sd-method/20261111-035357-rectifier-rank64-7b2d8c/summary.json), [log](logs/train/formal/20261111-035357-rectifier-rank64-7b2d8c.20261111-035357-8d8ec8.launcher.log), [status](logs/train/formal/20261111-035357-rectifier-rank64-7b2d8c.20261111-035357-8d8ec8.status).

### debug: agent-sd-method `20261111-035558-method-screen-qwen3vl-mnn-method-f55f56`

Method screening (qwen3vl-mnn-method variants, 12 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261111-035558-method-screen-qwen3vl-mnn-method-f55f56/run.json), [summary](experiments/debug/agent-sd-method/20261111-035558-method-screen-qwen3vl-mnn-method-f55f56/summary.json), [log](logs/profile/debug/20261111-035558-method-screen-qwen3vl-mnn-method-f55f56.20261111-035558-b9b50b.launcher.log), [status](logs/profile/debug/20261111-035558-method-screen-qwen3vl-mnn-method-f55f56.20261111-035558-b9b50b.status).

### formal: agent-sd-method `20261111-070013-method-screen-main-e563fa`

Method screening (main variants, 23 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261111-070013-method-screen-main-e563fa/run.json), [summary](experiments/formal/agent-sd-method/20261111-070013-method-screen-main-e563fa/summary.json), [log](logs/profile/formal/20261111-070013-method-screen-main-e563fa.20261111-070013-ef1183.launcher.log), [status](logs/profile/formal/20261111-070013-method-screen-main-e563fa.20261111-070013-ef1183.status).

**2026-11-11 10:01 人工中止**：方法变体的草稿上下文是掩码而非裁剪（[问题解答](../docs/research/issue-diagnosis.md) 2.5 节），停止本运行。410/920 行完成，0 失败；状态文件的 exit_code=0 是挂断后写入的，不代表完成。ar、hivis、msd 行有效并被 35cc10 复用，recent2_rectifier 行作废、保留不删，见 summary.json 的 interruption 字段。

### debug: agent-sd-method `20261111-092334-issue-diagnosis-33bef7`

CPU diagnosis of the open issues in docs/research/progress-and-issues.md: drafting and verification cost by context length with projected speedups for a cropped drafter context, cropped-versus-masked equivalence, rectifier retraining on saved calibration pairs (OSWorld), and draft vocabulary coverage of the Qwen3-VL EAGLE-3 heads. [run](experiments/debug/agent-sd-method/20261111-092334-issue-diagnosis-33bef7/run.json), [summary](experiments/debug/agent-sd-method/20261111-092334-issue-diagnosis-33bef7/summary.json), [log](logs/profile/debug/20261111-092334-issue-diagnosis-33bef7.20261111-092334-5fe994.launcher.log), [status](logs/profile/debug/20261111-092334-issue-diagnosis-33bef7.20261111-092334-5fe994.status).

结果（2026-11-11 09:27 完成，退出码 0，四项核对均已写出）：裁剪与掩码的草稿树相同，但这项核对的裁剪写法有错位缺陷，树相同是巧合，已在问题解答 2.5 节更正；结论与方案见 [问题解答](../docs/research/issue-diagnosis.md)，原始结果在 [results/](experiments/debug/agent-sd-method/20261111-092334-issue-diagnosis-33bef7/results/README.md)。

### formal: agent-sd-method `20261111-100252-method-screen-main-baselines-35cc10`

Method screening (main-baselines variants, 23 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261111-100252-method-screen-main-baselines-35cc10/run.json), [summary](experiments/formal/agent-sd-method/20261111-100252-method-screen-main-baselines-35cc10/summary.json), [log](logs/profile/formal/20261111-100252-method-screen-main-baselines-35cc10.20261111-100252-cd1efd.launcher.log), [status](logs/profile/formal/20261111-100252-method-screen-main-baselines-35cc10.20261111-100252-cd1efd.status).

用途：主表的三个基线（AR、原版 HiViS、原版 MSD）单独测完，供裁剪版主表复用；复用 e563fa 的 315 行（同请求、同 worker 配置、同执行代码、同 GPU 对），补测 237 行。

结果（2026-11-11 12:34 完成，退出码 0，552/552，0 失败，HiViS 与 MSD 各 184 条与 AR 逐字一致）：OSWorld 整轨迹加权，HiViS 接受长度 2.74、解码加速 1.43×，MSD 2.01、1.13×；平均输入约 1.6 万 token。

### smoke: agent-sd-method `20261111-101847-rectifier-headroom-qwen25-983da6`

Rectifier headroom on qwen25: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/smoke/agent-sd-method/20261111-101847-rectifier-headroom-qwen25-983da6/run.json), [summary](experiments/smoke/agent-sd-method/20261111-101847-rectifier-headroom-qwen25-983da6/summary.json), [log](logs/profile/smoke/20261111-101847-rectifier-headroom-qwen25-983da6.20261111-101847-06d8ce.launcher.log), [status](logs/profile/smoke/20261111-101847-rectifier-headroom-qwen25-983da6.20261111-101847-06d8ce.status).

结果：失败（退出码 1），13/21 项后单卡 46 GB 显存不足，原因是上一次预填充的目标 KV 缓存未释放就开始下一次。已改为每次取特征后释放缓存、单卡时预填充分块 256，重跑为 36659f。

### smoke: agent-sd-method `20261111-103300-rectifier-headroom-qwen25-36659f`

Rectifier headroom on qwen25: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/smoke/agent-sd-method/20261111-103300-rectifier-headroom-qwen25-36659f/run.json), [summary](experiments/smoke/agent-sd-method/20261111-103300-rectifier-headroom-qwen25-36659f/summary.json), [log](logs/profile/smoke/20261111-103300-rectifier-headroom-qwen25-36659f.20261111-103300-787f43.launcher.log), [status](logs/profile/smoke/20261111-103300-rectifier-headroom-qwen25-36659f.20261111-103300-787f43.status).

结果：通过（退出码 0，21 项，每基准 1 个留出任务）。流程与输出正常；发现校正器提升可超过灰图条件，灰图差距不是其上限，debug 运行 fbdaf6（已于 11-11 清理删除）加入条件 B（去掉历史图像，即校正器的训练目标）。

### debug: agent-sd-method `20261111-114546-rectifier-headroom-qwen25-521828`

Rectifier headroom on qwen25: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/debug/agent-sd-method/20261111-114546-rectifier-headroom-qwen25-521828/run.json), [summary](experiments/debug/agent-sd-method/20261111-114546-rectifier-headroom-qwen25-521828/summary.json), [log](logs/profile/debug/20261111-114546-rectifier-headroom-qwen25-521828.20261111-114546-701ce6.launcher.log), [status](logs/profile/debug/20261111-114546-rectifier-headroom-qwen25-521828.20261111-114546-701ce6.status).

结果（2026-11-11 13:05 完成，退出码 0，63 项）：最近 2 轮上下文下校正器提升 OSWorld +0.8、BALROG +1.4、Sokoban +1.0、Crafter +1.6 个 top-1 点，按预定规则 OSWorld 关闭、游戏保留；灰图与真实图像差距均不到 1 点。详见[问题解答 3.5 节](../docs/research/issue-diagnosis.md)。

### smoke: agent-sd-method `20261111-121740-method-screen-crop-check-6d0836`

Method screening (crop-check variants, 2 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261111-121740-method-screen-crop-check-6d0836/run.json), [summary](experiments/smoke/agent-sd-method/20261111-121740-method-screen-crop-check-6d0836/summary.json), [log](logs/profile/smoke/20261111-121740-method-screen-crop-check-6d0836.20261111-121740-fd5b89.launcher.log), [status](logs/profile/smoke/20261111-121740-method-screen-crop-check-6d0836.20261111-121740-fd5b89.status).

### debug: agent-sd-method `20261111-122641-method-screen-crop-check-6da7bb`

Method screening (crop-check variants, 6 tasks, late turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261111-122641-method-screen-crop-check-6da7bb/run.json), [summary](experiments/debug/agent-sd-method/20261111-122641-method-screen-crop-check-6da7bb/summary.json), [log](logs/profile/debug/20261111-122641-method-screen-crop-check-6da7bb.20261111-122641-de6456.launcher.log), [status](logs/profile/debug/20261111-122641-method-screen-crop-check-6da7bb.20261111-122641-de6456.status).

结果（2026-11-11 14:20 完成，退出码 0，120 行，0 失败）：通过。四个变体各 24 条与 AR 逐 token 一致；裁剪与掩码接受长度完全相同，每周期草稿耗时由 103–318 ms 降到 46–53 ms，HiViS 解码加速 BALROG 1.92× → 2.35×、Crafter 1.50× → 2.18×。详见[问题解答 2.5 节](../docs/research/issue-diagnosis.md)。

### smoke: agent-sd-method `20261111-123542-rectifier-headroom-qwen3vl-35559a`

Rectifier headroom on qwen3vl: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/smoke/agent-sd-method/20261111-123542-rectifier-headroom-qwen3vl-35559a/run.json), [summary](experiments/smoke/agent-sd-method/20261111-123542-rectifier-headroom-qwen3vl-35559a/summary.json), [log](logs/profile/smoke/20261111-123542-rectifier-headroom-qwen3vl-35559a.20261111-123542-5b98d7.launcher.log), [status](logs/profile/smoke/20261111-123542-rectifier-headroom-qwen3vl-35559a.20261111-123542-5b98d7.status).

### debug: agent-sd-method `20261111-125047-rectifier-headroom-qwen3vl-2a179e`

Rectifier headroom on qwen3vl: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/debug/agent-sd-method/20261111-125047-rectifier-headroom-qwen3vl-2a179e/run.json), [summary](experiments/debug/agent-sd-method/20261111-125047-rectifier-headroom-qwen3vl-2a179e/summary.json), [log](logs/profile/debug/20261111-125047-rectifier-headroom-qwen3vl-2a179e.20261111-125047-3f3cf4.launcher.log), [status](logs/profile/debug/20261111-125047-rectifier-headroom-qwen3vl-2a179e.20261111-125047-3f3cf4.status).

结果（2026-11-11 13:32 完成，退出码 0，45 项）：最近 2 轮下校正器使 top-1 下降 BALROG 1.6、Sokoban 0.9、Crafter 2.0 点；去掉或替换历史图像也都降低 top-1，按预定规则三个基准均关闭校正器。详见[问题解答 3.6 节](../docs/research/issue-diagnosis.md)。

### smoke: agent-sd-method `20261111-133248-method-screen-qwen3vl-crop-check-1664ff`

Method screening (qwen3vl-crop-check variants, 3 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261111-133248-method-screen-qwen3vl-crop-check-1664ff/run.json), [summary](experiments/smoke/agent-sd-method/20261111-133248-method-screen-qwen3vl-crop-check-1664ff/summary.json), [log](logs/profile/smoke/20261111-133248-method-screen-qwen3vl-crop-check-1664ff.20261111-133248-85841a.launcher.log), [status](logs/profile/smoke/20261111-133248-method-screen-qwen3vl-crop-check-1664ff.20261111-133248-85841a.status).

### debug: agent-sd-method `20261111-140150-method-screen-qwen3vl-crop-check-291796`

Method screening (qwen3vl-crop-check variants, 6 tasks, late turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261111-140150-method-screen-qwen3vl-crop-check-291796/run.json), [summary](experiments/debug/agent-sd-method/20261111-140150-method-screen-qwen3vl-crop-check-291796/summary.json), [log](logs/profile/debug/20261111-140150-method-screen-qwen3vl-crop-check-291796.20261111-140150-bb3e9b.launcher.log), [status](logs/profile/debug/20261111-140150-method-screen-qwen3vl-crop-check-291796.20261111-140150-bb3e9b.status).

结果（2026-11-11 14:56 完成，退出码 0，72 行，0 失败）：通过。两个变体各 24 条无损，接受长度相同，草稿耗时 84–141 ms 降到 23–26 ms，Crafter 0.66× → 0.89×。详见[问题解答 2.5 节](../docs/research/issue-diagnosis.md)。

### debug: agent-sd-method `20261111-163112-visual-gate-qwen25-873ea6`

Visual signals for a per-request rectifier gate: attention mass of the target on the past images the cropped drafter does not see, and model-free visual statistics, against the measured rectifier gain. [run](experiments/debug/agent-sd-method/20261111-163112-visual-gate-qwen25-873ea6/run.json), [summary](experiments/debug/agent-sd-method/20261111-163112-visual-gate-qwen25-873ea6/summary.json), [log](logs/profile/debug/20261111-163112-visual-gate-qwen25-873ea6.20261111-163112-668acc.launcher.log), [status](logs/profile/debug/20261111-163112-visual-gate-qwen25-873ea6.20261111-163112-668acc.status).

结果（2026-11-11 17:03 完成，退出码 0，63 项）：按预定规则不采用逐请求视觉开关。主信号（目标对被裁历史图像的注意力质量）与去图提升在 4 个基准上正相关 0.29–0.75，但留一基准定阈值时 BALROG 损失 1.25 点；逐项完美开关比常开也只多 0.1–0.7 点。详见[问题解答 3.7 节](../docs/research/issue-diagnosis.md)。

### formal: agent-sd-method `20261111-170707-method-screen-main-crop-context-950eb4`

状态：21:38 按用户要求暂停（新测 565/1198 行：recent2_crop 384、msd 135、ar 23、hivis 23），行保留可复用。

Method screening (main-crop-context variants, 48 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261111-170707-method-screen-main-crop-context-950eb4/run.json), [summary](experiments/formal/agent-sd-method/20261111-170707-method-screen-main-crop-context-950eb4/summary.json), [log](logs/profile/formal/20261111-170707-method-screen-main-crop-context-950eb4.20261111-170707-b0f612.launcher.log), [status](logs/profile/formal/20261111-170707-method-screen-main-crop-context-950eb4.20261111-170707-b0f612.status).

运行中（GPU 2–3）：BALROG + Sokoban 的裁剪版“最近 2 轮”HiViS 与 MSD 行，1920 行中复用 fee0a7 的 722 行，新跑 1198 行；原版 MSD 因 `agent_draft.py` 改动需重测。--rectifier 只用于排除标定任务以选出相同任务。

### formal: agent-sd-method `20261111-170721-method-screen-main-crop-context-baff33`

状态：2026-11-11 20:41 手动中止（已新测 279/624 行：recent2_crop 192、msd 39、ar 24、hivis 24），为 ReTurn 后端 smoke 腾出 GPU 对 0；这些行由 Crafter 的 `main-return` 正式运行复用。状态文件里的 exit_code=0 只表示会话结束，以 summary.json 的 aborted 为准。

Method screening (main-crop-context variants, 24 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261111-170721-method-screen-main-crop-context-baff33/run.json), [summary](experiments/formal/agent-sd-method/20261111-170721-method-screen-main-crop-context-baff33/summary.json), [log](logs/profile/formal/20261111-170721-method-screen-main-crop-context-baff33.20261111-170721-8bbdef.launcher.log), [status](logs/profile/formal/20261111-170721-method-screen-main-crop-context-baff33.20261111-170721-8bbdef.status).

运行中（GPU 0–1）：Crafter 的裁剪版“最近 2 轮”行，960 行中复用 13008f 的 336 行，新跑 624 行。两者结束后由 衔接脚本 在 GPU 0–3 启动 OSWorld 的同一变体集。

### debug: agent-sd-method `20261111-171347-position-compaction-qwen25-4d82aa`

结果（通过，采用 `all` 连续编号）：最近 2 轮下 top-1，原位置 → 连续编号 → 连续编号 + 旧校正器：OSWorld 90.6 → 92.4 → 92.9，BALROG 95.3 → 96.4 → 98.8，Sokoban 89.5 → 90.9 → 92.7，Crafter 88.6 → 91.5 → 93.3。完整上下文只合拢图像空洞就收回去图提升的大部分。原位置结果逐项复现 headroom 运行。见[问题解答 3.8 节](../docs/research/issue-diagnosis.md)。

Visual position compaction: HiViS drafter top-1 with its rows renumbered to close the position gaps left by pruned past images and dropped turns, against original positions, with and without the rectifier. [run](experiments/debug/agent-sd-method/20261111-171347-position-compaction-qwen25-4d82aa/run.json), [summary](experiments/debug/agent-sd-method/20261111-171347-position-compaction-qwen25-4d82aa/summary.json), [log](logs/profile/debug/20261111-171347-position-compaction-qwen25-4d82aa.20261111-171347-e01892.launcher.log), [status](logs/profile/debug/20261111-171347-position-compaction-qwen25-4d82aa.20261111-171347-e01892.status).

### smoke: agent-sd-method `20261111-175150-rectifier-data-qwen25-bc24bb`

结果（失败，exit 1）：3 项数据已正确写出（每层四组注意力之和为 1），失败在最后写 extraction.json 时用相对路径调用 `relative_to`；已修复，由 73c5c2 重测。

Training data for the visually conditioned rectifier: drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every Qwen2.5 calibration request. [run](experiments/smoke/agent-sd-method/20261111-175150-rectifier-data-qwen25-bc24bb/run.json), [summary](experiments/smoke/agent-sd-method/20261111-175150-rectifier-data-qwen25-bc24bb/summary.json), [log](logs/data/smoke/20261111-175150-rectifier-data-qwen25-bc24bb.20261111-175150-479b8f.launcher.log), [status](logs/data/smoke/20261111-175150-rectifier-data-qwen25-bc24bb.20261111-175150-479b8f.status).

### smoke: agent-sd-method `20261111-175624-rectifier-data-qwen25-73c5c2`

结果（通过）：train、val 各 2 项（`--limit` 改为每个划分各取 N 项），extraction.json 正常写出。

Training data for the visually conditioned rectifier: drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every Qwen2.5 calibration request. [run](experiments/smoke/agent-sd-method/20261111-175624-rectifier-data-qwen25-73c5c2/run.json), [summary](experiments/smoke/agent-sd-method/20261111-175624-rectifier-data-qwen25-73c5c2/summary.json), [log](logs/data/smoke/20261111-175624-rectifier-data-qwen25-73c5c2.20261111-175624-ef1613.launcher.log), [status](logs/data/smoke/20261111-175624-rectifier-data-qwen25-73c5c2.20261111-175624-ef1613.status).

### smoke: agent-sd-method `20261111-175726-visual-rectifier-qwen25-b8c908`

结果（失败，exit 1）：后端给草稿 forward 包了只支持带缓存推理的分块预填充，训练时会拒绝调用；已改为调用草稿类自己的 forward，由 2761c2 重测。

Train the visually conditioned rectifier through the frozen HiViS drafter (recent-2 context, compacted positions), with a constant-gate ablation, and compare with the uncorrected drafter and rectifier 68f179. [run](experiments/smoke/agent-sd-method/20261111-175726-visual-rectifier-qwen25-b8c908/run.json), [summary](experiments/smoke/agent-sd-method/20261111-175726-visual-rectifier-qwen25-b8c908/summary.json), [log](logs/train/smoke/20261111-175726-visual-rectifier-qwen25-b8c908.20261111-175726-56a121.launcher.log), [status](logs/train/smoke/20261111-175726-visual-rectifier-qwen25-b8c908.20261111-175726-56a121.status).

### smoke: agent-sd-method `20261111-175816-visual-rectifier-qwen25-2761c2`

结果（通过，只检查代码路径）：用 73c5c2 的 4 项数据训练 2 轮；视觉门控和常数门控两个变体都完成训练，验证、保存与判定流程正常。数据太少，数值不作结论。

Train the visually conditioned rectifier through the frozen HiViS drafter (recent-2 context, compacted positions), with a constant-gate ablation, and compare with the uncorrected drafter and rectifier 68f179. [run](experiments/smoke/agent-sd-method/20261111-175816-visual-rectifier-qwen25-2761c2/run.json), [summary](experiments/smoke/agent-sd-method/20261111-175816-visual-rectifier-qwen25-2761c2/summary.json), [log](logs/train/smoke/20261111-175816-visual-rectifier-qwen25-2761c2.20261111-175816-47138e.launcher.log), [status](logs/train/smoke/20261111-175816-visual-rectifier-qwen25-2761c2.20261111-175816-47138e.status).

### formal: agent-sd-method `20261111-175902-rectifier-data-qwen25-7708d9`

结果（完成）：train 189 项（20631 个计分 token），val 63 项（6684 个），四个基准分别为 45/45/45/54 与 15/15/15/18；数据 9.6 GB，见 [extraction.json](experiments/formal/agent-sd-method/20261111-175902-rectifier-data-qwen25-7708d9/results/extraction.json)。

Training data for the visually conditioned rectifier: drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every Qwen2.5 calibration request. [run](experiments/formal/agent-sd-method/20261111-175902-rectifier-data-qwen25-7708d9/run.json), [summary](experiments/formal/agent-sd-method/20261111-175902-rectifier-data-qwen25-7708d9/summary.json), [log](logs/data/formal/20261111-175902-rectifier-data-qwen25-7708d9.20261111-175903-38f3c4.launcher.log), [status](logs/data/formal/20261111-175902-rectifier-data-qwen25-7708d9.20261111-175903-38f3c4.status).

### formal: agent-sd-method `20261111-201513-visual-rectifier-qwen25-415752`

结果（完成，采用 C3；不声称视觉条件起作用）：验证集 top-1 宏平均，不校正 92.81，旧校正器 68f179 94.42，视觉门控 98.65（第 3 轮），常数门控 98.72（第 9 轮）；最差基准 +3.6 点。正式方法用常数门控。见[问题解答 3.9 节](../docs/research/issue-diagnosis.md)。

Train the visually conditioned rectifier through the frozen HiViS drafter (recent-2 context, compacted positions), with a constant-gate ablation, and compare with the uncorrected drafter and rectifier 68f179. [run](experiments/formal/agent-sd-method/20261111-201513-visual-rectifier-qwen25-415752/run.json), [summary](experiments/formal/agent-sd-method/20261111-201513-visual-rectifier-qwen25-415752/summary.json), [log](logs/train/formal/20261111-201513-visual-rectifier-qwen25-415752.20261111-201513-6a69ff.launcher.log), [status](logs/train/formal/20261111-201513-visual-rectifier-qwen25-415752.20261111-201513-6a69ff.status).

### smoke: agent-sd-method `20261111-204300-method-screen-return-check-7cd941`

结果（通过）：56/56 个响应，6 个方法变体共 48 次对比全部与 AR 逐 token 一致。在线注意力信号合理。MSD 加压缩后接受长度下降（BALROG 2.47 → 1.86，Sokoban 3.00 → 1.55），正式运行中 MSD 只用裁剪。单任务结果不作为方法结论。**更正（21:50）**：MSD 压缩的下降来自后端 bug（后续周期的树行位置未减去裁掉的行数），已修复并加测试；该 MSD 结论作废，由 debug `024a2a` 重测。

Method screening (return-check variants, 2 tasks, late turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261111-204300-method-screen-return-check-7cd941/run.json), [summary](experiments/smoke/agent-sd-method/20261111-204300-method-screen-return-check-7cd941/summary.json), [log](logs/profile/smoke/20261111-204300-method-screen-return-check-7cd941.20261111-204300-0bcfad.launcher.log), [status](logs/profile/smoke/20261111-204300-method-screen-return-check-7cd941.20261111-204300-0bcfad.status).

### formal: agent-sd-method `20261111-212527-method-screen-main-return-8eb581`

状态：21:37 手动中止（新测 15 行 return_compact）：用户改定方法用视觉门控，随后按用户要求暂停全部实验；行保留可复用。

Method screening (main-return variants, 24 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261111-212527-method-screen-main-return-8eb581/run.json), [summary](experiments/formal/agent-sd-method/20261111-212527-method-screen-main-return-8eb581/summary.json), [log](logs/profile/formal/20261111-212527-method-screen-main-return-8eb581.20261111-212527-9ac173.launcher.log), [status](logs/profile/formal/20261111-212527-method-screen-main-return-8eb581.20261111-212527-9ac173.status).

### debug: agent-sd-method `20261111-215641-position-compaction-qwen3vl-d27f14`

结果（完成，通过）：recent2 下 drafter top-1，compact 对 orig：BALROG 96.62→96.89（+0.27），Sokoban 88.13→89.99（+1.85），Crafter 89.04→95.79（+6.75）；orig 逐条复现 headroom 2a179e。按规则进入解码检查 `7eb1e9`。

Position compaction (ReTurn C2) on the Qwen3-VL taobao-mnn EAGLE-3 head: teacher-forced drafter top-1 under the recent-2-turn crop with original, compacted and flat positions. No decoding. [run](experiments/debug/agent-sd-method/20261111-215641-position-compaction-qwen3vl-d27f14/run.json), [summary](experiments/debug/agent-sd-method/20261111-215641-position-compaction-qwen3vl-d27f14/summary.json), [log](logs/profile/debug/20261111-215641-position-compaction-qwen3vl-d27f14.20261111-215641-f55e1c.launcher.log), [status](logs/profile/debug/20261111-215641-position-compaction-qwen3vl-d27f14.20261111-215641-f55e1c.status).

### debug: agent-sd-method `20261111-215642-method-screen-msd-compact-check-024a2a`

结果（通过，exit 0）：108/108 个响应，msd_recent2_crop 与 msd_return 各 36 次对比全部与 AR 一致。整轨迹加权接受长度，msd_return 对 msd_recent2_crop：BALROG 3.23 → 4.31（+33.4%），Crafter 2.89 → 3.66（+26.5%），Sokoban 2.71 → 3.02（+11.6%），9 个任务全部提升。按 run.json 中事先写定的规则，MSD 保留 C2，且三个基准都算有帮助。debug 筛选结果，不进正式汇总。

Method screening (msd-compact-check variants, 9 tasks, trajectory turns): drafter variants for MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261111-215642-method-screen-msd-compact-check-024a2a/run.json), [summary](experiments/debug/agent-sd-method/20261111-215642-method-screen-msd-compact-check-024a2a/summary.json), [log](logs/profile/debug/20261111-215642-method-screen-msd-compact-check-024a2a.20261111-215642-3a96d5.launcher.log), [status](logs/profile/debug/20261111-215642-method-screen-msd-compact-check-024a2a.20261111-215642-3a96d5.status).

### debug: agent-sd-method `20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9`

结果（通过，exit 0）：108/108 个响应，两个变体各 36 次对比全部与 AR 一致。整轨迹加权接受长度，eagle3_mnn_return 对 eagle3_mnn_recent2_crop：BALROG 5.28 → 5.28（0.0%，12 个请求中 11 个逐周期相同），Crafter 4.38 → 4.93（+12.6%），Sokoban 4.39 → 5.09（+15.9%）。按事先写定的规则，Qwen3-VL 保留 C2，在 Crafter、Sokoban 上算有帮助。debug 筛选结果，不进正式汇总。

Method screening (qwen3vl-compact-check variants, 9 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/debug/agent-sd-method/20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9/run.json), [summary](experiments/debug/agent-sd-method/20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9/summary.json), [log](logs/profile/debug/20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9.20261111-221155-679f4f.launcher.log), [status](logs/profile/debug/20261111-221155-method-screen-qwen3vl-compact-check-7eb1e9.20261111-221155-679f4f.status).

### smoke: agent-sd-method `20261111-221955-rectifier-data-msd-bfbacd`

结果（失败，exit 1，14 秒）：MSD 后端默认把目标模型切到两张 GPU，而本次只给了 GPU 4，加载时报 “Paired Qwen requires exactly two explicitly visible GPUs”。已按 HiViS 抽取的做法给 `rectifier_drafters.MsdProbe` 加单卡模式（不切层、预填充分块 256），重跑为 5bee59。

Training data for the visually conditioned rectifier (msd drafter): drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every qwen25 calibration request. [run](experiments/smoke/agent-sd-method/20261111-221955-rectifier-data-msd-bfbacd/run.json), [summary](experiments/smoke/agent-sd-method/20261111-221955-rectifier-data-msd-bfbacd/summary.json), [log](logs/data/smoke/20261111-221955-rectifier-data-msd-bfbacd.20261111-221955-aeecf0.launcher.log), [status](logs/data/smoke/20261111-221955-rectifier-data-msd-bfbacd.20261111-221955-aeecf0.status).

### smoke: agent-sd-method `20261111-222057-rectifier-data-msd-5bee59`

结果（通过）：4 项（BALROG 2 个任务各 2 轮，train 2、val 2）全部抽出，每项保留约 850 行、计分 35 个生成 token；原位置与压缩位置都已保存，注意力信号量级与 HiViS 一致（被裁图像约 0.003，被裁文字约 0.2）。数据在 `outputs/data/rectifier-train/msd-recent2/20261111-222057-rectifier-data-msd-5bee59`。

Training data for the visually conditioned rectifier (msd drafter): drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every qwen25 calibration request. [run](experiments/smoke/agent-sd-method/20261111-222057-rectifier-data-msd-5bee59/run.json), [summary](experiments/smoke/agent-sd-method/20261111-222057-rectifier-data-msd-5bee59/summary.json), [log](logs/data/smoke/20261111-222057-rectifier-data-msd-5bee59.20261111-222057-4d5073.launcher.log), [status](logs/data/smoke/20261111-222057-rectifier-data-msd-5bee59.20261111-222057-4d5073.status).

### smoke: agent-sd-method `20261111-222237-visual-rectifier-msd-40c0d6`

结果（通过）：在 5bee59 的 4 项上训练 2 轮，代码路径正常（冻结 MSD 草稿反传、旧校正器 68f179 对照、保存 visual 状态）。验证只有 70 个 token（不校正 95.7、旧校正器 98.6、视觉门控 100），只检查流程，不作结论。

Train the visually conditioned rectifier through the frozen msd drafter (recent-2 context, compact positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier. [run](experiments/smoke/agent-sd-method/20261111-222237-visual-rectifier-msd-40c0d6/run.json), [summary](experiments/smoke/agent-sd-method/20261111-222237-visual-rectifier-msd-40c0d6/summary.json), [log](logs/train/smoke/20261111-222237-visual-rectifier-msd-40c0d6.20261111-222237-d48062.launcher.log), [status](logs/train/smoke/20261111-222237-visual-rectifier-msd-40c0d6.20261111-222237-d48062.status).

### formal: agent-sd-method `20261111-222342-rectifier-data-msd-2f9a47`

结果（通过，exit 0）：MSD 的视觉门控校正器正式训练数据，252 项全部抽出，train 189 项、20631 个计分行，val 63 项、6684 个计分行（BALROG、Sokoban、Crafter 各 45/15，OSWorld 54/18）。由正式训练 d02b6b 使用。

Training data for the visually conditioned rectifier (msd drafter): drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every qwen25 calibration request. [run](experiments/formal/agent-sd-method/20261111-222342-rectifier-data-msd-2f9a47/run.json), [summary](experiments/formal/agent-sd-method/20261111-222342-rectifier-data-msd-2f9a47/summary.json), [log](logs/data/formal/20261111-222342-rectifier-data-msd-2f9a47.20261111-222342-a9910a.launcher.log), [status](logs/data/formal/20261111-222342-rectifier-data-msd-2f9a47.20261111-222342-a9910a.status).

### debug: paper-build `20261111-223107-paper-draft-preview-02dcd9`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261111-223107-paper-draft-preview-02dcd9/run.json), [summary](experiments/debug/paper-build/20261111-223107-paper-draft-preview-02dcd9/summary.json), [PDF](experiments/debug/paper-build/20261111-223107-paper-draft-preview-02dcd9/results/draft-preview.pdf), [log](logs/other/debug/20261111-223107-paper-draft-preview-02dcd9.20261111-223107-c4d2ba.launcher.log), [status](logs/other/debug/20261111-223107-paper-draft-preview-02dcd9.20261111-223107-c4d2ba.status).

### smoke: agent-sd-method `20261111-231100-rectifier-data-eagle3-qwen3vl-50b756`

结果（通过，exit 0）：4 项全部抽出（`--limit 2` 只取到 BALROG，train 2、val 2），计分行 142 和 124，原位置与压缩位置都已保存。只检查流程，数据不用于正式训练。

Training data for the visually conditioned rectifier (eagle3-qwen3vl drafter): drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every qwen3vl calibration request. [run](experiments/smoke/agent-sd-method/20261111-231100-rectifier-data-eagle3-qwen3vl-50b756/run.json), [summary](experiments/smoke/agent-sd-method/20261111-231100-rectifier-data-eagle3-qwen3vl-50b756/summary.json), [log](logs/data/smoke/20261111-231100-rectifier-data-eagle3-qwen3vl-50b756.20261111-231100-2aed38.launcher.log), [status](logs/data/smoke/20261111-231100-rectifier-data-eagle3-qwen3vl-50b756.20261111-231100-2aed38.status).

### formal: agent-sd-method `20261111-231249-rectifier-data-eagle3-qwen3vl-1f0b58`

结果（通过，exit 0）：Qwen3-VL taobao-mnn 头的视觉门控校正器正式训练数据，180 项全部抽出，train 135 项、12673 个计分行，val 45 项、4002 个计分行，三个基准各占三分之一。由正式训练 b0a805 使用。

Training data for the visually conditioned rectifier (eagle3-qwen3vl drafter): drafter rows of the recent-2 context with target features and the target attention on hidden past images, for every qwen3vl calibration request. [run](experiments/formal/agent-sd-method/20261111-231249-rectifier-data-eagle3-qwen3vl-1f0b58/run.json), [summary](experiments/formal/agent-sd-method/20261111-231249-rectifier-data-eagle3-qwen3vl-1f0b58/summary.json), [log](logs/data/formal/20261111-231249-rectifier-data-eagle3-qwen3vl-1f0b58.20261111-231249-a34207.launcher.log), [status](logs/data/formal/20261111-231249-rectifier-data-eagle3-qwen3vl-1f0b58.20261111-231249-a34207.status).

### smoke: agent-sd-method `20261111-231249-visual-rectifier-eagle3-qwen3vl-633d0c`

结果（失败，exit 1）：只给了 GPU 0，而 Qwen3-VL 探针要把目标模型切到两张卡，加载时报 “Two-GPU split needs an interior layer and exactly two visible GPUs”，未开始训练。已在 train_visual_rectifier.py 的 prepare 中加检查，Qwen3-VL 必须给两张 GPU；改用 GPU 0–1 重跑为 fbb803。

Train the visually conditioned rectifier through the frozen eagle3-qwen3vl drafter (recent-2 context, compact positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier. [run](experiments/smoke/agent-sd-method/20261111-231249-visual-rectifier-eagle3-qwen3vl-633d0c/run.json), [summary](experiments/smoke/agent-sd-method/20261111-231249-visual-rectifier-eagle3-qwen3vl-633d0c/summary.json), [log](logs/train/smoke/20261111-231249-visual-rectifier-eagle3-qwen3vl-633d0c.20261111-231249-01a4e9.launcher.log), [status](logs/train/smoke/20261111-231249-visual-rectifier-eagle3-qwen3vl-633d0c.20261111-231249-01a4e9.status).

### smoke: agent-sd-method `20261111-231353-visual-rectifier-eagle3-qwen3vl-fbb803`

结果（通过，exit 0）：633d0c 的重跑，用 50b756 的 smoke 数据检查 Qwen3-VL 视觉门控校正器的训练流程，压缩位置；训练、选择与保存均正常。验证只有 2 个 BALROG 请求，数值不作参考。

Train the visually conditioned rectifier through the frozen eagle3-qwen3vl drafter (recent-2 context, compact positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier. [run](experiments/smoke/agent-sd-method/20261111-231353-visual-rectifier-eagle3-qwen3vl-fbb803/run.json), [summary](experiments/smoke/agent-sd-method/20261111-231353-visual-rectifier-eagle3-qwen3vl-fbb803/summary.json), [log](logs/train/smoke/20261111-231353-visual-rectifier-eagle3-qwen3vl-fbb803.20261111-231353-d619b0.launcher.log), [status](logs/train/smoke/20261111-231353-visual-rectifier-eagle3-qwen3vl-fbb803.20261111-231353-d619b0.status).

### smoke: agent-sd-method `20261111-232009-method-screen-msd-return-check-6b719a`

结果（通过，exit 0）：18/18 个响应，0 失败，两个 MSD 变体各 6 次对比全部与 AR 一致。推理端在 MSD 上正常取到注意力信号：6 个评测请求的隐藏图像质量约 0.01、隐藏文本质量 0.22–0.38，与抽取数据一致，门控均值随请求在 0.53–0.58 间变化；2 个预热请求没有隐藏行，信号为 0。校正器是只用 2 个请求训练的 smoke 文件 40c0d6，接受长度不作参考。

Method screening (msd-return-check variants, 3 tasks, trajectory turns): drafter variants for MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261111-232009-method-screen-msd-return-check-6b719a/run.json), [summary](experiments/smoke/agent-sd-method/20261111-232009-method-screen-msd-return-check-6b719a/summary.json), [log](logs/profile/smoke/20261111-232009-method-screen-msd-return-check-6b719a.20261111-232009-8dcca4.launcher.log), [status](logs/profile/smoke/20261111-232009-method-screen-msd-return-check-6b719a.20261111-232009-8dcca4.status).

### smoke: agent-sd-method `20261111-233443-method-screen-qwen3vl-main-return-e0a871`

结果（通过，exit 0）：Qwen3-VL 完整方法（C1+C2+C3）推理端的代码路径与无损检查，AR、原版 mnn、`eagle3_mnn_return`，每个基准 1 个任务、每条轨迹 2 个抽样轮。18/18 个响应，0 失败，两个变体各 6 次对比全部与 AR 一致。6 个评测请求的隐藏图像质量 0.004–0.021、隐藏文本质量 0.22–0.38，2 个预热请求没有隐藏行，信号为 0。校正器是 smoke 文件 fbb803，接受长度不作参考。

Method screening (qwen3vl-main-return variants, 3 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/smoke/agent-sd-method/20261111-233443-method-screen-qwen3vl-main-return-e0a871/run.json), [summary](experiments/smoke/agent-sd-method/20261111-233443-method-screen-qwen3vl-main-return-e0a871/summary.json), [log](logs/profile/smoke/20261111-233443-method-screen-qwen3vl-main-return-e0a871.20261111-233443-25eb95.launcher.log), [status](logs/profile/smoke/20261111-233443-method-screen-qwen3vl-main-return-e0a871.20261111-233443-25eb95.status).

### formal: agent-sd-method `20261112-001623-visual-rectifier-eagle3-qwen3vl-b0a805`

结果（完成，exit 0，未采纳）：用 1f0b58 训练 Qwen3-VL 的视觉门控校正器。验证集 top-1 宏平均：不校正 94.2，旧校正器 7b2d8c 93.9，视觉门控 94.6（BALROG 96.9→96.9，Crafter 95.8→96.2，Sokoban 90.0→90.8），比不校正高 0.40 点，低于预先写定的 1.0 点采纳线，C3 不用于 Qwen3-VL。

Train the visually conditioned rectifier through the frozen eagle3-qwen3vl drafter (recent-2 context, compact positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier. [run](experiments/formal/agent-sd-method/20261112-001623-visual-rectifier-eagle3-qwen3vl-b0a805/run.json), [summary](experiments/formal/agent-sd-method/20261112-001623-visual-rectifier-eagle3-qwen3vl-b0a805/summary.json), [log](logs/train/formal/20261112-001623-visual-rectifier-eagle3-qwen3vl-b0a805.20261112-001623-70e21a.launcher.log), [status](logs/train/formal/20261112-001623-visual-rectifier-eagle3-qwen3vl-b0a805.20261112-001623-70e21a.status).

### formal: agent-sd-method `20261112-002716-method-screen-qwen3vl-main-return-e0cf2a`

结果（中止）：08:25 手动停止，已测 AR 576 行、原版 mnn 391 行，完整方法行未开始，0 失败。用户 11-12 决定 Qwen3-VL 采用 C3（b0a805 有提升即可），本运行的完整方法行只有 C1+C2，因此停止并由 bee47d 复用已测行重启。状态文件中的 exit_code=0 是杀掉 tmux 会话时 launcher 写入的。

Method screening (qwen3vl-main-return variants, 72 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-002716-method-screen-qwen3vl-main-return-e0cf2a/run.json), [summary](experiments/formal/agent-sd-method/20261112-002716-method-screen-qwen3vl-main-return-e0cf2a/summary.json), [log](logs/profile/formal/20261112-002716-method-screen-qwen3vl-main-return-e0cf2a.20261112-002716-dcf9e9.launcher.log), [status](logs/profile/formal/20261112-002716-method-screen-qwen3vl-main-return-e0cf2a.20261112-002716-dcf9e9.status).

### formal: agent-sd-method `20261112-003409-visual-rectifier-msd-d02b6b`

结果（完成，exit 0，采纳）：用 2f9a47 训练 MSD 的视觉门控校正器。验证集 top-1 宏平均：不校正 92.4，旧校正器 68f179 91.6，视觉门控 98.8，高 6.4 点（BALROG 96.6→100.0，Crafter 90.6→98.4，OSWorld 91.2→97.1，Sokoban 91.1→99.7），满足采纳规则，作为 MSD 的 C3。

Train the visually conditioned rectifier through the frozen msd drafter (recent-2 context, compact positions), visual variant only, and compare with the uncorrected drafter and the earlier rectifier. [run](experiments/formal/agent-sd-method/20261112-003409-visual-rectifier-msd-d02b6b/run.json), [summary](experiments/formal/agent-sd-method/20261112-003409-visual-rectifier-msd-d02b6b/summary.json), [log](logs/train/formal/20261112-003409-visual-rectifier-msd-d02b6b.20261112-003409-4e438c.launcher.log), [status](logs/train/formal/20261112-003409-visual-rectifier-msd-d02b6b.20261112-003409-4e438c.status).

### formal: agent-sd-method `20261112-004821-method-screen-main-return-e28c5d`

结果（通过，exit 0）：1344/1344 条，复用 615 条，0 失败，六个投机变体各 192 次对比全部与 AR 一致。整轨迹加权接受长度 / 解码加速：HiViS 2.98 / 1.23×；C1 4.08 / 2.08×；C1+C2 4.64 / 2.32×；完整方法 4.36 / 2.20×；MSD 1.74 / 0.87×；MSD 完整方法 3.92 / 2.00×，均为 24 个任务全部快于原版。**C3 在 HiViS 上降低了解码**：相对 C1+C2，接受长度 −6%，24 个任务中 18 个变差，第 12 轮之后每个抽样轮都更低，每周期草稿耗时不变（52.0 对 52.4 ms），离线 top-1 提升（92.8 → 98.6）没有转化为解码收益，待排查。

Method screening (main-return variants, 24 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-004821-method-screen-main-return-e28c5d/run.json), [summary](experiments/formal/agent-sd-method/20261112-004821-method-screen-main-return-e28c5d/summary.json), [log](logs/profile/formal/20261112-004821-method-screen-main-return-e28c5d.20261112-004821-652068.launcher.log), [status](logs/profile/formal/20261112-004821-method-screen-main-return-e28c5d.20261112-004821-652068.status).

### debug: paper-build `20261112-012538-paper-draft-preview-416e51`

第 3 节按 ReTurn 最终方案重写后的首次编译，通过；随后修正记号重名，以 59a9de 为准。

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261112-012538-paper-draft-preview-416e51/run.json), [summary](experiments/debug/paper-build/20261112-012538-paper-draft-preview-416e51/summary.json), [PDF](experiments/debug/paper-build/20261112-012538-paper-draft-preview-416e51/results/draft-preview.pdf), [log](logs/other/debug/20261112-012538-paper-draft-preview-416e51.20261112-012538-1cf58c.launcher.log), [status](logs/other/debug/20261112-012538-paper-draft-preview-416e51.20261112-012538-1cf58c.status).

### debug: paper-build `20261112-012609-paper-draft-preview-59a9de`

当前草稿 PDF：第 3 节 ReTurn 方法（C1–C3）与附录 A 更新后的编译，8 页，写作规则检查通过。

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261112-012609-paper-draft-preview-59a9de/run.json), [summary](experiments/debug/paper-build/20261112-012609-paper-draft-preview-59a9de/summary.json), [PDF](experiments/debug/paper-build/20261112-012609-paper-draft-preview-59a9de/results/draft-preview.pdf), [log](logs/other/debug/20261112-012609-paper-draft-preview-59a9de.20261112-012610-67cd24.launcher.log), [status](logs/other/debug/20261112-012609-paper-draft-preview-59a9de.20261112-012610-67cd24.status).

### formal: agent-sd-method `20261112-082628-method-screen-qwen3vl-main-return-bee47d`

状态：运行中（GPU 2–3）。Qwen3-VL 正式主表，完整方法为 C1+C2+C3（校正器 b0a805，用户 11-12 决定采用）；复用 e0cf2a 的 AR 576 行与原版 mnn 391 行，新测 761 行。完整方法配置与 smoke e0a871 相同。

Method screening (qwen3vl-main-return variants, 72 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-082628-method-screen-qwen3vl-main-return-bee47d/run.json), [summary](experiments/formal/agent-sd-method/20261112-082628-method-screen-qwen3vl-main-return-bee47d/summary.json), [log](logs/profile/formal/20261112-082628-method-screen-qwen3vl-main-return-bee47d.20261112-082628-2ca284.launcher.log), [status](logs/profile/formal/20261112-082628-method-screen-qwen3vl-main-return-bee47d.20261112-082628-2ca284.status). Result: completed 14:53 (exit 0), 1728/1728 responses (967 reused), 576/576 lossless per variant; full method (old C3 b0a805) vs original EAGLE-3: accepted length / decode speedup BALROG 4.58→4.96 / 1.78→2.26×, Crafter 2.64→4.56 / 0.87→1.75×, Sokoban 3.39→5.05 / 1.00→1.83×, 24/24 tasks improved on each. Full-method rows to be re-measured with the multi-depth Qwen3-VL C3.

### formal: agent-sd-method `20261112-082918-method-screen-main-return-6d2cea`

状态：运行中（GPU 0–1）。Qwen2.5 正式主表的 OSWorld 部分，变体同 e28c5d；23 个任务，1288 条，复用 35cc10、e563fa 在 GPU 0–1 上的 288 条，新测 1000 条（原在 GPU 2–3 上测的 11 个任务的基线行按复用规则重测）。由衔接任务 20261112-083000 在 e28c5d 结束后启动。

Method screening (main-return variants, 23 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-082918-method-screen-main-return-6d2cea/run.json), [summary](experiments/formal/agent-sd-method/20261112-082918-method-screen-main-return-6d2cea/summary.json), [log](logs/profile/formal/20261112-082918-method-screen-main-return-6d2cea.20261112-082918-cffda6.launcher.log), [status](logs/profile/formal/20261112-082918-method-screen-main-return-6d2cea.20261112-082918-cffda6.status). Aborted 14:22 by user decision to switch the HiViS full method to multi-depth C3 070f36 (status file says exit 0 because it was written on kill); its 414 measured rows are reused by 8b2085.

### debug: agent-sd-method `20261112-083605-rectifier-depth2-hivis-6eb41b`

Diagnose why C3 lowers HiViS accepted length on Crafter (e28c5d): offline depth-1 and depth-2 drafter top-1 on validation items without correction, with corrected history only (as decoding), and with the drafter output corrected too. [run](experiments/debug/agent-sd-method/20261112-083605-rectifier-depth2-hivis-6eb41b/run.json), [summary](experiments/debug/agent-sd-method/20261112-083605-rectifier-depth2-hivis-6eb41b/summary.json), [log](logs/profile/debug/20261112-083605-rectifier-depth2-hivis-6eb41b.20261112-083605-6d8f2f.launcher.log), [status](logs/profile/debug/20261112-083605-rectifier-depth2-hivis-6eb41b.20261112-083605-6d8f2f.status). Result (exit 0, sanity passed): depth 2 only; C3 raises depth-1 top-1 92.8 -> 98.7 and depth-2 (rows correct at depth 1 under all settings) 86.6 -> 88.2 macro, so depth 2 does not explain the decoding drop. The script was then extended to a depth-D chain (941b8e), so its current hash differs from this run's run.json.

### debug: agent-sd-method `20261112-083934-rectifier-depth6-hivis-941b8e`

Diagnose why C3 lowers HiViS accepted length on Crafter (e28c5d): offline conditional drafter top-1 per draft depth 1..6 along a greedy chain on validation items without correction, with corrected history only (as decoding), and with the drafter output corrected too. [run](experiments/debug/agent-sd-method/20261112-083934-rectifier-depth6-hivis-941b8e/run.json), [summary](experiments/debug/agent-sd-method/20261112-083934-rectifier-depth6-hivis-941b8e/summary.json), [log](logs/profile/debug/20261112-083934-rectifier-depth6-hivis-941b8e.20261112-083934-505983.launcher.log), [status](logs/profile/debug/20261112-083934-rectifier-depth6-hivis-941b8e.20261112-083934-505983.status). Result (exit 0, sanity passed): with C3 (corrected history, as decoding) conditional top-1 macro at depths 1..6 is 98.7/88.4/84.1/81.9/81.4/80.6 vs 92.8/86.7/85.2/84.0/82.2/81.5 uncorrected, so depths >= 3 drop (depth 4 -2.0; Crafter depth 4 83.9 -> 79.1, depth 5 82.3 -> 77.5), matching the decoding depth-3 drop in e28c5d (0.93 -> 0.82). Correcting the drafter outputs too is worse (depths 3-6 76.0-82.9). Greedy-chain length still rises 3.76 -> 4.02. Mismatch supported; candidate fix: multi-depth training objective.

### smoke: agent-sd-method `20261112-132327-visual-rectifier-qwen25-chain6-787e86`

Retrain the HiViS visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 rectifier 415752 lowers depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d). [run](experiments/smoke/agent-sd-method/20261112-132327-visual-rectifier-qwen25-chain6-787e86/run.json), [summary](experiments/smoke/agent-sd-method/20261112-132327-visual-rectifier-qwen25-chain6-787e86/summary.json), [log](logs/train/smoke/20261112-132327-visual-rectifier-qwen25-chain6-787e86.20261112-132327-c1281d.launcher.log), [status](logs/train/smoke/20261112-132327-visual-rectifier-qwen25-chain6-787e86.20261112-132327-c1281d.status). Result: passed (exit 0), 1 epoch of the multi-depth objective runs end to end; teacher-forced top-1 over depths 1..6 macro 84.3 uncorrected, 93.5 after one epoch.

### formal: agent-sd-method `20261112-132538-visual-rectifier-qwen25-chain6-070f36`

Retrain the HiViS visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 rectifier 415752 lowers depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d). [run](experiments/formal/agent-sd-method/20261112-132538-visual-rectifier-qwen25-chain6-070f36/run.json), [summary](experiments/formal/agent-sd-method/20261112-132538-visual-rectifier-qwen25-chain6-070f36/summary.json), [log](logs/train/formal/20261112-132538-visual-rectifier-qwen25-chain6-070f36.20261112-132538-998847.launcher.log), [status](logs/train/formal/20261112-132538-visual-rectifier-qwen25-chain6-070f36.20261112-132538-998847.status). Result (exit 0, best epoch 20): validation macro depth-1 top-1 92.8 uncorrected, 98.7 with depth-1 C3 415752, 98.1 with this rectifier; teacher-forced top-1 over depths 1..6 84.3 / 85.1 / 96.0. Decision rule passed offline (debug 6efe8e); used for the HiViS full method from the BALROG/Sokoban main table on. Decision-rule amendment (11-12, user-approved, before any decoding result): the decoding check of the multi-depth C3 compares HiViS with C1+C2 (return_compact) in the same table, but MSD and Qwen3-VL with the full method using the depth-1 rectifier on the same tasks and GPU pair (MSD: msd_return of e28c5d on Crafter with d02b6b; Qwen3-VL: eagle3_mnn_return of bee47d with b0a805), since their main tables have no C1+C2 row. run.json keeps the original text; the corrected rule is DECISION_CHAIN in train_visual_rectifier.py.

### debug: agent-sd-method `20261112-134700-rectifier-depth6-hivis-6efe8e`

Diagnose why C3 lowers HiViS accepted length on Crafter (e28c5d): offline conditional drafter top-1 per draft depth 1..6 along a greedy chain on validation items without correction, with corrected history only (as decoding), and with the drafter output corrected too. [run](experiments/debug/agent-sd-method/20261112-134700-rectifier-depth6-hivis-6efe8e/run.json), [summary](experiments/debug/agent-sd-method/20261112-134700-rectifier-depth6-hivis-6efe8e/summary.json), [log](logs/profile/debug/20261112-134700-rectifier-depth6-hivis-6efe8e.20261112-134700-3b6fa8.launcher.log), [status](logs/profile/debug/20261112-134700-rectifier-depth6-hivis-6efe8e.20261112-134700-3b6fa8.status). Result (exit 0, sanity passed): multi-depth C3 070f36, conditional top-1 macro at depths 1..6 98.1/97.6/96.4/95.9/94.9/94.5 vs 92.8/86.7/85.2/84.0/82.2/81.5 uncorrected; greedy-chain length 3.76 -> 5.17 (depth-1 C3 415752: 4.02); Crafter 3.46 -> 5.06. Every depth rises, offline part of the 070f36 rule met.

### formal: agent-sd-method `20261112-142510-method-screen-main-return-8b2085`

Method screening (main-return variants, 23 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-142510-method-screen-main-return-8b2085/run.json), [summary](experiments/formal/agent-sd-method/20261112-142510-method-screen-main-return-8b2085/summary.json), [log](logs/profile/formal/20261112-142510-method-screen-main-return-8b2085.20261112-142510-5ec365.launcher.log), [status](logs/profile/formal/20261112-142510-method-screen-main-return-8b2085.20261112-142510-5ec365.status). Aborted 15:06:47 before msd_return (still on the depth-1 MSD C3 d02b6b) once ffaf50 passed; 55 return_compact rows measured, reused by c4c483. The status file reads exit_code=0 because it was written on kill.

### smoke: agent-sd-method `20261112-143049-visual-rectifier-msd-chain6-cb11b8`

Retrain the MSD visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 HiViS rectifier 415752 lowered depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d); multi-depth HiViS 070f36 fixed it offline. User 2026-11-12: adapt every drafter the same way. [run](experiments/smoke/agent-sd-method/20261112-143049-visual-rectifier-msd-chain6-cb11b8/run.json), [summary](experiments/smoke/agent-sd-method/20261112-143049-visual-rectifier-msd-chain6-cb11b8/summary.json), [log](logs/train/smoke/20261112-143049-visual-rectifier-msd-chain6-cb11b8.20261112-143049-1c28c6.launcher.log), [status](logs/train/smoke/20261112-143049-visual-rectifier-msd-chain6-cb11b8.20261112-143049-1c28c6.status). Result: passed (exit 0); MSD chain probe reproduces d02b6b depth-1 validation (92.4 uncorrected, 98.8 depth-1 C3); greedy-chain length 2.80 uncorrected, 3.32 depth-1 C3, 4.08 after one epoch of the multi-depth objective.

### formal: agent-sd-method `20261112-143419-visual-rectifier-msd-chain6-ffaf50`

Retrain the MSD visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 HiViS rectifier 415752 lowered depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d); multi-depth HiViS 070f36 fixed it offline. User 2026-11-12: adapt every drafter the same way. [run](experiments/formal/agent-sd-method/20261112-143419-visual-rectifier-msd-chain6-ffaf50/run.json), [summary](experiments/formal/agent-sd-method/20261112-143419-visual-rectifier-msd-chain6-ffaf50/summary.json), [log](logs/train/formal/20261112-143419-visual-rectifier-msd-chain6-ffaf50.20261112-143419-62b42b.launcher.log), [status](logs/train/formal/20261112-143419-visual-rectifier-msd-chain6-ffaf50.20261112-143419-62b42b.status). Result: exit 0, adopt_offline true; validation macro greedy-chain length 4.96 vs 2.80 uncorrected and 3.32 with the depth-1 rectifier d02b6b; conditional top-1 depth 1..6 98.1/95.7/94.8/93.9/93.9/91.0 (uncorrected 92.4/78.3/69.4/66.4/64.1/63.8). Used by c0bd36 (msd_return). Decision-rule amendment (11-12, user-approved, before any decoding result): the decoding check of the multi-depth C3 compares HiViS with C1+C2 (return_compact) in the same table, but MSD and Qwen3-VL with the full method using the depth-1 rectifier on the same tasks and GPU pair (MSD: msd_return of e28c5d on Crafter with d02b6b; Qwen3-VL: eagle3_mnn_return of bee47d with b0a805), since their main tables have no C1+C2 row. run.json keeps the original text; the corrected rule is DECISION_CHAIN in train_visual_rectifier.py.
### formal: agent-sd-method `20261112-150359-method-screen-main-return-c0bd36`

Method screening (main-return variants, 48 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-150359-method-screen-main-return-c0bd36/run.json), [summary](experiments/formal/agent-sd-method/20261112-150359-method-screen-main-return-c0bd36/summary.json), [log](logs/profile/formal/20261112-150359-method-screen-main-return-c0bd36.20261112-150359-2cbbed.launcher.log), [status](logs/profile/formal/20261112-150359-method-screen-main-return-c0bd36.20261112-150359-2cbbed.status).

### smoke: agent-sd-method `20261112-150459-visual-rectifier-eagle3-qwen3vl-chain6-bf6517`

Retrain the Qwen3-VL EAGLE-3 visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 HiViS rectifier 415752 lowered depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d); multi-depth HiViS 070f36 fixed it offline. User 2026-11-12: adapt every drafter the same way. [run](experiments/smoke/agent-sd-method/20261112-150459-visual-rectifier-eagle3-qwen3vl-chain6-bf6517/run.json), [summary](experiments/smoke/agent-sd-method/20261112-150459-visual-rectifier-eagle3-qwen3vl-chain6-bf6517/summary.json), [log](logs/train/smoke/20261112-150459-visual-rectifier-eagle3-qwen3vl-chain6-bf6517.20261112-150459-575fb5.launcher.log), [status](logs/train/smoke/20261112-150459-visual-rectifier-eagle3-qwen3vl-chain6-bf6517.20261112-150459-575fb5.status). Result: passed (exit 0, 1 epoch). Depth-1 reproduces b0a805 (uncorrected 94.2, depth-1 C3 94.6). Greedy-chain length: 4.80 uncorrected, 4.86 depth-1 C3, 4.86 multi-depth; Qwen3-VL shows no deep-depth drop. Formal run af74a4.

### formal: agent-sd-method `20261112-150718-method-screen-main-return-c4c483`

Method screening (main-return variants, 23 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-150718-method-screen-main-return-c4c483/run.json), [summary](experiments/formal/agent-sd-method/20261112-150718-method-screen-main-return-c4c483/summary.json), [log](logs/profile/formal/20261112-150718-method-screen-main-return-c4c483.20261112-150718-13cff0.launcher.log), [status](logs/profile/formal/20261112-150718-method-screen-main-return-c4c483.20261112-150718-13cff0.status). OSWorld main table on GPUs 0-1 replacing 8b2085: HiViS full method with the multi-depth C3 070f36, msd_return with the multi-depth MSD C3 ffaf50; reuses 8b2085, 6d2cea, 35cc10, e563fa (530 of 1288 responses to run).

### formal: agent-sd-method `20261112-150745-visual-rectifier-eagle3-qwen3vl-chain6-af74a4`

Retrain the Qwen3-VL EAGLE-3 visual rectifier (C3) with a multi-depth objective: cross entropy at draft depths 1..6 along the teacher-forced chain, deeper rows reading the uncorrected drafter output as in decoding, because the depth-1 HiViS rectifier 415752 lowered depth >= 3 agreement (debug 941b8e) and Crafter accepted length (e28c5d); multi-depth HiViS 070f36 fixed it offline. User 2026-11-12: adapt every drafter the same way. [run](experiments/formal/agent-sd-method/20261112-150745-visual-rectifier-eagle3-qwen3vl-chain6-af74a4/run.json), [summary](experiments/formal/agent-sd-method/20261112-150745-visual-rectifier-eagle3-qwen3vl-chain6-af74a4/summary.json), [log](logs/train/formal/20261112-150745-visual-rectifier-eagle3-qwen3vl-chain6-af74a4.20261112-150745-9ec160.launcher.log), [status](logs/train/formal/20261112-150745-visual-rectifier-eagle3-qwen3vl-chain6-af74a4.20261112-150745-9ec160.status). Formal after smoke bf6517, GPU 4, 20 epochs, same settings as ffaf50. Result: exit 0, adopt_offline true, best epoch 16; validation macro greedy-chain length 4.88 vs 4.80 uncorrected and 4.86 with the depth-1 rectifier b0a805; conditional top-1 depth 1..6 94.3/94.4/95.2/95.7/96.2/96.1 (uncorrected 94.2/93.7/94.6/95.2/95.5/95.4). Used by the Qwen3-VL re-measure chain.

### smoke: agent-sd-method `20261112-164609-rollout-qwen3vl-balrog-7ac1ce`

Closed-loop qwen3vl trajectories on 3 balrog tasks (64 turns at most, BF16 AR, one GPU per lane); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/smoke/agent-sd-method/20261112-164609-rollout-qwen3vl-balrog-7ac1ce/run.json), [summary](experiments/smoke/agent-sd-method/20261112-164609-rollout-qwen3vl-balrog-7ac1ce/summary.json), [log](logs/data/smoke/20261112-164609-rollout-qwen3vl-balrog-7ac1ce.20261112-164609-333482.launcher.log), [status](logs/data/smoke/20261112-164609-rollout-qwen3vl-balrog-7ac1ce.20261112-164609-333482.status). Result: passed, exit 0. This is the first run in envs/balrog-nle, on queue positions 100–102, one game from each new family. BabyAI putnext played 64 turns and stopped at the turn limit. Baba goto-win-distr-obj succeeded in 3 turns, so it is ineligible. MiniHack Boxoban-Medium stopped at context_limit at turn 61: the prompt was 57625 tokens, and the worker also reserves 8192 output tokens, so prompts are capped at 57343. Offline estimates, which match the real prompt of turn 60 within 35 tokens (56723 against 56688), give the following for turn 62. Boxoban (both sizes) does not fit for either model. Corridor-R3 and MazeWalk do not fit for Qwen2.5 (315 image tokens against 248 for Qwen3). Only CorridorBattle-Dark fits for both, at 55.5K for Qwen2.5. The MiniHack queue therefore awaits a user decision.

### smoke: agent-sd-method `20261112-165116-build-osworld-6f9b4e`

Select 36 evaluation and 12 calibration OSWorld-Verified trajectories plus 1 further evaluation tasks after the calibration ones (at least 45 recorded steps, first 50 used) and fetch their screenshots for offline replay. [run](experiments/smoke/agent-sd-method/20261112-165116-build-osworld-6f9b4e/run.json), [summary](experiments/smoke/agent-sd-method/20261112-165116-build-osworld-6f9b4e/summary.json), [log](logs/data/smoke/20261112-165116-build-osworld-6f9b4e.20261112-165116-62b25a.launcher.log), [status](logs/data/smoke/20261112-165116-build-osworld-6f9b4e.20261112-165116-62b25a.status). Result: passed. Exercises the new `--extra-eval` and `--cdn-proxy` options. The first 36 evaluation and 12 calibration tasks match e36c12 exactly, and the one added task is new. Its 46 screenshots came through the proxy in about 80 s, because the signed link now points to xethub, which is 0.06 MB/s direct and 0.69 MB/s through the proxy (user 11-12: test speed before downloading).

### formal: agent-sd-method `20261112-165303-build-osworld-b831e6`

Select 36 evaluation and 12 calibration OSWorld-Verified trajectories plus 48 further evaluation tasks after the calibration ones (at least 45 recorded steps, first 50 used) and fetch their screenshots for offline replay. [run](experiments/formal/agent-sd-method/20261112-165303-build-osworld-b831e6/run.json), [summary](experiments/formal/agent-sd-method/20261112-165303-build-osworld-b831e6/summary.json), [log](logs/data/formal/20261112-165303-build-osworld-b831e6.20261112-165303-7b0416.launcher.log), [status](logs/data/formal/20261112-165303-build-osworld-b831e6.20261112-165303-7b0416.status). Result: completed, exit 0. Built [selection e36c12x48](data/osworld/derived/formal-uitars15-7b-50step-min45-seed20261110-e36c12x48/selection.json) in 9.5 min: 84 evaluation tasks and 12 calibration tasks. The first 36 evaluation tasks and all 12 calibration tasks match e36c12, and there are no duplicates. The 48 added tasks are 18 multi_apps, 18 libreoffice_calc, 6 libreoffice_impress, 4 libreoffice_writer and 2 chrome. 2336 screenshots were fetched through the proxy (--cdn-proxy). Used for the Qwen2.5 OSWorld rollout from queue position 36 (main tables to 50 tasks, user 11-12).

### debug: agent-sd-cause-analysis `20261112-195248-method-links-650a8a`

Pilot evidence behind each ReTurn component from existing debug results (CPU, zero model calls): gap-closing, attention-gain. [run](experiments/debug/agent-sd-cause-analysis/20261112-195248-method-links-650a8a/run.json), [summary](experiments/debug/agent-sd-cause-analysis/20261112-195248-method-links-650a8a/summary.json), [log](logs/profile/debug/20261112-195248-method-links-650a8a.20261112-195248-b8d001.launcher.log), [status](logs/profile/debug/20261112-195248-method-links-650a8a.20261112-195248-b8d001.status).

### formal: agent-sd-cause-analysis `20261112-195249-method-links-69f978`

Pilot evidence behind each ReTurn component from existing formal results (CPU, zero model calls): turn-sources, cycle-cost-and-positions, attention-shift. [run](experiments/formal/agent-sd-cause-analysis/20261112-195249-method-links-69f978/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261112-195249-method-links-69f978/summary.json), [log](logs/profile/formal/20261112-195249-method-links-69f978.20261112-195249-1ef882.launcher.log), [status](logs/profile/formal/20261112-195249-method-links-69f978.20261112-195249-1ef882.status).

method-links 两次运行的结果（2026-11-12 19:53 完成，退出码均为 0）：formal `20261112-195249-method-links-69f978` 写出 turn-sources、cycle-cost-and-positions、attention-shift，原始结果在 [results/](experiments/formal/agent-sd-cause-analysis/20261112-195249-method-links-69f978/results/README.md)；debug `20261112-195248-method-links-650a8a` 写出 gap-closing、attention-gain，原始结果在 [results/](experiments/debug/agent-sd-cause-analysis/20261112-195248-method-links-650a8a/results/README.md)。结论见 [原因分析 2.3.5–2.3.8](../docs/research/agent-sd-cause-analysis.md)。

### smoke: agent-sd-cause-analysis `20261112-201704-hidden-history-features-74cf5b`

Hidden-history features (Qwen2.5-VL-7B + HiViS, rectifier validation items): the drafter reads the system prompt, the two most recent turns and the current turn; compare target features computed over the full history with features computed over only those turns, same rows, tokens and positions. Teacher-forced, no decoding. [run](experiments/smoke/agent-sd-cause-analysis/20261112-201704-hidden-history-features-74cf5b/run.json), [summary](experiments/smoke/agent-sd-cause-analysis/20261112-201704-hidden-history-features-74cf5b/summary.json), [log](logs/profile/smoke/20261112-201704-hidden-history-features-74cf5b.20261112-201704-1bed1e.launcher.log), [status](logs/profile/smoke/20261112-201704-hidden-history-features-74cf5b.20261112-201704-1bed1e.status).

### formal: agent-sd-cause-analysis `20261112-201959-hidden-history-features-66983c`

Hidden-history features (Qwen2.5-VL-7B + HiViS, rectifier validation items): the drafter reads the system prompt, the two most recent turns and the current turn; compare target features computed over the full history with features computed over only those turns, same rows, tokens and positions. Teacher-forced, no decoding. [run](experiments/formal/agent-sd-cause-analysis/20261112-201959-hidden-history-features-66983c/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261112-201959-hidden-history-features-66983c/summary.json), [log](logs/profile/formal/20261112-201959-hidden-history-features-66983c.20261112-201959-fd545f.launcher.log), [status](logs/profile/formal/20261112-201959-hidden-history-features-66983c.20261112-201959-fd545f.status).

### formal: agent-sd-cause-analysis `20261112-202104-method-links-ec6721`

Pilot evidence behind each ReTurn component from existing formal results (CPU, zero model calls): turn-sources, copy-miss, cycle-cost-and-positions, attention-shift. [run](experiments/formal/agent-sd-cause-analysis/20261112-202104-method-links-ec6721/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261112-202104-method-links-ec6721/summary.json), [log](logs/profile/formal/20261112-202104-method-links-ec6721.20261112-202104-9af550.launcher.log), [status](logs/profile/formal/20261112-202104-method-links-ec6721.20261112-202104-9af550.status).

2026-11-12 晚的更新：formal `20261112-202104-method-links-ec6721` 完成（退出码 0，新增 copy-miss），取代 `69f978`，原始结果在 [results/](experiments/formal/agent-sd-cause-analysis/20261112-202104-method-links-ec6721/results/README.md)。hidden-history-features 的 smoke `20261112-201704-hidden-history-features-74cf5b` 通过（4 项，行对齐检查无误）；formal `20261112-201959-hidden-history-features-66983c` 在 42/63 项时按用户要求人工中止，状态为 interrupted，部分记录保留、不作结论。说明见 [原因分析 2.3.7](../docs/research/agent-sd-cause-analysis.md)。

### formal: agent-sd-cause-analysis `20261112-210052-hidden-history-features-f39b18`

Hidden-history features (Qwen2.5-VL-7B + HiViS, rectifier validation items): the drafter reads the system prompt, the two most recent turns and the current turn; compare target features computed over the full history with features computed over only those turns, same rows, tokens and positions. Teacher-forced, no decoding. [run](experiments/formal/agent-sd-cause-analysis/20261112-210052-hidden-history-features-f39b18/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261112-210052-hidden-history-features-f39b18/summary.json), [log](logs/profile/formal/20261112-210052-hidden-history-features-f39b18.20261112-210052-254023.launcher.log), [status](logs/profile/formal/20261112-210052-hidden-history-features-f39b18.20261112-210052-254023.status).

### formal: agent-sd-method `20261112-221346-method-screen-main-return-676b01`

Method screening (main-return variants, 24 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261112-221346-method-screen-main-return-676b01/run.json), [summary](experiments/formal/agent-sd-method/20261112-221346-method-screen-main-return-676b01/summary.json), [log](logs/profile/formal/20261112-221346-method-screen-main-return-676b01.20261112-221346-9d682e.launcher.log), [status](logs/profile/formal/20261112-221346-method-screen-main-return-676b01.20261112-221346-9d682e.status).

### smoke: agent-sd-cause-analysis `20261113-000348-root-cause-probes-6c86ed`

Root-cause probes E1, E2, E3 and E5 (paper 2.3.5-2.3.6; Qwen2.5-VL-7B + HiViS, teacher-forced, CPU FP32): drafter attention by turn group and at clean-copy positions, accuracy as older turns are added back, the feature part of the past-image effect and when the shift flips the drafter. No decoding. [run](experiments/smoke/agent-sd-cause-analysis/20261113-000348-root-cause-probes-6c86ed/run.json), [summary](experiments/smoke/agent-sd-cause-analysis/20261113-000348-root-cause-probes-6c86ed/summary.json), [log](logs/profile/smoke/20261113-000348-root-cause-probes-6c86ed.20261113-000348-1e31b3.launcher.log), [status](logs/profile/smoke/20261113-000348-root-cause-probes-6c86ed.20261113-000348-1e31b3.status).

### formal: agent-sd-cause-analysis `20261113-003825-root-cause-probes-628008`

Root-cause probes E1, E2, E3 and E5 (paper 2.3.5-2.3.6; Qwen2.5-VL-7B + HiViS, teacher-forced, CPU FP32): drafter attention by turn group and at clean-copy positions, accuracy as older turns are added back, the feature part of the past-image effect and when the shift flips the drafter. No decoding. [run](experiments/formal/agent-sd-cause-analysis/20261113-003825-root-cause-probes-628008/run.json), [summary](experiments/formal/agent-sd-cause-analysis/20261113-003825-root-cause-probes-628008/summary.json), [log](logs/profile/formal/20261113-003825-root-cause-probes-628008.20261113-003825-a4b3da.launcher.log), [status](logs/profile/formal/20261113-003825-root-cause-probes-628008.20261113-003825-a4b3da.status). Result: exit 0, check passed; E1 pass (BALROG, Sokoban), E2 fail (both), E3 fail (Sokoban only), E5 pass (Crafter, Sokoban); E4 not run. See docs/research/agent-sd-cause-analysis.md 2.3.8; figures 5-6 in paper-figures a78ad6.

### formal: agent-sd-method `20261113-021111-method-screen-qwen3vl-main-return-7132d5`

Method screening (qwen3vl-main-return variants, 72 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261113-021111-method-screen-qwen3vl-main-return-7132d5/run.json), [summary](experiments/formal/agent-sd-method/20261113-021111-method-screen-qwen3vl-main-return-7132d5/summary.json), [log](logs/profile/formal/20261113-021111-method-screen-qwen3vl-main-return-7132d5.20261113-021111-f91b57.launcher.log), [status](logs/profile/formal/20261113-021111-method-screen-qwen3vl-main-return-7132d5.20261113-021111-f91b57.status).

### formal: agent-sd-method `20261113-111541-rollout-qwen3vl-balrog-e8d99c`

Closed-loop qwen3vl trajectories on 48 balrog tasks (64 turns at most, BF16 AR, one GPU per lane); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261113-111541-rollout-qwen3vl-balrog-e8d99c/run.json), [summary](experiments/formal/agent-sd-method/20261113-111541-rollout-qwen3vl-balrog-e8d99c/summary.json), [log](logs/data/formal/20261113-111541-rollout-qwen3vl-balrog-e8d99c.20261113-111541-23897f.launcher.log), [status](logs/data/formal/20261113-111541-rollout-qwen3vl-balrog-e8d99c.20261113-111541-23897f.status).

### formal: agent-sd-method `20261113-112136-rollout-qwen25-balrog-4a331a`

Closed-loop qwen25 trajectories on 48 balrog tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261113-112136-rollout-qwen25-balrog-4a331a/run.json), [summary](experiments/formal/agent-sd-method/20261113-112136-rollout-qwen25-balrog-4a331a/summary.json), [log](logs/data/formal/20261113-112136-rollout-qwen25-balrog-4a331a.20261113-112136-50c650.launcher.log), [status](logs/data/formal/20261113-112136-rollout-qwen25-balrog-4a331a.20261113-112136-50c650.status).

### formal: agent-sd-method `20261113-112136-rollout-qwen25-osworld-c1ffd7`

Replayed (recorded OSWorld-Verified screenshots, own replies) qwen25 trajectories on 30 osworld tasks (64 turns at most, FP32 AR with cross-turn KV cache, two GPUs per lane, as for its earlier trajectories); frozen afterwards as on-policy replay requests for the method experiments. [run](experiments/formal/agent-sd-method/20261113-112136-rollout-qwen25-osworld-c1ffd7/run.json), [summary](experiments/formal/agent-sd-method/20261113-112136-rollout-qwen25-osworld-c1ffd7/summary.json), [log](logs/data/formal/20261113-112136-rollout-qwen25-osworld-c1ffd7.20261113-112136-976171.launcher.log), [status](logs/data/formal/20261113-112136-rollout-qwen25-osworld-c1ffd7.20261113-112136-976171.status).

### debug: agent-sd-method `20261113-125943-qwen35-feasibility-f51c0b`

Qwen3.5-9B feasibility stage A: MTP and DFlash accepted length and losslessness on 24 borrowed Qwen3-VL agent requests (early vs late turns); docs/research/qwen35-feasibility.md. [run](experiments/debug/agent-sd-method/20261113-125943-qwen35-feasibility-f51c0b/run.json), [summary](experiments/debug/agent-sd-method/20261113-125943-qwen35-feasibility-f51c0b/summary.json), [log](logs/eval/debug/20261113-125943-qwen35-feasibility-f51c0b.20261113-125943-5f32ef.launcher.log), [status](logs/eval/debug/20261113-125943-qwen35-feasibility-f51c0b.20261113-125943-5f32ef.status). Result: exit 0, 23/24 complete (one DFlash OOM, fixed in 54a341); 3 BF16 mismatches settled by 54a341.

### debug: agent-sd-method `20261113-131029-qwen35-feasibility-recheck-54a341`

Qwen3.5 stage A recheck of 20261113-125943-qwen35-feasibility-f51c0b: FP32 target on BF16 mismatches, BF16 rerun of failed requests; docs/research/qwen35-feasibility.md. [run](experiments/debug/agent-sd-method/20261113-131029-qwen35-feasibility-recheck-54a341/run.json), [summary](experiments/debug/agent-sd-method/20261113-131029-qwen35-feasibility-recheck-54a341/summary.json), [log](logs/eval/debug/20261113-131029-qwen35-feasibility-recheck-54a341.20261113-131029-fbbc8a.launcher.log), [status](logs/eval/debug/20261113-131029-qwen35-feasibility-recheck-54a341.20261113-131029-fbbc8a.status). Result: exit 0, check passed; all FP32 rechecks equal AR; combined verdict lossless yes, usable yes, degradation no.

### debug: agent-sd-method `20261113-134932-qwen35-feasibility-novel-127b87`

Qwen3.5-9B feasibility stage A2: the same check on 85 Crafter/OSWorld requests whose late reply is new text, not a copy of an earlier reply; docs/research/qwen35-feasibility.md. [run](experiments/debug/agent-sd-method/20261113-134932-qwen35-feasibility-novel-127b87/run.json), [summary](experiments/debug/agent-sd-method/20261113-134932-qwen35-feasibility-novel-127b87/summary.json), [log](logs/eval/debug/20261113-134932-qwen35-feasibility-novel-127b87.20261113-134932-da13d1.launcher.log), [status](logs/eval/debug/20261113-134932-qwen35-feasibility-novel-127b87.20261113-134932-da13d1.status). Result: exit 0, 85/85 complete; analysis set (target reply also new text) 13 early, 29 late; 20 requests with BF16 mismatches, see fd66d0; summary verdict degradation=true comes from the Crafter/OSWorld mix (within each benchmark DFlash drops 1.6% and 3.9%), see docs/research/qwen35-feasibility.md §7.

### debug: agent-sd-method `20261113-143353-qwen35-feasibility-recheck-fd66d0`

Qwen3.5 stage A recheck of 20261113-134932-qwen35-feasibility-novel-127b87: FP32 target on BF16 mismatches, BF16 rerun of failed requests; docs/research/qwen35-feasibility.md. [run](experiments/debug/agent-sd-method/20261113-143353-qwen35-feasibility-recheck-fd66d0/run.json), [summary](experiments/debug/agent-sd-method/20261113-143353-qwen35-feasibility-recheck-fd66d0/summary.json), [log](logs/eval/debug/20261113-143353-qwen35-feasibility-recheck-fd66d0.20261113-143353-7a3090.launcher.log), [status](logs/eval/debug/20261113-143353-qwen35-feasibility-recheck-fd66d0.20261113-143353-7a3090.status). Result: exit 0; 7 of 20 requests rechecked in FP32, all equal AR; 13 late requests (25-30K tokens) ran out of memory in FP32 on the 46 GB GPU, so losslessness stays unresolved for them.

### debug: paper-figures `20261113-203747-paper-figures-unified-style-28a0f7`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/debug/paper-figures/20261113-203747-paper-figures-unified-style-28a0f7/run.json), [summary](experiments/debug/paper-figures/20261113-203747-paper-figures-unified-style-28a0f7/summary.json), [figures](experiments/debug/paper-figures/20261113-203747-paper-figures-unified-style-28a0f7/figures/README.md), [log](logs/other/debug/20261113-203747-paper-figures-unified-style-28a0f7.20261113-203747-8a4cfa.launcher.log), [status](logs/other/debug/20261113-203747-paper-figures-unified-style-28a0f7.20261113-203747-8a4cfa.status).

### formal: paper-figures `20261113-203905-paper-figures-unified-style-a78ad6`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261113-203905-paper-figures-unified-style-a78ad6/run.json), [summary](experiments/formal/paper-figures/20261113-203905-paper-figures-unified-style-a78ad6/summary.json), [figures](experiments/formal/paper-figures/20261113-203905-paper-figures-unified-style-a78ad6/figures/README.md), [log](logs/other/formal/20261113-203905-paper-figures-unified-style-a78ad6.20261113-203905-e2b505.launcher.log), [status](logs/other/formal/20261113-203905-paper-figures-unified-style-a78ad6.20261113-203905-e2b505.status).

### debug: paper-build `20261113-204115-paper-draft-preview-e9d2f6`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261113-204115-paper-draft-preview-e9d2f6/run.json), [summary](experiments/debug/paper-build/20261113-204115-paper-draft-preview-e9d2f6/summary.json), [PDF](experiments/debug/paper-build/20261113-204115-paper-draft-preview-e9d2f6/results/draft-preview.pdf), [log](logs/other/debug/20261113-204115-paper-draft-preview-e9d2f6.20261113-204115-8e0b0c.launcher.log), [status](logs/other/debug/20261113-204115-paper-draft-preview-e9d2f6.20261113-204115-8e0b0c.status).

### formal: agent-sd-method `20261114-015912-method-screen-qwen3vl-main-return-611733`

Method screening (qwen3vl-main-return variants, 100 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261114-015912-method-screen-qwen3vl-main-return-611733/run.json), [summary](experiments/formal/agent-sd-method/20261114-015912-method-screen-qwen3vl-main-return-611733/summary.json), [log](logs/profile/formal/20261114-015912-method-screen-qwen3vl-main-return-611733.20261114-015912-d71e46.launcher.log), [status](logs/profile/formal/20261114-015912-method-screen-qwen3vl-main-return-611733.20261114-015912-d71e46.status).

### formal: agent-sd-method `20261114-022733-method-screen-main-return-table-43fd10`

Method screening (main-return-table variants, 50 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261114-022733-method-screen-main-return-table-43fd10/run.json), [summary](experiments/formal/agent-sd-method/20261114-022733-method-screen-main-return-table-43fd10/summary.json), [log](logs/profile/formal/20261114-022733-method-screen-main-return-table-43fd10.20261114-022733-ca5361.launcher.log), [status](logs/profile/formal/20261114-022733-method-screen-main-return-table-43fd10.20261114-022733-ca5361.status).

### smoke: agent-sd-method `20261114-132840-gemma-sd-check-3c5c35`

Gemma 4 12B + EAGLE-3 / DFlash vs AR on 2 borrowed agent requests (BALROG, Sokoban, Crafter, OSWorld; early vs late turns): is speculative decoding effective? docs/research/gemma-agent-sd-check.md. [run](experiments/smoke/agent-sd-method/20261114-132840-gemma-sd-check-3c5c35/run.json), [summary](experiments/smoke/agent-sd-method/20261114-132840-gemma-sd-check-3c5c35/summary.json), [log](logs/eval/smoke/20261114-132840-gemma-sd-check-3c5c35.20261114-132840-59720e.launcher.log), [status](logs/eval/smoke/20261114-132840-gemma-sd-check-3c5c35.20261114-132840-59720e.status).

Result: failed (check_passed false). The 43.6K-token Sokoban late request ran out of memory in SDPA prefill for all three methods; fixed by sharing the drafts' embedding/lm_head with the target (`share_draft_vocab`, byte-identical) and retrying OOMs wrapped in BackendFailure.

### smoke: agent-sd-method `20261114-134258-gemma-sd-check-50b661`

Gemma 4 12B + EAGLE-3 / DFlash vs AR on 2 borrowed agent requests (BALROG, Sokoban, Crafter, OSWorld; early vs late turns): is speculative decoding effective? docs/research/gemma-agent-sd-check.md. [run](experiments/smoke/agent-sd-method/20261114-134258-gemma-sd-check-50b661/run.json), [summary](experiments/smoke/agent-sd-method/20261114-134258-gemma-sd-check-50b661/summary.json), [log](logs/eval/smoke/20261114-134258-gemma-sd-check-50b661.20261114-134258-d35b42.launcher.log), [status](logs/eval/smoke/20261114-134258-gemma-sd-check-50b661.20261114-134258-d35b42.status).

Result: passed. 6/6 records on first attempt, outputs equal AR; the longest request (47.5K tokens) fits; its prefill takes 158 s.

### debug: agent-sd-method `20261114-135246-gemma-sd-check-f3e7a4`

Gemma 4 12B + EAGLE-3 / DFlash vs AR on 32 borrowed agent requests (BALROG, Sokoban, Crafter, OSWorld; early vs late turns): is speculative decoding effective? docs/research/gemma-agent-sd-check.md. [run](experiments/debug/agent-sd-method/20261114-135246-gemma-sd-check-f3e7a4/run.json), [summary](experiments/debug/agent-sd-method/20261114-135246-gemma-sd-check-f3e7a4/summary.json), [log](logs/eval/debug/20261114-135246-gemma-sd-check-f3e7a4.20261114-135246-c77987.launcher.log), [status](logs/eval/debug/20261114-135246-gemma-sd-check-f3e7a4.20261114-135246-c77987.status).

Result: 96/96 records, exit 0. All 8 benchmark×drafter verdicts effective: pooled decode speedup EAGLE-3 1.62–1.82×, DFlash 2.16–3.73×; e2e 1.03–1.32× (slow masked prefill). Equal to AR: 19/32 (EAGLE-3), 21/32 (DFlash), reported as BF16. Per-token and equal-only check: [robustness](experiments/debug/agent-sd-method/20261114-135246-gemma-sd-check-f3e7a4/results/robustness-per-token.json).

### smoke: agent-sd-method `20261114-155412-gemma-return-check-e0d643`

Gemma 4 12B: does ReTurn C1+C2 (recent 2 turns, compacted positions) improve EAGLE-3 / DFlash on 2 borrowed agent requests? docs/research/gemma-agent-sd-check.md section 8. [run](experiments/smoke/agent-sd-method/20261114-155412-gemma-return-check-e0d643/run.json), [summary](experiments/smoke/agent-sd-method/20261114-155412-gemma-return-check-e0d643/summary.json), [log](logs/eval/smoke/20261114-155412-gemma-return-check-e0d643.20261114-155412-ae44a6.launcher.log), [status](logs/eval/smoke/20261114-155412-gemma-return-check-e0d643.20261114-155412-ae44a6.status).

Result: failed (check_passed false). The 47.5K-token Sokoban request ran out of memory for all five methods: original and ReTurn siblings each loaded their own draft layers (+3.3 GB). Fixed by sharing one loaded draft per path across siblings.

### smoke: agent-sd-method `20261114-155735-gemma-return-check-8f3aab`

Gemma 4 12B: does ReTurn C1+C2 (recent 2 turns, compacted positions) improve EAGLE-3 / DFlash on 2 borrowed agent requests? docs/research/gemma-agent-sd-check.md section 8. [run](experiments/smoke/agent-sd-method/20261114-155735-gemma-return-check-8f3aab/run.json), [summary](experiments/smoke/agent-sd-method/20261114-155735-gemma-return-check-8f3aab/summary.json), [log](logs/eval/smoke/20261114-155735-gemma-return-check-8f3aab.20261114-155735-200458.launcher.log), [status](logs/eval/smoke/20261114-155735-gemma-return-check-8f3aab.20261114-155735-200458.status).

Result: passed. 10/10 records, ReTurn outputs equal the original drafters'; on the 47.5K-token request ReTurn per-token decode ratio EAGLE-3 2.26, DFlash 1.44.

### debug: agent-sd-method `20261114-161239-gemma-return-check-53a578`

Gemma 4 12B: does ReTurn C1+C2 (recent 2 turns, compacted positions) improve EAGLE-3 / DFlash on 32 borrowed agent requests? docs/research/gemma-agent-sd-check.md section 8. [run](experiments/debug/agent-sd-method/20261114-161239-gemma-return-check-53a578/run.json), [summary](experiments/debug/agent-sd-method/20261114-161239-gemma-return-check-53a578/summary.json), [log](logs/eval/debug/20261114-161239-gemma-return-check-53a578.20261114-161239-f97752.launcher.log), [status](logs/eval/debug/20261114-161239-gemma-return-check-53a578.20261114-161239-f97752.status).

Result: finished, 160/160 records, no errors. ReTurn C1+C2 improved on all 8 benchmark x drafter pairs (per-token decode ratio vs the original drafter: EAGLE-3 1.15-1.89, DFlash 1.14-1.21; all requests EAGLE-3 1.29, DFlash 1.15). Decode speedup over AR, all requests: EAGLE-3 1.74 -> 2.43, DFlash 2.64 -> 3.01. Accepted length slightly lower (EAGLE-3 2.66 -> 2.57, DFlash 2.47 -> 2.42); the gain comes from the shorter drafter context, mostly in late turns.

### smoke: agent-sd-method `20261114-185204-gemma-rectifier-data-325ad5`

Training data of the Gemma 4 C3 rectifier (EAGLE-3 and DFlash): Gemma greedy replies and drafter features on 2 borrowed requests disjoint from the check. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/smoke/agent-sd-method/20261114-185204-gemma-rectifier-data-325ad5/run.json), [summary](experiments/smoke/agent-sd-method/20261114-185204-gemma-rectifier-data-325ad5/summary.json), [log](logs/data/smoke/20261114-185204-gemma-rectifier-data-325ad5.20261114-185204-b99762.launcher.log), [status](logs/data/smoke/20261114-185204-gemma-rectifier-data-325ad5.20261114-185204-b99762.status).

Result: passed. 2/2 requests extracted (BALROG turn 8 train, Sokoban s20010 turn 58 val, 42.5K tokens), no NaN, gate signals from the 8 full-attention layers.

### smoke: agent-sd-method `20261114-185527-gemma-rectifier-eagle3-66d45a`

Train the C3 visual-gated rectifier of the Gemma 4 eagle3 drafter (frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/smoke/agent-sd-method/20261114-185527-gemma-rectifier-eagle3-66d45a/run.json), [summary](experiments/smoke/agent-sd-method/20261114-185527-gemma-rectifier-eagle3-66d45a/summary.json), [log](logs/train/smoke/20261114-185527-gemma-rectifier-eagle3-66d45a.20261114-185527-d1aa58.launcher.log), [status](logs/train/smoke/20261114-185527-gemma-rectifier-eagle3-66d45a.20261114-185527-d1aa58.status).

Result: failed. With one training item the signal std was NaN and so was the loss; fixed and rerun as 6e5114.

### smoke: agent-sd-method `20261114-185619-gemma-rectifier-eagle3-6e5114`

Train the C3 visual-gated rectifier of the Gemma 4 eagle3 drafter (frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/smoke/agent-sd-method/20261114-185619-gemma-rectifier-eagle3-6e5114/run.json), [summary](experiments/smoke/agent-sd-method/20261114-185619-gemma-rectifier-eagle3-6e5114/summary.json), [log](logs/train/smoke/20261114-185619-gemma-rectifier-eagle3-6e5114.20261114-185619-eb419b.launcher.log), [status](logs/train/smoke/20261114-185619-gemma-rectifier-eagle3-6e5114.20261114-185619-eb419b.status).

Result: passed. 2 epochs, loss 0.173 -> 0.164; flow check only.

### smoke: agent-sd-method `20261114-185642-gemma-rectifier-dflash-be6444`

Train the C3 visual-gated rectifier of the Gemma 4 dflash drafter (frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/smoke/agent-sd-method/20261114-185642-gemma-rectifier-dflash-be6444/run.json), [summary](experiments/smoke/agent-sd-method/20261114-185642-gemma-rectifier-dflash-be6444/summary.json), [log](logs/train/smoke/20261114-185642-gemma-rectifier-dflash-be6444.20261114-185642-3f2e74.launcher.log), [status](logs/train/smoke/20261114-185642-gemma-rectifier-dflash-be6444.20261114-185642-3f2e74.status).

Result: passed. 2 epochs, loss 0.60 -> 0.52; flow check only.

### smoke: agent-sd-method `20261114-185713-gemma-c3-check-96cc26`

Gemma 4 12B: does the C3 visual-gated rectifier improve ReTurn C1+C2 for dflash, eagle3 on 2 borrowed agent requests? docs/research/gemma-agent-sd-check.md section 9. [run](experiments/smoke/agent-sd-method/20261114-185713-gemma-c3-check-96cc26/run.json), [summary](experiments/smoke/agent-sd-method/20261114-185713-gemma-c3-check-96cc26/summary.json), [log](logs/eval/smoke/20261114-185713-gemma-c3-check-96cc26.20261114-185713-242884.launcher.log), [status](logs/eval/smoke/20261114-185713-gemma-c3-check-96cc26.20261114-185713-242884.status).

Result: passed. 10/10 records with the smoke rectifiers of 6e5114 and be6444, C3 outputs equal C1+C2; checks the C3 decoding path only (rectifiers trained on one request).

### debug: agent-sd-method `20261114-191253-gemma-rectifier-data-258823`

Training data of the Gemma 4 C3 rectifier (EAGLE-3 and DFlash): Gemma greedy replies and drafter features on 240 borrowed requests disjoint from the check. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/debug/agent-sd-method/20261114-191253-gemma-rectifier-data-258823/run.json), [summary](experiments/debug/agent-sd-method/20261114-191253-gemma-rectifier-data-258823/summary.json), [log](logs/data/debug/20261114-191253-gemma-rectifier-data-258823.20261114-191253-4bfc2a.launcher.log), [status](logs/data/debug/20261114-191253-gemma-rectifier-data-258823.20261114-191253-4bfc2a.status).

Result: finished, 240/240 requests extracted (48 train + 12 val per benchmark), no errors.

### formal: agent-sd-method `20261114-191512-method-screen-qwen3vl-main-return-c44dfb`

Method screening (qwen3vl-main-return variants, 50 tasks, trajectory turns): drafter variants for Qwen3-VL-8B with EAGLE-3; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261114-191512-method-screen-qwen3vl-main-return-c44dfb/run.json), [summary](experiments/formal/agent-sd-method/20261114-191512-method-screen-qwen3vl-main-return-c44dfb/summary.json), [log](logs/profile/formal/20261114-191512-method-screen-qwen3vl-main-return-c44dfb.20261114-191512-c7fd09.launcher.log), [status](logs/profile/formal/20261114-191512-method-screen-qwen3vl-main-return-c44dfb.20261114-191512-c7fd09.status).

### debug: agent-sd-method `20261114-223419-gemma-rectifier-eagle3-f09079`

Train the C3 visual-gated rectifier of the Gemma 4 eagle3 drafter (frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/debug/agent-sd-method/20261114-223419-gemma-rectifier-eagle3-f09079/run.json), [summary](experiments/debug/agent-sd-method/20261114-223419-gemma-rectifier-eagle3-f09079/summary.json), [log](logs/train/debug/20261114-223419-gemma-rectifier-eagle3-f09079.20261114-223419-614bae.launcher.log), [status](logs/train/debug/20261114-223419-gemma-rectifier-eagle3-f09079.20261114-223419-614bae.status).

Result: keep (best epoch 5). Teacher-forced val accepted length, uncorrected to C3: macro 4.05 to 4.65; BALROG 2.46 to 3.64, Sokoban 5.69 to 6.26, Crafter 5.52 to 5.82, OSWorld 2.51 to 2.88.

### debug: agent-sd-method `20261114-230721-gemma-rectifier-dflash-b5352c`

Train the C3 visual-gated rectifier of the Gemma 4 dflash drafter (frozen drafter, multi-depth loss) and apply the offline rule. docs/research/gemma-agent-sd-check.md section 9. [run](experiments/debug/agent-sd-method/20261114-230721-gemma-rectifier-dflash-b5352c/run.json), [summary](experiments/debug/agent-sd-method/20261114-230721-gemma-rectifier-dflash-b5352c/summary.json), [log](logs/train/debug/20261114-230721-gemma-rectifier-dflash-b5352c.20261114-230721-5619c1.launcher.log), [status](logs/train/debug/20261114-230721-gemma-rectifier-dflash-b5352c.20261114-230721-5619c1.status).

Result: keep (best epoch 8). Teacher-forced val accepted length, uncorrected to C3: macro 3.79 to 4.41; BALROG 2.77 to 3.51, Sokoban 4.95 to 5.83, Crafter 5.16 to 5.69, OSWorld 2.27 to 2.60.

### formal: agent-sd-method `20261114-234940-method-screen-main-return-table-c3095d`

Method screening (main-return-table variants, 50 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261114-234940-method-screen-main-return-table-c3095d/run.json), [summary](experiments/formal/agent-sd-method/20261114-234940-method-screen-main-return-table-c3095d/summary.json), [log](logs/profile/formal/20261114-234940-method-screen-main-return-table-c3095d.20261114-234940-0e2522.launcher.log), [status](logs/profile/formal/20261114-234940-method-screen-main-return-table-c3095d.20261114-234940-0e2522.status).

### debug: agent-sd-method `20261115-000118-gemma-c3-check-67e346`

Gemma 4 12B: does the C3 visual-gated rectifier improve ReTurn C1+C2 for dflash, eagle3 on 32 borrowed agent requests? docs/research/gemma-agent-sd-check.md section 9. [run](experiments/debug/agent-sd-method/20261115-000118-gemma-c3-check-67e346/run.json), [summary](experiments/debug/agent-sd-method/20261115-000118-gemma-c3-check-67e346/summary.json), [log](logs/eval/debug/20261115-000118-gemma-c3-check-67e346.20261115-000118-a02dc2.launcher.log), [status](logs/eval/debug/20261115-000118-gemma-c3-check-67e346.20261115-000118-a02dc2.status).

Result: finished, 160/160 records. C1+C2 to C1+C2+C3 per-token decode ratio: EAGLE-3 improved on all four benchmarks (1.07 to 1.11; accepted length 2.57 to 2.88; decode speedup over AR 2.42x to 2.61x); DFlash flat on all four (0.96 to 1.04; accepted length 2.42 to 2.49; 3.00x to 3.19x), BALROG slightly lower.

### formal: agent-sd-method `20261115-023954-method-screen-main-return-table-0aaf7c`

Method screening (main-return-table variants, 50 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261115-023954-method-screen-main-return-table-0aaf7c/run.json), [summary](experiments/formal/agent-sd-method/20261115-023954-method-screen-main-return-table-0aaf7c/summary.json), [log](logs/profile/formal/20261115-023954-method-screen-main-return-table-0aaf7c.20261115-023954-4eaf72.launcher.log), [status](logs/profile/formal/20261115-023954-method-screen-main-return-table-0aaf7c.20261115-023954-4eaf72.status).

### formal: agent-sd-method `20261115-145301-method-screen-main-return-table-5f045b`

Method screening (main-return-table variants, 50 tasks, trajectory turns): drafter variants for HiViS and MSD on Qwen2.5-VL-7B; target unchanged, outputs must equal AR. [run](experiments/formal/agent-sd-method/20261115-145301-method-screen-main-return-table-5f045b/run.json), [summary](experiments/formal/agent-sd-method/20261115-145301-method-screen-main-return-table-5f045b/summary.json), [log](logs/profile/formal/20261115-145301-method-screen-main-return-table-5f045b.20261115-145301-6b5f09.launcher.log), [status](logs/profile/formal/20261115-145301-method-screen-main-return-table-5f045b.20261115-145301-6b5f09.status).

### smoke: agent-sd-method `20261115-153746-gemma-own-main-balrog-4381d5`

Gemma own-history balrog: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-balrog-4381d5/run.json), [summary](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-balrog-4381d5/summary.json), [log](logs/eval/smoke/20261115-153746-gemma-own-main-balrog-4381d5.20261115-153746-3f46f5.launcher.log), [status](logs/eval/smoke/20261115-153746-gemma-own-main-balrog-4381d5.20261115-153746-3f46f5.status).

### smoke: agent-sd-method `20261115-153746-gemma-own-main-sokoban-c81a83`

Gemma own-history sokoban: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-sokoban-c81a83/run.json), [summary](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-sokoban-c81a83/summary.json), [log](logs/eval/smoke/20261115-153746-gemma-own-main-sokoban-c81a83.20261115-153746-f39cd1.launcher.log), [status](logs/eval/smoke/20261115-153746-gemma-own-main-sokoban-c81a83.20261115-153746-f39cd1.status).

### smoke: agent-sd-method `20261115-153747-gemma-own-main-crafter-ebd7dd`

Gemma own-history crafter: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-crafter-ebd7dd/run.json), [summary](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-crafter-ebd7dd/summary.json), [log](logs/eval/smoke/20261115-153747-gemma-own-main-crafter-ebd7dd.20261115-153747-24b30a.launcher.log), [status](logs/eval/smoke/20261115-153747-gemma-own-main-crafter-ebd7dd.20261115-153747-24b30a.status).

### smoke: agent-sd-method `20261115-153747-gemma-own-main-osworld-d34226`

Gemma own-history osworld: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-osworld-d34226/run.json), [summary](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-osworld-d34226/summary.json), [log](logs/eval/smoke/20261115-153747-gemma-own-main-osworld-d34226.20261115-153747-561298.launcher.log), [status](logs/eval/smoke/20261115-153747-gemma-own-main-osworld-d34226.20261115-153747-561298.status).

### formal: agent-sd-method `20261115-153747-gemma-own-main-balrog-517533`

Gemma own-history balrog: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/run.json), [summary](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/summary.json), [log](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261115-153747-f099dd.launcher.log), [status](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261115-153747-f099dd.status).

### formal: agent-sd-method `20261115-153748-gemma-own-main-sokoban-6c1058`

Gemma own-history sokoban: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/run.json), [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/summary.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261115-153748-d7d7ec.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261115-153748-d7d7ec.status).

### formal: agent-sd-method `20261115-153748-gemma-own-main-crafter-1570d4`

Gemma own-history crafter: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/run.json), [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/summary.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261115-153748-694a6c.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261115-153748-694a6c.status).

### formal: agent-sd-method `20261115-153748-gemma-own-main-osworld-2cabf7`

Gemma own-history osworld: collect trajectories, freeze them and measure AR, EAGLE-3, DFlash and both complete C1+C2+C3 ReTurn variants. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/run.json), [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/summary.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261115-153748-e70c2d.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261115-153748-e70c2d.status).

### formal: agent-sd-method `20261115-153745-gemma-main-pipeline-a4ed17`

Smoke-gated Gemma own-history main tables: four benchmarks, 50 held-out long trajectories each, 8 midpoint turns, AR and two drafters with/without complete ReTurn. [run](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/run.json), [summary](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/summary.json), [log](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261115-153745-b0cc3c.launcher.log), [status](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261115-153745-b0cc3c.status).

- `20261115-153746-gemma-own-main-balrog-4381d5`: completed; [summary](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-balrog-4381d5/summary.json).

- `20261115-153746-gemma-own-main-sokoban-c81a83`: completed; [summary](experiments/smoke/agent-sd-method/20261115-153746-gemma-own-main-sokoban-c81a83/summary.json).

- `20261115-153745-gemma-main-pipeline-a4ed17`: failed; [summary](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/summary.json).

- `20261115-153747-gemma-own-main-crafter-ebd7dd`: completed; [summary](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-crafter-ebd7dd/summary.json).

- `20261115-153745-gemma-main-pipeline-a4ed17`: 调度器于 15:44 续跑，子实验未中断；[当前启动日志](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261115-154420-6042cc.launcher.log)、[当前状态文件](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261115-154420-6042cc.status)。修复了模型切换期间的任务级占卡判断，原始启动记录保留在 run.json 的 launches。

- `20261115-153747-gemma-own-main-osworld-d34226`: completed; [summary](experiments/smoke/agent-sd-method/20261115-153747-gemma-own-main-osworld-d34226/summary.json).

- `20261115-153745-gemma-main-pipeline-a4ed17`: 2026-11-15 15:48 四个 smoke、40 条记录全部通过；BALROG formal 517533 已开始采集，其余 formal 排队，自动采集→冻结→测速。[实时状态](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/results/state.json)。

- `20261115-153748-gemma-own-main-sokoban-6c1058`: failed; [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/summary.json).

- `20261115-153748-gemma-own-main-crafter-1570d4`: failed; [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/summary.json).

- `20261115-153747-gemma-own-main-balrog-517533`: failed; [summary](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/summary.json).

### smoke: agent-sd-method `20261116-095214-gemma-paired-long-recovery-e5f2ee`

Validate two-GPU Gemma on all three actual failed long requests and a 57K-token capacity probe; AR, EAGLE-3, DFlash and complete ReTurn share the same split target. [run](experiments/smoke/agent-sd-method/20261116-095214-gemma-paired-long-recovery-e5f2ee/run.json), [summary](experiments/smoke/agent-sd-method/20261116-095214-gemma-paired-long-recovery-e5f2ee/summary.json), [log](logs/profile/smoke/20261116-095214-gemma-paired-long-recovery-e5f2ee.20261116-095214-27fd3c.launcher.log), [status](logs/profile/smoke/20261116-095214-gemma-paired-long-recovery-e5f2ee.20261116-095214-27fd3c.status).

### debug: agent-sd-method `20261116-095732-gemma-prefix-recovery-audit-6e4ea2`

CPU reconstruction of the three interrupted Gemma environments: replay only cached own replies, compare every prompt and image hash, stop at the exact previously failing request. [run](experiments/debug/agent-sd-method/20261116-095732-gemma-prefix-recovery-audit-6e4ea2/run.json), [summary](experiments/debug/agent-sd-method/20261116-095732-gemma-prefix-recovery-audit-6e4ea2/summary.json), [log](logs/data/debug/20261116-095732-gemma-prefix-recovery-audit-6e4ea2.20261116-095732-104ae3.launcher.log), [status](logs/data/debug/20261116-095732-gemma-prefix-recovery-audit-6e4ea2.20261116-095732-104ae3.status).

### debug: agent-sd-method `20261116-100956-gemma-recovery-dispatch-64ce91`

Wait for the 12-record paired long-request smoke, explicitly resume the original Gemma formal runs, and verify the first new formal response. This debug job measures no model performance. [run](experiments/debug/agent-sd-method/20261116-100956-gemma-recovery-dispatch-64ce91/run.json), [summary](experiments/debug/agent-sd-method/20261116-100956-gemma-recovery-dispatch-64ce91/summary.json), [log](logs/profile/debug/20261116-100956-gemma-recovery-dispatch-64ce91.20261116-100956-1900f6.launcher.log), [status](logs/profile/debug/20261116-100956-gemma-recovery-dispatch-64ce91.20261116-100956-1900f6.status).

- `20261115-153747-gemma-own-main-balrog-517533` resumed 20261116-103129-afb770: Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and replay verified cached prefixes of interrupted tasks. Paired long-request smoke: 20261116-095214-gemma-paired-long-recovery-e5f2ee. [run](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/run.json), [log](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261116-103129-afb770.launcher.log), [status](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261116-103129-afb770.status).

- `20261115-153748-gemma-own-main-sokoban-6c1058` resumed 20261116-103129-634871: Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and replay verified cached prefixes of interrupted tasks. Paired long-request smoke: 20261116-095214-gemma-paired-long-recovery-e5f2ee. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261116-103129-634871.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261116-103129-634871.status).

- `20261115-153748-gemma-own-main-crafter-1570d4` resumed 20261116-103129-36ef27: Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and replay verified cached prefixes of interrupted tasks. Paired long-request smoke: 20261116-095214-gemma-paired-long-recovery-e5f2ee. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261116-103129-36ef27.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261116-103129-36ef27.status).

- `20261115-153748-gemma-own-main-osworld-2cabf7` resumed 20261116-103129-bb0350: Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and replay verified cached prefixes of interrupted tasks. Paired long-request smoke: 20261116-095214-gemma-paired-long-recovery-e5f2ee. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261116-103129-bb0350.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261116-103129-bb0350.status).

- `20261115-153745-gemma-main-pipeline-a4ed17` resumed 20261116-103129-08cad7: Recover single-GPU long-prefill OOM with 24/24 target split; retain completed formal histories and replay verified cached prefixes of interrupted tasks. Paired long-request smoke: 20261116-095214-gemma-paired-long-recovery-e5f2ee. [run](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/run.json), [log](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261116-103129-08cad7.launcher.log), [status](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261116-103129-08cad7.status).

- `20261116-100956-gemma-recovery-dispatch-64ce91`: recovery dispatch passed; [summary](experiments/debug/agent-sd-method/20261116-100956-gemma-recovery-dispatch-64ce91/summary.json), [state](experiments/debug/agent-sd-method/20261116-100956-gemma-recovery-dispatch-64ce91/results/state.json).

### debug: agent-sd-method `20261117-084055-gemma-rollout-cost-audit-9e5796`

Explain current Gemma collection latency using existing formal traces: preprocessing, full-history prefill, decoding and cleanup, plus the two-GPU placement mechanism. [run](experiments/debug/agent-sd-method/20261117-084055-gemma-rollout-cost-audit-9e5796/run.json), [summary](experiments/debug/agent-sd-method/20261117-084055-gemma-rollout-cost-audit-9e5796/summary.json), [log](logs/profile/debug/20261117-084055-gemma-rollout-cost-audit-9e5796.20261117-084055-037267.launcher.log), [status](logs/profile/debug/20261117-084055-gemma-rollout-cost-audit-9e5796.20261117-084055-037267.status).

- `20261117-084055-gemma-rollout-cost-audit-9e5796`: completed; [summary](experiments/debug/agent-sd-method/20261117-084055-gemma-rollout-cost-audit-9e5796/summary.json).

### smoke: agent-sd-method `20261117-085253-gemma-round-cache-short-492704`

Validate verified prompt-prefix KV/feature reuse for Gemma plain-DFlash collection; measure cold versus warm requests without changing formal cold-request main-table timing. [run](experiments/smoke/agent-sd-method/20261117-085253-gemma-round-cache-short-492704/run.json), [summary](experiments/smoke/agent-sd-method/20261117-085253-gemma-round-cache-short-492704/summary.json), [log](logs/profile/smoke/20261117-085253-gemma-round-cache-short-492704.20261117-085253-ea18f9.launcher.log), [status](logs/profile/smoke/20261117-085253-gemma-round-cache-short-492704.20261117-085253-ea18f9.status).

- `20261117-085253-gemma-round-cache-short-492704`: failed; [summary](experiments/smoke/agent-sd-method/20261117-085253-gemma-round-cache-short-492704/summary.json).

### smoke: agent-sd-method `20261117-085850-gemma-round-cache-short-a4b7c0`

Validate verified prompt-prefix KV/feature reuse for Gemma plain-DFlash collection; measure cold versus warm requests without changing formal cold-request main-table timing. [run](experiments/smoke/agent-sd-method/20261117-085850-gemma-round-cache-short-a4b7c0/run.json), [summary](experiments/smoke/agent-sd-method/20261117-085850-gemma-round-cache-short-a4b7c0/summary.json), [log](logs/profile/smoke/20261117-085850-gemma-round-cache-short-a4b7c0.20261117-085850-41917b.launcher.log), [status](logs/profile/smoke/20261117-085850-gemma-round-cache-short-a4b7c0.20261117-085850-41917b.status).

- `20261117-085850-gemma-round-cache-short-a4b7c0`: completed; [summary](experiments/smoke/agent-sd-method/20261117-085850-gemma-round-cache-short-a4b7c0/summary.json).

### smoke: agent-sd-method `20261117-090141-gemma-round-cache-float32-short-9b126c`

Validate verified prompt-prefix KV/feature reuse for Gemma plain-DFlash collection; measure cold versus warm requests without changing formal cold-request main-table timing. [run](experiments/smoke/agent-sd-method/20261117-090141-gemma-round-cache-float32-short-9b126c/run.json), [summary](experiments/smoke/agent-sd-method/20261117-090141-gemma-round-cache-float32-short-9b126c/summary.json), [log](logs/profile/smoke/20261117-090141-gemma-round-cache-float32-short-9b126c.20261117-090141-3c7f0d.launcher.log), [status](logs/profile/smoke/20261117-090141-gemma-round-cache-float32-short-9b126c.20261117-090141-3c7f0d.status).

### smoke: agent-sd-method `20261117-090226-gemma-fp32-paired-capacity-2e10d1`

Check two-GPU FP32 memory capacity and all five formal methods before user-requested FP32 continuation. [run](experiments/smoke/agent-sd-method/20261117-090226-gemma-fp32-paired-capacity-2e10d1/run.json), [summary](experiments/smoke/agent-sd-method/20261117-090226-gemma-fp32-paired-capacity-2e10d1/summary.json), [log](logs/profile/smoke/20261117-090226-gemma-fp32-paired-capacity-2e10d1.20261117-090226-f5401d.launcher.log), [status](logs/profile/smoke/20261117-090226-gemma-fp32-paired-capacity-2e10d1.20261117-090226-f5401d.status).

- `20261117-090141-gemma-round-cache-float32-short-9b126c`: completed; [summary](experiments/smoke/agent-sd-method/20261117-090141-gemma-round-cache-float32-short-9b126c/summary.json).

- `20261115-153747-gemma-own-main-balrog-517533` resumed 20261117-090530-a9be06: 2026-11-17 user reverted the FP32 request to BF16 and accepts numerical output differences. Resume unchanged paired BF16 collection after the controlled precision-check pause; preserve and validate saved prefixes.. [run](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/run.json), [log](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261117-090530-a9be06.launcher.log), [status](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261117-090530-a9be06.status).

- `20261115-153748-gemma-own-main-sokoban-6c1058` resumed 20261117-090530-2ccc66: 2026-11-17 user reverted the FP32 request to BF16 and accepts numerical output differences. Resume unchanged paired BF16 collection after the controlled precision-check pause; preserve and validate saved prefixes.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261117-090530-2ccc66.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261117-090530-2ccc66.status).

- `20261115-153748-gemma-own-main-crafter-1570d4` resumed 20261117-090530-c93506: 2026-11-17 user reverted the FP32 request to BF16 and accepts numerical output differences. Resume unchanged paired BF16 collection after the controlled precision-check pause; preserve and validate saved prefixes.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261117-090530-c93506.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261117-090530-c93506.status).

- `20261115-153748-gemma-own-main-osworld-2cabf7` resumed 20261117-090531-9d2012: 2026-11-17 user reverted the FP32 request to BF16 and accepts numerical output differences. Resume unchanged paired BF16 collection after the controlled precision-check pause; preserve and validate saved prefixes.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261117-090531-9d2012.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261117-090531-9d2012.status).

- `20261115-153745-gemma-main-pipeline-a4ed17` resumed 20261117-090531-ff52cf: 2026-11-17 user reverted the FP32 request to BF16 and accepts numerical output differences. Resume unchanged paired BF16 collection after the controlled precision-check pause; preserve and validate saved prefixes.. [run](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/run.json), [log](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261117-090531-ff52cf.launcher.log), [status](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261117-090531-ff52cf.status).

### debug: agent-sd-method `20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a`

Validate verified prompt-prefix KV/feature reuse for Gemma plain-DFlash collection; measure cold versus warm requests without changing formal cold-request main-table timing. [run](experiments/debug/agent-sd-method/20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a/run.json), [summary](experiments/debug/agent-sd-method/20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a/summary.json), [log](logs/profile/debug/20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a.20261117-090532-b9cff4.launcher.log), [status](logs/profile/debug/20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a.20261117-090532-b9cff4.status).

### smoke: agent-sd-method `20261117-090839-gemma-cache-stream-trajectory-803228`

Validate complete sequential prefix reuse, process protocol and task reset through the actual cached collection worker; after the four-benchmark long-request gate. [run](experiments/smoke/agent-sd-method/20261117-090839-gemma-cache-stream-trajectory-803228/run.json), [summary](experiments/smoke/agent-sd-method/20261117-090839-gemma-cache-stream-trajectory-803228/summary.json), [log](logs/profile/smoke/20261117-090839-gemma-cache-stream-trajectory-803228.20261117-090839-ab2cb1.launcher.log), [status](logs/profile/smoke/20261117-090839-gemma-cache-stream-trajectory-803228.20261117-090839-ab2cb1.status).

### debug: agent-sd-method `20261117-091113-gemma-cache-handover-aaa457`

After bounded cache validation, resume unfinished formal collections with verified prefix reuse and three GPU pairs; retain original BF16 five-method cold-request measurement. [run](experiments/debug/agent-sd-method/20261117-091113-gemma-cache-handover-aaa457/run.json), [summary](experiments/debug/agent-sd-method/20261117-091113-gemma-cache-handover-aaa457/summary.json), [log](logs/profile/debug/20261117-091113-gemma-cache-handover-aaa457.20261117-091113-93a917.launcher.log), [status](logs/profile/debug/20261117-091113-gemma-cache-handover-aaa457.20261117-091113-93a917.status).

- `20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a`: completed; [summary](experiments/debug/agent-sd-method/20261117-090532-gemma-round-cache-bfloat16-long-d1ea1a/summary.json).

- `20261117-090839-gemma-cache-stream-trajectory-803228`: passed; [summary](experiments/smoke/agent-sd-method/20261117-090839-gemma-cache-stream-trajectory-803228/summary.json).

- `20261115-153747-gemma-own-main-balrog-517533` resumed 20261117-092848-645298: User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. Five-method cold-request measurement inputs/configs remain unchanged.. [run](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/run.json), [log](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261117-092848-645298.launcher.log), [status](logs/eval/formal/20261115-153747-gemma-own-main-balrog-517533.20261117-092848-645298.status).

- `20261115-153748-gemma-own-main-sokoban-6c1058` resumed 20261117-092850-eb9215: User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. Five-method cold-request measurement inputs/configs remain unchanged.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261117-092850-eb9215.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-sokoban-6c1058.20261117-092850-eb9215.status).

- `20261115-153748-gemma-own-main-crafter-1570d4` resumed 20261117-092850-92ec33: User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. Five-method cold-request measurement inputs/configs remain unchanged.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261117-092850-92ec33.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-crafter-1570d4.20261117-092850-92ec33.status).

- `20261115-153748-gemma-own-main-osworld-2cabf7` resumed 20261117-092851-4c9016: User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. Five-method cold-request measurement inputs/configs remain unchanged.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261117-092851-4c9016.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261117-092851-4c9016.status).

- `20261115-153745-gemma-main-pipeline-a4ed17` resumed 20261117-092852-ca0f71: User-authorized BF16 collection prefix reuse after long-cache and stream-trajectory checks; numerical output differences reported only. Extra GPU pair 4/5 authorized 2026-11-17. Five-method cold-request measurement inputs/configs remain unchanged.. [run](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/run.json), [log](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261117-092852-ca0f71.launcher.log), [status](logs/profile/formal/20261115-153745-gemma-main-pipeline-a4ed17.20261117-092852-ca0f71.status).

- `20261117-091113-gemma-cache-handover-aaa457`: completed; [summary](experiments/debug/agent-sd-method/20261117-091113-gemma-cache-handover-aaa457/summary.json).

- `20261117-091113-gemma-cache-handover-aaa457`: three live formal cached workers verified at 2026-11-17T09:37:05.729618+08:00; [evidence](experiments/debug/agent-sd-method/20261117-091113-gemma-cache-handover-aaa457/results/production-verification.json).

### formal: agent-sd-method `20261117-140810-trajectory-summary-qwen25-50-5a5120`

Whole-trajectory main table and per-turn curve across runs: 20261114-234940-method-screen-main-return-table-c3095d, 20261114-022733-method-screen-main-return-table-43fd10, 20261115-023954-method-screen-main-return-table-0aaf7c, 20261115-145301-method-screen-main-return-table-5f045b [run](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen25-50-5a5120/run.json), [summary](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen25-50-5a5120/summary.json), [log](logs/eval/formal/20261117-140810-trajectory-summary-qwen25-50-5a5120.20261117-140810-a2d517.launcher.log), [status](logs/eval/formal/20261117-140810-trajectory-summary-qwen25-50-5a5120.20261117-140810-a2d517.status).

### formal: agent-sd-method `20261117-140810-trajectory-summary-qwen3vl-50-71a1d8`

Whole-trajectory main table and per-turn curve across runs: 20261114-191512-method-screen-qwen3vl-main-return-c44dfb, 20261114-015912-method-screen-qwen3vl-main-return-611733 [run](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen3vl-50-71a1d8/run.json), [summary](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen3vl-50-71a1d8/summary.json), [log](logs/eval/formal/20261117-140810-trajectory-summary-qwen3vl-50-71a1d8.20261117-140810-2be176.launcher.log), [status](logs/eval/formal/20261117-140810-trajectory-summary-qwen3vl-50-71a1d8.20261117-140810-2be176.status).

- `20261117-140810-trajectory-summary-qwen25-50-5a5120`: completed; [summary](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen25-50-5a5120/summary.json).

### formal: agent-sd-method `20261117-140811-trajectory-summary-qwen25-24-ablation-07d391`

Whole-trajectory main table and per-turn curve across runs: 20261112-150359-method-screen-main-return-c0bd36, 20261112-221346-method-screen-main-return-676b01, 20261112-150718-method-screen-main-return-c4c483 [run](experiments/formal/agent-sd-method/20261117-140811-trajectory-summary-qwen25-24-ablation-07d391/run.json), [summary](experiments/formal/agent-sd-method/20261117-140811-trajectory-summary-qwen25-24-ablation-07d391/summary.json), [log](logs/eval/formal/20261117-140811-trajectory-summary-qwen25-24-ablation-07d391.20261117-140811-c366d9.launcher.log), [status](logs/eval/formal/20261117-140811-trajectory-summary-qwen25-24-ablation-07d391.20261117-140811-c366d9.status).

- `20261117-140810-trajectory-summary-qwen3vl-50-71a1d8`: completed; [summary](experiments/formal/agent-sd-method/20261117-140810-trajectory-summary-qwen3vl-50-71a1d8/summary.json).

- `20261117-140811-trajectory-summary-qwen25-24-ablation-07d391`: completed; [summary](experiments/formal/agent-sd-method/20261117-140811-trajectory-summary-qwen25-24-ablation-07d391/summary.json).

### formal: paper-figures `20261117-141814-paper-figures-unified-style-2460bb`

All paper figures redrawn in the shared figure style; no model calls. [run](experiments/formal/paper-figures/20261117-141814-paper-figures-unified-style-2460bb/run.json), [summary](experiments/formal/paper-figures/20261117-141814-paper-figures-unified-style-2460bb/summary.json), [figures](experiments/formal/paper-figures/20261117-141814-paper-figures-unified-style-2460bb/figures/README.md), [log](logs/other/formal/20261117-141814-paper-figures-unified-style-2460bb.20261117-141814-5be804.launcher.log), [status](logs/other/formal/20261117-141814-paper-figures-unified-style-2460bb.20261117-141814-5be804.status).

### smoke: agent-sd-method `20261118-105941-gemma-osworld-batch-queue-8a460d`

CPU replay of three scheduling blocks, including delayed pair release, fixed candidate selection, error rejection and exact equality of final metrics. [run](experiments/smoke/agent-sd-method/20261118-105941-gemma-osworld-batch-queue-8a460d/run.json), [summary](experiments/smoke/agent-sd-method/20261118-105941-gemma-osworld-batch-queue-8a460d/summary.json), [log](logs/profile/smoke/20261118-105941-gemma-osworld-batch-queue-8a460d.20261118-105941-ed179e.launcher.log), [status](logs/profile/smoke/20261118-105941-gemma-osworld-batch-queue-8a460d.20261118-105941-ed179e.status).

- `20261118-105941-gemma-osworld-batch-queue-8a460d`: completed; [summary](experiments/smoke/agent-sd-method/20261118-105941-gemma-osworld-batch-queue-8a460d/summary.json).

- `20261115-153748-gemma-own-main-osworld-2cabf7` resumed 20261118-105947-ddf7a1: User requested shorter batch completion on GPUs 0 through 5. Use separate BF16 collection workers after a bounded capacity check and assign intact five-method request blocks to released A40 pairs. Original active benchmark sessions stay in place.. [run](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/run.json), [log](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261118-105947-ddf7a1.launcher.log), [status](logs/eval/formal/20261115-153748-gemma-own-main-osworld-2cabf7.20261118-105947-ddf7a1.status).

- `20261115-153747-gemma-own-main-balrog-517533`: completed; [summary](experiments/formal/agent-sd-method/20261115-153747-gemma-own-main-balrog-517533/summary.json).

### smoke: agent-sd-method `20261118-121230-gemma-osworld-paired-shard-c367dd`

gemma-osworld-paired-shard [run](experiments/smoke/agent-sd-method/20261118-121230-gemma-osworld-paired-shard-c367dd/run.json), [summary](experiments/smoke/agent-sd-method/20261118-121230-gemma-osworld-paired-shard-c367dd/summary.json), [log](logs/eval/smoke/20261118-121230-gemma-osworld-paired-shard-c367dd.20261118-121230-e246b8.launcher.log), [status](logs/eval/smoke/20261118-121230-gemma-osworld-paired-shard-c367dd.20261118-121230-e246b8.status).

- `20261118-121230-gemma-osworld-paired-shard-c367dd`: completed; [summary](experiments/smoke/agent-sd-method/20261118-121230-gemma-osworld-paired-shard-c367dd/summary.json).

### smoke: agent-sd-method `20261118-121311-gemma-osworld-single-cache-4f6436`

gemma-osworld-single-cache [run](experiments/smoke/agent-sd-method/20261118-121311-gemma-osworld-single-cache-4f6436/run.json), [summary](experiments/smoke/agent-sd-method/20261118-121311-gemma-osworld-single-cache-4f6436/summary.json), [log](logs/eval/smoke/20261118-121311-gemma-osworld-single-cache-4f6436.20261118-121311-758509.launcher.log), [status](logs/eval/smoke/20261118-121311-gemma-osworld-single-cache-4f6436.20261118-121311-758509.status).

- `20261118-121311-gemma-osworld-single-cache-4f6436`: completed; [summary](experiments/smoke/agent-sd-method/20261118-121311-gemma-osworld-single-cache-4f6436/summary.json).

### formal: agent-sd-method `20261118-121517-gemma-osworld-collect-a2e4a7`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-a2e4a7/run.json), [summary](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-a2e4a7/summary.json), [log](logs/eval/formal/20261118-121517-gemma-osworld-collect-a2e4a7.20261118-121517-cf33d4.launcher.log), [status](logs/eval/formal/20261118-121517-gemma-osworld-collect-a2e4a7.20261118-121517-cf33d4.status).

### formal: agent-sd-method `20261118-121517-gemma-osworld-collect-e9deda`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-e9deda/run.json), [summary](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-e9deda/summary.json), [log](logs/eval/formal/20261118-121517-gemma-osworld-collect-e9deda.20261118-121517-8d345f.launcher.log), [status](logs/eval/formal/20261118-121517-gemma-osworld-collect-e9deda.20261118-121517-8d345f.status).

- `20261118-121517-gemma-osworld-collect-e9deda`: completed; [summary](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-e9deda/summary.json).

- `20261118-121517-gemma-osworld-collect-a2e4a7`: completed; [summary](experiments/formal/agent-sd-method/20261118-121517-gemma-osworld-collect-a2e4a7/summary.json).

### formal: agent-sd-method `20261118-160854-gemma-osworld-collect-ab60c8`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-160854-gemma-osworld-collect-ab60c8/run.json), [summary](experiments/formal/agent-sd-method/20261118-160854-gemma-osworld-collect-ab60c8/summary.json), [log](logs/eval/formal/20261118-160854-gemma-osworld-collect-ab60c8.20261118-160854-c075bd.launcher.log), [status](logs/eval/formal/20261118-160854-gemma-osworld-collect-ab60c8.20261118-160854-c075bd.status).

### formal: agent-sd-method `20261118-160855-gemma-osworld-collect-ff293e`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-160855-gemma-osworld-collect-ff293e/run.json), [summary](experiments/formal/agent-sd-method/20261118-160855-gemma-osworld-collect-ff293e/summary.json), [log](logs/eval/formal/20261118-160855-gemma-osworld-collect-ff293e.20261118-160855-c11f38.launcher.log), [status](logs/eval/formal/20261118-160855-gemma-osworld-collect-ff293e.20261118-160855-c11f38.status).

- `20261118-160855-gemma-osworld-collect-ff293e`: completed; [summary](experiments/formal/agent-sd-method/20261118-160855-gemma-osworld-collect-ff293e/summary.json).

- `20261118-160854-gemma-osworld-collect-ab60c8`: completed; [summary](experiments/formal/agent-sd-method/20261118-160854-gemma-osworld-collect-ab60c8/summary.json).

### formal: agent-sd-method `20261118-165336-gemma-osworld-collect-5567cf`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-165336-gemma-osworld-collect-5567cf/run.json), [summary](experiments/formal/agent-sd-method/20261118-165336-gemma-osworld-collect-5567cf/summary.json), [log](logs/eval/formal/20261118-165336-gemma-osworld-collect-5567cf.20261118-165337-4054bc.launcher.log), [status](logs/eval/formal/20261118-165336-gemma-osworld-collect-5567cf.20261118-165337-4054bc.status).

### formal: agent-sd-method `20261118-165337-gemma-osworld-collect-02db50`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-165337-gemma-osworld-collect-02db50/run.json), [summary](experiments/formal/agent-sd-method/20261118-165337-gemma-osworld-collect-02db50/summary.json), [log](logs/eval/formal/20261118-165337-gemma-osworld-collect-02db50.20261118-165337-32d4ae.launcher.log), [status](logs/eval/formal/20261118-165337-gemma-osworld-collect-02db50.20261118-165337-32d4ae.status).

- `20261118-165337-gemma-osworld-collect-02db50`: completed; [summary](experiments/formal/agent-sd-method/20261118-165337-gemma-osworld-collect-02db50/summary.json).

- `20261118-165336-gemma-osworld-collect-5567cf`: completed; [summary](experiments/formal/agent-sd-method/20261118-165336-gemma-osworld-collect-5567cf/summary.json).

### formal: agent-sd-method `20261118-171736-gemma-osworld-collect-f80914`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-f80914/run.json), [summary](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-f80914/summary.json), [log](logs/eval/formal/20261118-171736-gemma-osworld-collect-f80914.20261118-171736-d34c9a.launcher.log), [status](logs/eval/formal/20261118-171736-gemma-osworld-collect-f80914.20261118-171736-d34c9a.status).

### formal: agent-sd-method `20261118-171736-gemma-osworld-collect-4be946`

gemma-osworld-collect [run](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-4be946/run.json), [summary](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-4be946/summary.json), [log](logs/eval/formal/20261118-171736-gemma-osworld-collect-4be946.20261118-171736-6a445c.launcher.log), [status](logs/eval/formal/20261118-171736-gemma-osworld-collect-4be946.20261118-171736-6a445c.status).

- `20261118-171736-gemma-osworld-collect-4be946`: completed; [summary](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-4be946/summary.json).

- `20261118-171736-gemma-osworld-collect-f80914`: completed; [summary](experiments/formal/agent-sd-method/20261118-171736-gemma-osworld-collect-f80914/summary.json).

### formal: agent-sd-method `20261118-172857-gemma-osworld-requests-000-783376`

gemma-osworld-requests-000 [run](experiments/formal/agent-sd-method/20261118-172857-gemma-osworld-requests-000-783376/run.json), [summary](experiments/formal/agent-sd-method/20261118-172857-gemma-osworld-requests-000-783376/summary.json), [log](logs/eval/formal/20261118-172857-gemma-osworld-requests-000-783376.20261118-172857-dfac29.launcher.log), [status](logs/eval/formal/20261118-172857-gemma-osworld-requests-000-783376.20261118-172857-dfac29.status).

- `20261115-153748-gemma-own-main-sokoban-6c1058`: completed; [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-sokoban-6c1058/summary.json).

### formal: agent-sd-method `20261118-195155-gemma-osworld-requests-040-eda420`

gemma-osworld-requests-040 [run](experiments/formal/agent-sd-method/20261118-195155-gemma-osworld-requests-040-eda420/run.json), [summary](experiments/formal/agent-sd-method/20261118-195155-gemma-osworld-requests-040-eda420/summary.json), [log](logs/eval/formal/20261118-195155-gemma-osworld-requests-040-eda420.20261118-195155-3fdaa8.launcher.log), [status](logs/eval/formal/20261118-195155-gemma-osworld-requests-040-eda420.20261118-195155-3fdaa8.status).

- `20261118-172857-gemma-osworld-requests-000-783376`: completed; [summary](experiments/formal/agent-sd-method/20261118-172857-gemma-osworld-requests-000-783376/summary.json).

### formal: agent-sd-method `20261118-200409-gemma-osworld-requests-080-1712d1`

gemma-osworld-requests-080 [run](experiments/formal/agent-sd-method/20261118-200409-gemma-osworld-requests-080-1712d1/run.json), [summary](experiments/formal/agent-sd-method/20261118-200409-gemma-osworld-requests-080-1712d1/summary.json), [log](logs/eval/formal/20261118-200409-gemma-osworld-requests-080-1712d1.20261118-200409-d1c29b.launcher.log), [status](logs/eval/formal/20261118-200409-gemma-osworld-requests-080-1712d1.20261118-200409-d1c29b.status).

### debug: agent-sd-method `20261118-204253-fetch-models-e487e8`

Fetch the two pinned Qwen3.5-9B baseline drafts from Hugging Face and verify every file. [run](experiments/debug/agent-sd-method/20261118-204253-fetch-models-e487e8/run.json), [summary](experiments/debug/agent-sd-method/20261118-204253-fetch-models-e487e8/summary.json), [log](logs/data/debug/20261118-204253-fetch-models-e487e8.20261118-204253-36409f.launcher.log), [status](logs/data/debug/20261118-204253-fetch-models-e487e8.20261118-204253-36409f.status).

### smoke: agent-sd-method `20261118-212546-qwen35-fp32-baselines-5b7884`

Check all four FP32 methods on two real multi-image development requests, including a long history, token equality, rejection rollback, precision and memory. [run](experiments/smoke/agent-sd-method/20261118-212546-qwen35-fp32-baselines-5b7884/run.json), [summary](experiments/smoke/agent-sd-method/20261118-212546-qwen35-fp32-baselines-5b7884/summary.json), [log](logs/eval/smoke/20261118-212546-qwen35-fp32-baselines-5b7884.20261118-212546-ef5fb0.launcher.log), [status](logs/eval/smoke/20261118-212546-qwen35-fp32-baselines-5b7884.20261118-212546-ef5fb0.status).

### formal: agent-sd-method `20261118-212546-qwen35-fp32-main-balrog-bf0293`

Qwen3.5-9B FP32 own-history balrog paired AR, EAGLE-3, DFlash, MMFlash. [run](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-balrog-bf0293/run.json), [summary](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-balrog-bf0293/summary.json), [log](logs/eval/formal/20261118-212546-qwen35-fp32-main-balrog-bf0293.20261118-212546-66b346.launcher.log), [status](logs/eval/formal/20261118-212546-qwen35-fp32-main-balrog-bf0293.20261118-212546-66b346.status).

### formal: agent-sd-method `20261118-212546-qwen35-fp32-main-sokoban-3db0d6`

Qwen3.5-9B FP32 own-history sokoban paired AR, EAGLE-3, DFlash, MMFlash. [run](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-sokoban-3db0d6/run.json), [summary](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-sokoban-3db0d6/summary.json), [log](logs/eval/formal/20261118-212546-qwen35-fp32-main-sokoban-3db0d6.20261118-212546-91cc62.launcher.log), [status](logs/eval/formal/20261118-212546-qwen35-fp32-main-sokoban-3db0d6.20261118-212546-91cc62.status).

### formal: agent-sd-method `20261118-212546-qwen35-fp32-main-crafter-2c96ca`

Qwen3.5-9B FP32 own-history crafter paired AR, EAGLE-3, DFlash, MMFlash. [run](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-crafter-2c96ca/run.json), [summary](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-crafter-2c96ca/summary.json), [log](logs/eval/formal/20261118-212546-qwen35-fp32-main-crafter-2c96ca.20261118-212546-2b9ab3.launcher.log), [status](logs/eval/formal/20261118-212546-qwen35-fp32-main-crafter-2c96ca.20261118-212546-2b9ab3.status).

### formal: agent-sd-method `20261118-212546-qwen35-fp32-main-osworld-b64d40`

Qwen3.5-9B FP32 own-history osworld paired AR, EAGLE-3, DFlash, MMFlash. [run](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-osworld-b64d40/run.json), [summary](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-osworld-b64d40/summary.json), [log](logs/eval/formal/20261118-212546-qwen35-fp32-main-osworld-b64d40.20261118-212546-e32535.launcher.log), [status](logs/eval/formal/20261118-212546-qwen35-fp32-main-osworld-b64d40.20261118-212546-e32535.status).

### formal: agent-sd-method `20261118-212546-qwen35-fp32-main-queue-051b5f`

Schedule FP32 Qwen3.5-9B held-out trajectories and paired measurements on GPU 0–5. [run](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-queue-051b5f/run.json), [summary](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-queue-051b5f/summary.json), [log](logs/eval/formal/20261118-212546-qwen35-fp32-main-queue-051b5f.20261118-212546-33bfe0.launcher.log), [status](logs/eval/formal/20261118-212546-qwen35-fp32-main-queue-051b5f.20261118-212546-33bfe0.status).

- `20261118-204253-fetch-models-e487e8` resumed 20261118-213654-9217f8: HTTP/2 interruption restarted a large weight from byte zero. Preserve the current prefix and resume from bounded HTTP ranges using 6 connections.. [run](experiments/debug/agent-sd-method/20261118-204253-fetch-models-e487e8/run.json), [log](logs/data/debug/20261118-204253-fetch-models-e487e8.20261118-213654-9217f8.launcher.log), [status](logs/data/debug/20261118-204253-fetch-models-e487e8.20261118-213654-9217f8.status).

- `20261118-200409-gemma-osworld-requests-080-1712d1`: completed; [summary](experiments/formal/agent-sd-method/20261118-200409-gemma-osworld-requests-080-1712d1/summary.json).

### formal: agent-sd-method `20261118-223419-gemma-osworld-requests-120-a8eb89`

gemma-osworld-requests-120 [run](experiments/formal/agent-sd-method/20261118-223419-gemma-osworld-requests-120-a8eb89/run.json), [summary](experiments/formal/agent-sd-method/20261118-223419-gemma-osworld-requests-120-a8eb89/summary.json), [log](logs/eval/formal/20261118-223419-gemma-osworld-requests-120-a8eb89.20261118-223419-878c74.launcher.log), [status](logs/eval/formal/20261118-223419-gemma-osworld-requests-120-a8eb89.20261118-223419-878c74.status).

- `20261118-195155-gemma-osworld-requests-040-eda420`: completed; [summary](experiments/formal/agent-sd-method/20261118-195155-gemma-osworld-requests-040-eda420/summary.json).

### formal: agent-sd-method `20261118-223717-gemma-osworld-requests-160-6f1393`

gemma-osworld-requests-160 [run](experiments/formal/agent-sd-method/20261118-223717-gemma-osworld-requests-160-6f1393/run.json), [summary](experiments/formal/agent-sd-method/20261118-223717-gemma-osworld-requests-160-6f1393/summary.json), [log](logs/eval/formal/20261118-223717-gemma-osworld-requests-160-6f1393.20261118-223717-1a969b.launcher.log), [status](logs/eval/formal/20261118-223717-gemma-osworld-requests-160-6f1393.20261118-223717-1a969b.status).

- `20261118-223717-gemma-osworld-requests-160-6f1393`: completed; [summary](experiments/formal/agent-sd-method/20261118-223717-gemma-osworld-requests-160-6f1393/summary.json).

### formal: agent-sd-method `20261119-011305-gemma-osworld-requests-200-4540e1`

gemma-osworld-requests-200 [run](experiments/formal/agent-sd-method/20261119-011305-gemma-osworld-requests-200-4540e1/run.json), [summary](experiments/formal/agent-sd-method/20261119-011305-gemma-osworld-requests-200-4540e1/summary.json), [log](logs/eval/formal/20261119-011305-gemma-osworld-requests-200-4540e1.20261119-011305-8a36fa.launcher.log), [status](logs/eval/formal/20261119-011305-gemma-osworld-requests-200-4540e1.20261119-011305-8a36fa.status).

- `20261118-223419-gemma-osworld-requests-120-a8eb89`: completed; [summary](experiments/formal/agent-sd-method/20261118-223419-gemma-osworld-requests-120-a8eb89/summary.json).

### formal: agent-sd-method `20261119-012749-gemma-osworld-requests-240-c0196c`

gemma-osworld-requests-240 [run](experiments/formal/agent-sd-method/20261119-012749-gemma-osworld-requests-240-c0196c/run.json), [summary](experiments/formal/agent-sd-method/20261119-012749-gemma-osworld-requests-240-c0196c/summary.json), [log](logs/eval/formal/20261119-012749-gemma-osworld-requests-240-c0196c.20261119-012749-984951.launcher.log), [status](logs/eval/formal/20261119-012749-gemma-osworld-requests-240-c0196c.20261119-012749-984951.status).

- `20261119-011305-gemma-osworld-requests-200-4540e1`: completed; [summary](experiments/formal/agent-sd-method/20261119-011305-gemma-osworld-requests-200-4540e1/summary.json).

### formal: agent-sd-method `20261119-034440-gemma-osworld-requests-280-8e6387`

gemma-osworld-requests-280 [run](experiments/formal/agent-sd-method/20261119-034440-gemma-osworld-requests-280-8e6387/run.json), [summary](experiments/formal/agent-sd-method/20261119-034440-gemma-osworld-requests-280-8e6387/summary.json), [log](logs/eval/formal/20261119-034440-gemma-osworld-requests-280-8e6387.20261119-034440-45fbb7.launcher.log), [status](logs/eval/formal/20261119-034440-gemma-osworld-requests-280-8e6387.20261119-034440-45fbb7.status).

- `20261115-153748-gemma-own-main-crafter-1570d4`: completed; [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-crafter-1570d4/summary.json).

### formal: agent-sd-method `20261119-034532-gemma-osworld-requests-320-de6f23`

gemma-osworld-requests-320 [run](experiments/formal/agent-sd-method/20261119-034532-gemma-osworld-requests-320-de6f23/run.json), [summary](experiments/formal/agent-sd-method/20261119-034532-gemma-osworld-requests-320-de6f23/summary.json), [log](logs/eval/formal/20261119-034532-gemma-osworld-requests-320-de6f23.20261119-034532-ca94d4.launcher.log), [status](logs/eval/formal/20261119-034532-gemma-osworld-requests-320-de6f23.20261119-034532-ca94d4.status).

- `20261119-012749-gemma-osworld-requests-240-c0196c`: completed; [summary](experiments/formal/agent-sd-method/20261119-012749-gemma-osworld-requests-240-c0196c/summary.json).

### formal: agent-sd-method `20261119-035850-gemma-osworld-requests-360-772873`

gemma-osworld-requests-360 [run](experiments/formal/agent-sd-method/20261119-035850-gemma-osworld-requests-360-772873/run.json), [summary](experiments/formal/agent-sd-method/20261119-035850-gemma-osworld-requests-360-772873/summary.json), [log](logs/eval/formal/20261119-035850-gemma-osworld-requests-360-772873.20261119-035850-3ff76e.launcher.log), [status](logs/eval/formal/20261119-035850-gemma-osworld-requests-360-772873.20261119-035850-3ff76e.status).

- `20261119-034532-gemma-osworld-requests-320-de6f23`: completed; [summary](experiments/formal/agent-sd-method/20261119-034532-gemma-osworld-requests-320-de6f23/summary.json).

- `20261119-034440-gemma-osworld-requests-280-8e6387`: completed; [summary](experiments/formal/agent-sd-method/20261119-034440-gemma-osworld-requests-280-8e6387/summary.json).

- `20261119-035850-gemma-osworld-requests-360-772873`: completed; [summary](experiments/formal/agent-sd-method/20261119-035850-gemma-osworld-requests-360-772873/summary.json).

- `20261115-153748-gemma-own-main-osworld-2cabf7`: completed; [summary](experiments/formal/agent-sd-method/20261115-153748-gemma-own-main-osworld-2cabf7/summary.json).

- `20261115-153745-gemma-main-pipeline-a4ed17`: completed; [summary](experiments/formal/agent-sd-method/20261115-153745-gemma-main-pipeline-a4ed17/summary.json).

- `20261118-212546-qwen35-fp32-baselines-5b7884` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261118-212546-qwen35-fp32-baselines-5b7884/summary.json).

- `20261118-212546-qwen35-fp32-main-queue-051b5f` paused by user before formal measurement. [Retained non-thinking trajectories and exit state](experiments/formal/agent-sd-method/20261118-212546-qwen35-fp32-main-queue-051b5f/summary.json).

### debug: agent-sd-method `20261119-092319-qwen35-speed-audit-ecfce5`

Identify speed opportunities in Qwen3.5 thinking-mode collection and cold-request measurement using existing traces and CPU-only code checks. [run](experiments/debug/agent-sd-method/20261119-092319-qwen35-speed-audit-ecfce5/run.json), [summary](experiments/debug/agent-sd-method/20261119-092319-qwen35-speed-audit-ecfce5/summary.json), [log](logs/profile/debug/20261119-092319-qwen35-speed-audit-ecfce5.20261119-092319-0ce996.launcher.log), [status](logs/profile/debug/20261119-092319-qwen35-speed-audit-ecfce5.20261119-092319-0ce996.status).

- `20261119-092319-qwen35-speed-audit-ecfce5` debug exit=1. Two worker replies were written after their last committed trajectory turns. [Summary](experiments/debug/agent-sd-method/20261119-092319-qwen35-speed-audit-ecfce5/summary.json).

### debug: agent-sd-method `20261119-092638-qwen35-speed-audit-18c71f`

Identify speed opportunities in Qwen3.5 thinking-mode collection and cold-request measurement using existing traces and CPU-only code checks. [run](experiments/debug/agent-sd-method/20261119-092638-qwen35-speed-audit-18c71f/run.json), [summary](experiments/debug/agent-sd-method/20261119-092638-qwen35-speed-audit-18c71f/summary.json), [log](logs/profile/debug/20261119-092638-qwen35-speed-audit-18c71f.20261119-092638-0feca7.launcher.log), [status](logs/profile/debug/20261119-092638-qwen35-speed-audit-18c71f.20261119-092638-0feca7.status).

- `20261119-092638-qwen35-speed-audit-18c71f` debug exit=0. CPU speed audit of 605 saved rollout turns and 8 smoke measurements. [Summary](experiments/debug/agent-sd-method/20261119-092638-qwen35-speed-audit-18c71f/summary.json).

### smoke: agent-sd-method `20261119-093735-qwen35-thinking-dflash-history-228684`

Compare cached DFlash with cold DFlash and AR on two short and two long thinking-enabled development turns. Check token sequences, stop reasons, environment action, rejection trace, cache hit and reset. [run](experiments/smoke/agent-sd-method/20261119-093735-qwen35-thinking-dflash-history-228684/run.json), [summary](experiments/smoke/agent-sd-method/20261119-093735-qwen35-thinking-dflash-history-228684/summary.json), [log](logs/profile/smoke/20261119-093735-qwen35-thinking-dflash-history-228684.20261119-093735-25d5e4.launcher.log), [status](logs/profile/smoke/20261119-093735-qwen35-thinking-dflash-history-228684.20261119-093735-25d5e4.status).

### smoke: agent-sd-method `20261119-094130-qwen35-thinking-dflash-history-e50395`

Compare cached DFlash with cold DFlash and AR on two short and two long thinking-enabled development turns. Check token sequences, stop reasons, environment action, rejection trace, cache hit and reset. [run](experiments/smoke/agent-sd-method/20261119-094130-qwen35-thinking-dflash-history-e50395/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094130-qwen35-thinking-dflash-history-e50395/summary.json), [log](logs/profile/smoke/20261119-094130-qwen35-thinking-dflash-history-e50395.20261119-094130-347eb2.launcher.log), [status](logs/profile/smoke/20261119-094130-qwen35-thinking-dflash-history-e50395.20261119-094130-347eb2.status).

- `20261119-093735-qwen35-thinking-dflash-history-228684` smoke exit=1. Legacy fixture omitted optional cache_namespace. [Failure](experiments/smoke/agent-sd-method/20261119-093735-qwen35-thinking-dflash-history-228684/summary.json).

### smoke: agent-sd-method `20261119-094857-qwen35-thinking-dflash-history-301ea5`

Compare cached DFlash with cold DFlash and AR on two short and two long thinking-enabled development turns. Check token sequences, stop reasons, environment action, rejection trace, cache hit and reset. [run](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-dflash-history-301ea5/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-dflash-history-301ea5/summary.json), [log](logs/profile/smoke/20261119-094857-qwen35-thinking-dflash-history-301ea5.20261119-094857-b3e9a5.launcher.log), [status](logs/profile/smoke/20261119-094857-qwen35-thinking-dflash-history-301ea5.20261119-094857-b3e9a5.status).

### smoke: agent-sd-method `20261119-094857-qwen35-thinking-shard-pipeline-04b5cb`

Collect two excluded development tasks and verify concurrent four-method measurements and weighted merge. [run](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-shard-pipeline-04b5cb/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-shard-pipeline-04b5cb/summary.json), [log](logs/eval/smoke/20261119-094857-qwen35-thinking-shard-pipeline-04b5cb.20261119-094857-3d6a2e.launcher.log), [status](logs/eval/smoke/20261119-094857-qwen35-thinking-shard-pipeline-04b5cb.20261119-094857-3d6a2e.status).

### smoke: agent-sd-method `20261119-094857-qwen35-thinking-shard-queue-914d56`

Verify idle pairs take distinct requests of one benchmark; check same-pair comparisons and global rotation with a 12-token smoke cap. [run](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-shard-queue-914d56/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-shard-queue-914d56/summary.json), [log](logs/eval/smoke/20261119-094857-qwen35-thinking-shard-queue-914d56.20261119-094857-277d17.launcher.log), [status](logs/eval/smoke/20261119-094857-qwen35-thinking-shard-queue-914d56.20261119-094857-277d17.status).

- `20261119-094857-qwen35-thinking-shard-queue-914d56` smoke exit=1. [Summary](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-shard-queue-914d56/summary.json).

### smoke: agent-sd-method `20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3`

Collect two excluded development tasks and verify concurrent four-method measurements and weighted merge. [run](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3/summary.json), [log](logs/eval/smoke/20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3.20261119-094955-c5d3a5.launcher.log), [status](logs/eval/smoke/20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3.20261119-094955-c5d3a5.status).

### smoke: agent-sd-method `20261119-094955-qwen35-thinking-shard-queue-7d1166`

Verify idle pairs take distinct requests of one benchmark; check same-pair comparisons and global rotation with a 12-token smoke cap. [run](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-queue-7d1166/run.json), [summary](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-queue-7d1166/summary.json), [log](logs/eval/smoke/20261119-094955-qwen35-thinking-shard-queue-7d1166.20261119-094955-9c44fc.launcher.log), [status](logs/eval/smoke/20261119-094955-qwen35-thinking-shard-queue-7d1166.20261119-094955-9c44fc.status).

### smoke: agent-sd-method `20261119-095056-qwen35-sokoban-requests-000-4e94b1`

Cold paired measurements for sokoban requests starting at global offset 0. [run](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-000-4e94b1/run.json), [summary](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-000-4e94b1/summary.json), [log](logs/eval/smoke/20261119-095056-qwen35-sokoban-requests-000-4e94b1.20261119-095056-004c80.launcher.log), [status](logs/eval/smoke/20261119-095056-qwen35-sokoban-requests-000-4e94b1.20261119-095056-004c80.status).

### smoke: agent-sd-method `20261119-095056-qwen35-sokoban-requests-001-8e5d65`

Cold paired measurements for sokoban requests starting at global offset 1. [run](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-001-8e5d65/run.json), [summary](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-001-8e5d65/summary.json), [log](logs/eval/smoke/20261119-095056-qwen35-sokoban-requests-001-8e5d65.20261119-095056-05fb9f.launcher.log), [status](logs/eval/smoke/20261119-095056-qwen35-sokoban-requests-001-8e5d65.20261119-095056-05fb9f.status).

- `20261119-095056-qwen35-sokoban-requests-001-8e5d65` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-001-8e5d65/summary.json).

- `20261119-095056-qwen35-sokoban-requests-000-4e94b1` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-095056-qwen35-sokoban-requests-000-4e94b1/summary.json).

- `20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-pipeline-4fc1a3/summary.json).

- `20261119-094955-qwen35-thinking-shard-queue-7d1166` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-094955-qwen35-thinking-shard-queue-7d1166/summary.json).

### smoke: agent-sd-method `20261119-095849-qwen35-thinking-dflash-history-b0a393`

On two pairs of frozen adjacent development turns compare warm DFlash, cold DFlash and cold AR on the same input; verify token/stop equality, speculative trace, prefix and image hits, and reset on skipped turns. [run](experiments/smoke/agent-sd-method/20261119-095849-qwen35-thinking-dflash-history-b0a393/run.json), [summary](experiments/smoke/agent-sd-method/20261119-095849-qwen35-thinking-dflash-history-b0a393/summary.json), [log](logs/profile/smoke/20261119-095849-qwen35-thinking-dflash-history-b0a393.20261119-095849-63c7a8.launcher.log), [status](logs/profile/smoke/20261119-095849-qwen35-thinking-dflash-history-b0a393.20261119-095849-63c7a8.status).

- `20261119-093735-qwen35-thinking-dflash-history-228684` smoke exit=1. [Summary](experiments/smoke/agent-sd-method/20261119-093735-qwen35-thinking-dflash-history-228684/summary.json).

- `20261119-094130-qwen35-thinking-dflash-history-e50395` smoke exit=1. [Summary](experiments/smoke/agent-sd-method/20261119-094130-qwen35-thinking-dflash-history-e50395/summary.json).

- `20261119-094857-qwen35-thinking-dflash-history-301ea5` smoke exit=1. [Summary](experiments/smoke/agent-sd-method/20261119-094857-qwen35-thinking-dflash-history-301ea5/summary.json).

- `20261119-095849-qwen35-thinking-dflash-history-b0a393` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-095849-qwen35-thinking-dflash-history-b0a393/summary.json).

### smoke: agent-sd-method `20261119-100701-qwen35-fp32-baselines-bb035d`

Prelaunch check of all four FP32 thinking-enabled methods on the formal protocol’s short and long Sokoban development inputs. [run](experiments/smoke/agent-sd-method/20261119-100701-qwen35-fp32-baselines-bb035d/run.json), [summary](experiments/smoke/agent-sd-method/20261119-100701-qwen35-fp32-baselines-bb035d/summary.json), [log](logs/eval/smoke/20261119-100701-qwen35-fp32-baselines-bb035d.20261119-100701-1b5fd1.launcher.log), [status](logs/eval/smoke/20261119-100701-qwen35-fp32-baselines-bb035d.20261119-100701-1b5fd1.status).

- `20261119-100701-qwen35-fp32-baselines-bb035d` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-100701-qwen35-fp32-baselines-bb035d/summary.json).

### formal: agent-sd-method `20261119-101320-qwen35-fp32-main-balrog-c1bed9`

Qwen3.5-9B thinking FP32 balrog: collect fresh target-verified trajectories and compare four cold methods on paired requests. [run](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-balrog-c1bed9/run.json), [summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-balrog-c1bed9/summary.json), [log](logs/eval/formal/20261119-101320-qwen35-fp32-main-balrog-c1bed9.20261119-101320-052919.launcher.log), [status](logs/eval/formal/20261119-101320-qwen35-fp32-main-balrog-c1bed9.20261119-101320-052919.status).

### formal: agent-sd-method `20261119-101320-qwen35-fp32-main-sokoban-05a24a`

Qwen3.5-9B thinking FP32 sokoban: collect fresh target-verified trajectories and compare four cold methods on paired requests. [run](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-sokoban-05a24a/run.json), [summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-sokoban-05a24a/summary.json), [log](logs/eval/formal/20261119-101320-qwen35-fp32-main-sokoban-05a24a.20261119-101320-53e007.launcher.log), [status](logs/eval/formal/20261119-101320-qwen35-fp32-main-sokoban-05a24a.20261119-101320-53e007.status).

### formal: agent-sd-method `20261119-101320-qwen35-fp32-main-crafter-7b71b9`

Qwen3.5-9B thinking FP32 crafter: collect fresh target-verified trajectories and compare four cold methods on paired requests. [run](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-crafter-7b71b9/run.json), [summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-crafter-7b71b9/summary.json), [log](logs/eval/formal/20261119-101320-qwen35-fp32-main-crafter-7b71b9.20261119-101320-f923c2.launcher.log), [status](logs/eval/formal/20261119-101320-qwen35-fp32-main-crafter-7b71b9.20261119-101320-f923c2.status).

### formal: agent-sd-method `20261119-101320-qwen35-fp32-main-osworld-f64c13`

Qwen3.5-9B thinking FP32 osworld: collect fresh target-verified trajectories and compare four cold methods on paired requests. [run](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-osworld-f64c13/run.json), [summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-osworld-f64c13/summary.json), [log](logs/eval/formal/20261119-101320-qwen35-fp32-main-osworld-f64c13.20261119-101320-cb4e24.launcher.log), [status](logs/eval/formal/20261119-101320-qwen35-fp32-main-osworld-f64c13.20261119-101320-cb4e24.status).

### formal: agent-sd-method `20261119-101320-qwen35-fp32-main-queue-25e1b6`

Collect fresh Qwen3.5-9B thinking FP32 trajectories and compare AR, EAGLE-3, DFlash and MMFlash on four held-out benchmarks. [run](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-queue-25e1b6/run.json), [summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-queue-25e1b6/summary.json), [log](logs/eval/formal/20261119-101320-qwen35-fp32-main-queue-25e1b6.20261119-101320-16b9e2.launcher.log), [status](logs/eval/formal/20261119-101320-qwen35-fp32-main-queue-25e1b6.20261119-101320-16b9e2.status).

- `20261119-101320-qwen35-fp32-main-balrog-c1bed9` formal paused by request. [Pause summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-balrog-c1bed9/summary.json).

- `20261119-101320-qwen35-fp32-main-sokoban-05a24a` formal paused by request. [Pause summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-sokoban-05a24a/summary.json).

- `20261119-101320-qwen35-fp32-main-crafter-7b71b9` formal paused by request. [Pause summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-crafter-7b71b9/summary.json).

- `20261119-101320-qwen35-fp32-main-osworld-f64c13` formal paused by request. [Pause summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-osworld-f64c13/summary.json).

- `20261119-101320-qwen35-fp32-main-queue-25e1b6` formal paused by request. [Pause summary](experiments/formal/agent-sd-method/20261119-101320-qwen35-fp32-main-queue-25e1b6/summary.json).

### smoke: agent-sd-method `20261119-104351-qwen35-task-prompts-2ed51a`

Verify all four task prompts and plain actions on two real development observations per benchmark using scripted replies. Render with the local thinking-enabled processor on CPU. [run](experiments/smoke/agent-sd-method/20261119-104351-qwen35-task-prompts-2ed51a/run.json), [summary](experiments/smoke/agent-sd-method/20261119-104351-qwen35-task-prompts-2ed51a/summary.json), [log](logs/eval/smoke/20261119-104351-qwen35-task-prompts-2ed51a.20261119-104351-797d76.launcher.log), [status](logs/eval/smoke/20261119-104351-qwen35-task-prompts-2ed51a.20261119-104351-797d76.status).

- `20261119-104351-qwen35-task-prompts-2ed51a` smoke passed on CPU, four task prompts and eight controller turns. [Summary](experiments/smoke/agent-sd-method/20261119-104351-qwen35-task-prompts-2ed51a/summary.json).

### smoke: agent-sd-method `20261119-105356-qwen35-native-action-generation-6cf67a`

Check whether Qwen3.5-9B actually returns a directly usable first action for each benchmark with task-only prompts and native thinking enabled. [run](experiments/smoke/agent-sd-method/20261119-105356-qwen35-native-action-generation-6cf67a/run.json), [summary](experiments/smoke/agent-sd-method/20261119-105356-qwen35-native-action-generation-6cf67a/summary.json), [log](logs/eval/smoke/20261119-105356-qwen35-native-action-generation-6cf67a.20261119-105356-ecd8a0.launcher.log), [status](logs/eval/smoke/20261119-105356-qwen35-native-action-generation-6cf67a.20261119-105356-ecd8a0.status).

- `20261119-105356-qwen35-native-action-generation-6cf67a` smoke completed, 2/4 first actions recognized (exit 1). [Summary](experiments/smoke/agent-sd-method/20261119-105356-qwen35-native-action-generation-6cf67a/summary.json).

### smoke: agent-sd-method `20261119-111144-qwen35-final-line-actions-5d1f79`

Verify real first-turn outputs with a single marked final action line on the same four development observations. [run](experiments/smoke/agent-sd-method/20261119-111144-qwen35-final-line-actions-5d1f79/run.json), [summary](experiments/smoke/agent-sd-method/20261119-111144-qwen35-final-line-actions-5d1f79/summary.json), [log](logs/eval/smoke/20261119-111144-qwen35-final-line-actions-5d1f79.20261119-111144-9f4033.launcher.log), [status](logs/eval/smoke/20261119-111144-qwen35-final-line-actions-5d1f79.20261119-111144-9f4033.status).

### smoke: agent-sd-method `20261119-111145-qwen35-fp32-baselines-9e2ed5`

Formal pre-launch four-method FP32 thinking gate with marked action prompts; check cold paired tokens, rejection, and adjacent-turn collection cache. [run](experiments/smoke/agent-sd-method/20261119-111145-qwen35-fp32-baselines-9e2ed5/run.json), [summary](experiments/smoke/agent-sd-method/20261119-111145-qwen35-fp32-baselines-9e2ed5/summary.json), [log](logs/eval/smoke/20261119-111145-qwen35-fp32-baselines-9e2ed5.20261119-111145-29d02a.launcher.log), [status](logs/eval/smoke/20261119-111145-qwen35-fp32-baselines-9e2ed5.20261119-111145-29d02a.status).

### formal: agent-sd-method `20261119-111536-qwen35-fp32-main-balrog-66dc72`

Collect fresh thinking-enabled Qwen3.5 trajectories with marked final actions for balrog, then run all four cold FP32 baselines. [run](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-balrog-66dc72/run.json), [summary](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-balrog-66dc72/summary.json), [log](logs/eval/formal/20261119-111536-qwen35-fp32-main-balrog-66dc72.20261119-111536-e4a1e3.launcher.log), [status](logs/eval/formal/20261119-111536-qwen35-fp32-main-balrog-66dc72.20261119-111536-e4a1e3.status).

### formal: agent-sd-method `20261119-111536-qwen35-fp32-main-sokoban-16aa9a`

Collect fresh thinking-enabled Qwen3.5 trajectories with marked final actions for sokoban, then run all four cold FP32 baselines. [run](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-sokoban-16aa9a/run.json), [summary](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-sokoban-16aa9a/summary.json), [log](logs/eval/formal/20261119-111536-qwen35-fp32-main-sokoban-16aa9a.20261119-111536-3f74d7.launcher.log), [status](logs/eval/formal/20261119-111536-qwen35-fp32-main-sokoban-16aa9a.20261119-111536-3f74d7.status).

### formal: agent-sd-method `20261119-111536-qwen35-fp32-main-crafter-be303f`

Collect fresh thinking-enabled Qwen3.5 trajectories with marked final actions for crafter, then run all four cold FP32 baselines. [run](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-crafter-be303f/run.json), [summary](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-crafter-be303f/summary.json), [log](logs/eval/formal/20261119-111536-qwen35-fp32-main-crafter-be303f.20261119-111536-59a977.launcher.log), [status](logs/eval/formal/20261119-111536-qwen35-fp32-main-crafter-be303f.20261119-111536-59a977.status).

### formal: agent-sd-method `20261119-111536-qwen35-fp32-main-osworld-e09af5`

Collect fresh thinking-enabled Qwen3.5 trajectories with marked final actions for osworld, then run all four cold FP32 baselines. [run](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-osworld-e09af5/run.json), [summary](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-osworld-e09af5/summary.json), [log](logs/eval/formal/20261119-111536-qwen35-fp32-main-osworld-e09af5.20261119-111536-5bef9b.launcher.log), [status](logs/eval/formal/20261119-111536-qwen35-fp32-main-osworld-e09af5.20261119-111536-5bef9b.status).

### formal: agent-sd-method `20261119-111536-qwen35-fp32-main-queue-fa8800`

Start the authorized FP32 Qwen3.5 thinking-enabled four-benchmark main queue after prompt, parser and generation checks. Use fresh histories with final-action markers. [run](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-queue-fa8800/run.json), [summary](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-queue-fa8800/summary.json), [log](logs/eval/formal/20261119-111536-qwen35-fp32-main-queue-fa8800.20261119-111536-95c796.launcher.log), [status](logs/eval/formal/20261119-111536-qwen35-fp32-main-queue-fa8800.20261119-111536-95c796.status).

- `20261119-111145-qwen35-fp32-baselines-9e2ed5` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-111145-qwen35-fp32-baselines-9e2ed5/summary.json).

- 动作格式开发检查完成，4 个首轮中有 3 个生成合法末行动作，Sokoban 达到生成上限，四项全通过检查退出码为 1。[检查结果](experiments/smoke/agent-sd-method/20261119-111144-qwen35-final-line-actions-5d1f79/summary.json)
- Qwen3.5 正式队列于 11 月 19 日 13:59 按用户要求暂停。已保存 179 轮，41 条轨迹已结束，3 条部分轨迹已保留，合格轨迹与正式测速均为零。[暂停汇总](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-queue-fa8800/summary.json) · [队列状态](experiments/formal/agent-sd-method/20261119-111536-qwen35-fp32-main-queue-fa8800/results/state.json)

### smoke: agent-sd-method `20261119-141654-qwen35-restored-prompts-f1bc1a`

Compare the restored task prompts against archived development inputs on the first two turns of all four controllers and check Qwen non-thinking rendering on CPU. [run](experiments/smoke/agent-sd-method/20261119-141654-qwen35-restored-prompts-f1bc1a/run.json), [summary](experiments/smoke/agent-sd-method/20261119-141654-qwen35-restored-prompts-f1bc1a/summary.json), [log](logs/eval/smoke/20261119-141654-qwen35-restored-prompts-f1bc1a.20261119-141654-e1a647.launcher.log), [status](logs/eval/smoke/20261119-141654-qwen35-restored-prompts-f1bc1a.20261119-141654-e1a647.status).

- `20261119-141654-qwen35-restored-prompts-f1bc1a` 通过 CPU 检查，四个基准各两轮的系统和用户提示、截图均与历史样本一致，生成模板已关闭原生思考，预设或回放的动作均已解析。[汇总](experiments/smoke/agent-sd-method/20261119-141654-qwen35-restored-prompts-f1bc1a/summary.json)

### smoke: agent-sd-method `20261119-142022-qwen35-fp32-baselines-399f4f`

Check all four FP32 methods on two real multi-image development requests, including a long history, token equality, rejection rollback, precision and memory. [run](experiments/smoke/agent-sd-method/20261119-142022-qwen35-fp32-baselines-399f4f/run.json), [summary](experiments/smoke/agent-sd-method/20261119-142022-qwen35-fp32-baselines-399f4f/summary.json), [log](logs/eval/smoke/20261119-142022-qwen35-fp32-baselines-399f4f.20261119-142022-9e9aa5.launcher.log), [status](logs/eval/smoke/20261119-142022-qwen35-fp32-baselines-399f4f.20261119-142022-9e9aa5.status).

### formal: agent-sd-method `20261119-142022-qwen35-fp32-main-balrog-deeb4b`

Qwen3.5-9B FP32 balrog: verified-prefix collection and sharded cold paired measurements. [run](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-balrog-deeb4b/run.json), [summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-balrog-deeb4b/summary.json), [log](logs/eval/formal/20261119-142022-qwen35-fp32-main-balrog-deeb4b.20261119-142022-1b79b3.launcher.log), [status](logs/eval/formal/20261119-142022-qwen35-fp32-main-balrog-deeb4b.20261119-142022-1b79b3.status).

### formal: agent-sd-method `20261119-142022-qwen35-fp32-main-sokoban-996c08`

Qwen3.5-9B FP32 sokoban: verified-prefix collection and sharded cold paired measurements. [run](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-sokoban-996c08/run.json), [summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-sokoban-996c08/summary.json), [log](logs/eval/formal/20261119-142022-qwen35-fp32-main-sokoban-996c08.20261119-142022-034d2d.launcher.log), [status](logs/eval/formal/20261119-142022-qwen35-fp32-main-sokoban-996c08.20261119-142022-034d2d.status).

### formal: agent-sd-method `20261119-142022-qwen35-fp32-main-crafter-1a3c43`

Qwen3.5-9B FP32 crafter: verified-prefix collection and sharded cold paired measurements. [run](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-crafter-1a3c43/run.json), [summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-crafter-1a3c43/summary.json), [log](logs/eval/formal/20261119-142022-qwen35-fp32-main-crafter-1a3c43.20261119-142022-91010b.launcher.log), [status](logs/eval/formal/20261119-142022-qwen35-fp32-main-crafter-1a3c43.20261119-142022-91010b.status).

### formal: agent-sd-method `20261119-142022-qwen35-fp32-main-osworld-6c41aa`

Qwen3.5-9B FP32 osworld: verified-prefix collection and sharded cold paired measurements. [run](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-osworld-6c41aa/run.json), [summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-osworld-6c41aa/summary.json), [log](logs/eval/formal/20261119-142022-qwen35-fp32-main-osworld-6c41aa.20261119-142022-b8778d.launcher.log), [status](logs/eval/formal/20261119-142022-qwen35-fp32-main-osworld-6c41aa.20261119-142022-b8778d.status).

### formal: agent-sd-method `20261119-142022-qwen35-fp32-main-queue-0003b2`

Schedule FP32 Qwen3.5-9B held-out trajectories and paired measurements on GPU 0–5. [run](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-queue-0003b2/run.json), [summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-queue-0003b2/summary.json), [log](logs/eval/formal/20261119-142022-qwen35-fp32-main-queue-0003b2.20261119-142022-ca9fc5.launcher.log), [status](logs/eval/formal/20261119-142022-qwen35-fp32-main-queue-0003b2.20261119-142022-ca9fc5.status).

- `20261119-142022-qwen35-fp32-baselines-399f4f` smoke exit=0. [Summary](experiments/smoke/agent-sd-method/20261119-142022-qwen35-fp32-baselines-399f4f/summary.json).

### debug: paper-build `20261119-214912-paper-draft-preview-1d10e4`

Manuscript preview; no model calls. [run](experiments/debug/paper-build/20261119-214912-paper-draft-preview-1d10e4/run.json), [summary](experiments/debug/paper-build/20261119-214912-paper-draft-preview-1d10e4/summary.json), [PDF](experiments/debug/paper-build/20261119-214912-paper-draft-preview-1d10e4/results/draft-preview.pdf), [log](logs/other/debug/20261119-214912-paper-draft-preview-1d10e4.20261119-214912-dff706.launcher.log), [status](logs/other/debug/20261119-214912-paper-draft-preview-1d10e4.20261119-214912-dff706.status).

### formal: agent-sd-method `20261119-215042-fig7-benchmark-names-eacad0`

Refresh the four benchmark panel names in Figure 7 using the archived turn curves. [run](experiments/formal/paper-figures/20261119-215042-fig7-benchmark-names-eacad0/run.json), [summary](experiments/formal/paper-figures/20261119-215042-fig7-benchmark-names-eacad0/summary.json), [log](logs/other/formal/20261119-215042-fig7-benchmark-names-eacad0.20261119-215042-a3b00b.launcher.log), [status](logs/other/formal/20261119-215042-fig7-benchmark-names-eacad0.20261119-215042-a3b00b.status).

### formal: agent-sd-method `20261119-232215-qwen35-balrog-requests-000-8564e3`

Cold paired measurements for balrog requests starting at global offset 0. [run](experiments/formal/agent-sd-method/20261119-232215-qwen35-balrog-requests-000-8564e3/run.json), [summary](experiments/formal/agent-sd-method/20261119-232215-qwen35-balrog-requests-000-8564e3/summary.json), [log](logs/eval/formal/20261119-232215-qwen35-balrog-requests-000-8564e3.20261119-232215-b6ace1.launcher.log), [status](logs/eval/formal/20261119-232215-qwen35-balrog-requests-000-8564e3.20261119-232215-b6ace1.status).

- `20261119-232215-qwen35-balrog-requests-000-8564e3` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261119-232215-qwen35-balrog-requests-000-8564e3/summary.json).

### formal: agent-sd-method `20261120-000825-qwen35-sokoban-requests-000-1d24cc`

Cold paired measurements for sokoban requests starting at global offset 0. [run](experiments/formal/agent-sd-method/20261120-000825-qwen35-sokoban-requests-000-1d24cc/run.json), [summary](experiments/formal/agent-sd-method/20261120-000825-qwen35-sokoban-requests-000-1d24cc/summary.json), [log](logs/eval/formal/20261120-000825-qwen35-sokoban-requests-000-1d24cc.20261120-000825-b516ea.launcher.log), [status](logs/eval/formal/20261120-000825-qwen35-sokoban-requests-000-1d24cc.20261120-000825-b516ea.status).

- `20261120-000825-qwen35-sokoban-requests-000-1d24cc` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-000825-qwen35-sokoban-requests-000-1d24cc/summary.json).

### formal: agent-sd-method `20261120-015424-qwen35-crafter-requests-000-420ff1`

Cold paired measurements for crafter requests starting at global offset 0. [run](experiments/formal/agent-sd-method/20261120-015424-qwen35-crafter-requests-000-420ff1/run.json), [summary](experiments/formal/agent-sd-method/20261120-015424-qwen35-crafter-requests-000-420ff1/summary.json), [log](logs/eval/formal/20261120-015424-qwen35-crafter-requests-000-420ff1.20261120-015424-72e5a4.launcher.log), [status](logs/eval/formal/20261120-015424-qwen35-crafter-requests-000-420ff1.20261120-015424-72e5a4.status).

- `20261120-015424-qwen35-crafter-requests-000-420ff1` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-015424-qwen35-crafter-requests-000-420ff1/summary.json).

### formal: agent-sd-method `20261120-031733-qwen35-balrog-requests-040-2e42d3`

Cold paired measurements for balrog requests starting at global offset 40. [run](experiments/formal/agent-sd-method/20261120-031733-qwen35-balrog-requests-040-2e42d3/run.json), [summary](experiments/formal/agent-sd-method/20261120-031733-qwen35-balrog-requests-040-2e42d3/summary.json), [log](logs/eval/formal/20261120-031733-qwen35-balrog-requests-040-2e42d3.20261120-031733-6f3d86.launcher.log), [status](logs/eval/formal/20261120-031733-qwen35-balrog-requests-040-2e42d3.20261120-031733-6f3d86.status).

### formal: agent-sd-method `20261120-035806-qwen35-osworld-requests-000-260117`

Cold paired measurements for osworld requests starting at global offset 0. [run](experiments/formal/agent-sd-method/20261120-035806-qwen35-osworld-requests-000-260117/run.json), [summary](experiments/formal/agent-sd-method/20261120-035806-qwen35-osworld-requests-000-260117/summary.json), [log](logs/eval/formal/20261120-035806-qwen35-osworld-requests-000-260117.20261120-035806-42a4f7.launcher.log), [status](logs/eval/formal/20261120-035806-qwen35-osworld-requests-000-260117.20261120-035806-42a4f7.status).

- `20261120-031733-qwen35-balrog-requests-040-2e42d3` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-031733-qwen35-balrog-requests-040-2e42d3/summary.json).

### formal: agent-sd-method `20261120-040208-qwen35-sokoban-requests-040-9d0b35`

Cold paired measurements for sokoban requests starting at global offset 40. [run](experiments/formal/agent-sd-method/20261120-040208-qwen35-sokoban-requests-040-9d0b35/run.json), [summary](experiments/formal/agent-sd-method/20261120-040208-qwen35-sokoban-requests-040-9d0b35/summary.json), [log](logs/eval/formal/20261120-040208-qwen35-sokoban-requests-040-9d0b35.20261120-040208-77676e.launcher.log), [status](logs/eval/formal/20261120-040208-qwen35-sokoban-requests-040-9d0b35.20261120-040208-77676e.status).

- `20261120-035806-qwen35-osworld-requests-000-260117` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-035806-qwen35-osworld-requests-000-260117/summary.json).

### formal: agent-sd-method `20261120-053247-qwen35-crafter-requests-040-3b468f`

Cold paired measurements for crafter requests starting at global offset 40. [run](experiments/formal/agent-sd-method/20261120-053247-qwen35-crafter-requests-040-3b468f/run.json), [summary](experiments/formal/agent-sd-method/20261120-053247-qwen35-crafter-requests-040-3b468f/summary.json), [log](logs/eval/formal/20261120-053247-qwen35-crafter-requests-040-3b468f.20261120-053247-3c7cb0.launcher.log), [status](logs/eval/formal/20261120-053247-qwen35-crafter-requests-040-3b468f.20261120-053247-3c7cb0.status).

- `20261120-040208-qwen35-sokoban-requests-040-9d0b35` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-040208-qwen35-sokoban-requests-040-9d0b35/summary.json).

### formal: agent-sd-method `20261120-054122-qwen35-osworld-requests-040-d6b8b5`

Cold paired measurements for osworld requests starting at global offset 40. [run](experiments/formal/agent-sd-method/20261120-054122-qwen35-osworld-requests-040-d6b8b5/run.json), [summary](experiments/formal/agent-sd-method/20261120-054122-qwen35-osworld-requests-040-d6b8b5/summary.json), [log](logs/eval/formal/20261120-054122-qwen35-osworld-requests-040-d6b8b5.20261120-054122-611e0b.launcher.log), [status](logs/eval/formal/20261120-054122-qwen35-osworld-requests-040-d6b8b5.20261120-054122-611e0b.status).

- `20261120-053247-qwen35-crafter-requests-040-3b468f` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-053247-qwen35-crafter-requests-040-3b468f/summary.json).

### formal: agent-sd-method `20261120-065340-qwen35-balrog-requests-080-788c50`

Cold paired measurements for balrog requests starting at global offset 80. [run](experiments/formal/agent-sd-method/20261120-065340-qwen35-balrog-requests-080-788c50/run.json), [summary](experiments/formal/agent-sd-method/20261120-065340-qwen35-balrog-requests-080-788c50/summary.json), [log](logs/eval/formal/20261120-065340-qwen35-balrog-requests-080-788c50.20261120-065340-659ec3.launcher.log), [status](logs/eval/formal/20261120-065340-qwen35-balrog-requests-080-788c50.20261120-065340-659ec3.status).

- `20261120-054122-qwen35-osworld-requests-040-d6b8b5` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-054122-qwen35-osworld-requests-040-d6b8b5/summary.json).

### formal: agent-sd-method `20261120-073340-qwen35-sokoban-requests-080-46eb77`

Cold paired measurements for sokoban requests starting at global offset 80. [run](experiments/formal/agent-sd-method/20261120-073340-qwen35-sokoban-requests-080-46eb77/run.json), [summary](experiments/formal/agent-sd-method/20261120-073340-qwen35-sokoban-requests-080-46eb77/summary.json), [log](logs/eval/formal/20261120-073340-qwen35-sokoban-requests-080-46eb77.20261120-073340-15fb4d.launcher.log), [status](logs/eval/formal/20261120-073340-qwen35-sokoban-requests-080-46eb77.20261120-073340-15fb4d.status).

- `20261120-065340-qwen35-balrog-requests-080-788c50` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-065340-qwen35-balrog-requests-080-788c50/summary.json).

### formal: agent-sd-method `20261120-073914-qwen35-crafter-requests-080-10df78`

Cold paired measurements for crafter requests starting at global offset 80. [run](experiments/formal/agent-sd-method/20261120-073914-qwen35-crafter-requests-080-10df78/run.json), [summary](experiments/formal/agent-sd-method/20261120-073914-qwen35-crafter-requests-080-10df78/summary.json), [log](logs/eval/formal/20261120-073914-qwen35-crafter-requests-080-10df78.20261120-073914-b4eaae.launcher.log), [status](logs/eval/formal/20261120-073914-qwen35-crafter-requests-080-10df78.20261120-073914-b4eaae.status).

- `20261120-073914-qwen35-crafter-requests-080-10df78` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-073914-qwen35-crafter-requests-080-10df78/summary.json).

### formal: agent-sd-method `20261120-090742-qwen35-osworld-requests-080-c7fa4b`

Cold paired measurements for osworld requests starting at global offset 80. [run](experiments/formal/agent-sd-method/20261120-090742-qwen35-osworld-requests-080-c7fa4b/run.json), [summary](experiments/formal/agent-sd-method/20261120-090742-qwen35-osworld-requests-080-c7fa4b/summary.json), [log](logs/eval/formal/20261120-090742-qwen35-osworld-requests-080-c7fa4b.20261120-090742-1e7d55.launcher.log), [status](logs/eval/formal/20261120-090742-qwen35-osworld-requests-080-c7fa4b.20261120-090742-1e7d55.status).

- `20261120-073340-qwen35-sokoban-requests-080-46eb77` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-073340-qwen35-sokoban-requests-080-46eb77/summary.json).

### formal: agent-sd-method `20261120-091024-qwen35-balrog-requests-120-36909b`

Cold paired measurements for balrog requests starting at global offset 120. [run](experiments/formal/agent-sd-method/20261120-091024-qwen35-balrog-requests-120-36909b/run.json), [summary](experiments/formal/agent-sd-method/20261120-091024-qwen35-balrog-requests-120-36909b/summary.json), [log](logs/eval/formal/20261120-091024-qwen35-balrog-requests-120-36909b.20261120-091024-5ba9fd.launcher.log), [status](logs/eval/formal/20261120-091024-qwen35-balrog-requests-120-36909b.20261120-091024-5ba9fd.status).

- `20261120-091024-qwen35-balrog-requests-120-36909b` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-091024-qwen35-balrog-requests-120-36909b/summary.json).

### formal: agent-sd-method `20261120-095626-qwen35-sokoban-requests-120-cd002f`

Cold paired measurements for sokoban requests starting at global offset 120. [run](experiments/formal/agent-sd-method/20261120-095626-qwen35-sokoban-requests-120-cd002f/run.json), [summary](experiments/formal/agent-sd-method/20261120-095626-qwen35-sokoban-requests-120-cd002f/summary.json), [log](logs/eval/formal/20261120-095626-qwen35-sokoban-requests-120-cd002f.20261120-095626-bb0475.launcher.log), [status](logs/eval/formal/20261120-095626-qwen35-sokoban-requests-120-cd002f.20261120-095626-bb0475.status).

- `20261120-090742-qwen35-osworld-requests-080-c7fa4b` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-090742-qwen35-osworld-requests-080-c7fa4b/summary.json).

### formal: agent-sd-method `20261120-105740-qwen35-crafter-requests-120-dc53b4`

Cold paired measurements for crafter requests starting at global offset 120. [run](experiments/formal/agent-sd-method/20261120-105740-qwen35-crafter-requests-120-dc53b4/run.json), [summary](experiments/formal/agent-sd-method/20261120-105740-qwen35-crafter-requests-120-dc53b4/summary.json), [log](logs/eval/formal/20261120-105740-qwen35-crafter-requests-120-dc53b4.20261120-105740-70de14.launcher.log), [status](logs/eval/formal/20261120-105740-qwen35-crafter-requests-120-dc53b4.20261120-105740-70de14.status).

- `20261120-095626-qwen35-sokoban-requests-120-cd002f` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-095626-qwen35-sokoban-requests-120-cd002f/summary.json).

### formal: agent-sd-method `20261120-114150-qwen35-osworld-requests-120-2e4cd6`

Cold paired measurements for osworld requests starting at global offset 120. [run](experiments/formal/agent-sd-method/20261120-114150-qwen35-osworld-requests-120-2e4cd6/run.json), [summary](experiments/formal/agent-sd-method/20261120-114150-qwen35-osworld-requests-120-2e4cd6/summary.json), [log](logs/eval/formal/20261120-114150-qwen35-osworld-requests-120-2e4cd6.20261120-114150-62f022.launcher.log), [status](logs/eval/formal/20261120-114150-qwen35-osworld-requests-120-2e4cd6.20261120-114150-62f022.status).

- `20261120-105740-qwen35-crafter-requests-120-dc53b4` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-105740-qwen35-crafter-requests-120-dc53b4/summary.json).

### formal: agent-sd-method `20261120-121957-qwen35-balrog-requests-160-e4a334`

Cold paired measurements for balrog requests starting at global offset 160. [run](experiments/formal/agent-sd-method/20261120-121957-qwen35-balrog-requests-160-e4a334/run.json), [summary](experiments/formal/agent-sd-method/20261120-121957-qwen35-balrog-requests-160-e4a334/summary.json), [log](logs/eval/formal/20261120-121957-qwen35-balrog-requests-160-e4a334.20261120-121957-867db7.launcher.log), [status](logs/eval/formal/20261120-121957-qwen35-balrog-requests-160-e4a334.20261120-121957-867db7.status).

- `20261120-121957-qwen35-balrog-requests-160-e4a334` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-121957-qwen35-balrog-requests-160-e4a334/summary.json).

### formal: agent-sd-method `20261120-130634-qwen35-sokoban-requests-160-56c0de`

Cold paired measurements for sokoban requests starting at global offset 160. [run](experiments/formal/agent-sd-method/20261120-130634-qwen35-sokoban-requests-160-56c0de/run.json), [summary](experiments/formal/agent-sd-method/20261120-130634-qwen35-sokoban-requests-160-56c0de/summary.json), [log](logs/eval/formal/20261120-130634-qwen35-sokoban-requests-160-56c0de.20261120-130634-0d6b06.launcher.log), [status](logs/eval/formal/20261120-130634-qwen35-sokoban-requests-160-56c0de.20261120-130634-0d6b06.status).

- `20261120-114150-qwen35-osworld-requests-120-2e4cd6` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-114150-qwen35-osworld-requests-120-2e4cd6/summary.json).

### formal: agent-sd-method `20261120-132950-qwen35-crafter-requests-160-ae7b84`

Cold paired measurements for crafter requests starting at global offset 160. [run](experiments/formal/agent-sd-method/20261120-132950-qwen35-crafter-requests-160-ae7b84/run.json), [summary](experiments/formal/agent-sd-method/20261120-132950-qwen35-crafter-requests-160-ae7b84/summary.json), [log](logs/eval/formal/20261120-132950-qwen35-crafter-requests-160-ae7b84.20261120-132950-68570b.launcher.log), [status](logs/eval/formal/20261120-132950-qwen35-crafter-requests-160-ae7b84.20261120-132950-68570b.status).

### formal: agent-sd-method `20261120-133625-qwen35-osworld-requests-160-ce8959`

Cold paired measurements for osworld requests starting at global offset 160. [run](experiments/formal/agent-sd-method/20261120-133625-qwen35-osworld-requests-160-ce8959/run.json), [summary](experiments/formal/agent-sd-method/20261120-133625-qwen35-osworld-requests-160-ce8959/summary.json), [log](logs/eval/formal/20261120-133625-qwen35-osworld-requests-160-ce8959.20261120-133625-ae48de.launcher.log), [status](logs/eval/formal/20261120-133625-qwen35-osworld-requests-160-ce8959.20261120-133625-ae48de.status).

- `20261120-133625-qwen35-osworld-requests-160-ce8959` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261120-133625-qwen35-osworld-requests-160-ce8959/summary.json).

- `20261119-142022-qwen35-fp32-main-osworld-6c41aa` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-osworld-6c41aa/summary.json).

- `20261119-142022-qwen35-fp32-main-queue-0003b2` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-queue-0003b2/summary.json).

- `20261119-142022-qwen35-fp32-main-balrog-deeb4b` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-balrog-deeb4b/summary.json).

- `20261119-142022-qwen35-fp32-main-crafter-1a3c43` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-crafter-1a3c43/summary.json).

- `20261119-142022-qwen35-fp32-main-sokoban-996c08` formal exit=1. [Summary](experiments/formal/agent-sd-method/20261119-142022-qwen35-fp32-main-sokoban-996c08/summary.json).

- `20261120-130634-qwen35-sokoban-requests-160-56c0de` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-130634-qwen35-sokoban-requests-160-56c0de/summary.json).

- `20261120-132950-qwen35-crafter-requests-160-ae7b84` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-132950-qwen35-crafter-requests-160-ae7b84/summary.json).

### formal: agent-sd-method `20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4`

Resume cold Qwen3.5 FP32 measurements on physical GPUs 2–5 using 200 frozen trajectories and 19 completed formal shards. Remeasure the interrupted OSWorld shard on an exclusive pair, preserve its old rows separately, and merge the four benchmarks. [run](experiments/formal/agent-sd-method/20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4/run.json), [summary](experiments/formal/agent-sd-method/20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4/summary.json), [log](logs/eval/formal/20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4.20261120-154737-a496aa.launcher.log), [status](logs/eval/formal/20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4.20261120-154737-a496aa.status).

### formal: agent-sd-method `20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528`

Resume cold Qwen3.5 FP32 measurements on physical GPUs 2–5 using 200 frozen trajectories and 19 completed formal shards. Remeasure the interrupted OSWorld shard on an exclusive pair, preserve its old rows separately, and merge the four benchmarks. [run](experiments/formal/agent-sd-method/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528/run.json), [summary](experiments/formal/agent-sd-method/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528/summary.json), [log](logs/eval/formal/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528.20261120-154853-7d54ce.launcher.log), [status](logs/eval/formal/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528.20261120-154853-7d54ce.status).

### formal: agent-sd-method `20261120-154857-qwen35-osworld-requests-160-9cc93f`

Cold paired measurements for osworld requests starting at global offset 160. [run](experiments/formal/agent-sd-method/20261120-154857-qwen35-osworld-requests-160-9cc93f/run.json), [summary](experiments/formal/agent-sd-method/20261120-154857-qwen35-osworld-requests-160-9cc93f/summary.json), [log](logs/eval/formal/20261120-154857-qwen35-osworld-requests-160-9cc93f.20261120-154857-051762.launcher.log), [status](logs/eval/formal/20261120-154857-qwen35-osworld-requests-160-9cc93f.20261120-154857-051762.status).

### formal: agent-sd-method `20261120-154857-qwen35-balrog-requests-200-8a05c7`

Cold paired measurements for balrog requests starting at global offset 200. [run](experiments/formal/agent-sd-method/20261120-154857-qwen35-balrog-requests-200-8a05c7/run.json), [summary](experiments/formal/agent-sd-method/20261120-154857-qwen35-balrog-requests-200-8a05c7/summary.json), [log](logs/eval/formal/20261120-154857-qwen35-balrog-requests-200-8a05c7.20261120-154857-d68c6e.launcher.log), [status](logs/eval/formal/20261120-154857-qwen35-balrog-requests-200-8a05c7.20261120-154857-d68c6e.status).

- `20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4` 仅 CPU 调度入口导入失败，未派发 GPU。修正入口后于 15:48 续跑。[原启动记录](experiments/formal/agent-sd-method/20261120-154737-qwen35-fp32-resume-gpu2-5-8e8af4/summary.json) · [有效续跑状态](experiments/formal/agent-sd-method/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528/results/state.json)

- `20261120-154857-qwen35-balrog-requests-200-8a05c7` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-154857-qwen35-balrog-requests-200-8a05c7/summary.json).

### formal: agent-sd-method `20261120-165808-qwen35-sokoban-requests-200-76b05e`

Cold paired measurements for sokoban requests starting at global offset 200. [run](experiments/formal/agent-sd-method/20261120-165808-qwen35-sokoban-requests-200-76b05e/run.json), [summary](experiments/formal/agent-sd-method/20261120-165808-qwen35-sokoban-requests-200-76b05e/summary.json), [log](logs/eval/formal/20261120-165808-qwen35-sokoban-requests-200-76b05e.20261120-165808-1dcf9e.launcher.log), [status](logs/eval/formal/20261120-165808-qwen35-sokoban-requests-200-76b05e.20261120-165808-1dcf9e.status).

- `20261120-154857-qwen35-osworld-requests-160-9cc93f` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-154857-qwen35-osworld-requests-160-9cc93f/summary.json).

### formal: agent-sd-method `20261120-174147-qwen35-crafter-requests-200-e21b20`

Cold paired measurements for crafter requests starting at global offset 200. [run](experiments/formal/agent-sd-method/20261120-174147-qwen35-crafter-requests-200-e21b20/run.json), [summary](experiments/formal/agent-sd-method/20261120-174147-qwen35-crafter-requests-200-e21b20/summary.json), [log](logs/eval/formal/20261120-174147-qwen35-crafter-requests-200-e21b20.20261120-174147-f99c0d.launcher.log), [status](logs/eval/formal/20261120-174147-qwen35-crafter-requests-200-e21b20.20261120-174147-f99c0d.status).

- `20261120-165808-qwen35-sokoban-requests-200-76b05e` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-165808-qwen35-sokoban-requests-200-76b05e/summary.json).

### formal: agent-sd-method `20261120-182816-qwen35-osworld-requests-200-1398e2`

Cold paired measurements for osworld requests starting at global offset 200. [run](experiments/formal/agent-sd-method/20261120-182816-qwen35-osworld-requests-200-1398e2/run.json), [summary](experiments/formal/agent-sd-method/20261120-182816-qwen35-osworld-requests-200-1398e2/summary.json), [log](logs/eval/formal/20261120-182816-qwen35-osworld-requests-200-1398e2.20261120-182816-987c67.launcher.log), [status](logs/eval/formal/20261120-182816-qwen35-osworld-requests-200-1398e2.20261120-182816-987c67.status).

- `20261120-174147-qwen35-crafter-requests-200-e21b20` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-174147-qwen35-crafter-requests-200-e21b20/summary.json).

### formal: agent-sd-method `20261120-190830-qwen35-balrog-requests-240-15d867`

Cold paired measurements for balrog requests starting at global offset 240. [run](experiments/formal/agent-sd-method/20261120-190830-qwen35-balrog-requests-240-15d867/run.json), [summary](experiments/formal/agent-sd-method/20261120-190830-qwen35-balrog-requests-240-15d867/summary.json), [log](logs/eval/formal/20261120-190830-qwen35-balrog-requests-240-15d867.20261120-190830-18c289.launcher.log), [status](logs/eval/formal/20261120-190830-qwen35-balrog-requests-240-15d867.20261120-190830-18c289.status).

- `20261120-190830-qwen35-balrog-requests-240-15d867` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-190830-qwen35-balrog-requests-240-15d867/summary.json).

### formal: agent-sd-method `20261120-200257-qwen35-sokoban-requests-240-a05128`

Cold paired measurements for sokoban requests starting at global offset 240. [run](experiments/formal/agent-sd-method/20261120-200257-qwen35-sokoban-requests-240-a05128/run.json), [summary](experiments/formal/agent-sd-method/20261120-200257-qwen35-sokoban-requests-240-a05128/summary.json), [log](logs/eval/formal/20261120-200257-qwen35-sokoban-requests-240-a05128.20261120-200257-cb9224.launcher.log), [status](logs/eval/formal/20261120-200257-qwen35-sokoban-requests-240-a05128.20261120-200257-cb9224.status).

- `20261120-182816-qwen35-osworld-requests-200-1398e2` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-182816-qwen35-osworld-requests-200-1398e2/summary.json).

### formal: agent-sd-method `20261120-202439-qwen35-crafter-requests-240-5c6e6a`

Cold paired measurements for crafter requests starting at global offset 240. [run](experiments/formal/agent-sd-method/20261120-202439-qwen35-crafter-requests-240-5c6e6a/run.json), [summary](experiments/formal/agent-sd-method/20261120-202439-qwen35-crafter-requests-240-5c6e6a/summary.json), [log](logs/eval/formal/20261120-202439-qwen35-crafter-requests-240-5c6e6a.20261120-202439-265a54.launcher.log), [status](logs/eval/formal/20261120-202439-qwen35-crafter-requests-240-5c6e6a.20261120-202439-265a54.status).

### debug: agent-sd-method `20261120-204146-qwen35-interim-paired-results-d91266`

Interim comparison from the running Qwen3.5 formal queue. [Run](experiments/debug/agent-sd-method/20261120-204146-qwen35-interim-paired-results-d91266/run.json), [summary](experiments/debug/agent-sd-method/20261120-204146-qwen35-interim-paired-results-d91266/summary.json), [results](experiments/debug/agent-sd-method/20261120-204146-qwen35-interim-paired-results-d91266/results/metrics.json), [log](logs/eval/debug/20261120-204146-qwen35-interim-paired-results-d91266.20261120-204146-73e8de.launcher.log), [status](logs/eval/debug/20261120-204146-qwen35-interim-paired-results-d91266.20261120-204146-73e8de.status).

### smoke: agent-sd-method `20261120-205844-qwen35-return-cpu-f1c1b1`

Validate three-drafter Qwen3.5 ReTurn on tiny CPU models before queuing GPU work. [run](experiments/smoke/agent-sd-method/20261120-205844-qwen35-return-cpu-f1c1b1/run.json), [summary](experiments/smoke/agent-sd-method/20261120-205844-qwen35-return-cpu-f1c1b1/summary.json), [log](logs/eval/smoke/20261120-205844-qwen35-return-cpu-f1c1b1.20261120-205844-915de9.launcher.log), [status](logs/eval/smoke/20261120-205844-qwen35-return-cpu-f1c1b1.20261120-205844-915de9.status).

### formal: agent-sd-method `20261120-205856-qwen35-return-queue-838e1e`

Measure full ReTurn on all three Qwen3.5 drafters on the 1,600 existing cold requests. [run](experiments/formal/agent-sd-method/20261120-205856-qwen35-return-queue-838e1e/run.json), [summary](experiments/formal/agent-sd-method/20261120-205856-qwen35-return-queue-838e1e/summary.json), [log](logs/eval/formal/20261120-205856-qwen35-return-queue-838e1e.20261120-205856-71a1ec.launcher.log), [status](logs/eval/formal/20261120-205856-qwen35-return-queue-838e1e.20261120-205856-71a1ec.status).

### smoke: agent-sd-method `20261120-205924-qwen35-return-cpu-d803eb`

Validate three-drafter Qwen3.5 ReTurn on tiny CPU models before queuing GPU work. [run](experiments/smoke/agent-sd-method/20261120-205924-qwen35-return-cpu-d803eb/run.json), [summary](experiments/smoke/agent-sd-method/20261120-205924-qwen35-return-cpu-d803eb/summary.json), [log](logs/eval/smoke/20261120-205924-qwen35-return-cpu-d803eb.20261120-205924-0e3cde.launcher.log), [status](logs/eval/smoke/20261120-205924-qwen35-return-cpu-d803eb.20261120-205924-0e3cde.status).

### formal: agent-sd-method `20261120-205942-qwen35-return-queue-4dc136`

Measure full ReTurn on all three Qwen3.5 drafters on the 1,600 existing cold requests. [run](experiments/formal/agent-sd-method/20261120-205942-qwen35-return-queue-4dc136/run.json), [summary](experiments/formal/agent-sd-method/20261120-205942-qwen35-return-queue-4dc136/summary.json), [log](logs/eval/formal/20261120-205942-qwen35-return-queue-4dc136.20261120-205942-29afd4.launcher.log), [status](logs/eval/formal/20261120-205942-qwen35-return-queue-4dc136.20261120-205942-29afd4.status).

- `20261120-202439-qwen35-crafter-requests-240-5c6e6a` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-202439-qwen35-crafter-requests-240-5c6e6a/summary.json).

### formal: agent-sd-method `20261120-215443-qwen35-osworld-requests-240-d61296`

Cold paired measurements for osworld requests starting at global offset 240. [run](experiments/formal/agent-sd-method/20261120-215443-qwen35-osworld-requests-240-d61296/run.json), [summary](experiments/formal/agent-sd-method/20261120-215443-qwen35-osworld-requests-240-d61296/summary.json), [log](logs/eval/formal/20261120-215443-qwen35-osworld-requests-240-d61296.20261120-215443-37010a.launcher.log), [status](logs/eval/formal/20261120-215443-qwen35-osworld-requests-240-d61296.20261120-215443-37010a.status).

- `20261120-200257-qwen35-sokoban-requests-240-a05128` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-200257-qwen35-sokoban-requests-240-a05128/summary.json).

### formal: agent-sd-method `20261120-220250-qwen35-balrog-requests-280-c7f372`

Cold paired measurements for balrog requests starting at global offset 280. [run](experiments/formal/agent-sd-method/20261120-220250-qwen35-balrog-requests-280-c7f372/run.json), [summary](experiments/formal/agent-sd-method/20261120-220250-qwen35-balrog-requests-280-c7f372/summary.json), [log](logs/eval/formal/20261120-220250-qwen35-balrog-requests-280-c7f372.20261120-220250-25a7c5.launcher.log), [status](logs/eval/formal/20261120-220250-qwen35-balrog-requests-280-c7f372.20261120-220250-25a7c5.status).

- `20261120-220250-qwen35-balrog-requests-280-c7f372` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-220250-qwen35-balrog-requests-280-c7f372/summary.json).

### formal: agent-sd-method `20261120-230234-qwen35-sokoban-requests-280-61db86`

Cold paired measurements for sokoban requests starting at global offset 280. [run](experiments/formal/agent-sd-method/20261120-230234-qwen35-sokoban-requests-280-61db86/run.json), [summary](experiments/formal/agent-sd-method/20261120-230234-qwen35-sokoban-requests-280-61db86/summary.json), [log](logs/eval/formal/20261120-230234-qwen35-sokoban-requests-280-61db86.20261120-230234-1811d4.launcher.log), [status](logs/eval/formal/20261120-230234-qwen35-sokoban-requests-280-61db86.20261120-230234-1811d4.status).

- `20261120-215443-qwen35-osworld-requests-240-d61296` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-215443-qwen35-osworld-requests-240-d61296/summary.json).

### formal: agent-sd-method `20261120-235025-qwen35-crafter-requests-280-430d90`

Cold paired measurements for crafter requests starting at global offset 280. [run](experiments/formal/agent-sd-method/20261120-235025-qwen35-crafter-requests-280-430d90/run.json), [summary](experiments/formal/agent-sd-method/20261120-235025-qwen35-crafter-requests-280-430d90/summary.json), [log](logs/eval/formal/20261120-235025-qwen35-crafter-requests-280-430d90.20261120-235025-1a1ef4.launcher.log), [status](logs/eval/formal/20261120-235025-qwen35-crafter-requests-280-430d90.20261120-235025-1a1ef4.status).

- `20261120-230234-qwen35-sokoban-requests-280-61db86` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-230234-qwen35-sokoban-requests-280-61db86/summary.json).

### formal: agent-sd-method `20261121-004120-qwen35-osworld-requests-280-f6f9e3`

Cold paired measurements for osworld requests starting at global offset 280. [run](experiments/formal/agent-sd-method/20261121-004120-qwen35-osworld-requests-280-f6f9e3/run.json), [summary](experiments/formal/agent-sd-method/20261121-004120-qwen35-osworld-requests-280-f6f9e3/summary.json), [log](logs/eval/formal/20261121-004120-qwen35-osworld-requests-280-f6f9e3.20261121-004120-2474e2.launcher.log), [status](logs/eval/formal/20261121-004120-qwen35-osworld-requests-280-f6f9e3.20261121-004120-2474e2.status).

- `20261120-235025-qwen35-crafter-requests-280-430d90` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-235025-qwen35-crafter-requests-280-430d90/summary.json).

### formal: agent-sd-method `20261121-011025-qwen35-balrog-requests-320-e126f3`

Cold paired measurements for balrog requests starting at global offset 320. [run](experiments/formal/agent-sd-method/20261121-011025-qwen35-balrog-requests-320-e126f3/run.json), [summary](experiments/formal/agent-sd-method/20261121-011025-qwen35-balrog-requests-320-e126f3/summary.json), [log](logs/eval/formal/20261121-011025-qwen35-balrog-requests-320-e126f3.20261121-011025-2d5acc.launcher.log), [status](logs/eval/formal/20261121-011025-qwen35-balrog-requests-320-e126f3.20261121-011025-2d5acc.status).

- `20261121-011025-qwen35-balrog-requests-320-e126f3` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-011025-qwen35-balrog-requests-320-e126f3/summary.json).

### formal: agent-sd-method `20261121-015101-qwen35-sokoban-requests-320-6889c0`

Cold paired measurements for sokoban requests starting at global offset 320. [run](experiments/formal/agent-sd-method/20261121-015101-qwen35-sokoban-requests-320-6889c0/run.json), [summary](experiments/formal/agent-sd-method/20261121-015101-qwen35-sokoban-requests-320-6889c0/summary.json), [log](logs/eval/formal/20261121-015101-qwen35-sokoban-requests-320-6889c0.20261121-015101-2e07e1.launcher.log), [status](logs/eval/formal/20261121-015101-qwen35-sokoban-requests-320-6889c0.20261121-015101-2e07e1.status).

- `20261121-004120-qwen35-osworld-requests-280-f6f9e3` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-004120-qwen35-osworld-requests-280-f6f9e3/summary.json).

### formal: agent-sd-method `20261121-022739-qwen35-crafter-requests-320-25aed5`

Cold paired measurements for crafter requests starting at global offset 320. [run](experiments/formal/agent-sd-method/20261121-022739-qwen35-crafter-requests-320-25aed5/run.json), [summary](experiments/formal/agent-sd-method/20261121-022739-qwen35-crafter-requests-320-25aed5/summary.json), [log](logs/eval/formal/20261121-022739-qwen35-crafter-requests-320-25aed5.20261121-022739-0abb75.launcher.log), [status](logs/eval/formal/20261121-022739-qwen35-crafter-requests-320-25aed5.20261121-022739-0abb75.status).

- `20261121-022739-qwen35-crafter-requests-320-25aed5` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-022739-qwen35-crafter-requests-320-25aed5/summary.json).

### formal: agent-sd-method `20261121-035044-qwen35-osworld-requests-320-2e5092`

Cold paired measurements for osworld requests starting at global offset 320. [run](experiments/formal/agent-sd-method/20261121-035044-qwen35-osworld-requests-320-2e5092/run.json), [summary](experiments/formal/agent-sd-method/20261121-035044-qwen35-osworld-requests-320-2e5092/summary.json), [log](logs/eval/formal/20261121-035044-qwen35-osworld-requests-320-2e5092.20261121-035044-719757.launcher.log), [status](logs/eval/formal/20261121-035044-qwen35-osworld-requests-320-2e5092.20261121-035044-719757.status).

- `20261121-015101-qwen35-sokoban-requests-320-6889c0` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-015101-qwen35-sokoban-requests-320-6889c0/summary.json).

### formal: agent-sd-method `20261121-040514-qwen35-balrog-requests-360-6dd097`

Cold paired measurements for balrog requests starting at global offset 360. [run](experiments/formal/agent-sd-method/20261121-040514-qwen35-balrog-requests-360-6dd097/run.json), [summary](experiments/formal/agent-sd-method/20261121-040514-qwen35-balrog-requests-360-6dd097/summary.json), [log](logs/eval/formal/20261121-040514-qwen35-balrog-requests-360-6dd097.20261121-040514-4381e8.launcher.log), [status](logs/eval/formal/20261121-040514-qwen35-balrog-requests-360-6dd097.20261121-040514-4381e8.status).

- `20261121-040514-qwen35-balrog-requests-360-6dd097` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-040514-qwen35-balrog-requests-360-6dd097/summary.json).

### formal: agent-sd-method `20261121-044845-qwen35-sokoban-requests-360-e24221`

Cold paired measurements for sokoban requests starting at global offset 360. [run](experiments/formal/agent-sd-method/20261121-044845-qwen35-sokoban-requests-360-e24221/run.json), [summary](experiments/formal/agent-sd-method/20261121-044845-qwen35-sokoban-requests-360-e24221/summary.json), [log](logs/eval/formal/20261121-044845-qwen35-sokoban-requests-360-e24221.20261121-044845-e0ce81.launcher.log), [status](logs/eval/formal/20261121-044845-qwen35-sokoban-requests-360-e24221.20261121-044845-e0ce81.status).

- `20261121-035044-qwen35-osworld-requests-320-2e5092` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-035044-qwen35-osworld-requests-320-2e5092/summary.json).

### formal: agent-sd-method `20261121-053932-qwen35-crafter-requests-360-a2d0aa`

Cold paired measurements for crafter requests starting at global offset 360. [run](experiments/formal/agent-sd-method/20261121-053932-qwen35-crafter-requests-360-a2d0aa/run.json), [summary](experiments/formal/agent-sd-method/20261121-053932-qwen35-crafter-requests-360-a2d0aa/summary.json), [log](logs/eval/formal/20261121-053932-qwen35-crafter-requests-360-a2d0aa.20261121-053932-fdc3b5.launcher.log), [status](logs/eval/formal/20261121-053932-qwen35-crafter-requests-360-a2d0aa.20261121-053932-fdc3b5.status).

- `20261121-044845-qwen35-sokoban-requests-360-e24221` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-044845-qwen35-sokoban-requests-360-e24221/summary.json).

### formal: agent-sd-method `20261121-063556-qwen35-osworld-requests-360-c6dd32`

Cold paired measurements for osworld requests starting at global offset 360. [run](experiments/formal/agent-sd-method/20261121-063556-qwen35-osworld-requests-360-c6dd32/run.json), [summary](experiments/formal/agent-sd-method/20261121-063556-qwen35-osworld-requests-360-c6dd32/summary.json), [log](logs/eval/formal/20261121-063556-qwen35-osworld-requests-360-c6dd32.20261121-063556-3965cc.launcher.log), [status](logs/eval/formal/20261121-063556-qwen35-osworld-requests-360-c6dd32.20261121-063556-3965cc.status).

- `20261121-053932-qwen35-crafter-requests-360-a2d0aa` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-053932-qwen35-crafter-requests-360-a2d0aa/summary.json).

- `20261121-063556-qwen35-osworld-requests-360-c6dd32` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261121-063556-qwen35-osworld-requests-360-c6dd32/summary.json).

- `20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528` formal exit=0. [Summary](experiments/formal/agent-sd-method/20261120-154853-qwen35-fp32-resume-gpu2-5-ba6528/summary.json).

### smoke: agent-sd-method `20261121-084457-qwen35-return-pipeline-smoke-1eca89`

Qwen3.5 ReTurn pipeline-smoke on reserved pair (2, 3). [run](experiments/smoke/agent-sd-method/20261121-084457-qwen35-return-pipeline-smoke-1eca89/run.json), [summary](experiments/smoke/agent-sd-method/20261121-084457-qwen35-return-pipeline-smoke-1eca89/summary.json), [log](logs/eval/smoke/20261121-084457-qwen35-return-pipeline-smoke-1eca89.20261121-084457-99ae14.launcher.log), [status](logs/eval/smoke/20261121-084457-qwen35-return-pipeline-smoke-1eca89.20261121-084457-99ae14.status).

- `20261121-084457-qwen35-return-pipeline-smoke-1eca89` smoke finished. [Summary](experiments/smoke/agent-sd-method/20261121-084457-qwen35-return-pipeline-smoke-1eca89/summary.json).

### debug: agent-sd-method `20261121-085351-qwen35-return-features-000-dcf0fc`

Qwen3.5 ReTurn features-000 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-000-dcf0fc/run.json), [summary](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-000-dcf0fc/summary.json), [log](logs/data/debug/20261121-085351-qwen35-return-features-000-dcf0fc.20261121-085351-ecd77b.launcher.log), [status](logs/data/debug/20261121-085351-qwen35-return-features-000-dcf0fc.20261121-085351-ecd77b.status).

### debug: agent-sd-method `20261121-085351-qwen35-return-features-020-51cc75`

Qwen3.5 ReTurn features-020 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-020-51cc75/run.json), [summary](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-020-51cc75/summary.json), [log](logs/data/debug/20261121-085351-qwen35-return-features-020-51cc75.20261121-085351-ff7b47.launcher.log), [status](logs/data/debug/20261121-085351-qwen35-return-features-020-51cc75.20261121-085351-ff7b47.status).

- `20261121-085351-qwen35-return-features-000-dcf0fc` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-000-dcf0fc/summary.json).

### debug: agent-sd-method `20261121-090428-qwen35-return-features-040-346180`

Qwen3.5 ReTurn features-040 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-090428-qwen35-return-features-040-346180/run.json), [summary](experiments/debug/agent-sd-method/20261121-090428-qwen35-return-features-040-346180/summary.json), [log](logs/data/debug/20261121-090428-qwen35-return-features-040-346180.20261121-090428-957be1.launcher.log), [status](logs/data/debug/20261121-090428-qwen35-return-features-040-346180.20261121-090428-957be1.status).

- `20261121-085351-qwen35-return-features-020-51cc75` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-085351-qwen35-return-features-020-51cc75/summary.json).

### debug: agent-sd-method `20261121-090448-qwen35-return-features-060-08d2ee`

Qwen3.5 ReTurn features-060 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-090448-qwen35-return-features-060-08d2ee/run.json), [summary](experiments/debug/agent-sd-method/20261121-090448-qwen35-return-features-060-08d2ee/summary.json), [log](logs/data/debug/20261121-090448-qwen35-return-features-060-08d2ee.20261121-090448-0c9dfd.launcher.log), [status](logs/data/debug/20261121-090448-qwen35-return-features-060-08d2ee.20261121-090448-0c9dfd.status).

- `20261121-090428-qwen35-return-features-040-346180` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-090428-qwen35-return-features-040-346180/summary.json).

### debug: agent-sd-method `20261121-091601-qwen35-return-features-080-fc9d5b`

Qwen3.5 ReTurn features-080 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-091601-qwen35-return-features-080-fc9d5b/run.json), [summary](experiments/debug/agent-sd-method/20261121-091601-qwen35-return-features-080-fc9d5b/summary.json), [log](logs/data/debug/20261121-091601-qwen35-return-features-080-fc9d5b.20261121-091601-46810b.launcher.log), [status](logs/data/debug/20261121-091601-qwen35-return-features-080-fc9d5b.20261121-091601-46810b.status).

- `20261121-090448-qwen35-return-features-060-08d2ee` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-090448-qwen35-return-features-060-08d2ee/summary.json).

### debug: agent-sd-method `20261121-092536-qwen35-return-features-100-ecb57e`

Qwen3.5 ReTurn features-100 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-092536-qwen35-return-features-100-ecb57e/run.json), [summary](experiments/debug/agent-sd-method/20261121-092536-qwen35-return-features-100-ecb57e/summary.json), [log](logs/data/debug/20261121-092536-qwen35-return-features-100-ecb57e.20261121-092536-e6767b.launcher.log), [status](logs/data/debug/20261121-092536-qwen35-return-features-100-ecb57e.20261121-092536-e6767b.status).

- `20261121-091601-qwen35-return-features-080-fc9d5b` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-091601-qwen35-return-features-080-fc9d5b/summary.json).

### debug: agent-sd-method `20261121-093845-qwen35-return-features-120-d870b5`

Qwen3.5 ReTurn features-120 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-093845-qwen35-return-features-120-d870b5/run.json), [summary](experiments/debug/agent-sd-method/20261121-093845-qwen35-return-features-120-d870b5/summary.json), [log](logs/data/debug/20261121-093845-qwen35-return-features-120-d870b5.20261121-093845-e26017.launcher.log), [status](logs/data/debug/20261121-093845-qwen35-return-features-120-d870b5.20261121-093845-e26017.status).

- `20261121-092536-qwen35-return-features-100-ecb57e` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-092536-qwen35-return-features-100-ecb57e/summary.json).

### debug: agent-sd-method `20261121-095001-qwen35-return-features-140-743ab2`

Qwen3.5 ReTurn features-140 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-095001-qwen35-return-features-140-743ab2/run.json), [summary](experiments/debug/agent-sd-method/20261121-095001-qwen35-return-features-140-743ab2/summary.json), [log](logs/data/debug/20261121-095001-qwen35-return-features-140-743ab2.20261121-095001-a99a24.launcher.log), [status](logs/data/debug/20261121-095001-qwen35-return-features-140-743ab2.20261121-095001-a99a24.status).

- `20261121-093845-qwen35-return-features-120-d870b5` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-093845-qwen35-return-features-120-d870b5/summary.json).

### debug: agent-sd-method `20261121-095844-qwen35-return-features-160-768953`

Qwen3.5 ReTurn features-160 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-095844-qwen35-return-features-160-768953/run.json), [summary](experiments/debug/agent-sd-method/20261121-095844-qwen35-return-features-160-768953/summary.json), [log](logs/data/debug/20261121-095844-qwen35-return-features-160-768953.20261121-095844-fe85d1.launcher.log), [status](logs/data/debug/20261121-095844-qwen35-return-features-160-768953.20261121-095844-fe85d1.status).

- `20261121-095001-qwen35-return-features-140-743ab2` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-095001-qwen35-return-features-140-743ab2/summary.json).

### debug: agent-sd-method `20261121-101029-qwen35-return-features-180-d04df2`

Qwen3.5 ReTurn features-180 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-101029-qwen35-return-features-180-d04df2/run.json), [summary](experiments/debug/agent-sd-method/20261121-101029-qwen35-return-features-180-d04df2/summary.json), [log](logs/data/debug/20261121-101029-qwen35-return-features-180-d04df2.20261121-101029-ef4af4.launcher.log), [status](logs/data/debug/20261121-101029-qwen35-return-features-180-d04df2.20261121-101029-ef4af4.status).

- `20261121-095844-qwen35-return-features-160-768953` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-095844-qwen35-return-features-160-768953/summary.json).

### debug: agent-sd-method `20261121-102043-qwen35-return-features-200-c7fc7e`

Qwen3.5 ReTurn features-200 on reserved pair (2, 3). [run](experiments/debug/agent-sd-method/20261121-102043-qwen35-return-features-200-c7fc7e/run.json), [summary](experiments/debug/agent-sd-method/20261121-102043-qwen35-return-features-200-c7fc7e/summary.json), [log](logs/data/debug/20261121-102043-qwen35-return-features-200-c7fc7e.20261121-102043-553251.launcher.log), [status](logs/data/debug/20261121-102043-qwen35-return-features-200-c7fc7e.20261121-102043-553251.status).

- `20261121-101029-qwen35-return-features-180-d04df2` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-101029-qwen35-return-features-180-d04df2/summary.json).

### debug: agent-sd-method `20261121-102813-qwen35-return-features-220-fb9564`

Qwen3.5 ReTurn features-220 on reserved pair (4, 5). [run](experiments/debug/agent-sd-method/20261121-102813-qwen35-return-features-220-fb9564/run.json), [summary](experiments/debug/agent-sd-method/20261121-102813-qwen35-return-features-220-fb9564/summary.json), [log](logs/data/debug/20261121-102813-qwen35-return-features-220-fb9564.20261121-102813-ca6990.launcher.log), [status](logs/data/debug/20261121-102813-qwen35-return-features-220-fb9564.20261121-102813-ca6990.status).

- `20261121-102043-qwen35-return-features-200-c7fc7e` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-102043-qwen35-return-features-200-c7fc7e/summary.json).

- `20261121-102813-qwen35-return-features-220-fb9564` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-102813-qwen35-return-features-220-fb9564/summary.json).

### debug: agent-sd-method `20261121-104717-qwen35-return-fit-eagle3-25203f`

Qwen3.5 ReTurn fit-eagle3 on reserved pair (2,). [run](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-eagle3-25203f/run.json), [summary](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-eagle3-25203f/summary.json), [log](logs/train/debug/20261121-104717-qwen35-return-fit-eagle3-25203f.20261121-104717-f622ba.launcher.log), [status](logs/train/debug/20261121-104717-qwen35-return-fit-eagle3-25203f.20261121-104717-f622ba.status).

### debug: agent-sd-method `20261121-104717-qwen35-return-fit-dflash-d624c2`

Qwen3.5 ReTurn fit-dflash on reserved pair (3,). [run](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-dflash-d624c2/run.json), [summary](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-dflash-d624c2/summary.json), [log](logs/train/debug/20261121-104717-qwen35-return-fit-dflash-d624c2.20261121-104717-0ae891.launcher.log), [status](logs/train/debug/20261121-104717-qwen35-return-fit-dflash-d624c2.20261121-104717-0ae891.status).

### debug: agent-sd-method `20261121-104718-qwen35-return-fit-mmflash-20811e`

Qwen3.5 ReTurn fit-mmflash on reserved pair (4,). [run](experiments/debug/agent-sd-method/20261121-104718-qwen35-return-fit-mmflash-20811e/run.json), [summary](experiments/debug/agent-sd-method/20261121-104718-qwen35-return-fit-mmflash-20811e/summary.json), [log](logs/train/debug/20261121-104718-qwen35-return-fit-mmflash-20811e.20261121-104718-530944.launcher.log), [status](logs/train/debug/20261121-104718-qwen35-return-fit-mmflash-20811e.20261121-104718-530944.status).

- `20261121-104718-qwen35-return-fit-mmflash-20811e` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-104718-qwen35-return-fit-mmflash-20811e/summary.json).

- `20261121-104717-qwen35-return-fit-dflash-d624c2` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-dflash-d624c2/summary.json).

- `20261121-104717-qwen35-return-fit-eagle3-25203f` debug finished. [Summary](experiments/debug/agent-sd-method/20261121-104717-qwen35-return-fit-eagle3-25203f/summary.json).

### smoke: agent-sd-method `20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b`

Qwen3.5 ReTurn learned-checkpoint-smoke on reserved pair (2, 3). [run](experiments/smoke/agent-sd-method/20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b/run.json), [summary](experiments/smoke/agent-sd-method/20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b/summary.json), [log](logs/eval/smoke/20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b.20261121-105540-1bf47b.launcher.log), [status](logs/eval/smoke/20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b.20261121-105540-1bf47b.status).

- `20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b` smoke finished. [Summary](experiments/smoke/agent-sd-method/20261121-105540-qwen35-return-learned-checkpoint-smoke-1e8a0b/summary.json).

### formal: agent-sd-method `20261121-111044-qwen35-return-balrog-000-3bd878`

Qwen3.5 ReTurn balrog-000 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-balrog-000-3bd878/run.json), [summary](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-balrog-000-3bd878/summary.json), [log](logs/eval/formal/20261121-111044-qwen35-return-balrog-000-3bd878.20261121-111044-c87873.launcher.log), [status](logs/eval/formal/20261121-111044-qwen35-return-balrog-000-3bd878.20261121-111044-c87873.status).

### formal: agent-sd-method `20261121-111044-qwen35-return-osworld-000-96282e`

Qwen3.5 ReTurn osworld-000 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-osworld-000-96282e/run.json), [summary](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-osworld-000-96282e/summary.json), [log](logs/eval/formal/20261121-111044-qwen35-return-osworld-000-96282e.20261121-111044-0076d3.launcher.log), [status](logs/eval/formal/20261121-111044-qwen35-return-osworld-000-96282e.20261121-111044-0076d3.status).

- `20261121-111044-qwen35-return-balrog-000-3bd878` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-balrog-000-3bd878/summary.json).

### formal: agent-sd-method `20261121-114146-qwen35-return-sokoban-000-4ccf74`

Qwen3.5 ReTurn sokoban-000 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-114146-qwen35-return-sokoban-000-4ccf74/run.json), [summary](experiments/formal/agent-sd-method/20261121-114146-qwen35-return-sokoban-000-4ccf74/summary.json), [log](logs/eval/formal/20261121-114146-qwen35-return-sokoban-000-4ccf74.20261121-114146-108136.launcher.log), [status](logs/eval/formal/20261121-114146-qwen35-return-sokoban-000-4ccf74.20261121-114146-108136.status).

- `20261121-111044-qwen35-return-osworld-000-96282e` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-111044-qwen35-return-osworld-000-96282e/summary.json).

### formal: agent-sd-method `20261121-121408-qwen35-return-crafter-040-e8b660`

Qwen3.5 ReTurn crafter-040 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-121408-qwen35-return-crafter-040-e8b660/run.json), [summary](experiments/formal/agent-sd-method/20261121-121408-qwen35-return-crafter-040-e8b660/summary.json), [log](logs/eval/formal/20261121-121408-qwen35-return-crafter-040-e8b660.20261121-121408-e1f6ab.launcher.log), [status](logs/eval/formal/20261121-121408-qwen35-return-crafter-040-e8b660.20261121-121408-e1f6ab.status).

- `20261121-114146-qwen35-return-sokoban-000-4ccf74` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-114146-qwen35-return-sokoban-000-4ccf74/summary.json).

### formal: agent-sd-method `20261121-125902-qwen35-return-crafter-000-7d32fc`

Qwen3.5 ReTurn crafter-000 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-125902-qwen35-return-crafter-000-7d32fc/run.json), [summary](experiments/formal/agent-sd-method/20261121-125902-qwen35-return-crafter-000-7d32fc/summary.json), [log](logs/eval/formal/20261121-125902-qwen35-return-crafter-000-7d32fc.20261121-125902-e9e3dd.launcher.log), [status](logs/eval/formal/20261121-125902-qwen35-return-crafter-000-7d32fc.20261121-125902-e9e3dd.status).

- `20261121-121408-qwen35-return-crafter-040-e8b660` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-121408-qwen35-return-crafter-040-e8b660/summary.json).

### formal: agent-sd-method `20261121-130948-qwen35-return-balrog-080-33b35d`

Qwen3.5 ReTurn balrog-080 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-130948-qwen35-return-balrog-080-33b35d/run.json), [summary](experiments/formal/agent-sd-method/20261121-130948-qwen35-return-balrog-080-33b35d/summary.json), [log](logs/eval/formal/20261121-130948-qwen35-return-balrog-080-33b35d.20261121-130948-018efd.launcher.log), [status](logs/eval/formal/20261121-130948-qwen35-return-balrog-080-33b35d.20261121-130948-018efd.status).

- `20261121-130948-qwen35-return-balrog-080-33b35d` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-130948-qwen35-return-balrog-080-33b35d/summary.json).

### formal: agent-sd-method `20261121-134031-qwen35-return-crafter-080-ee3ffb`

Qwen3.5 ReTurn crafter-080 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-134031-qwen35-return-crafter-080-ee3ffb/run.json), [summary](experiments/formal/agent-sd-method/20261121-134031-qwen35-return-crafter-080-ee3ffb/summary.json), [log](logs/eval/formal/20261121-134031-qwen35-return-crafter-080-ee3ffb.20261121-134031-c62b8d.launcher.log), [status](logs/eval/formal/20261121-134031-qwen35-return-crafter-080-ee3ffb.20261121-134031-c62b8d.status).

- `20261121-125902-qwen35-return-crafter-000-7d32fc` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-125902-qwen35-return-crafter-000-7d32fc/summary.json).

### formal: agent-sd-method `20261121-135703-qwen35-return-balrog-040-05fae4`

Qwen3.5 ReTurn balrog-040 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-135703-qwen35-return-balrog-040-05fae4/run.json), [summary](experiments/formal/agent-sd-method/20261121-135703-qwen35-return-balrog-040-05fae4/summary.json), [log](logs/eval/formal/20261121-135703-qwen35-return-balrog-040-05fae4.20261121-135703-12c05a.launcher.log), [status](logs/eval/formal/20261121-135703-qwen35-return-balrog-040-05fae4.20261121-135703-12c05a.status).

- `20261121-135703-qwen35-return-balrog-040-05fae4` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-135703-qwen35-return-balrog-040-05fae4/summary.json).

### formal: agent-sd-method `20261121-142723-qwen35-return-sokoban-040-213dfb`

Qwen3.5 ReTurn sokoban-040 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-142723-qwen35-return-sokoban-040-213dfb/run.json), [summary](experiments/formal/agent-sd-method/20261121-142723-qwen35-return-sokoban-040-213dfb/summary.json), [log](logs/eval/formal/20261121-142723-qwen35-return-sokoban-040-213dfb.20261121-142723-e9967d.launcher.log), [status](logs/eval/formal/20261121-142723-qwen35-return-sokoban-040-213dfb.20261121-142723-e9967d.status).

- `20261121-134031-qwen35-return-crafter-080-ee3ffb` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-134031-qwen35-return-crafter-080-ee3ffb/summary.json).

### formal: agent-sd-method `20261121-144031-qwen35-return-osworld-080-6f2ad4`

Qwen3.5 ReTurn osworld-080 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-144031-qwen35-return-osworld-080-6f2ad4/run.json), [summary](experiments/formal/agent-sd-method/20261121-144031-qwen35-return-osworld-080-6f2ad4/summary.json), [log](logs/eval/formal/20261121-144031-qwen35-return-osworld-080-6f2ad4.20261121-144031-13a724.launcher.log), [status](logs/eval/formal/20261121-144031-qwen35-return-osworld-080-6f2ad4.20261121-144031-13a724.status).

- `20261121-142723-qwen35-return-sokoban-040-213dfb` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-142723-qwen35-return-sokoban-040-213dfb/summary.json).

### formal: agent-sd-method `20261121-153456-qwen35-return-osworld-040-c66c00`

Qwen3.5 ReTurn osworld-040 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-153456-qwen35-return-osworld-040-c66c00/run.json), [summary](experiments/formal/agent-sd-method/20261121-153456-qwen35-return-osworld-040-c66c00/summary.json), [log](logs/eval/formal/20261121-153456-qwen35-return-osworld-040-c66c00.20261121-153457-de7282.launcher.log), [status](logs/eval/formal/20261121-153456-qwen35-return-osworld-040-c66c00.20261121-153457-de7282.status).

- `20261121-144031-qwen35-return-osworld-080-6f2ad4` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-144031-qwen35-return-osworld-080-6f2ad4/summary.json).

### formal: agent-sd-method `20261121-154523-qwen35-return-crafter-120-4b14ff`

Qwen3.5 ReTurn crafter-120 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-154523-qwen35-return-crafter-120-4b14ff/run.json), [summary](experiments/formal/agent-sd-method/20261121-154523-qwen35-return-crafter-120-4b14ff/summary.json), [log](logs/eval/formal/20261121-154523-qwen35-return-crafter-120-4b14ff.20261121-154523-e2a218.launcher.log), [status](logs/eval/formal/20261121-154523-qwen35-return-crafter-120-4b14ff.20261121-154523-e2a218.status).

### debug: agent-sd-method `20261121-162354-qwen35-return-interim-effects-0ea1a2`

Compare Qwen3.5 ReTurn to each native drafter on identical requests that have measurements for all seven methods. [run](experiments/debug/agent-sd-method/20261121-162354-qwen35-return-interim-effects-0ea1a2/run.json), [summary](experiments/debug/agent-sd-method/20261121-162354-qwen35-return-interim-effects-0ea1a2/summary.json), [log](logs/eval/debug/20261121-162354-qwen35-return-interim-effects-0ea1a2.20261121-162354-d2f872.launcher.log), [status](logs/eval/debug/20261121-162354-qwen35-return-interim-effects-0ea1a2.20261121-162354-d2f872.status).

- `20261121-154523-qwen35-return-crafter-120-4b14ff` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-154523-qwen35-return-crafter-120-4b14ff/summary.json).

### formal: agent-sd-method `20261121-164303-qwen35-return-balrog-160-e8c9f6`

Qwen3.5 ReTurn balrog-160 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-164303-qwen35-return-balrog-160-e8c9f6/run.json), [summary](experiments/formal/agent-sd-method/20261121-164303-qwen35-return-balrog-160-e8c9f6/summary.json), [log](logs/eval/formal/20261121-164303-qwen35-return-balrog-160-e8c9f6.20261121-164303-d2bc81.launcher.log), [status](logs/eval/formal/20261121-164303-qwen35-return-balrog-160-e8c9f6.20261121-164303-d2bc81.status).

- `20261121-153456-qwen35-return-osworld-040-c66c00` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-153456-qwen35-return-osworld-040-c66c00/summary.json).

### formal: agent-sd-method `20261121-164646-qwen35-return-sokoban-080-a482da`

Qwen3.5 ReTurn sokoban-080 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-164646-qwen35-return-sokoban-080-a482da/run.json), [summary](experiments/formal/agent-sd-method/20261121-164646-qwen35-return-sokoban-080-a482da/summary.json), [log](logs/eval/formal/20261121-164646-qwen35-return-sokoban-080-a482da.20261121-164646-b99c0a.launcher.log), [status](logs/eval/formal/20261121-164646-qwen35-return-sokoban-080-a482da.20261121-164646-b99c0a.status).

- `20261121-164303-qwen35-return-balrog-160-e8c9f6` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-164303-qwen35-return-balrog-160-e8c9f6/summary.json).

### formal: agent-sd-method `20261121-171406-qwen35-return-sokoban-160-69f5ce`

Qwen3.5 ReTurn sokoban-160 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-171406-qwen35-return-sokoban-160-69f5ce/run.json), [summary](experiments/formal/agent-sd-method/20261121-171406-qwen35-return-sokoban-160-69f5ce/summary.json), [log](logs/eval/formal/20261121-171406-qwen35-return-sokoban-160-69f5ce.20261121-171406-7b4b36.launcher.log), [status](logs/eval/formal/20261121-171406-qwen35-return-sokoban-160-69f5ce.20261121-171406-7b4b36.status).

- `20261121-164646-qwen35-return-sokoban-080-a482da` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-164646-qwen35-return-sokoban-080-a482da/summary.json).

### formal: agent-sd-method `20261121-175357-qwen35-return-balrog-120-7f4605`

Qwen3.5 ReTurn balrog-120 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-175357-qwen35-return-balrog-120-7f4605/run.json), [summary](experiments/formal/agent-sd-method/20261121-175357-qwen35-return-balrog-120-7f4605/summary.json), [log](logs/eval/formal/20261121-175357-qwen35-return-balrog-120-7f4605.20261121-175357-fb74ef.launcher.log), [status](logs/eval/formal/20261121-175357-qwen35-return-balrog-120-7f4605.20261121-175357-fb74ef.status).

- `20261121-171406-qwen35-return-sokoban-160-69f5ce` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-171406-qwen35-return-sokoban-160-69f5ce/summary.json).

### formal: agent-sd-method `20261121-181915-qwen35-return-balrog-200-047c18`

Qwen3.5 ReTurn balrog-200 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-181915-qwen35-return-balrog-200-047c18/run.json), [summary](experiments/formal/agent-sd-method/20261121-181915-qwen35-return-balrog-200-047c18/summary.json), [log](logs/eval/formal/20261121-181915-qwen35-return-balrog-200-047c18.20261121-181915-51a116.launcher.log), [status](logs/eval/formal/20261121-181915-qwen35-return-balrog-200-047c18.20261121-181915-51a116.status).

- `20261121-175357-qwen35-return-balrog-120-7f4605` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-175357-qwen35-return-balrog-120-7f4605/summary.json).

### formal: agent-sd-method `20261121-182500-qwen35-return-sokoban-120-537b1e`

Qwen3.5 ReTurn sokoban-120 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-182500-qwen35-return-sokoban-120-537b1e/run.json), [summary](experiments/formal/agent-sd-method/20261121-182500-qwen35-return-sokoban-120-537b1e/summary.json), [log](logs/eval/formal/20261121-182500-qwen35-return-sokoban-120-537b1e.20261121-182500-4e76f2.launcher.log), [status](logs/eval/formal/20261121-182500-qwen35-return-sokoban-120-537b1e.20261121-182500-4e76f2.status).

- `20261121-181915-qwen35-return-balrog-200-047c18` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-181915-qwen35-return-balrog-200-047c18/summary.json).

### formal: agent-sd-method `20261121-190408-qwen35-return-sokoban-200-964a8f`

Qwen3.5 ReTurn sokoban-200 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-190408-qwen35-return-sokoban-200-964a8f/run.json), [summary](experiments/formal/agent-sd-method/20261121-190408-qwen35-return-sokoban-200-964a8f/summary.json), [log](logs/eval/formal/20261121-190408-qwen35-return-sokoban-200-964a8f.20261121-190408-23fde6.launcher.log), [status](logs/eval/formal/20261121-190408-qwen35-return-sokoban-200-964a8f.20261121-190408-23fde6.status).

- `20261121-182500-qwen35-return-sokoban-120-537b1e` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-182500-qwen35-return-sokoban-120-537b1e/summary.json).

### formal: agent-sd-method `20261121-194540-qwen35-return-osworld-120-b7f263`

Qwen3.5 ReTurn osworld-120 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-194540-qwen35-return-osworld-120-b7f263/run.json), [summary](experiments/formal/agent-sd-method/20261121-194540-qwen35-return-osworld-120-b7f263/summary.json), [log](logs/eval/formal/20261121-194540-qwen35-return-osworld-120-b7f263.20261121-194540-2aa6b0.launcher.log), [status](logs/eval/formal/20261121-194540-qwen35-return-osworld-120-b7f263.20261121-194540-2aa6b0.status).

- `20261121-190408-qwen35-return-sokoban-200-964a8f` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-190408-qwen35-return-sokoban-200-964a8f/summary.json).

### formal: agent-sd-method `20261121-200817-qwen35-return-osworld-200-239cd5`

Qwen3.5 ReTurn osworld-200 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-200817-qwen35-return-osworld-200-239cd5/run.json), [summary](experiments/formal/agent-sd-method/20261121-200817-qwen35-return-osworld-200-239cd5/summary.json), [log](logs/eval/formal/20261121-200817-qwen35-return-osworld-200-239cd5.20261121-200817-917222.launcher.log), [status](logs/eval/formal/20261121-200817-qwen35-return-osworld-200-239cd5.20261121-200817-917222.status).

- `20261121-194540-qwen35-return-osworld-120-b7f263` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-194540-qwen35-return-osworld-120-b7f263/summary.json).

### formal: agent-sd-method `20261121-205517-qwen35-return-crafter-160-b097b1`

Qwen3.5 ReTurn crafter-160 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-205517-qwen35-return-crafter-160-b097b1/run.json), [summary](experiments/formal/agent-sd-method/20261121-205517-qwen35-return-crafter-160-b097b1/summary.json), [log](logs/eval/formal/20261121-205517-qwen35-return-crafter-160-b097b1.20261121-205517-c20d67.launcher.log), [status](logs/eval/formal/20261121-205517-qwen35-return-crafter-160-b097b1.20261121-205517-c20d67.status).

- `20261121-200817-qwen35-return-osworld-200-239cd5` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-200817-qwen35-return-osworld-200-239cd5/summary.json).

### formal: agent-sd-method `20261121-212202-qwen35-return-crafter-240-57021d`

Qwen3.5 ReTurn crafter-240 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-212202-qwen35-return-crafter-240-57021d/run.json), [summary](experiments/formal/agent-sd-method/20261121-212202-qwen35-return-crafter-240-57021d/summary.json), [log](logs/eval/formal/20261121-212202-qwen35-return-crafter-240-57021d.20261121-212202-aea22a.launcher.log), [status](logs/eval/formal/20261121-212202-qwen35-return-crafter-240-57021d.20261121-212202-aea22a.status).

- `20261121-205517-qwen35-return-crafter-160-b097b1` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-205517-qwen35-return-crafter-160-b097b1/summary.json).

### formal: agent-sd-method `20261121-215242-qwen35-return-osworld-160-75abd3`

Qwen3.5 ReTurn osworld-160 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-215242-qwen35-return-osworld-160-75abd3/run.json), [summary](experiments/formal/agent-sd-method/20261121-215242-qwen35-return-osworld-160-75abd3/summary.json), [log](logs/eval/formal/20261121-215242-qwen35-return-osworld-160-75abd3.20261121-215242-2adfe8.launcher.log), [status](logs/eval/formal/20261121-215242-qwen35-return-osworld-160-75abd3.20261121-215242-2adfe8.status).

- `20261121-212202-qwen35-return-crafter-240-57021d` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-212202-qwen35-return-crafter-240-57021d/summary.json).

### formal: agent-sd-method `20261121-222244-qwen35-return-osworld-240-238e6f`

Qwen3.5 ReTurn osworld-240 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-222244-qwen35-return-osworld-240-238e6f/run.json), [summary](experiments/formal/agent-sd-method/20261121-222244-qwen35-return-osworld-240-238e6f/summary.json), [log](logs/eval/formal/20261121-222244-qwen35-return-osworld-240-238e6f.20261121-222244-bd6e9e.launcher.log), [status](logs/eval/formal/20261121-222244-qwen35-return-osworld-240-238e6f.20261121-222244-bd6e9e.status).

- `20261121-215242-qwen35-return-osworld-160-75abd3` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-215242-qwen35-return-osworld-160-75abd3/summary.json).

### formal: agent-sd-method `20261121-225928-qwen35-return-crafter-200-93b933`

Qwen3.5 ReTurn crafter-200 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-225928-qwen35-return-crafter-200-93b933/run.json), [summary](experiments/formal/agent-sd-method/20261121-225928-qwen35-return-crafter-200-93b933/summary.json), [log](logs/eval/formal/20261121-225928-qwen35-return-crafter-200-93b933.20261121-225928-f65671.launcher.log), [status](logs/eval/formal/20261121-225928-qwen35-return-crafter-200-93b933.20261121-225928-f65671.status).

- `20261121-222244-qwen35-return-osworld-240-238e6f` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-222244-qwen35-return-osworld-240-238e6f/summary.json).

### formal: agent-sd-method `20261121-233732-qwen35-return-crafter-280-b7e5a0`

Qwen3.5 ReTurn crafter-280 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261121-233732-qwen35-return-crafter-280-b7e5a0/run.json), [summary](experiments/formal/agent-sd-method/20261121-233732-qwen35-return-crafter-280-b7e5a0/summary.json), [log](logs/eval/formal/20261121-233732-qwen35-return-crafter-280-b7e5a0.20261121-233732-10aaed.launcher.log), [status](logs/eval/formal/20261121-233732-qwen35-return-crafter-280-b7e5a0.20261121-233732-10aaed.status).

- `20261121-225928-qwen35-return-crafter-200-93b933` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-225928-qwen35-return-crafter-200-93b933/summary.json).

### formal: agent-sd-method `20261121-235930-qwen35-return-balrog-240-a6948d`

Qwen3.5 ReTurn balrog-240 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261121-235930-qwen35-return-balrog-240-a6948d/run.json), [summary](experiments/formal/agent-sd-method/20261121-235930-qwen35-return-balrog-240-a6948d/summary.json), [log](logs/eval/formal/20261121-235930-qwen35-return-balrog-240-a6948d.20261121-235930-46cfd5.launcher.log), [status](logs/eval/formal/20261121-235930-qwen35-return-balrog-240-a6948d.20261121-235930-46cfd5.status).

- `20261121-233732-qwen35-return-crafter-280-b7e5a0` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-233732-qwen35-return-crafter-280-b7e5a0/summary.json).

### formal: agent-sd-method `20261122-003341-qwen35-return-balrog-320-e3dd12`

Qwen3.5 ReTurn balrog-320 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-003341-qwen35-return-balrog-320-e3dd12/run.json), [summary](experiments/formal/agent-sd-method/20261122-003341-qwen35-return-balrog-320-e3dd12/summary.json), [log](logs/eval/formal/20261122-003341-qwen35-return-balrog-320-e3dd12.20261122-003341-c3c1a3.launcher.log), [status](logs/eval/formal/20261122-003341-qwen35-return-balrog-320-e3dd12.20261122-003341-c3c1a3.status).

- `20261121-235930-qwen35-return-balrog-240-a6948d` formal finished. [Summary](experiments/formal/agent-sd-method/20261121-235930-qwen35-return-balrog-240-a6948d/summary.json).

### formal: agent-sd-method `20261122-003644-qwen35-return-sokoban-240-18ac1b`

Qwen3.5 ReTurn sokoban-240 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-003644-qwen35-return-sokoban-240-18ac1b/run.json), [summary](experiments/formal/agent-sd-method/20261122-003644-qwen35-return-sokoban-240-18ac1b/summary.json), [log](logs/eval/formal/20261122-003644-qwen35-return-sokoban-240-18ac1b.20261122-003644-898e2a.launcher.log), [status](logs/eval/formal/20261122-003644-qwen35-return-sokoban-240-18ac1b.20261122-003644-898e2a.status).

- `20261122-003341-qwen35-return-balrog-320-e3dd12` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-003341-qwen35-return-balrog-320-e3dd12/summary.json).

### formal: agent-sd-method `20261122-010130-qwen35-return-sokoban-320-34d71e`

Qwen3.5 ReTurn sokoban-320 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-010130-qwen35-return-sokoban-320-34d71e/run.json), [summary](experiments/formal/agent-sd-method/20261122-010130-qwen35-return-sokoban-320-34d71e/summary.json), [log](logs/eval/formal/20261122-010130-qwen35-return-sokoban-320-34d71e.20261122-010130-8e5b9d.launcher.log), [status](logs/eval/formal/20261122-010130-qwen35-return-sokoban-320-34d71e.20261122-010130-8e5b9d.status).

- `20261122-003644-qwen35-return-sokoban-240-18ac1b` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-003644-qwen35-return-sokoban-240-18ac1b/summary.json).

### formal: agent-sd-method `20261122-015514-qwen35-return-balrog-280-e40f30`

Qwen3.5 ReTurn balrog-280 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-015514-qwen35-return-balrog-280-e40f30/run.json), [summary](experiments/formal/agent-sd-method/20261122-015514-qwen35-return-balrog-280-e40f30/summary.json), [log](logs/eval/formal/20261122-015514-qwen35-return-balrog-280-e40f30.20261122-015514-0e1d34.launcher.log), [status](logs/eval/formal/20261122-015514-qwen35-return-balrog-280-e40f30.20261122-015514-0e1d34.status).

- `20261122-015514-qwen35-return-balrog-280-e40f30` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-015514-qwen35-return-balrog-280-e40f30/summary.json).

### formal: agent-sd-method `20261122-023424-qwen35-return-sokoban-280-b1a961`

Qwen3.5 ReTurn sokoban-280 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-023424-qwen35-return-sokoban-280-b1a961/run.json), [summary](experiments/formal/agent-sd-method/20261122-023424-qwen35-return-sokoban-280-b1a961/summary.json), [log](logs/eval/formal/20261122-023424-qwen35-return-sokoban-280-b1a961.20261122-023424-53b4a6.launcher.log), [status](logs/eval/formal/20261122-023424-qwen35-return-sokoban-280-b1a961.20261122-023424-53b4a6.status).

- `20261122-010130-qwen35-return-sokoban-320-34d71e` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-010130-qwen35-return-sokoban-320-34d71e/summary.json).

### formal: agent-sd-method `20261122-024108-qwen35-return-balrog-360-6d1c40`

Qwen3.5 ReTurn balrog-360 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-024108-qwen35-return-balrog-360-6d1c40/run.json), [summary](experiments/formal/agent-sd-method/20261122-024108-qwen35-return-balrog-360-6d1c40/summary.json), [log](logs/eval/formal/20261122-024108-qwen35-return-balrog-360-6d1c40.20261122-024108-4809f1.launcher.log), [status](logs/eval/formal/20261122-024108-qwen35-return-balrog-360-6d1c40.20261122-024108-4809f1.status).

- `20261122-024108-qwen35-return-balrog-360-6d1c40` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-024108-qwen35-return-balrog-360-6d1c40/summary.json).

### formal: agent-sd-method `20261122-031030-qwen35-return-sokoban-360-9118e3`

Qwen3.5 ReTurn sokoban-360 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-031030-qwen35-return-sokoban-360-9118e3/run.json), [summary](experiments/formal/agent-sd-method/20261122-031030-qwen35-return-sokoban-360-9118e3/summary.json), [log](logs/eval/formal/20261122-031030-qwen35-return-sokoban-360-9118e3.20261122-031030-c382d3.launcher.log), [status](logs/eval/formal/20261122-031030-qwen35-return-sokoban-360-9118e3.20261122-031030-c382d3.status).

- `20261122-023424-qwen35-return-sokoban-280-b1a961` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-023424-qwen35-return-sokoban-280-b1a961/summary.json).

### formal: agent-sd-method `20261122-034704-qwen35-return-osworld-280-4bbbc7`

Qwen3.5 ReTurn osworld-280 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-034704-qwen35-return-osworld-280-4bbbc7/run.json), [summary](experiments/formal/agent-sd-method/20261122-034704-qwen35-return-osworld-280-4bbbc7/summary.json), [log](logs/eval/formal/20261122-034704-qwen35-return-osworld-280-4bbbc7.20261122-034704-96daf4.launcher.log), [status](logs/eval/formal/20261122-034704-qwen35-return-osworld-280-4bbbc7.20261122-034704-96daf4.status).

- `20261122-031030-qwen35-return-sokoban-360-9118e3` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-031030-qwen35-return-sokoban-360-9118e3/summary.json).

### formal: agent-sd-method `20261122-042452-qwen35-return-osworld-360-c10a18`

Qwen3.5 ReTurn osworld-360 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-042452-qwen35-return-osworld-360-c10a18/run.json), [summary](experiments/formal/agent-sd-method/20261122-042452-qwen35-return-osworld-360-c10a18/summary.json), [log](logs/eval/formal/20261122-042452-qwen35-return-osworld-360-c10a18.20261122-042452-21b109.launcher.log), [status](logs/eval/formal/20261122-042452-qwen35-return-osworld-360-c10a18.20261122-042452-21b109.status).

- `20261122-034704-qwen35-return-osworld-280-4bbbc7` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-034704-qwen35-return-osworld-280-4bbbc7/summary.json).

### formal: agent-sd-method `20261122-045032-qwen35-return-crafter-320-177831`

Qwen3.5 ReTurn crafter-320 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-045032-qwen35-return-crafter-320-177831/run.json), [summary](experiments/formal/agent-sd-method/20261122-045032-qwen35-return-crafter-320-177831/summary.json), [log](logs/eval/formal/20261122-045032-qwen35-return-crafter-320-177831.20261122-045032-0ea7c4.launcher.log), [status](logs/eval/formal/20261122-045032-qwen35-return-crafter-320-177831.20261122-045032-0ea7c4.status).

- `20261122-042452-qwen35-return-osworld-360-c10a18` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-042452-qwen35-return-osworld-360-c10a18/summary.json).

### formal: agent-sd-method `20261122-054645-qwen35-return-osworld-320-2c3e26`

Qwen3.5 ReTurn osworld-320 on reserved pair (4, 5). [run](experiments/formal/agent-sd-method/20261122-054645-qwen35-return-osworld-320-2c3e26/run.json), [summary](experiments/formal/agent-sd-method/20261122-054645-qwen35-return-osworld-320-2c3e26/summary.json), [log](logs/eval/formal/20261122-054645-qwen35-return-osworld-320-2c3e26.20261122-054645-9f301f.launcher.log), [status](logs/eval/formal/20261122-054645-qwen35-return-osworld-320-2c3e26.20261122-054645-9f301f.status).

- `20261122-045032-qwen35-return-crafter-320-177831` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-045032-qwen35-return-crafter-320-177831/summary.json).

### formal: agent-sd-method `20261122-054946-qwen35-return-crafter-360-2a514b`

Qwen3.5 ReTurn crafter-360 on reserved pair (2, 3). [run](experiments/formal/agent-sd-method/20261122-054946-qwen35-return-crafter-360-2a514b/run.json), [summary](experiments/formal/agent-sd-method/20261122-054946-qwen35-return-crafter-360-2a514b/summary.json), [log](logs/eval/formal/20261122-054946-qwen35-return-crafter-360-2a514b.20261122-054946-022da5.launcher.log), [status](logs/eval/formal/20261122-054946-qwen35-return-crafter-360-2a514b.20261122-054946-022da5.status).

- `20261122-054946-qwen35-return-crafter-360-2a514b` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-054946-qwen35-return-crafter-360-2a514b/summary.json).

- `20261122-054645-qwen35-return-osworld-320-2c3e26` formal finished. [Summary](experiments/formal/agent-sd-method/20261122-054645-qwen35-return-osworld-320-2c3e26/summary.json).

- `20261120-205942-qwen35-return-queue-4dc136` formal finished. [Summary](experiments/formal/agent-sd-method/20261120-205942-qwen35-return-queue-4dc136/summary.json).

### smoke: agent-sd-method `20261123-160544-qwen35-sokoban-ablation-fbc610`

GPU smoke check for Qwen3.5 Sokoban C1/C1+C2/C1+C2+C3 breakdown and K={4,8,16} sweep (verifying AR equality and cold-vs-shared-prefill exact equivalence). [run](experiments/smoke/agent-sd-method/20261123-160544-qwen35-sokoban-ablation-fbc610/run.json), [summary](experiments/smoke/agent-sd-method/20261123-160544-qwen35-sokoban-ablation-fbc610/summary.json), [log](logs/eval/smoke/20261123-160544-qwen35-sokoban-ablation-fbc610.20261123-160544-e753ec.launcher.log), [status](logs/eval/smoke/20261123-160544-qwen35-sokoban-ablation-fbc610.20261123-160544-e753ec.status).

### smoke: agent-sd-method `20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4`

LOBO zero-shot C3 multi-depth (1..6) training on Qwen2.5-VL + HiViS excluding balrog from both training and epoch selection. [run](experiments/smoke/agent-sd-method/20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4/run.json), [summary](experiments/smoke/agent-sd-method/20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4/summary.json), [log](logs/train/smoke/20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4.20261123-160547-851a9c.launcher.log), [status](logs/train/smoke/20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4.20261123-160547-851a9c.status).

### smoke: agent-sd-method `20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53`

Single-turn zero-hidden-history safety evaluation (smoke, 4 ScienceQA + AI2D requests): verify AR / HiViS / C1+C2 / full ReTurn token-exact equivalence and zero hidden attention. [run](experiments/smoke/agent-sd-method/20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53/run.json), [summary](experiments/smoke/agent-sd-method/20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53/summary.json), [log](logs/eval/smoke/20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53.20261123-160735-7b59fc.launcher.log), [status](logs/eval/smoke/20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53.20261123-160735-7b59fc.status).

### smoke: agent-sd-method `20261123-161051-qwen35-sokoban-ablation-0ce80b`

GPU smoke check for Qwen3.5 Sokoban C1/C1+C2/C1+C2+C3 breakdown and K={4,8,16} sweep (verifying AR equality and cold-vs-shared-prefill exact equivalence). [run](experiments/smoke/agent-sd-method/20261123-161051-qwen35-sokoban-ablation-0ce80b/run.json), [summary](experiments/smoke/agent-sd-method/20261123-161051-qwen35-sokoban-ablation-0ce80b/summary.json), [log](logs/eval/smoke/20261123-161051-qwen35-sokoban-ablation-0ce80b.20261123-161051-dd48fb.launcher.log), [status](logs/eval/smoke/20261123-161051-qwen35-sokoban-ablation-0ce80b.20261123-161051-dd48fb.status).

- `20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53`: completed; [summary](experiments/smoke/agent-sd-method/20261123-160735-single-turn-safety-sqa-ai2d-4-7d1f53/summary.json).

### smoke: agent-sd-method `20261123-161624-qwen35-sokoban-ablation-b3c6c2`

GPU smoke check for Qwen3.5 Sokoban C1/C1+C2/C1+C2+C3 breakdown and K={4,8,16} sweep (verifying AR equality and cold-vs-shared-prefill exact equivalence). [run](experiments/smoke/agent-sd-method/20261123-161624-qwen35-sokoban-ablation-b3c6c2/run.json), [summary](experiments/smoke/agent-sd-method/20261123-161624-qwen35-sokoban-ablation-b3c6c2/summary.json), [log](logs/eval/smoke/20261123-161624-qwen35-sokoban-ablation-b3c6c2.20261123-161624-fef90b.launcher.log), [status](logs/eval/smoke/20261123-161624-qwen35-sokoban-ablation-b3c6c2.20261123-161624-fef90b.status).

- `20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4`: completed; [summary](experiments/smoke/agent-sd-method/20261123-160547-visual-rectifier-qwen25-lobo-no-balrog-7948a4/summary.json).

- `20261123-161624-qwen35-sokoban-ablation-b3c6c2` smoke finished. [Summary](experiments/smoke/agent-sd-method/20261123-161624-qwen35-sokoban-ablation-b3c6c2/summary.json).

### smoke: agent-sd-method `20261123-204038-c3-closure-ablation-qwen25-675194`

C3 closure decoding evaluation (smoke, 1 tasks, 2 requests): MSE delta-fit (68f179), Depth-1 CE (415752), and 4-fold zero-shot LOBO vs C1+C2 and Multi-Depth CE (070f36). [run](experiments/smoke/agent-sd-method/20261123-204038-c3-closure-ablation-qwen25-675194/run.json), [summary](experiments/smoke/agent-sd-method/20261123-204038-c3-closure-ablation-qwen25-675194/summary.json), [log](logs/eval/smoke/20261123-204038-c3-closure-ablation-qwen25-675194.20261123-204038-b9c8ea.launcher.log), [status](logs/eval/smoke/20261123-204038-c3-closure-ablation-qwen25-675194.20261123-204038-b9c8ea.status).

- `20261123-204038-c3-closure-ablation-qwen25-675194`: completed; [summary](experiments/smoke/agent-sd-method/20261123-204038-c3-closure-ablation-qwen25-675194/summary.json).

### formal: agent-sd-method `20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a`

LOBO zero-shot C3 multi-depth (1..6) training on Qwen2.5-VL + HiViS excluding balrog from both training and epoch selection. [run](experiments/formal/agent-sd-method/20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a/run.json), [summary](experiments/formal/agent-sd-method/20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a/summary.json), [log](logs/train/formal/20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a.20261123-204927-e350cd.launcher.log), [status](logs/train/formal/20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a.20261123-204927-e350cd.status).

### formal: agent-sd-method `20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857`

LOBO zero-shot C3 multi-depth (1..6) training on Qwen2.5-VL + HiViS excluding sokoban from both training and epoch selection. [run](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857/run.json), [summary](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857/summary.json), [log](logs/train/formal/20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857.20261123-204928-019634.launcher.log), [status](logs/train/formal/20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857.20261123-204928-019634.status).

### formal: agent-sd-method `20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303`

LOBO zero-shot C3 multi-depth (1..6) training on Qwen2.5-VL + HiViS excluding crafter from both training and epoch selection. [run](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303/run.json), [summary](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303/summary.json), [log](logs/train/formal/20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303.20261123-204928-8f00dd.launcher.log), [status](logs/train/formal/20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303.20261123-204928-8f00dd.status).

### formal: agent-sd-method `20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0`

LOBO zero-shot C3 multi-depth (1..6) training on Qwen2.5-VL + HiViS excluding osworld from both training and epoch selection. [run](experiments/formal/agent-sd-method/20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0/run.json), [summary](experiments/formal/agent-sd-method/20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0/summary.json), [log](logs/train/formal/20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0.20261123-204929-81477d.launcher.log), [status](logs/train/formal/20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0.20261123-204929-81477d.status).

### formal: agent-sd-method `20261123-204943-rectifier-headroom-qwen25-3707e1`

Rectifier headroom on qwen25: drafter teacher-forced top-1 with full history, with the rectifier, and with past images replaced by gray images, under the full and the recent-2-turn drafter context. No decoding. [run](experiments/formal/agent-sd-method/20261123-204943-rectifier-headroom-qwen25-3707e1/run.json), [summary](experiments/formal/agent-sd-method/20261123-204943-rectifier-headroom-qwen25-3707e1/summary.json), [log](logs/profile/formal/20261123-204943-rectifier-headroom-qwen25-3707e1.20261123-204943-35b549.launcher.log), [status](logs/profile/formal/20261123-204943-rectifier-headroom-qwen25-3707e1.20261123-204943-35b549.status).

- `20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0`: completed; [summary](experiments/formal/agent-sd-method/20261123-204929-visual-rectifier-qwen25-lobo-no-osworld-0ebeb0/summary.json).

- `20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857`: completed; [summary](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-sokoban-e66857/summary.json).

- `20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303`: completed; [summary](experiments/formal/agent-sd-method/20261123-204928-visual-rectifier-qwen25-lobo-no-crafter-3b8303/summary.json).

- `20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a`: completed; [summary](experiments/formal/agent-sd-method/20261123-204927-visual-rectifier-qwen25-lobo-no-balrog-d60a6a/summary.json).

### formal: agent-sd-method `20261123-211011-single-turn-safety-sqa-ai2d-200-130940`

Single-turn zero-hidden-history safety evaluation (formal, 200 ScienceQA + AI2D requests): verify AR / HiViS / C1+C2 / full ReTurn token-exact equivalence and zero hidden attention. [run](experiments/formal/agent-sd-method/20261123-211011-single-turn-safety-sqa-ai2d-200-130940/run.json), [summary](experiments/formal/agent-sd-method/20261123-211011-single-turn-safety-sqa-ai2d-200-130940/summary.json), [log](logs/eval/formal/20261123-211011-single-turn-safety-sqa-ai2d-200-130940.20261123-211011-e4b018.launcher.log), [status](logs/eval/formal/20261123-211011-single-turn-safety-sqa-ai2d-200-130940.20261123-211011-e4b018.status).

- `20261123-211011-single-turn-safety-sqa-ai2d-200-130940`: completed; [summary](experiments/formal/agent-sd-method/20261123-211011-single-turn-safety-sqa-ai2d-200-130940/summary.json).

### formal: agent-sd-method `20261123-213722-c3-closure-ablation-qwen25-71c237`

C3 closure decoding evaluation (formal, 95 tasks, 760 requests): MSE delta-fit (68f179), Depth-1 CE (415752), and 4-fold zero-shot LOBO vs C1+C2 and Multi-Depth CE (070f36). [run](experiments/formal/agent-sd-method/20261123-213722-c3-closure-ablation-qwen25-71c237/run.json), [summary](experiments/formal/agent-sd-method/20261123-213722-c3-closure-ablation-qwen25-71c237/summary.json), [log](logs/eval/formal/20261123-213722-c3-closure-ablation-qwen25-71c237.20261123-213722-c531d8.launcher.log), [status](logs/eval/formal/20261123-213722-c3-closure-ablation-qwen25-71c237.20261123-213722-c531d8.status).

### formal: agent-sd-method `20261123-220904-position-compaction-qwen25-5c0f90`

Visual position compaction: HiViS drafter top-1 with its rows renumbered to close the position gaps left by pruned past images and dropped turns, against original positions, with and without the rectifier. [run](experiments/formal/agent-sd-method/20261123-220904-position-compaction-qwen25-5c0f90/run.json), [summary](experiments/formal/agent-sd-method/20261123-220904-position-compaction-qwen25-5c0f90/summary.json), [log](logs/profile/formal/20261123-220904-position-compaction-qwen25-5c0f90.20261123-220904-922c56.launcher.log), [status](logs/profile/formal/20261123-220904-position-compaction-qwen25-5c0f90.20261123-220904-922c56.status).

### formal: agent-sd-method `20261124-090735-c3-closure-ablation-qwen25-230a3f`

C3 closure decoding evaluation (formal, 95 tasks, 760 requests): MSE delta-fit (68f179), Depth-1 CE (415752), and 4-fold zero-shot LOBO vs C1+C2 and Multi-Depth CE (070f36). [run](experiments/formal/agent-sd-method/20261124-090735-c3-closure-ablation-qwen25-230a3f/run.json), [summary](experiments/formal/agent-sd-method/20261124-090735-c3-closure-ablation-qwen25-230a3f/summary.json), [log](logs/eval/formal/20261124-090735-c3-closure-ablation-qwen25-230a3f.20261124-090735-67ee2a.launcher.log), [status](logs/eval/formal/20261124-090735-c3-closure-ablation-qwen25-230a3f.20261124-090735-67ee2a.status).

### formal: agent-sd-method `20261124-144438-c3-closure-ablation-qwen25-c39e4f`

C3 closure decoding evaluation (formal, 95 tasks, 760 requests): MSE delta-fit (68f179), Depth-1 CE (415752), and 4-fold zero-shot LOBO vs C1+C2 and Multi-Depth CE (070f36). [run](experiments/formal/agent-sd-method/20261124-144438-c3-closure-ablation-qwen25-c39e4f/run.json), [summary](experiments/formal/agent-sd-method/20261124-144438-c3-closure-ablation-qwen25-c39e4f/summary.json), [log](logs/eval/formal/20261124-144438-c3-closure-ablation-qwen25-c39e4f.20261124-144438-0a67fb.launcher.log), [status](logs/eval/formal/20261124-144438-c3-closure-ablation-qwen25-c39e4f.20261124-144438-0a67fb.status).

- `20261124-144438-c3-closure-ablation-qwen25-c39e4f`: completed; [summary](experiments/formal/agent-sd-method/20261124-144438-c3-closure-ablation-qwen25-c39e4f/summary.json).

### formal: agent-sd-method `20261124-191908-qwen35-sokoban-ablation-5822fd`

Formal Qwen3.5-9B Sokoban 50-task (400-request) component breakdown (C1 / C1+C2 / C1+C2+C3 at K=2) and retention horizon sweep (K in {4, 8, 16}) across EAGLE-3, DFlash, and MMFlash. [run](experiments/formal/agent-sd-method/20261124-191908-qwen35-sokoban-ablation-5822fd/run.json), [summary](experiments/formal/agent-sd-method/20261124-191908-qwen35-sokoban-ablation-5822fd/summary.json), [log](logs/eval/formal/20261124-191908-qwen35-sokoban-ablation-5822fd.20261124-191908-c87e56.launcher.log), [status](logs/eval/formal/20261124-191908-qwen35-sokoban-ablation-5822fd.20261124-191908-c87e56.status).

### formal: agent-sd-method `20261124-191921-qwen35-sokoban-ablation-000-209669`

Qwen3.5 Sokoban ablation shard 000..033 on pair (0, 1). [run](experiments/formal/agent-sd-method/20261124-191921-qwen35-sokoban-ablation-000-209669/run.json), [summary](experiments/formal/agent-sd-method/20261124-191921-qwen35-sokoban-ablation-000-209669/summary.json), [log](logs/eval/formal/20261124-191921-qwen35-sokoban-ablation-000-209669.20261124-191921-feff22.launcher.log), [status](logs/eval/formal/20261124-191921-qwen35-sokoban-ablation-000-209669.20261124-191921-feff22.status).

### formal: agent-sd-method `20261124-191925-qwen35-sokoban-ablation-034-27a671`

Qwen3.5 Sokoban ablation shard 034..067 on pair (2, 3). [run](experiments/formal/agent-sd-method/20261124-191925-qwen35-sokoban-ablation-034-27a671/run.json), [summary](experiments/formal/agent-sd-method/20261124-191925-qwen35-sokoban-ablation-034-27a671/summary.json), [log](logs/eval/formal/20261124-191925-qwen35-sokoban-ablation-034-27a671.20261124-191925-f0d60e.launcher.log), [status](logs/eval/formal/20261124-191925-qwen35-sokoban-ablation-034-27a671.20261124-191925-f0d60e.status).

### formal: agent-sd-method `20261124-191928-qwen35-sokoban-ablation-068-b13bba`

Qwen3.5 Sokoban ablation shard 068..101 on pair (4, 5). [run](experiments/formal/agent-sd-method/20261124-191928-qwen35-sokoban-ablation-068-b13bba/run.json), [summary](experiments/formal/agent-sd-method/20261124-191928-qwen35-sokoban-ablation-068-b13bba/summary.json), [log](logs/eval/formal/20261124-191928-qwen35-sokoban-ablation-068-b13bba.20261124-191928-dc9ed7.launcher.log), [status](logs/eval/formal/20261124-191928-qwen35-sokoban-ablation-068-b13bba.20261124-191928-dc9ed7.status).

- `20261124-191928-qwen35-sokoban-ablation-068-b13bba` formal finished. [Summary](experiments/formal/agent-sd-method/20261124-191928-qwen35-sokoban-ablation-068-b13bba/summary.json).

### smoke: agent-sd-method `20261130-093622-qwen35-sokoban-ablation-d1f794`

GPU smoke check for Qwen3.5 Sokoban C1/C1+C2/C1+C2+C3 breakdown and K={4,8,16} sweep (verifying AR equality and cold-vs-shared-prefill exact equivalence). [run](experiments/smoke/agent-sd-method/20261130-093622-qwen35-sokoban-ablation-d1f794/run.json), [summary](experiments/smoke/agent-sd-method/20261130-093622-qwen35-sokoban-ablation-d1f794/summary.json), [log](logs/eval/smoke/20261130-093622-qwen35-sokoban-ablation-d1f794.20261130-093622-f97061.launcher.log), [status](logs/eval/smoke/20261130-093622-qwen35-sokoban-ablation-d1f794.20261130-093622-f97061.status).

- `20261130-093622-qwen35-sokoban-ablation-d1f794` smoke finished. [Summary](experiments/smoke/agent-sd-method/20261130-093622-qwen35-sokoban-ablation-d1f794/summary.json).

### formal: agent-sd-method `20261130-095337-qwen35-sokoban-ablation-0cc6b3`

Formal Qwen3.5-9B Sokoban 50-task (400-request) component breakdown (C1 / C1+C2 / C1+C2+C3 at K=2) and retention horizon sweep (K in {4, 8, 16}) across EAGLE-3, DFlash, and MMFlash. [run](experiments/formal/agent-sd-method/20261130-095337-qwen35-sokoban-ablation-0cc6b3/run.json), [summary](experiments/formal/agent-sd-method/20261130-095337-qwen35-sokoban-ablation-0cc6b3/summary.json), [log](logs/eval/formal/20261130-095337-qwen35-sokoban-ablation-0cc6b3.20261130-095337-b2723e.launcher.log), [status](logs/eval/formal/20261130-095337-qwen35-sokoban-ablation-0cc6b3.20261130-095337-b2723e.status).

### formal: agent-sd-method `20261130-095345-qwen35-sokoban-ablation-000-98dbcc`

Qwen3.5 Sokoban ablation shard 000..034 on pair (0, 1). [run](experiments/formal/agent-sd-method/20261130-095345-qwen35-sokoban-ablation-000-98dbcc/run.json), [summary](experiments/formal/agent-sd-method/20261130-095345-qwen35-sokoban-ablation-000-98dbcc/summary.json), [log](logs/eval/formal/20261130-095345-qwen35-sokoban-ablation-000-98dbcc.20261130-095345-72ecb2.launcher.log), [status](logs/eval/formal/20261130-095345-qwen35-sokoban-ablation-000-98dbcc.20261130-095345-72ecb2.status).

### formal: agent-sd-method `20261130-095348-qwen35-sokoban-ablation-035-41413d`

Qwen3.5 Sokoban ablation shard 035..069 on pair (2, 3). [run](experiments/formal/agent-sd-method/20261130-095348-qwen35-sokoban-ablation-035-41413d/run.json), [summary](experiments/formal/agent-sd-method/20261130-095348-qwen35-sokoban-ablation-035-41413d/summary.json), [log](logs/eval/formal/20261130-095348-qwen35-sokoban-ablation-035-41413d.20261130-095348-810fad.launcher.log), [status](logs/eval/formal/20261130-095348-qwen35-sokoban-ablation-035-41413d.20261130-095348-810fad.status).

### formal: agent-sd-method `20261130-095351-qwen35-sokoban-ablation-070-daebee`

Qwen3.5 Sokoban ablation shard 070..104 on pair (4, 5). [run](experiments/formal/agent-sd-method/20261130-095351-qwen35-sokoban-ablation-070-daebee/run.json), [summary](experiments/formal/agent-sd-method/20261130-095351-qwen35-sokoban-ablation-070-daebee/summary.json), [log](logs/eval/formal/20261130-095351-qwen35-sokoban-ablation-070-daebee.20261130-095351-1231f6.launcher.log), [status](logs/eval/formal/20261130-095351-qwen35-sokoban-ablation-070-daebee.20261130-095351-1231f6.status).

- `20261130-095345-qwen35-sokoban-ablation-000-98dbcc` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-095345-qwen35-sokoban-ablation-000-98dbcc/summary.json).

### formal: agent-sd-method `20261130-112232-qwen35-sokoban-ablation-105-bdd2f5`

Qwen3.5 Sokoban ablation shard 105..139 on pair (0, 1). [run](experiments/formal/agent-sd-method/20261130-112232-qwen35-sokoban-ablation-105-bdd2f5/run.json), [summary](experiments/formal/agent-sd-method/20261130-112232-qwen35-sokoban-ablation-105-bdd2f5/summary.json), [log](logs/eval/formal/20261130-112232-qwen35-sokoban-ablation-105-bdd2f5.20261130-112232-d891aa.launcher.log), [status](logs/eval/formal/20261130-112232-qwen35-sokoban-ablation-105-bdd2f5.20261130-112232-d891aa.status).

- `20261130-095351-qwen35-sokoban-ablation-070-daebee` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-095351-qwen35-sokoban-ablation-070-daebee/summary.json).

### formal: agent-sd-method `20261130-112734-qwen35-sokoban-ablation-140-f56b49`

Qwen3.5 Sokoban ablation shard 140..174 on pair (4, 5). [run](experiments/formal/agent-sd-method/20261130-112734-qwen35-sokoban-ablation-140-f56b49/run.json), [summary](experiments/formal/agent-sd-method/20261130-112734-qwen35-sokoban-ablation-140-f56b49/summary.json), [log](logs/eval/formal/20261130-112734-qwen35-sokoban-ablation-140-f56b49.20261130-112734-40c867.launcher.log), [status](logs/eval/formal/20261130-112734-qwen35-sokoban-ablation-140-f56b49.20261130-112734-40c867.status).

- `20261130-095348-qwen35-sokoban-ablation-035-41413d` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-095348-qwen35-sokoban-ablation-035-41413d/summary.json).

### formal: agent-sd-method `20261130-114723-qwen35-sokoban-ablation-175-56f2cb`

Qwen3.5 Sokoban ablation shard 175..209 on pair (2, 3). [run](experiments/formal/agent-sd-method/20261130-114723-qwen35-sokoban-ablation-175-56f2cb/run.json), [summary](experiments/formal/agent-sd-method/20261130-114723-qwen35-sokoban-ablation-175-56f2cb/summary.json), [log](logs/eval/formal/20261130-114723-qwen35-sokoban-ablation-175-56f2cb.20261130-114723-8ae558.launcher.log), [status](logs/eval/formal/20261130-114723-qwen35-sokoban-ablation-175-56f2cb.20261130-114723-8ae558.status).

- `20261130-112232-qwen35-sokoban-ablation-105-bdd2f5` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-112232-qwen35-sokoban-ablation-105-bdd2f5/summary.json).

### formal: agent-sd-method `20261130-123626-qwen35-sokoban-ablation-210-4dccdc`

Qwen3.5 Sokoban ablation shard 210..244 on pair (0, 1). [run](experiments/formal/agent-sd-method/20261130-123626-qwen35-sokoban-ablation-210-4dccdc/run.json), [summary](experiments/formal/agent-sd-method/20261130-123626-qwen35-sokoban-ablation-210-4dccdc/summary.json), [log](logs/eval/formal/20261130-123626-qwen35-sokoban-ablation-210-4dccdc.20261130-123626-36b8f0.launcher.log), [status](logs/eval/formal/20261130-123626-qwen35-sokoban-ablation-210-4dccdc.20261130-123626-36b8f0.status).

- `20261130-114723-qwen35-sokoban-ablation-175-56f2cb` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-114723-qwen35-sokoban-ablation-175-56f2cb/summary.json).

### formal: agent-sd-method `20261130-132448-qwen35-sokoban-ablation-245-3aa646`

Qwen3.5 Sokoban ablation shard 245..279 on pair (2, 3). [run](experiments/formal/agent-sd-method/20261130-132448-qwen35-sokoban-ablation-245-3aa646/run.json), [summary](experiments/formal/agent-sd-method/20261130-132448-qwen35-sokoban-ablation-245-3aa646/summary.json), [log](logs/eval/formal/20261130-132448-qwen35-sokoban-ablation-245-3aa646.20261130-132448-18e6f6.launcher.log), [status](logs/eval/formal/20261130-132448-qwen35-sokoban-ablation-245-3aa646.20261130-132448-18e6f6.status).

- `20261130-112734-qwen35-sokoban-ablation-140-f56b49` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-112734-qwen35-sokoban-ablation-140-f56b49/summary.json).

### formal: agent-sd-method `20261130-134016-qwen35-sokoban-ablation-280-53bcc6`

Qwen3.5 Sokoban ablation shard 280..313 on pair (4, 5). [run](experiments/formal/agent-sd-method/20261130-134016-qwen35-sokoban-ablation-280-53bcc6/run.json), [summary](experiments/formal/agent-sd-method/20261130-134016-qwen35-sokoban-ablation-280-53bcc6/summary.json), [log](logs/eval/formal/20261130-134016-qwen35-sokoban-ablation-280-53bcc6.20261130-134016-d602fd.launcher.log), [status](logs/eval/formal/20261130-134016-qwen35-sokoban-ablation-280-53bcc6.20261130-134016-d602fd.status).

- `20261130-123626-qwen35-sokoban-ablation-210-4dccdc` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-123626-qwen35-sokoban-ablation-210-4dccdc/summary.json).

- `20261130-134016-qwen35-sokoban-ablation-280-53bcc6` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-134016-qwen35-sokoban-ablation-280-53bcc6/summary.json).

- `20261130-132448-qwen35-sokoban-ablation-245-3aa646` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-132448-qwen35-sokoban-ablation-245-3aa646/summary.json).

- `20261130-095337-qwen35-sokoban-ablation-0cc6b3` formal finished. [Summary](experiments/formal/agent-sd-method/20261130-095337-qwen35-sokoban-ablation-0cc6b3/summary.json).

### debug: paper-build `20261201-180352-paper-full-manuscript-290c83`

Full ACL manuscript build (9.0p main body + back matter + Appendices A-D); no model calls. [run](experiments/debug/paper-build/20261201-180352-paper-full-manuscript-290c83/run.json), [summary](experiments/debug/paper-build/20261201-180352-paper-full-manuscript-290c83/summary.json), [PDF](experiments/debug/paper-build/20261201-180352-paper-full-manuscript-290c83/results/draft-preview.pdf), [log](logs/other/debug/20261201-180352-paper-full-manuscript-290c83.20261201-180352-820fad.launcher.log), [status](logs/other/debug/20261201-180352-paper-full-manuscript-290c83.20261201-180352-820fad.status).

### debug: paper-build `20261201-180434-paper-full-manuscript-6d33ce`

Full ACL manuscript build (9.0p main body + back matter + Appendices A-D); no model calls. [run](experiments/debug/paper-build/20261201-180434-paper-full-manuscript-6d33ce/run.json), [summary](experiments/debug/paper-build/20261201-180434-paper-full-manuscript-6d33ce/summary.json), [PDF](experiments/debug/paper-build/20261201-180434-paper-full-manuscript-6d33ce/results/draft-preview.pdf), [log](logs/other/debug/20261201-180434-paper-full-manuscript-6d33ce.20261201-180434-3bbf8f.launcher.log), [status](logs/other/debug/20261201-180434-paper-full-manuscript-6d33ce.20261201-180434-3bbf8f.status).

### debug: paper-build `20261201-180520-paper-full-manuscript-af44ea`

Full ACL manuscript build (9.0p main body + back matter + Appendices A-D); no model calls. [run](experiments/debug/paper-build/20261201-180520-paper-full-manuscript-af44ea/run.json), [summary](experiments/debug/paper-build/20261201-180520-paper-full-manuscript-af44ea/summary.json), [PDF](experiments/debug/paper-build/20261201-180520-paper-full-manuscript-af44ea/results/draft-preview.pdf), [log](logs/other/debug/20261201-180520-paper-full-manuscript-af44ea.20261201-180520-30bd3d.launcher.log), [status](logs/other/debug/20261201-180520-paper-full-manuscript-af44ea.20261201-180520-30bd3d.status).
