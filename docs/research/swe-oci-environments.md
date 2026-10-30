# 官方 SWE OCI 环境准备

该入口仅处理官方任务的环境元信息，不导入题面、gold patch、test patch 或评分代码。500 个正式任务的 tag 固定与环境可执行性是两个不同验收阶段；`pinned_not_downloaded` 不代表可运行，`unpacked_identity_pending` 仍要求独立身份和沙箱验证。

## 实现和调用

- [sdbench/swe_oci.py](../../sdbench/swe_oci.py)：HEAD pin、有限预算、项目内可信工具安装、OCI 完整性校验、skopeo 复制和 rootless umoci 解包。
- [scripts/stage1/prepare_swe_oci.py](../../scripts/stage1/prepare_swe_oci.py)：生成有唯一 RUN_TAG/LAUNCH_ID 的 smoke 记录、launcher、日志和退出状态。
- [tests/test_swe_oci.py](../../tests/test_swe_oci.py)：只使用合成输入的 CPU 检查。

```bash
/usr/bin/python3.10 -B scripts/stage1/prepare_swe_oci.py --create --action tools
/usr/bin/python3.10 -B scripts/stage1/prepare_swe_oci.py --create --action pin-formal
/usr/bin/python3.10 -B scripts/stage1/prepare_swe_oci.py --create --action prepare-dev
# 仅在对应正式实例已经 pin 后：
/usr/bin/python3.10 -B scripts/stage1/prepare_swe_oci.py --create --action prepare-instance --instance-id INSTANCE_ID
```

`--create` 仅写运行记录和文件 launcher；使用返回的 `launch_command` 启动具名 tmux。`--run <run.json>` 才执行，退出时写 summary 和独占创建 status。首次首选旧 dev 实例 `marshmallow-code__marshmallow-1359`；若官方镜像没有发布，保留失败记录，正式实例只做环境身份与导入预检，不能把测试集任务作为调参开发题。

正式任务输入固定为 `outputs/data/swe-bench-verified/78f471bf655a-test-formal-v1/tasks.jsonl`，只允许 instance_id、repo、base_commit、version、environment_setup_commit、image 六类字段。先核对任务数量为 500、输入文件 SHA256、官方镜像命名与 base commit 格式；不读取同目录的请求或评分文件。

## 固定与缓存

`Registry.pin(task)` 对 manifest 使用 HEAD，记录官方原 tag、`Docker-Content-Digest`、mediaType 和 `docker.io/...@sha256:...`。token 请求只有匿名 pull scope，token 不写入产物。HEAD 在主线程串行执行，每请求最多一次重试；每个成功 pin 即写检查点。已有 pin 复用原摘要，不追随 mutable tag；累计三个失败后停止，超时或取消立即退出而不继续下一条。全部 pin 的索引规划在 `outputs/data/swe-oci/environments-v1/pins.json`，状态明确为 pins only。

`prepare_environment(pin, cache, tools, registry, budget)` 只 GET 被选中的固定摘要。多平台 index 要求恰好一个 linux/amd64 子 manifest。`skopeo copy --src-no-creds --retry-times 1 docker://...@sha256:... oci:LAYOUT:TAG` 写入共享 OCI layout，内容按 blob 摘要去重；本地 TAG 为 `task-` 加 instance_id 的完整 SHA256，避免 skopeo 1.4.1 不接受任务名双下划线的问题，bundle/receipt/source 文件仍使用原 instance_id。重跑复用完整 blobs，未完成的单 blob 由上游重新下载，**不承诺大 blob 字节级续传**。项目内工具包支持 HTTP Range 续传和全文件 SHA256 校验。

本地 OCI manifest 摘要可能因 Docker 到 OCI mediaType 转换而改变，receipt 同时保留 source digest、选择的 amd64 manifest digest 和 OCI digest。下载层前先读取并校验小型 config 的摘要、大小及 linux/amd64 平台；解包前逐一校验本地 manifest、config 和所有 layer 的大小及 SHA256，确认 layer 的摘要、大小、顺序与固定源 manifest 一致。config 同摘要时直接比对大小；Docker→OCI 转换导致 config 摘要变化时，保存并重新验证原始 config 字节的大小与摘要，按 OCI 1.0 字段及省略空值规则比较完整配置语义（含环境变量、入口、rootfs diff_ids 与 history）。真实解包由 `umoci unpack --rootless --image LAYOUT:INSTANCE BUNDLE` 完成，不用 Python tar 提取容器层。共享 copy/unpack 有非阻塞互斥锁；现有 tag 不用于不同 task pin。复用缓存时重新核对 receipt 状态、身份、路径、本地 OCI 摘要、源 manifest 的选择链及 rootfs 必要目录；仍不替代控制器对 rootfs 文件内容与运行身份的验证。

缓存规划为 `outputs/cache/swe-oci-environments-v1/`：`oci/` 是共享 layout，`bundles/<instance>/rootfs` 是 rootfs，`sources/` 保存原 manifest 和 config 字节的十六进制编码及其摘要，`receipts/` 保存环境出处和准备状态。最多保留两个 bundle，达到容量时拒绝新增，不会自行删除在用环境。中断 bundle 和失败记录保留；无 receipt 的不完整 bundle 不复用，应先诊断再由控制器选择新缓存版本。

## 工具来源和预算

工具安装在 `outputs/cache/swe-oci-tools/`，只用 `dpkg-deb -x` 解包官方 Ubuntu 包，不使用 sudo、不改系统环境。工具包固定 SHA256：

| 包 | 来源版本 | SHA256 |
| --- | --- | --- |
| umoci | `0.4.7+ds-2ubuntu0.1_amd64` | `fbb7fd5d79c63aea0a3d9645e484da54156fb8f1ee27792b766a2c8dae0b6e4e` |
| skopeo | `1.4.1+ds1-1ubuntu0.1_amd64` | `852cbbd09a341929d3472c02ce10367bfb534009053958c24dd2bc3799325f39` |

工具来源 URL 和二进制校验和写入 tools.json。skopeo 使用项目内显式 policy 和 registries.conf，匿名读取 swebench 官方命名空间，拒绝其他命名空间；TLS 保持启用。内容摘要提供固定与传输完整性，不额外声称镜像具有发布者签名。

单次准备最长 1800 秒，metadata 上限 20 MiB、工具包 30 MiB、选中镜像压缩层总量 4 GiB、缓存与展开 20 GiB、最低磁盘余量 100 GiB、0 GPU。压缩层预算在下载前依据固定 manifest 校验；此上限不是代理实际网络总字节配额，skopeo 重试额外传输字节未测量，工具内部并发沿用上游默认，外部只启动一个 copy。主线程 SIGALRM 强制中断超时网络读取，子工具发生异常时终止整个进程组，并归档真实失败状态；运行中每约 3 秒检查磁盘。磁盘预算是轮询保护，单次检查间可能短暂超过阈值，不是硬配额。

metadata 按 HTTP API 已返回的 payload 字节逐块计数，同时估算返回头部大小；解析、摘要校验或后续流读取失败不清零。每次 `read1` 不超过剩余额度，响应声明长度超额时在读 body 前拒绝，无声明长度且额度耗尽时保守关闭连接。这不是精确 socket/TLS 线速流量统计。

## 后续身份与执行约束

返回 receipt 的 `identity_required` 记录 repo、base_commit、工作目录 `/testbed` 和 `BASH_ENV=/root/.bashrc`。控制器必须在真正隔离的 rootfs 中检查 `git rev-parse HEAD`、Python 环境、项目导入及必要原生依赖；不能仅凭宿主路径存在宣称官方依赖就绪。正式执行应禁网、只读挂载 rootfs、每条轨迹有独立可写 `/testbed`、临时 `/tmp`、独立 home/cache；不挂宿主 home、项目、评分数据或 GPU。

不要继承旧 dev venv 的 `PYTHONPATH` 或 `PYTEST_DISABLE_PLUGIN_AUTOLOAD`。官方 rootfs 内 `/opt/miniconda3` 与 `/root/.bashrc` 的激活配置应在沙箱中使用。SWE 工具执行和最后评分是后续单独的阶段，本模块不提供评分结果。

实现依据：[skopeo copy v1.4.1 文档](https://github.com/containers/skopeo/blob/v1.4.1/docs/skopeo-copy.1.md)、[umoci rootless unpack v0.4.7 文档](https://github.com/opencontainers/umoci/blob/v0.4.7/doc/man/umoci-unpack.1.md)。本说明中的准备状态以各次 run.json、summary.json 和真实 status 为准。

2026-10-22取消回归：SIGINT/TERM/HUP/ALRM在非阻塞poll的短临界区暂时屏蔽，防止CPython 3.10获取waitpid锁后被异常打断。正常等待每0.2秒检查退出、约3秒检查磁盘；清理TERM/KILL各最多3秒轮询，无无界wait，不让子进程继承信号屏蔽。33项CPU通过，含实际锁窗口信号注入。

2026-10-22格式转换回归：OCI 1.0 manifest 的 body mediaType 为可选字段，使用已校验的 descriptor 类型；Docker→OCI config 转换使用上述原始字节证明和语义比较。36项CPU检查通过，真实解包仍按对应运行状态判断。依据：[OCI v1.0.1 config结构](https://raw.githubusercontent.com/opencontainers/image-spec/v1.0.1/specs-go/v1/config.go)。

官方开发沙箱实际验收：[20261022-010439](../../outputs/experiments/smoke/swe-oci-environments/20261022-010439-swe-official-sandbox-identity/README.md)通过两次独立工作副本的身份、禁网与宿主隔离、合成补丁归档和归档后清理。官方setup删除origin并追加同tree空提交；新副本先验证clean、tree一致与base祖先关系，再detach到base。原始rootfs只读保留。该检查不执行题目解答或评分。
