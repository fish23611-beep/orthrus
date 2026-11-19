# MSTC-RCD-NTA 无自动资源门禁政策

本政策适用于 Runtime-V3.2 的 THEIA_E3、THEIA_E5 及后续 MSTC-RCD-NTA 实验，覆盖单双 GPU、单 Epoch Pilot 和六 Epoch 正式训练。

未经用户事先明确授权，任何 Agent 禁止新增、恢复或启用以下机制。

- 按 GPU 计算 PID、独占锁、空闲显存、利用率、竞争情况或其他资源指标限制启动或终止训练。
- 按主机可用内存、单进程或联合 RSS、Swap、CPU 负载、线程数、CPU 或 I/O PSI、共享 I/O 或磁盘余量限制启动或终止训练。
- 在 TRAIN、VAL、M1、M0、预检或整跑达到预估时限时强制退出、发送信号或取消同批任务。
- 以 watchdog、guard、policy、health check、admission、supervisor 或其他名称实施上述动作，或保留可由默认配置、环境变量和历史停机回执激活的入口。

资源观测只读取、记录、告警和报告。任何资源告警、采样错误、预算超时或同伴失败，都不得导致发送训练终止信号。运行中的实验只有在用户明确授权时才能停止、自动重启、恢复或替换。

如需提出新增门禁，先向用户说明触发条件、具体影响和替代方案，获得明确批准后才能实施。

GPU UUID 绑定和 CUDA 身份核验、输出隔离、数据与 checkpoint 完整性检查、算法和数值验证、人工停止命令以及操作系统固有资源限制可以正常使用。Python 异常、CUDA OOM、文件读写错误和不可恢复的数据错误应如实记录并保留其退出状态。

## Runtime-V3.2 启动入口

- 单卡使用 `evidence/production-launch.sh PHASE DATASET GPU_INDEX_OR_UUID OUTPUT [args]`。单 Epoch Pilot 在 `train` 后加 `--one-epoch-pilot`。直接使用 `scripts/launch_mstc_rcd_nta.sh` 走相同的启动和监控流程。
- 双卡使用 `evidence/launch.sh pilot OUTPUT_ROOT` 或 `evidence/launch.sh train OUTPUT_ROOT`。数据集与默认 GPU UUID 从 `evidence/plans` 读取，两个任务独立运行。
- 资源采样与验收报告写入对应的 `OUTPUT.launcher`，TRAIN 每 100 Batch 和每个窗口结束写入 `OUTPUT/progress.jsonl`。大型产物与缓存写入已挂载的 `/mnt/datadisk`。
- 冻结工作树和历史运行目录保留为审计证据。新实验使用本分支的启动入口。
