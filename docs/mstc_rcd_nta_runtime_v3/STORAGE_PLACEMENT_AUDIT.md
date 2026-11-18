# 存储放置验收

本轮统一使用 /mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118/run-20261118-1bYtqP，可迁移持久化产物及报告均写入数据盘。findmnt 证实设备 /dev/sda，文件系统类型 fuseblk。V2 与 V3 均写到该介质。快照、CUDA 轨迹、缓存、进度及监控分别由各 Run ID 隔离。

~~~ini
ARTIFACT_ROOT=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118
ROOT_DISK_BEFORE=145993748480
ROOT_DISK_AFTER=144274812928
ROOT_DISK_DELTA=1718935552
DATA_DISK_BEFORE=2414409392128
DATA_DISK_AFTER=2411018543104
DATA_DISK_DELTA=3390849024
OUTPUTS_ON_DATA_DISK=YES
ROOT_DISK_EXCEPTIONS=Git工作树与元数据、Native加载文件、GPU共享锁、已归档的短IPC和合成mtime用例
STORAGE_GATE=PASS
~~~

数字均为字节。BEFORE 与 AFTER 为设备可用空间，DELTA 为可用空间净下降。主机其他活动也影响设备净值。本轮可归属路径的逻辑字节使用 du -sb 单独取数。

| Run ID 下目录 | 逻辑字节 |
|---|---:|
| benchmarks | 14,299,340 |
| caches | 29,928 |
| checkpoints | 0 |
| evidence | 145,425 |
| gpu_telemetry | 922,284 |
| logs | 849,669 |
| manifests | 549,260 |
| numerical_equivalence | 289,544 |
| profiler | 119,617,192 |
| progress | 26,429 |
| replay_snapshots | 3,085,917,804 |
| reports | 2,700,411 |
| temporary | 117,635,026 |

快照为 1,082,792,818 和 2,002,966,898 字节，均在 replay_snapshots。Profiler 单跑次默认单文件上限 512 MiB，快照上限 3 GiB，所有探针有时间上限。持久化大型根盘实验文件盘点为 0。根盘保留 V3 Git 工作树、既有 Git 元数据、129,040 字节的 Native 加载文件与 0 字节共用 GPU 锁。构建工具仅在扩展目标目录短时生成待原子替换的 .so，构建回执与 Native SHA 已归档。安装的 Python 及依赖沿用既有目录。

深层 Run ID 的 AF_UNIX 路径达 120 字节后实测失败。短数据盘 IPC 路径可用。全套 182 项在 ext4 临时目录通过，数据盘复跑 181 项通过。唯一 FUSE 失败项需要任意纳秒 mtime，返回 EPERM，同单测改用 ext4 后再次通过。ext4 试验临时产物逐文件核验归档后已清理，原始 checkpoint、数据与历史工作树保持原样。持久化最终报告另行计算 SHA。

跨盘冻结实测 E3 17,676 字节、E5 67,968 字节，含复制和 SHA 核对的分数准备分别为 4.73 和 3.83 ms。两份 raw、S0/S1 校准器与阈值的 SHA 一致。原子替换发生在目标数据盘目录内，输出失败会保留对应退出码。

磁盘采样、存档校验、预检与冻结原始数据均在 manifests、evidence 和 logs。短 IPC 的独立唯一目录列在 manifests/pytest-data-ipc-path.txt。本轮结束时 GPU 自有监控和试验进程均已退出，共享 GPU 上的其他进程保持原状。[复现](REPRODUCE.md) · [退出码](EXIT_CODES.csv)

Git 工作树的本次盘点为 33276781 字节。Git 元数据与共享锁的分项大小见数据盘 manifests/ext4-usage.txt。临时 ext4 文件的归档 SHA 与占用列在 manifests/ext4-ipc-archive.json。
