# TRAIN 窗口和微批剖析

同一物理 RTX 4090 GPU 0，Seed0、FP32、batch 512、原邻居预算。在 E3 的原批 1–2、18–20、300–301、699–700、800–801、1199–1200、1600–1601、2000–2001 上训练 17 步、8,539 个事件，前缀其余步骤回放真实历史。E5 选 1–2、63–65、198–199、247–248、319–320、350–351、449–450、549–550、649–650、1600–1601，训练 21 步、10,232 个事件。重叠点去重。完整前缀保留原始全局 ID 和窗口边界，跳过的步只更新历史，未经历连续优化。样本覆盖早期、稳定期、真实慢段、切窗和增长后约 1,018,778 / 817,418 个已到达事件。退出码和所有批次列表见表。[运行清单](evidence/benchmark_cases.csv)

## 分析数据

- 每阶段输出样本数、P50/P90/P95/P99、最大值、累计秒数和相对墙钟比。嵌套计时互相包含，比如历史行解析可同时进入 scan 和特征读取。Kineto 样本供 kernel 分析，主吞吐来自关闭 profiler 的单独跑次。[分段统计](evidence/stage_percentiles.csv) · [吞吐验收](BEFORE_AFTER_BENCHMARK.md)
- 同一逐批表提供历史规模对 query、候选数对采样、事件数对输入准备、历史规模对 RSS/显存、CPU wall 对 CUDA stream。AVX2 组数乘 4 是实际哈希量下界，标量计数列不能按零哈希解读。CUDA stream 间隔包含两个 event 间的主机调度和空闲时间。[批次数据](evidence/sampled_batches.csv)
- 窗口表含窗口索引、训练/回放总墙钟和该窗实际训练步数。样本窗混合训练和轻量因果回放，单独的完整窗口 0 数据给出窗口每秒。生产 opt-in 写完整已结束窗口 JSONL，含 load、输入、前后向、Adam、累计事件和实际窗口 wall。[逐窗表](evidence/window_replay.csv) · [运行清单](evidence/benchmark_cases.csv)
- CPU wall、CUDA Event 和 kernel 计时分列。Kineto trace 按 `cat=kernel` 累加设备核持续时间。E3 为原批 1199，E5 为原批 649。多 stream 活动求和可以重叠。[kernel 数据](evidence/cuda_kernels.csv)

| 数据集 | 原批 | 历史事件数 | 负样本 | V1→V2 native 查询 s | V1→V2 编码 host s | V1→V2 反向 host s |
|---|---:|---:|---:|---:|---:|---:|
| E3 | 300 | 152,316 | 1,930 | .0150 → .0079 | .681 → .101 | .898 → .053 |
| E3 | 1600 | 814,860 | 1,951 | .0287 → .0151 | .850 → .140 | 1.220 → .062 |
| E3 | 2000 | 1,018,266 | 1,974 | .0341 → .0178 | .802 → .162 | 1.110 → .087 |
| E5 | 247 | 125,481 | 0 | 0 → 0 | .0125 → .0112 | .0087 → .0073 |
| E5 | 350 | 178,168 | 1,996 | .0429 → .0215 | 1.778 → .132 | 2.443 → .058 |
| E5 | 449 | 228,856 | 2,048 | 4.432 → 2.293 | .348 → .050 | .462 → .018 |
| E5 | 650 | 331,384 | 2,048 | 5.736 → 2.960 | .719 → .065 | 1.016 → .019 |
| E5 | 1600 | 816,394 | 1,840 | .0008 → .0005 | .046 → .027 | .065 → .023 |

## 生产入口

`--profile-train-every N` 记录 TRAIN 的 batch、epoch、窗口、事件数、历史规模、native/回退调用、历史扫描、邻采样、特征收集、H2D、Type、RCD、Tail、反向、Adam、进度写入和 RSS/GPU 容量。此配方关闭 TimeGap 训练头，没有时间目标构造阶段。`--profile-kernel-batches 1` 可同时收集初始批 kernel；高级采样探针用 `--kernel-point` 选择真实慢批。普通训练不创建 CUDA profiler events。生产的 CUDA Event 只在 opt-in 下创建。生产 batch profile 路径为 `train_profile/profiling/perf_profile.json`，按窗口增量文件为 `M1/train_windows_profile.jsonl`。[生产入口](../../scripts/run_mstc_rcd_nta.py) · [有界复现](BEFORE_AFTER_BENCHMARK.md)
