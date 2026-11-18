# GPU 0 空闲根因

E5 第 449、650 批在单线程 V2 中分别把 2.319 和 2.998 秒消耗在 CPU Native 查询。第 650 批执行了 10,263,552 个四路哈希组。Kineto 在该批 Forward 主机边界中记录到约 7.15 毫秒 GPU 核占用，Backward 为 8.74 毫秒。V3 在候选层中缩短 CPU 等待。

E3 第 3100 批只有 1,346 个四路组。V2 Forward 和 Backward 主机区间分别为 109.06 和 52.45 毫秒，Kineto 内核对齐占比分别约 4.0% 和 11.8%。Forward 的主要开销在 CPU 历史读取、图构造和调用。V3 同一批约为 3.9% 和 11.7%。事件重叠时间反映 GPU 内核的时间覆盖率。有效区间超过 50% SM 活动的证据不足。

完整 TRAIN 和无评分 VAL 恢复均在 CPU。GPU 0 的设备级 1 Hz 采样包含重放、I/O 和同卡 PID 2687698 的间歇活动。pmon 缺测值保留原状，无法归属的 GPU 利用率未计入 V3 自身 SM 活动。[GPU 时间序列](GPU_UTILIZATION_TIMESERIES.csv) · [CUDA 阶段](CUDA_PHASES.json)
