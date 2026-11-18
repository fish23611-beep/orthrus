# CPU/GPU 瓶颈与等待

## 主导成本

去除每组一个开启 Kineto 的样本后，E3 V1 的 16 步耗时 25.57 秒，编码约 10.40 秒、反向 host 约 13.70 秒。V1 在每个尺度、每个历史边分别投影两个端点。逐行 Linear 和覆盖写创建许多小核与 autograd 节点。V2 保留仍参与最终节点特征的投影。E3 的同批编号 1199 核数量和累计核时明显下降。E5 第 350 步有相同机制。相反，E5 第 449/650 步的 V1 native 排序已占各步 84%/76%，投影优化后候选查询成为最明显的残余瓶颈。[分段](evidence/stage_percentiles.csv) · [设备核](evidence/cuda_kernels.csv)

去掉 Kineto 样本后 E5 V1 的 20 步总 wall 41.84 秒，候选约 16.50 秒、编码 10.68 秒、反向 14.16 秒。V2 相同 20 步总 wall 10.67 秒，候选 8.57 秒、编码 1.34 秒、反向 0.54 秒。V2 的 native 查询约 8.40 秒，占 wall 79%。两个数据集的 Tail 运算总计不足 30 ms（排除 Kineto），且包含首次张量分配。[批次明细](evidence/sampled_batches.csv)

## 历史复杂度、窗口和资源

邻居 HistoryStore 每次只读取查询节点的固定容量行。E3 16 批 V1/V2 实测 snapshot 约 17/16 ms，E5 20 批约 21/21 ms，容量约束避免全历史扫描。MappedHistory 只读取被选中的事件 ID，会按窗口查找、解包并收集列。E3 的 scan 在长历史从数 ms 涨到约 76 ms，仍显著低于 V1 逐行投影与反向。E5 候选查询遍历当步采用的同类型、同角色活动桶，按事件前缀计算精确哈希。模拟池从 512 扩到 65,536 时，128 次查询的 wall 近似线性增加。E5 的第 1600 步历史大于第 650 步两倍，查询却短逾千倍，累计历史大小只是间接变量。[历史请求与资源](evidence/sampled_batches.csv) · [定池实验](evidence/native_pool_probe.csv)

生产损失标量读取确实阻塞 CPU 等待 CUDA。分段探针显式同步结束时，V1 E3 16 步的 loss read 共约 172 ms、结束等待约 0.7 ms，E5 20 步约 196 ms 和 0.8 ms。H2D 调用在两组累计均低于 5 ms。CUDA Event 区间同时覆盖主机调度空档，设备核合计由独立 Kineto 证据给出。正式生产路径沿用原 loss 读取与提交顺序。[计时表](evidence/sampled_batches.csv) · [设备核](evidence/cuda_kernels.csv)

E5 第 201–296 批 GPU 复现记录了累计 0.113 秒 GC、0 major faults 和 69 次非自愿上下文切换。历史进程的 GC、阻塞 I/O 和 GPU 排程没有连续日志，不能估算其实际占比。复测在物理 GPU 0 串行跑，同机存在其他显存占用，附录保留 nvidia-smi 每秒序列。冷态的 Model B E5 dense history 约 18.2 GB，探针首次预处理和内存压力明显，资源比较应看冷启动与 steady 区间各自的数据。[GPU 与进程原始数据](/tmp/nta-v2-evidence-20261118) · [批次表](evidence/benchmark_cases.csv)
