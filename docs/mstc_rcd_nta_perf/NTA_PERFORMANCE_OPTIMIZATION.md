# 实施的性能优化

- 移植 E5 V2 catalogue 事务、AVX2 Blake2b、精确 comparator 和批量候选装配。活动桶保持增量更新，按微批提交节点写集。CPU 采样使用原 CPU 微批，GPU 接收前向需要的字段。原始候选集合、顺序和冷启动资格保持一致。[采样器](../../src/mstc/rcd_sampler.py) · [native](../../src/mstc/native)
- 批量提取 VAL/TEST 的标量字段，评分路径省去重复 Type logits 计算。合并训练的尾项和总损失读回。最终 Tail 算子继续使用冻结实现，因为输出尺寸微调在有界测量中的收益低于波动。[批处理](../../src/mstc/paired_experiment.py)
- 节点全集按 split 缓存，TEST 仅追加本 split。沿用 4 个 mmap 窗口与 32 MiB 历史行缓存。每 epoch 保存逐窗口 host 计时，单批 CUDA kernel 数据来自有界 profiler。[数据源](../../src/mstc/paired_data.py)
- 正常评分只从选中 epoch 复用完整 raw 数据。列式参考和批量二分保留 p、LOO、tie、Top‑5 和阈值。输出用位置式 CSV、gzip level 3，正式评价逐行审计。V2 fixed-team、跨 epoch 负采样缓存和自定义 CUDA 行累加保留在原分支。[校准](../../src/mstc/nta_calibration.py) · [运行流程](../../src/mstc/nta_experiment.py)
