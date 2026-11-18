# 专项代码改动

本分支新增专项探针和报告。冻结 V1/V2 的生产运行时、模型、优化器、数据划分、checkpoint 和评估规则均保持原样。探针通过 CPU 上的实际调用确认 NTA VAL/事件推理复用 V2 的历史投影与 Native AVX2。CPU 上的共享评分机制已通过等价核验。正式训练占用 GPU 0 时先运行 CPU 审计，确认旧进程退出后，再在原卡完成有界全前缀配对。[探针](../../scripts/benchmark_nta_val_inference.py) · [资源约束](FINAL_VERDICT_ZH.md)

目前优先解释的成本是 Native 候选筛选/哈希和 Encoder 历史行 gather，其次是冷调用中恢复前缀。M1 的 raw mmap 复用在 V1 已实现，两版本都无需为冻结 M1 重复评分 VAL。正常样本的列式校准和 Top‑5 仍共用原精确算法。普通 CPU 跑次不启用 Python call profiler 或 Kineto，细分计数和 CSV 格式化单独做诊断。本轮的最大残余开销位于冷态 replay。优化优先级另列，GPU 对照仅使用冻结代码。[调用链](VAL_INFERENCE_RUNTIME_AUDIT.md) · [节点后处理](CHECKPOINT_FREEZE_RUNTIME.md)
