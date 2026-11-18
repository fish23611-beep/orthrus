# Runtime‑V3 优化优先级

1. **P0 完整因果 replay。** 冷链改善被 35 s / 约 110 s 的 TRAIN replay 和 E5 约 35 s 的 VAL 前缀恢复稀释。先将 TRAIN replay 的解析、候选目录观察、历史节点注册和固定容量插入分开测量，优先消除实际重复解析与复制。可研究版本化的只读静态编码和 checkpoint 之外的因果状态恢复。缓存键应绑定源、窗口范围、配置、事件顺序和完整性校验。任何恢复路径应以逐候选、逐历史、评分和 RNG 配对验证 exact equality。[冷链证据](CHECKPOINT_FREEZE_RUNTIME.md)
2. **P1 稳态 Encoder 的主机开销。** 在晚期大历史窗口核对 `MappedHistory` 跨窗 gather、D2H/CPU 列收集和小 kernel 发射，按阶段实测后再合并不必要的定向整数拷贝。保留正负图、历史读取和提交顺序。批量化涉及 FP32 运算重排时，先隔离并证明原权重下逐位等价。[事件推理诊断](E3_E5_INFERENCE_BENCHMARK.md)
3. **P1 Native 大池排序。** E3 代表批已执行千万量级精确哈希。继续测活动桶访问量、候选过滤与 BLAKE2b 组数，再评估 scratch 复用、内存布局与固定线程团队。只比较相同候选层、同一排序、同一流量的诊断和无 profiler 跑次。线程并行收益与同机争用须同时报告。[候选证据](evidence/batches.csv)
4. **P2 校准与导出。** 当前有界 workload 下，校准、Top‑5、阈值和 gzip 相对整个冷链很小。已有 raw 的 M1 冻结保持复用。等到相同正式输出规模在独立授权的测试中证明 CSV 或分组校准主导，再评估批量格式化或列访问优化。[冻结与导出](CHECKPOINT_FREEZE_RUNTIME.md)

以上是后续验证顺序。本轮新增独立测量工具，保留前两版生产运行时与数学语义。
