# Checkpoint 冻结与冷模型端到端

正式生产把 checkpoint 选择与正常冻结分开。每轮常规 VAL 产生联合目标和 raw mmap。选中 epoch 的 `best_val.npy` 已在训练时生成。M1 最终冻结校验 checkpoint SHA 后直接复用该文件，在同设备使用硬链接。两版本均如此。M0 S1 或缺少匹配选中 raw 的 M1 走另一个分支，加载 checkpoint、reset、replay TRAIN 并重新计算正常 VAL。正式 TEST 同样单独加载 checkpoint，并回放 TRAIN+VAL 来恢复动态历史，VAL replay 只更新真实历史。[调用链](VAL_INFERENCE_RUNTIME_AUDIT.md)

## CPU 实测分解

同一 checkpoint、同一正常输入与 replay，各两次无 profiler 中位。冷模型表示每次新进程重新构造模型和正常历史。未清除系统页缓存。GPU 分段冷链包括实际模型对象构造和 checkpoint 载入。CUDA context 初始化与额外核验保留于探针整体 `probe_elapsed`，不加入分段合计。冻入样本均为正常 VAL，整个 replay 为有界链。表中的冷模型时间相加各阶段实际墙钟，索引、评分、导出等子项遵循各自计时边界。[原始分段](BENCHMARK_RESULTS.csv)

| 阶段 | E3 V1 → V2 s | E5 V1 → V2 s |
|---|---:|---:|
| checkpoint load 与模型构造 | .347 → .346 | .563 → .569 |
| history reset（含在 TRAIN replay） | .040 → .040 | .082 → .083 |
| TRAIN replay，最后四窗 | .860 → 1.084 | 1.928 → 1.966 |
| 未评分 VAL 的输入与 history replay | 2.307 → 2.298 | 33.612 → 33.959 |
| 选中 VAL 评分、目标与 raw mmap | 2.657 → 1.789 | 4.231 → 2.659 |
| 已有 raw 的实际生产冻结 | .0202 → .0204 | .0223 → .0226 |
| 冷前缀从头到正常冻结 | 7.941 → 7.182 | 42.083 → 40.927 |
| 冷前缀到生成代理事件和节点输出 | 7.978 → 7.215 | 42.038 → 40.880 |

E3 冷冻结为 1.11×，E5 为 1.03×。吞吐的分母为实际评分的 4,353/5,120 条正常事件，包含前缀时间的指标不表示全部回放事件的评分速度。仅复用 raw 的生产冻结为 `NO_CONCLUSIVE_SPEEDUP`，没有新的模型评分工作，因此该阶段的 events/s 记 N/A。该阶段 V2 的墙钟略高约 1%–2%，不作退化结论。[重复与波动](evidence/summary.csv)

CPU V2 下，TRAIN 和未评分 VAL 回放计入冷冻结约占 E3 47% 和 E5 88%。E3 的 S0/S1 合计 fit 约 1.4 ms、LOO 约 4.2 ms、Top‑5 与计数约 5.4 ms、阈值约 0.3 ms。E5 约 1.7、5.2、5.9 和 0.2 ms。以复用 raw 的冻结为分母，两臂 fit+LOO 约占 27% / 30%，节点聚合与计数约占 26% / 26%。其余时间包括校准器与 JSON 写入、分布审计和哈希核对。表中取生产返回的分段，子项舍入可能有差异。[冻结逐臂细分](evidence/freeze_stages.csv)

生产正常冻结只写 mmap、校准器和 JSON。事件 CSV 和节点 CSV 属于单独的评估导出。V2 代理诊断中，E3 / E5 的 event CSV 行生成约占完整诊断 exporter 的 43% / 48% 左右，按已评分输出范围计，约 44 / 60 ms。Top‑5 约 6.5 / 7.5 ms，关系组校准约 19 / 23 ms。无 profiler 的实际 exporter 约 76 / 97 ms，包括 gzip close、元数据和校准器加载。前一组细分采集有额外每行计时开销。[事件导出](E3_E5_INFERENCE_BENCHMARK.md)

正式 checkpoint 可在原 V2 启动合同下冻结和评价。应确认正式 epoch、选中 checkpoint SHA、选中 raw、冻结 manifest、正常源标识和二进制一致。当前正式进程从本轮前已开始，其训练合同绑定了冻结源码和二进制。专项工作树仅用于探针。生产 M0 S1、完整 TEST 的 I/O 与 GPU 耗时仍待验证。[冻结组入口](VAL_INFERENCE_RUNTIME_AUDIT.md) · [最终结论](FINAL_VERDICT_ZH.md)

## GPU 0 完整前缀冻结验收

以下表为无 profiler GPU 运行的正常数据冷链及复用分支。冷链为每次新进程加载模型、完整 TRAIN replay、按原序恢复全部已到达 VAL、对固定 9/10 批评分、正常冻结。选中 raw 复用分支直接以实际已有的 raw mmap 冻结。冷链的 events/s 仅在分母采用已评分正常样本时有意义。复用分支没有新的事件评分，因此用 N/A。[运行分段](BENCHMARK_RESULTS.csv)

| 数据集 | 阶段 | V1 → V2 wall s | V1 → V2 events/s | 加速 | 判定 |
|---|---|---:|---:|---:|---|
| E3 | 含模型与完整 TRAIN 的冷链 | 51.4101 → 45.6108 | 84.7 → 95.4 | 1.13× | BOUNDED_SPEEDUP |
| E3 | 已有 raw 的 M1 实际冻结 | 0.0203 → 0.0204 | N/A | 0.99× | NO_CONCLUSIVE_SPEEDUP |
| E5 | 含模型与完整 TRAIN 的冷链 | 157.6505 → 151.1125 | 32.5 → 33.9 | 1.04× | BOUNDED_SPEEDUP |
| E5 | 已有 raw 的 M1 实际冻结 | 0.0223 → 0.0222 | N/A | 1.00× | NO_CONCLUSIVE_SPEEDUP |

| GPU 对照分段 | E3 V1 → V2 s | E5 V1 → V2 s |
|---|---:|---:|
| 正常输入预检 | 1.5219 → 1.5363 | 1.5500 → 1.6651 |
| checkpoint load 和模型构造 | 0.4489 → 0.4499 | 0.6851 → 0.6899 |
| history reset（包含在 TRAIN replay） | 0.0411 → 0.0421 | 0.0823 → 0.0889 |
| 完整 TRAIN replay | 35.2559 → 35.3958 | 107.7098 → 110.5097 |
| 未评分 VAL 的图与目录更新 | 2.1862 → 2.1885 | 28.4767 → 28.4118 |
| 未评分 VAL 输入 | 0.5137 → 0.4962 | 6.1934 → 6.1146 |
| 受测 VAL 评分及 raw 输出 | 11.4633 → 5.5237 | 13.0133 → 3.6992 |
| 阈值百分位求值 | 0.0003 → 0.0003 | 0.0002 → 0.0002 |
| 代理评分后的独立 exporter | 0.0776 → 0.0770 | 0.0978 → 0.0973 |

E3 V2 冷链中完整 TRAIN 与已到达 VAL replay 合计约 83.5%。复用 raw 的 20.44 ms 中，fit+LOO 约 5.75 ms（28.1%），Top‑5、计数与节点分数归约约 5.31 ms（26.0%），阈值百分位约 0.26 ms。

E5 V2 冷链中完整 TRAIN 与已到达 VAL replay 合计约 96.0%。复用 raw 的 22.15 ms 中，fit+LOO 约 6.60 ms（29.8%），Top‑5、计数与节点分数归约约 5.85 ms（26.4%），阈值百分位约 0.22 ms。

两版的正常校准、Top‑5、阈值与 gzip 代码一致。复用 M1 raw 的冻结耗时未得到可辨识的加速。正式评估的完整 VAL、原 TEST 文件 Hash、读取及结果复核不在此边界内。
