# MSTC-RCD-NTA Runtime-V3 验收

Runtime-V3 已实现精确 Native 排名优化、CPU 图历史归并、只读源缓存与跨盘冻结校验。固定正常数据中，E3/E5 完整 TRAIN Replay 分别为 35.948 → 22.383 s（1.61×） 和 112.930 → 65.351 s（1.73×），正常输入冷冻结分别为 46.775 → 36.816 s（1.27×） 和 156.258 → 84.954 s（1.84×）。Replay 独立对照在 CPU 测量。

选中训练批、完整 Replay、固定 checkpoint 正常 VAL 和代理推理通过逐位检查。**RUNTIME_V3_READY=NO**。E3 单线程纯 VAL 与稳态推理仍有显著墙钟波动，GPU 有效计算阶段的 50% 目标未证实。完整 Epoch、六轮正式训练和完整 TEST 均为 **NOT_MEASURED**。[等价回执](NUMERICAL_RECEIPTS.json) · [重启判定](FORMAL_RESTART_READINESS.md)

## V2/V3 对照

主表固定一线程，均为墙钟秒。加速比使用各自有效独立跑次的中位数。只有全部跑次区间分离超过 2% 才记可辨识加速或退化。GPU 列取各有效跑次设备级 1 Hz 利用率均值的中位数。该设备量包含前缀恢复及其他用户活动。分段 Kineto 单列。

| 数据集 | 阶段 | V2 秒 | V3 秒 | V2/V3 | V3 GPU 0 均值 | 数值 | 判定 |
|---|---|---:|---:|---:|---:|---|---|
| THEIA_E3 | TRAIN 短历史 | 0.530 | 0.545 | 0.97× | 2.2% | 逐位通过 | NO_CONCLUSIVE_SPEEDUP |
| THEIA_E3 | TRAIN 中历史 | 1.176 | 0.960 | 1.23× | 2.2% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | TRAIN 长历史 | 0.930 | 0.864 | 1.08× | 2.2% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | TRAIN 大候选池 | 1.176 | 0.960 | 1.23× | 2.2% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | Native 大池查询，诊断批 | 0.302 | 0.217 | 1.39× | — | 逐位通过 | 独立剖析 |
| THEIA_E3 | TRAIN 选中批合计 | 2.637 | 2.369 | 1.11× | 2.2% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | TRAIN 含历史前缀 | 19.591 | 13.274 | 1.48× | 2.2% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | 完整 TRAIN Replay | 35.948 | 22.383 | 1.61× | — | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | 正常 VAL 纯评分 | 5.544 | 11.178 | 0.50× | 0.3% | 逐位通过 | NO_CONCLUSIVE_SPEEDUP |
| THEIA_E3 | 代理推理纯评分 | 5.439 | 11.012 | 0.49× | 0.3% | 逐位通过 | NO_CONCLUSIVE_SPEEDUP |
| THEIA_E3 | 稳态推理及导出 | 5.531 | 11.118 | 0.50× | 0.3% | 逐位通过 | NO_CONCLUSIVE_SPEEDUP |
| THEIA_E3 | 冷态代理推理 | 46.834 | 36.873 | 1.27× | 0.3% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | Checkpoint 冷冻结 | 46.775 | 36.816 | 1.27× | 0.3% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E3 | 复用 raw 冻结 | 0.032 | 0.050 | 0.65× | 0.3% | 逐位通过 | REGRESSION |
| THEIA_E5 | TRAIN 短历史 | 0.647 | 0.608 | 1.06× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | TRAIN 中历史 | 0.423 | 0.400 | 1.06× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | TRAIN 长历史 | 0.175 | 0.154 | 1.13× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | TRAIN 大候选池 | 10.715 | 7.880 | 1.36× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | Native 大池查询，诊断批 | 5.318 | 3.861 | 1.38× | — | 逐位通过 | 独立剖析 |
| THEIA_E5 | TRAIN 选中批合计 | 11.960 | 9.043 | 1.32× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | TRAIN 含历史前缀 | 18.955 | 13.571 | 1.40× | 1.5% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 完整 TRAIN Replay | 112.930 | 65.351 | 1.73× | — | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 正常 VAL 纯评分 | 3.787 | 3.519 | 1.08× | 0.1% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 代理推理纯评分 | 3.558 | 3.311 | 1.07× | 0.1% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 稳态推理及导出 | 3.670 | 3.421 | 1.07× | 0.1% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 冷态代理推理 | 156.335 | 85.030 | 1.84× | 0.1% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | Checkpoint 冷冻结 | 156.258 | 84.954 | 1.84× | 0.1% | 逐位通过 | BOUNDED_SPEEDUP |
| THEIA_E5 | 复用 raw 冻结 | 0.034 | 0.035 | 1.00× | 0.1% | 逐位通过 | NO_CONCLUSIVE_SPEEDUP |

TRAIN 的纯区间为目标微批之和，含前缀一行另计每个到达窗口的原始回放。完整 Replay 不含源预检和模型建立。VAL 纯评分含输入准备，代理纯评分只计模型评分。冷链包含恢复、评分与导出或冻结。初次 E3 VAL 配对和复验均完整保留。主表采用 CPU 密集变体已结束后的独立 E3 串行复验，仍出现一个高墙钟样本。[跑次与范围](STAGE_SUMMARY.csv) · [逐批阶段](BATCHES.csv) · [CUDA 阶段](CUDA_PHASES.json)

## 十二项结论

1. **E3 正式训练变慢。** 第 1199 批同时遇到大活动层和跨窗图特征读取。第 3500 批的历史特征收集约 112.8 ms，其中反序列化约 78.9 ms。历史正式日志只提供百批聚合，窗口与候选分布能解释已复现慢点。
2. **E5 慢批。** CPU Native 活动层扫描主导第 449、650 批。第 350 批主要开销在编码，且负样本数同在约 2,000。第 1600 批的较长历史对应较小候选扫描。候选层和图历史分别驱动慢路径。
3. **GPU 0% 来源。** 完整前缀只在 CPU 执行。活跃 TRAIN 中，Native 排名、目录事务和历史特征准备间隔着很短的 CUDA 内核。E3 第 3100 批约 10.7 ms 内核覆盖约 161.5 ms 的 Forward/Backward 主机区间。GPU 开头利用率不足以归属模型。
4. **Native 比 V2 快多少。** 固定单线程时，E3 第 1199 批 0.302→0.217 秒，E5 第 449 批 2.319→1.669 秒，第 650 批 2.998→2.192 秒。
5. **多线程。** E5 V3 一线程选中批 8.89/9.16 秒，四线程 3.48/3.56 秒。E3 对应 7.27/2.82 秒与 2.18/2.46 秒，主机等待影响首个串行样本。独立比较候选顺序、随机状态和优化步均逐位相同。四线程为显式可选配置。
6. **Forward、Backward 和 Adam。** E5 第 650 批单线程 Forward 主机耗时从 3.088→2.282 秒，主要节省候选查询。相同诊断的 Backward 为 26.0→26.4 ms，Adam 约 1.2→1.3 ms。E3 第 3100 批的 Forward/Backward 暂无可辨识加速。
7. **长历史 TRAIN。** E3 0.930 → 0.864 s（1.08×），E5 0.175 → 0.154 s（1.13×）。E3/E5 含前缀分别为 19.591 → 13.274 s（1.48×） 和 18.955 → 13.571 s（1.40×）。均为有界矩阵。
8. **完整 TRAIN Replay。** E3 和 E5 的中位数分别降至 22.38 和 65.35 秒。E5 HistoryStore 诊断约 34.18→1.11 秒，剩余主要开销在目录与源解析。
9. **因果快照。** 完整回放加首建 E3/E5 为 33.02/78.87 秒，其中快照创建 10.10/19.70 秒。新进程核验并恢复为 11.43/26.00 秒，同进程再恢复为 11.21/20.41 秒。付出生成成本后，复用才贡献净收益。两种恢复都校验状态与后续分数。页缓存由系统管理。
10. **VAL、推理和冻结。** E5 VAL 纯评分 3.787 → 3.519 s（1.08×），稳态推理及导出 3.670 → 3.421 s（1.07×），冷态代理 156.335 → 85.030 s（1.84×）。E3 稳态区间结论为 NO_CONCLUSIVE_SPEEDUP，冷态代理 46.834 → 36.873 s（1.27×）。实际四线程纯评分为 4.640, 4.503 秒。 两者的冷冻结见主表。
11. **50% 计算目标。** Kineto 表明 E3 第 3100 批同一 Forward/Backward 主机窗口的内核覆盖率仍约 4%/12%。E5 的 Native 等待显著缩短，现有数据无法确认实际 SM 利用率达到 50%。小投影、图构造、主机调度仍有可观察的空隙。
12. **正式重启。** 有界数值门槛通过。E3 单线程评分稳定性与 GPU 利用率证据仍不足以签发正式六轮重启。V3 独立分支和受控启动器已交付，六轮状态保持未启动。

## 可复现身份

- 工作树 /tmp/orthrus-nta-perf-v3-20261118，分支 perf/mstc-rcd-nta-runtime-v3，运行时测量提交 e2fabc969e337ff34c4273f4806ea20f71c02eb0。
- V2 冻结提交 3eee149c64c5c08b1732d8d9e2a10f91dcac94bd，Native SHA-256 95a1826d3b67d0035ed4f480aefb163f2b6a4340f6ab462d1c33f767c68eae83。V3 Native SHA-256 7a667a1b7cef5083fe72a593a270636c3f2db481cad7090c062a5a4f885d4f45。
- Python 3.10.19、Torch 2.4.1+cu124、CUDA 12.4、PyG 2.8.0.post1、物理 GPU 0 RTX 4090、Seed0、FP32、训练批容量 512。V1/V2 和专项工作树退出前复核内容未变。
- 日志、快照、Profiler、CSV、数值回执和临时缓存保存在 /mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_20261118/run-20261118-1bYtqP。工作树的报告同样逐文件归档到数据盘。[存储审计](STORAGE_PLACEMENT_AUDIT.md) · [复现](REPRODUCE.md) · [退出码](EXIT_CODES.csv)

提交前核验通过 git diff --check、Shell 语法、已指定 Python 版本解析与两数据集的 CPU 生产预检。最终提交、Native 哈希及工作树状态见数据盘 manifests/final-commit.txt。
