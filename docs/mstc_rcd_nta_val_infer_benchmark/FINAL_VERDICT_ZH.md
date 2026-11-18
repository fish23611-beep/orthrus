# MSTC-RCD-NTA Runtime‑V2 VAL、推理与冻结验收

在 u4090 同一张 RTX 4090 上，V2 在严格匹配的正常 VAL 样本上加速 **2.08×（E3）和 3.52×（E5）**，正常输入的稳态事件推理加速 **2.08× 和 3.61×**。两数据集各有两次独立无 profiler 跑次。GPU 各版完整回放 TRAIN 和每个受测点之前的 VAL，分别只评分原始 9/10 批、4,353/5,120 条正常事件。校准、聚合、导出与选模遵循原代码。[运行范围](E3_E5_VALIDATION_BENCHMARK.md) · [原始结果](BENCHMARK_RESULTS.csv)

| 数据集 | 阶段 | V1 events/s | V2 events/s | 加速 | 数值核验 | 结论 |
|---|---|---:|---:|---:|---|---|
| E3 | 正常 VAL，选中批 | 379.7 | 788.1 | 2.08× | 逐位相等 | 样本已实测加速 |
| E3 | 稳态事件推理，正常 VAL 输入 | 381.6 | 793.9 | 2.08× | 逐位相等 | 样本已实测加速 |
| E3 | Freeze 冷链，完整 TRAIN replay + 有界 VAL | 84.7 | 95.4 | 1.13× | 逐位相等 | 51.41 → 45.61 s |
| E5 | 正常 VAL，选中批 | 393.4 | 1,384.1 | 3.52× | 逐位相等 | 样本已实测加速 |
| E5 | 稳态事件推理，正常 VAL 输入 | 398.3 | 1,438.2 | 3.61× | 逐位相等 | 样本已实测加速 |
| E5 | Freeze 冷链，完整 TRAIN replay + 有界 VAL | 32.5 | 33.9 | 1.04× | 逐位相等 | 157.65 → 151.11 s |

Freeze 冷链 rates 的分母为实测评分的正常事件，墙钟含所有历史恢复和实际冻结。已有选中 raw 时，正式 M1 直接冻结无需重新评分。E3 为 20.28 → 20.44 ms，E5 为 22.25 → 22.15 ms，两数据集均为 `NO_CONCLUSIVE_SPEEDUP`，events/s 为 N/A。已准备模型的评分和导出一起计时，E3 为 11.49 → 5.56 s，E5 为 12.95 → 3.66 s。[冻结分段](CHECKPOINT_FREEZE_RUNTIME.md) · [事件推理](E3_E5_INFERENCE_BENCHMARK.md)

## 调用链、性能和等价性

- **Q3 历史投影。** VAL 的 `capture_normal_scores` 和正式推理的 `stream_events` 都调用 `score_batches → score_nta_records → MSTCRCDOrthrus.forward(inference=True)`。V2 的 `MappedHistory` 为 NTA 开启裁剪，三个尺度的正负图都复用。实测同时减少 host 编码和所选批的 CUDA kernel。[调用链](VAL_INFERENCE_RUNTIME_AUDIT.md)
- **Q4 Native。** 通过实际 `catalogue_select` 调用及四路哈希计数核验 V2 AVX2。V1 为 scalar，两版都加载冻结 Native、单 worker，受测 GPU 批观测到的 Python rank 回退为 0。[逐位和后端回执](VAL_INFERENCE_NUMERICAL_EQUIVALENCE.md)
- **Q5 Replay 与后处理。** E3 完整 TRAIN replay 中位 35.26 → 35.40 s，E5 107.71 → 110.51 s，均无可辨识提速。各轮仍须根据已到达的事件恢复候选目录和图历史。校准、Top‑5、阈值和 CSV 的细分墙钟及占比列在阶段报告。[冻结分段](CHECKPOINT_FREEZE_RUNTIME.md)
- **Q6 剩余瓶颈。** 冷链主要耗在 CPU replay。稳态 E3 大候选池依然需要逐事件哈希，E5 样本则以 Encoder 的图历史与主机端准备为主要成本。细分 GPU kernel 与 1 Hz 利用率的时间边界各自记录，1 Hz 采样对短突发的分辨率有限。下一轮优先级单列。[阶段证据](evidence/batches.csv) · [Runtime‑V3 优先级](RUNTIME_V3_PRIORITIES.md)
- **Q7 数值。** 同设备配对的事件 ID/顺序、历史查询、候选 ID/顺序、S0、S1、关系证据、校准参考与 LOO、Top‑5 支持、正常阈值、导出 schema 和顺序逐项相等，检查字段最大绝对和相对误差均为 0。[严格对照](VAL_INFERENCE_NUMERICAL_EQUIVALENCE.md)
- **Q8 实际 GPU 验收。** 初查 PID `1483205` 为用户 yby 的 E3 正式训练，准入拒绝状态为 `BLOCKED_BY_FORMAL_TRAIN`。复核时查明它于北京时间 14:51:20 退出，启动器记录 143，最后到 epoch 1 第 3,500 批。本轮未对其发送信号。随后同卡串行完成 8 个无 profiler 跑次和 4 个独立诊断。另一个计算进程 PID 2687698 保持约 5,048 MiB，pmon 对其 SM 指标持续输出缺测标记。各跑次的实际 GPU 利用率、显存、温度、频率和计算进程时间序列可查。[正式退出](evidence/formal_e3_exit.json) · [GPU 逐秒遥测](evidence/gpu_timeseries.csv) · [进程采样](evidence/gpu_process_samples.csv)
- **Q9 正式冻结。** 未来完整 checkpoint 可使用原冻结 Runtime‑V2 的正常冻结与评估入口。需核对选中 epoch、checkpoint SHA、匹配的选中 raw、正常冻结 manifest、源身份和 Native SHA。中止的本轮 E3 正式任务未产出完成 epoch 的 checkpoint。专项探针的有界阈值和校准仅对应本次样本。[生产入口](VAL_INFERENCE_RUNTIME_AUDIT.md) · [正式冻结边界](CHECKPOINT_FREEZE_RUNTIME.md)

TRAIN 引用既有有界验收，E3 317 → 1,903 events/s（6.00×），E5 213 → 760 events/s（3.56×）。本轮 VAL 和推理比例来自独立测量。当前没有全 VAL、全 TEST 或完整六轮时长外推，真实 TEST 特征与标签均未读取。[既有 TRAIN 基准](../mstc_rcd_nta_perf_v2/BEFORE_AFTER_BENCHMARK.md)

## 交付和复现

独立工作树 `/tmp/orthrus-nta-val-infer-benchmark-20261118`，分支 `perf/nta-val-inference-audit`。代码提交 `4a86248`、`289a16c`、`7e1a3ac`、`0088886`。V1/V2 冻结工作树与 Native 二进制已重新校验。既有回归 132 项通过，CUDA/CPU 跑次实际退出码、资源时序、分段 wall/CPU 秒、checkpoint 和 Native 哈希均在交付数据中。初始导出路径 probe 与第一轮脱离会话的 GPU probe 保留在原始证据目录，均未计入主结果。[复现命令](REPRODUCE.md) · [逐项结果](BENCHMARK_RESULTS.csv) · [退出码](evidence/exit_codes.csv) · [原始产物](/tmp/nta-val-infer-evidence-20261118)
