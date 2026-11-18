# 正式训练准备状态

**Runtime-V2 通过 E3/E5 有界重启验收，可由用户人工启动正式 Seed0。** 两数据集代表性训练步逐位配对、真实入口的 GPU 和纯 CPU checkpoint 逐字节相等，正常 VAL 的 S0/S1 校准和阈值一致。未观察到代表性端到端性能回退。二进制构建后应核对 hash backend、线程数和 SHA，保持训练和冻结评估使用同一份二进制。Runtime-V1 的历史运行合同绑定旧代码和旧二进制，已有终止回执且无完成 epoch。新的正式实验从 Seed0 和新输出目录开始。[严格等价](NUMERICAL_EQUIVALENCE_V2.md) · [吞吐验收](BEFORE_AFTER_BENCHMARK.md)

E5 剩余瓶颈是大活动桶的精确候选排序。NTA 在匹配有界样本上仍比冻结 B 慢，因果目录的后程池分布未完成验证。运行时间以新 run 的单调进度、完整窗口 JSONL 和冷暖资源条件为准。六轮完成后才有正式 NTA checkpoint。节点检测收益和四臂比较仍待验证。[Model B 对照](MSTC_RCD_VS_NTA_RUNTIME.md) · [四臂协议](NTA_DETECTION_IMPROVEMENT_PLAN.md)

## 代码和结果路径

- 工作树 `/tmp/orthrus-nta-perf-v2-20261118`，分支 `perf/mstc-rcd-nta-v2`，基准 `1b493f8833f69db2de1da2a2c544c48020c48bbc`。
- 运行时提交 `c552e5cb04bb5391be8d361b67d3df1356166ed6`，production trace 修正 `d73272bf53a42abeae69bbdab077eb50722abd76`。
- 原始有界产物在 `/tmp/nta-v2-evidence-20261118`，每个正式入口生产 smoke 有独立状态与 checkpoint。所有成功跑次列出窗口、事件、执行步和退出码。[运行表](evidence/benchmark_cases.csv) · [原始产物](/tmp/nta-v2-evidence-20261118)
- 最终 144 项回归通过。Git 差异无空白错误，两份冻结工作树状态干净。生产验收含实际 CPU/GPU 退出状态和 Native 查询。[数值回归](NUMERICAL_EQUIVALENCE_V2.md) · [生产验收](evidence/production_validation.json)

本轮止于有界实验。完整正式六轮、TEST 和 Seed1/2 均未启动。
