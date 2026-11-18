# MSTC-RCD-NTA 第二轮优化与验收总报告

Runtime-V2 已在 u4090 的独立工作树完成代码、单元测试与有界回归。E3/E5 的 GPU 生产 smoke checkpoint 和正常冻结结果逐字节一致。代表性微批端到端训练加速约 **6.00×（E3）和 3.56×（E5）**。冻结 Model B 仍较快。NTA 检测超越待正式四臂验证。[吞吐](BEFORE_AFTER_BENCHMARK.md) · [数值](NUMERICAL_EQUIVALENCE_V2.md)

1. **E5 的 116 倍从哪里来？** 正式日志的每 100 个记录单位是 100 次 Adam 更新。200–300 和 600–700 的事件数均为 51,200。快区间 99 个批没有 RCD 负样本，慢区间的代表步有完整负样本图和每步数千万次候选哈希。原日志缺乏逐批资源遥测，无法复原争用的精确贡献。旧 PID 1179194 已退出，回执为 143，未发送信号。[慢路径审计](E3_E5_FORMAL_TRAIN_SLOWDOWN_AUDIT.md)
2. **最大瓶颈是什么？** E3 V1 主要耗在逐行历史投影以及成千上万个小节点构成的反向图。E5 在部分窗口同样受此限制，大角色桶窗口主要耗在精确 BLAKE2b 排序。V2 后，E5 的 native 查询约占所测非 Kineto 步墙钟 79%。[CPU/GPU 瓶颈](CPU_GPU_BOTTLENECK_ANALYSIS.md)
3. **优化了多少？** 关闭 profiler 的交替测量下，E3 317→1,903 events/s，E5 213→760 events/s。完整窗口 0 分别为 6.10× 和 10.91×。正式六轮时长缺少实测。[跑次与窗口](BEFORE_AFTER_BENCHMARK.md)
4. **与 MSTC-RCD 还有多少差距？** 同卡、匹配样本、排除 Kineto 步后，NTA V2 的吞吐低约 30%（E3）和 58%（E5）。同 V2 运行时下，NTA 相对 B 目标多用约 3.0% 和 0.7% 的 wall，各数据集 B 只测一次。[冻结 Model B](MSTC_RCD_VS_NTA_RUNTIME.md)
5. **Tail 是否改善节点排序？** 共享梯度可测，实际乘权后约为 Type 梯度的 0.24%–3.13%（E3）和 0.49%–4.98%（E5）。短探针和 Type 总体同向。当前证据支持它影响参数和局部正常节点尾部，无法确认真实攻击节点排序或告警预算改善。[尾目标审计](NTA_TAIL_OBJECTIVE_AUDIT.md)
6. **优先研究什么？** E3/E5 已观察到 raw Tail 与校准后 Top-5 的支持集合不同。只提一个优先候选，使用正常 TRAIN 校准尺度的分组对齐。梯度调权、活动量再加权和长历史压缩属于未验证假设。本轮未实施独立数学目标。[方法计划](NTA_DETECTION_IMPROVEMENT_PLAN.md)
7. **可以重启正式六轮吗？** 有界运行时门槛已通过，可人工从 Seed0 在新输出目录启动。E5 大池剩余成本应纳入容量预算。两次正式 NTA 历史运行均无完整 checkpoint，本轮未启动六轮、TEST 或其他种子。[准备状态](FORMAL_TRAIN_READINESS.md)

阶段统计、查询与活跃度原始表随文提交。代码分支为 `perf/mstc-rcd-nta-v2`，工作树 `/tmp/orthrus-nta-perf-v2-20261118`。[窗口与分段](TRAIN_WINDOW_BATCH_PROFILE.md) · [工程改动](PERFORMANCE_OPTIMIZATION_V2.md)
