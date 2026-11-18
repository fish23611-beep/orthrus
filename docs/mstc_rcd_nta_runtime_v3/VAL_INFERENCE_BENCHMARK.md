# 正常 VAL 与代理推理

E3 固定 9 批、4,353 条，E5 固定 10 批、5,120 条。所有跑次恢复完整 TRAIN 与到达受测批之前的 VAL，使用相同 checkpoint SHA、源配置、候选与生产评分和导出入口。双方写至同一数据盘。

event_scoring 计目标事件纯评分，val_pure 计评分及目标批输入。inference_warm_exported 含评分、校准查表、阈值和事件、节点 CSV。normal_proxy_cold 另计模型载入和历史前缀。正常测试矩阵只访问 TRAIN/VAL。完整正式 VAL 和 TEST 吞吐为 NOT_MEASURED。[逐次计时](BEFORE_AFTER_BENCHMARK.csv) · [等价回执](NUMERICAL_RECEIPTS.json)

E3 独立复验中，单线程 V3 的纯事件评分为 5.44 和 16.59 秒，V2 为 5.42 和 5.46 秒。V3 高墙钟样本的评分进程 CPU 时间仍约 3.97 秒，额外约 11 秒位于两批编码的主机墙钟等待。初始另一序列的 V2 也出现 33.82 秒的同类高墙钟，CPU 时间约 4.22 秒。设备采样无法把这段等待归属到特定进程或内核，保留为 NO_CONCLUSIVE_SPEEDUP。E3 冷冻结复验的两组耗时区间已分离。E3 复用 raw 冻结在独立复验观察到毫秒级墙钟退化。
