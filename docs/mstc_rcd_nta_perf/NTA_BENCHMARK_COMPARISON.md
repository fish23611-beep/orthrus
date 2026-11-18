# 配对性能对比

| 数据集 | TRAIN 批 wall | VAL 批 wall | TEST 评分 wall | 两窗口训练到冻结 wrapper | 分段基准 wrapper |
| --- | ---: | ---: | ---: | ---: | ---: |
| E3 | 13.328→12.255 s，1.09× | 2.840→2.481 s，1.14× | 5.091→3.689 s，1.38× | 26.27→23.55 s，1.12× | 63.81→53.60 s，1.19× |
| E5 | 6.360→5.261 s，1.21× | 9.866→8.632 s，1.14× | 9.603→8.638 s，1.11× | 200.69→125.58 s，1.60× | 59.38→40.10 s，1.48× |

批 wall 统计连续真实评分或训练步，读入与 pre-replay 分列。分段 wrapper 包含源启动、9 个固定点、前缀、采样 profiler、校准、导出与读回。两窗口 wrapper 使用实际运行入口，含完整选定范围的训练、VAL、checkpoint 及冻结。E3 训练 9,600 条、VAL 393 条，E5 各 33,184 条。两窗口单轮 TRAIN E3 16.11→15.03 s、E5 76.20→69.16 s。E5 wrapper 的较大收益主要来自让冻结复用已经评分的完整有界 VAL。

两窗口峰值 GPU allocated E3 418.31→417.74 MiB、E5 953.55→952.98 MiB。峰值 RSS E3 1,586→1,588 MiB、E5 1,798→1,802 MiB。分段 profiler 路径的 RSS 单独记录，其 Kineto trace 会增加内存。原始 CUDA stream 时间、内核时间、逐点源码窗口、回放和原始读取见 JSON。

GPU 0 上两版本串行且使用相同物理卡，两张 4090 均有其他工作进程，分段基准的 71 个采样中 GPU 0 利用率中位 0%、峰值 25%，GPU 1 中位 98%、峰值 100%。进程峰值 swap 为 0，vmstat iowait 中位为 0%。采样点为共享设备读数。3 秒的 GPU、进程 RSS、CPU 占用、swap 和盘统计与 2 秒 vmstat 数据随证据保留。页缓存和共享负载可影响启动、CPU 等待和 I/O。表中为该环境的有界实际值。候选 CPU wall 分项与交替 CPU 校准探针可用来定位代码收益，整次 wrapper 比率不能外推成完整正式运行的时长承诺。输入 SHA 的样本和独立读回分项见证据。正式 6 epoch 和全量 TEST 启动次数为 0。

见[两窗口摘要](evidence/smoke_comparison.json)、[阶段对照](evidence/stages_comparison.json)、[主机样本](evidence/stages_resources.txt)、[vmstat](evidence/stages_vmstat.txt)。
