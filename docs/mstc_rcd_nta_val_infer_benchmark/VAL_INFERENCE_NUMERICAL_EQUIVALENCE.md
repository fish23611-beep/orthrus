# VAL 与推理逐位等价

比较的两版加载同一字节的已完成 epoch 1 有界 NTA checkpoint。先核对原 V1/V2 文件 SHA-256，再载入同一指定路径，保留正常数据源、原事件 ID、顺序和因果 replay。当前比较实际执行 NTA 的正式无梯度 scorer。`exact_digest` 包含张量 dtype、形状和原始字节。[探针](../../scripts/benchmark_nta_val_inference.py) · [结果对照程序](../../scripts/summarize_nta_val_inference_benchmark.py)

| 数据集 | 同一 checkpoint SHA-256 | 每跑次评分 |
|---|---|---:|
| E3 | `4fdd274301fce892411098318c1f61717a81168a65e5b6a7b137867c3251384a` | 9 批，4,353 条 |
| E5 | `ff36d00f3624919a92d00b8f9a7f1ed2cb491aff79452c3946fe0eac25149668` | 10 批，5,120 条 |

已比较的结果包括

- Event ID、时间和排序、正常 VAL objective、原始记录和 val mmap。
- 独立诊断中的每个图历史查询与有序历史扫描结果；每个 microbatch 的候选 ID、槽位顺序、mask、候选特征和原因；S1 relation evidence 的原始 tensor。
- 原始 S0/S1、分组参考数组、LOO 校准分数、正常阈值文件和 Top‑5 支持事件 ID。支持事件用已有 `ContributionIds` 进行稳定平手诊断，生产聚合的数值规则保持一致。
- 用独立正常参考校准后的事件 gzip CSV 解压内容、schema、顺序、节点分数和阈值化结果。CSV 按解压内容核对，避开 gzip 容器的运行时间戳。

主实验的两次重复及独立诊断逐项一致，最大绝对与相对数值误差均为 0。每组诊断实际调用 Native，E3 每版 3,765 次、E5 每版 4,905 次。Python `_rank` 调用均为 0。V1 scalar 无 AVX2 组，V2 实际执行 1,465,766 / 487,737 个四路哈希组。当前结论来自 CPU。历史 GPU smoke 的 checkpoint 和正常 VAL raw 已通过逐字节对照，其小范围结果作为独立历史证据。[本轮逐项回执](evidence/equivalence.json) · [历史 GPU 验收](../mstc_rcd_nta_perf_v2/NUMERICAL_EQUIVALENCE_V2.md)

V1 native SHA 为 `952d53cfaddabfa192438955d56bb5f7fcb3b5d140333641885b371cd0b94679`，V2 为 `95a1826d3b67d0035ed4f480aefb163f2b6a4340f6ab462d1c33f767c68eae83`，均实测单线程。哈希模式、二进制和实际查询计数来自加载后的模块及调用观测。[运行合同](BENCHMARK_RESULTS.csv)

## GPU 物理卡 0 复验

GPU 四个正式无 profiler 跑次以及两个独立诊断按数据集分别比对，均使用完整 TRAIN 因果前缀。两版每批 history query、候选集合与顺序、S1 evidence、S0/S1 和各步 event ID 相等。校准参考数组、LOO、节点 Top‑5 支持、阈值、CSV 解压内容、列顺序与行顺序全部一致。已比较字段的最大绝对与相对误差为 0。两设备分别配对，CPU 与 CUDA 不进行跨设备位型比较。

| GPU 数据集 | 每版 Native 查询 | V2 四路哈希组 | V1 / V2 Python rank |
|---|---:|---:|---:|
| E3 | 3,795 | 5,657,685 | 0 / 0 |
| E5 | 4,913 | 1,242,762 | 0 / 0 |

[完整等价回执](evidence/equivalence.json)
