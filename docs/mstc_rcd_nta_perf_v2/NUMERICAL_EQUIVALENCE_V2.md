# Runtime-V2 数值等价

## 逐步配对

比较冻结 V1 `1b493f8833f69db2de1da2a2c544c48020c48bbc` 和 Runtime-V2。相同原始数据、事件 ID、窗口起点、初始参数、Seed0、FP32、邻居预算、优化器和批 512。两边经过同一个因果回放前缀。样本训练步按原顺序相继执行，未采样步只回放真实历史。相同输入张量的 SHA-256 覆盖 dtype、shape 和原始字节。[配对探针](../../scripts/benchmark_nta_runtime_v2.py)

| 环境 | E3 步 / 训练事件 / VAL 事件 | E5 步 / 训练事件 / VAL 事件 | 差异与退出状态 |
|---|---:|---:|---|
| GPU 0，长历史配对 | 17 / 8,539 / 176 | 21 / 10,232 / 1,024 | 逐步和最终比较全部相等，退出 0 |
| CPU，长历史配对 | — | 4 / 2,048 / 512 | 逐步和最终比较全部相等，退出 0 |
| GPU 0，真实生产入口 | 3 / 1,536 / 393 | 3 / 1,536 / 1,536 | checkpoint 文件和正常 VAL 原始 score 文件逐字节相等，所有跑次退出 0 |
| 纯 CPU，真实生产入口 | 3 / 1,536 / 393 | 3 / 1,536 / 1,536 | checkpoint 文件和正常 VAL 原始 score 文件逐字节相等，所有跑次退出 0 |

逐步核对候选 ID、槽位顺序、掩码、缺失原因和负样本特征，邻居查询张量与历史记录顺序，Type CE、RCD logit、RCD loss、Tail 和总 loss，参数梯度、更新后权重、Adam 状态、Torch RNG 和 Tail buffer。最终核对目录、邻居历史张量、checkpoint 载荷和 VAL 事件序列。无观测到的浮点漂移。每个跑次的原始输入规模和退出码均已列出。[逐项回执](evidence/equivalence.json) · [跑次清单](evidence/benchmark_cases.csv)

## 真实 checkpoint 和冻结

两边都运行正式入口的有界 smoke，每数据集各 1 轮、TRAIN 窗口 0 前 1,536 个事件、3 步。VAL E3 的两个正常窗口共 393 个事件，E5 共 1,536 个事件。S0/S1 的校准器和阈值文件 SHA-256 逐项相等。GPU checkpoint SHA-256 为 E3 `4fdd274301fce892411098318c1f61717a81168a65e5b6a7b137867c3251384a`、E5 `ff36d00f3624919a92d00b8f9a7f1ed2cb491aff79452c3946fe0eac25149668`，同一数据集 V1/V2 一致。[真实入口证据](/tmp/nta-v2-evidence-20261118)

一组早期 CPU smoke 仍可见 GPU，其 checkpoint 保存了当前进程未设种子的闲置 CUDA RNG。该字段导致容器 SHA 差异，CPU 权重、Adam、Python/NumPy/CPU RNG、校准器和原始 VAL score 都一致。纯 CPU 复验显式隐藏 GPU，E3/E5 完整 checkpoint 文件 SHA 两边完全相等。探针未复跑完整六轮；历史最末期和六轮持续训练的逐位等价超出当前实测覆盖。[CPU 对照日志](/tmp/nta-v2-evidence-20261118/production-checkpoint-comparison.log)

## 单元回归与 native

最终回归 144 项通过，包含 14 项已有 profiler 回归。新增用例覆盖重复端点、当前行覆盖与梯度相同，以及不同活动距离、时间过滤和极端 int64 ID 的 native/AVX2 排序一致。V1 实际使用 scalar、单线程，无 OpenMP，SHA 与历史冻结值相同。V2 实际使用 AVX2、单线程，无 OpenMP，SHA 为 `95a1826d3b67d0035ed4f480aefb163f2b6a4340f6ab462d1c33f767c68eae83`。GPU 生产 profiler 在 E3/E5 的 3 批中分别记录 1,095 / 855 次实际 Native 查询，Python 排名回退均为 0，Kineto trace 实际落盘。[单元测试](../../tests/test_nta_runtime_v2.py) · [构建回执](/tmp/nta-v2-evidence-20261118/native_final_build.log) · [生产验收](evidence/production_validation.json)
