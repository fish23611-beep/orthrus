# MSTC-RCD 与 NTA 的可比性和实际效率

## 冻结 Model B

| 数据集 | Model B 正式运行时 | 已核验 epoch 6 checkpoint SHA-256 |
|---|---|---|
| E3 | `770a748df4406e007b8fd3c85172dbfd849a8bc9`，37 个合同源码哈希逐一匹配 | `3577fefcf78fd03ac4e4bd82df3b531f6553e33b4bfe9392b55cea8a507bb92e` |
| E5 | `44cea4c0731e2ed1468fa84b2edf18e22b4ce298`，40 个合同源码哈希逐一匹配 | `c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8` |

正式路径为 `/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/{E3_formal_v2/THEIA_E3,E5_formal_seed0_v1/THEIA_E5}/seed_0/B/epoch_006/checkpoint.pt`。训练清单、归档 frozen manifest 和 checkpoint 字节相互核对。E3 早期 epoch 与后四轮的运行时不同。E5 第 2–6 轮有候选 cache 命中，正式训练 GPU 1。历史时长保留在原训练清单中用于说明来源。[E3 训练清单](/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/seed_0/B/training_manifest.json) · [E5 训练清单](/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_formal_seed0_v1/THEIA_E5/seed_0/B/training_manifest.json)

| 维度 | 正式 Model B | Runtime-V2 NTA |
|---|---|---|
| 数据和顺序 | E3 TRAIN graph_2/3/4/5、VAL graph_9，E5 TRAIN graph_8/9/10、VAL graph_11，固定 TEST 归档 | 正常 source identity 和 TRAIN 顺序哈希匹配。TEST 本轮未打开 |
| 预算和初始化 | Seed0、batch 512、6 轮、FP32、相同初始化 | 匹配。每轮 8,045/24,303 批及 4,063,357/12,385,364 事件 |
| Backbone / 邻居 | 共享三尺度 GraphTransformer 与门控，CPU 历史容量 64，每尺度 8 个邻居，关系角色采样 K_train=K_eval=4 | 匹配 |
| 损失 / 优化器 | Type CE + 0.1 RCD InfoNCE，Adam lr=1e−5、weight_decay=1e−5 | 加 0.1 个 causal node tail，Adam 超参匹配 |
| checkpoint selection | 正常 VAL 上 Type 均值 + 0.1 有效 RCD 均值，平手取最早 | 匹配 |
| 分数 | 正式 S0 为 Type CE，S1 在相同 B 权重上可计算 | S0 与 S1 共用对应权重。S1 为 Type CE + 0.1 × bounded relation evidence |
| 校准、聚合、阈值 | 正常 VAL 分层经验校准，triplet/type-pair 最小样本为 100/200，双端 Top-5 mean，正常 VAL LOO 节点分数 q=.999，严格大于 | 匹配协议，各臂独立拟合 |

## 同 GPU 0 的有界读数

从同一初始化起步，使用原窗口及缓存输入，包含原批处理、候选、历史、全部前后向和 Adam。匹配删除单个开启 Kineto 的批，以减少 trace 扰动。E3 为 16 批 8,027 事件，E5 为 20 批 9,720 事件。B 使用实际冻结源码与二进制，E3 native 8 线程与 native 行投影，E5 native 8 线程、AVX2、dense parsed history 和原 CUDA 投影。为独立验证，E5 冷态比较没有复用正式候选磁盘 cache。与普通 NTA 同卡，排除预检和历史回放，B 行仍含轻量 detailed profiler。正式 E5 的已热候选缓存、不同历史 GPU 和完整六轮不能用此样本替代。[对照轨迹](evidence/benchmark_cases.csv)

| 数据集 | NTA V2 普通跑次 A，事件/s | 冻结 B，事件/s | NTA 相对冻结 B |
|---|---:|---:|---:|
| E3 | 2,187 | 3,116 | 吞吐低约 30% |
| E5 | 933 | 2,206 | 吞吐低约 58% |

NTA 自身的额外开销用同一 V2 runtime 下的 B 目标消融估计。E3 B 4.358 秒，V2 NTA 两次中位 4.488 秒，NTA 多约 3.0%。E5 B 13.379 秒，V2 NTA 中位 13.470 秒，多约 0.7%。B 每数据集只跑一次，此差距含观测噪声和 S1 对齐取值等额外操作。E5 正式实现的吞吐领先主要来自较强的运行时和缓存条件，不能把这部分差异记给 Tail Loss。[散点跑次](evidence/benchmark_cases.csv) · [瓶颈](CPU_GPU_BOTTLENECK_ANALYSIS.md)
