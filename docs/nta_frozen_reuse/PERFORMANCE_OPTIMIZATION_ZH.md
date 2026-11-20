# 已实施的性能优化

基准为 `221c913b8399416a432ed8af21114d35833ab6ec`。实现于独立 worktree `/tmp/orthrus-nta-frozen-reuse` 的 `perf/nta-frozen-reuse`，实现提交为 `4e0c9744b3099cf1b41954394842479776654853`。测试环境为 u4090、Python 3.10、Torch 2.4.1+cu124、CUDA 12.4、驱动 580.178.04，NVIDIA GeForce RTX 4090。原生采样沿用 SHA-256 为 `7a667a1b7cef5083fe72a593a270636c3f2db481cad7090c062a5a4f885d4f45` 的 AVX2 模块，E3 2 线程、E5 8 线程，Torch CPU 1 线程。

- `src/mstc/paired_data.py` 为 NTA 推理启用现有合并历史读取和覆盖写入消除。CPU 按固定全局事件 ID 读取原行，将同一次查询的选中列集中解析再按原顺序回填。编码器保留相同的最后有效 FP32 Linear 调用。
- `src/mstc/nta_experiment.py` 将优化应用于 M0 的正常冻结与正式 TEST。M1 已经使用同一实现。模型历史提交、候选生成、编码公式和顺序不变。
- `scripts/run_mstc_rcd_nta.py` 兼容经验证的旧冻结合同，读取冻结中的 M1 训练 Epoch 配置，修复历史单 Epoch 冻结无法与默认 6 Epoch 评估配置对齐的问题。B 配置仍按正式历史预算解析。
- `refreeze` 复用两模型已验证的正常分数并重做冻结计算。正式 `evaluate` 复用原冻结和历史 B/S0，给 TEST 两次独立模型评分增加实测进度。运行继续使用现有的 no-auto-gates 启动器。

[基准 CSV](PERFORMANCE_BENCHMARK.csv) 单列记录采样评分与冻结复用。采样评分包含载入所选微批、候选计算、历史编码、输出转换和必要 CUDA 同步。TRAIN 与 VAL 前缀 Replay 的墙钟时间另有记录。归档 E3 训练热点以原始 profiler 的前后十等分对照，训练路径本身沿用原实现。

## 复跑基准

在优化 worktree 使用同一虚拟环境。以下命令覆盖 E5 首轮同卡输入。第二次复查使用 `--reverse`，GPU 验证使用 `--verify --batches 4`。所有运行只使用正常数据。目标窗前的事件会提交给候选目录和图历史。未纳入计时的前缀事件无需模型预测，前缀时间有独立字段。

```bash
cd /tmp/orthrus-nta-frozen-reuse
p=/home/yby/mstc/envs/mstc-pids/bin/python
e5=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_no_auto_gates_epoch/THEIA_E5/run-20261119-143822-e5-epoch1-resume/model
export CUDA_VISIBLE_DEVICES=1 MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_SAMPLER_THREADS=8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$p" scripts/benchmark_nta_frozen_scoring.py --dataset THEIA_E5 --frozen "$e5" \
  --model M0 --windows 0 12 --batches 16 --output /tmp/e5-m0-val-timing.json
"$p" scripts/benchmark_nta_frozen_scoring.py --dataset THEIA_E5 --frozen "$e5" \
  --model M1 --windows 0 12 --batches 16 --reverse --output /tmp/e5-m1-val-timing.json
e3=/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2_epoch/THEIA_E3/run-20261119-qpSAYJ/model
"$p" scripts/summarize_nta_training_hotspots.py "$e3/train_profile/profiling/perf_batches.csv"
```

E3 的 M0/M1 VAL 样本用 `--dataset THEIA_E3 --frozen "$e3" --windows 0 16 32 --batches 8`，设 GPU0、原生采样 2 线程。E5 的热页反序补跑在 GPU0 使用 `--windows 0 12 70 --batches 8 --reverse`，补入 VAL 后段。每组内两个实现使用同一块物理卡。反序组的 TRAIN Replay 已接近稳定，后段 VAL 的页缓存仍可能不一致。CPU RSS 是进程累计峰值，CUDA 峰值在各臂开始评分前重置。基准原始数据和校验摘要在本报告目录的 `evidence/` 下。

## 实测摘要

| M0 热页反序对照 | 事件 / 微批 | 原版评分 | 优化版评分 | 评分加速 | 含加载与前缀重放 |
| --- | ---: | ---: | ---: | ---: | --- |
| E3 | 8,368 / 17 | 15.128 秒 | 3.070 秒 | 4.93× | 41.09 → 28.13 秒 |
| E5 | 12,288 / 24 | 29.897 秒 | 6.101 秒 | 4.90× | 107.37 → 150.18 秒 |

M1 是同路径对照。E3 测得 3.070 → 3.201 秒，E5 测得 6.594 → 7.142 秒。两组波动用于估计本轮的自然运行差异。首次 M0 的冷页对照保留在 CSV，复现时以热页反序对照量级为主要参考。

E5 反序第一臂是优化版。两臂 TRAIN Replay 均约 59 秒，优化版评分约省 23.8 秒，含前缀的总耗时反而高出 42.8 秒。评分与 TRAIN Replay 之外的时间约为 85.0 秒和 18.7 秒，包含 VAL 未评分前缀、检查点加载及其 I/O。该组证明选中微批的评分提速，实际跑次总耗时还随源读取等待变化。
