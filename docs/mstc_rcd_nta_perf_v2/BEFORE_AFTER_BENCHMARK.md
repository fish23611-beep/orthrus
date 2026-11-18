# Runtime-V1 与 Runtime-V2 吞吐验收

同一物理 GPU 0 串行进行 V2→V1→V1→V2。原数据、原 batch 512、原 seed、原窗口、同一端到端边界。表中为关闭 profiler 的两次中位，包含准备 batch、实际模型前向、全部损失、反向、Adam 和每步结束的 CUDA 同步。预检与未采样批的因果回放另外记录。每对跑次退出 0。[证据清单](evidence/benchmark_cases.csv)

| 数据集 | 窗口 ID | 步 / 事件 | V1 两次 s | V2 两次 s | V1→V2 events/s | V1→V2 batches/s | 加速 |
|---|---|---:|---:|---:|---:|---:|---:|
| E3 | 0,1,4,8,9,13,16,20 | 17 / 8,539 | 26.944 / 26.953 | 4.402 / 4.574 | 317 → 1,903 | 0.631 → 3.79 | 6.00× |
| E5 | 0,1,2,3,10 | 21 / 10,232 | 47.875 / 47.999 | 13.462 / 13.477 | 213 → 760 | 0.438 → 1.56 | 3.56× |

E3 的两次 V1→V2 峰值 RSS 范围约 2,807–2,825 → 2,735–2,736 MiB，CUDA allocated 峰值均约 851 MiB。E5 约 3,860–3,861 → 3,623–3,626 MiB，CUDA allocated 峰值均约 1,080 MiB。[资源证据](evidence/benchmark_cases.csv)

| 完整窗口 0 | 步 / 事件 | V1→V2 墙钟 s | V1→V2 windows/s | 加速 |
|---|---:|---:|---:|---:|
| E3 | 18 / 9,051 | 10.770 → 1.766 | 0.093 → 0.566 | 6.10× |
| E5 | 63 / 31,785 | 60.639 → 5.558 | 0.016 → 0.180 | 10.91× |

全窗和样本组的事件分布不同。E5 长历史第 650 步仍用约 3 秒，主因大池哈希。第 1600 步约 66 ms，说明不能只按历史总数估速度。纯比例预算情景若六轮每个事件都达到本表样本组速率，TRAIN 约从 E3 21.4 h 和 E5 96.7 h 变为 3.6 h 和 27.2 h。样本刻意覆盖尾部，后续窗口、六轮连续状态、VAL、checkpoint、预热和机器争用均未纳入，因此这些数值只说明速率量级，不能作为正式预计完工时间。[历史样本覆盖](TRAIN_WINDOW_BATCH_PROFILE.md)

## u4090 复现命令

以下命令在 u4090 的普通 Bash SSH 中执行。所有输出指向新目录。GPU 0 为本轮对照所用物理设备。

```bash
v1=/tmp/orthrus-nta-perf-20261118
v2=/tmp/orthrus-nta-perf-v2-20261118
bench="$v2/scripts/benchmark_nta_runtime_v2.py"
nta_python=/home/yby/mstc/envs/mstc-pids/bin/python
nta_out="$(mktemp -d /tmp/nta-v2-repro.XXXXXX)"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_SAMPLER_THREADS=1
(cd "$v2" && "$nta_python" scripts/build_nta_native_sampler.py --no-openmp)
run_nta_bench() (
  tree=$1
  label=$2
  dataset=$3
  hash_mode=$4
  shift 4
  cd "$tree" &&
    PYTHONPATH="$tree/src:$tree" MSTC_RCD_HASH_BACKEND="$hash_mode" \
      "$nta_python" "$bench" --dataset "$dataset" --output "$nta_out/$label" "$@"
)
for ds in THEIA_E3 THEIA_E5; do
  run_nta_bench "$v2" "$ds-v2-a" "$ds" auto
  run_nta_bench "$v1" "$ds-v1-a" "$ds" scalar
  run_nta_bench "$v1" "$ds-v1-b" "$ds" scalar
  run_nta_bench "$v2" "$ds-v2-b" "$ds" auto
done
run_nta_bench "$v1" e3-v1-profile THEIA_E3 scalar --profile --exact --kernel-point 1199
run_nta_bench "$v2" e3-v2-profile THEIA_E3 auto --profile --exact --kernel-point 1199
run_nta_bench "$v1" e5-v1-profile THEIA_E5 scalar --profile --exact --kernel-point 649
run_nta_bench "$v2" e5-v2-profile THEIA_E5 auto --profile --exact --kernel-point 649
run_nta_bench "$v2" e5-fast-profile THEIA_E5 auto --profile --device cpu \
  --points 1 201 209 217 225 233 241 249 257 265 273 281 289 293 --width 8
```

同一会话复现冻结 Model B。E5 冷态范围包括静态 dense 输入构建的预检回执，计时表的 TRAIN 边界从取得所测 batch 开始。

```bash
b3=/home/yby/mstc/code/orthrus-stage2-e3-release-20261116
b5=/home/yby/mstc/code/orthrus-stage3-e5-release-20261116
MSTC_RCD_CATALOGUE=1 MSTC_RCD_SAMPLER_THREADS=8 MSTC_EXACT_ROW_BACKEND=native \
  MSTC_NORMAL_ONLY_LABEL_FREE=1 run_nta_bench "$b3" e3-b-frozen THEIA_E3 scalar \
  --arm formal-B --profile --kernel-point 1199
MSTC_RCD_CATALOGUE=1 MSTC_RCD_SAMPLER_THREADS=8 MSTC_EXACT_ROW_BACKEND=native \
  MSTC_EXACT_ACCUM_BACKEND=cuda MSTC_EXACT_PROJECT_BACKEND=graph MSTC_RCD_DELTA_STATE=1 \
  MSTC_HISTORY_DENSE=1 MSTC_HISTORY_DENSE_PARSE=1 MSTC_NORMAL_ONLY_LABEL_FREE=1 \
  run_nta_bench "$b5" e5-b-frozen THEIA_E5 avx2 --arm formal-B --profile --kernel-point 649
run_nta_bench "$v2" e3-b-same-runtime THEIA_E3 auto --arm B
run_nta_bench "$v2" e5-b-same-runtime THEIA_E5 auto --arm B
```

窗口 0 和生产入口复现。E3 取原窗口 0 的全部 18 步，E5 取原窗口 0 的全部 63 步。

```bash
run_nta_bench "$v2" e3-window0 THEIA_E3 auto --points 1 9 11 --width 8
run_nta_bench "$v2" e5-window0 THEIA_E5 auto --points 1 9 17 25 33 41 49 56 --width 8
(cd "$v2" && "$nta_python" scripts/run_mstc_rcd_nta.py smoke --dataset THEIA_E5 --device cuda \
  --epochs 1 --max-events 1536 --max-windows 2 --profile-train-every 1 \
  --profile-kernel-batches 1 --output "$nta_out/e5-production-smoke")
```
