# u4090 普通 SSH Bash 复现

先查看当前 GPU 0 计算进程和正式启动器退出回执。脚本每次启动前再次检查物理 GPU 0 上的正式 E3 训练。如果发现占用，会保存状态和退出码 75，整组停止。所有实验输出使用新的目录。

```bash
audit=/tmp/orthrus-nta-val-infer-benchmark-20261118
nta_python=/home/yby/mstc/envs/mstc-pids/bin/python
slot="$(mktemp -d /tmp/nta-val-infer-repro.XXXXXX)"
cd "$audit"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name --format=csv
bash scripts/run_nta_val_inference_gpu_suite.sh "$slot/gpu"
```

每个数据集执行 V2→V1→V1→V2 无 profiler 对照，随后各版独立 Kineto 诊断。所有 GPU 跑次只评分固定的 9/10 批正常 VAL，完整恢复 TRAIN 和所有选中点之前的 VAL 历史。每次运行上限 480 s，遥测进程只在该次运行期间采样。GPU 显存、温度、频率、功耗和利用率用 `nvidia-smi` 每秒采集，`pmon` 记录计算进程活动。

低优先级 CPU 复现使用同一驱动脚本，隐藏 CUDA 并声明 Native。以下执行一次 V1 与 V2，`--train-windows 4` 可在两版同时省略以恢复完整 TRAIN。

```bash
for ver in v1 v2; do
  if [[ "$ver" == v1 ]]; then
    tree=/tmp/orthrus-nta-perf-20261118
    hash_mode=scalar
  else
    tree=/tmp/orthrus-nta-perf-v2-20261118
    hash_mode=auto
  fi
  for ds in THEIA_E3 THEIA_E5; do
    (
      cd "$tree" &&
      CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$tree/src:$tree" \
      MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_SAMPLER_THREADS=1 MSTC_RCD_HASH_BACKEND="$hash_mode" \
      timeout 320s nice -n 15 ionice -c 3 "$nta_python" "$audit/scripts/benchmark_nta_val_inference.py" \
        --dataset "$ds" --repeat "$ver" --train-windows 4 --output "$slot/$ds-$ver"
    )
    printf '%s\n' "$?" > "$slot/$ds-$ver.exit"
  done
done
```

已完成的原始目录包含 CPU 和 GPU 的全部主要配对、独立诊断与回执。汇总工具从它读取分段结果、gzip 内容核验、校准数组和 Top‑5 支持。它不重新打开原始数据集。

```bash
cd "$audit"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  "$nta_python" scripts/summarize_nta_val_inference_benchmark.py \
    --runs /tmp/nta-val-infer-evidence-20261118 --output "$slot/tables" --require-gpu
```
