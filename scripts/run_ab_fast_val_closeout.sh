#!/usr/bin/env bash
set -u
ROOT=/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1
PY=/home/yby/mstc/envs/mstc-pids/bin/python
cd /home/yby/mstc/code/orthrus-ab-fast || exit 1
export GPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for specification in E5_A E5_B E3_A; do
    dataset=${specification%_*}
    model=${specification#*_}
    printf '%s start %s\n' "$(date --iso-8601=seconds)" "$specification"
    "$PY" scripts/measure_ab_fast_val.py --dataset "THEIA_$dataset" --model "$model" --output "$ROOT/val_$specification" --batches 64 --physical-gpu-id 0 >"$ROOT/val_$specification.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$ROOT/val_$specification.exit_code"
    printf '%s end %s rc=%s\n' "$(date --iso-8601=seconds)" "$specification" "$rc"
    if [ "$rc" -ne 0 ]; then
        printf '%s\n' "$rc" >"$ROOT/val_chain.exit_code"
        exit "$rc"
    fi
done
printf '0\n' >"$ROOT/val_chain.exit_code"
