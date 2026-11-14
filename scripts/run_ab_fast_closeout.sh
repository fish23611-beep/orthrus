#!/usr/bin/env bash
# Bounded verification only. Never launches the formal trainer.
set -u
FAST=/home/yby/mstc/code/orthrus-ab-fast
BASE=/home/yby/mstc/code/orthrus-p5-21
PY=/home/yby/mstc/envs/mstc-pids/bin/python
ROOT=/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1
OLD=/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5/seed_0/A/epoch_003/checkpoint.pt
SNAPS=/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517
export GPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$FAST" || exit 1
step() {
    local name=$1
    shift
    printf '%s start %s\n' "$(date --iso-8601=seconds)" "$name"
    "$@" >"$ROOT/$name.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" >"$ROOT/$name.exit_code"
    printf '%s end %s rc=%s\n' "$(date --iso-8601=seconds)" "$name" "$rc"
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
}
main() {
    step epoch_continuous "$PY" scripts/verify_ab_fast_epoch_boundary.py --repo "$BASE" --checkpoint "$OLD" --output "$ROOT/epoch_continuous" --save-boundary "$ROOT/boundary_checkpoint" --physical-gpu-id 1 || return $?
    step epoch_restored_ref "$PY" scripts/verify_ab_fast_epoch_boundary.py --repo "$BASE" --checkpoint "$ROOT/boundary_checkpoint/checkpoint.pt" --output "$ROOT/epoch_restored_ref" --physical-gpu-id 1 || return $?
    step epoch_restored_fast "$PY" scripts/verify_ab_fast_epoch_boundary.py --repo "$FAST" --checkpoint "$ROOT/boundary_checkpoint/checkpoint.pt" --output "$ROOT/epoch_restored_fast" --physical-gpu-id 1 || return $?
    for ds in E3 E5; do
        step "final_trace_$ds" "$PY" scripts/benchmark_p5_21_long_history.py --repo "$FAST" --dataset "THEIA_$ds" --output "$ROOT/final_trace_$ds" --snapshots "$SNAPS/snapshots_fast_$ds" --device cuda --physical-gpu-id 1 --models A B --stages Early Middle Late --trace --batches 2 --warmup 1 --repeats 1 || return $?
    done
    step e3b_profile "$PY" scripts/benchmark_p5_21_long_history.py --repo "$FAST" --dataset THEIA_E3 --output "$ROOT/e3b_profile" --snapshots "$SNAPS/snapshots_fast_E3" --device cuda --physical-gpu-id 1 --models B --stages Middle Late --profile --batches 2 --warmup 1 --repeats 1 || return $?
}
main
rc=$?
printf '%s\n' "$rc" >"$ROOT/chain.exit_code"
exit "$rc"
