#!/usr/bin/env bash
set -u
ROOT=/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114/codex_closeout_v1
PY=/home/yby/mstc/envs/mstc-pids/bin/python
cd /home/yby/mstc/code/orthrus-ab-fast || exit 1
# Wait only for our identified wrappers' published receipts, never a broad pgrep.
while [ ! -f "$ROOT/chain.exit_code" ] || [ ! -f "$ROOT/val_chain.exit_code" ]; do sleep 2; done
if [ "$(cat "$ROOT/chain.exit_code")" != 0 ] || [ "$(cat "$ROOT/val_chain.exit_code")" != 0 ]; then
    printf '1\n' >"$ROOT/final_checks.exit_code"
    exit 1
fi
export GPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m pytest -q -p no:cacheprovider tests/test_ab_fast_autograd.py tests/test_ab_fast_migration.py -rs --tb=short >"$ROOT/tests_targeted_cuda.log" 2>&1
rc=$?
printf '%s\n' "$rc" >"$ROOT/tests_targeted_cuda.exit_code"
if [ "$rc" -ne 0 ]; then printf '%s\n' "$rc" >"$ROOT/final_checks.exit_code"; exit "$rc"; fi
# One matched supplementary round after the safety fix; retain the trustworthy
# historical three-round results rather than redoing them all.
"$PY" scripts/run_ab_fast_benchmarks.py --output "$ROOT/final_performance" --rounds 1 --batches 6 --gpu 1 >"$ROOT/final_performance.log" 2>&1
rc=$?
printf '%s\n' "$rc" >"$ROOT/final_performance.exit_code"
printf '%s\n' "$rc" >"$ROOT/final_checks.exit_code"
exit "$rc"
