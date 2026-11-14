#!/usr/bin/env bash
# Post-benchmark correctness/residue chain.  Serialized on one GPU; no formal training.
set -u
ROOT=/mnt/datadisk/yby/mstc/artifacts/ab_fast_validation_20261114
FAST=/home/yby/mstc/code/orthrus-ab-fast
BASE=/home/yby/mstc/code/orthrus-p5-21
PY=/home/yby/mstc/envs/mstc-pids/bin/python
CKPT=/mnt/datadisk/yby/mstc/artifacts/p5_20_optimized_20261113_141944/THEIA_E5/seed_0/A/epoch_003/checkpoint.pt
SNAP=/mnt/datadisk/yby/mstc/artifacts/p5_21_validation_20261113_222517/snapshots_fast_E5
export GPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run () { echo "=== $* ==="; "$@"; }
cd "$FAST"
run "$PY" scripts/verify_checkpoint_resume.py --repo "$BASE" --dataset THEIA_E5 \
  --checkpoint "$CKPT" --snapshots "$SNAP" --output "$ROOT/resume_ref" \
  --physical-gpu-id 0 --full-replay
run "$PY" scripts/verify_checkpoint_resume.py --repo "$FAST" --dataset THEIA_E5 \
  --checkpoint "$CKPT" --snapshots "$SNAP" --output "$ROOT/resume_fast" \
  --physical-gpu-id 0 --full-replay
run "$PY" scripts/measure_residue_costs.py --repo "$FAST" --dataset THEIA_E5 --model A \
  --output "$ROOT/residue_fast_E5_A" --physical-gpu-id 0 --val-batches 256
run "$PY" scripts/measure_residue_costs.py --repo "$FAST" --dataset THEIA_E5 --model B \
  --output "$ROOT/residue_fast_E5_B" --physical-gpu-id 0 --val-batches 64
run "$PY" scripts/measure_residue_costs.py --repo "$BASE" --dataset THEIA_E3 --model A \
  --output "$ROOT/residue_base_E3_A" --physical-gpu-id 0 --val-batches 128
run "$PY" scripts/measure_residue_costs.py --repo "$FAST" --dataset THEIA_E3 --model A \
  --output "$ROOT/residue_fast_E3_A" --physical-gpu-id 0 --val-batches 128
echo DONE
