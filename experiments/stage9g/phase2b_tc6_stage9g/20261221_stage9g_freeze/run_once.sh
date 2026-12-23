#!/usr/bin/env bash
set -euo pipefail
HERE=$(dirname "$0")
mkdir -p "$HERE/logs"
PY=python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nice -n 15 ionice -c 3 "$PY" -u "$HERE/freeze_9g.py" "$@" 2>&1 | tee "$HERE/logs/freeze_$(date +%Y%m%d-%H%M%S).log"
