#!/usr/bin/env bash
set -euo pipefail

WT="$PWD"
RUN_DIR="$PWD/experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1"
CACHE_ROOT="$RUN_DIR/cache"
LOG_DIR="$RUN_DIR/logs"
PY_PARQUET="${PY_PARQUET:-python}"
PY_MSTC="python"

mkdir -p "$CACHE_ROOT" "$LOG_DIR"
STATUS_FILE="$LOG_DIR/p3_cache_status.jsonl"

DATASETS=("CADETS_E5" "CLEARSCOPE_E3" "CADETS_E3" "THEIA_E3" "THEIA_E5" "CLEARSCOPE_E5")

echo "[P3-BUILD] START pid=$$ cwd=$(pwd) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

for DS in "${DATASETS[@]}"; do
  READY="$CACHE_ROOT/$DS/.p3_ready"
  if [ -f "$READY" ] && [ -f "$CACHE_ROOT/$DS/cache_manifest.json" ]; then
    echo "[P3-BUILD] $DS already ready ($READY); skipping."
    continue
  fi

  T0=$(date +%s)
  echo "{\"dataset\":\"$DS\",\"phase\":\"convert\",\"state\":\"started\",\"pid\":$$,\"ts_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STATUS_FILE"
  CUDA_VISIBLE_DEVICES="" "$PY_PARQUET" "$WT/scripts/build_tc6_p3_caches.py" \
    --phase convert --cache-root "$CACHE_ROOT" --datasets "$DS"

  T1=$(date +%s)
  echo "{\"dataset\":\"$DS\",\"phase\":\"convert\",\"state\":\"done\",\"elapsed_sec\":$((T1-T0)),\"pid\":$$,\"ts_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STATUS_FILE"

  echo "{\"dataset\":\"$DS\",\"phase\":\"features\",\"state\":\"started\",\"pid\":$$,\"ts_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STATUS_FILE"
  CUDA_VISIBLE_DEVICES="" "$PY_MSTC" "$WT/scripts/build_tc6_p3_caches.py" \
    --phase features --cache-root "$CACHE_ROOT" --datasets "$DS"

  T2=$(date +%s)
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$READY"
  echo "{\"dataset\":\"$DS\",\"phase\":\"features\",\"state\":\"done\",\"elapsed_sec\":$((T2-T1)),\"total_sec\":$((T2-T0)),\"pid\":$$,\"ts_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$STATUS_FILE"
  echo "[P3-BUILD] $DS READY in $((T2-T0))s (convert=$((T1-T0))s, features=$((T2-T1))s)"
done

echo "[P3-BUILD] ALL 6 DATASETS COMPLETE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
