#!/usr/bin/env bash
# Run from an ordinary u4090 SSH shell. Arguments after OUTPUT go to the Python runner.
set -euo pipefail

if (( $# < 4 )); then
  printf 'Usage: %s PHASE {THEIA_E3|THEIA_E5} GPU OUTPUT [runner arguments]\n' "$0" >&2
  return 2 2>/dev/null || false
fi
nta_phase=$1
nta_dataset=$2
nta_gpu=$3
nta_output=$4
shift 4
[[ "$nta_phase" =~ ^(preflight|smoke|train|evaluate)$ && "$nta_dataset" =~ ^THEIA_E[35]$ ]]
[[ "$nta_gpu" =~ ^[0-9]+$ && "$nta_output" == /* ]]
nta_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
nta_python=${NTA_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
nta_launcher="${nta_output}.launcher"
[[ ! -e "$nta_output" ]]
mkdir -p -- "$(dirname -- "$nta_launcher")"
mkdir -- "$nta_launcher"
nta_cmd=("$nta_python" "$nta_repo/scripts/run_mstc_rcd_nta.py" "$nta_phase"
  --dataset "$nta_dataset" --device cuda --output "$nta_output" "$@")
printf '%q ' "${nta_cmd[@]}" > "$nta_launcher/command.sh"
printf '\n' >> "$nta_launcher/command.sh"
nvidia-smi -i "$nta_gpu" --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv   > "$nta_launcher/gpu.csv"

CUDA_VISIBLE_DEVICES="$nta_gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled   nohup setsid bash -c '
    nta_receipt=$1
    shift
    printf "%s\n" "$$" > "$nta_receipt/pid"
    date -u +%FT%TZ > "$nta_receipt/started_at"
    "$@" &
    nta_child=$!
    printf "%s\n" "$nta_child" > "$nta_receipt/python_pid"
    wait "$nta_child"
    nta_rc=$?
    date -u +%FT%TZ > "$nta_receipt/finished_at"
    printf "%s\n" "$nta_rc" > "$nta_receipt/exit_code.tmp"
    mv -- "$nta_receipt/exit_code.tmp" "$nta_receipt/exit_code"
    nta_background_result() { return "$1"; }
    nta_background_result "$nta_rc"
  ' _ "$nta_launcher" "${nta_cmd[@]}" > "$nta_launcher/run.log" 2>&1 < /dev/null &
printf 'PID_FILE=%s/pid\nLOG=%s/run.log\nPROGRESS=%s/status.json\nEXIT_CODE=%s/exit_code\n'   "$nta_launcher" "$nta_launcher" "$nta_output" "$nta_launcher"
