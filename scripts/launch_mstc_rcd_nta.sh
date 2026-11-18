#!/usr/bin/env bash
# u4090 普通 SSH Bash。OUTPUT 之后的参数传递给 Python 入口。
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
[[ "$nta_gpu" == 0 && "$nta_output" == /* ]]
nta_artifact_root=$(realpath -e "${NTA_V3_ARTIFACT_ROOT:-/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_1_20261118}")
nta_output=$(realpath -m -- "$nta_output")
[[ "$nta_output" == "$nta_artifact_root"/* &&
   $(findmnt -n -o TARGET --target "$nta_artifact_root") == /mnt/datadisk ]]
nta_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
nta_python=${NTA_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
nta_launcher="${nta_output}.launcher"
[[ ! -e "$nta_output" ]]
mkdir -p -- "$(dirname -- "$nta_launcher")"
mkdir -- "$nta_launcher"
mkdir -- "$nta_launcher/tmp" "$nta_launcher/cache" "$nta_launcher/cache/cuda"
export TMPDIR="$nta_launcher/tmp" XDG_CACHE_HOME="$nta_launcher/cache"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
case "$nta_dataset" in
  THEIA_E3) nta_default_threads=2 ;;
  THEIA_E5) nta_default_threads=8 ;;
esac
export MSTC_RCD_SAMPLER_BACKEND="${MSTC_RCD_SAMPLER_BACKEND:-native}"
export MSTC_RCD_HASH_BACKEND="${MSTC_RCD_HASH_BACKEND:-auto}"
export MSTC_RCD_SAMPLER_THREADS="${MSTC_RCD_SAMPLER_THREADS:-$nta_default_threads}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1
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
    if ! flock -n 9; then
      printf "%s\n" 75 > "$nta_receipt/exit_code"
      exit 75
    fi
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
  ' _ "$nta_launcher" "${nta_cmd[@]}" 9>> /tmp/p5_19_gpu_0.lock > "$nta_launcher/run.log" 2>&1 < /dev/null &
printf 'PID_FILE=%s/pid\nLOG=%s/run.log\nPROGRESS=%s/status.json\nEXIT_CODE=%s/exit_code\n'   "$nta_launcher" "$nta_launcher" "$nta_output" "$nta_launcher"
