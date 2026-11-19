#!/usr/bin/env bash
# OUTPUT 之后的参数传递给 Python 入口。
set -euo pipefail
if (( $# < 4 )); then
  printf 'Usage: %s PHASE {THEIA_E3|THEIA_E5} GPU_INDEX_OR_UUID OUTPUT [runner arguments]\n' "$0" >&2
  exit 2
fi
phase=$1 dataset=$2 gpu=$3 output=$4
shift 4
[[ "$phase" =~ ^(preflight|smoke|train|evaluate)$ && "$dataset" =~ ^THEIA_E[35]$ ]]
[[ "$gpu" =~ ^([0-9]+|GPU-[a-fA-F0-9-]+)$ && "$output" == /* ]]
root=$(realpath -e "${NTA_V3_ARTIFACT_ROOT:-/mnt/datadisk/yby/mstc/artifacts/nta_runtime_v3_2}")
output=$(realpath -m -- "$output")
[[ "$output" == "$root"/* && $(findmnt -n -o TARGET --target "$root") == /mnt/datadisk ]]
[[ ! -e "$output" ]]
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${NTA_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
observer_python=${NTA_MONITOR_PYTHON:-/usr/bin/python3}
observer="$repo/evidence/pilotctl.py"
plan="$repo/evidence/plans/$dataset.json"
receipt="$output.launcher"
gpu_identity=$(nvidia-smi -i "$gpu" --query-gpu=index,uuid,pci.bus_id --format=csv,noheader,nounits)
read -r gpu_index gpu_uuid gpu_bus extra <<< "${gpu_identity//,/ }"
[[ "$gpu_index" =~ ^[0-9]+$ && "$gpu_uuid" =~ ^GPU-[a-fA-F0-9-]+$ && -n "$gpu_bus" && -z "$extra" ]]
if [[ "$gpu" == GPU-* ]]; then
  [[ "${gpu,,}" == "${gpu_uuid,,}" ]]
else
  [[ "$gpu" == "$gpu_index" ]]
fi
plan=${NTA_PILOT_PLAN:-$plan}
mkdir -p -- "$(dirname -- "$receipt")"
mkdir -- "$receipt"
plan_threads=$("$observer_python" "$observer" plan "$plan" "$receipt/plan.json" "$dataset" "$gpu_index" "$gpu_uuid" "$gpu_bus")
if [[ -n ${NTA_PILOT_PLAN:-} ]]; then
  export NTA_PILOT_PLAN="$receipt/plan.json"
  MSTC_RCD_SAMPLER_THREADS=$plan_threads
fi
mkdir -- "$receipt/tmp" "$receipt/cache" "$receipt/cache/cuda"
export TMPDIR="$receipt/tmp" XDG_CACHE_HOME="$receipt/cache"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MSTC_RCD_SAMPLER_BACKEND="${MSTC_RCD_SAMPLER_BACKEND:-native}"
export MSTC_RCD_SAMPLER_THREADS="${MSTC_RCD_SAMPLER_THREADS:-$plan_threads}"
export MSTC_RCD_HASH_BACKEND="${MSTC_RCD_HASH_BACKEND:-auto}" OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$gpu_uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID NTA_GPU_INDEX="$gpu_index" NTA_GPU_BUS="$gpu_bus"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
command=("$python" "$repo/scripts/run_mstc_rcd_nta.py" "$phase" --dataset "$dataset" --device cuda --output "$output" "$@")
printf '%q ' "${command[@]}" > "$receipt/command.sh"
printf '\n' >> "$receipt/command.sh"
printf 'index, uuid, pci.bus_id\n%s\n' "$gpu_identity" > "$receipt/gpu.csv"

cd -- "$repo"
nohup setsid bash -c '
  receipt=$1 observer_python=$2 observer=$3 output=$4 phase=$5
  shift 5
  printf "%s\n" "$$" > "$receipt/pid"
  date -u +%FT%TZ > "$receipt/started_at"
  "$@" &
  worker=$!
  printf "%s\n" "$worker" > "$receipt/python_pid"
  "$observer_python" "$observer" monitor "$receipt" "$output" "$worker" "$@" > "$receipt/monitor.log" 2>&1 &
  monitor=$!
  printf "%s\n" "$monitor" > "$receipt/monitor.pid"
  wait "$worker"
  code=$?
  date -u +%FT%TZ > "$receipt/finished_at"
  printf "%s\n" "$code" > "$receipt/exit_code.tmp"
  mv -- "$receipt/exit_code.tmp" "$receipt/exit_code"
  wait "$monitor"
  printf "%s\n" "$?" > "$receipt/monitor.exit"
  "$observer_python" "$observer" finish "$receipt" "$output" "$phase" "$code"
  printf "%s\n" "$?" > "$receipt/acceptance.exit.tmp"
  mv -- "$receipt/acceptance.exit.tmp" "$receipt/acceptance.exit"
  exit "$code"
' _ "$receipt" "$observer_python" "$observer" "$output" "$phase" "${command[@]}" > "$receipt/run.log" 2>&1 < /dev/null &
printf 'PID_FILE=%s/pid\nMONITOR_PID=%s/monitor.pid\nLOG=%s/run.log\nPROGRESS=%s/status.json\nEXIT_CODE=%s/exit_code\nACCEPTANCE=%s/acceptance.json\n' \
  "$receipt" "$receipt" "$receipt" "$output" "$receipt" "$receipt"
