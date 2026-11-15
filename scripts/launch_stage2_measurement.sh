#!/usr/bin/env bash
# Bounded measurements only; never launches the six-epoch formal trainer.
stage2_launch() {
  if [[ ${1:-} == --help ]]; then
    printf 'Usage: bash scripts/launch_stage2_measurement.sh SCRIPT THEIA_E3|THEIA_E5 /absolute/new-output [script args]\nScripts: benchmark_stage2.py benchmark_stage2_sustained.py benchmark_stage2_val.py profile_e3_e5_pipeline.py\n'
    return 0
  fi
  if (($#<3)); then printf 'Missing script, dataset or absolute output\n' >&2; return 2; fi
  local stage2_script=$1 stage2_dataset=$2 stage2_output=$3
  shift 3
  case "$stage2_script" in benchmark_stage2.py|benchmark_stage2_sustained.py|benchmark_stage2_val.py|profile_e3_e5_pipeline.py);; *) printf 'Not a bounded measurement tool\n' >&2; return 2;; esac
  local stage2_arg
  for stage2_arg in "$@"; do
    case "$stage2_arg" in --dataset|--dataset=*|--physical-gpu-id|--physical-gpu-id=*|--output|--output=*) printf 'Core launch arguments cannot be overridden\n' >&2; return 2;; esac
  done
  local stage2_gpu
  case "$stage2_dataset" in THEIA_E3) stage2_gpu=0;; THEIA_E5) stage2_gpu=1;; *) printf 'Dataset must be THEIA_E3/E5\n' >&2; return 2;; esac
  [[ $stage2_output == /* ]] || { printf 'Absolute output required\n' >&2; return 2; }
  local stage2_root stage2_python stage2_receipt stage2_resolved
  stage2_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
  stage2_python=${STAGE2_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
  stage2_resolved=$(realpath -m -- "$stage2_output") || return 2
  case "$stage2_resolved/" in /mnt/datadisk/yby/mstc/artifacts/native_final_20261115_1707/*) printf 'Protected formal artifact root\n' >&2; return 2;; esac
  stage2_receipt=${stage2_output}.launcher
  [[ ! -e $stage2_output && ! -e $stage2_receipt ]] || { printf 'Output already exists\n' >&2; return 2; }
  mkdir -p -- "$(dirname -- "$stage2_receipt")" || return 2
  mkdir -- "$stage2_receipt" || return 2
  local -a stage2_command=("$stage2_python" "$stage2_root/scripts/$stage2_script" --dataset "$stage2_dataset" --physical-gpu-id "$stage2_gpu" --output "$stage2_output" "$@")
  printf '%q ' "${stage2_command[@]}" > "$stage2_receipt/command.sh"
  printf '\n' >> "$stage2_receipt/command.sh"
  { date -u +%FT%TZ; git -C "$stage2_root" rev-parse HEAD; nvidia-smi; free -h; } > "$stage2_receipt/preflight.txt"
  CUDA_VISIBLE_DEVICES=$stage2_gpu GPU_EXECUTION_AUTHORIZATION=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_CATALOGUE=1 MSTC_EXACT_ROW_BACKEND=native \
  MSTC_RCD_SAMPLER_THREADS=${MSTC_RCD_SAMPLER_THREADS:-8} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  nohup setsid bash -c '
    stage2_background() {
      local receipt=$1; shift
      date -u +%FT%TZ > "$receipt/started_at"
      "$@" &
      local child=$!
      printf "%s\n" "$child" > "$receipt/python_pid"
      wait "$child"
      local result=$?
      date -u +%FT%TZ > "$receipt/finished_at"
      printf "%s\n" "$result" > "$receipt/exit_code"
      return "$result"
    }
    stage2_background "$@"
  ' _ "$stage2_receipt" "${stage2_command[@]}" > "$stage2_receipt/measurement.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "$stage2_receipt/pid"
  printf 'PID=%s\nLOG=%s/measurement.log\nEXIT_CODE=%s/exit_code\n' "$!" "$stage2_receipt" "$stage2_receipt"
}
stage2_launch "$@"
