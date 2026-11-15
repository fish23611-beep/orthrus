#!/usr/bin/env bash
# Ordinary SSH. All long tasks run under nohup; this script never replaces the SSH shell.
set -euo pipefail
p519_dataset=''; p519_gpu=''; p519_root=''; p519_seed=0; p519_epochs=6
p519_mode=paired; p519_test=0; p519_dry=0; p519_extra=()
p519_python=${P519_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
p519_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
while (($#)); do
  case "$1" in
    --dataset) p519_dataset=$2; shift 2;;
    --physical-gpu-id) p519_gpu=$2; shift 2;;
    --seed) p519_seed=$2; shift 2;;
    --output-root) p519_root=$2; shift 2;;
    --epochs) p519_epochs=$2; shift 2;;
    --mode) p519_mode=$2; shift 2;;
    --include-test) p519_test=1; shift;;
    --dry-run) p519_dry=1; shift;;
    --resume-run|--migration-receipt|--expected-contract-sha256|--frozen-run|--source-root|--max-events) p519_extra+=("$1" "$2"); shift 2;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; return 2 2>/dev/null || false;;
  esac
done
[[ "$p519_dataset" =~ ^THEIA_E[35]$ && "$p519_gpu" =~ ^[01]$ && "$p519_seed" == 0 ]]
[[ "$p519_epochs" =~ ^[1-9][0-9]*$ && "$p519_mode" =~ ^(paired|A|B|evaluate)$ ]]
[[ "$p519_root" == /* ]]
# Sharing is an explicit exception for the authorized E3-B / physical GPU 0 run.
p519_shared=${MSTC_ALLOW_SHARED_GPU_E3:-0}
[[ "$p519_shared" =~ ^[01]$ ]] || { printf 'MSTC_ALLOW_SHARED_GPU_E3 must be 0 or 1\n' >&2; false; }
if ((p519_shared)); then
  [[ "$p519_dataset" == THEIA_E3 && "$p519_gpu" == 0 && "$p519_mode" == B ]] || {
    printf 'Shared GPU mode is restricted to THEIA_E3, GPU 0, Model B\n' >&2; false;
  }
fi
p519_target="$p519_root/$p519_dataset/seed_0"
if [[ -e "$p519_target" || -e "$p519_root/$p519_dataset/launcher" ]]; then
  printf 'Output conflict: %s\n' "$p519_target" >&2; false
fi
if ((p519_dry)); then
  [[ "$p519_test" == 0 && "$p519_mode" != evaluate ]]
  p519_device=cpu; p519_visible=''
else
  [[ "${GPU_EXECUTION_AUTHORIZATION:-}" == 1 ]] || { printf 'GPU_EXECUTION_AUTHORIZATION required after explicit P5-19 user approval\n' >&2; false; }
  p519_device=cuda; p519_visible=$p519_gpu
fi
# Inherited FD 9 holds the per-GPU lock for the entire background job.
if ((!p519_dry)); then
  exec 9>"/tmp/p5_19_gpu_${p519_gpu}.lock"
  flock -n 9 || { printf 'Existing P5-19 task on GPU %s\n' "$p519_gpu" >&2; false; }
  p519_busy=$(nvidia-smi -i "$p519_gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  p519_free=$(nvidia-smi -i "$p519_gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
  printf 'GPU %s free memory: %s MiB; shared mode: %s\n' "$p519_gpu" "$p519_free" "$p519_shared"
  if ((p519_shared)); then
    printf 'WARNING: shared GPU; existing compute PIDs: %s; free memory may change; CUDA OOM risk. Training parameters remain fixed.\n' "${p519_busy:-none}" >&2
  else
    [[ -z "$p519_busy" ]] || { printf 'GPU busy; existing PIDs: %s\n' "$p519_busy" >&2; false; }
    ((p519_free >= 20000)) || { printf 'Less than 20000 MiB GPU memory free\n' >&2; false; }
  fi
fi
mkdir -p "$p519_root/$p519_dataset"
mkdir "$p519_root/$p519_dataset/launcher"
p519_launcher="$p519_root/$p519_dataset/launcher"
# Resource checks are engineering checks, not additional approval gates.
p519_disk=$(df -PB1 "$p519_root" | awk 'NR==2 {print $4}')
p519_mem=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
if ((!p519_dry)); then
  ((p519_disk >= 34359738368 && p519_mem >= 25165824)) || {
    printf 'Need >=32 GiB free output disk and >=24 GiB MemAvailable; use a larger output filesystem without deleting history\n' >&2; false;
  }
fi
{ date -u +%FT%TZ; git -C "$p519_repo" rev-parse HEAD; df -h "$p519_root"; free -h;
  printf 'MSTC_ALLOW_SHARED_GPU_E3=%s\n' "$p519_shared"
  if ((!p519_dry)); then printf 'GPU_FREE_MIB=%s\nCOMPUTE_PIDS=%s\n' "$p519_free" "${p519_busy:-none}"; fi
  if ((p519_shared)); then printf 'WARNING: shared GPU; CUDA OOM risk; training parameters unchanged.\n'; fi;
  if ((!p519_dry)); then nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv; fi;
} > "$p519_launcher/preflight.log"
p519_cmd=("$p519_python" "$p519_repo/scripts/run_p5_19_paired.py" --dataset "$p519_dataset"
  --physical-gpu-id "$p519_gpu" --seed "$p519_seed" --epochs "$p519_epochs"
  --output-root "$p519_root" --mode "$p519_mode" --device "$p519_device" "${p519_extra[@]}")
if ((p519_test)); then p519_cmd+=(--include-test); fi
if ((p519_dry)); then p519_cmd+=(--dry-run); fi
printf '%q ' "${p519_cmd[@]}" > "$p519_launcher/command.sh"
printf '\n' >> "$p519_launcher/command.sh"
# A separate session also survives executors which clean the command's process
# group on return; nohup alone only protects against SIGHUP. FD 9 stays inherited.
CUDA_VISIBLE_DEVICES="$p519_visible" CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_MODE=disabled \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
nohup setsid bash -c '
  p519_background() {
  p519_receipt=$1
  shift
  date -u +%FT%TZ > "$p519_receipt/started_at"
  "$@" &
  p519_child=$!
  printf "%s\n" "$p519_child" > "$p519_receipt/python_pid"
  wait "$p519_child"
  p519_rc=$?
  printf "%s\n" "$p519_rc" > "$p519_receipt/exit_code.tmp"
  date -u +%FT%TZ > "$p519_receipt/finished_at"
  # Publish the completion receipt only after all other exit metadata exists.
  mv -- "$p519_receipt/exit_code.tmp" "$p519_receipt/exit_code"
  return "$p519_rc"
  }
  p519_background "$@"
' _ "$p519_launcher" "${p519_cmd[@]}" > "$p519_launcher/training.log" 2>&1 < /dev/null &
p519_pid=$!
printf '%s\n' "$p519_pid" > "$p519_launcher/pid"
printf 'PID=%s\nLOG=%s/training.log\nEXIT_CODE=%s/exit_code\nSTATUS=%s/status.json\n' \
  "$p519_pid" "$p519_launcher" "$p519_launcher" "$p519_target"
