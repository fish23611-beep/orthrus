#!/usr/bin/env bash
# 普通 SSH / VS Code Remote-SSH；仅在用户明确授权 GPU smoke 后手动调用。
# 用法：bash scripts/launch_mstc_rcd_gpu_smoke.sh THEIA_E3 0 /绝对路径/全新运行目录
set -euo pipefail
p518_dataset=${1:?需要 THEIA_E3 或 THEIA_E5}
p518_gpu=${2:?需要物理 GPU 编号}
p518_run=${3:?需要全新独立输出目录}
p518_python=${P518_PYTHON:-/home/yby/mstc/envs/mstc-pids/bin/python}
p518_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
test ! -e "$p518_run"
mkdir -p "$p518_run"
CUDA_VISIBLE_DEVICES="$p518_gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_MODE=disabled \
nohup bash -c '
  p518_rc_path=$1
  shift
  set +e
  "$@"
  p518_task_rc=$?
  printf "%s\n" "$p518_task_rc" > "$p518_rc_path.tmp"
  mv -- "$p518_rc_path.tmp" "$p518_rc_path"
  test "$p518_task_rc" -eq 0
' _ "$p518_run/exit_code" "$p518_python" "$p518_repo/scripts/smoke_mstc_rcd_gpu.py" \
  --dataset "$p518_dataset" --device cuda --max-windows 2 --max-batches 8 \
  --batch-size 64 --warmup-events 4096 --seed 0 --output "$p518_run/results" \
  > "$p518_run/smoke.log" 2>&1 < /dev/null &
p518_pid=$!
printf '%s\n' "$p518_pid" > "$p518_run/pid"
printf '后台 PID=%s\n日志=%s/smoke.log\n退出码=%s/exit_code\n' "$p518_pid" "$p518_run" "$p518_run"
