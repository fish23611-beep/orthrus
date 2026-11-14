#!/usr/bin/env bash
# 一次性后台验收；只使用现有GPU_EXECUTION_AUTHORIZATION授权。
set -u
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(dirname -- "$script_dir")
if [[ "${1:-}" == "--wrapper" ]]; then
  shift
  validation_root=$1
  shift
  if [[ -e "$validation_root" ]]; then
    printf '%s\n' '输出必须是全新路径，拒绝覆盖退出回执' >&2
    exit 73
  fi
  cd "$repo_dir" || exit 90
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nice -n 19 ionice -c 3 /home/yby/mstc/envs/mstc-pids/bin/python -u \
    scripts/run_p5_21_gpu_acceptance.py --output "$validation_root" "$@"
  rc=$?
  if [[ -d "$validation_root" ]]; then
    printf '%s\n' "$rc" > "$validation_root/wrapper_exit_code.tmp"
    mv -- "$validation_root/wrapper_exit_code.tmp" "$validation_root/wrapper_exit_code"
  fi
  exit "$rc"
fi
if [[ "${GPU_EXECUTION_AUTHORIZATION:-}" != "1" ]]; then
  printf '%s\n' '需要现有GPU_EXECUTION_AUTHORIZATION=1授权' >&2
  exit 77
fi
validation_root=${1:-/mnt/datadisk/yby/mstc/artifacts/p5_21_gpu_acceptance_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
if (( $# )); then shift; fi
if [[ -e "$validation_root" || -e "${validation_root}.launcher.log" ]]; then
  printf '%s\n' '输出必须是全新路径，拒绝覆盖' >&2
  exit 73
fi
nohup setsid bash "$script_dir/launch_p5_21_gpu_acceptance.sh" --wrapper "$validation_root" "$@" > "${validation_root}.launcher.log" 2>&1 < /dev/null &
printf 'wrapper_launch_pid=%s\noutput=%s\n' "$!" "$validation_root"
