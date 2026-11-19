#!/usr/bin/env bash
# 共享监控和最终汇总在前台运行，两个 worker 分别由通用 launcher 后台运行。
set -euo pipefail
evidence=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
observer_python=${NTA_MONITOR_PYTHON:-/usr/bin/python3}
mode=${1:?pilot 或 train}
root=${2:?需要数据盘下尚不存在的输出目录}
case "$mode" in
  pilot) args=(--one-epoch-pilot) ;;
  train) args=() ;;
  *) exit 2 ;;
esac
[[ "$root" == /* ]]
root=$(realpath -m -- "$root")
[[ $(findmnt -n -o TARGET --target "$(dirname -- "$root")") == /mnt/datadisk ]]
mkdir -- "$root"
export NTA_V3_ARTIFACT_ROOT="$root"
datasets=(THEIA_E3 THEIA_E5)
declare -A results launches
receipts=()
for dataset in "${datasets[@]}"; do
  (
    plan="$evidence/plans/$dataset.json"
    gpu=$("$observer_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu_uuid"])' "$plan")
    NTA_PILOT_PLAN="$plan" bash "$evidence/production-launch.sh" train "$dataset" "$gpu" "$root/$dataset" "${args[@]}"
  ) > "$root/$dataset.launch.log" 2>&1 &
  launches[$dataset]=$!
done
for dataset in "${datasets[@]}"; do
  rc=0
  wait "${launches[$dataset]}" || rc=$?
  results[$dataset]=$rc
  if (( rc == 0 )); then
    receipts+=("$root/$dataset.launcher")
  fi
done
if (( ${#receipts[@]} )); then
  "$observer_python" "$evidence/joint.py" "$root" "${receipts[@]}" > "$root/shared-monitor.log" 2>&1 &
  joint=$!
  while :; do
    pending=0
    for receipt in "${receipts[@]}"; do
      [[ -s "$receipt/acceptance.exit" ]] || pending=1
    done
    (( pending )) || break
    sleep 1
  done
  joint_rc=0
  wait "$joint" || joint_rc=$?
  printf '%s\n' "$joint_rc" > "$root/shared-monitor.exit"
fi
result=0
for dataset in "${datasets[@]}"; do
  rc=${results[$dataset]}
  if (( rc == 0 )); then
    rc=$(< "$root/$dataset.launcher/acceptance.exit")
  fi
  printf '%s %s\n' "$dataset" "$rc" >> "$root/results"
  if (( rc != 0 )); then result=$rc; fi
done
exit "$result"
