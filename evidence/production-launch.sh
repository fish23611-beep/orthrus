#!/usr/bin/env bash
# 单任务入口。双任务入口也调用本脚本。
set -euo pipefail
evidence=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset=${2:?需要 THEIA_E3 或 THEIA_E5}
[[ "$dataset" =~ ^THEIA_E[35]$ ]]
export NTA_PILOT_PLAN="${NTA_PILOT_PLAN:-$evidence/plans/$dataset.json}"
export MSTC_RCD_SAMPLER_BACKEND=native MSTC_NTA_PREFETCH=0
bash "$evidence/../scripts/launch_mstc_rcd_nta.sh" "$@" --profile-train-every "$(
  case "$1" in smoke|train) printf 100 ;; *) printf 0 ;; esac
)"
