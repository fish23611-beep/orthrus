#!/usr/bin/env bash
set -euo pipefail

phase=$1
dataset=$2
run=$3
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
python=/home/yby/mstc/envs/mstc-pids/bin/python
base=/mnt/datadisk/yby/mstc/artifacts
export NTA_V3_ARTIFACT_ROOT="${NTA_V3_ARTIFACT_ROOT:-$base/nta_runtime_v3_2_p0_seed0}"
export NTA_PYTHON="$python"

case "$dataset" in
  THEIA_E3)
    gpu=0
    threads=2
    pilot="$base/nta_runtime_v3_2_epoch/THEIA_E3/run-20261119-qpSAYJ/model"
    ;;
  THEIA_E5)
    gpu=1
    threads=8
    pilot="$base/nta_runtime_v3_2_no_auto_gates_epoch/THEIA_E5/run-20261119-143822-e5-epoch1-resume/model"
    ;;
esac
export MSTC_RCD_SAMPLER_THREADS="$threads" MSTC_RCD_SAMPLER_BACKEND=native MSTC_RCD_HASH_BACKEND=auto
unset NTA_PILOT_PLAN

case "$phase" in
  preflight)
    bash "$repo/scripts/launch_mstc_rcd_nta.sh" preflight "$dataset" "$gpu" "$run/preflight" \
      --reuse-b-freeze "$pilot"
    ;;
  train)
    bash "$repo/evidence/production-launch.sh" train "$dataset" "$gpu" "$run/train" \
      --reuse-b-freeze "$pilot"
    ;;
  evaluate)
    "$python" - "$run/train" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
manifest = json.loads((run/'M1/training_manifest.json').read_text())
freeze = json.loads((run/'frozen_evaluation.json').read_text())
acceptance = json.loads((run.with_name('train.launcher')/'acceptance.json').read_text())
if (not acceptance['complete'] or not manifest['complete']
        or [row['epoch'] for row in manifest['epochs']] != list(range(1, 7))
        or manifest['selection']['primary'] != freeze['profiles']['M1']['checkpoint']):
    raise SystemExit('需要已验收的完整 Seed 0 六轮训练与选中模型冻结')
PY
    bash "$repo/scripts/launch_mstc_rcd_nta.sh" evaluate "$dataset" "$gpu" "$run/test" \
      --frozen-run "$run/train"
    ;;
  report)
    "$python" "$repo/scripts/collect_nta_seed0.py" "$run"
    ;;
  *)
    printf '%s\n' '阶段为 preflight、train、evaluate 或 report' >&2
    false
    ;;
esac
