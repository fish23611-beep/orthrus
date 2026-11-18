#!/usr/bin/env bash
set -uo pipefail
run=$1
tree=$(cd -- "$(dirname -- "$0")/.." && pwd)
export NTA_V3_ARTIFACT_ROOT="${run%/*}" NTA_V3_OUTPUT_KIND=profiler NTA_V31_SCORE_PHASES=1
export NTA_V3_TIMEOUT=420s MSTC_RCD_SAMPLER_THREADS=1 OMP_WAIT_POLICY=PASSIVE
status=0
profile() {
    local label=$1 runtime=$2 ds=$3 window=$4 code=75
    for attempt in 1 2 3; do
        bash "$tree/scripts/run_nta_runtime_v3_case.sh" "$run" "$label-$attempt" "$runtime" cuda \
          "$tree/scripts/benchmark_nta_v31_val.py" --dataset "$ds" --repeat "$label" \
          --diagnostics --kernel-window "$window"
        code=$?
        (( code == 75 )) || break
    done
    (( code == 0 )) || status=$code
}
# Matrix ends with the first matched window-5 Kineto pair.
start=1
if [[ $(cat "$run/progress/val-diag-E3-v2-1/exit" 2>/dev/null) == 0 &&
      $(cat "$run/progress/val-diag-E3-v3-1/exit" 2>/dev/null) == 0 ]]; then start=2; fi
for ((i=start; i<=5; i++)); do
    versions=(v2 v3)
    (( i % 2 )) || versions=(v3 v2)
    for ver in "${versions[@]}"; do
        runtime=/tmp/orthrus-nta-perf-v2-20261118
        [[ $ver == v2 ]] || runtime=/tmp/orthrus-nta-perf-v3-20261118
        profile "trace-pair-$i-$ver" "$runtime" THEIA_E3 5
    done
done
profile v3-reference-THEIA_E5 /tmp/orthrus-nta-perf-v3-20261118 THEIA_E5 45
exit "$status"
